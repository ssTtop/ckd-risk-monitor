#!/usr/bin/env python3
"""HT Sentinel Prototype V1.2 modeling pipeline.

V1.2 scope:
- Hypertension dataset only.
- Eligible patients only: no CKD before or at P0.
- Target: new_ckd_after_p0.
- Predictors: P <= 0 only, never co_ckd / co_ckd_P.
- Output is a prototype priority score for additional follow-up, not diagnosis.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


RANDOM_STATE = 42
N_SPLITS = 5
BEST_C = 0.0013
MISSING_THRESHOLD = 0.80

HT_DATA_PATH = Path("data/data_dictionary_hypertension_example.xlsx")
LEGACY_HT_DATA_PATH = Path(
    "bdi-hackathon-2026-sampled-dataset/hypertension/"
    "data_dictionary_hypertension_example.xlsx"
)
OUTPUT_DIR = Path("outputs")
V12_OUTPUT_DIR = OUTPUT_DIR / "v1_2"

POPULATION_SUMMARY_PATH = OUTPUT_DIR / "v1_2_population_summary.xlsx"
LABEL_CHECK_PATH = OUTPUT_DIR / "v1_2_label_check.xlsx"
MODEL_COMPARISON_PATH = OUTPUT_DIR / "v1_2_model_comparison.xlsx"
PATIENT_PRIORITY_PATH = OUTPUT_DIR / "v1_2_patient_priority_oof.xlsx"
FEATURE_MISSINGNESS_PATH = OUTPUT_DIR / "v1_2_feature_missingness.xlsx"
LEAKAGE_AUDIT_PATH = OUTPUT_DIR / "v1_2_leakage_audit.xlsx"
REPORT_PATH = OUTPUT_DIR / "v1_2_report.html"

V12_POPULATION_SUMMARY_PATH = V12_OUTPUT_DIR / "population_summary.xlsx"
V12_LABEL_CHECK_PATH = V12_OUTPUT_DIR / "label_check.xlsx"
V12_MODEL_COMPARISON_PATH = V12_OUTPUT_DIR / "model_comparison.xlsx"
V12_PATIENT_PRIORITY_PATH = V12_OUTPUT_DIR / "patient_priority_oof.xlsx"
V12_FEATURE_MISSINGNESS_PATH = V12_OUTPUT_DIR / "feature_missingness.xlsx"
V12_LEAKAGE_AUDIT_PATH = V12_OUTPUT_DIR / "leakage_audit.xlsx"
V12_REPORT_PATH = V12_OUTPUT_DIR / "ht_sentinel_v1_2_report.html"

EXPECTED_COUNTS = {
    "total_ht_patients": 100,
    "ckd_before_or_at_p0": 8,
    "eligible": 92,
    "new_ckd_after_p0_1": 24,
    "new_ckd_after_p0_0": 68,
}

VITALSIGN_VARS = [
    "vitalsign_sbp",
    "vitalsign_dbp",
    "vitalsign_hr",
    "vitalsign_bmi",
    "vitalsign_wt",
    "vitalsign_ht",
    "vitalsign_resp",
    "vitalsign_temp",
]
LAB_VARS = [
    "lab_fpg",
    "lab_hba1c",
    "lab_chol",
    "lab_tg",
    "lab_hdl",
    "lab_ldl",
    "lab_potassium",
    "lab_sodium",
    "lab_co2",
    "lab_cl",
    "lab_calcium",
    "lab_po4",
    "lab_uric",
    "lab_hemoglobin",
    "lab_hematocrit",
    "lab_wbc",
    "lab_platelet",
]
ALL_CONT_VARS = VITALSIGN_VARS + LAB_VARS
WINDOW_ST = range(-12, 1)
WINDOW_LT = range(-63, -11)  # -63..-12 inclusive

CO_FLAGS_P0 = [
    "co_dm_0",
    "co_atrial_fibrillation_0",
    "co_arrhythmias_0",
    "co_cad_0",
    "co_stroke_0",
    "co_dementia_0",
]
MED_FLAGS_P0 = [
    "med_arb_0",
    "med_acei_0",
    "med_diuretics_0",
    "med_beta_blocker_0",
    "med_ccb_0",
    "med_hydralazine_0",
    "med_alpha_blocker_0",
    "med_alpha_beta_blocker_0",
]


@dataclass
class VariantSpec:
    name: str
    X: pd.DataFrame
    feature_sources: dict[str, list[str]]
    imputer: str
    use_smote: bool
    note: str


def ensure_ht_data_path() -> None:
    if HT_DATA_PATH.exists():
        return
    if not LEGACY_HT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {HT_DATA_PATH}. Legacy HT file was not found at {LEGACY_HT_DATA_PATH}."
        )
    HT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LEGACY_HT_DATA_PATH, HT_DATA_PATH)


def load_ht_data() -> pd.DataFrame:
    ensure_ht_data_path()
    df = pd.read_excel(HT_DATA_PATH, sheet_name="data", header=0)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def ckd_period_columns(df: pd.DataFrame) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    cols = []
    for col in df.columns:
        match = re.fullmatch(r"co_ckd_(-?\d+)", col)
        if match:
            cols.append((int(match.group(1)), col))
    cols.sort(key=lambda item: item[0])
    pre_or_p0 = [(p, c) for p, c in cols if p <= 0]
    post_p0 = [(p, c) for p, c in cols if p > 0]
    if not pre_or_p0 or not post_p0:
        raise ValueError("Missing CKD period columns needed for V1.2 labels.")
    return pre_or_p0, post_p0


def any_positive(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    if not cols:
        return pd.Series(False, index=df.index)
    values = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return values.eq(1).any(axis=1)


def first_positive_period(row: pd.Series, period_cols: list[tuple[int, str]]) -> float:
    for period, col in period_cols:
        value = pd.to_numeric(row.get(col), errors="coerce")
        if pd.notna(value) and value == 1:
            return float(period)
    return np.nan


def build_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    pre_or_p0_cols, post_p0_cols = ckd_period_columns(df)
    pre_cols = [col for _, col in pre_or_p0_cols]
    post_cols = [col for _, col in post_p0_cols]

    label_df = pd.DataFrame(index=df.index)
    label_df["patient_id"] = [f"HT{i + 1:03d}" for i in range(len(df))]
    label_df["age"] = pd.to_numeric(df.get("age"), errors="coerce")
    label_df["sex"] = df.get("sex", pd.Series("", index=df.index)).astype(str)
    label_df["co_ckd_summary_not_used_as_target"] = df.get("co_ckd", "")
    label_df["ckd_before_or_at_p0"] = any_positive(df, pre_cols).astype(int)
    label_df["eligible_for_new_ckd_analysis"] = (label_df["ckd_before_or_at_p0"] == 0).astype(int)
    post_positive = any_positive(df, post_cols)
    label_df["new_ckd_after_p0"] = np.where(
        label_df["eligible_for_new_ckd_analysis"].eq(1),
        post_positive.astype(int),
        np.nan,
    )
    label_df["first_ckd_period_before_or_at_p0"] = df.apply(
        lambda row: first_positive_period(row, pre_or_p0_cols), axis=1
    )
    label_df["first_ckd_period_after_p0"] = df.apply(
        lambda row: first_positive_period(row, post_p0_cols), axis=1
    )

    eligible_mask = label_df["eligible_for_new_ckd_analysis"].eq(1)
    summary = {
        "total_ht_patients": int(len(label_df)),
        "ckd_before_or_at_p0": int(label_df["ckd_before_or_at_p0"].sum()),
        "eligible": int(eligible_mask.sum()),
        "new_ckd_after_p0_1": int(label_df.loc[eligible_mask, "new_ckd_after_p0"].sum()),
        "new_ckd_after_p0_0": int((label_df.loc[eligible_mask, "new_ckd_after_p0"] == 0).sum()),
        "ckd_before_or_at_p0_columns": pre_cols,
        "ckd_after_p0_columns": post_cols,
        "dm_dataset_used": False,
    }
    return label_df, summary


def validate_expected_counts(summary: dict[str, object]) -> None:
    mismatches = []
    for key, expected in EXPECTED_COUNTS.items():
        actual = summary[key]
        if actual != expected:
            mismatches.append((key, expected, actual))
    if mismatches:
        print("ERROR: V1.2 label counts do not match the expected sample counts.")
        for key, expected, actual in mismatches:
            print(f"  {key}: expected={expected}, actual={actual}")
        print("No model training was run.")
        raise SystemExit(1)


def compute_temporal_features(
    df: pd.DataFrame,
    window: range,
    vars_list: list[str],
    suffix: str,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    feats: dict[str, pd.Series] = {}
    sources: dict[str, list[str]] = {}
    for var in vars_list:
        cols = [f"{var}_{p}" for p in window if f"{var}_{p}" in df.columns]
        if not cols:
            continue
        sub = df[cols].apply(pd.to_numeric, errors="coerce")
        feat_mean = f"{var}{suffix}_mean"
        feat_last = f"{var}{suffix}_last"
        feat_nobs = f"{var}{suffix}_n_obs"
        feats[feat_mean] = sub.mean(axis=1)
        feats[feat_last] = sub.iloc[:, -1]
        feats[feat_nobs] = sub.notna().sum(axis=1)
        sources[feat_mean] = cols
        sources[feat_last] = [cols[-1]]
        sources[feat_nobs] = cols
        if len(cols) >= 2:
            feat_trend = f"{var}{suffix}_trend"

            def safe_trend(row: pd.Series) -> float:
                values = row.dropna().astype(float)
                if len(values) < 2:
                    return np.nan
                return float(np.polyfit(range(len(values)), values, 1)[0])

            feats[feat_trend] = sub.apply(safe_trend, axis=1)
            sources[feat_trend] = cols
    return pd.DataFrame(feats, index=df.index), sources


def add_series(
    data: dict[str, pd.Series],
    sources: dict[str, list[str]],
    name: str,
    values: pd.Series,
    source_cols: list[str],
) -> None:
    data[name] = values
    sources[name] = source_cols


def build_feature_sets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame, dict[str, list[str]]]:
    X_st, src_st = compute_temporal_features(df, WINDOW_ST, ALL_CONT_VARS, "_st")
    X_lt, src_lt = compute_temporal_features(df, WINDOW_LT, ALL_CONT_VARS, "_lt")
    sources = {**src_st, **src_lt}

    derived: dict[str, pd.Series] = {}
    derived_sources: dict[str, list[str]] = {}
    sbp_st = X_st.get("vitalsign_sbp_st_mean", pd.Series(np.nan, index=df.index))
    dbp_st = X_st.get("vitalsign_dbp_st_mean", pd.Series(np.nan, index=df.index))
    sbp_lt = X_lt.get("vitalsign_sbp_lt_mean", pd.Series(np.nan, index=df.index))
    dbp_lt = X_lt.get("vitalsign_dbp_lt_mean", pd.Series(np.nan, index=df.index))
    sbp_last = X_st.get("vitalsign_sbp_st_last", pd.Series(np.nan, index=df.index))
    dbp_last = X_st.get("vitalsign_dbp_st_last", pd.Series(np.nan, index=df.index))
    chol_st = X_st.get("lab_chol_st_mean", pd.Series(np.nan, index=df.index))
    hdl_st = X_st.get("lab_hdl_st_mean", pd.Series(np.nan, index=df.index))
    ldl_st = X_st.get("lab_ldl_st_mean", pd.Series(np.nan, index=df.index))
    n_obs_cols = [c for c in X_st.columns if c.endswith("_n_obs")]

    add_series(
        derived,
        derived_sources,
        "pulse_pressure",
        sbp_st - dbp_st,
        sources.get("vitalsign_sbp_st_mean", []) + sources.get("vitalsign_dbp_st_mean", []),
    )
    add_series(
        derived,
        derived_sources,
        "map",
        dbp_st + (sbp_st - dbp_st) / 3.0,
        sources.get("vitalsign_sbp_st_mean", []) + sources.get("vitalsign_dbp_st_mean", []),
    )
    add_series(
        derived,
        derived_sources,
        "ldl_hdl_ratio",
        ldl_st / (hdl_st + 1e-6),
        sources.get("lab_ldl_st_mean", []) + sources.get("lab_hdl_st_mean", []),
    )
    add_series(
        derived,
        derived_sources,
        "chol_hdl_ratio",
        chol_st / (hdl_st + 1e-6),
        sources.get("lab_chol_st_mean", []) + sources.get("lab_hdl_st_mean", []),
    )
    add_series(
        derived,
        derived_sources,
        "bp_variability_st",
        (sbp_last - sbp_lt).abs() + (dbp_last - dbp_lt).abs(),
        sources.get("vitalsign_sbp_st_last", [])
        + sources.get("vitalsign_sbp_lt_mean", [])
        + sources.get("vitalsign_dbp_st_last", [])
        + sources.get("vitalsign_dbp_lt_mean", []),
    )
    add_series(
        derived,
        derived_sources,
        "total_visits",
        X_st[n_obs_cols].sum(axis=1) if n_obs_cols else pd.Series(0, index=df.index),
        sum((sources.get(col, []) for col in n_obs_cols), []),
    )
    X_derived = pd.DataFrame(derived, index=df.index)
    sources.update(derived_sources)

    X_demo = pd.DataFrame(
        {
            "age": pd.to_numeric(df["age"], errors="coerce"),
            "sex_encoded": (df["sex"].astype(str).str.upper() == "MALE").astype(float),
        },
        index=df.index,
    )
    demo_sources = {"age": ["age"], "sex_encoded": ["sex"]}

    X_co = pd.DataFrame(index=df.index)
    co_sources: dict[str, list[str]] = {}
    for col in CO_FLAGS_P0:
        if col in df.columns:
            X_co[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            co_sources[col] = [col]
    co_dm_pre_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"co_dm_-\d+", c)],
        key=lambda col: int(col.rsplit("_", 1)[1]),
    )
    X_co["co_dm_pre_ht"] = (
        df[co_dm_pre_cols].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1).astype(float)
        if co_dm_pre_cols
        else 0.0
    )
    co_sources["co_dm_pre_ht"] = co_dm_pre_cols

    X_med = pd.DataFrame(index=df.index)
    med_sources: dict[str, list[str]] = {}
    for col in MED_FLAGS_P0:
        if col in df.columns:
            X_med[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            med_sources[col] = [col]

    X_core_full = pd.concat([X_demo, X_st, X_lt, X_derived, X_co], axis=1)
    core_sources = {**demo_sources, **sources, **co_sources}
    X_med_full = pd.concat([X_core_full, X_med], axis=1)
    med_full_sources = {**core_sources, **med_sources}
    return X_core_full, core_sources, X_med_full, med_full_sources


def filter_missing_features(
    X: pd.DataFrame,
    sources: dict[str, list[str]],
    threshold: float = MISSING_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    missingness = X.isna().mean().rename("missing_rate").reset_index().rename(columns={"index": "feature"})
    missingness["kept_missing_lt_80pct"] = missingness["missing_rate"] < threshold
    kept = missingness.loc[missingness["kept_missing_lt_80pct"], "feature"].tolist()
    return X[kept].copy(), {k: sources.get(k, []) for k in kept}, missingness


def build_minimal_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    sbp_cols = [f"vitalsign_sbp_{p}" for p in range(-12, 1) if f"vitalsign_sbp_{p}" in df.columns]
    dbp_cols = [f"vitalsign_dbp_{p}" for p in range(-12, 1) if f"vitalsign_dbp_{p}" in df.columns]
    fpg_cols = [f"lab_fpg_{p}" for p in range(-12, 1) if f"lab_fpg_{p}" in df.columns]
    hba1c_cols = [f"lab_hba1c_{p}" for p in range(-12, 1) if f"lab_hba1c_{p}" in df.columns]
    dm_cols = ["co_dm_0"] + sorted(
        [c for c in df.columns if re.fullmatch(r"co_dm_-\d+", c)],
        key=lambda col: int(col.rsplit("_", 1)[1]),
    )
    dm_cols = [c for c in dm_cols if c in df.columns]
    X = pd.DataFrame(index=df.index)
    X["age"] = pd.to_numeric(df["age"], errors="coerce")
    X["sex_encoded"] = (df["sex"].astype(str).str.upper() == "MALE").astype(float)
    X["mean_sbp_pre_or_p0"] = df[sbp_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    X["mean_dbp_pre_or_p0"] = df[dbp_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    X["has_dm_pre_or_p0"] = (
        df[dm_cols].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1).astype(float)
        if dm_cols
        else 0.0
    )
    fpg = df[fpg_cols].apply(pd.to_numeric, errors="coerce") if fpg_cols else pd.DataFrame(index=df.index)
    hba1c = df[hba1c_cols].apply(pd.to_numeric, errors="coerce") if hba1c_cols else pd.DataFrame(index=df.index)
    X["mean_fpg_pre_or_p0"] = fpg.mean(axis=1) if fpg_cols else np.nan
    X["latest_fpg_pre_or_p0"] = fpg.apply(lambda row: row.dropna().iloc[-1] if row.notna().any() else np.nan, axis=1) if fpg_cols else np.nan
    X["mean_hba1c_pre_or_p0"] = hba1c.mean(axis=1) if hba1c_cols else np.nan
    X["latest_hba1c_pre_or_p0"] = hba1c.apply(lambda row: row.dropna().iloc[-1] if row.notna().any() else np.nan, axis=1) if hba1c_cols else np.nan
    glucose_available = (
        X[["mean_fpg_pre_or_p0", "latest_fpg_pre_or_p0", "mean_hba1c_pre_or_p0", "latest_hba1c_pre_or_p0"]]
        .notna()
        .any(axis=1)
    )
    high_glucose = (
        X["mean_fpg_pre_or_p0"].ge(126)
        | X["latest_fpg_pre_or_p0"].ge(126)
        | X["mean_hba1c_pre_or_p0"].ge(6.5)
        | X["latest_hba1c_pre_or_p0"].ge(6.5)
    )
    X["has_high_glucose_pre_or_p0"] = np.where(glucose_available, high_glucose.astype(float), 0.0)
    X["glucose_rule_missing_flag"] = (~glucose_available).astype(float)
    sources = {
        "age": ["age"],
        "sex_encoded": ["sex"],
        "mean_sbp_pre_or_p0": sbp_cols,
        "mean_dbp_pre_or_p0": dbp_cols,
        "has_dm_pre_or_p0": dm_cols,
        "mean_fpg_pre_or_p0": fpg_cols,
        "latest_fpg_pre_or_p0": fpg_cols,
        "mean_hba1c_pre_or_p0": hba1c_cols,
        "latest_hba1c_pre_or_p0": hba1c_cols,
        "has_high_glucose_pre_or_p0": fpg_cols + hba1c_cols,
        "glucose_rule_missing_flag": fpg_cols + hba1c_cols,
    }
    return X, sources


def source_period(source_col: str) -> int | None:
    match = re.search(r"_(-?\d+)$", source_col)
    return int(match.group(1)) if match else None


def leakage_audit_rows(
    variant: str,
    feature_sources: dict[str, list[str]],
    medication_context: bool = False,
) -> list[dict[str, object]]:
    rows = []
    for feature, source_cols in feature_sources.items():
        if not source_cols:
            rows.append(
                {
                    "variant": variant,
                    "feature": feature,
                    "source_column": "",
                    "source_period": "",
                    "uses_p_gt_0": False,
                    "uses_ckd_column": False,
                    "is_medication_context": medication_context or feature.startswith("med_"),
                    "status": "OK",
                }
            )
            continue
        for source_col in source_cols:
            period = source_period(source_col)
            uses_p_gt_0 = period is not None and period > 0
            uses_ckd_column = source_col == "co_ckd" or source_col.startswith("co_ckd_")
            rows.append(
                {
                    "variant": variant,
                    "feature": feature,
                    "source_column": source_col,
                    "source_period": "" if period is None else period,
                    "uses_p_gt_0": uses_p_gt_0,
                    "uses_ckd_column": uses_ckd_column,
                    "is_medication_context": medication_context or feature.startswith("med_"),
                    "status": "ERROR" if uses_p_gt_0 or uses_ckd_column else "OK",
                }
            )
    return rows


def assert_no_leakage(audit_df: pd.DataFrame) -> None:
    bad = audit_df[audit_df["status"].eq("ERROR")]
    if not bad.empty:
        print("ERROR: Leakage audit failed. P > 0 or co_ckd feature source detected.")
        print(bad[["variant", "feature", "source_column", "source_period"]].to_string(index=False))
        raise SystemExit(1)


def fit_transform_fold(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    imputer_name: str,
) -> tuple[np.ndarray, np.ndarray, object, StandardScaler]:
    if imputer_name == "iterative":
        imputer = IterativeImputer(max_iter=10, random_state=RANDOM_STATE, skip_complete=True)
    elif imputer_name == "simple":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    else:
        raise ValueError(f"Unknown imputer: {imputer_name}")
    X_train_i = imputer.fit_transform(X_train)
    X_valid_i = imputer.transform(X_valid)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_i)
    X_valid_s = scaler.transform(X_valid_i)
    return X_train_s, X_valid_s, imputer, scaler


def apply_smote_if_needed(X_train: np.ndarray, y_train: pd.Series, use_smote: bool) -> tuple[np.ndarray, np.ndarray]:
    if not use_smote:
        return X_train, y_train.to_numpy()
    class_counts = y_train.value_counts()
    minority_count = int(class_counts.min())
    if minority_count < 3:
        return X_train, y_train.to_numpy()
    k = min(3, minority_count - 1)
    smote = SMOTE(k_neighbors=k, random_state=RANDOM_STATE)
    return smote.fit_resample(X_train, y_train)


def threshold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def rule_priority(score: float) -> str:
    if score <= 2:
        return "Low"
    if score <= 5:
        return "Medium"
    return "High"


def evaluate_rule_based(
    X_rule: pd.DataFrame,
    y: pd.Series,
) -> tuple[np.ndarray, list[dict[str, object]], dict[str, object], pd.DataFrame]:
    rule_df = pd.DataFrame(index=X_rule.index)
    rule_df["rule_age_ge_60"] = X_rule["age"].ge(60).astype(int)
    rule_df["rule_sbp_ge_140"] = X_rule["mean_sbp_pre_or_p0"].ge(140).astype(int)
    rule_df["rule_dbp_ge_90"] = X_rule["mean_dbp_pre_or_p0"].ge(90).astype(int)
    rule_df["rule_dm_pre_or_p0"] = X_rule["has_dm_pre_or_p0"].fillna(0).eq(1).astype(int)
    rule_df["rule_high_glucose_pre_or_p0"] = X_rule["has_high_glucose_pre_or_p0"].fillna(0).eq(1).astype(int)
    rule_df["glucose_rule_missing_flag"] = X_rule["glucose_rule_missing_flag"].fillna(1).astype(int)
    rule_df["rule_score_v0"] = (
        rule_df["rule_age_ge_60"]
        + 2 * rule_df["rule_sbp_ge_140"]
        + rule_df["rule_dbp_ge_90"]
        + 2 * rule_df["rule_dm_pre_or_p0"]
        + rule_df["rule_high_glucose_pre_or_p0"]
    )
    rule_df["rule_priority_v0"] = rule_df["rule_score_v0"].map(rule_priority)
    rule_df["rule_alert_v0"] = rule_df["rule_priority_v0"].isin(["Medium", "High"]).astype(int)

    probs = (rule_df["rule_score_v0"] / 7.0).fillna(0.0).clip(0, 1).to_numpy()
    alert_pred = rule_df["rule_alert_v0"].to_numpy()
    y_values = y.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_values, alert_pred, labels=[0, 1]).ravel()
    recall = recall_score(y_values, alert_pred, zero_division=0)
    precision = precision_score(y_values, alert_pred, zero_division=0)
    f1 = f1_score(y_values, alert_pred, zero_division=0)

    priority_counts = rule_df["rule_priority_v0"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    outcome_by_priority = (
        pd.DataFrame({"priority": rule_df["rule_priority_v0"], "target": y_values})
        .groupby("priority")["target"]
        .sum()
        .reindex(["Low", "Medium", "High"], fill_value=0)
    )
    false_negatives_low = int(((alert_pred == 0) & (y_values == 1)).sum())
    false_positives_alert = int(((alert_pred == 1) & (y_values == 0)).sum())

    summary = {
        "variant": "Rule-based Score V0",
        "n_patients": int(len(y)),
        "n_positive": int(y.sum()),
        "n_features": 5,
        "mean_roc_auc": roc_auc_score(y, probs),
        "std_roc_auc": np.nan,
        "mean_pr_auc": average_precision_score(y, probs),
        "std_pr_auc": np.nan,
        "oof_roc_auc": roc_auc_score(y, probs),
        "oof_pr_auc": average_precision_score(y, probs),
        "recall_at_0_5": recall,
        "precision_at_0_5": precision,
        "f1_at_0_5": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "rule_low_n": int(priority_counts["Low"]),
        "rule_medium_n": int(priority_counts["Medium"]),
        "rule_high_n": int(priority_counts["High"]),
        "rule_low_ckd_outcome_n": int(outcome_by_priority["Low"]),
        "rule_medium_ckd_outcome_n": int(outcome_by_priority["Medium"]),
        "rule_high_ckd_outcome_n": int(outcome_by_priority["High"]),
        "rule_false_negatives_low_priority": false_negatives_low,
        "rule_false_positives_medium_high_priority": false_positives_alert,
        "rule_glucose_missing_n": int(rule_df["glucose_rule_missing_flag"].sum()),
        "note": "Required V1.2 transparent benchmark. Alert group is Medium + High priority.",
    }
    fold_rows = [
        {
            "variant": "Rule-based Score V0",
            "fold": "all",
            "roc_auc": summary["oof_roc_auc"],
            "pr_auc": summary["oof_pr_auc"],
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    ]
    return probs, fold_rows, summary, rule_df


def cross_validate_variant(spec: VariantSpec, y: pd.Series) -> tuple[np.ndarray, list[dict[str, object]], dict[str, object], pd.DataFrame]:
    X = spec.X.reset_index(drop=True)
    y = y.reset_index(drop=True).astype(int)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        X_train_s, X_valid_s, _, _ = fit_transform_fold(X_train, X_valid, spec.imputer)
        X_train_final, y_train_final = apply_smote_if_needed(X_train_s, y_train, spec.use_smote)

        clf = LogisticRegression(
            C=BEST_C,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train_final, y_train_final)
        probs = clf.predict_proba(X_valid_s)[:, 1]
        oof[valid_idx] = probs
        metrics = threshold_metrics(y_valid.to_numpy(), probs)
        fold_rows.append(
            {
                "variant": spec.name,
                "fold": fold,
                "roc_auc": roc_auc_score(y_valid, probs),
                "pr_auc": average_precision_score(y_valid, probs),
                **metrics,
                "train_n": int(len(train_idx)),
                "valid_n": int(len(valid_idx)),
                "smote_used": bool(spec.use_smote),
            }
        )

    oof_metrics = threshold_metrics(y.to_numpy(), oof)
    roc_scores = np.array([row["roc_auc"] for row in fold_rows], dtype=float)
    pr_scores = np.array([row["pr_auc"] for row in fold_rows], dtype=float)

    summary = {
        "variant": spec.name,
        "n_patients": int(len(y)),
        "n_positive": int(y.sum()),
        "n_features": int(X.shape[1]),
        "mean_roc_auc": float(roc_scores.mean()),
        "std_roc_auc": float(roc_scores.std()),
        "mean_pr_auc": float(pr_scores.mean()),
        "std_pr_auc": float(pr_scores.std()),
        "oof_roc_auc": float(roc_auc_score(y, oof)),
        "oof_pr_auc": float(average_precision_score(y, oof)),
        "recall_at_0_5": oof_metrics["recall"],
        "precision_at_0_5": oof_metrics["precision"],
        "f1_at_0_5": oof_metrics["f1"],
        "tn": oof_metrics["tn"],
        "fp": oof_metrics["fp"],
        "fn": oof_metrics["fn"],
        "tp": oof_metrics["tp"],
        "note": spec.note,
    }

    X_all_s, _, imputer, scaler = fit_transform_fold(X, X, spec.imputer)
    X_final, y_final = apply_smote_if_needed(X_all_s, y, spec.use_smote)
    clf_final = LogisticRegression(
        C=BEST_C,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    clf_final.fit(X_final, y_final)
    coef_df = pd.DataFrame(
        {
            "variant": spec.name,
            "feature": X.columns,
            "coefficient": clf_final.coef_[0],
            "odds_ratio": np.exp(clf_final.coef_[0]),
        }
    ).sort_values("coefficient", key=lambda s: s.abs(), ascending=False)
    return oof, fold_rows, summary, coef_df


def build_report(
    comparison: pd.DataFrame,
    patient_priority: pd.DataFrame,
    feature_missingness: pd.DataFrame,
    leakage_audit: pd.DataFrame,
    y: pd.Series,
    core_oof: np.ndarray,
) -> str:
    comp = comparison.copy()
    top_rows = patient_priority.head(20).to_html(index=False, classes="data", escape=False)
    comp_table = comp.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}")
    leakage_summary = leakage_audit["status"].value_counts().to_dict()
    missing_top = (
        feature_missingness.sort_values("missing_rate", ascending=False)
        .head(25)
        .to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}")
    )

    core_auc = comp.loc[comp["variant"].eq("V1.2 Core Technical Model"), "oof_roc_auc"].iloc[0]
    minimal_auc = comp.loc[comp["variant"].eq("V1 Minimal Baseline"), "oof_roc_auc"].iloc[0]
    comparison_note = (
        "Core Technical Model performed better than Minimal Baseline."
        if core_auc > minimal_auc
        else "Core Technical Model did not outperform Minimal Baseline; report this directly and treat the added feature complexity with caution."
    )
    auc_bars = "".join(
        f"""
        <div class="bar-row">
          <span>{row.variant}</span>
          <div class="bar-bg"><div class="bar-fill" style="width:{row.oof_roc_auc * 100:.1f}%"></div></div>
          <b>{row.oof_roc_auc:.3f}</b>
        </div>
        """
        for row in comp.itertuples(index=False)
    )
    core_pr_auc = average_precision_score(y, core_oof)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HT Sentinel Prototype V1.2 Report</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#f6f7f8;color:#202529}}
header{{background:#12343b;color:white;padding:28px 36px}}
main{{max-width:1180px;margin:0 auto;padding:24px}}
section{{background:white;margin:0 0 20px;padding:20px;border-radius:8px;box-shadow:0 1px 4px #0001}}
h1,h2{{margin:0 0 10px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.metric{{display:inline-block;background:#eef4f4;margin:6px 8px 6px 0;padding:10px 14px;border-radius:6px}}
.metric b{{font-size:1.4rem;color:#12343b}}
table.data{{border-collapse:collapse;width:100%;font-size:.86rem}}
table.data th{{background:#12343b;color:white;text-align:left;padding:7px}}
table.data td{{border-bottom:1px solid #eee;padding:6px;vertical-align:top}}
.warn{{border-left:4px solid #c75c36;background:#fff6f2;padding:12px;margin-top:10px}}
.note{{border-left:4px solid #2f6f73;background:#f1f8f7;padding:12px;margin-top:10px}}
.bar-row{{display:grid;grid-template-columns:260px 1fr 60px;gap:10px;align-items:center;margin:8px 0}}
.bar-bg{{height:14px;background:#e7eeee;border-radius:8px;overflow:hidden}}
.bar-fill{{height:14px;background:#2f6f73}}
</style>
</head>
<body>
<header>
  <h1>HT Sentinel Prototype V1.2</h1>
  <p>CKD follow-up prioritization prototype for eligible hypertension patients. This model does not diagnose CKD.</p>
</header>
<main>
<section>
  <h2>Population</h2>
  <div class="metric"><b>{len(y)}</b><br>Eligible HT patients</div>
  <div class="metric"><b>{int(y.sum())}</b><br>New CKD after P0</div>
  <div class="metric"><b>{int((y == 0).sum())}</b><br>No new CKD after P0</div>
  <div class="note">All predictors are restricted to P <= 0. P > 0 is used only to construct the outcome. Diabetes dataset, DM teacher, dm_ckd_meta, combined HT+DM model, and multi-disease prediction are not used.</div>
</section>
<section>
  <h2>Model Comparison</h2>
  <div class="warn">{comparison_note}</div>
  {comp_table}
  <h3>OOF ROC-AUC Bars</h3>
  {auc_bars}
</section>
<section class="grid">
  <div>
    <h2>Core OOF Summary</h2>
    <div class="metric"><b>{core_auc:.3f}</b><br>OOF ROC-AUC</div>
    <div class="metric"><b>{core_pr_auc:.3f}</b><br>OOF PR-AUC</div>
    <div class="note">OOF probabilities are generated from held-out validation folds only.</div>
  </div>
  <div>
    <h2>Leakage Audit</h2>
    <p>Status counts: {leakage_summary}</p>
    <div class="note">Medication features are reported only in the Full-Tech + Medication experiment as treatment-context features, not causal factors.</div>
  </div>
</section>
<section>
  <h2>Top Follow-up Priority Rows</h2>
  {top_rows}
</section>
<section>
  <h2>Highest Missingness Features</h2>
  {missing_top}
</section>
</main>
</body>
</html>"""


def population_summary_rows(summary: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "total_ht_patients", "value": summary["total_ht_patients"]},
            {"metric": "ckd_before_or_at_p0_1", "value": summary["ckd_before_or_at_p0"]},
            {"metric": "eligible_for_new_ckd_analysis_1", "value": summary["eligible"]},
            {"metric": "new_ckd_after_p0_1", "value": summary["new_ckd_after_p0_1"]},
            {"metric": "new_ckd_after_p0_0", "value": summary["new_ckd_after_p0_0"]},
            {"metric": "dm_dataset_used", "value": summary["dm_dataset_used"]},
            {
                "metric": "ckd_before_or_at_p0_columns",
                "value": ", ".join(summary["ckd_before_or_at_p0_columns"]),
            },
            {"metric": "ckd_after_p0_columns", "value": ", ".join(summary["ckd_after_p0_columns"])},
        ]
    )


def main() -> int:
    print("HT Sentinel Prototype V1.2 - Modeling Pipeline")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_ht_data()
    label_df, summary = build_labels(df)
    validate_expected_counts(summary)

    eligible_mask = label_df["eligible_for_new_ckd_analysis"].eq(1)
    eligible_df = df.loc[eligible_mask].copy().reset_index(drop=True)
    eligible_labels = label_df.loc[eligible_mask].copy().reset_index(drop=True)
    y = eligible_labels["new_ckd_after_p0"].astype(int)

    X_minimal, src_minimal = build_minimal_features(eligible_df)
    minimal_lr_cols = ["age", "sex_encoded", "mean_sbp_pre_or_p0", "mean_dbp_pre_or_p0", "has_dm_pre_or_p0"]
    X_minimal_lr = X_minimal[minimal_lr_cols].copy()
    src_minimal_lr = {col: src_minimal[col] for col in minimal_lr_cols}
    X_core_full, src_core_full, X_med_full, src_med_full = build_feature_sets(eligible_df)
    X_core, src_core, core_missingness = filter_missing_features(X_core_full, src_core_full)
    X_med, src_med, med_missingness = filter_missing_features(X_med_full, src_med_full)

    variants = [
        VariantSpec(
            "V1 Minimal Baseline",
            X_minimal_lr,
            src_minimal_lr,
            "simple",
            False,
            "Minimal age/sex/BP/DM baseline with SimpleImputer + StandardScaler + LogisticRegression.",
        ),
        VariantSpec(
            "V1.2 Core Technical Model",
            X_core,
            src_core,
            "iterative",
            False,
            "Primary technical model: temporal + derived + comorbidity, no medication, no SMOTE.",
        ),
        VariantSpec(
            "V1.2 Core + SMOTE",
            X_core,
            src_core,
            "iterative",
            True,
            "Core technical features with SMOTE applied only inside each training fold.",
        ),
        VariantSpec(
            "V1.2 Full-Tech + Medication",
            X_med,
            src_med,
            "iterative",
            True,
            "Core + P0 medication treatment-context features. Report separately; not causal.",
        ),
        VariantSpec(
            "V1.2 SimpleImputer Benchmark",
            X_core,
            src_core,
            "simple",
            False,
            "Core technical features with median SimpleImputer instead of IterativeImputer.",
        ),
    ]

    audit_rows = leakage_audit_rows("V1 Minimal Baseline", src_minimal_lr)
    audit_rows.extend(leakage_audit_rows("V1.2 Core Technical Model", src_core))
    audit_rows.extend(leakage_audit_rows("V1.2 Core + SMOTE", src_core))
    audit_rows.extend(leakage_audit_rows("V1.2 Full-Tech + Medication", src_med, medication_context=True))
    audit_rows.extend(leakage_audit_rows("V1.2 SimpleImputer Benchmark", src_core))
    leakage_audit = pd.DataFrame(audit_rows)
    assert_no_leakage(leakage_audit)

    print("Leakage audit passed: no P > 0 or co_ckd feature source detected.")

    oof_by_variant: dict[str, np.ndarray] = {}
    fold_rows_all: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    coef_frames: list[pd.DataFrame] = []

    rule_probs, rule_folds, rule_summary, rule_patient_df = evaluate_rule_based(X_minimal, y)
    oof_by_variant["Rule-based Score V0"] = rule_probs
    fold_rows_all.extend(rule_folds)
    summaries.append(rule_summary)

    for spec in variants:
        print(f"Running CV: {spec.name}")
        oof, fold_rows, summary_row, coef_df = cross_validate_variant(spec, y)
        oof_by_variant[spec.name] = oof
        fold_rows_all.extend(fold_rows)
        summaries.append(summary_row)
        coef_frames.append(coef_df)

    comparison = pd.DataFrame(summaries)
    fold_metrics = pd.DataFrame(fold_rows_all)
    coefficients = pd.concat(coef_frames, ignore_index=True)

    patient_priority = eligible_labels[["patient_id", "age", "sex", "new_ckd_after_p0"]].copy()
    patient_priority = pd.concat([patient_priority, rule_patient_df.reset_index(drop=True)], axis=1)
    for name, probs in oof_by_variant.items():
        col = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        patient_priority[f"oof_prob_{col}"] = probs
    patient_priority["priority_rank_core"] = (
        patient_priority["oof_prob_v1_2_core_technical_model"].rank(ascending=False, method="first").astype(int)
    )
    patient_priority = patient_priority.sort_values("priority_rank_core").reset_index(drop=True)

    feature_missingness = pd.concat(
        [
            core_missingness.assign(feature_set="core"),
            med_missingness.assign(feature_set="full_with_medication"),
        ],
        ignore_index=True,
    )

    with pd.ExcelWriter(POPULATION_SUMMARY_PATH, engine="openpyxl") as writer:
        population_summary_rows(summary).to_excel(writer, sheet_name="population_summary", index=False)
    label_df.to_excel(LABEL_CHECK_PATH, index=False)
    with pd.ExcelWriter(MODEL_COMPARISON_PATH, engine="openpyxl") as writer:
        comparison.to_excel(writer, sheet_name="summary", index=False)
        fold_metrics.to_excel(writer, sheet_name="fold_metrics", index=False)
        coefficients.to_excel(writer, sheet_name="coefficients_odds_ratio", index=False)
    patient_priority.to_excel(PATIENT_PRIORITY_PATH, index=False)
    feature_missingness.to_excel(FEATURE_MISSINGNESS_PATH, index=False)
    leakage_audit.to_excel(LEAKAGE_AUDIT_PATH, index=False)

    V12_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(V12_POPULATION_SUMMARY_PATH, engine="openpyxl") as writer:
        population_summary_rows(summary).to_excel(writer, sheet_name="population_summary", index=False)
    label_df.to_excel(V12_LABEL_CHECK_PATH, index=False)
    with pd.ExcelWriter(V12_MODEL_COMPARISON_PATH, engine="openpyxl") as writer:
        comparison.to_excel(writer, sheet_name="summary", index=False)
        fold_metrics.to_excel(writer, sheet_name="fold_metrics", index=False)
        coefficients.to_excel(writer, sheet_name="coefficients_odds_ratio", index=False)
    patient_priority.to_excel(V12_PATIENT_PRIORITY_PATH, index=False)
    feature_missingness.to_excel(V12_FEATURE_MISSINGNESS_PATH, index=False)
    leakage_audit.to_excel(V12_LEAKAGE_AUDIT_PATH, index=False)

    report_html = build_report(
        comparison,
        patient_priority,
        feature_missingness,
        leakage_audit,
        y,
        oof_by_variant["V1.2 Core Technical Model"],
    )
    REPORT_PATH.write_text(report_html, encoding="utf-8")

    core_auc = comparison.loc[comparison["variant"].eq("V1.2 Core Technical Model"), "oof_roc_auc"].iloc[0]
    minimal_auc = comparison.loc[comparison["variant"].eq("V1 Minimal Baseline"), "oof_roc_auc"].iloc[0]

    print("\nPopulation summary")
    print(f"  HT total: {summary['total_ht_patients']}")
    print(f"  CKD before/at P0: {summary['ckd_before_or_at_p0']}")
    print(f"  Eligible: {summary['eligible']}")
    print(f"  new_ckd_after_p0=1: {summary['new_ckd_after_p0_1']}")
    print(f"  new_ckd_after_p0=0: {summary['new_ckd_after_p0_0']}")
    print("  DM dataset used: False")
    print("\nModel comparison (OOF ROC-AUC)")
    for _, row in comparison.iterrows():
        print(f"  {row['variant']}: {row['oof_roc_auc']:.3f} (PR-AUC {row['oof_pr_auc']:.3f})")
    if core_auc <= minimal_auc:
        print("  Note: Core Technical Model did not outperform Minimal Baseline.")
    else:
        print("  Note: Core Technical Model outperformed Minimal Baseline.")
    print("\nExports")
    for path in [
        V12_MODEL_COMPARISON_PATH,
        V12_PATIENT_PRIORITY_PATH,
        V12_FEATURE_MISSINGNESS_PATH,
        V12_LEAKAGE_AUDIT_PATH,
        REPORT_PATH,
    ]:
        print(f"  {path}")
    print("No legacy AUC was reused. This is a follow-up prioritization prototype, not a CKD diagnostic model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
