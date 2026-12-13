#!/usr/bin/env python3
"""Build the HT Sentinel V1.2 demo dashboard from existing outputs only."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd


OUTPUTS = Path("outputs")
V12_DIR = OUTPUTS / "v1_2"
REPORT_PATH = V12_DIR / "ht_sentinel_v1_2_report.html"

SOURCE_FILES = [
    "population_summary.xlsx",
    "model_comparison.xlsx",
    "patient_priority_oof.xlsx",
    "feature_missingness.xlsx",
    "leakage_audit.xlsx",
]
POPULATION_PATH = V12_DIR / "population_summary.xlsx"
MODEL_PATH = V12_DIR / "model_comparison.xlsx"
PATIENT_PATH = V12_DIR / "patient_priority_oof.xlsx"
MISSINGNESS_PATH = V12_DIR / "feature_missingness.xlsx"
LEAKAGE_PATH = V12_DIR / "leakage_audit.xlsx"
LEGACY_SOURCE_MAP = {
    "population_summary.xlsx": OUTPUTS / "v1_2_population_summary.xlsx",
    "model_comparison.xlsx": OUTPUTS / "v1_2_model_comparison.xlsx",
    "patient_priority_oof.xlsx": OUTPUTS / "v1_2_patient_priority_oof.xlsx",
    "feature_missingness.xlsx": OUTPUTS / "v1_2_feature_missingness.xlsx",
    "leakage_audit.xlsx": OUTPUTS / "v1_2_leakage_audit.xlsx",
}


def esc(value: object) -> str:
    return html.escape("" if pd.isna(value) else str(value))


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def metric(value: object, label: str, tone: str = "") -> str:
    return f'<div class="metric {tone}"><b>{esc(value)}</b><span>{esc(label)}</span></div>'


def read_population() -> dict[str, object]:
    rows = pd.read_excel(POPULATION_PATH)
    return dict(zip(rows["metric"], rows["value"]))


def stage_existing_outputs() -> None:
    V12_DIR.mkdir(parents=True, exist_ok=True)
    for filename in SOURCE_FILES:
        dst = V12_DIR / filename
        src = dst if dst.exists() else LEGACY_SOURCE_MAP[filename]
        if not src.exists():
            raise FileNotFoundError(f"Missing required Phase 2 output: {dst}")
        if src != dst and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime):
            dst.write_bytes(src.read_bytes())


def model_slug(name: str) -> str:
    return (
        name.lower()
        .replace("+", " ")
        .replace(".", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )


def build_funnel(pop: dict[str, object]) -> str:
    total = int(pop["total_ht_patients"])
    existing = int(pop["ckd_before_or_at_p0_1"])
    eligible = int(pop["eligible_for_new_ckd_analysis_1"])
    new_ckd = int(pop["new_ckd_after_p0_1"])
    bars = [
        ("Total HT", total, total, "teal"),
        ("Existing CKD before/at P0", existing, total, "amber"),
        ("Eligible for incident CKD analysis", eligible, total, "blue"),
        ("New CKD after P0", new_ckd, eligible, "red"),
    ]
    items = []
    for label, count, denom, tone in bars:
        width = 100 * count / denom if denom else 0
        items.append(
            f"""
            <div class="funnel-row">
              <div class="funnel-label"><b>{esc(label)}</b><span>{count} patients</span></div>
              <div class="funnel-track"><div class="funnel-fill {tone}" style="width:{width:.1f}%"></div></div>
              <div class="funnel-pct">{width:.1f}%</div>
            </div>
            """
        )
    return "".join(items)


def build_model_cards(comparison: pd.DataFrame) -> str:
    desired = [
        "Rule-based Score V0",
        "V1 Minimal Baseline",
        "V1.2 Core Technical Model",
        "V1.2 Core + SMOTE",
        "V1.2 Full-Tech + Medication",
    ]
    rows = []
    for name in desired:
        row = comparison.loc[comparison["variant"].eq(name)].iloc[0]
        rows.append(
            f"""
            <article class="model-card">
              <h3>{esc(name)}</h3>
              <div class="scoreline"><span>ROC-AUC</span><b>{row.oof_roc_auc:.3f}</b></div>
              <div class="scoreline"><span>PR-AUC</span><b>{row.oof_pr_auc:.3f}</b></div>
              <div class="mini-grid">
                <span>Recall <b>{row.recall_at_0_5:.3f}</b></span>
                <span>Precision <b>{row.precision_at_0_5:.3f}</b></span>
                <span>F1 <b>{row.f1_at_0_5:.3f}</b></span>
                <span>Features <b>{int(row.n_features)}</b></span>
              </div>
            </article>
            """
        )
    return "".join(rows)


def build_metrics_table(comparison: pd.DataFrame) -> str:
    cols = [
        "variant",
        "oof_roc_auc",
        "oof_pr_auc",
        "recall_at_0_5",
        "precision_at_0_5",
        "f1_at_0_5",
        "n_features",
    ]
    labels = {
        "variant": "Model",
        "oof_roc_auc": "ROC-AUC",
        "oof_pr_auc": "PR-AUC",
        "recall_at_0_5": "Recall",
        "precision_at_0_5": "Precision",
        "f1_at_0_5": "F1",
        "n_features": "# Features",
    }
    head = "".join(f"<th>{labels[c]}</th>" for c in cols)
    body = []
    for row in comparison[cols].itertuples(index=False):
        values = row._asdict()
        tds = []
        for col in cols:
            value = values[col]
            if isinstance(value, float):
                value = f"{value:.3f}"
            tds.append(f"<td>{esc(value)}</td>")
        body.append(f"<tr>{''.join(tds)}</tr>")
    return f'<table class="data-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def build_rule_priority_table(patient: pd.DataFrame) -> str:
    rows = []
    for priority in ["Low", "Medium", "High"]:
        sub = patient.loc[patient["rule_priority_v0"].eq(priority)]
        rows.append(
            f"""
            <tr>
              <td>{priority}</td>
              <td>{len(sub)}</td>
              <td>{int(sub["new_ckd_after_p0"].sum())}</td>
              <td>{pct(sub["new_ckd_after_p0"].mean()) if len(sub) else "0.0%"}</td>
            </tr>
            """
        )
    return f"""
    <table class="data-table compact">
      <thead><tr><th>Rule Priority</th><th>Patients</th><th>CKD Outcomes</th><th>Outcome Rate</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def build_confusion_matrix(comparison: pd.DataFrame) -> str:
    rows = []
    for row in comparison.itertuples(index=False):
        rows.append(
            f"""
            <article class="cm-card">
              <h3>{esc(row.variant)}</h3>
              <div class="cm-grid">
                <div><span>TN</span><b>{int(row.tn)}</b></div>
                <div><span>FP</span><b>{int(row.fp)}</b></div>
                <div><span>FN</span><b>{int(row.fn)}</b></div>
                <div><span>TP</span><b>{int(row.tp)}</b></div>
              </div>
            </article>
            """
        )
    return "".join(rows)


def build_priority_table(patient: pd.DataFrame) -> str:
    cols = [
        "priority_rank_core",
        "patient_id",
        "age",
        "sex",
        "rule_score_v0",
        "rule_priority_v0",
        "glucose_rule_missing_flag",
        "new_ckd_after_p0",
        "oof_prob_v1_2_core_technical_model",
        "oof_prob_v1_2_core_smote",
        "oof_prob_v1_2_full_tech_medication",
    ]
    labels = [
        "Rank",
        "Patient",
        "Age",
        "Sex",
        "Rule Score",
        "Rule Priority",
        "Glucose Missing",
        "Outcome",
        "Core OOF",
        "Core+SMOTE OOF",
        "Medication Experiment OOF",
    ]
    head = "".join(f"<th>{label}</th>" for label in labels)
    body = []
    for row in patient.sort_values("priority_rank_core").head(30)[cols].itertuples(index=False):
        vals = list(row)
        vals[6] = "Yes" if int(vals[6]) == 1 else "No"
        for idx in [8, 9, 10]:
            vals[idx] = f"{vals[idx] * 100:.1f}%"
        vals[7] = "New CKD" if int(vals[7]) == 1 else "No new CKD"
        body.append(f"<tr>{''.join(f'<td>{esc(v)}</td>' for v in vals)}</tr>")
    return f'<table class="data-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def build_top_coefficients(coefs: pd.DataFrame) -> str:
    variants = [
        "V1.2 Core Technical Model",
        "V1.2 Core + SMOTE",
        "V1.2 Full-Tech + Medication",
    ]
    blocks = []
    for variant in variants:
        sub = coefs.loc[coefs["variant"].eq(variant)].copy()
        sub["abs_coef"] = sub["coefficient"].abs()
        sub = sub.sort_values("abs_coef", ascending=False).head(12)
        rows = []
        for item in sub.itertuples(index=False):
            direction = "Higher priority" if item.coefficient > 0 else "Lower priority"
            rows.append(
                f"""
                <tr>
                  <td>{esc(item.feature)}</td>
                  <td>{item.coefficient:.4f}</td>
                  <td>{item.odds_ratio:.3f}</td>
                  <td>{direction}</td>
                </tr>
                """
            )
        blocks.append(
            f"""
            <article class="coef-block">
              <h3>{esc(variant)}</h3>
              <table class="data-table compact">
                <thead><tr><th>Feature</th><th>Coefficient</th><th>Odds Ratio</th><th>Direction</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table>
            </article>
            """
        )
    return "".join(blocks)


def build_leakage_summary(audit: pd.DataFrame, missingness: pd.DataFrame) -> str:
    total = len(audit)
    errors = int(audit["status"].eq("ERROR").sum())
    p_gt_0 = int(audit["uses_p_gt_0"].eq(True).sum())
    ckd_cols = int(audit["uses_ckd_column"].eq(True).sum())
    med_context = int(audit["is_medication_context"].eq(True).sum())
    dropped = int(missingness["kept_missing_lt_80pct"].eq(False).sum())
    max_period = pd.to_numeric(audit["source_period"], errors="coerce").max()
    return "".join(
        [
            metric(total, "Feature-source checks"),
            metric(errors, "Audit errors", "good" if errors == 0 else "bad"),
            metric(p_gt_0, "P > 0 feature sources", "good" if p_gt_0 == 0 else "bad"),
            metric(ckd_cols, "co_ckd feature sources", "good" if ckd_cols == 0 else "bad"),
            metric(int(max_period), "Max source period"),
            metric(dropped, "Features filtered by missingness"),
            metric(med_context, "Medication-context audit rows"),
        ]
    )


def build_html() -> str:
    pop = read_population()
    comparison = pd.read_excel(MODEL_PATH, sheet_name="summary")
    coefs = pd.read_excel(MODEL_PATH, sheet_name="coefficients_odds_ratio")
    patient = pd.read_excel(PATIENT_PATH)
    leakage = pd.read_excel(LEAKAGE_PATH)
    missingness = pd.read_excel(MISSINGNESS_PATH)

    core = comparison.loc[comparison["variant"].eq("V1.2 Core Technical Model")].iloc[0]
    smote = comparison.loc[comparison["variant"].eq("V1.2 Core + SMOTE")].iloc[0]
    full = comparison.loc[comparison["variant"].eq("V1.2 Full-Tech + Medication")].iloc[0]
    rule = comparison.loc[comparison["variant"].eq("Rule-based Score V0")].iloc[0]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HT Sentinel V1.2 - CKD Follow-up Priority Prototype</title>
<style>
:root {{
  --ink:#172326; --muted:#607276; --bg:#f4f7f7; --panel:#ffffff;
  --line:#dfe8e8; --teal:#17696f; --blue:#315f9f; --amber:#b7791f; --red:#b34339;
}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:Arial, sans-serif}}
header{{background:#0f3438;color:white;padding:32px 40px}} header h1{{margin:0 0 8px;font-size:2rem}} header p{{margin:0;color:#d9eeee}}
main{{max-width:1240px;margin:0 auto;padding:24px}} nav{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px}}
nav a{{background:white;color:var(--teal);padding:8px 12px;border:1px solid var(--line);border-radius:6px;text-decoration:none;font-weight:700}}
section{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:22px;margin-bottom:20px}}
h2{{margin:0 0 14px}} h3{{margin:0 0 10px}} .subtle{{color:var(--muted);line-height:1.45}}
.metrics{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}} .metric{{background:#eef5f5;border-radius:6px;padding:12px 14px;min-width:150px}}
.metric b{{display:block;font-size:1.65rem;color:var(--teal)}} .metric span{{display:block;color:var(--muted);font-size:.85rem}} .metric.good b{{color:#28784b}} .metric.bad b{{color:var(--red)}}
.funnel-row{{display:grid;grid-template-columns:230px 1fr 64px;gap:12px;align-items:center;margin:12px 0}}
.funnel-label span{{display:block;color:var(--muted);font-size:.85rem}} .funnel-track{{height:18px;background:#e8eeee;border-radius:9px;overflow:hidden}}
.funnel-fill{{height:100%}} .teal{{background:var(--teal)}} .blue{{background:var(--blue)}} .amber{{background:var(--amber)}} .red{{background:var(--red)}} .funnel-pct{{text-align:right;color:var(--muted)}}
.model-grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}} .model-card{{border:1px solid var(--line);border-radius:8px;padding:14px;background:#fbfdfd}}
.scoreline{{display:flex;justify-content:space-between;margin:7px 0}} .scoreline b{{color:var(--teal)}} .mini-grid{{display:grid;grid-template-columns:1fr;gap:5px;color:var(--muted);font-size:.86rem}}
.data-table{{width:100%;border-collapse:collapse;font-size:.88rem}} .data-table th{{background:#123b40;color:white;text-align:left;padding:8px;position:sticky;top:0}}
.data-table td{{border-bottom:1px solid var(--line);padding:7px;vertical-align:top}} .table-wrap{{max-height:460px;overflow:auto;border:1px solid var(--line);border-radius:8px}}
.cm-list{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}} .cm-card{{border:1px solid var(--line);border-radius:8px;padding:12px}}
.cm-grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} .cm-grid div{{background:#f2f6f6;padding:10px;border-radius:6px;text-align:center}} .cm-grid span{{display:block;color:var(--muted)}} .cm-grid b{{font-size:1.4rem}}
.coef-block{{margin:14px 0}} .compact{{font-size:.82rem}} .callout{{border-left:4px solid var(--amber);background:#fff8eb;padding:13px;margin-top:12px;line-height:1.45}}
.danger{{border-left-color:var(--red);background:#fff4f2}} @media(max-width:1000px){{.model-grid,.cm-list{{grid-template-columns:1fr 1fr}} .funnel-row{{grid-template-columns:1fr}}}} @media(max-width:680px){{.model-grid,.cm-list{{grid-template-columns:1fr}} header{{padding:24px}}}}
</style>
</head>
<body>
<header>
  <h1>HT Sentinel V1.2 - CKD Follow-up Priority Prototype</h1>
  <p>Eligible hypertension patients only. The dashboard ranks follow-up priority from out-of-fold model scores and does not diagnose CKD.</p>
</header>
<main>
<nav>
  <a href="#overview">Overview</a>
  <a href="#labels">Data & Label Check</a>
  <a href="#models">Model Comparison</a>
  <a href="#priority">Patient Priority</a>
  <a href="#limitations">Limitations</a>
</nav>

<section id="overview">
  <h2>Overview</h2>
  <div class="metrics">
    {metric(int(pop["total_ht_patients"]), "Total HT patients")}
    {metric(int(pop["ckd_before_or_at_p0_1"]), "Existing CKD before/at P0")}
    {metric(int(pop["eligible_for_new_ckd_analysis_1"]), "Eligible patients")}
    {metric(int(pop["new_ckd_after_p0_1"]), "New CKD after P0")}
    {metric(f"{core.oof_roc_auc:.3f}", "Core OOF ROC-AUC")}
    {metric(f"{smote.oof_roc_auc:.3f}", "Core+SMOTE OOF ROC-AUC")}
  </div>
  <div class="funnel">{build_funnel(pop)}</div>
  <div class="callout">
    Rule-based Score V0 is a required transparent benchmark: age >= 60 (+1), mean SBP >= 140 (+2), mean DBP >= 90 (+1), DM before/at P0 (+2), and high glucose before/at P0 (+1).
    Medium + High priority is the alert group. Glucose is not guessed when FPG and HbA1c are both missing.
  </div>
</section>

<section id="labels">
  <h2>Data & Label Check</h2>
  <p class="subtle">Labels are built from CKD period columns. Patients with any CKD before or at P0 are excluded from incident CKD modeling. P &gt; 0 columns are used only to create the outcome.</p>
  <div class="metrics">
    {build_leakage_summary(leakage, missingness)}
  </div>
  <h3>Rule-based Score V0 Priority Distribution</h3>
  {build_rule_priority_table(patient)}
  <div class="metrics">
    {metric(f"{rule.recall_at_0_5:.3f}", "Rule alert recall")}
    {metric(f"{rule.precision_at_0_5:.3f}", "Rule alert precision")}
    {metric(f"{rule.f1_at_0_5:.3f}", "Rule alert F1")}
    {metric(int(rule.rule_false_negatives_low_priority), "False negatives in Low")}
    {metric(int(rule.rule_false_positives_medium_high_priority), "False positives in Medium/High")}
    {metric(int(rule.rule_glucose_missing_n), "Glucose missing flags")}
  </div>
  <div class="callout">DM dataset, DM teacher model, <code>dm_ckd_meta</code>, combined HT+DM model, and multi-disease prediction are not used in this V1.2 dashboard.</div>
</section>

<section id="models">
  <h2>Model Comparison</h2>
  <div class="model-grid">{build_model_cards(comparison)}</div>
  <h3>Metrics</h3>
  <div class="table-wrap">{build_metrics_table(comparison)}</div>
  <h3>Confusion Matrix at 0.50 Threshold</h3>
  <div class="cm-list">{build_confusion_matrix(comparison)}</div>
  <h3>Top Coefficients / Odds Ratios</h3>
  {build_top_coefficients(coefs)}
  <div class="callout">Medication appears only in the Full-Tech + Medication experiment and should be read as treatment context, not a causal factor.</div>
</section>

<section id="priority">
  <h2>Patient Priority</h2>
  <p class="subtle">Rows are sorted by the V1.2 Core Technical Model out-of-fold probability. These are follow-up priority scores, not diagnostic probabilities.</p>
  <div class="table-wrap">{build_priority_table(patient)}</div>
</section>

<section id="limitations">
  <h2>Limitations</h2>
  <div class="callout danger">
    This is not a clinical diagnosis tool and must not be used to diagnose CKD. It is a prototype for prioritizing additional follow-up review.
  </div>
  <ul class="subtle">
    <li>Sample size is small: 92 eligible patients and 24 incident CKD outcomes.</li>
    <li>Scores are based on cross-validation out-of-fold estimates, not external validation.</li>
    <li>The 0.50 threshold is a demo threshold and is not clinically calibrated.</li>
    <li>Feature selection and missingness behavior should be revalidated before any prospective use.</li>
    <li>Medication features are treatment-context variables and should not be interpreted causally.</li>
  </ul>
  <p class="subtle">Dashboard source files: {esc(POPULATION_PATH)}, {esc(MODEL_PATH)}, {esc(PATIENT_PATH)}, {esc(MISSINGNESS_PATH)}, {esc(LEAKAGE_PATH)}.</p>
</section>
</main>
</body>
</html>"""


def main() -> int:
    stage_existing_outputs()
    report = build_html()
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
