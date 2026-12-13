# CKD Risk Monitor (HT Sentinel) — BDI Hackathon 2026

A prototype that ranks **hypertension patients** for follow-up on possible future
**chronic kidney disease (CKD)**. Built for the BDI Young Innovator Hackathon 2026
(Health & EMR track).

> This is a hackathon prototype for prioritising follow-up. It is **not** a CKD
> diagnosis tool and is not meant for clinical use.

![HT Sentinel workflow](docs/workflow.png)

## The problem

Doctors see many hypertension patients, and some of them later develop CKD.
The goal was to use the information available **at the time hypertension is first
recorded** to decide which patients should get extra kidney follow-up first.

## What I did

I was the **team leader**: I set the project direction and made the key decisions,
led the data analysis, and built the risk calculator.

**1. Leakage-safe labels**
- Each patient's timeline is aligned to the hypertension onset period (P0).
- Patients who already had CKD at or before P0 are removed (8 of 100), leaving 92.
- Target = **new CKD after P0** (24 positive, 68 negative).
- Predictors use only data from P0 or earlier. A leakage audit checks every feature
  for future periods and CKD columns (`results/leakage_audit.xlsx`).

**2. Features**
- Built from 8 vital signs and 17 lab tests: summaries per period, temporal
  trends and derived values, plus comorbidities.
- Features with 80% or more missing values are dropped (`results/feature_missingness.xlsx`).

**3. Model comparison** — stratified 5-fold cross-validation, out-of-fold scores:

| Model | OOF ROC AUC | OOF PR AUC | Recall @ alert |
|---|---:|---:|---:|
| **Rule-based Score V0** | 0.624 | 0.400 | **0.708** |
| V1 Minimal Baseline (logistic regression) | 0.525 | 0.276 | 0.000 |
| V1.2 Core Technical Model | 0.594 | 0.400 | 0.000 |
| V1.2 Core + SMOTE | 0.627 | 0.421 | 0.542 |
| V1.2 Full-Tech + Medication | 0.651 | 0.458 | 0.542 |
| V1.2 SimpleImputer Benchmark | 0.598 | 0.381 | 0.000 |

![Model comparison](docs/model_comparison.png)

**4. Risk calculator (Rule-based Score V0)**

| Rule | Points |
|---|---:|
| Age ≥ 60 | 1 |
| Mean systolic BP ≥ 140 (at or before P0) | 2 |
| Mean diastolic BP ≥ 90 (at or before P0) | 1 |
| Diabetes at or before P0 | 2 |
| High glucose at or before P0 | 1 |

Score 0–2 = Low, 3–5 = Medium, 6–7 = High. Medium or High raises an alert.

## Result

The simple rule-based score caught **71% (17 of 24)** of the patients who later
developed CKD. It is easy for clinicians to explain and check. With only 92
eligible patients, the machine-learning models did not clearly beat it, so the
team chose the simpler, explainable score for the prototype.

## Limitations

- Small sample (92 patients, 24 positive), so results vary a lot between folds.
- One sampled dataset, with no external validation.
- Many lab values are missing.

## Repository contents

| File | Purpose |
|---|---|
| `gen_report.py` | Main pipeline: labels, features, leakage audit, model comparison |
| `build_v1_2_dashboard.py` | Builds the HTML dashboard from the pipeline outputs |
| `docs/` | Workflow diagram and model comparison chart |
| `results/model_comparison.xlsx` | Summary, per-fold metrics and coefficients |
| `results/population_summary.xlsx` | Cohort counts |
| `results/feature_missingness.xlsx` | Missing rate per feature |
| `results/leakage_audit.xlsx` | Leakage check for every feature |

## Data

The hackathon dataset is **not included** in this repository. Outputs that list
individual patients (risk tables and the HTML report) are also left out.

To reproduce, put the hackathon file at
`data/data_dictionary_hypertension_example.xlsx` (sheet `data`), then run:

```bash
pip install -r requirements.txt
python gen_report.py
python build_v1_2_dashboard.py
```

## Tech stack

Python, pandas, NumPy, scikit-learn (logistic regression, IterativeImputer,
StratifiedKFold), imbalanced-learn (SMOTE).
