# Graph Leave-One-Out Ablation Results
**Purpose.** Record the A9 validation-only leave-one-out ablation over the six M4 graph features for the pre-registered primary estimators, Model A XGBoost and Model B logistic.
**Inputs.** Frozen feature tables and `dev_selection.json` settings under `data/` and `models/` (read-only); frozen joblibs are hashed but never written; `docs/graph-ablation-raw.json` supplies the copied drop-all-six comparison row.
**Outputs.** `docs/graph-loo-raw.json` and this markdown, generated from that JSON.
**How to run.** `.venv\Scripts\python.exe -m src.ablation.step_run_graph_loo`
**Used by.** The A9 graph-LOO record and the final audit report.
**Descriptive only.** `descriptive_only=True`; no new pass/fail rule is applied to the LOO rows.
**Bootstrap.** Paired 24-step-block bootstrap 95% CI (2000 resamples, seed 2026).

## Leave-one-out graph features (6)
- `recipient_in_degree_24h`
- `recipient_in_degree_total`
- `recipient_in_degree_this_step`
- `recipient_distinct_senders_total`
- `recipient_age_steps`
- `recipient_burst_ratio`

## Reproduction gate

| Model | Estimator | Rows | Positives | Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Model A | XGBoost | 86,155 | 1,286 | 0.543330 | 0.543330 | 0.000000 | 0.001000 | `True` |
| Model B | logistic | 110,016 | 458 | 0.341756 | 0.341756 | 0.000000 | 0.001000 | `True` |

## Results

### Model A xgboost — holdout validation steps 501-620

| Reference | Role | Features | Rows | Positives | Full PR-AUC | Full ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Full model | primary | 27 | 86,155 | 1,286 | 0.543330 | 0.930816 |

| Removed feature | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC | Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recipient_in_degree_24h` | 27→26 | 0.533501 | 0.932071 | 0.009828 | 0.018089 | 0.000735 | 0.021406 |
| `recipient_in_degree_total` | 27→26 | 0.533683 | 0.930199 | 0.009646 | 0.017754 | 0.000058 | 0.015847 |
| `recipient_in_degree_this_step` | 27→26 | 0.543419 | 0.932286 | -0.000089 | -0.000165 | -0.003242 | 0.001874 |
| `recipient_distinct_senders_total` | 27→26 | 0.534069 | 0.932269 | 0.009261 | 0.017045 | 0.001561 | 0.012064 |
| `recipient_age_steps` | 27→26 | 0.555996 | 0.936722 | -0.012666 | -0.023312 | -0.020742 | 0.009292 |
| `recipient_burst_ratio` | 27→26 | 0.542319 | 0.930824 | 0.001011 | 0.001860 | -0.009017 | 0.009363 |

### Drop-all-six comparison (copied from `docs/graph-ablation-raw.json`)

| Comparison | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC | Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |
|---|---:|---:|---:|---:|---:|---:|---:|
| drop all 6 | 27→21 | 0.387186 | 0.871046 | 0.156143 | 0.287382 | 0.139385 | 0.188290 |

### Model B logistic — 3 time-ordered OOF folds via time_ordered_folds

| Reference | Role | Features | Rows | Positives | Full PR-AUC | Full ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Full model | primary | 35 | 110,016 | 458 | 0.341756 | 0.859222 |

| Removed feature | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC | Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recipient_in_degree_24h` | 35→34 | 0.342269 | 0.859813 | -0.000513 | -0.001502 | -0.001105 | -0.000030 |
| `recipient_in_degree_total` | 35→34 | 0.342792 | 0.860567 | -0.001036 | -0.003031 | -0.001918 | -0.000152 |
| `recipient_in_degree_this_step` | 35→34 | 0.341351 | 0.858796 | 0.000405 | 0.001185 | -0.000200 | 0.001137 |
| `recipient_distinct_senders_total` | 35→34 | 0.339942 | 0.856594 | 0.001814 | 0.005308 | -0.001134 | 0.005011 |
| `recipient_age_steps` | 35→34 | 0.321458 | 0.836819 | 0.020298 | 0.059392 | -0.001893 | 0.040487 |
| `recipient_burst_ratio` | 35→34 | 0.335504 | 0.851398 | 0.006252 | 0.018292 | -0.002924 | 0.015707 |

### Drop-all-six comparison (copied from `docs/graph-ablation-raw.json`)

| Comparison | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC | Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |
|---|---:|---:|---:|---:|---:|---:|---:|
| drop all 6 | 35→29 | 0.317517 | 0.841593 | 0.024238 | 0.070923 | -0.001499 | 0.047434 |

## Artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| Model A XGBoost (`models/model_a/final_xgboost.joblib`) | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic (`models/model_b/final_logistic.joblib`) | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |

## Limits

- LOO understates features that substitute for each other.
- Model A validation has about 5 blocks so CIs are rough.
- recipient_age_steps may proxy time.
- validation only.
