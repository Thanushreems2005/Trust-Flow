# Graph Ablation Results
**Purpose.** Record the A8b validation-only graph-layer ablation for the pre-registered Model A XGBoost and Model B logistic estimators, plus the descriptive secondary estimators.
**Inputs.** Frozen feature tables and `dev_selection.json` settings under `data/` and `models/` (read-only); frozen joblibs are hashed but never written.
**Outputs.** `docs/graph-ablation-raw.json` and this markdown, generated from that JSON.
**How to run.** `.venv\Scripts\python.exe -m src.ablation.step_run_graph_ablation`
**Used by.** The A8b graph-ablation record and the final report.
**Rule.** Relative PR-AUC drop >= 0.05 and a paired 24-step-block bootstrap 95% CI (2000 resamples, seed 2026) excludes 0 -> `graph supported`; CI includes 0 -> `graph not supported`; else `INCONCLUSIVE`.

## Dropped graph features (6)
- `recipient_in_degree_24h`
- `recipient_in_degree_total`
- `recipient_in_degree_this_step`
- `recipient_distinct_senders_total`
- `recipient_age_steps`
- `recipient_burst_ratio`

## Reproduction gate

| Model | Estimator | Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed |
|---|---|---:|---:|---:|---:|---|
| Model A | XGBoost | 0.543330 | 0.543330 | 0.000000 | 0.001000 | `True` |
| Model B | logistic | 0.341756 | 0.341756 | 0.000000 | 0.001000 | `True` |

## Results

### Model A — holdout validation steps 501-620

| Estimator | Role | Rows | Positives | Features full→ablated | Full PR-AUC | Ablated PR-AUC | Delta PR-AUC | Relative drop | Full ROC-AUC | Ablated ROC-AUC |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| xgboost | primary | 86,155 | 1,286 | 27→21 | 0.543330 | 0.387186 | +0.156143 | 0.287382 | 0.930816 | 0.871046 |
| logistic | secondary | 86,155 | 1,286 | 27→21 | 0.248365 | 0.126820 | +0.121545 | 0.489382 | 0.850325 | 0.820171 |

| Estimator | 95% CI low | 95% CI high | Bootstrap resamples | Seed | Rule |
|---|---:|---:|---:|---:|---|
| xgboost | 0.139385 | 0.188290 | 2000 | 2026 | `graph supported` |
| logistic | 0.089134 | 0.174850 | 2000 | 2026 | `graph supported` |

### Model B — 3 time-ordered OOF folds via time_ordered_folds

| Estimator | Role | Rows | Positives | Features full→ablated | Full PR-AUC | Ablated PR-AUC | Delta PR-AUC | Relative drop | Full ROC-AUC | Ablated ROC-AUC |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| logistic | primary | 110,016 | 458 | 35→29 | 0.341756 | 0.317517 | +0.024238 | 0.070923 | 0.859222 | 0.841593 |
| xgboost | secondary | 110,016 | 458 | 35→29 | 0.162309 | 0.125004 | +0.037305 | 0.229839 | 0.775428 | 0.769933 |

| Estimator | 95% CI low | 95% CI high | Bootstrap resamples | Seed | Rule |
|---|---:|---:|---:|---:|---|
| logistic | -0.001499 | 0.047434 | 2000 | 2026 | `graph not supported` |
| xgboost | 0.008142 | 0.074254 | 2000 | 2026 | `graph supported` |

## Artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| Model A XGBoost (`models/model_a/final_xgboost.joblib`) | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic (`models/model_b/final_logistic.joblib`) | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |

## Limits

- M2 velocity features may compensate for removed graph features so a small drop is not proof graph is useless.
- recipient_* features are a simple graph proxy, not a graph model.
- validation only, test never scored.
- Model B OOF has 458 positives in 61 accounts so CIs are wide.
