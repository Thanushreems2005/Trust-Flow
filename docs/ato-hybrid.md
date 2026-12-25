# A15 Hybrid Logistic + Isolation Forest Study

**Purpose.** Record the A15 descriptive Study A pooled hybrid rules and Study B leave-one-scenario-out counts on Model B dev OOF rows.
**Method.** `3` time-ordered folds; logistic threshold `0.9896317955829664`; IF params `{'max_samples': 2048, 'n_estimators': 300}` on `35` features; IF alert rule `score >= q99 of each fold's training-fold anomaly scores`; R2 `lowered logistic threshold matched to union pooled alert volume`; scenario use `grouping only; never a model input`.
**Counts.** Scored rows `110,016`; positives `458`; scored ATO accounts `61`; `descriptive_only=True`.

## Gate 1: logistic OOF reproduction

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Rows | Positives | Steps | Threshold | TP | FP |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 0.341755800648 | 0.341755800648 | 0 | 0.001 | `True` | 110,016 | 458 | 803-1056 | 0.989631795583 | 150 | 150 |

## Gate 2: regenerated IF OOF PR-AUC report

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Same scheme | Applied | Passed | Recorded rows/steps | Recomputed rows/steps |
|---:|---:|---:|---:|---|---|---|---|---|
| 0.0582477336707 | 0.0943537089036 | 0.036106 | 0.001 | `False` | `False` | `None` | 146,690 / 721-1056 | 110,016 / 803-1056 |

Gate 2 note: recorded validation PR-AUC was computed on a different scheme; both values are reported and no gate is applied.

## Study A: pooled hybrid rules and R2 control

| Rule | Accounts caught (of 61) | Event precision | Alert volume | Alert rate |
|---|---:|---:|---:|---:|
| Logistic frozen threshold | 28 | 0.500000 | 300 | 0.002727 |
| Isolation Forest q99 | 27 | 0.055118 | 1,524 | 0.013853 |
| Union | 39 | 0.095210 | 1,712 | 0.015561 |
| R2 lowered logistic control | 41 | 0.122664 | 1,712 | 0.015561 |

IF-only extra ATO accounts caught: `11`. R2 threshold: `0.939223476313`.

### Actual IF alert rate per fold

| Fold | q99 threshold | Training rows | Training alert rate | Validation rows | Validation alerts | Actual validation alert rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.54812826925 | 36,674 | 0.010007 | 36,672 | 596 | 0.016252 |
| 2 | 0.54595893417 | 73,346 | 0.010007 | 36,672 | 426 | 0.011616 |
| 3 | 0.54546922146 | 110,018 | 0.010007 | 36,672 | 502 | 0.013689 |

## Study B: leave-one-scenario-out counts

| Held-out scenario | Scored ATO accounts | Logistic caught | IF caught | Union caught |
|---|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 1 | 3 | 3 |
| `ato_low_and_slow` | 6 | 0 | 3 | 3 |
| `ato_mixed` | 10 | 10 | 6 | 10 |
| `ato_off_hours` | 8 | 1 | 2 | 3 |
| `ato_transaction_type_deviation` | 8 | 0 | 3 | 3 |
| `ato_unfamiliar_recipient` | 9 | 4 | 4 | 5 |
| `ato_velocity_burst` | 11 | 8 | 7 | 9 |

## Frozen artifact hashes

| Artifact | Path | SHA-256 before | SHA-256 after | Expected | Unchanged |
|---|---|---|---|---|---|
| Model A XGBoost | `models/model_a/final_xgboost.joblib` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic | `models/model_b/final_logistic.joblib` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |
| Model B Isolation Forest | `models/model_b/if_final.joblib` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `True` |

## Limits

- simulated data
- dev OOF only; Model B test steps 1057-1560 are never scored
- 6-11 attacked accounts per scenario so counts are unstable
- descriptive only; no pass/fail rule
- no tuning
- no test claim
- scenario rows are removed from training but features may carry shared history
