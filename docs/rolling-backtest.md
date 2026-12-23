# Rolling-Origin Backtest Results
**Purpose.** Record the A10 validation-only rolling-origin backtest for Model A with XGBoost as the primary estimator and logistic as the secondary estimator.
**Inputs.** Frozen Model A feature tables and labels via the frozen loader (`TRANSFER`/`CASH_OUT` rows only), `models/model_a/dev_selection.json` features and hyperparameters, and the frozen XGBoost joblib for hashing; all `data/` and `models/` paths are read-only.
**Outputs.** `docs/rolling-backtest-raw.json` and this markdown, generated from that JSON; all rolling models are fit in memory only.
**How to run.** `.venv\Scripts\python.exe -m src.backtest.step_run_rolling_backtest`
**Used by.** The A10 rolling-origin backtest record and the final audit report.
**Descriptive only.** `descriptive_only=True`; no decision rule is applied.
**Setup.** Model Model A; `27` frozen features; window ends `320, 380, 440, 500, 560`; width `60` steps.
**Row selection.** TRANSFER and CASH_OUT rows only via the frozen Model A loader.

## Reproduction gate (frozen split)

| Model | Estimator | Rows | Positives | Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Model A | XGBoost | 86,155 | 1,286 | 0.543330 | 0.543330 | 0.000000 | 0.001000 | `True` |

## Results

### XGBoost — primary

| T | Train steps | Train rows | Train positives | Validation steps | Validation rows | Validation positives | Eval steps | Eval rows | Eval positives | Threshold | Threshold rule |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---|
| 320 | 1-260 | 1,568,265 | 2,925 | 261-320 | 350,578 | 684 | 321-380 | 496,922 | 628 | 0.996222 | `precision>=0.50 (max recall)` |
| 380 | 1-320 | 1,918,843 | 3,609 | 321-380 | 496,922 | 628 | 381-440 | 208,365 | 712 | 0.984437 | `precision>=0.50 (max recall)` |
| 440 | 1-380 | 2,415,765 | 4,237 | 381-440 | 208,365 | 712 | 441-500 | 21,649 | 612 | 0.982594 | `precision>=0.50 (max recall)` |
| 500 | 1-440 | 2,624,130 | 4,949 | 441-500 | 21,649 | 612 | 501-560 | 43,020 | 624 | 0.922332 | `precision>=0.50 (max recall)` |
| 560 | 1-500 | 2,645,779 | 5,561 | 501-560 | 43,020 | 624 | 561-620 | 43,135 | 662 | 0.957282 | `precision>=0.50 (max recall)` |

| T | Eval PR-AUC | Eval ROC-AUC | Precision | Recall | Eval alert rate | Validation alert rate | Alert-rate ratio | Eval base rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 0.264454 | 0.914847 | 0.857143 | 0.143312 | 0.000211 | 0.001358 | 0.155625 | 0.001264 |
| 380 | 0.584452 | 0.944080 | 0.543478 | 0.561798 | 0.003532 | 0.000708 | 4.986532 | 0.003417 |
| 440 | 0.576072 | 0.937364 | 0.587156 | 0.418301 | 0.020139 | 0.004017 | 5.013580 | 0.028269 |
| 500 | 0.568006 | 0.939574 | 0.376460 | 0.671474 | 0.025872 | 0.036584 | 0.707192 | 0.014505 |
| 560 | 0.524007 | 0.918368 | 0.345000 | 0.625378 | 0.027820 | 0.016179 | 1.719541 | 0.015347 |

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| eval_pr_auc | 0.264454 | 0.503398 | 0.584452 |
| eval_roc_auc | 0.914847 | 0.930847 | 0.944080 |
| eval_precision | 0.345000 | 0.541847 | 0.857143 |
| eval_recall | 0.143312 | 0.484053 | 0.671474 |
| eval_alert_rate | 0.000211 | 0.015515 | 0.027820 |
| validation_alert_rate | 0.000708 | 0.011769 | 0.036584 |
| alert_rate_ratio | 0.155625 | 2.516494 | 5.013580 |
| eval_base_rate | 0.001264 | 0.012560 | 0.028269 |

### logistic — secondary

| T | Train steps | Train rows | Train positives | Validation steps | Validation rows | Validation positives | Eval steps | Eval rows | Eval positives | Threshold | Threshold rule |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---|
| 320 | 1-260 | 1,568,265 | 2,925 | 261-320 | 350,578 | 684 | 321-380 | 496,922 | 628 | 0.825687 | `max F1 (50% precision unreachable)` |
| 380 | 1-320 | 1,918,843 | 3,609 | 321-380 | 496,922 | 628 | 381-440 | 208,365 | 712 | 0.906506 | `max F1 (50% precision unreachable)` |
| 440 | 1-380 | 2,415,765 | 4,237 | 381-440 | 208,365 | 712 | 441-500 | 21,649 | 612 | 0.988479 | `precision>=0.50 (max recall)` |
| 500 | 1-440 | 2,624,130 | 4,949 | 441-500 | 21,649 | 612 | 501-560 | 43,020 | 624 | 0.878630 | `precision>=0.50 (max recall)` |
| 560 | 1-500 | 2,645,779 | 5,561 | 501-560 | 43,020 | 624 | 561-620 | 43,135 | 662 | 0.981888 | `precision>=0.50 (max recall)` |

| T | Eval PR-AUC | Eval ROC-AUC | Precision | Recall | Eval alert rate | Validation alert rate | Alert-rate ratio | Eval base rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 0.009678 | 0.828833 | 0.013366 | 0.402866 | 0.038090 | 0.039555 | 0.962983 | 0.001264 |
| 380 | 0.200594 | 0.870100 | 0.139485 | 0.365169 | 0.008946 | 0.017701 | 0.505387 | 0.003417 |
| 440 | 0.371080 | 0.849084 | 0.897959 | 0.071895 | 0.002263 | 0.000941 | 2.406173 | 0.028269 |
| 500 | 0.246105 | 0.853981 | 0.310345 | 0.331731 | 0.015504 | 0.017553 | 0.883303 | 0.014505 |
| 560 | 0.275887 | 0.841807 | 0.515789 | 0.074018 | 0.002202 | 0.002882 | 0.764086 | 0.015347 |

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| eval_pr_auc | 0.009678 | 0.220669 | 0.371080 |
| eval_roc_auc | 0.828833 | 0.848761 | 0.870100 |
| eval_precision | 0.013366 | 0.375389 | 0.897959 |
| eval_recall | 0.071895 | 0.249136 | 0.402866 |
| eval_alert_rate | 0.002202 | 0.013401 | 0.038090 |
| validation_alert_rate | 0.000941 | 0.015726 | 0.039555 |
| alert_rate_ratio | 0.505387 | 1.104387 | 2.406173 |
| eval_base_rate | 0.001264 | 0.012560 | 0.028269 |

## Artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| model_a_xgboost (`models/model_a/final_xgboost.joblib`) | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |

## Limits

- 5 windows of 60 steps.
- only dev data.
- simulated data.
- windows overlap training history.
- not a test of the frozen model.
