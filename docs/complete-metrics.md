# Complete Metrics

> computed from saved test scores and frozen thresholds; reporting only, no selection; accuracy is not used to rank because do-nothing scores within 0.5 points of every model

**Purpose.** Report complete binary classification metrics at frozen validation thresholds for all nine estimator/dataset combinations, plus one all-negative do-nothing row per dataset, as a reporting-only table without model selection.
**Inputs.** Saved test score archives under `models/model_a/`, `models/model_b/`, and `models/ieee_cis/primary/`; frozen thresholds and recorded metrics in `models/model_a/final_results.json`, `models/model_a/if_final_results.json`, `models/model_b/final_results.json`, `models/model_b/if_final_results.json`, `models/ieee_cis/primary/dev_result.json`, and `models/ieee_cis/primary/final_metrics.json`; and recorded Model A/B bootstrap intervals in `models/hardening/bootstrap_ci.json`. No file under `data/` or `models/` is modified, and no model is refit or rescored.
**Outputs.** This document and `docs/complete-metrics-raw.json`. The raw JSON contains metrics, counts, thresholds, and copied confidence intervals only; it contains no row-level data and no `event_sequence`, `step`, `label`, or `score` arrays.
**How to run.** `.venv\Scripts\python.exe -m src.models.step_report_complete_metrics`. The unit checks run with `.venv\Scripts\python.exe -m unittest tests.test_complete_metrics -v`.
**Used by.** The thesis complete-metrics table and the reporting audit of saved test-score artifacts.

A row is flagged when its saved test score is greater than or equal to the frozen validation threshold. Confidence intervals are copied from the recorded source JSON files and are not recomputed. Model A/B intervals use the 24-step primary blocks from `models/hardening/bootstrap_ci.json`; IEEE-CIS primary intervals use the 24-step blocks recorded in `models/ieee_cis/primary/final_metrics.json`. PR-AUC and ROC-AUC point values are likewise copied from the recorded artifacts without recomputation.

Accuracy is `(TP + TN) / rows`, precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, specificity is `TN / (TN + FP)`, F1 is `2TP / (2TP + FP + FN)`, balanced accuracy is `(recall + specificity) / 2`, and MCC is `(TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`. Zero-denominator precision is reported as `NaN`; zero-denominator MCC returns `NaN` by formula, except that the do-nothing row uses the required baseline convention MCC `0`. The do-nothing row predicts no positives, so its accuracy is `1 - prevalence`, its balanced accuracy is `0.5`, its precision is `NaN`, and its count cells satisfy `TP + FP + FN + TN = rows`; its PR-AUC is shown as the observed prevalence baseline and its ROC-AUC as the constant-score `0.5` baseline, neither with a recorded CI. Markdown cells display six decimal places; `docs/complete-metrics-raw.json` retains full precision.

## Model A

| Estimator | Threshold | TP | FP | FN | TN | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | MCC | PR-AUC (95% CI) | ROC-AUC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Do nothing | n/a | 0 | 0 | 1366 | 37109 | 0.964496 | NaN | 0.000000 | 1.000000 | 0.000000 | 0.500000 | 0.000000 | 0.035504 (n/a) | 0.500000 (n/a) |
| XGBoost | 0.976367 | 630 | 465 | 736 | 36644 | 0.968785 | 0.575342 | 0.461201 | 0.987469 | 0.511987 | 0.724335 | 0.499304 | 0.606705 [0.517744, 0.777989] | 0.934965 [0.872455, 0.947425] |
| Logistic | 0.981426 | 180 | 123 | 1186 | 36986 | 0.965978 | 0.594059 | 0.131772 | 0.996685 | 0.215698 | 0.564229 | 0.268924 | 0.374500 [0.271700, 0.593080] | 0.844725 [0.807815, 0.858580] |
| Isolation Forest | 0.696288 | 0 | 0 | 1366 | 37109 | 0.964496 | NaN | 0.000000 | 1.000000 | 0.000000 | 0.500000 | NaN | 0.097093 [0.059997, 0.225884] | 0.707158 [0.670878, 0.732043] |

## Model B

| Estimator | Threshold | TP | FP | FN | TN | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | MCC | PR-AUC (95% CI) | ROC-AUC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Do nothing | n/a | 0 | 0 | 951 | 208495 | 0.995459 | NaN | 0.000000 | 1.000000 | 0.000000 | 0.500000 | 0.000000 | 0.004541 (n/a) | 0.500000 (n/a) |
| XGBoost | 0.730016 | 9 | 1 | 942 | 208494 | 0.995498 | 0.900000 | 0.009464 | 0.999995 | 0.018730 | 0.504729 | 0.092035 | 0.152422 [0.105467, 0.212202] | 0.826729 [0.794037, 0.860965] |
| Logistic | 0.989632 | 194 | 44 | 757 | 208451 | 0.996176 | 0.815126 | 0.203996 | 0.999789 | 0.326325 | 0.601892 | 0.406661 | 0.350295 [0.269095, 0.430764] | 0.900834 [0.872033, 0.925785] |
| Isolation Forest | 0.651707 | 36 | 38 | 915 | 208457 | 0.995450 | 0.486486 | 0.037855 | 0.999818 | 0.070244 | 0.518836 | 0.134769 | 0.071770 [0.044839, 0.105379] | 0.750465 [0.716875, 0.779916] |

## IEEE-CIS primary

| Estimator | Threshold | TP | FP | FN | TN | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | MCC | PR-AUC (95% CI) | ROC-AUC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Do nothing | n/a | 0 | 0 | 2682 | 74173 | 0.965103 | NaN | 0.000000 | 1.000000 | 0.000000 | 0.500000 | 0.000000 | 0.034897 (n/a) | 0.500000 (n/a) |
| XGBoost | 0.495502 | 69 | 644 | 2613 | 73529 | 0.957621 | 0.096774 | 0.025727 | 0.991318 | 0.040648 | 0.508522 | 0.032628 | 0.121033 [0.093345, 0.166235] | 0.782954 [0.761420, 0.802748] |
| Logistic | 0.148908 | 774 | 2987 | 1908 | 71186 | 0.936309 | 0.205796 | 0.288591 | 0.959729 | 0.240261 | 0.624160 | 0.211238 | 0.147166 [0.125768, 0.170750] | 0.754187 [0.731779, 0.774654] |
| Isolation Forest | 0.548384 | 7 | 926 | 2675 | 73247 | 0.953146 | 0.007503 | 0.002610 | 0.987516 | 0.003873 | 0.495063 | -0.016548 | 0.057317 [0.048039, 0.069447] | 0.674881 [0.650326, 0.697530] |
