# IEEE-CIS validation results (Round I3a)

This document records the validation-only development results for the frozen
IEEE-CIS external-validation protocol in `docs/ieee-cis-validation-spec.md`
(sections 1-15 and the amendments). It is a separate thesis table and is never
pooled with the PaySim or synthetic ATO results.

The test window was not scored. Every result below uses only the frozen train and
validation windows. The guarded test run remains a later, single-use step.

## Protocol actually run

- Feature root: `data/features/ieee_cis` (frozen Round I2 tables).
- Labels: `data/external/ieee_cis/train_transaction.csv`, read by
  `src/models/ieee_cis/step01_load_tables.py` in bounded chunks and filtered to
  the requested windows. The test labels were never loaded.
- Train: `TransactionDT` 24 to 3,081; 438,125 rows; 15,364 positives.
- Validation: `TransactionDT` 3,081 to 3,736; 75,560 rows; 2,617 positives.
- Validation prevalence: 0.034635.
- Do-nothing accuracy: 0.965365; random PR-AUC baseline: 0.034635.
- Drop rule: constant-on-train and all-NaN-on-train columns only.
- Grids: the frozen section 10 grids, with `class_weight=None`,
  `max_iter=2000`, and `scale_pos_weight=1.0`.
- Selection rule: highest validation PR-AUC.
- Threshold rule: validation precision at least 0.50 with maximum recall; when
  unreachable, the maximum-F1 fallback is recorded.

Commands:

```powershell
# Full validation-only development run.
.venv\Scripts\python.exe -m src.models.ieee_cis.step02_develop_models --stage dev

# Reuse already frozen estimators and finish diagnostics after an interrupted run.
.venv\Scripts\python.exe -m src.models.ieee_cis.step02_develop_models `
  --stage dev --configs primary --diagnostics-only
```

The primary and sensitivity configurations were selected by their validation
runs, and their diagnostics were completed with `--diagnostics-only` after those
runs stopped at the saved-estimator audit. The frozen estimator files were reused
unchanged. The secondary configuration completed in one run. The audit bug that
interrupted the first two runs is covered by a regression test.

## Feature scope

| Configuration | Entity key | Manifest features | Kept features | Dropped on train |
|---|---|---:|---:|---|
| primary | `card1|card2|card3|card4|card5|card6` | 66 | 66 | none |
| sensitivity_c | `card1` | 66 | 66 | none |
| secondary_vendor | primary + vendor | 443 | 441 | vendor `M4` (all-NaN), `V107` (constant) |

The dropped vendor `M4` is the vendor column named `M4`, not the M4 graph layer.
The feature-name audit found no forbidden exact names and no target-like
substrings in any kept matrix or saved estimator. `card1`-`card6`,
`TransactionID`, `TransactionDT`, `isFraud`, and identity device strings are
absent from every model matrix.

## Validation results

### Primary: TrustFlow layers only

| Estimator | Selected settings | PR-AUC | ROC-AUC | Recall@50% precision | Recall@20% precision | Threshold | Threshold rule |
|---|---|---:|---:|---:|---:|---:|---|
| Logistic | `C=0.01` | 0.1418 | 0.7475 | n/a | 0.2675 | 0.148908 | max F1 (50% precision unreachable) |
| XGBoost | `n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `subsample=1.0`, `colsample_bytree=1.0`, `min_child_weight=5` | 0.1924 | 0.8054 | 0.0313 | 0.4150 | 0.495502 | precision>=0.50 (max recall) |
| Isolation Forest | `n_estimators=500`, `max_samples=0.5`, `contamination=0.01` | 0.0632 | 0.6813 | 0.0034 | 0.0061 | 0.548384 | precision>=0.50 (max recall) |

Confusion matrix at the frozen threshold:

| Estimator | TP | FP | FN | TN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 699 | 2,766 | 1,918 | 70,177 | 0.2017 | 0.2671 |
| XGBoost | 82 | 82 | 2,535 | 72,861 | 0.5000 | 0.0313 |
| Isolation Forest | 9 | 9 | 2,608 | 72,934 | 0.5000 | 0.0034 |

The XGBoost selection hit the upper edge for `max_depth`, `learning_rate`,
`subsample`, `colsample_bytree`, and `min_child_weight`; `n_estimators=300` was
interior. The logistic selection hit the lower edge of `C`. These edge hits are
recorded as grid-edge flags in the frozen JSON and are not retuned here.

### Sensitivity: candidate C entity key

The sensitivity run changes only the entity proxy, from key A to `card1`.

| Estimator | Selected settings | PR-AUC | ROC-AUC | Recall@50% precision | Recall@20% precision | Threshold | Threshold rule |
|---|---|---:|---:|---:|---:|---:|---|
| Logistic | `C=1.0` | 0.1375 | 0.7473 | n/a | 0.2381 | 0.146104 | max F1 (50% precision unreachable) |
| XGBoost | `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=5` | 0.2017 | 0.8123 | 0.0443 | 0.4062 | 0.384993 | precision>=0.50 (max recall) |
| Isolation Forest | `n_estimators=500`, `max_samples=0.5`, `contamination=0.01` | 0.0644 | 0.6828 | n/a | 0.0057 | 0.366873 | max F1 (50% precision unreachable) |

Confusion matrix at the frozen threshold:

| Estimator | TP | FP | FN | TN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 715 | 3,043 | 1,902 | 69,900 | 0.1903 | 0.2732 |
| XGBoost | 116 | 116 | 2,501 | 72,827 | 0.5000 | 0.0443 |
| Isolation Forest | 1,391 | 14,974 | 1,226 | 57,969 | 0.0850 | 0.5315 |

The sensitivity XGBoost selection score was 0.2057; the frozen refit recorded
0.2017. The difference is retained in the artifacts: the selection score is the
grid evidence, while the frozen validation metrics are the refit that produced
the saved estimator.

### Secondary: vendor features

The vendor run adds C1-C14, D1-D15, M1-M9, and V1-V339. It is reported separately
and is not a replacement for the primary model.

| Estimator | Selected settings | PR-AUC | ROC-AUC | Recall@50% precision | Recall@20% precision | Threshold | Threshold rule |
|---|---|---:|---:|---:|---:|---:|---|
| Logistic | `C=1.0` | 0.3704 | 0.8371 | 0.3072 | 0.5480 | 0.242562 | precision>=0.50 (max recall) |
| XGBoost | `n_estimators=500`, `max_depth=6`, `learning_rate=0.1`, `subsample=1.0`, `colsample_bytree=0.8`, `min_child_weight=1` | 0.5310 | 0.8989 | 0.5059 | 0.7379 | 0.130792 | precision>=0.50 (max recall) |
| Isolation Forest | `n_estimators=200`, `max_samples=0.5`, `contamination=0.01` | 0.1333 | 0.7231 | 0.0134 | 0.2075 | 0.408697 | precision>=0.50 (max recall) |

Confusion matrix at the frozen threshold:

| Estimator | TP | FP | FN | TN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 804 | 804 | 1,813 | 72,139 | 0.5000 | 0.3072 |
| XGBoost | 1,324 | 1,324 | 1,293 | 71,619 | 0.5000 | 0.5059 |
| Isolation Forest | 35 | 35 | 2,582 | 72,908 | 0.5000 | 0.0134 |

The vendor run shows a large validation lift over the primary run, but the
vendor columns are masked and uninterpretable. It answers only whether the
anonymous columns add predictive signal.

## Diagnostic checks

### Label shuffle

Train labels were permuted with seeds 0-9 and each frozen supervised
configuration was retrained. The unchanged validation window was scored.

| Configuration | Estimator | Mean validation ROC-AUC | Population std |
|---|---|---:|---:|
| primary | Logistic | 0.4859 | 0.0633 |
| primary | XGBoost | 0.4540 | 0.0322 |
| sensitivity_c | Logistic | 0.4866 | 0.0653 |
| sensitivity_c | XGBoost | 0.4529 | 0.0422 |
| secondary_vendor | Logistic | 0.4794 | 0.0351 |
| secondary_vendor | XGBoost | 0.4221 | 0.0386 |

All shuffled means are near chance, so the validation signal is not produced by
a label leak in the fitted feature matrix.

### Layer ablation (primary only)

| Feature set | Features | Logistic PR-AUC | Logistic ROC-AUC | XGBoost PR-AUC | XGBoost ROC-AUC |
|---|---:|---:|---:|---:|---:|
| M1 | 27 | 0.1383 | 0.7368 | 0.1586 | 0.7870 |
| M1+M2 | 49 | 0.1407 | 0.7419 | 0.1776 | 0.7987 |
| M1+M2+M3 | 57 | 0.1413 | 0.7416 | 0.1802 | 0.8002 |
| M1+M2+M3+M4 | 66 | 0.1418 | 0.7475 | 0.1924 | 0.8054 |

The graph layer adds the largest XGBoost increment. The logistic model is
nearly flat across the cumulative sets.

### Drop-top feature (primary XGBoost)

The largest-gain feature was `addr2__87`. Refitting the selected XGBoost
settings without it changed validation PR-AUC from 0.1924 to 0.1913
(delta -0.0011) and ROC-AUC from 0.8054 to 0.8035 (delta -0.0019). No single
feature explains the result.

## Artifacts

Per configuration, `models/ieee_cis/<config>/` holds:

- `frozen_logistic.json` and `frozen_logistic.joblib`.
- `frozen_xgboost.json` and `frozen_xgboost.joblib`.
- `frozen_isolation_forest.json` and `frozen_isolation_forest.joblib`.
- `dev_result.json`, including candidates, selection scores, thresholds,
  confusion matrices, shuffles, ablations, and the saved-estimator feature audit.

The combined `models/ieee_cis/dev_results.json` contains all three
configurations. `models/ieee_cis/dev_runs.jsonl` records the run entries. Every
estimator JSON records the SHA-256 of its joblib file, the feature order, the
selected settings, the threshold rule, and grid-edge flags.

## What was not done

- The validation test window was not loaded, scored, or used for any choice.
- No final guarded run was started.
- No block-bootstrap test interval was computed.
- No single-feature AUC scan or time-slice stability table is included in this
  round; those remain later leak-check diagnostics.
- The PaySim and synthetic ATO pipelines were not changed or retuned.

## Known limits

- The entity is a proxy. `card1` alone and the six-card key can merge or split
  real customers.
- The data is card-not-present e-commerce from one period, not P2P transfers.
- The vendor columns are masked, so the secondary result is not feature-level
  interpretable.
- `R_emaildomain` coverage is low, and its missingness may itself correlate with
  the label.
- The split is temporal, so drift is part of the result.
- The XGBoost grid is large and reached several grid edges; the selected settings
  are frozen for this protocol and are not evidence of a global optimum.
