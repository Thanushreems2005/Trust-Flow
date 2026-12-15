# IEEE-CIS results (Rounds I3a and I3b)

This document records the validation-only development results and the guarded
final test results for the frozen IEEE-CIS external-validation protocol in
`docs/ieee-cis-validation-spec.md` (sections 1-15 and the amendments). It is a
separate thesis table and is never pooled with the PaySim or synthetic ATO
results.

The test window was scored exactly once per configuration after the frozen
estimators and validation thresholds passed the pre-final gates. No test result
was used to choose a feature, setting, threshold, or configuration. The primary
configuration is the headline; the secondary vendor configuration is a
separate, non-interpretable signal check.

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

## Final guarded test results

The final stage used the nine frozen estimators without refitting. Every test
window has 76,855 rows and 2,682 positives (prevalence 0.034897); the do-nothing
accuracy is 0.965103 and the random PR-AUC baseline is 0.034897. The test steps
run from 3,736 to 4,391. The three final commands were:

```powershell
.venv\Scripts\python.exe -m src.models.ieee_cis.step03_final_stage --stage final --configs primary
.venv\Scripts\python.exe -m src.models.ieee_cis.step03_final_stage --stage final --configs sensitivity_c
.venv\Scripts\python.exe -m src.models.ieee_cis.step03_final_stage --stage final --configs secondary_vendor
```

Each configuration has exactly one `final_runs.jsonl` entry. Re-running
`primary` without `--force` was refused before the test window was loaded; the
guard log still had one entry. `--force` was not used.

### Test ranking and threshold metrics

The validation-chosen threshold is applied unchanged. The threshold rule shown
is the validation rule, not a test-time guarantee.

| Configuration | Estimator | Test PR-AUC (95% block CI) | Test ROC-AUC (95% block CI) | Recall@50% precision | Recall@20% precision | Threshold | Validation threshold rule |
|---|---|---|---:|---:|---:|---:|---|
| primary | Logistic | 0.1472 (0.1258-0.1707) | 0.7542 (0.7318-0.7747) | 0.0030 | 0.2949 | 0.148908 | max F1 (50% precision unreachable) |
| primary | XGBoost | 0.1210 (0.0933-0.1662) | 0.7830 (0.7614-0.8027) | 0.0060 | 0.0104 | 0.495502 | precision>=0.50 (max recall) |
| primary | Isolation Forest | 0.0573 (0.0480-0.0694) | 0.6749 (0.6503-0.6975) | n/a | n/a | 0.548384 | precision>=0.50 (max recall) |
| sensitivity_c | Logistic | 0.1454 (0.1226-0.1713) | 0.7553 (0.7352-0.7741) | 0.0026 | 0.2912 | 0.146104 | max F1 (50% precision unreachable) |
| sensitivity_c | XGBoost | 0.1252 (0.0966-0.1720) | 0.7918 (0.7716-0.8106) | 0.0011 | 0.0030 | 0.384993 | precision>=0.50 (max recall) |
| sensitivity_c | Isolation Forest | 0.0580 (0.0494-0.0690) | 0.6772 (0.6550-0.6994) | n/a | n/a | 0.366873 | max F1 (50% precision unreachable) |
| secondary_vendor | Logistic | 0.1616 (0.1103-0.2903) | 0.8142 (0.7863-0.8365) | n/a | 0.5127 | 0.242562 | precision>=0.50 (max recall) |
| secondary_vendor | XGBoost | 0.4955 (0.4527-0.5370) | 0.8864 (0.8756-0.8952) | 0.4851 | 0.7021 | 0.130792 | precision>=0.50 (max recall) |
| secondary_vendor | Isolation Forest | 0.0903 (0.0681-0.1248) | 0.7314 (0.7083-0.7524) | n/a | n/a | 0.408697 | precision>=0.50 (max recall) |

Block-bootstrap intervals use whole time blocks, 2,000 resamples, and seed
2026. Primary and secondary use 24-step blocks (28 blocks); sensitivity uses
12-step blocks (55 blocks). The sensitivity entity key changes the block width
and therefore the interval, so cross-configuration interval widths are not
directly comparable.

The primary XGBoost test PR-AUC (0.1210) is below primary logistic (0.1472),
while its test ROC-AUC is higher (0.7830 versus 0.7542). The primary XGBoost
validation precision at its threshold was 0.5000, but test precision was 0.0968
at the same threshold. Threshold transfer is therefore the largest observed
failure, not a refit or a test-time tuning choice. The secondary XGBoost test
PR-AUC (0.4955) remains well above its random baseline, but the vendor columns
are masked and cannot support feature-level interpretation.

### Test confusion matrix and threshold performance

Accuracy is included only as a diagnostic; the do-nothing accuracy is higher
than every model's test accuracy.

| Configuration | Estimator | TP | FP | FN | TN | Precision | Recall | Accuracy (diagnostic) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| primary | Logistic | 774 | 2,987 | 1,908 | 71,186 | 0.2058 | 0.2886 | 0.9363 |
| primary | XGBoost | 69 | 644 | 2,613 | 73,529 | 0.0968 | 0.0257 | 0.9576 |
| primary | Isolation Forest | 7 | 926 | 2,675 | 73,247 | 0.0075 | 0.0026 | 0.9531 |
| sensitivity_c | Logistic | 785 | 3,198 | 1,897 | 70,975 | 0.1971 | 0.2927 | 0.9337 |
| sensitivity_c | XGBoost | 113 | 612 | 2,569 | 73,561 | 0.1559 | 0.0421 | 0.9586 |
| sensitivity_c | Isolation Forest | 1,600 | 17,942 | 1,082 | 56,231 | 0.0819 | 0.5966 | 0.7525 |
| secondary_vendor | Logistic | 886 | 2,379 | 1,796 | 71,794 | 0.2714 | 0.3304 | 0.9457 |
| secondary_vendor | XGBoost | 1,405 | 1,856 | 1,277 | 72,317 | 0.4308 | 0.5239 | 0.9592 |
| secondary_vendor | Isolation Forest | 64 | 1,504 | 2,618 | 72,669 | 0.0408 | 0.0239 | 0.9464 |

### Seven-day time slices

Each cell is `PR-AUC / ROC-AUC`. Slice ids are global from the first training
step, using 168-step (seven-day) buckets. Validation has five slices (18-22);
test has four (22-25). Validation slice 22 is partial (1,687 rows, 92 positives)
because validation ends mid-slice; test slice 22 is a full slice beginning at the
test boundary. Test slice rows are 18,124 / 21,038 / 19,941 / 17,752 and
positives are 473 / 729 / 733 / 747.

| Configuration | Estimator | V18 | V19 | V20 | V21 | V22 |
|---|---|---|---|---|---|---|
| primary | Logistic | 0.1658 / 0.7512 | 0.1504 / 0.7532 | 0.1174 / 0.7200 | 0.1394 / 0.7597 | 0.2818 / 0.7838 |
| primary | XGBoost | 0.2195 / 0.8226 | 0.2162 / 0.8090 | 0.1528 / 0.7827 | 0.1767 / 0.8026 | 0.3204 / 0.8380 |
| primary | Isolation Forest | 0.0697 / 0.6885 | 0.0641 / 0.6863 | 0.0531 / 0.6527 | 0.0729 / 0.6939 | 0.1068 / 0.7175 |
| sensitivity_c | Logistic | 0.1652 / 0.7534 | 0.1457 / 0.7513 | 0.1142 / 0.7211 | 0.1312 / 0.7586 | 0.2552 / 0.7799 |
| sensitivity_c | XGBoost | 0.2331 / 0.8204 | 0.2240 / 0.8128 | 0.1631 / 0.7967 | 0.1813 / 0.8153 | 0.3321 / 0.8367 |
| sensitivity_c | Isolation Forest | 0.0706 / 0.6893 | 0.0659 / 0.6869 | 0.0529 / 0.6500 | 0.0763 / 0.7013 | 0.1101 / 0.7201 |
| secondary_vendor | Logistic | 0.3972 / 0.8476 | 0.3726 / 0.8564 | 0.3174 / 0.8212 | 0.3716 / 0.8247 | 0.5505 / 0.8545 |
| secondary_vendor | XGBoost | 0.5877 / 0.9072 | 0.5416 / 0.9097 | 0.4515 / 0.8746 | 0.5221 / 0.9030 | 0.7214 / 0.9170 |
| secondary_vendor | Isolation Forest | 0.1350 / 0.7062 | 0.1350 / 0.7148 | 0.1092 / 0.7283 | 0.1558 / 0.7373 | 0.2614 / 0.7722 |

| Configuration | Estimator | T22 | T23 | T24 | T25 |
|---|---|---|---|---|---|
| primary | Logistic | 0.1176 / 0.7259 | 0.1468 / 0.7633 | 0.1661 / 0.7414 | 0.1648 / 0.7773 |
| primary | XGBoost | 0.1197 / 0.7704 | 0.1059 / 0.7910 | 0.1147 / 0.7675 | 0.2116 / 0.7978 |
| primary | Isolation Forest | 0.0441 / 0.6249 | 0.0520 / 0.6580 | 0.0577 / 0.6688 | 0.0938 / 0.7314 |
| sensitivity_c | Logistic | 0.1142 / 0.7246 | 0.1454 / 0.7652 | 0.1625 / 0.7439 | 0.1647 / 0.7777 |
| sensitivity_c | XGBoost | 0.1298 / 0.7732 | 0.1094 / 0.7996 | 0.1336 / 0.7793 | 0.2069 / 0.8080 |
| sensitivity_c | Isolation Forest | 0.0461 / 0.6306 | 0.0523 / 0.6587 | 0.0582 / 0.6706 | 0.0954 / 0.7330 |
| secondary_vendor | Logistic | 0.2546 / 0.8035 | 0.1517 / 0.8029 | 0.1142 / 0.7876 | 0.4148 / 0.8561 |
| secondary_vendor | XGBoost | 0.3968 / 0.8796 | 0.4594 / 0.8772 | 0.5461 / 0.8882 | 0.5559 / 0.8983 |
| secondary_vendor | Isolation Forest | 0.0617 / 0.6956 | 0.0849 / 0.7310 | 0.0813 / 0.7245 | 0.1883 / 0.7589 |

The test slices are not independent samples; they are a stability diagnostic.
The primary XGBoost test PR-AUC ranges from 0.1059 to 0.2116, and the secondary
XGBoost test PR-AUC rises from 0.3968 to 0.5559 across the test period.

### Single-feature AUC scan

The scan covers the 66 frozen features for primary and sensitivity and 441
features for secondary, on train and validation only. Rows with non-finite
values are excluded; constant features score 0.5. The flag thresholds are
AUC>=0.90 (high) or AUC<=0.10 (low). No feature was flagged in any
configuration or window.

- Primary/sensitivity maximum: `ProductCD__C` 0.6379 on train and 0.6379 on
  validation; minimum: `R_emaildomain__missing` 0.3433 on train and 0.3332 on
  validation.
- Secondary maximum: `V258` 0.7454 on train and 0.7443 on validation; minimum:
  `D5` 0.2527 on train and 0.2633 on validation.

The scan is a univariate leak screen, not a causal or feature-importance result.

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
- `final_runs.jsonl`, the append-only final-stage guard entry.
- `final_metrics.json`, including test metrics, baselines, thresholds, frozen
  settings, and estimator SHA-256 values.
- `final_bootstrap.json`, including whole-block intervals and block summaries.
- `final_time_slices.json`, including validation and test seven-day slices.
- `single_feature_auc.json`, including train and validation scans.
- `test_scores_logistic.npz`, `test_scores_xgboost.npz`, and
  `test_scores_isolation_forest.npz`, each storing `TransactionID`,
  `event_sequence`, `step`, `label`, `score`, `config`, and `estimator`.

The combined `models/ieee_cis/dev_results.json` contains all three
configurations. `models/ieee_cis/dev_runs.jsonl` records the development run
entries. Every estimator JSON records the SHA-256 of its joblib file, the feature
order, the selected settings, the threshold rule, and grid-edge flags.

## What was not done

- The test window was not used to choose a feature, setting, threshold, or
  configuration.
- No estimator was refitted and no threshold was recalibrated after test access.
- No `--force` run was made and no test window was scored a second time.
- The vendor result was not interpreted at feature level.
- The PaySim and synthetic ATO pipelines were not changed or retuned.
- No IEEE-CIS result was pooled with the PaySim or synthetic ATO results.

## Known limits

- Threshold transfer is weak. Primary XGBoost validation precision 0.5000 became
  test precision 0.0968; primary Isolation Forest test precision was 0.0075;
  sensitivity Isolation Forest test precision was 0.0819. The thresholds are
  frozen validation choices, not test-calibrated operating points.
- Accuracy is not a useful headline under 3.49% prevalence; every model's test
  accuracy is below the 0.965103 do-nothing baseline.
- The primary XGBoost test PR-AUC is below primary logistic despite a higher
  validation PR-AUC and a higher test ROC-AUC. This is evidence of ranking and
  threshold instability, not a reason to select a model on test.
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
- The block bootstrap has only 28 blocks for primary/secondary and 55 for
  sensitivity. The intervals are conditional on the realized test window and
  do not represent independent customer samples.

## Disclosures

1. All estimators use the frozen section 10 grids. Logistic uses
   `class_weight=None` and `max_iter=2000`; XGBoost uses `scale_pos_weight=1.0`;
   median imputation and standardisation are fit on train only.
2. The selected XGBoost settings hit grid edges for several hyperparameters.
   They are the protocol's frozen choices, not evidence of a global optimum.
3. The sensitivity XGBoost selection score was 0.2057 and the frozen refit
   validation score was 0.2017. The selection grid used `n_jobs=1` through a
   partial factory and the frozen refit used the default `n_jobs=-1`; the exact
   numerical cause was not logged, so attributing the difference to thread count
   is an assumption.
4. The primary logistic threshold used the maximum-F1 fallback because 50%
   validation precision was unreachable.
5. Isolation Forest contamination changes the threshold and flag rate but not
   the ranking of anomaly scores. Its threshold precision did not transfer to
   test.
6. Window labels are hour steps derived from `TransactionDT`; a 168-step slice is
   seven days, not a calendar week with a timezone.
7. Vendor columns are masked. The secondary result answers whether they add
   predictive signal, not which vendor field causes the signal.
8. The entity is a proxy. The six-card key and the `card1`-only key can merge or
   split real customers.
9. The 17.3% M4 coverage figure is graph M4 usable-edge coverage on validation,
   not the vendor column named M4. Vendor M4 is missing for all 590,540 rows and
   was dropped. Masked vendor missingness may itself be predictive for retained
   columns.
10. Low `R_emaildomain` coverage means its missingness indicator may itself
    correlate with the label; this is a data-quality limit.
11. The data covers one card-not-present period of about 182 days. Temporal
    drift is part of the result.
12. The three configurations were declared before any test scoring. Each was
    scored exactly once, the primary configuration is the headline, and no
    configuration was selected using test results.
