# Model results: Model A and Model B

This document records the F4/F5 modelling protocol and the final test results. Features are read from the frozen F3 tables; the feature code package is `src/feature_engineering/`. Labels are joined only at modelling time. No generator, raw data file, state-engine file, or feature table is modified by this stage.

## Protocol

### Branches and artifacts

- Work is done on branch `models`, created from `feat-engine`.
- The `models/` artifact directory is gitignored. It holds fitted estimators, metric JSON, run logs, and final-stage logs.
- No model or threshold is tuned on the test window.

### Environment

- Python virtual environment: `.venv`.
- Pinned modelling dependencies: `scikit-learn==1.7.2`, `xgboost==3.4.1`.
- `scikit-learn==1.10.0` wheels are blocked from loading on the development machine by the local Application Control policy, so the pipeline is pinned to the working `1.7.2` build. The modelling code uses stable `scikit-learn` APIs that are unchanged between these versions.
- Deterministic seed: `0`.
- XGBoost uses a fixed `random_state=0`.

### Model A: PaySim recipient risk

- Source table: `data/raw/PS_20174392719_1491204439457_log.csv`.
- Feature tables: `data/features/model_a/m1_transaction.csv` through `m4_graph.csv`; all 35 manifest features are candidates.
- Row scope: `TRANSFER` and `CASH_OUT` only, because those are the only PaySim types containing fraud.
- Label: raw `isFraud`, joined by `event_sequence`, where `event_sequence` is the zero-based raw row index.
- Windows by raw `step`:
  - train: steps 1-500.
  - validation: steps 501-620.
  - test: steps 621-743, scored exactly once by a final run.
- Target: `isFraud`.
- Feature rejection: a column is dropped when it is constant on TRAIN or all-NaN on TRAIN. The dropped-column list is printed by `step01`/`step03` and recorded below.
- Forbidden inputs everywhere: `isFlaggedFraud`, all four balance columns, `nameOrig`, `nameDest`, and every label/audit column.
- Balance columns are used only by the clearly labelled Model A balance ablation in `step04`; that ablation is not a deployable model.

### Model B: synthetic_ato account takeover

- Source table: `data/synthetic_ato/synthetic_ato_transactions.csv`.
- Feature tables: `data/features/model_b/m1_transaction.csv` through `m4_graph.csv`; all 35 manifest features are used.
- Label: raw `isATO`, joined by `event_sequence`.
- Training window: raw `window == "validation"`, steps 721-1056. The history window has zero positives and is not used for fitting.
- Test window: raw `window == "test"`, steps 1057-1560, scored exactly once by a final run.
- Negatives: every row with `isATO == 0` in the window, including lookalike rows.
- Lookalikes are not removed from training or test; they are only reported separately after scoring.
- Forbidden inputs: `ato_scenario`, `dataset_source`, `account_compromised`, `ato_signals`, `isFraud`, `isFlaggedFraud`, `window`, `step`, `event_sequence`, and every name/balance column.

### Estimators

Every model has two estimators:

1. Logistic regression:
   - Median imputation fitted only on the training window.
   - Standard scaling fitted only on the training window.
   - `class_weight="balanced"`.
2. XGBoost:
   - Native NaN handling.
   - `scale_pos_weight` computed from the training window only.
   - No resampling.

### Hyperparameter selection

- Model B uses three time-ordered expanding folds inside steps 721-1056 (`TimeSeriesSplit(n_splits=3)`).
- Model A selects on the single chronological validation window, steps 501-620.
- Selection metric: mean PR-AUC across the folds for Model B; validation PR-AUC for Model A.
- The candidate grids are small and fixed; they are listed in the training scripts and in the results appendix.
- The selected configuration is frozen before the final run.

### Decision threshold

The threshold is chosen on validation scores only:

- Model A uses scores on the separate validation window, steps 501-620.
- Model B has no later labelled window before test, so it uses time-ordered out-of-fold scores from the three expanding folds inside steps 721-1056.
- If some threshold reaches precision >= 0.50, choose the threshold with the maximum recall among those qualifying thresholds.
- Otherwise choose the maximum-F1 threshold.
- The rule actually used is stored with every model's results.
- The frozen threshold is applied to the test window without further tuning.

### Required test metrics

For each model and estimator, the final test report includes:

- PR-AUC / average precision.
- ROC-AUC.
- Recall at 50% precision on the test scores.
- Recall at 20% precision on the test scores.
- Confusion matrix at the validation-chosen threshold.
- Do-nothing baseline: accuracy = 1 - positive rate.
- Random PR-AUC baseline: positive rate.
- Positive counts for train, validation, and test.

Model B also reports:

- Seven per-scenario test results: ROC-AUC of that scenario's positives against all negatives, and recall at the chosen threshold.
- False-positive rate on lookalike rows, defined by `ato_scenario` starting with `legitimate_`.
- Comparison against the seed-2026 logistic references recorded in `docs/synthetic-ato-baseline.md`.

### Leak and sanity checks

Each trained model reports:

1. Label-shuffle check: shuffle the training labels, retrain XGBoost with the same settings, and score the unchanged validation data. Model A scores the validation window; Model B scores time-ordered out-of-fold rows. ROC-AUC should not move toward 1.0.
2. Top 15 XGBoost feature importances by gain.
3. Single-feature train scan: best-direction ROC-AUC for each feature; any AUC above 0.95 is flagged.
4. Time-split printout with step ranges, row counts, and positive counts.

### Ablations

Run in `step04` only:

- Model B layer ablation:
  - M1.
  - M1+M2.
  - M1+M2+M3.
  - M1+M2+M3+M4.
- Model A layer ablation:
  - M1.
  - M1+M4.
- Model A balance ablation:
  - Adds `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` from the raw PaySim file by raw row index.
  - Labelled: "ablation, not a deployable model, balance columns are forbidden inputs".
  - Reports the PR-AUC and ROC-AUC gap versus the no-balance model.

All ablations use the same folds, estimators, and threshold rule as their parent model. They are diagnostic and are never selected for deployment.

### Final-run guard

- `--stage dev` may run repeatedly and only touches train/validation data.
- `--stage final` runs the test window once with all choices frozen.
- A second `--stage final` for the same model refuses to run unless `--force` is supplied.
- Every final run is appended to `models/<model>/final_runs.jsonl` with a UTC timestamp and the exact command line.

### Commands

```powershell
# Loader sanity check.
python -m src.models.step01_load_training_tables --model a
python -m src.models.step01_load_training_tables --model b

# Development runs (train and validation only).
python -m src.models.step02_train_model_b --stage dev
python -m src.models.step03_train_model_a --stage dev

# Frozen test runs (once each).
python -m src.models.step02_train_model_b --stage final
python -m src.models.step03_train_model_a --stage final

# Ablations.
python -m src.models.step04_ablations

# Isolation Forest development and frozen test runs.
python -m src.models.step05_isolation_forest_model_b --stage dev
python -m src.models.step06_isolation_forest_model_a --stage dev
python -m src.models.step05_isolation_forest_model_b --stage final
python -m src.models.step06_isolation_forest_model_a --stage final

# Leak hardening.
python -m src.models.step07_leak_hardening
```

### Planned models

- Model A: XGBoost is compared against Isolation Forest; logistic regression stays an optional baseline.
- Model B: Isolation Forest is the primary unsupervised model, with the supervised models as a labelled reference. Reason: ATO labels are rare in practice.
- Isolation Forest fits without labels. Hyperparameters are chosen on validation data only, and the test window is scored once with the final-run guard.

### Isolation Forest protocol

- Model B fits on the history window, steps 1-720, with zero labels in the fit.
- Model A fits on the train window, steps 1-500, with labels ignored.
- NaN values are filled with fit-window medians: history for Model B and train for Model A.
- Candidate grid: `n_estimators` in `{100, 300}` and `max_samples` in `{256, 2048}`.
- Candidate selection uses validation PR-AUC only.
- Anomaly score is `-score_samples`, so larger values mean more anomalous.
- The decision threshold uses the same validation rule as the supervised models: 50% precision with max recall, falling back to max F1 when 50% precision is unreachable.
- Each Isolation Forest test run uses a separate guard log at `models/<model>/if_final_runs.jsonl`.
- Final per-row test scores are saved for the hardening step at `models/<model>/if_final_test_scores.npz`.

## Results

### Run ledger

- Model A final run: `models/model_a/final_runs.jsonl` contains exactly one final entry.
- Model B final run: `models/model_b/final_runs.jsonl` contains exactly one final entry.
- Model A Isolation Forest final run: `models/model_a/if_final_runs.jsonl` contains exactly one final entry.
- Model B Isolation Forest final run: `models/model_b/if_final_runs.jsonl` contains an aborted final attempt and the forced rerun that produced the saved results. The first attempt stopped after the guard at the lookalike-audit string step, before any result was saved; the frozen model, threshold, and feature set did not change.
- Ablation artifact: `models/ablations/results.json`.
- Hardening artifact: `models/hardening/results.json`.
- All model artifacts are under the gitignored `models/` directory.

### Time splits and label counts

| Model | Window | Steps | Rows | Positives |
|---|---|---:|---:|---:|
| Model A | train | 1-500 | 2,645,779 | 5,561 |
| Model A | validation | 501-620 | 86,155 | 1,286 |
| Model A | test | 621-743 | 38,475 | 1,366 |
| Model B | history (not fitted) | 1-720 | 319,680 | 0 |
| Model B | train (raw validation) | 721-1056 | 146,690 | 609 |
| Model B | test | 1057-1560 | 209,446 | 951 |

### Frozen selections

| Model | Estimator | Selected setting | Threshold | Threshold rule | Validation PR-AUC | Validation ROC-AUC |
|---|---|---|---:|---|---:|---:|
| Model A | logistic | `C=0.01` | 0.981426 | precision >= 0.50 (max recall) | 0.2484 | 0.8503 |
| Model A | XGBoost | `max_depth=5`, `learning_rate=0.05`, `n_estimators=300` | 0.976367 | precision >= 0.50 (max recall) | 0.5433 | 0.9308 |
| Model B | logistic | `C=0.1` | 0.989632 | precision >= 0.50 (max recall) | 0.3418 | 0.8592 |
| Model B | XGBoost | `max_depth=5`, `learning_rate=0.05`, `n_estimators=300` | 0.730016 | precision >= 0.50 (max recall) | 0.1623 | 0.7754 |

Model A validation scores come from a model fitted on steps 1-500 and scored on steps 501-620. Model B validation scores are out-of-fold scores inside steps 721-1056.

### Model A: dropped columns

Eight of the 35 manifest features were dropped on TRAIN, leaving 27 inputs:

| Column | Reason |
|---|---|
| `type_CASH_IN` | constant on train |
| `type_DEBIT` | constant on train |
| `type_PAYMENT` | constant on train |
| `has_history` | constant on train |
| `amount_to_prior_median` | all-NaN on train |
| `new_recipient_flag` | constant on train |
| `rare_type_flag` | all-NaN on train |
| `off_hours_surprisal` | all-NaN on train |

### Model A: final test results

Test window: steps 621-743, 38,475 rows, 1,366 fraud positives (3.5504%). Do-nothing accuracy is 0.964496; random PR-AUC is 0.035504.

| Estimator | PR-AUC | ROC-AUC | Recall @50%P | Recall @20%P | Threshold | TP | FP | FN | TN | Accuracy @threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.3745 | 0.8447 | 0.4114 | 0.6574 | 0.981426 | 180 | 123 | 1,186 | 36,986 | 0.9660 |
| XGBoost | 0.6067 | 0.9350 | 0.6801 | 0.8551 | 0.976367 | 630 | 465 | 736 | 36,644 | 0.9688 |

At the frozen validation threshold, test precision is 0.5941 for logistic and 0.5753 for XGBoost.

### Model B: final test results

Test window: steps 1057-1560, 209,446 rows, 951 ATO positives (0.4541%). Do-nothing accuracy is 0.995459; random PR-AUC is 0.004541.

| Estimator | PR-AUC | ROC-AUC | Recall @50%P | Recall @20%P | Threshold | TP | FP | FN | TN | Accuracy @threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.3503 | 0.9008 | 0.3197 | 0.4911 | 0.989632 | 194 | 44 | 757 | 208,451 | 0.9962 |
| XGBoost | 0.1524 | 0.8267 | 0.1230 | 0.2208 | 0.730016 | 9 | 1 | 942 | 208,494 | 0.9955 |

At the frozen validation threshold, test precision is 0.8151 for logistic and 0.9000 for XGBoost.

### Model B: per-scenario test results

| Scenario | Positives | Logistic ROC-AUC | Logistic recall | XGBoost ROC-AUC | XGBoost recall | Seed-2026 logistic ref | Logistic delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ato_velocity_burst` | 205 | 0.9458 | 0.3024 | 0.7885 | 0.0146 | 0.8728 | +0.0730 |
| `ato_amount_deviation` | 119 | 0.8910 | 0.0084 | 0.8688 | 0.0000 | 0.8958 | -0.0048 |
| `ato_unfamiliar_recipient` | 178 | 0.9641 | 0.3034 | 0.9251 | 0.0225 | 0.9679 | -0.0038 |
| `ato_transaction_type_deviation` | 88 | 0.8680 | 0.0000 | 0.8065 | 0.0000 | 0.8563 | +0.0117 |
| `ato_off_hours` | 84 | 0.8092 | 0.0000 | 0.6697 | 0.0000 | 0.7543 | +0.0549 |
| `ato_low_and_slow` | 88 | 0.6352 | 0.0114 | 0.7182 | 0.0000 | 0.6287 | +0.0065 |
| `ato_mixed` | 189 | 0.9784 | 0.4021 | 0.8787 | 0.0106 | 0.9321 | +0.0463 |

Lookalike false-positive rate at the frozen threshold:

| Estimator | Lookalike rows | Flagged | FPR |
|---|---:|---:|---:|
| logistic | 1,140 | 29 | 0.0254 |
| XGBoost | 1,140 | 0 | 0.0000 |

### Leak and sanity checks

- Label-shuffle XGBoost ROC-AUC: Model A 0.4154, Model B 0.4116. Both are below 0.5, not near 1.0. A label shortcut would push the shuffled-label score toward 1.0.
- Single-feature train scan: zero features above the 0.95 flag threshold for either model. The strongest single features are `recipient_in_degree_total` at 0.7698 for Model A and `off_hours_surprisal` at 0.7279 for Model B.
- Time-split counts are listed above and match the loader.

### Top 15 XGBoost importances by gain

| Rank | Model A feature | Gain | Model B feature | Gain |
|---:|---|---:|---|---:|
| 1 | `type_CASH_OUT` | 19,123.7 | `sender_tx_count_this_step` | 1,564.0 |
| 2 | `recipient_in_degree_total` | 15,113.7 | `off_hours_surprisal` | 1,133.8 |
| 3 | `recipient_distinct_senders_total` | 10,135.7 | `new_recipient_flag` | 1,131.9 |
| 4 | `hour_of_day` | 7,066.9 | `sender_steps_since_last_tx` | 844.4 |
| 5 | `amount` | 4,064.8 | `amount_to_prior_median` | 724.4 |
| 6 | `type_TRANSFER` | 3,690.7 | `rare_type_flag` | 520.2 |
| 7 | `log_amount` | 2,608.7 | `sender_amount_sum_1` | 477.1 |
| 8 | `recipient_in_degree_24h` | 2,186.1 | `sender_prior_count` | 441.8 |
| 9 | `day_of_week` | 1,772.2 | `sender_distinct_recipients_1` | 418.5 |
| 10 | `recipient_burst_ratio` | 1,309.5 | `sender_distinct_recipients_168` | 411.0 |
| 11 | `recipient_age_steps` | 1,298.3 | `day_of_week` | 389.3 |
| 12 | `recipient_in_degree_this_step` | 1,117.0 | `sender_distinct_recipients_6` | 384.8 |
| 13 | `sender_steps_since_last_tx` | 648.0 | `sender_tx_count_1` | 361.9 |
| 14 | `sender_amount_sum_168` | 546.1 | `recipient_age_steps` | 354.5 |
| 15 | `sender_amount_sum_24` | 78.4 | `recipient_in_degree_total` | 335.6 |

### Model B layer ablation

| Layers | Estimator | Features | PR-AUC | ROC-AUC | Recall @50%P | Delta PR vs full | Delta ROC vs full |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | logistic | 9 | 0.0064 | 0.6062 | NaN | -0.3439 | -0.2946 |
| M1 | XGBoost | 9 | 0.0056 | 0.5684 | NaN | -0.1468 | -0.2583 |
| M1+M2 | logistic | 25 | 0.2416 | 0.8141 | 0.2387 | -0.1087 | -0.0867 |
| M1+M2 | XGBoost | 25 | 0.1337 | 0.7947 | 0.1094 | -0.0188 | -0.0321 |
| M1+M2+M3 | logistic | 29 | 0.3487 | 0.9016 | 0.3186 | -0.0016 | +0.0008 |
| M1+M2+M3 | XGBoost | 29 | 0.2294 | 0.8786 | 0.1882 | +0.0770 | +0.0519 |
| M1+M2+M3+M4 | logistic | 35 | 0.3503 | 0.9008 | 0.3197 | 0.0000 | 0.0000 |
| M1+M2+M3+M4 | XGBoost | 35 | 0.1524 | 0.8267 | 0.1230 | 0.0000 | 0.0000 |

The NaN recall cells mean 50% precision was unreachable for that layer/estimator on the validation scores.

### Model A layer ablation

| Layers | Estimator | Features | PR-AUC | ROC-AUC | Recall @50%P | Delta PR vs full | Delta ROC vs full |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | logistic | 6 | 0.2496 | 0.8112 | 0.1208 | -0.1249 | -0.0335 |
| M1 | XGBoost | 6 | 0.4659 | 0.8831 | 0.3602 | -0.1408 | -0.0519 |
| M1+M4 | logistic | 12 | 0.3809 | 0.8453 | 0.4231 | +0.0064 | +0.0006 |
| M1+M4 | XGBoost | 12 | 0.6022 | 0.9349 | 0.6772 | -0.0045 | -0.0001 |
| M1+M2+M3+M4 (full) | logistic | 27 | 0.3745 | 0.8447 | 0.4114 | 0.0000 | 0.0000 |
| M1+M2+M3+M4 (full) | XGBoost | 27 | 0.6067 | 0.9350 | 0.6801 | 0.0000 | 0.0000 |

### Model A balance-only ablation

**ablation, not a deployable model, balance columns are forbidden inputs**

This diagnostic adds `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` from the raw PaySim file by raw row index. No other model, split, threshold, or result uses these columns.

| Estimator | Features | Test PR-AUC | Test ROC-AUC | Gap PR vs no-balance | Gap ROC vs no-balance |
|---|---:|---:|---:|---:|---:|
| logistic | 31 | 0.7842 | 0.9735 | +0.4097 | +0.1288 |
| XGBoost | 31 | 0.9908 | 0.9996 | +0.3841 | +0.0646 |

The large gap confirms that raw balances are a forbidden shortcut for this dataset and must not be deployable inputs.

### Isolation Forest frozen selections

| Model | Fit window | Features | `n_estimators` | `max_samples` | Threshold | Threshold rule | Validation PR-AUC | Validation ROC-AUC |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Model A | train steps 1-500 | 27 | 100 | 2048 | 0.696288 | precision >= 0.50 (max recall) | 0.0435 | 0.7616 |
| Model B | history steps 1-720 | 35 | 300 | 2048 | 0.651707 | precision >= 0.50 (max recall) | 0.0582 | 0.7281 |

Model B validation scores come from the history-fitted forest scored on steps 721-1056. Model A validation scores come from the train-fitted forest scored on steps 501-620. Labels are not used in either fit.

### Isolation Forest median fills

| Feature | Model A train median | Model B history median |
|---|---:|---:|
| `amount` | 171486.140625 | 4858.100098 |
| `log_amount` | 12.052263 | 8.488608 |
| `amount_to_prior_median` | not used | 0.998119 |
| `type_CASH_IN` | not used | 0.000000 |
| `type_CASH_OUT` | 1.000000 | 0.000000 |
| `type_DEBIT` | not used | 0.000000 |
| `type_PAYMENT` | not used | 1.000000 |
| `type_TRANSFER` | 0.000000 | 0.000000 |
| `hour_of_day` | 16.000000 | 12.000000 |
| `day_of_week` | 2.000000 | 3.000000 |
| `sender_prior_count` | 0.000000 | 80.000000 |
| `has_history` | not used | 1.000000 |
| `sender_tx_count_1` | 0.000000 | 0.000000 |
| `sender_amount_sum_1` | 0.000000 | 0.000000 |
| `sender_distinct_recipients_1` | 0.000000 | 0.000000 |
| `sender_tx_count_6` | 0.000000 | 2.000000 |
| `sender_amount_sum_6` | 0.000000 | 8101.160156 |
| `sender_distinct_recipients_6` | 0.000000 | 2.000000 |
| `sender_tx_count_24` | 0.000000 | 5.000000 |
| `sender_amount_sum_24` | 0.000000 | 30307.070312 |
| `sender_distinct_recipients_24` | 0.000000 | 5.000000 |
| `sender_tx_count_168` | 0.000000 | 36.000000 |
| `sender_amount_sum_168` | 0.000000 | 205772.968750 |
| `sender_distinct_recipients_168` | 0.000000 | 15.000000 |
| `sender_tx_count_this_step` | 0.000000 | 0.000000 |
| `sender_steps_since_last_tx` | 121.000000 | 2.000000 |
| `new_recipient_flag` | not used | 0.000000 |
| `rare_type_flag` | not used | 0.000000 |
| `off_hours_surprisal` | not used | 2.548328 |
| `recipient_in_degree_24h` | 1.000000 | 14.000000 |
| `recipient_in_degree_total` | 5.000000 | 166.000000 |
| `recipient_in_degree_this_step` | 0.000000 | 0.000000 |
| `recipient_distinct_senders_total` | 5.000000 | 49.000000 |
| `recipient_age_steps` | 78.000000 | 355.000000 |
| `recipient_burst_ratio` | 0.500000 | 0.961194 |

"not used" means the feature is absent from that model's kept feature set.

### Model A: Isolation Forest test results

Test window: steps 621-743, 38,475 rows, 1,366 fraud positives. The test threshold is the frozen validation threshold. The 50% and 20% precision recall cells are NaN because neither precision level is reachable on the test scores.

| PR-AUC | ROC-AUC | Recall @50%P | Recall @20%P | Threshold | TP | FP | FN | TN | Accuracy @threshold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0971 | 0.7072 | NaN | NaN | 0.696288 | 0 | 0 | 1,366 | 37,109 | 0.9645 |

### Model B: Isolation Forest test results

Test window: steps 1057-1560, 209,446 rows, 951 ATO positives. The test threshold is the frozen validation threshold.

| PR-AUC | ROC-AUC | Recall @50%P | Recall @20%P | Threshold | TP | FP | FN | TN | Accuracy @threshold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0718 | 0.7505 | 0.0410 | 0.0936 | 0.651707 | 36 | 38 | 915 | 208,457 | 0.9954 |

Lookalike false-positive rate at the frozen threshold: `5 / 1,140 = 0.0044`.

### Model B: Isolation Forest per-scenario test results

| Scenario | Positives | ROC-AUC | Recall at threshold |
|---|---:|---:|---:|
| `ato_velocity_burst` | 205 | 0.8220 | 0.0341 |
| `ato_amount_deviation` | 119 | 0.7141 | 0.0000 |
| `ato_unfamiliar_recipient` | 178 | 0.7658 | 0.0112 |
| `ato_transaction_type_deviation` | 88 | 0.8077 | 0.0000 |
| `ato_off_hours` | 84 | 0.4967 | 0.0000 |
| `ato_low_and_slow` | 88 | 0.5170 | 0.0000 |
| `ato_mixed` | 189 | 0.8761 | 0.1429 |

### Model B: Isolation Forest layer comparison

These are validation numbers only. The final test run used all four layers.

| Layers | Features | Validation PR-AUC | Validation ROC-AUC | Validation threshold |
|---|---:|---:|---:|---:|
| M1+M2+M3 | 29 | 0.1009 | 0.7704 | 0.640921 |
| M1+M2+M3+M4 (all) | 35 | 0.0582 | 0.7281 | 0.651707 |

### Model comparison

Rows use the saved final test results only. Recall at precision is the test recall at that precision level.

| Model | Estimator | PR-AUC | ROC-AUC | Recall @50% precision | Recall @20% precision | Labels needed in training |
|---|---|---:|---:|---:|---:|---|
| Model A | XGBoost | 0.6067 | 0.9350 | 0.6801 | 0.8551 | yes |
| Model A | Isolation Forest | 0.0971 | 0.7072 | NaN | NaN | no |
| Model A | logistic | 0.3745 | 0.8447 | 0.4114 | 0.6574 | yes |
| Model B | Isolation Forest | 0.0718 | 0.7505 | 0.0410 | 0.0936 | no |
| Model B | logistic | 0.3503 | 0.9008 | 0.3197 | 0.4911 | yes |
| Model B | XGBoost | 0.1524 | 0.8267 | 0.1230 | 0.2208 | yes |

Accuracy is not reported as a headline because the positive rate is 3.55% for Model A and 0.45% for Model B. The do-nothing accuracy is 0.9645 for Model A and 0.9955 for Model B. A model can therefore look accurate while missing most positives. PR-AUC, ROC-AUC, and recall at fixed precision are the headline metrics.

### Leak hardening: label shuffle

Ten seeds were shuffled on the training labels only. Model A scores the unchanged validation window; Model B scores unchanged validation labels from time-ordered out-of-fold rows. Standard deviation uses population `ddof=0`.

| Model | Estimator | Seeds | Mean validation ROC-AUC | Std validation ROC-AUC |
|---|---|---:|---:|---:|
| Model A | XGBoost | 0-9 | 0.4388 | 0.0527 |
| Model B | XGBoost | 0-9 | 0.3652 | 0.0314 |

### Leak hardening: drop-top-feature validation ablation

Model A baseline validation PR-AUC is 0.5433 and ROC-AUC is 0.9308. Model B baseline validation PR-AUC is 0.1623 and ROC-AUC is 0.7754. Model B rows use out-of-fold validation scores.

| Model | Dropped feature or pair | Features left | Validation PR-AUC | Validation ROC-AUC | Delta PR-AUC | Delta ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Model A | `type_CASH_OUT` | 26 | 0.5307 | 0.9315 | -0.0126 | +0.0007 |
| Model A | `recipient_in_degree_total` | 26 | 0.5337 | 0.9302 | -0.0096 | -0.0006 |
| Model A | `recipient_distinct_senders_total` | 26 | 0.5341 | 0.9323 | -0.0093 | +0.0015 |
| Model A | `type_CASH_OUT` + `type_TRANSFER` | 25 | 0.3617 | 0.8706 | -0.1816 | -0.0602 |
| Model B | `sender_tx_count_this_step` | 34 | 0.1526 | 0.7659 | -0.0097 | -0.0095 |
| Model B | `off_hours_surprisal` | 34 | 0.0826 | 0.7262 | -0.0797 | -0.0492 |
| Model B | `new_recipient_flag` | 34 | 0.1656 | 0.7714 | +0.0033 | -0.0041 |

### Leak hardening: entity-overlap audit

Model A uses raw `nameDest` for TRANSFER and CASH_OUT rows only. Model B uses raw `nameOrig`; the validation cohort is the set of senders of validation ATO positives.

| Check | Overlap rows | Denominator | Share |
|---|---:|---:|---:|
| Model A test fraud recipient in train fraud recipients | 8 | 1,366 | 0.005857 |
| Model A all test recipients in train recipients | 28,515 | 38,475 | 0.741131 |
| Model A validation fraud recipient in train fraud recipients | 7 | 1,286 | 0.005443 |
| Model A all validation recipients in train recipients | 67,893 | 86,155 | 0.788033 |
| Model B test positive sender in validation ATO cohort | 0 | 951 | 0.000000 |

### Leak hardening: three equal test time slices

Slices divide the inclusive test step range into three equal-width step intervals. The Isolation Forest rows use scores saved by their guarded final runs. The existing supervised final runs saved metrics but not per-row scores; `step07` loaded the already-saved final estimators and scored the frozen test matrices once without refitting, then saved those score arrays under `models/<model>/final_<estimator>_test_scores.npz`. No supervised final stage was invoked.

| Model | Estimator | Slice | Steps | Rows | Positives | PR-AUC | ROC-AUC | Recall @threshold |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Model A | logistic | 1 | 621-661 | 8,103 | 458 | 0.4005 | 0.8400 | 0.1135 |
| Model A | logistic | 2 | 662-702 | 25,187 | 450 | 0.2914 | 0.8548 | 0.1556 |
| Model A | logistic | 3 | 703-743 | 5,185 | 458 | 0.5450 | 0.8028 | 0.1266 |
| Model A | XGBoost | 1 | 621-661 | 8,103 | 458 | 0.5708 | 0.8951 | 0.5415 |
| Model A | XGBoost | 2 | 662-702 | 25,187 | 450 | 0.6705 | 0.9453 | 0.4378 |
| Model A | XGBoost | 3 | 703-743 | 5,185 | 458 | 0.8156 | 0.9309 | 0.4039 |
| Model A | Isolation Forest | 1 | 621-661 | 8,103 | 458 | 0.1410 | 0.7108 | 0.0000 |
| Model A | Isolation Forest | 2 | 662-702 | 25,187 | 450 | 0.0650 | 0.7440 | 0.0000 |
| Model A | Isolation Forest | 3 | 703-743 | 5,185 | 458 | 0.2767 | 0.7422 | 0.0000 |
| Model B | logistic | 1 | 1057-1224 | 71,088 | 379 | 0.4248 | 0.9200 | 0.2533 |
| Model B | logistic | 2 | 1225-1392 | 69,947 | 328 | 0.3545 | 0.9152 | 0.2195 |
| Model B | logistic | 3 | 1393-1560 | 68,411 | 244 | 0.2299 | 0.8613 | 0.1066 |
| Model B | XGBoost | 1 | 1057-1224 | 71,088 | 379 | 0.2048 | 0.8462 | 0.0106 |
| Model B | XGBoost | 2 | 1225-1392 | 69,947 | 328 | 0.1540 | 0.8278 | 0.0152 |
| Model B | XGBoost | 3 | 1393-1560 | 68,411 | 244 | 0.0729 | 0.7948 | 0.0000 |
| Model B | Isolation Forest | 1 | 1057-1224 | 71,088 | 379 | 0.1140 | 0.7455 | 0.0633 |
| Model B | Isolation Forest | 2 | 1225-1392 | 69,947 | 328 | 0.0845 | 0.7803 | 0.0335 |
| Model B | Isolation Forest | 3 | 1393-1560 | 68,411 | 244 | 0.0167 | 0.7249 | 0.0041 |

### Whole-block bootstrap confidence intervals

The bootstrap uses saved test scores and frozen thresholds only; no model was refitted. A block is the set of rows whose `step` falls in an interval of the stated width starting at the frozen test start. Each resample draws whole blocks with replacement and concatenates all rows in the selected blocks. The table reports 2.5th and 97.5th percentile intervals from 1,000 resamples with seed 0. `Defined` is the number of resamples where that metric was finite.

Model A test steps are 621-743 (123 steps, 38,475 rows). Model B test steps are 1057-1560 (504 steps, 209,446 rows).

| Model | Block width | Blocks | Last block steps | Last block rows | Partial steps | Partial rows |
|---|---:|---:|---|---:|---:|---:|
| Model A | 24 | 6 | 741-743 | 44 | 3 | 44 |
| Model A | 12 | 11 | 741-743 | 44 | 3 | 44 |
| Model B | 24 | 21 | 1537-1560 | 9,604 | 0 | 0 |
| Model B | 12 | 42 | 1549-1560 | 4,771 | 0 | 0 |

| Model | Estimator | Block width | Blocks | Metric | Point | 95% CI low | 95% CI high | Defined |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Model A | XGBoost | 24 | 6 | PR-AUC | 0.6067 | 0.5177 | 0.7780 | 1000 |
| Model A | XGBoost | 24 | 6 | ROC-AUC | 0.9350 | 0.8725 | 0.9474 | 1000 |
| Model A | XGBoost | 24 | 6 | Precision | 0.5753 | 0.3355 | 0.9673 | 1000 |
| Model A | XGBoost | 24 | 6 | Recall | 0.4612 | 0.4205 | 0.4978 | 1000 |
| Model A | XGBoost | 12 | 11 | PR-AUC | 0.6067 | 0.4854 | 0.7937 | 1000 |
| Model A | XGBoost | 12 | 11 | ROC-AUC | 0.9350 | 0.8732 | 0.9536 | 1000 |
| Model A | XGBoost | 12 | 11 | Precision | 0.5753 | 0.3564 | 0.9728 | 1000 |
| Model A | XGBoost | 12 | 11 | Recall | 0.4612 | 0.2852 | 0.6277 | 1000 |
| Model A | logistic | 24 | 6 | PR-AUC | 0.3745 | 0.2717 | 0.5931 | 1000 |
| Model A | logistic | 24 | 6 | ROC-AUC | 0.8447 | 0.8078 | 0.8586 | 1000 |
| Model A | logistic | 24 | 6 | Precision | 0.5941 | 0.4331 | 0.9470 | 1000 |
| Model A | logistic | 24 | 6 | Recall | 0.1318 | 0.1118 | 0.1595 | 1000 |
| Model A | logistic | 12 | 11 | PR-AUC | 0.3745 | 0.2179 | 0.6576 | 1000 |
| Model A | logistic | 12 | 11 | ROC-AUC | 0.8447 | 0.8058 | 0.8716 | 1000 |
| Model A | logistic | 12 | 11 | Precision | 0.5941 | 0.3618 | 0.9474 | 1000 |
| Model A | logistic | 12 | 11 | Recall | 0.1318 | 0.1040 | 0.1620 | 1000 |
| Model A | Isolation Forest | 24 | 6 | PR-AUC | 0.0971 | 0.0600 | 0.2259 | 1000 |
| Model A | Isolation Forest | 24 | 6 | ROC-AUC | 0.7072 | 0.6709 | 0.7320 | 1000 |
| Model A | Isolation Forest | 24 | 6 | Precision | NaN | NaN | NaN | 0 |
| Model A | Isolation Forest | 24 | 6 | Recall | 0.0000 | 0.0000 | 0.0000 | 1000 |
| Model A | Isolation Forest | 12 | 11 | PR-AUC | 0.0971 | 0.0407 | 0.2669 | 1000 |
| Model A | Isolation Forest | 12 | 11 | ROC-AUC | 0.7072 | 0.6297 | 0.7617 | 1000 |
| Model A | Isolation Forest | 12 | 11 | Precision | NaN | NaN | NaN | 0 |
| Model A | Isolation Forest | 12 | 11 | Recall | 0.0000 | 0.0000 | 0.0000 | 1000 |
| Model B | logistic | 24 | 21 | PR-AUC | 0.3503 | 0.2691 | 0.4308 | 1000 |
| Model B | logistic | 24 | 21 | ROC-AUC | 0.9008 | 0.8720 | 0.9258 | 1000 |
| Model B | logistic | 24 | 21 | Precision | 0.8151 | 0.7457 | 0.8682 | 1000 |
| Model B | logistic | 24 | 21 | Recall | 0.2040 | 0.1549 | 0.2557 | 1000 |
| Model B | logistic | 12 | 42 | PR-AUC | 0.3503 | 0.2724 | 0.4185 | 1000 |
| Model B | logistic | 12 | 42 | ROC-AUC | 0.9008 | 0.8737 | 0.9219 | 1000 |
| Model B | logistic | 12 | 42 | Precision | 0.8151 | 0.7378 | 0.8718 | 1000 |
| Model B | logistic | 12 | 42 | Recall | 0.2040 | 0.1541 | 0.2566 | 1000 |
| Model B | XGBoost | 24 | 21 | PR-AUC | 0.1524 | 0.1055 | 0.2122 | 1000 |
| Model B | XGBoost | 24 | 21 | ROC-AUC | 0.8267 | 0.7940 | 0.8610 | 1000 |
| Model B | XGBoost | 24 | 21 | Precision | 0.9000 | 0.7692 | 1.0000 | 989 |
| Model B | XGBoost | 24 | 21 | Recall | 0.0095 | 0.0019 | 0.0201 | 1000 |
| Model B | XGBoost | 12 | 42 | PR-AUC | 0.1524 | 0.1032 | 0.2100 | 1000 |
| Model B | XGBoost | 12 | 42 | ROC-AUC | 0.8267 | 0.7955 | 0.8574 | 1000 |
| Model B | XGBoost | 12 | 42 | Precision | 0.9000 | 0.7500 | 1.0000 | 987 |
| Model B | XGBoost | 12 | 42 | Recall | 0.0095 | 0.0012 | 0.0202 | 1000 |
| Model B | Isolation Forest | 24 | 21 | PR-AUC | 0.0718 | 0.0448 | 0.1054 | 1000 |
| Model B | Isolation Forest | 24 | 21 | ROC-AUC | 0.7505 | 0.7169 | 0.7799 | 1000 |
| Model B | Isolation Forest | 24 | 21 | Precision | 0.4865 | 0.2809 | 0.6413 | 1000 |
| Model B | Isolation Forest | 24 | 21 | Recall | 0.0379 | 0.0185 | 0.0577 | 1000 |
| Model B | Isolation Forest | 12 | 42 | PR-AUC | 0.0718 | 0.0403 | 0.1059 | 1000 |
| Model B | Isolation Forest | 12 | 42 | ROC-AUC | 0.7505 | 0.7245 | 0.7760 | 1000 |
| Model B | Isolation Forest | 12 | 42 | Precision | 0.4865 | 0.2876 | 0.6341 | 1000 |
| Model B | Isolation Forest | 12 | 42 | Recall | 0.0379 | 0.0174 | 0.0580 | 1000 |

The intervals condition on the frozen scores and thresholds, so they describe test-window block sampling variability rather than retraining variability. Model B XGBoost precision has fewer defined resamples because a resample can contain no predicted positives at the frozen threshold.

### Leak hardening: logistic label shuffle control

The logistic control refits the final selected logistic configuration on shuffled training labels for seeds 0-9. Model A scores the unchanged validation window; Model B scores unchanged validation labels from the same time-ordered out-of-fold rows used by the XGBoost control. Standard deviation uses population `ddof=0`; the XGBoost rows are the earlier hardening reference.

| Model | Estimator | Seeds | Mean shuffled-label ROC-AUC | Std shuffled-label ROC-AUC |
|---|---|---:|---:|---:|
| Model A | logistic | 0-9 | 0.3875 | 0.1162 |
| Model B | logistic | 0-9 | 0.5364 | 0.1138 |
| Model A | XGBoost | 0-9 | 0.4388 | 0.0527 |
| Model B | XGBoost | 0-9 | 0.3652 | 0.0314 |

The shuffled-label means were 0.3875 and 0.5364 for logistic and 0.4388 and 0.3652 for XGBoost, with the XGBoost means below 0.5.

### Limitations and disclosures

- PaySim is a simulator, not real bank traffic. Results show behavior on this generated dataset and should not be read as production fraud rates.
- Accuracy is not a headline metric because positives are rare. Do-nothing accuracy is 0.9645 for Model A and 0.9955 for Model B, so accuracy can hide missed positives.
- The Isolation Forest layer choice was validated with `M1+M2+M3` preferred (validation PR-AUC 0.1009, ROC-AUC 0.7704) over all four layers (0.0582, 0.7281). The delivered Model B Isolation Forest uses all four layers as specified, so its validation choice was not the preferred configuration; the test result was not rerun after that observation.
- Model A Isolation Forest flags no test rows at its frozen threshold. Precision at threshold is therefore undefined and is reported as `NaN`; recall is 0.0000. The bootstrap precision interval is undefined because no resample had a predicted positive at that threshold.
- The Model B Isolation Forest final-run log contains an aborted entry caused by `lookalike_false_positive_rate` using `np.char.startswith`. The helper was corrected to use pandas `.str.startswith`, and the final stage was rerun with `--force` using the same frozen model and threshold. The completed entry is the delivered result; the aborted entry is a logging artifact, not a separate model.
- Model B logistic ROC-AUC decays across the three equal test slices: 0.9200, 0.9152, and 0.8613. PR-AUC for those slices is 0.4248, 0.3545, and 0.2299.
- The F7a feature audit finds 27 final features for Model A and 35 for Model B, with one exact shared list per model, no exact forbidden feature names, and no forbidden substring hits. The strongest single-feature ROC-AUC is 0.7698 for Model A and 0.7279 for Model B, below the 0.95 flag threshold.
- The XGBoost shuffled-label means are 0.4388 and 0.3652, both below 0.5. This is a label-dependence control; it does not by itself establish why the estimators differ.

