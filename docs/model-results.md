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
```

### Planned models

- Model A: XGBoost is compared against Isolation Forest; logistic regression stays an optional baseline.
- Model B: Isolation Forest is the primary unsupervised model, with the supervised models as a labelled reference. Reason: ATO labels are rare in practice.
- Isolation Forest fits without labels. Hyperparameters are chosen on validation data only, and the test window is scored once with the final-run guard.

## Results

### Run ledger

- Model A final run: `models/model_a/final_runs.jsonl` contains exactly one final entry.
- Model B final run: `models/model_b/final_runs.jsonl` contains exactly one final entry.
- Ablation artifact: `models/ablations/results.json`.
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

