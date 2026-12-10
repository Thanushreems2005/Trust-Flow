# Model results: Model A and Model B

This document records the F4/F5 modelling protocol and the final test results. Features are read from the frozen F3 tables; labels are joined only at modelling time. No generator, raw data file, state-engine file, or feature table is modified by this stage.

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

## Results

Final test tables, leakage checks, feature importances, and ablation tables are appended here after the frozen final runs.
