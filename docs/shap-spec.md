# SHAP Explanation Specification (Frozen)

**Purpose.** Define, before any SHAP code runs, how the frozen Model A XGBoost and Model B logistic estimators are explained: which estimators, feature matrices, explainers, rows, outputs, checks, storage, and run order are used, so explanations and reason codes cannot be chosen after seeing results. This is a docs-and-tests freeze in S2; no code beyond tests, install, real model run, or file under `data/` or `models/` is touched in S1/S2.

**Inputs.** The frozen final estimators `models/model_a/final_xgboost.joblib` (Model A XGBoost) and `models/model_b/final_logistic.joblib` (Model B logistic); the frozen feature tables `data/features/model_a/` and `data/features/model_b/` (layer CSVs and `manifest.csv`); the loaders and matrix builder in `src/models/step01_load_training_tables.py`; the frozen thresholds in `models/model_a/final_results.json` and `models/model_b/final_results.json`; feature definitions in `docs/feature-spec.md`; the reason-code map `configs/reason_codes.json`; and the layer ablations in `docs/model-results.md`. All files under `data/` and `models/` are read-only.

**Outputs.** This specification, `configs/reason_codes.json`, the `.gitignore` entry for `artifacts/shap/`, and tests in `tests/test_shap_explain.py`. Later S3 writes row-level explanations under `artifacts/shap/` (gitignored) and commits only aggregate JSON and markdown with no row identifiers. No model, feature table, score artifact, or source file is modified by S1/S2.

**How to run.** S1 is not executable. S2 writes and runs tests on toy data only, S3 implements and runs the explanation pass, S4 writes the results document, and S5 hooks reason codes into the tiers later. Commands used in S3 are recorded in S4.

**Used by.** The S2 test suite, the S3 explanation runner, the S4 results document, the later S5 tier hook, and the thesis explanation and reason-code section.

## 1. Question

Why did the frozen model flag this transaction, and does the model rely on the layers the ablation says matter?

**Reason.** The frozen models already produce test alerts and `docs/model-results.md` already records layer ablations; this question links per-transaction reasons to those existing layer results without selecting or retuning a model.

## 2. Scope

Only these two final frozen estimators are in scope:

| Model | Estimator | Frozen artifact | Features | Layer counts (M1/M2/M3/M4) | Frozen threshold | Test window |
|---|---|---|---:|---|---:|---|
| Model A | XGBoost | `models/model_a/final_xgboost.joblib` | 27 | 6 / 15 / 0 / 6 | 0.9763670563697815 | steps 621-743, 38,475 rows |
| Model B | logistic | `models/model_b/final_logistic.joblib` | 35 | 9 / 16 / 4 / 6 | 0.9896317955829664 | steps 1057-1560, 209,446 rows |

- Load the frozen estimators with `joblib.load` only. No refit, retrain, or hyperparameter change.
- Reuse the frozen feature-table paths and the existing matrix builder `feature_matrix` from `src/models/step01_load_training_tables.py`. Model A uses the 27 kept features recorded in `models/model_a/final_results.json`; Model B uses the 35 manifest features recorded in `data/features/model_b/manifest.csv` and `models/model_b/dev_selection.json`.
- No label, balance, or account-ID column is a model input or an output of the explanation step. In particular: `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `dataset_source`, `account_compromised`, `ato_signals`, `label`, `window`, `step`, `nameOrig`, `nameDest`, and the four balance columns never enter an explained feature matrix or a committed output. `event_sequence` is allowed only as the row key in gitignored row-level files under `artifacts/shap/`, never as a model input and never in committed files.
- Model A uses only the frozen 27-feature set (M3 has zero retained features); Model B uses all 35 manifest features. No feature list or dropped-column decision changes.
- `data/` and `models/` are read-only.

**Reason.** These are the frozen estimators whose test performance and layer ablations are recorded in `docs/model-results.md`; `joblib.load` without refit preserves those exact frozen artifacts, and the forbidden-input contract comes from `docs/feature-spec.md` section 6 and `src/models/step01_load_training_tables.py`.

## 3. Explainers

- **Primary method is native; the `shap` package is not required.**
- **Model A XGBoost:** call the loaded booster's native exact TreeSHAP with `pred_contribs=True` (log-odds scale, with the base value included as the final column), on the frozen feature matrix only. Split the final column off as the base value and keep the feature columns as the SHAP contributions.
- **Model B logistic:** compute analytic linear SHAP directly as `coef * (preprocessed value - background mean)`. Apply the loaded pipeline's fitted imputer and scaler first, and draw the background as 2,000 rows from the frozen training matrix using `numpy.random.default_rng(2026)` without replacement. The base value is the mean of the pipeline's `decision_function` on that background (equivalently `intercept + coef dot background mean` in preprocessed space).
- **Additivity check target for linear:** compare contributions plus base against the loaded pipeline's `decision_function`, after its imputer and scaler.
- **Optional `shap` cross-check:** use `shap.TreeExplainer` or `shap.LinearExplainer` only if the package is already available or installs later without changing the installed `numpy`, `scikit-learn`, or `xgboost` versions; otherwise skip the cross-check with no change to the primary results. No install is performed in S2.
- Explainers receive only the frozen model feature matrix (manifest feature columns, no label, balance, window, or ID columns).

**Reason.** Native `pred_contribs=True` is XGBoost's exact TreeSHAP path with the base value included, and analytic linear SHAP is exact for a logistic model; avoiding a mandatory `shap` install keeps the frozen modelling environment unchanged, and fixing the 2,000-row train background with seed 2026 makes the linear background reproducible.

## 4. Rows explained

For each model/estimator:

- **Alerts:** every test row whose score from the loaded frozen estimator on the frozen test matrix is greater than or equal to the frozen validation threshold (inclusive). Alert rows are always included. At the frozen threshold, `docs/model-results.md` records 1,095 Model A XGBoost test alerts (630 TP + 465 FP) and 238 Model B logistic test alerts (194 TP + 44 FP). Alert selection uses scores only, never labels.
- **Global sample:** a random 5,000-row test sample drawn with `numpy.random.default_rng(2026)` without replacement, used for global importance. Selection uses only the test row index, row count, and seed, never labels or audit columns.
- **Linear background:** 2,000 train rows drawn with `numpy.random.default_rng(2026)` without replacement from the frozen training matrix (Model B's training window is the raw `validation` window, steps 721-1056).
- Alerts take priority and are never dropped if they also appear in the 5,000-row global sample; the sample is drawn from all test rows without replacement.
- Labels are never used to pick, filter, stratify, or order rows.

**Reason.** Every alert is needed to answer why the frozen model flagged each transaction; a label-free random test sample and fixed-seed no-replacement background make global importance and linear SHAP reproducible without selecting rows on outcomes.

## 5. Outputs

- **Global importance:** mean absolute SHAP per feature and per layer (M1 transaction, M2 velocity, M3 behaviour, M4 graph) for each model/estimator, computed from the 5,000-row random test sample. Layer membership comes from the frozen manifest/config layer names.
- **Per-alert reason codes:** the top 3 positive contributors (largest positive SHAP values) per alert, mapped through `configs/reason_codes.json`. Fewer than 3 positive contributors are allowed: show the positive contributors that exist. If an alert has no positive contributor, emit `NO_POSITIVE_CONTRIBUTOR` along with the largest absolute contributor for that alert.
- `configs/reason_codes.json` is hand-written from `docs/feature-spec.md` definitions only and contains one plain-English line per feature for all 35 names. It must contain no label, balance, or ID wording. Features without a written definition block the round; no meaning is guessed.
- Aggregate outputs contain no row-level data; row-level outputs go to `artifacts/shap/` as specified in section 9.

**Reason.** Mean absolute SHAP gives feature-level and layer-level reliance; top positive contributors give a short reason code per alert; the hand-written config keeps reason-code wording grounded in the project's real feature definitions, and the no-positive fallback prevents an alert from having no explanation.

## 6. Checks

Every run reports these checks in the aggregate outputs:

1. **Additivity:** for every explained row, `sum(SHAP values) + base value` must equal the model's log-odds output. Tolerance: tree `<= 1e-4`, linear `<= 1e-6`. Report the measured maximum absolute additivity error for each model/estimator and the tolerance used. For linear, compare against the loaded pipeline's `decision_function` after imputer and scaler.
2. **Determinism:** explaining the same input matrix twice with the same loaded model and the same seed produces identical outputs; report the comparison.
3. **Forbidden fields:** no forbidden label, balance, account-ID, or audit field appears in any input column list or committed output. Audit at least: `label`, `isFraud`, `isATO`, `oldbalance`, `newbalance`, `nameOrig`, `nameDest`, plus the full forbidden list in `src/models/step01_load_training_tables.py`. `event_sequence` is allowed only as the row key in gitignored `artifacts/shap/` files.
4. **Latency:** single-row explanation, discard the first 50 warm-up calls, then report median and p95 milliseconds per alert over 1,000 measured alerts. If a model has fewer than 1,000 alert rows, cycle through its alert rows to collect 1,000 measured calls.

**Reason.** Additivity is SHAP's defining check and the separate tolerances match tree and linear precision; repeated-run equality verifies reproducibility; the forbidden-field audit enforces the scope contract; latency quantifies per-alert cost on a fixed, reproducible single-row protocol.

## 7. Layer link

For each model/estimator, compare each layer's share of mean absolute SHAP (M1 transaction, M2 velocity, M3 behaviour, M4 graph) with the ablation increments already recorded for the same estimator in `docs/model-results.md`: Model A XGBoost rows for Model A and Model B logistic rows for Model B. Use the recorded ablation increments as written, showing the recorded PR-AUC and ROC-AUC increments side by side with the SHAP layer share. Model A's 27-feature set has zero M3 features, labelled exactly `none retained (0 features)`. The comparison is descriptive only: no causal claim, no significance test, and no change to a model, threshold, or feature set.

**Reason.** `docs/model-results.md` already contains the frozen layer ablations, so a side-by-side comparison addresses the second half of the question without adding a new experiment or turning an explanation into a causal claim.

## 8. Limits

- SHAP explains the frozen model's outputs, not causality.
- Correlated features share credit; a feature's SHAP value is not a unique causal contribution.
- Values are on the log-odds scale for both explainers, not probability-point changes.
- Results cover one frozen test window per model (Model A steps 621-743; Model B steps 1057-1560); no other window or temporal stability claim is made.

**Reason.** These are properties of SHAP and the log-odds output scale, and the repository's frozen evaluation has one test window per model as recorded in `docs/model-results.md`.

## 9. Storage

- Row-level files live only under `artifacts/shap/`, which is gitignored. `event_sequence` is allowed as the row key in those gitignored files only.
- Commit only aggregate JSON and markdown. Committed files contain no row identifiers: no `event_sequence`, row index, raw account ID, transaction ID, label, balance, or other ID field.
- `data/` and `models/` remain read-only; row-level outputs do not go under either directory.

**Reason.** Row-level explanations are tied to individual test rows and must not be committed; the repository already keeps study artifacts under gitignored `artifacts/` (for example `/artifacts/policy_study/` in `.gitignore`), while aggregate files preserve auditable results without row identifiers.

## 10. Run plan

- **S2 — tests first on toy data.** Write tests for the native tree and linear explanations on toy models trained inside the tests, additivity tolerances, determinism, top-3 positive reason-code selection and the no-positive fallback, config coverage for all 35 features, layer-total conservation, forbidden-field absence, and deterministic no-replacement sampling. Tests use toy data only and read no real feature table or model. Red, then S3 implements, then green.
- **S3 — implement and run.** Implement `src/models/shap_explain.py`, reuse the frozen loaders/`feature_matrix` and `joblib.load` final estimators, build the frozen train/test matrices, run the native explainers on the section 4 rows, write row-level outputs to `artifacts/shap/`, and write aggregate outputs with all checks. Optional `shap` cross-check only under the section 3 condition.
- **S4 — results document.** Write `docs/shap-results.md` with global feature and layer importance, the descriptive layer-versus-ablation comparison, checks, timing, limits, and no row identifiers.
- **S5 — hook into the tiers later.** Add reason codes to tier outputs in a later round; not part of S2-S4 and deferred.

**Reason.** Tests before real data catch rule and scaling mistakes on small inspectable inputs, matching the test-first run plan in `docs/policy-study-spec.md`; a separate results document keeps the frozen protocol distinct from observed results; the tier hook is explicitly deferred to S5.

## 11. Resolved items (S2)

1. Primary method is native: XGBoost `pred_contribs=True` exact TreeSHAP in log-odds with the base value included, and analytic linear SHAP `coef * (preprocessed value - background mean)` for logistic. `shap` is an optional cross-check only if it installs with no change to `numpy`, `scikit-learn`, or `xgboost` versions; otherwise skipped, and no install in S2.
2. `configs/reason_codes.json` is drafted from `docs/feature-spec.md` only, one plain-English line for each of the 35 feature names, with no label, balance, or ID wording.
3. `/artifacts/shap/` is added to `.gitignore`.
4. Additivity tolerances are tree `<= 1e-4` and linear `<= 1e-6`; measured maxima are reported.
5. Sampling uses `numpy.random.default_rng(2026)` without replacement: 5,000 test rows for the global sample and 2,000 train background rows for Model B. Alerts are always included.
6. Logistic preprocessing applies the pipeline imputer and scaler first, and additivity is checked against `decision_function`.
7. Timing is single-row, drops 50 warm-up calls, and reports median and p95 over 1,000 measured alert calls.
8. Row-level files live only in `artifacts/shap/`; the `event_sequence` key is allowed there; only aggregates are committed.
9. Layer link uses recorded ablation increments from `docs/model-results.md`; Model A M3 is labelled `none retained (0 features)`.
10. Fewer than 3 positive contributors shows those that exist; none emits `NO_POSITIVE_CONTRIBUTOR` plus the largest absolute contributor.
11. The S5 tier hook is deferred.

**Reason.** These resolutions close every open item left by S1 before S2 tests and S3 implementation, so the test contract and the explanation pass run against one fixed rule set rather than unresolved choices.

## Freeze record (S2)

This amendment is dated 2026-12-18 and resolves all 11 open items from S1 before S2 tests are committed. It reads no real feature table, model artifact, or score file and changes nothing under `data/` or `models/`. Any later change to a resolved rule requires a new dated amendment written before the affected round.

**Reason.** A dated resolution record keeps the S1 freeze auditable while making clear which rule set S2 tests and S3 implementation must follow.
