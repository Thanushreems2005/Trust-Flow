# SHAP Explanation Specification (Frozen)

**Purpose.** Define, before any SHAP code runs, how the frozen Model A XGBoost and Model B logistic estimators are explained: which estimators, feature matrices, explainers, rows, outputs, checks, storage, and run order are used, so explanations and reason codes cannot be chosen after seeing results. This is a docs-only freeze; no code, install, model run, or file under `data/` or `models/` is touched in S1.

**Inputs.** The frozen final estimators `models/model_a/final_xgboost.joblib` (Model A XGBoost) and `models/model_b/final_logistic.joblib` (Model B logistic); the frozen feature tables `data/features/model_a/` and `data/features/model_b/` (layer CSVs and `manifest.csv`); the loaders and matrix builder in `src/models/step01_load_training_tables.py`; the frozen thresholds in `models/model_a/final_results.json` and `models/model_b/final_results.json`; feature definitions in `docs/feature-spec.md`; and the layer ablations in `docs/model-results.md`. All files under `data/` and `models/` are read-only.

**Outputs.** This specification. Later S3 writes row-level explanations under `artifacts/shap/` (gitignored) and commits only aggregate JSON and markdown with no row identifiers. No model, feature table, score artifact, or source file is modified by S1.

**How to run.** S1 is not executable. S2 writes and runs tests on toy data, S3 implements and runs the explanation pass, S4 writes the results document, and S5 hooks reason codes into the tiers later. Commands used in S3 are recorded in S4.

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
- No label, balance, or ID column is a model input or an output of the explanation step. In particular: `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `dataset_source`, `account_compromised`, `ato_signals`, `label`, `window`, `step`, `event_sequence`, `nameOrig`, `nameDest`, and the four balance columns never enter an explained feature matrix or a committed output.
- Model A uses only the frozen 27-feature set (M3 has zero retained features); Model B uses all 35 manifest features. No feature list or dropped-column decision changes.
- `data/` and `models/` are read-only.

**Reason.** These are the frozen estimators whose test performance and layer ablations are recorded in `docs/model-results.md`; `joblib.load` without refit preserves those exact frozen artifacts, and the forbidden-input contract comes from `docs/feature-spec.md` section 6 and `src/models/step01_load_training_tables.py`.

## 3. Explainers

- **Model A XGBoost:** `shap.TreeExplainer` on the loaded frozen estimator, with `feature_perturbation="tree_path_dependent"` and log-odds output (`model_output="raw"`), so SHAP values are additive in the model's raw margin scale.
- **Model B logistic:** `shap.LinearExplainer` on the loaded frozen logistic estimator with a background of 2,000 rows randomly sampled from the frozen training matrix using seed 2026. The background is drawn from the same training matrix used when the final estimator was fitted (Model B's training window is the raw `validation` window, steps 721-1056). Explanations are in log-odds scale and must use the same fitted preprocessing and feature space as the loaded estimator.
- Explainers receive only the frozen model feature matrix (float32 manifest feature columns, no label, balance, window, or ID columns).
- `shap` is not installed in the current `.venv`; installing it is deferred to S3 after approval.

**Reason.** `TreeExplainer` is the SHAP explainer for tree ensembles and `tree_path_dependent` follows the trained tree paths without an external background; `LinearExplainer` is the SHAP explainer for a linear model and needs a background; fixing the 2,000-row train background with seed 2026 makes the linear baseline reproducible.

## 4. Rows explained

For each model/estimator:

- **Alerts:** every test row whose score from the loaded frozen estimator on the frozen test matrix is greater than or equal to the frozen validation threshold (inclusive). At the frozen threshold, `docs/model-results.md` records 1,095 Model A XGBoost test alerts (630 TP + 465 FP) and 238 Model B logistic test alerts (194 TP + 44 FP). Alert selection uses scores only, never labels.
- **Global sample:** a random 5,000-row test sample drawn with seed 2026, used for global importance. Selection uses only the test row index and seed, never labels or audit columns.
- The alerts and the random 5,000-row sample are explained; labels are never used to pick, filter, stratify, or order rows.

**Reason.** Every alert is needed to answer why the frozen model flagged each transaction; a label-free random test sample gives global importance without selecting rows on outcomes, consistent with the forbidden-label rule in `docs/feature-spec.md`.

## 5. Outputs

- **Global importance:** mean absolute SHAP per feature and per layer (M1 transaction, M2 velocity, M3 behaviour, M4 graph) for each model/estimator, computed from the 5,000-row random test sample. Layer membership comes from the frozen manifest/config layer names.
- **Per-alert reason codes:** the top 3 positive contributors (largest positive SHAP values) per alert, mapped through `configs/reason_codes.json`.
- `configs/reason_codes.json` must be hand-written and contain one plain-English line per feature derived only from the real definitions in `docs/feature-spec.md` and the manifest formulas. Features without a written definition block the round; no meaning is guessed.
- Aggregate outputs contain no row-level data; row-level outputs go to `artifacts/shap/` as specified in section 9.

**Reason.** Mean absolute SHAP gives feature-level and layer-level reliance; top positive contributors give a short reason code per alert; the hand-written config keeps reason-code wording grounded in the project's real feature definitions, and blocking undefined features prevents invented explanations.

## 6. Checks

Every run reports these checks in the aggregate outputs:

1. **Additivity:** for every explained row, `sum(SHAP values) + base value` must equal the model's log-odds output within a tolerance that is measured and reported. Report the maximum absolute additivity error and the tolerance used.
2. **Determinism:** explaining the same input matrix twice with the same loaded model and the same seed produces identical outputs; report the comparison.
3. **Forbidden fields:** no forbidden label, balance, or ID/audit field appears in any input column list or any output; audit both the feature matrix columns and the emitted output fields.
4. **Latency:** measure and report milliseconds per alert.

**Reason.** Additivity is SHAP's defining check; repeated-run equality verifies reproducibility; the forbidden-field audit enforces the scope contract; latency quantifies the cost of per-alert explanation.

## 7. Layer link

For each model/estimator, compare each layer's share of mean absolute SHAP (M1 transaction, M2 velocity, M3 behaviour, M4 graph) with the ablation increments for the same estimator in `docs/model-results.md`: Model A XGBoost rows for Model A and Model B logistic rows for Model B. Model A's ablation has M1, M1+M4, and full-set rows, and its 27-feature set has zero M3 features; Model B's ablation has cumulative M1, M1+M2, M1+M2+M3, and M1+M2+M3+M4 rows. The comparison is descriptive only: no causal claim, no significance test, and no change to a model, threshold, or feature set.

**Reason.** `docs/model-results.md` already contains the frozen layer ablations, so a side-by-side comparison addresses the second half of the question without adding a new experiment or turning an explanation into a causal claim.

## 8. Limits

- SHAP explains the frozen model's outputs, not causality.
- Correlated features share credit; a feature's SHAP value is not a unique causal contribution.
- Values are on the log-odds scale for both explainers, not probability-point changes.
- Results cover one frozen test window per model (Model A steps 621-743; Model B steps 1057-1560); no other window or temporal stability claim is made.

**Reason.** These are properties of SHAP and the log-odds output scale, and the repository's frozen evaluation has one test window per model as recorded in `docs/model-results.md`.

## 9. Storage

- Row-level outputs (per-row SHAP values, per-alert reason codes) go under `artifacts/shap/`, which is gitignored and never committed.
- Commit only aggregate JSON and markdown. Committed files contain no row identifiers: no `event_sequence`, row index, raw account ID, transaction ID, label, balance, or other ID field.
- `data/` and `models/` remain read-only; row-level outputs do not go under either directory.

**Reason.** Row-level explanations are tied to individual test rows and must not be committed; the repository already keeps study artifacts under gitignored `artifacts/` (for example `/artifacts/policy_study/` in `.gitignore`), while aggregate files preserve auditable results without row identifiers.

## 10. Run plan

- **S2 — tests first on toy data.** Write tests for both explainers on toy matrices, alert selection at the inclusive frozen threshold, the seed-2026 5,000-row sample rule, top-3 positive reason-code selection, config coverage and undefined-feature blocking, forbidden-field audit, additivity, determinism, and timing. Tests use toy data only and read no real feature table or model. Red, then implement, then green.
- **S3 — implement and run.** Create `configs/reason_codes.json` by hand from the written definitions, add the gitignore entry for `artifacts/shap/`, install `shap` if approved, reuse the frozen loaders/`feature_matrix` and `joblib.load` final estimators, build the frozen train/test matrices, run both explainers on the section 4 rows, write row-level outputs to `artifacts/shap/`, and write aggregate outputs with all checks.
- **S4 — results document.** Write `docs/shap-results.md` with global feature and layer importance, the descriptive layer-versus-ablation comparison, checks, timing, limits, and no row identifiers.
- **S5 — hook into the tiers later.** Add reason codes to tier outputs in a later round; not part of S2-S4.

**Reason.** Tests before real data catch rule and scaling mistakes on small inspectable inputs, matching the test-first run plan in `docs/policy-study-spec.md`; a separate results document keeps the frozen protocol distinct from observed results; the tier hook is explicitly deferred to S5.

## 11. Open items

1. `shap` is not installed in `.venv`; the version to pin and install approval are undecided (no install in S1).
2. `configs/reason_codes.json` does not exist yet. All 35 features have written definitions in `docs/feature-spec.md`, so no feature blocks the round on definition, but the file and exact plain-English wording must be written before S3 runs.
3. `.gitignore` does not currently ignore `artifacts/shap/`; the entry must be added in S3 (not changed in this docs-only round).
4. The numeric additivity tolerance is not fixed; section 6 requires it to be measured and reported.
5. The exact random-sampling convention for the 5,000-row test sample and 2,000-row train background (RNG implementation, with/without replacement, ordering) and how overlap between alerts and the 5,000-row sample is handled are undecided.
6. How `LinearExplainer` will represent the fitted logistic pipeline's imputation and scaling (so SHAP values match the pipeline's log-odds output) is an implementation detail to confirm in S3.
7. The timing protocol (single-row versus batch measurement, warm-up, mean or median) is undecided.
8. Exact file names and schemas for row-level files under `artifacts/shap/` and for committed aggregate files are undecided; also whether a non-model row key may appear in gitignored row-level files needs confirmation under the scope wording.
9. The layer-link table format is undecided: whether ablation increments are shown as PR-AUC only, ROC-AUC only, or both, and how Model A's empty M3 layer is labelled.
10. The edge case of an alert with fewer than 3 positive SHAP contributors is undecided.
11. The S5 tier-hook design (where reason codes appear in tier output and their schema) is undecided and deferred.
