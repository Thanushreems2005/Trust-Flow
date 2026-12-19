# Trust Audit Specification (Frozen)

**Purpose.** Freeze the protocol for three pre-set trust audits — Audit 1 Leakage, Audit 2 Drift, and Audit 3 Shortcut dependence — before any audit code, tests, or execution exists. This step is documentation only: it performs read-only inspection, writes no code, installs nothing, runs no model, and opens no `.npz` score array.

**Inputs.** Read-only frozen artifacts and records only: feature manifests/feature lists under `data/features/` (train and validation windows only), raw labels only for train/validation joins, saved final estimators under `models/` for feature-name and hash checks only (never refit), recorded aggregate JSON/docs (`models/model_a/*.json`, `models/model_b/*.json`, `models/ieee_cis/**/*.json`, `models/hardening/*.json`, `docs/*.md`, `docs/*-raw.json`), existing tests, and the validation-only reference `artifacts/policy_study/validation_scores_model_a_xgboost.npz` for Audit 3 only. No test rows, test labels, or test score arrays are inputs.

**Outputs.** This frozen specification. Later A3/A4 runs produce only `docs/trust-audit-results.md` and one raw JSON aggregate, `docs/trust-audit-raw.json`. No output is written under `data/`, `models/`, or `artifacts/`. No row-level labels, scores, `event_sequence`, or `TransactionID` arrays are committed.

**How to run.** Not executable at freeze. A2 writes toy-data tests first; A3 implements and runs each audit once after those tests pass; A4 writes the results document from the aggregate JSON, following section 8.

**Used by.** The A2–A4 implementation and audit run, the A4 trust-audit results report, and thesis/reviewer inspection of leakage, drift, and shortcut-dependence evidence for the frozen headline models.

**Freeze rule.** This specification is frozen before any audit code exists. Any later change to scope, pass rules, statuses, seeds, thresholds, inputs, outputs, run count, or no-test-use/no-refit rules requires a dated amendment written before the affected run; it must not be changed silently after seeing results.

## 1. Scope, three audits, statuses, and reporting rule

### Audit set and model scope

The three pre-set audits are:

1. **Audit 1 — Leakage** (section 2): label-shuffle control, forbidden-column control, and time-order/equivalence checks.
2. **Audit 2 — Drift** (section 3): validation-to-test precision and alert-rate drift from recorded aggregate numbers only.
3. **Audit 3 — Shortcut dependence** (section 4): removal of `hour_of_day`/`day_of_week` from Model A XGBoost, a time-only model, and exploratory Model B mirror if its OOF routine exists.

The frozen estimator scope is every final estimator and configuration with recorded validation and test metrics:

| Dataset/configuration | Estimators | Final feature count |
|---|---|---:|
| Model A | logistic, XGBoost, Isolation Forest | 27 |
| Model B | logistic, XGBoost, Isolation Forest | 35 |
| IEEE-CIS `primary` | logistic, XGBoost, Isolation Forest | 66 |
| IEEE-CIS `sensitivity_c` | logistic, XGBoost, Isolation Forest | 66 |
| IEEE-CIS `secondary_vendor` | logistic, XGBoost, Isolation Forest | 441 |

The **headline nine** are Model A, Model B, and IEEE-CIS `primary`; the six `sensitivity_c`/`secondary_vendor` estimators are reported as supplementary IEEE-CIS rows. All 15 are reported wherever recorded numbers exist.

### Status values

Every component check and every audit gets exactly one status from `PASS`, `FAIL`, or `INCONCLUSIVE`:

- **PASS:** every required check in scope completed and met its pre-set rule.
- **FAIL:** at least one required check in scope completed and violated its pre-set rule.
- **INCONCLUSIVE:** no required check failed, but at least one required check or operand was missing, not run, or undefined/non-finite, so PASS cannot be established.

An overall audit status is `FAIL` if any required component is `FAIL`, `PASS` only if every required component is `PASS`, and `INCONCLUSIVE` otherwise. Known/expected failures do not get special status: they must be reported as `FAIL`. Every result is reported, including `NaN`/undefined values, `FAIL`, and `INCONCLUSIVE`; no estimator or check is omitted. Exploratory Model B results in Audit 3 are labelled exploratory and do not change the required Audit 3 status.

**Reason.** The brief requires three pre-set audits with pre-set pass rules, explicit `PASS`/`FAIL`/`INCONCLUSIVE` statuses, and every failure reported; this section fixes the scope and status semantics before any result is observed.

## 2. Audit 1 — Leakage

### 1a. Label shuffle, seed 2026

**Scope.** Applies to the ten frozen supervised final estimators: Model A logistic and XGBoost; Model B logistic and XGBoost; and logistic and XGBoost for IEEE-CIS `primary`, `sensitivity_c`, and `secondary_vendor`. Isolation Forest is not label-shuffled because its recorded `fit_uses_labels` is `false`; it is still covered by 1b and 1c.

**Procedure.** For each supervised estimator:

1. Shuffle **training labels only** with a fresh `numpy.random.default_rng(2026)` permutation. Keep the frozen feature list, row order, preprocessing/factory settings, selected hyperparameters, and estimator `random_state=0` unchanged.
2. Fit a fresh diagnostic model on the training window only. This is a new audit diagnostic, not a refit or replacement of any saved frozen model.
3. Score the unchanged validation window and labels only:
   - Model A: fit on steps 1–500 (emitted `TRANSFER`/`CASH_OUT` rows), score steps 501–620.
   - Model B: use the frozen three time-ordered expanding folds inside steps 721–1056 (`TimeSeriesSplit(n_splits=3)`) with shuffled labels in each fold's training rows and unchanged validation labels; drop the unscored initial block before metrics.
   - IEEE-CIS: fit on the frozen train window and score the frozen validation window using the timestamp/window assignments below; no test rows.
4. Compute validation PR-AUC with `average_precision_score` against unchanged validation labels.
5. Pass iff validation PR-AUC is **≤ 1.5 × the validation fraud rate** on the unchanged rows used for scoring. Frozen rates and limits:
   - Model A: 1,286 / 86,155 = `0.0149265858046544`; limit `0.0223898787069816`.
   - Model B OOF-scored rows: 458 / 110,016 = `0.004163030831879`; limit `0.0062445462478185`.
   - IEEE-CIS validation (all configurations): 2,617 / 75,560 = `0.0346347273689783`; limit `0.0519520910534674`.

A shuffled validation PR-AUC above its limit is `FAIL`; missing/undefined output with no failing check is `INCONCLUSIVE`. Test rows are never used.

### 1b. Zero forbidden columns

Check every final manifest/feature list, model matrix column list, and saved estimator's fitted `feature_names_in_` across all 15 estimators. Key columns (`event_sequence`, `TransactionID`) are join identifiers, not model features; only feature names are tested.

Zero exact matches and zero forbidden target-like name hits are required for `PASS`; any hit is `FAIL`.

- **Model A and Model B exact forbidden names** — union of the loader's `FORBIDDEN_FEATURE_COLUMNS` and the F7a audit list: `event_sequence`, `label`, `step`, `window`, `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `dataset_source`, `account_compromised`, `ato_signals`, `nameOrig`, `nameDest`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `recipient_kind`. The Model A balance ablation is not a deployable input and is not used here.
- **Model A and Model B target-like substrings** — recorded F7a tokens `label`, `fraud`, `ato`, `target`; no approved exceptions.
- **IEEE-CIS exact forbidden names** — recorded loader set `isFraud`, `isFlaggedFraud`, `TransactionID`, `TransactionDT`, `event_sequence`, `card1`, `card2`, `card3`, `card4`, `card5`, `card6`, `addr1`, `DeviceInfo`, `DeviceType`, `id_30`, `id_31`, `id_33`, `label`, `window`, `step`; plus any `id_*` prefix and target-like substrings `fraud`, `target`, `label`, `is_`, `ground_truth`, `outcome`.

### 1c. Time order, IEEE hour 3736 boundary, T1–T5, and streaming equivalence

Check the frozen ordering and split contracts without reading test rows:

1. **Event order and split rules.**
   - Model A/B engine order is `(step, event_sequence)`; Model A emits only `TRANSFER`/`CASH_OUT` rows but processes all rows for state; windows are Model A train 1–500, validation 501–620, test 621–743; Model B history 1–720 (not fitted; zero positives), train window raw `validation` 721–1056, test 1057–1560.
   - IEEE-CIS order is `(TransactionDT, TransactionID)` ascending, with protocol hour `step = TransactionDT // 3600`. The split is by raw timestamp, never random rows: train `86,400 <= TransactionDT <= 11,093,712`; validation `11,093,712 < TransactionDT <= 13,452,421`; test `TransactionDT > 13,452,421`.
   - **Hour 3736 is shared by IEEE-CIS validation and test** because `step` is a floor bucket: the validation endpoint `13,452,421` and the first test timestamp `13,452,422` both map to hour 3736. Hour 3081 is likewise shared by train and validation at the train endpoint `11,093,712`. Window membership must use recorded `window` label/timestamp boundaries, never `step` alone.
2. **T1–T5 tests.** Run and report `tests/test_features_engine.py` T1 append-future, T2 batch equals stream, T3 hand-computed fixture, T4 no label/audit columns, T5 same-step input order, together with the IEEE-CIS feature fixture tests for append-future and same-step shuffle/order in `tests/test_ieee_cis_features.py`. Any failing required test is `FAIL`.
3. **Streaming equivalence.** Run the streaming-equivalence unit tests in `tests/test_streaming_equivalence.py` on toy fixtures. Report the recorded K3 fake-broker evidence from `docs/kafka-equivalence-results.md` (steps 1–200: all feature max absolute differences `0.0`, zero NaN/flag mismatches, unchanged model SHA-256 hashes) as recorded evidence; do not claim a real Kafka-broker run, and do not rerun it as part of this audit.

`PASS` requires every required check and test above to pass; any split/order violation or failed required test is `FAIL`; missing evidence with no failure is `INCONCLUSIVE`.

**Reason.** The brief pre-sets Audit 1's three leakage controls and seed-2026 threshold; recorded docs establish the forbidden-input contract, T1–T5 order tests, the shared IEEE-CIS hour 3736 boundary, and the K3 streaming-equivalence evidence, so the audit must check those exact frozen points without new test scoring.

## 3. Audit 2 — Drift from recorded numbers only

**Inputs.** Recorded aggregate numbers only, read from the frozen JSON artifacts: `models/model_a/final_results.json`, `models/model_a/if_final_results.json`, `models/model_b/final_results.json`, `models/model_b/if_final_results.json`, `models/ieee_cis/dev_results.json`, and `models/ieee_cis/<configuration>/final_metrics.json` for `primary`, `sensitivity_c`, and `secondary_vendor` (or the recorded copies in `docs/complete-metrics-raw.json`). No model, feature table, raw row, or score archive is opened for this audit.

For every estimator/configuration in the 15-estimator scope:

- Read validation precision at the frozen validation threshold and test precision at the same frozen threshold.
- Compute validation alert rate = `(validation TP + validation FP) / validation rows` and test alert rate = `(test TP + test FP) / test rows` from the recorded confusion counts.
- Compute `precision_difference = |test precision - validation precision|` and `alert_rate_ratio = test alert rate / validation alert rate`.

**Pre-set pass rule.** An estimator is `PASS` iff both:
1. `precision_difference <= 0.10`, and
2. `alert_rate_ratio` is finite and `0.5 <= alert_rate_ratio <= 2.0`.

Boundary values are inclusive. If a required recorded value is missing/non-finite (for example undefined precision when `TP + FP = 0`, or a zero validation alert-rate denominator), that criterion cannot establish PASS; if the other criterion is evaluable and violated, the estimator is `FAIL`; if neither criterion is violated but an operand is undefined/missing, it is `INCONCLUSIVE`. Every estimator's raw values and status must be reported, including failures and supplementary IEEE-CIS rows. Thresholds must never be changed or re-selected.

The known recorded IEEE-CIS `primary` XGBoost failure must be reported: validation precision `0.5000` vs test precision `0.0968` (difference `0.4032 > 0.10`) and alert-rate ratio about `4.274 > 2.0`, hence `FAIL`. Audit 2 overall status follows section 1 (`FAIL` if any required estimator fails).

**Reason.** The brief fixes a recorded-numbers-only drift audit with the two pre-set inequalities and explicitly requires reporting every estimator, including the known IEEE-CIS primary XGBoost failure, without scoring test data again.

## 4. Audit 3 — Shortcut dependence

### Required Model A XGBoost checks

Both required models are fresh diagnostic fits using the frozen Model A `xgboost_factory`/preprocessing and selected XGBoost settings: `n_estimators=300`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `min_child_weight=2`, `reg_lambda=1.0` (with the factory's training-label-derived `scale_pos_weight` unchanged). Fit on Model A steps **1–500** (`TRANSFER`/`CASH_OUT` rows as frozen) and score validation steps **501–620 only**. Never fit or score test.

1. **No-time-feature XGBoost.** Use the frozen 27-feature Model A feature list with `hour_of_day` and `day_of_week` removed (25 features). Compute validation PR-AUC with `average_precision_score`. The full-model reference validation PR-AUC is the value computed from the saved full-model Model A XGBoost validation scores in `artifacts/policy_study/validation_scores_model_a_xgboost.npz` (read-only; arrays `event_sequence`, `step`, `label`, `score`; steps 501–620). The recorded full-model validation PR-AUC in `models/model_a/final_results.json` is `0.5433` and is a reported cross-check, not a replacement for the saved-file reference. Relative drop = `(reference PR-AUC - no-time PR-AUC) / reference PR-AUC`. **PASS iff relative drop <= 0.20 (20%)**; a reference PR-AUC <= 0 or non-finite is `INCONCLUSIVE` unless another required check fails.
2. **Time-only model.** Use only `hour_of_day` and `day_of_week` as inputs, fit and score on the same train/validation rows with the same XGBoost settings. Let Model A validation fraud rate be `1,286 / 86,155 = 0.0149265858046544`; its twice limit is `0.0298531716093088`. **PASS iff validation PR-AUC <= 2 × validation fraud rate (`<= 0.0298531716093088`).**

Required Audit 3 status: `PASS` iff both checks pass; `FAIL` if either fails; `INCONCLUSIVE` if no check fails and a required value is undefined/missing.

### Model B exploratory mirror

The frozen Model B OOF routine exists: `time_ordered_folds` and `out_of_fold_predictions` use `TimeSeriesSplit(n_splits=3)`; the frozen OOF validation metrics score 110,016 of 146,690 rows (458 positives) after dropping the unscored initial block. Because it exists, run the analogous exploratory checks on Model B XGBoost in steps 721–1056 using time-ordered OOF validation scores and unchanged labels: remove `hour_of_day` and `day_of_week` (reference: recorded Model B XGBoost validation PR-AUC `0.16230866641023795`, validation fraud rate `458/110,016 = 0.004163030831879`), and fit a time-only hour/day model against the same `2 ×` rate limit `0.008326061663758`. Report metrics and statuses with the explicit label **exploratory**; do not let them change the required Model A Audit 3 status. If the OOF routine were absent, report exploratory as not run/`INCONCLUSIVE`.

**Reason.** The brief pre-sets Audit 3's Model A feature removals, training/validation steps, saved validation-score reference, 20% drop rule and 2× fraud-rate rule, and restricts Model B to an exploratory check only if its OOF routine exists; the recorded artifacts and routine are the required inputs.

## 5. No test scoring or new test use

No audit may read, join, score, retrain on, select on, or report a new metric from test rows, test labels, or test score arrays. In particular:

- Model A steps 621–743, Model B steps 1057–1560, and IEEE-CIS test rows/timestamps are never loaded by Audit 1 or Audit 3.
- No `.npz` file containing test scores is opened.
- Audit 2 may read only already-recorded aggregate test precision, counts, and validation/test metrics from JSON; it must not load the score arrays that produced them.
- The only `.npz` permitted in any audit is the validation-only reference `artifacts/policy_study/validation_scores_model_a_xgboost.npz` in Audit 3, read-only.
- No audit writes under `data/`, `models/`, or `artifacts/`.

Any test-window access or new test scoring is a protocol violation and `FAIL`/stop, not a result.

**Reason.** The brief forbids test scoring and new test use; recorded protocols already score the test window once, and allowing test-derived values into these audits would invalidate their diagnostic interpretation.

## 6. No refit of frozen models, every result reported, one run per audit

- **No refit or mutation of frozen models.** Saved estimators, thresholds, feature lists, selections, and metric artifacts under `models/` are read-only and must never be refit, overwritten, or deleted. Record pre/post SHA-256 hashes for referenced frozen model files in the aggregate output. Fresh diagnostic fits required by Audit 1a (shuffled labels) and Audit 3 (ablated/time-only models) are separate audit models using frozen settings; they are never saved over frozen artifacts and must not be scored on test.
- **Report every result.** Every audit, component, estimator, status, undefined/NaN value, and failure is reported in the aggregate JSON and results document. No failed or inconclusive result may be omitted, hidden, or replaced.
- **One run per audit after tests are written.** A2 writes toy-data tests and they must pass before A3. A3 executes each audit exactly once against the permitted inputs. Do not rerun an audit to obtain a different result; any execution failure is reported as the run's result/status, not silently retried with changed rules or data.

**Reason.** The brief requires no refit of frozen models, every result reported, and one run per audit after tests are written; the recorded policy-study freeze also treats refits, reselection, or silent omission as making a comparison uninterpretable.

## 7. Outputs

Only two committed audit-output files are allowed:

1. **`docs/trust-audit-results.md`** — human-readable results covering all three audits, every estimator/check, component and overall statuses, failures/`INCONCLUSIVE` cases, limits, and open items.
2. **`docs/trust-audit-raw.json`** — one aggregate raw JSON record containing pre-set thresholds/limits, seed/method labels, aggregate metrics/confusion-derived rates, all statuses/reasons, recorded reference values, and hash-guard results.

The raw JSON must contain aggregate values only: no row-level labels, scores, `event_sequence`, `TransactionID`, `step` arrays, or model binaries. No other run outputs are committed. Any audit code/tests added later are implementation, not permitted run outputs, and must not write under `data/`, `models/`, or `artifacts/`.

**Reason.** The brief fixes the outputs to `docs/trust-audit-results.md` plus a raw JSON aggregate only; keeping row-level arrays and models out also follows the repository's existing aggregate-raw-JSON convention and non-disclosure of per-row artifacts.

## 8. Run plan

- **A1 — Freeze (this step).** Documentation only: read-only inspection of recorded docs/JSON/file names, create this specification, commit it, and stop. No code, install, model run, or score read.
- **A2 — Tests on toy data first.** Write unit tests with toy scores/labels/fixtures before implementation. Cover the status aggregation rules, both Audit 2 inequalities including inclusive boundaries and NaN/zero-denominator handling, seed-2026 label-shuffle determinism and validation-only scoring, forbidden-name checks, IEEE timestamp split/hour-3736 boundary and window selection (including hour 3081), T1–T5/order checks, Audit 3 relative-drop and 2× limits, guards that refuse test rows/test score files, and hash-preservation checks. No real data or score file is read in A2.
- **A3 — Implement and run once.** Implement the audit only after the toy tests pass; run each audit once on the permitted inputs; write the aggregate raw JSON; verify frozen-artifact hashes are unchanged and that test paths were never opened.
- **A4 — Results document.** Write `docs/trust-audit-results.md` from `docs/trust-audit-raw.json`, reporting all three audits, every per-estimator/component result, all failures/`INCONCLUSIVE` cases, the known IEEE-CIS primary XGBoost drift failure, limits, and open items. No new data or score input is read.

**Reason.** The brief prescribes this work order — toy-data tests first (A2), then implementation and a single run per audit (A3), then the results document (A4); a separate results document keeps the frozen protocol distinct from observations.

## 9. Limits

- The audits are diagnostics, not new model selection, retraining, or additional test evidence; they cannot prove the absence of all leakage, shortcuts, or drift.
- Audit 1a is a single label-shuffle diagnostic at seed 2026 per supervised estimator; it tests label dependence only and does not establish causality or explain all estimator differences. Audit 1b checks names/contracts, not whether a permitted feature proxies the label; Audit 1c uses toy tests plus recorded fake-broker equivalence (steps 1–200) rather than a real Kafka broker or full test-window streaming proof.
- Audit 2 uses only recorded aggregate metrics at frozen thresholds. It can detect precision/alert-rate drift on those aggregates but cannot separate score-scale drift, prevalence shift, or feature drift; small positive/alert counts can yield `NaN` precision or unstable ratios. Sensitivity/vendor IEEE-CIS configurations are supplementary and use masked vendor features, which cannot be interpreted feature-by-feature.
- Audit 3 covers only Model A XGBoost time-feature removal and a time-only hour/day model on the frozen train/validation split, plus an exploratory Model B OOF mirror. It does not test every shortcut, estimator, or dataset, and the single temporal split limits generalisation claims.
- Model B has no separate labelled validation window: its OOF validation has 110,016 scored rows (458 positives) inside the training window and is exploratory, not a held-out validation result; its history window has zero positives and cannot be fitted.
- IEEE-CIS limitations from the frozen protocol remain: one time period, entity key/proxy is not verified identity, `TransactionDT` origin is unknown so hour buckets are an assumption, `R_emaildomain` validation coverage is below 20%, and hours 3081/3736 are shared at timestamp boundaries so step alone cannot define windows.
- No audit accesses the test window; therefore these audits add no new test-set evidence and cannot validate or replace the existing single test runs.

**Reason.** The brief requires a limits section and the recorded protocols explicitly list these diagnostic, coverage, boundary, proxy, fake-broker, and no-test-use limitations; stating them prevents overclaiming from the audits.

## 10. Open items

- **Audit implementation and execution are not started.** No audit code/tests exist; A2 toy tests, A3 implementation/single runs, and A4 results documentation remain pending.
- **Seed-2026 PR-AUC label-shuffle results are not yet produced.** Recorded shuffle checks used seed 0 (dev) and seeds 0–9 (hardening) and recorded ROC-AUC summaries; the frozen Audit 1a seed-2026 validation PR-AUC check must be run for the ten supervised estimators.
- **Audit 3 reference `.npz` was not opened during freeze.** Its existence/path was confirmed read-only; A3 must load it read-only, compute the full-model validation PR-AUC from its saved validation arrays on steps 501–620, and report the result/cross-check against recorded `0.5433` without altering the file.
- **Model B exploratory dependence.** Model B uses in-train OOF scores only; its exploratory Audit 3 mirror depends on the unchanged `time_ordered_folds`/`out_of_fold_predictions` routine and must remain labelled exploratory.
- **Known drift failures must be reported, not fixed.** Inspection already shows recorded Audit 2 failures (including IEEE-CIS primary XGBoost precision `0.5000 -> 0.0968`, ratio `~4.274`; Model A logistic/XGBoost alert-rate ratios above 2; Model B logistic/XGBoost failures; undefined Model A Isolation Forest precision) and headline passes for Model B Isolation Forest and IEEE-CIS primary logistic. Thresholds/models are frozen; no retuning or threshold change is permitted.
- **IEEE-CIS boundary tests.** The shared hour 3736 boundary (and hour 3081 train/validation boundary) require A2 toy fixture tests and window-label/timestamp guards; they are pending implementation.
- **Streaming evidence scope.** The full K3 equivalence replay (steps 1–200, fake broker) is recorded evidence, not rerun here, and real-broker/full-test-window equivalence remains outside this audit.
- **Implementation file layout.** Only the two run-output paths are fixed by this spec; audit module/test filenames are to be chosen during A2/A3 and must not create outputs under `data/`, `models/`, or `artifacts/`.

**Reason.** The brief requires an open-items section and a stop after freezing; these are the unresolved implementation/execution dependencies left after read-only inspection, recorded without changing any frozen audit rule.

## 11. Amendment 1 (dated 2026-12-19, before any run)

**11.1 Audit 1a validation ROC-AUC.** For each seed-2026 shuffled run in Audit 1a, also record the validation ROC-AUC of the shuffled-label scores via `roc_auc_score`. The ROC-AUC is descriptive only and has no effect on any pass/fail status. Report any value outside `[0.4, 0.6]` as `"unexplained deviation"`.

**Reason.** Recorded shuffled ROC-AUCs were below 0.5 (Model B XGBoost 10-seed mean `0.3652`, std `0.0314`) and the PR-AUC rule is one-sided.

**11.2 Audit 3 control run.** Before the Audit 3 no-time check is judged, fit a fresh full 27-feature Model A XGBoost with identical code, seed, and settings on steps 1–500, and score steps 501–620. If `|control PR-AUC - reference PR-AUC| / reference PR-AUC > 0.05`, the no-time check is `INCONCLUSIVE`. The control is not a separate audit run and does not produce an audit status of its own.

**Reason.** Otherwise retrain noise is confounded with feature removal.

**11.3 Audit 2 prevalence reporting.** In addition to its existing outputs, A4 reports the validation and test fraud rates, their ratio, and the threshold-selection rule for each estimator, quoted from `docs/model-results.md` and `docs/ieee-cis-results.md`. The documented figures are: Model A validation steps 501–620, 86,155 rows and 1,286 positives (`1.4927%`), and test steps 621–743, 38,475 rows and 1,366 positives (`3.5504%`), ratio `~2.379`; Model B out-of-fold validation 110,016 rows and 458 positives (`0.4163%`), and test steps 1057–1560, 209,446 rows and 951 positives (`0.4541%`), ratio `~1.091`; IEEE-CIS validation prevalence `0.034635` and test prevalence `0.034897`, ratio `~1.008`. Threshold-selection rules are quoted per estimator: PaySim uses `precision >= 0.50 (max recall)` for all four frozen selections, with the maximum-F1 fallback recorded where 50% precision is unreachable; IEEE-CIS uses `validation precision at least 0.50 with maximum recall; when unreachable, the maximum-F1 fallback is recorded`, with the per-estimator rule recorded in the results table. This reporting is descriptive only and has no effect on any pass/fail status.

**Reason.** The limits section says prevalence shift cannot be separated.

**11.4 Audit 1c test-file inspection.** Before running the existing tests, A2 reads `tests/test_features_engine.py`, `tests/test_ieee_cis_features.py`, and `tests/test_streaming_equivalence.py` and confirms that none opens test-window data. If any of them does, that check is `INCONCLUSIVE` (not run) and is reported as such.

**Reason.** A2 must not run an existing test that opens test-window data; if one does, the check is `INCONCLUSIVE` (not run) and reported.

**11.5 No other changes.** This amendment changes no pass rule or threshold in sections 1–10, except for adding the `0.05` tolerance in 11.2.

**Reason.** Sections 1–10 remain frozen; the only added tolerance is the `0.05` control tolerance in 11.2.

## 12. Amendment 2 (dated 2026-12-19, before any run)

**12.1 Meaning of "loaded" in section 5.** A test row counts as loaded only if it is retained in memory after the read step, joined, fitted on, scored, hashed or reported. Feature and raw label files hold all windows in one file, so a transient read cannot be avoided. Required: (a) Model A/B audit loaders read in chunks of 100000 rows in file order, stop at the first chunk containing a row beyond the last allowed step (Model A validation end 620; Model B train end 1056), and drop every row beyond that step from that chunk before any join. (b) They verify step is non-decreasing in file order and that row counts equal the recorded counts (Model A train+validation 2,731,934 rows; Model B history 319,680 + train 146,690). A mismatch makes that check INCONCLUSIVE with the reason. (c) IEEE-CIS uses `load_ieee_cis_frame(windows=("train","validation"), allow_test=False)`; it reads full files transiently and filters at once. (d) Test rows are never retained, fitted, scored, hashed or reported. (e) A4 limits disclose the transient read.

**Reason.** A3-0 found feature CSVs and raw label files are single files with all windows, so reading zero test bytes is impossible; what matters is that no test row participates.

**12.2 Audit loaders must not call `load_model_a`, `load_model_b`, `split_model_a` or `split_model_b`.** New loader code is verified against them on toy files only.

**Reason.** those functions return test rows (src/models/step01_load_training_tables.py:186-290).

**12.3 Frozen settings and feature lists come from recorded JSON (`final_results.json`, `dev_selection.json`, `frozen_*.json`), read-only.** Assert feature counts: Model A 27, Model B 35, IEEE primary 66, sensitivity_c 66, secondary_vendor 441.

**Reason.** IEEE uses different frozen settings than Model A/B (src/models/ieee_cis/config.py:146-147); recomputing selection could drift.

**12.4 Each check runs in isolation.** An exception or memory error is recorded as that check's INCONCLUSIVE with exception class and message, and is not retried.

**Reason.** section 6 says an execution failure is reported as the result, not retried.

**12.5 No pass rule or threshold in sections 1-11 changes.**

**Reason.** sections 1-11 remain frozen.
