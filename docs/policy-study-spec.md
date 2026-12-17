# Policy Study Specification (Frozen)

**Purpose.** Define, before any policy code runs, how four threshold policies are evaluated for alert usability under temporal drift, so that results cannot be chosen after seeing test behaviour. This is a docs-only freeze; no score, model, feature table, or raw row is read in P1b.

**Inputs.** The frozen validation score files produced in P1a at commit `e543d61` under `artifacts/policy_study/` (gitignored): `validation_scores_model_a_xgboost.npz`, `validation_scores_model_a_logistic.npz`, `validation_scores_ieee_cis_primary_xgboost.npz`, `validation_scores_ieee_cis_primary_logistic.npz`. The frozen test score files already saved under `models/model_a/` and `models/ieee_cis/primary/` (gitignored), plus the frozen validation thresholds and metrics recorded in `models/model_a/final_results.json` and `models/ieee_cis/primary/frozen_*.json`. No other input is permitted.

**Outputs.** This specification. Later rounds produce policy metrics, block-bootstrap intervals, frozen parameter records, and a results document. All derived artifacts go under `artifacts/policy_study/`; `docs/` receives only the frozen spec (P1b) and the results document (P5). Nothing is written inside `data/` or `models/`.

**How to run.** P1b is not executable. P2-P5 implement and run the protocol described here. Any command used in P3 or P4 must be recorded with its output; the test-scoring run in P4 must be a single declared execution.

**Used by.** The P2 test suite, the P3 validation tuner, the single P4 test run, the P5 results document, and the thesis section on drift-robust thresholding.

## 1. Question

When data drifts between validation and test, which threshold policy keeps alerts usable: a frozen threshold, a label-free alert budget, a delayed-label recalibration, or an oracle upper bound?

**Why.** The existing headline results used one static validation threshold, and no alternative was compared, so the project currently cannot say whether that choice was the drift-robust one. This study isolates the threshold policy as the only variable.

## 2. Motivation (already observed, not a new result)

In the IEEE-CIS primary configuration, XGBoost precision at the frozen threshold was 0.50 on validation and fell to 0.097 on test. Logistic regression at its own frozen threshold held. This is an observed result from the completed IEEE-CIS round, not a finding of this study.

**Why.** A five-fold precision collapse on the same frozen model and threshold is the concrete failure the policy study must explain and, if possible, mitigate. Because the observation is already in the record, the study is a follow-up comparison, not a re-discovery.

## 3. Policies

Let `s` be a row's score, `t` its stored step, `tau_frozen` the validation threshold recorded for that dataset and estimator, `b` the alert budget from section 4, and `p*` the target precision from section 4.

- **S1 — static frozen threshold.** Alert when `s >= tau_frozen`. The threshold is identical for every test row. This is the incumbent policy that produced the headline results.
- **S2 — alert budget (causal, label-free).** At step `t`, build the trailing pool from rows with step `t-W <= s < t`, the exact `W` past steps `t-W` through `t-1`: validation scores in that range up to the validation end, plus test scores in that range. If the pool holds fewer than 500 rows, use `tau_frozen`; otherwise set `tau_t` to the empirical `(1-b)` quantile of that pool, using the higher quantile convention so the alert share does not exceed `b`. Alert when `s >= tau_t`. No label is read by the threshold rule.
- **S3 — delayed recalibration.** At step `t`, use labels from past windows only: all validation labels (historical, available at test start) plus test labels for rows whose step is at most `t-D`, because labels arrive `D` steps late. If that labelled pool holds fewer than 500 rows or fewer than 20 positives, use `tau_frozen`. Otherwise choose `tau_t` from 1,000 quantile candidates of the labelled pool's scores: the threshold with maximum recall subject to precision at least `p*`; if no candidate reaches `p*`, use `tau_frozen` for that block. Recompute only at 24-step block starts and hold the threshold for the whole block; the label pool expands to include every arrived label. Alert when `s >= tau_t`.
- **S4 — oracle (upper bound only).** Using the full test labels, choose the threshold whose test precision is closest to `p*`, with higher recall breaking ties and no additional minimum-precision constraint. S4 is reported only as an upper bound. It is never deployable, never used for tuning, never used to set tiers, and must carry the label `ORACLE — NOT DEPLOYABLE` in every table.

**Why.** The four policies separate the mechanisms that could explain drift robustness: doing nothing (S1), reacting to score drift without labels (S2), reacting to realised labels after a realistic delay (S3), and the best achievable if labels were free (S4). Reporting S4 as a labelled bound prevents it from being mistaken for a deployable result.

## 4. Budget and target precision

For each dataset and estimator, the **alert budget** `b` is the share of validation rows with `s >= tau_frozen`. The **target precision** `p*` is precision on validation at `tau_frozen`, computed as `TP / (TP + FP)` among flagged validation rows. Both values come from the saved validation artefacts, not from test. For the four in-scope combinations, the recorded validation precision at `tau_frozen` is 0.50 for Model A XGBoost, Model A logistic, and IEEE-CIS primary XGBoost, and 0.2017 for IEEE-CIS primary logistic.

Model B has no validation window. Its `b` and `p*` come from the in-train out-of-fold aggregates recorded in `models/model_b/dev_selection.json`, which P3 reads but never modifies. If that file or either required aggregate is absent, Model B is dropped from the study. Model B stays exploratory in every case.

**Why.** S2 needs a fixed alert volume to preserve, and S3 and S4 need a fixed precision goal; both must be defined on validation so that every policy is measured against the same incumbent operating point rather than against a test-derived target. Model B needs a declared non-test source for the same two quantities, and dropping it when that source is missing avoids inventing a target from its test window.

## 5. Scope and time unit

| Dataset | Estimators | Validation | Test | Status |
|---|---|---:|---:|---|
| Model A (PaySim) | XGBoost, logistic | steps 501-620; 86,155 rows; 1,286 positives | steps 621-743; 38,475 rows; 1,366 positives | primary |
| IEEE-CIS primary | XGBoost, logistic | steps 3081-3736; 75,560 rows; 2,617 positives | steps 3736-4391; 76,855 rows; 2,682 positives | primary |
| Model B (synthetic_ato) | XGBoost, logistic | none (steps 721-1056 are the training window) | steps 1057-1560; 209,446 rows; 951 positives | exploratory |

Model B has no validation window. Its `W` and `D` are copied from the Model A choices, per estimator, before Model B's test scores are touched by this study. Every Model B number is marked **exploratory**, including its tables and any figure caption. Model B is synthetic-only: no Model B result supports a claim about real traffic.

The time unit is the stored `step` (hour) for all three datasets: raw PaySim hour, `TransactionDT // 3600` for IEEE-CIS, and the synthetic hour for Model B. There is no day bucket anywhere in this study.

**Why.** These are the only datasets with frozen models and saved scores in the repository, and P1a saved validation scores for the two that have a validation window. Model B is included only because its test scores already exist, and it is labelled exploratory so it cannot be pooled with the validation-backed results. Fixing one time unit prevents the earlier day-bucket ambiguity from changing a window length between rounds.

## 6. Parameters and validation selection

`W` is in `{24, 48, 168}` steps and belongs to S2 only. `D` is in `{24, 72}` steps and belongs to S3 only. S1 and S4 have no parameters. `W` and `D` are tuned separately.

Parameters are chosen on the saved validation score files only: `artifacts/policy_study/validation_scores_*.npz` from P1a at commit `e543d61`. No test score is read in P3. Validation tuning applies each policy to validation rows under the same look-back rule as section 7, with `b` and `p*` computed on the full validation window. Below the minimum history in section 3, the policy falls back to `tau_frozen`; because only validation scores were saved, this warm-up inside validation is a limit of the tuning window, not a train-window result.

Selection rule: choose the `W` for S2 and the `D` for S3 with the smallest primary metric on validation. For S2 ties, choose the larger `W`; for S3 ties, choose the larger `D`. The chosen values are written per dataset and estimator to `artifacts/policy_study/frozen_parameters.json` before any test use and are not revised after P4 starts. Model B copies the per-estimator `W` and `D` chosen on Model A (PaySim).

**Why.** Fixing the candidate grids and the tie-break before scoring prevents a search over test behaviour. Selecting on the primary metric matches the metric that decides the study, and separate parameter ownership keeps the two mechanisms from being credited to each other.

## 7. Look-back rule

At any point in the evaluation window, a window or label delay may use earlier validation scores or labels, and earlier rows of the evaluation window, but never a later row. Historical validation data is treated as available at the start of test; `D` delays only labels generated inside the test window. Rows are selected by the stored window label (`validation` or `test`), never by step alone, because IEEE-CIS hour 3736 appears in both validation and test.

**Why.** Causality is the property that distinguishes S2 and S3 from S4; a single later row in a trailing window would turn a deployable rule into an oracle. The IEEE boundary hour makes step-only selection unsafe: a step filter can pull a test row into a validation pool or the reverse.

## 8. Test use

P4 runs S1-S4 on the saved test scores exactly once, using the frozen parameters. The test scores were already read once for the headline results in the earlier model rounds, so this is a second, declared use of the same files. This declaration is made before P4. No test-derived value may change a policy, a parameter, a metric definition, or a tier cutoff.

**Why.** The test window has already been observed, so treating P4 as a first touch would be false. Declaring the second use keeps the record honest while still preventing any additional test-driven tuning.

## 9. Metrics

**Primary:** `|test precision - p*|` for each policy, dataset, and estimator. Precision is `TP / (TP + FP)` at that policy's test-time decision rule. When a policy produces zero alerts, precision is NaN and the primary metric counts that NaN as precision 0, giving `p*`. The number of zero-alert 24-step blocks is reported separately.

**Secondary:** alert-rate deviation `|test alert rate - b|`; recall `TP / (TP + FN)`; and precision spread across 24-step test blocks, reported as the range across blocks with at least one predicted alert. Blocks are assigned from the first test step of that dataset's test window. Undefined precision (no alerts in a block) is reported as undefined and excluded from the range; the count of defined blocks is reported.

**Intervals:** block bootstrap on the test window, 2,000 resamples with seed `2026`, 24-step blocks; a 12-step block run is the sensitivity analysis. Blocks are resampled whole with replacement, the partial final block is kept as its own block, and undefined replicate metrics are counted and excluded from the percentile interval. Percentile 95% intervals are reported for the primary and secondary metrics.

**Why.** The primary metric asks only whether a policy lands on the incumbent's validation precision, which is the operating point users were promised. The secondary metrics catch the failure modes that precision alone hides: preserving precision by flagging almost nothing, losing recall, or averaging over a drift that is concentrated in a few blocks. The block design matches the existing IEEE-CIS bootstrap so intervals are comparable across rounds.

## 10. Rules

- No refit and no retraining of any estimator.
- No new features and no feature-selection change.
- No test tuning of any policy, parameter, metric, or tier.
- Every result is reported, including failures, undefined metrics, and policies that lose to S1.
- No claim beyond these datasets. Model B is synthetic-only; PaySim and IEEE-CIS results do not transfer to each other or to production traffic.
- S4 is always labelled `ORACLE — NOT DEPLOYABLE`.

**Why.** The study's value depends on being a fair comparison of fixed policies on fixed scores; any refit, reselection, or silent omission would make the comparison uninterpretable and would repeat the test contamination the earlier rounds were designed to avoid.

## 11. Run plan

- **P2 — tests first.** Write failing unit tests on toy scores, labels, and windows for every policy rule, the look-back guard, the metric definitions, and the block bootstrap. Red, then implement, then green. No real score file is read.
- **P3 — validation tuning.** Read the four P1a validation files, evaluate the candidate `W` for S2 and `D` for S3 under the look-back rule, apply the selection rule, and write `artifacts/policy_study/frozen_parameters.json`. For Model B, read only the in-train out-of-fold aggregates in `models/model_b/dev_selection.json`; drop Model B if they are absent. No test file is read.
- **P4 — one test run.** Read the saved test scores once, run S1-S4 with frozen parameters, and write policy metrics and bootstrap intervals under `artifacts/policy_study/`.
- **P5 — results document.** Write `docs/policy-study-results.md` with every policy result, failures included, and the declared second use of test scores.

**Why.** Tests before real scores catch policy-rule mistakes on data small enough to inspect by hand; tuning before the single test run preserves the freeze; a separate results document keeps the frozen protocol distinct from what was observed.

## 12. ALLOW / VERIFY / HOLD

Tiers apply to the chosen policy's alerts, ordered by score. **HOLD** is the top 25% of alerts by score, with the count rounded up when 25% is fractional and ties broken by higher score then original row order. **VERIFY** is every other alert. **ALLOW** is every unflagged row. ALLOW appears in every result table, including tables that focus on alerts. The tier cutoffs come from the chosen policy's own test score distribution after P4; they are not learned from labels.

**Why.** Fixed proportions keep the tier rule from being tuned on outcomes, and keeping ALLOW in every table prevents a reader from seeing only the flagged slice. Deriving the cutoffs from the chosen policy's scores, rather than from a guessed absolute score, keeps the tiers meaningful when score scales drift.

## 13. Resolved items (P1c)

1. Model B's budget `b` and target precision `p*` come from the in-train out-of-fold aggregates recorded in `models/model_b/dev_selection.json`, read only. If that file or either aggregate is absent, Model B is dropped. Every Model B result stays exploratory.
2. S2 needs at least 500 past rows. S3 needs at least 500 past rows and at least 20 past positives. Below either minimum, the policy uses `tau_frozen`.
3. With zero alerts, precision is NaN; the primary metric counts that NaN as precision 0. The number of zero-alert 24-step blocks is reported.
4. S3's threshold candidates are 1,000 quantiles of the past labelled scores.
5. S3 recomputes at each 24-step block start only and holds the threshold for the block. Its label pool is every arrived label (expanding). `W` applies to S2 only and `D` applies to S3 only; they are tuned separately.
6. S4 is the test threshold with precision closest to `p*`, ties to higher recall, with no additional minimum-precision constraint, reported only as a bound.
7. Model B copies `W` and `D` by estimator type from Model A.
8. Warm-up inside validation uses `tau_frozen`; this is a stated limit of the validation tuning window.
9. Tiers: HOLD is the top 25% of alerts by score (count rounded up), VERIFY is every other alert, and ALLOW is every unflagged row. ALLOW appears in every table.

**Why.** These decisions close every open item left by P1b before any policy code exists, so P2 tests and later rounds run against one frozen rule set rather than a set of unresolved choices. No score file is read to make them.

## Freeze record

This specification is frozen before P2. Any change to the question, policies, budget or target definitions, scope, parameter grids, selection rule, look-back rule, test-use declaration, metrics, rules, run plan, or tier definition requires a new amendment section written before the affected round. P1b reads no score file and changes no file under `data/` or `models/`.

**Why.** A recorded freeze with an amendment path keeps later rounds from silently rewriting the comparison after seeing results.

## Freeze record (2026-12-16, P1c)

This amendment is dated 2026-12-16 and is frozen before P2. It resolves section 13 and aligns sections 3, 4, 6, 9, 11, and 12 with those decisions. It reads no score file and changes nothing under `data/` or `models/`. Any later change to a resolved decision requires a new dated amendment written before the affected round.

**Why.** A dated amendment makes clear which rule set P2 and later rounds must implement, and prevents the P1b open items from being reopened silently after results are seen.

**Dated freeze record line (2026-12-16, P2c).** S2's trailing pool is exactly the `W` past steps `t-W <= s < t`; S3's no-candidate fallback is `tau_frozen`, and the max-F1 fallback is removed. No score file is read and no file under `data/` or `models/` is changed; this fixes the window and fallback rules before P3 so the strategy implementation and spec agree.
