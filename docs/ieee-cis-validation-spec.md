# IEEE-CIS External Validation Specification (Frozen)

**Purpose.** Define the protocol for external validation of the frozen TrustFlow pipeline on the real IEEE-CIS Fraud Detection data. This is a separate thesis table. It is never mixed with PaySim or synthetic ATO results.

**Inputs.** `data/external/ieee_cis/train_transaction.csv` and `data/external/ieee_cis/train_identity.csv` only. Both files are gitignored under `/data/` and are never committed. The competition test files have no labels and are not used.

**Outputs.** Feature tables, frozen model selections, validation metrics, one guarded test score, and bootstrap intervals under `data/features/ieee_cis/` and `models/ieee_cis/` (both gitignored), plus the thesis table generated later.

**How to run.** This document is frozen before any modelling. Later rounds implement the steps below and use the guard in `src/models/model_utils.py::final_run_guard`.

**Used by.** The IEEE-CIS external-validation round, the thesis results chapter, and later leak-check rounds. It does not alter the PaySim or synthetic ATO protocols.

Frozen against the audited files:

| File | SHA-256 |
|---|---|
| `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |

## 1. Goal

The goal is external validation of the frozen TrustFlow pipeline on real e-commerce transactions from the IEEE-CIS Fraud Detection dataset. The validation is a separate table in the thesis and is never pooled with PaySim or synthetic ATO results. No result from this protocol is used to retune the frozen PaySim or ATO pipeline.

The primary question is whether the TrustFlow transaction, velocity, behaviour, and graph layers retain signal outside the synthetic setting. A secondary question is how much the vendor-provided anonymous C, D, M, and V columns add. The secondary result is reported separately and labelled as vendor features.

## 2. Data provenance and scope

- Use only the two training files listed above.
- Never use the competition test files: they have no labels.
- Never download data or sign in to any service as part of this protocol.
- `isFraud` is the dataset's transaction-level label. It is never a model input.
- The dataset is card-not-present e-commerce from one period, not P2P transfers. See known limits.

## 3. Frozen temporal split

The split is by observed `TransactionDT`, never by random rows. The exact cut points come from `docs/ieee-cis-audit.md`.

| Window | Rule | Rows | Fraud count | Fraud rate | Do-nothing accuracy |
|---|---|---:|---:|---:|---:|
| Train | `min <= TransactionDT <= 11,093,712` | 438,125 | 15,364 | 3.51% | 96.49% |
| Validation | `11,093,712 < TransactionDT <= 13,452,421` | 75,560 | 2,617 | 3.46% | 96.54% |
| Test | `TransactionDT > 13,452,421` | 76,855 | 2,682 | 3.49% | 96.51% |

Exact cut points: `TransactionDT = 11,093,712` ends train and `TransactionDT = 13,452,421` ends validation.

The test window is touched exactly once, later, behind the existing `final_run_guard` pattern used by PaySim and synthetic ATO. Before that guarded run, the test window is used only for row counts and never for feature selection, threshold selection, or reporting.

## 4. Entity proxy

IEEE-CIS has no user identifier. The entity proxy is candidate C from the audit: `card1` alone.

| Candidate | Key | Unique keys | Mean tx/key | Median tx/key | Rows with >=5 earlier | Test keys seen in train |
|---|---|---:|---:|---:|---:|---:|
| A | `card1..card6` | 13,691 | 42.33 | 4.0 | 92.01% | 88.72% |
| B | A + `addr1` | 38,185 | 13.48 | 2.0 | 79.47% | 80.68% |
| C | `card1` | 13,553 | 43.57 | 4.0 | 92.23% | 89.01% |

Candidate C was chosen by history coverage only. Labels and fraud performance were not used. It has the best prior-history coverage and test-key overlap among candidates that are not trivially huge.

`card1` is a PROXY for a customer, not ground truth. A card can be shared, replaced, or used by several people, and one person can hold several cards. All entity-level features inherit this limitation.

The chosen entity key is used only to group prior history and to build graph edges. It is a forbidden model input.

## 5. Event order and time step

Events are ordered by `TransactionDT` and then by `TransactionID`, both ascending. This defines the strict prior-history boundary.

The protocol time step is an hour bucket:

`step = TransactionDT // 3600`

The existing lookback windows of 1, 6, 24, and 168 steps therefore still mean 1 hour, 6 hours, 24 hours, and 7 days. All velocity and history features use only rows in strictly earlier hour buckets, or earlier rows in the same bucket according to the event order when a same-bucket tie is allowed by the existing layer contract.

Raw `TransactionDT` is forbidden as a model input. The hour bucket is the protocol clock and lookback index. A derived time-of-day feature is not part of the frozen M1-M4 layers and requires a separate documented amendment.

## 6. Forbidden inputs

The following are never passed to any estimator:

- `isFraud`.
- `TransactionID`.
- Raw `TransactionDT`.
- The chosen entity key, `card1`.
- Identity device strings used as raw identifiers: `DeviceInfo`, `DeviceType`, `id_30`, `id_31`, `id_33`, and any other `id_*` string field.
- Any audit or derived label column.

Additional precautions, recorded as assumptions:

- The other raw card columns (`card2`, `card3`, `card4`, `card5`, `card6`) are high-cardinality identifiers. They are excluded from the primary run so the entity proxy cannot be reconstructed. They may appear only in a separately labelled ablation, not in the frozen primary result.
- `addr1` is excluded from the primary feature set because it is also a candidate key component in candidate B. It is used only as a graph fallback in M4, as described below.
- Vendor C, D, M, and V columns are excluded from the primary run and appear only in the secondary vendor run.

## 7. Primary run: TrustFlow layers only

The primary run uses only the four TrustFlow layers, built from raw transaction fields that are not vendor C, D, M, or V. All features are strictly prior-only with respect to the event order.

### M1 transaction

- `TransactionAmt` (raw and `log1p`).
- `ProductCD`.
- `addr2`.
- `dist1`, `dist2`.
- `P_emaildomain`, `R_emaildomain`.
- No card columns, no vendor C/D/M/V columns.

### M2 velocity

Prior counts and amount aggregates for the entity proxy at 1, 6, 24, and 168 hour-step windows:

- transaction count.
- amount sum, mean, and maximum.
- distinct `ProductCD` count.
- time since the previous transaction in hours.

### M3 behaviour

Deviation from the entity proxy's prior history:

- amount ratio to prior median and prior mean.
- amount z-score against prior history.
- new `ProductCD` flag.
- new `addr2` flag.
- new `R_emaildomain` flag.
- new `P_emaildomain` flag.
- share of prior transactions that share the current product.

### M4 graph

The graph is run only where a recipient-like column exists. See section 9 for the proposed mapping and its assumptions.

All layers are fit on the training window only. Imputation values, category vocabularies, and any scaling are learned on train and applied unchanged to validation and test.

## 8. Secondary run: vendor features

The secondary run uses the primary features plus the vendor-provided anonymous columns:

- `C1`-`C14`.
- `D1`-`D15`.
- `M1`-`M9`.
- `V1`-`V339`.

The secondary result is reported separately and labelled as vendor features. It never replaces the primary result and is never pooled with it. The vendor columns are masked and not interpretable, so the secondary run answers only whether they add predictive signal.

## 9. Graph mapping for M4

This mapping is a proposal for the only graph-like signal available in IEEE-CIS. It must be labelled as a proxy graph, never as a true payment graph.

### Mapping

- Source node: the chosen entity proxy C (`card1`), acting as the customer/card proxy. The key is used only to identify the node, never as a feature.
- Recipient-like node: `R_emaildomain` when present. If `R_emaildomain` is missing, fall back to `addr1`. If both are missing, the row creates no graph edge.
- Edge: one transaction creates one directed edge from the source node to the recipient-like node at the row's hour bucket. Repeated edges are allowed and keep their transaction count for weighting.
- Edge weight: number of prior transactions between the same source and recipient-like node.

### M4 features

- Source out-degree: number of distinct recipient-like nodes seen for the entity proxy in the lookback window.
- Recipient in-degree: number of distinct entity proxies that reached the recipient-like node in the lookback window.
- New-edge flag: whether this source-to-recipient-like edge has never appeared before in strict event order.
- Prior edge count: number of earlier transactions on the same edge.
- Recipient novelty ratio: prior edge count divided by recipient in-degree.
- Shared-neighbour count: number of recipient-like nodes shared with other entity proxies, if the graph size permits it. Otherwise this feature is omitted and reported as unavailable.

### What it means

An edge means "this card proxy transacted with this recipient email domain or billing-address proxy". It approximates a recurring counterparty, merchant, or location. It is not a payee and it is not a person-to-person transfer.

### Assumptions

- `R_emaildomain` is treated as a recipient-side email domain, following the usual IEEE-CIS column meaning. This is an assumption; the repository has no official data dictionary.
- `addr1` is a coarse billing-address or region proxy, not a merchant identifier. It is only a fallback.
- Shared email domains or addresses are treated as a shared counterparty or location, not as proof of a shared cardholder.
- Missing `R_emaildomain` and missing `addr1` mean no edge. No value is imputed for the graph.
- Device strings are excluded as raw identifiers. No device graph is built.
- If fewer than 20% of rows have a usable recipient-like value, M4 is reported as unavailable and the primary run is reported without M4. This threshold is an assumption.
- `ProductCD` is not recipient-like and is never used as a graph destination.

## 10. Estimators and protocol

Three estimators are run with fixed grids:

- Logistic regression.
- XGBoost.
- Isolation Forest.

Every estimator uses the same selection rule: choose the configuration with the highest validation PR-AUC. The test window is scored once after the selection is frozen.

### Fixed grids

| Estimator | Grid |
|---|---|
| Logistic regression | `C` in `{0.01, 0.1, 1.0, 10.0}`; `class_weight=None`; `max_iter=2000`; median imputation and standardisation fit on train only. |
| XGBoost | `n_estimators` in `{100, 300, 500}`; `max_depth` in `{3, 6}`; `learning_rate` in `{0.05, 0.1}`; `subsample` in `{0.8, 1.0}`; `colsample_bytree` in `{0.8, 1.0}`; `min_child_weight` in `{1, 5}`; `scale_pos_weight=1`. |
| Isolation Forest | `n_estimators` in `{200, 500}`; `max_samples` in `{0.5, 0.8}`; `max_features=1.0`; `contamination` in `{0.01, 0.035, 0.05}`; score is the negative `score_samples` value. |

The grids are fixed before any validation score is seen. The same grid is used in the primary and secondary runs. No resampling or oversampling is used. No synthetic positives are generated. Class weights are not balanced in the frozen primary run, so the observed prevalence is preserved. This is an assumption.

### Threshold rule

For each selected configuration, choose the validation threshold with precision at least 0.50 and maximum recall. If no validation threshold reaches 0.50 precision, freeze the maximum-F1 threshold and flag the fallback in the report. Apply the frozen threshold to the test window once.

### Guarded test

Before scoring test, write a final-run log entry with `final_run_guard` and the exact command. A repeat test run requires an explicit `--force` and is recorded as a repeat. The test window is never used to choose features, grids, thresholds, or graph settings.

### Block bootstrap

Report a 95% percentile confidence interval from a block bootstrap on the test window. Blocks are whole days (`step // 24`), resampled with replacement for 2,000 replicates with seed `2026`. The same block boundaries are used for every estimator and for the primary and secondary runs. Block size, replicate count, and seed are assumptions.

## 11. Metrics and baselines

The headline metrics are:

- PR-AUC (average precision).
- ROC-AUC.
- Recall at 50% precision.
- Recall at 20% precision.

The report includes:

- A do-nothing baseline: predict non-fraud for every row. Recall is 0, ROC-AUC is 0.5, and PR-AUC equals the observed prevalence.
- A random baseline: seeded uniform scores with the same row count. Expected PR-AUC equals the observed prevalence and expected ROC-AUC is 0.5.
- The number of positives and negatives in each window.
- The frozen threshold and the validation rule that produced it.

Accuracy is not a headline metric. It appears only in the data audit and in diagnostics, never in the main validation table.

## 12. Leak checks to run later

These checks run after the primary and secondary configurations are frozen. They are reported as diagnostics, not as new model-selection evidence.

1. Feature-name audit: assert no forbidden input from section 6 appears in any feature table or model matrix.
2. Single-feature AUC scan: compute univariate ROC-AUC on the training window for every feature; flag any feature with AUC at least 0.90 or at most 0.10. Repeat on validation for stability. Never use test for this scan.
3. Label shuffle: permute `isFraud` within train, retrain the frozen configurations, and confirm validation metrics collapse toward baseline. Use five seeded shuffles.
4. Time-slice stability: score the frozen validation and test models by calendar week and report the range of PR-AUC and ROC-AUC across slices. Do not retune per slice.
5. Drop-top feature: remove the feature with the largest permutation importance or absolute coefficient from the primary run, retrain on train, and report the validation PR-AUC change. Do not touch test for this check.

## 13. Known limits

- Vendor features are masked. C, D, M, and V columns have no documented meaning, so the secondary result is not interpretable feature by feature.
- The entity is a proxy. `card1` is not a verified customer, and shared or replaced cards can merge or split histories.
- The data is e-commerce card-not-present activity, not P2P transfers. PaySim and synthetic ATO results do not transfer directly.
- The data covers one time period only, about 182 days. Temporal generalisation beyond this period is untested.
- Identity coverage is only 24.42% of transactions, so identity-based checks are limited.
- Address, distance, and email-domain fields are missing for large shares of rows, which limits the graph and behaviour layers.
- The competition test files have no labels, so no external holdout beyond the internal time split is available.
- The split is temporal, not random, so drift is part of the result rather than removed by design.
- Missingness of `R_emaildomain` may itself correlate with the label.

## 14. Freeze record

This specification was frozen before any IEEE-CIS modelling and amended on 2026-12-11, before any modelling, by section 15. The audit in `docs/ieee-cis-audit.md` is the source for the hashes, row counts, split cut points, and entity coverage. Any later change to the split, entity proxy, forbidden inputs, graph mapping, grids, threshold rule, or metric headline requires a new round and a documented amendment. No modelling, feature engineering, resampling, or test-window scoring was performed in Round I1 or Round I1b.

<!-- Round I1b documentation amendment; original sections above are retained. -->

## 15. Amendments (2026-12-11)

These amendments were made before any IEEE-CIS modelling, feature code, or test-window scoring. The original sections above are retained for the record. Where an amendment conflicts with the original text, the amendment governs.

### Amendment 1: Entity proxy (2026-12-11)

Section 4 is amended.

- The primary entity proxy is candidate A: `card1|card2|card3|card4|card5|card6`.
- Candidate C (`card1` alone) is a labelled sensitivity run, not the primary key.
- Reason: coverage differences between A and C are about 0.2 points. Candidate A has 92.01% of rows with at least 5 earlier transactions and 88.72% of test-window keys seen in train. Candidate C has 92.23% and 89.01%. This difference is too small to justify merging customers under the coarser key. Candidate A is the more specific customer proxy.
- The key was chosen before any modelling and not by label performance.
- Selection by coverage alone favours coarser keys. This is why the coarser C key is not the primary key.
- This amendment does not add candidate B to the primary or sensitivity runs.

### Amendment 2: Graph mapping (2026-12-11)

Section 9 is amended.

- The M4 recipient-like node is `R_emaildomain` only.
- The `addr1` fallback is removed.
- A missing `R_emaildomain` creates no edge.
- Exact usable coverage from `docs/ieee-cis-audit.md` section 10:

| Scope | Rows | Non-null `R_emaildomain` | Non-null share |
|---|---:|---:|---:|
| Overall | 590,540 | 137,291 | 23.25% |
| Train | 438,125 | 107,363 | 24.51% |
| Validation | 75,560 | 13,232 | 17.51% |
| Test | 76,855 | 16,696 | 21.72% |

- Overall coverage is 23.25%, above the 20% availability threshold, so M4 is available. The validation window alone is 17.51%, below 20%, and is recorded as a coverage caveat.
- If overall coverage had been below 20%, M4 would be reported unavailable and the primary run would be M1-M3 only.
- Known limits now include the statement that missingness of `R_emaildomain` may itself correlate with the label.

### Amendment 3: Leak checks (2026-12-11)

Section 12 is amended.

- Label shuffle uses 10 seeded shuffles with seeds 0-9, matching the PaySim and synthetic ATO checks.
- The time-slice stability check uses a 7-day slice starting at the first `TransactionDT`, replacing the earlier "calendar week" wording.
- `TransactionDT` has an unknown origin. Therefore `hour_of_day` and `day_of_week` derived from it are an assumption and not a verified clock.
