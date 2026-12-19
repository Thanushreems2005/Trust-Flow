# Trust Audit Results

- Date: 2026-12-20
- Branch: trust-audits
- Git HEAD: `088fcb175599cd387c03e011485354f8d1e72864`
- Spec commits: `f709d62`, `b510885`, `1be0dfa`

## 1. Status

| Audit | Status | Note |
|---|---|---|
| Audit 1 | FAIL | Model B logistic 1a FAIL (ROC flags on both Model B estimators); 1b, 1c PASS |
| Audit 2 | FAIL | recorded 8 FAIL/5 PASS/2 INCONCLUSIVE; derived 10/5/0; overall FAIL either way |
| Audit 3 | FAIL | time-only FAIL; no-time PASS |

FAIL dominates; every result reported; thresholds never changed.

## 2. Audit 1

### Audit 1a

| Estimator | PR-AUC | Limit | Rate | ROC-AUC | ROC flag | Status |
|---|---|---|---|---|---|---|
| model_a_logistic | 0.015303 | 0.022390 | 0.014927 | 0.483 |  | PASS |
| model_a_xgboost | 0.017136 | 0.022390 | 0.014927 | 0.479 |  | PASS |
| model_b_logistic | 0.012073 | 0.006245 | 0.004163 | 0.615 | unexplained deviation | FAIL |
| model_b_xgboost | 0.003098 | 0.006245 | 0.004163 | 0.378 | unexplained deviation | PASS |
| ieee_primary_logistic | 0.042693 | 0.051952 | 0.034635 | 0.542 |  | PASS |
| ieee_primary_xgboost | 0.039464 | 0.051952 | 0.034635 | 0.503 |  | PASS |
| ieee_sensitivity_c_logistic | 0.045812 | 0.051952 | 0.034635 | 0.555 |  | PASS |
| ieee_sensitivity_c_xgboost | 0.042857 | 0.051952 | 0.034635 | 0.524 |  | PASS |
| ieee_secondary_vendor_logistic | 0.049926 | 0.051952 | 0.034635 | 0.493 |  | PASS |
| ieee_secondary_vendor_xgboost | 0.034795 | 0.051952 | 0.034635 | 0.443 |  | PASS |

- A shuffled-label model beating chance does not by itself prove leakage; the cause of the Model B ROC deviations (0.615 and 0.378) is unexplained.

### Audit 1b

| Scope | Estimators | Feature count | Status |
|---|---|---|---|
| Model A | 3/3 PASS | 27 | PASS |
| Model B | 3/3 PASS | 35 | PASS |
| IEEE primary | 3/3 PASS | 66 | PASS |
| IEEE sensitivity_c | 3/3 PASS | 66 | PASS |
| IEEE secondary_vendor | 3/3 PASS | 441 | PASS |

15/15 PASS. Feature counts: 27/35/66/66/441.

### Audit 1c

| Check | Status | Detail |
|---|---|---|
| Split contract | PASS | 12/12 checks true |
| Existing tests | PASS | 3/3 commands PASS |
| Recorded K3 evidence | recorded | source=docs/kafka-equivalence-results.md, steps=1-200, fake_broker_only=True, real_kafka_broker=False, replay_rerun=False |

Tests that ran:

- `tests.test_features_engine.FeatureEngineTests` (5): `test_t1_append_future_does_not_change_earlier_rows`, `test_t2_batch_equals_stream`, `test_t3_hand_computed_fixture`, `test_t4_no_label_or_audit_columns`, `test_t5_same_step_order`
- `tests.test_ieee_cis_features` (4): `test_t1_append_future`, `test_t2_same_step_shuffle`, `test_t6_unsorted_input_raises`, `test_assign_event_order_is_order_stable`
- `tests.test_streaming_equivalence` (5): `test_compare_helper_passes_identical_and_fails_mutations`, `test_equivalence_feature_reader_excludes_label_columns`, `test_fake_broker_lower_commit_after_seek_and_header_semantic`, `test_score_adapter_selects_features_in_recorded_order`, `test_stream_flag_rule_matches_batch_rule_at_threshold`

Kafka evidence is a recorded fake-broker run, not a real broker.

## 3. Audit 2

Derived rows are labelled: `derived post hoc from recorded counts, same rules, no new data read`.

| Estimator | Recorded status | Status (derived) | Val precision | Test precision | Precision difference | Alert-rate ratio | Val prevalence | Test prevalence | Ratio | Threshold rule | Derivation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| model_a_logistic | FAIL | FAIL | 0.500000 | 0.594059 | 0.0941 | 3.0290 | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_a_xgboost | FAIL | FAIL | 0.500000 | 0.575342 | 0.0753 | 2.0131 | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_a_isolation_forest | FAIL | FAIL | 0.500000 | undefined (0 test alerts) | undefined | 0.0000 | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_b_logistic | INCONCLUSIVE | FAIL | 0.500000 | 0.815126 | 0.3151 | 0.4167 | 0.004163 | 0.004541 | 1.091 | precision>=0.50 (max recall) | derived post hoc from recorded counts, same rules, no new data read |
| model_b_xgboost | INCONCLUSIVE | FAIL | 0.500000 | 0.900000 | 0.4000 | 0.0438 | 0.004163 | 0.004541 | 1.091 | precision>=0.50 (max recall) | derived post hoc from recorded counts, same rules, no new data read |
| model_b_isolation_forest | PASS | PASS | 0.500000 | 0.486486 | 0.0135 | 1.0365 | 0.004152 | 0.004541 | 1.094 | precision>=0.50 (max recall) | recorded |
| ieee_primary_logistic | PASS | PASS | 0.201732 | 0.205796 | 0.0041 | 1.0671 | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_primary_xgboost | FAIL | FAIL | 0.500000 | 0.096774 | 0.4032 | 4.2743 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_primary_isolation_forest | FAIL | FAIL | 0.500000 | 0.007503 | 0.4925 | 50.9599 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_sensitivity_c_logistic | PASS | PASS | 0.190261 | 0.197088 | 0.0068 | 1.0420 | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_sensitivity_c_xgboost | FAIL | FAIL | 0.500000 | 0.155862 | 0.3441 | 3.0723 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_sensitivity_c_isolation_forest | PASS | PASS | 0.084998 | 0.081875 | 0.0031 | 1.1740 | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_secondary_vendor_logistic | FAIL | FAIL | 0.500000 | 0.271363 | 0.2286 | 1.9963 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_secondary_vendor_xgboost | PASS | PASS | 0.500000 | 0.430849 | 0.0692 | 1.2107 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_secondary_vendor_isolation_forest | FAIL | FAIL | 0.500000 | 0.040816 | 0.4592 | 22.0226 | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |

| Totals | PASS | FAIL | INCONCLUSIVE |
|---|---|---|---|
| Recorded | 5 | 8 | 2 |
| Derived | 5 | 10 | 0 |

Recorded totals: 8 FAIL / 5 PASS / 2 INCONCLUSIVE. Derived totals: 10 FAIL / 5 PASS / 0 INCONCLUSIVE.

- Model A alert-ratio fails coincide with a test/validation prevalence ratio of 2.379.
- IEEE primary XGBoost shows precision 0.50 to 0.097 with prevalence ratio 1.008.
- Many thresholds were selected on small validation alert sets, which may inflate validation precision.

## 4. Audit 3 Model A

| Metric | Value |
|---|---|
| Reference PR-AUC | 0.543330 |
| Control PR-AUC | 0.543330 |
| Control gap | 0.000000 |
| No-time PR-AUC | 0.444046 |
| Relative drop | 0.182731 |
| Relative-drop limit | 0.20 |
| Time-only PR-AUC | 0.190522 |
| Time-only limit (2 x rate) | 0.029853 |
| Time-only / fraud rate | 12.764x |
| No-time status | PASS |
| Time-only status | FAIL |
| Audit 3 status | FAIL |

Without hour_of_day and day_of_week Model A keeps about 82% of the reference PR-AUC (drop vs 0.20 limit). Time-only PR-AUC exceeds the 2x limit, so Audit 3 is FAIL although the no-time check passes. docs/shap-results.md counts hour_of_day as top-1 reason for 807 of 1,095 alerts; that is a different measure; both are reported.

Reference cross-check vs recorded 0.5433: difference 2.95e-5 (from the raw JSON alignment.cross_check).

## 5. Audit 3 Model B (exploratory)

| Variant | Reference | No-time | Relative drop | No-time status | Time-only | Time-only status | Overall | Label |
|---|---|---|---|---|---|---|---|---|
| Recorded | 0.543330 | 0.191353 | 0.647814 | FAIL | 0.003789 | PASS | FAIL | INVALID: wrong reference |
| Derived | 0.162309 | 0.191353 | -0.178947 | PASS | 0.003789 | PASS | PASS | derived post hoc from recorded counts, same rules, no new data read |

Spec section 4 line 129 requires reference `0.16230866641023795`; the recorded row used `0.5433` and is marked INVALID.

| Time-only row | PR-AUC | Rate | Limit | Multiple | Status |
|---|---|---|---|---|---|
| Time-only | 0.003789 | 0.004163 | 0.008326 | 0.910x | PASS |

Exploratory never affects the required status.

## 6. Hash guard

| Check | Status | Files compared |
|---|---|---|
| Hash guard | PASS | 37 |

## 7. Known defects at time of run

The runner was not changed after the run.

| Defect | Recorded effect | Derived values |
|---|---|---|
| (1) Model B exploratory reference | Recorded reference 0.5433; recorded status FAIL | Reference 0.16230866641023795; derived status PASS |
| (2) val_positives None for Model B logistic/xgboost | Recorded Audit 2 rows INCONCLUSIVE | val_positives 458; validation prevalence 0.004163 |
| (3) val_positives treated as required, contrary to spec section 3 line 110 and section 11.3 | Recorded rows INCONCLUSIVE despite precision and alert-rate FAIL | Derived rows FAIL; totals 10 FAIL / 5 PASS / 0 INCONCLUSIVE |

## 8. Limits and disclosures

- Single run on 2026-12-19, about 5 minutes.
- A preflight ran before it (booleans and counts only).
- Loaders read IEEE files transiently in full (spec 12.1e).
- Kafka evidence is fake broker only.
- Audit definitions and thresholds are the author's proposal, not the handbook, to be confirmed with the guide.
- Model B Isolation Forest drift uses its recorded 146,690-row window, not the OOF window.
- Thresholds not changed.
- Raw evidence is `docs/trust-audit-raw.json`.
- SHA-256 of the raw evidence file: ACA71EBA19B9E045E324508956FE0593215C5D790400A57D16F7614729F374E4
- Audit 1a uses a single shuffle seed (2026), one draw per estimator; seed-to-seed variation was not tested.
- Model B OOF scores are pooled across 3 time-ordered folds.
- No confidence intervals are reported for any audit metric.
- A FAIL means a rule fixed before the run was not met; it does not by itself show leakage, and a PASS does not prove its absence.
