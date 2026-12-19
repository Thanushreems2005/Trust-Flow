# Trust Audit Results

- Date: 2026-12-20
- Branch: trust-audits
- Git HEAD: `088fcb175599cd387c03e011485354f8d1e72864`
- Spec commits: `f709d62`, `b510885`, `1be0dfa`

## 1. Status

| Audit | Status | Note |
|---|---|---|
| Audit 1 | FAIL |  |
| Audit 2 | FAIL |  |
| Audit 3 | FAIL | Model B exploratory: see part 2 |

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

Kafka evidence is a recorded fake-broker run, not a real broker.

## 3. Audit 2

Derived rows are labelled: `derived post hoc from recorded counts, same rules, no new data read`.

| Estimator | Recorded status | Status (derived) | Val prevalence | Test prevalence | Ratio | Threshold rule | Derivation |
|---|---|---|---|---|---|---|---|
| model_a_logistic | FAIL | FAIL | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_a_xgboost | FAIL | FAIL | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_a_isolation_forest | FAIL | FAIL | 0.014927 | 0.035504 | 2.379 | precision>=0.50 (max recall) | recorded |
| model_b_logistic | INCONCLUSIVE | FAIL | 0.004163 | 0.004541 | 1.091 | precision>=0.50 (max recall) | derived post hoc from recorded counts, same rules, no new data read |
| model_b_xgboost | INCONCLUSIVE | FAIL | 0.004163 | 0.004541 | 1.091 | precision>=0.50 (max recall) | derived post hoc from recorded counts, same rules, no new data read |
| model_b_isolation_forest | PASS | PASS | 0.004152 | 0.004541 | 1.094 | precision>=0.50 (max recall) | recorded |
| ieee_primary_logistic | PASS | PASS | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_primary_xgboost | FAIL | FAIL | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_primary_isolation_forest | FAIL | FAIL | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_sensitivity_c_logistic | PASS | PASS | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_sensitivity_c_xgboost | FAIL | FAIL | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_sensitivity_c_isolation_forest | PASS | PASS | 0.034635 | 0.034897 | 1.008 | max F1 (50% precision unreachable) | recorded |
| ieee_secondary_vendor_logistic | FAIL | FAIL | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_secondary_vendor_xgboost | PASS | PASS | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |
| ieee_secondary_vendor_isolation_forest | FAIL | FAIL | 0.034635 | 0.034897 | 1.008 | precision>=0.50 (max recall) | recorded |

| Totals | PASS | FAIL | INCONCLUSIVE |
|---|---|---|---|
| Recorded | 5 | 8 | 2 |
| Derived | 5 | 10 | 0 |

Recorded totals: 8 FAIL / 5 PASS / 2 INCONCLUSIVE. Derived totals: 10 FAIL / 5 PASS / 0 INCONCLUSIVE.

- A shuffled-label model beating chance does not by itself prove leakage; the cause of the Model B ROC deviations (0.615 and 0.378) is unexplained.
- Model A alert-ratio fails coincide with a test/validation prevalence ratio of 2.379.
- IEEE primary XGBoost shows precision 0.50 to 0.097 with prevalence ratio 1.008.
- Many thresholds were selected on small validation alert sets, which may inflate validation precision.
