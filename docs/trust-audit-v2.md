# Trust Audit Results v2 (Declared Amendment)

- Date: 2026-12-20
- Branch: `trust-audits`
- Run git HEAD: `b870f61b842b95ffaee8ed28901fec040847255e`
- v1 recorded result: `docs/trust-audit-results.md`
- v1 raw evidence: `docs/trust-audit-raw.json`
- v1 raw SHA-256: `ACA71EBA19B9E045E324508956FE0593215C5D790400A57D16F7614729F374E4`
- v2 raw evidence: `docs/trust-audit-v2-raw.json`
- v2 raw SHA-256: `0C3217A620B6F8617167BAA0CF3F244730382C62B9CD3B551999C0FED9236EAD`

## 1. Amendment status

v1 remains the recorded result. This document does not revise v1 and does not
replace `docs/trust-audit-results.md` or `docs/trust-audit-raw.json`.

v2 is a declared amendment made after seeing v1. The amendment was encoded in
the v2 test commit `17cd0fc` and the v2 fix commit `b870f61` before the single
v2 run. The v2 run is recorded separately in `docs/trust-audit-v2-raw.json`.

v2 fixes three recorded defects and adds one declared check:

1. Audit 3 Model B exploratory uses the recorded reference
   `0.16230866641023795` instead of the Model A `0.5433` reference.
2. Model B Audit 2 validation positives load from
   `estimators.<estimator>.validation_metrics.positives` for both Model A and
   Model B, not from a missing top-level `validation_positives`.
3. `val_positives` and `test_positives` are optional descriptive fields, as
   spec section 3 and section 11.3 require, rather than required status fields.
4. Model B Audit 1a now reports ten label-shuffle seeds (2026-2035) on the same
   frozen time-ordered OOF folds, plus a positives-per-account diagnostic.

No pass rule, threshold, seed-2026 status rule, input, or no-test-use rule was
changed. The multi-seed interpretation and the positives-per-account diagnostic
are reported without changing the frozen seed-2026 Audit 1a status.

## 2. Status: v1 beside v2

| Audit | v1 status | v2 status | Change |
|---|---|---|---|
| Audit 1 | FAIL | FAIL | unchanged; Model B logistic 1a still FAIL and both Model B ROC flags remain |
| Audit 1b | PASS | PASS | unchanged |
| Audit 1c | PASS | PASS | unchanged |
| Audit 2 | FAIL | FAIL | status unchanged; recorded rows change from 8 FAIL / 5 PASS / 2 INCONCLUSIVE to 10 FAIL / 5 PASS / 0 INCONCLUSIVE |
| Audit 3 required | FAIL | FAIL | unchanged; time-only still FAIL, no-time still PASS |
| Audit 3 Model B exploratory | FAIL | PASS | corrected recorded reference changes the exploratory result |
| Hash guard | PASS | PASS | unchanged; 37 files compared |

Required-audit outcomes are still FAIL for Audit 1, Audit 2, and Audit 3. The
exploratory Model B Audit 3 result is not part of the required Audit 3 status.

## 3. Audit 1

### 3.1 Audit 1a seed 2026

The seed-2026 values are unchanged from v1 because the frozen folds and the
seed-2026 shuffle are unchanged.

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

v1 and v2 both have Audit 1a overall FAIL: Model B logistic FAIL, all other
estimators PASS, and both Model B ROC flags are `unexplained deviation`.

### 3.2 Model B multi-seed Audit 1a

The ten seeds are 2026-2035. Every seed uses the same frozen time-ordered OOF
folds; only the label shuffle changes by seed. The limit is `1.5 x` the scored
OOF row rate, `0.006244546247818499` for both estimators.

| Estimator | Seed | PR-AUC | Above limit |
|---|---|---|---|
| model_b_logistic | 2026 | 0.012073010704094625 | yes |
| model_b_logistic | 2027 | 0.004135647151026816 | no |
| model_b_logistic | 2028 | 0.009947238383274490 | yes |
| model_b_logistic | 2029 | 0.004377315510309007 | no |
| model_b_logistic | 2030 | 0.006352575176804875 | yes |
| model_b_logistic | 2031 | 0.010473536107126773 | yes |
| model_b_logistic | 2032 | 0.005564429023578630 | no |
| model_b_logistic | 2033 | 0.003842582785040316 | no |
| model_b_logistic | 2034 | 0.013578234654624582 | yes |
| model_b_logistic | 2035 | 0.018982284603889087 | yes |
| model_b_xgboost | 2026 | 0.003098088890536941 | no |
| model_b_xgboost | 2027 | 0.003121922591743405 | no |
| model_b_xgboost | 2028 | 0.003040769593854166 | no |
| model_b_xgboost | 2029 | 0.002922409639768449 | no |
| model_b_xgboost | 2030 | 0.003334339806975888 | no |
| model_b_xgboost | 2031 | 0.002629759015504499 | no |
| model_b_xgboost | 2032 | 0.002994585156784946 | no |
| model_b_xgboost | 2033 | 0.002859255040381764 | no |
| model_b_xgboost | 2034 | 0.002940038561690564 | no |
| model_b_xgboost | 2035 | 0.003781802630694120 | no |

| Estimator | Median PR-AUC | Above limit | Fraction above limit | Rule outcome |
|---|---|---|---|---|
| model_b_logistic | 0.008149906780039682 | 6 / 10 | 0.60 | persistent, investigate features |
| model_b_xgboost | 0.003017677375319556 | 0 / 10 | 0.00 | variance, leakage not supported |

The declared interpretation rule is:

- `fraction above limit <= 0.25` -> `variance, leakage not supported`
- `fraction above limit >= 0.50` -> `persistent, investigate features`
- otherwise -> `INCONCLUSIVE`

The rule is applied to the fraction of seeds above the frozen limit. It does
not change the seed-2026 Audit 1a status, which remains the protocol status.

### 3.3 Model B positives per account (diagnostic only)

Basis: the OOF-scored Model B rows only, aligned with the frozen OOF folds.
This diagnostic is descriptive and does not change any status.

| Statistic | Value |
|---|---|
| Scored rows | 110,016 |
| Positive rows | 458 |
| Distinct scored accounts | 1,981 |
| Distinct positive accounts | 61 |
| Max positives on one positive account | 16 |
| Min positives on one positive account | 2 |
| Mean positives per positive account | 7.508196721311475 |
| Median positives per positive account | 8.0 |

All 458 OOF positive rows occur in 61 distinct accounts. This concentration is
reported as a diagnostic only; it is not used as a leakage rule.

## 4. Audit 2

v2 loads the Model B validation positives from the nested estimator record. The
recorded Model B rows therefore move from INCONCLUSIVE to FAIL, and the v2
recorded totals equal the v1 derived totals.

| Row | v1 recorded | v2 recorded |
|---|---|---|
| model_b_logistic | INCONCLUSIVE; `val_positives` None | FAIL; `val_positives` 458 |
| model_b_xgboost | INCONCLUSIVE; `val_positives` None | FAIL; `val_positives` 458 |
| Totals | 8 FAIL / 5 PASS / 2 INCONCLUSIVE | 10 FAIL / 5 PASS / 0 INCONCLUSIVE |
| Overall | FAIL | FAIL |

Model B v2 values:

| Estimator | Validation precision | Test precision | Precision difference | Alert-rate ratio | Validation prevalence | Test prevalence | Prevalence ratio | Threshold rule | Status |
|---|---|---|---|---|---|---|---|---|---|
| model_b_logistic | 0.500000 | 0.815126 | 0.315126 | 0.416715 | 0.004163 | 0.004541 | 1.090684 | precision>=0.50 (max recall) | FAIL |
| model_b_xgboost | 0.500000 | 0.900000 | 0.400000 | 0.043773 | 0.004163 | 0.004541 | 1.090684 | precision>=0.50 (max recall) | FAIL |

v1 recorded Model B precision differences and alert-rate ratios were already
0.3151/0.4167 and 0.4000/0.0438 in the derived rows. v2 records those values
directly. No threshold or rule changed. Audit 2 overall remains FAIL in both
v1 and v2.

## 5. Audit 3

### 5.1 Required Model A Audit 3

| Metric | v1 | v2 |
|---|---|---|
| Reference PR-AUC | 0.543330 | 0.543330 |
| Control PR-AUC | 0.543330 | 0.543330 |
| Control gap | 0.000000 | 0.000000 |
| No-time PR-AUC | 0.444046 | 0.444046 |
| Relative drop | 0.182731 | 0.182731 |
| Relative-drop limit | 0.20 | 0.20 |
| Time-only PR-AUC | 0.190522 | 0.190522 |
| Time-only limit (2 x rate) | 0.029853 | 0.029853 |
| Time-only / fraud rate | 12.764x | 12.764x |
| No-time status | PASS | PASS |
| Time-only status | FAIL | FAIL |
| Audit 3 status | FAIL | FAIL |

The required Audit 3 result is unchanged: time-only PR-AUC exceeds the 2x
validation fraud-rate limit, so Audit 3 is FAIL even though the no-time check
passes.

### 5.2 Model B Audit 3 exploratory

| Variant | Reference PR-AUC | No-time PR-AUC | Relative drop | No-time status | Time-only PR-AUC | Time-only status | Overall |
|---|---|---|---|---|---|---|---|
| v1 recorded | 0.543330 | 0.191353 | 0.647814 | FAIL | 0.003789 | PASS | FAIL |
| v1 derived, post hoc | 0.162309 | 0.191353 | -0.178947 | PASS | 0.003789 | PASS | PASS |
| v2 recorded | 0.16230866641023795 | 0.191353 | -0.178947 | PASS | 0.003789 | PASS | PASS |

v1 recorded the wrong Model A reference `0.5433`, which the v1 results document
already marked INVALID and supplemented with a post-hoc derived row. v2 uses the
recorded Model B reference required by spec section 4 and records the previously
derived PASS directly. The exploratory result never affects required Audit 3.

## 6. Hash guard and model hashes

Hash guard status: PASS in v1 and PASS in v2, with 37 files compared.

| File | SHA-256 before v2 run | SHA-256 after v2 run | v1 value |
|---|---|---|---|
| `models/model_a/final_xgboost.joblib` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | same |
| `models/model_b/final_logistic.joblib` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | same |

No model, data, or artifact file was changed by the v2 run.

## 7. Verification and run record

- Full test suite before the v2 run: 455 tests, 12 skipped, OK.
- v2 audit tests cover the three defect fixes, the multi-seed rule, the
  positives-per-account helper, the Model B account alignment, the v2 output
  path, and the v2 clean-tree allowlist.
- v2 run: one run, `--run --confirm-single-run --v2`, about 22 minutes.
- v2 raw output: `docs/trust-audit-v2-raw.json`, SHA-256
  `0C3217A620B6F8617167BAA0CF3F244730382C62B9CD3B551999C0FED9236EAD`.
- v1 raw output remains unchanged: SHA-256
  `ACA71EBA19B9E045E324508956FE0593215C5D790400A57D16F7614729F374E4`.
- v1 results document remains unchanged.

## 8. Limits and disclosures

- v1 remains the recorded result. v2 is a separate declared amendment recorded
  after v1; it does not rewrite v1 evidence or statuses.
- Audit 1, Audit 2, and required Audit 3 remain FAIL in v2.
- The Model B multi-seed rule is descriptive for Audit 1a and does not replace
  the frozen seed-2026 status rule.
- The positives-per-account summary is diagnostic only. It reports
  concentration; it is not a leakage test and does not change a status.
- The Model B ROC deviations at seed 2026 (0.615 and 0.378) remain unexplained.
- Model B OOF scores are pooled across 3 time-ordered folds.
- No confidence intervals are reported.
- No test labels were scored, no thresholds were changed, and no model was
  refit or saved.
- A FAIL means a rule fixed before the run was not met; it does not by itself
  prove leakage, and a PASS does not prove its absence.
