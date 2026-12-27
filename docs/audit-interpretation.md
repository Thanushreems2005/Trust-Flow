# Audit Interpretation

## Purpose

Explain what the recorded trust audits test, which recorded rows fail, and what each failure does and does not establish. This is a documentation-only interpretation of existing results: it reruns no audit, fits no model, reads no test rows, and changes no status, threshold, limit, model, or JSON record. The v1 results remain the recorded result; v2 is a declared amendment made after seeing v1 and does not replace v1 (`docs/trust-audit-v2.md:14-19`).

The three audits are: Audit 1, leakage (label shuffle, forbidden-column checks, and split/order/streaming checks); Audit 2, validation-to-test precision and alert-rate drift from recorded aggregate metrics only; and Audit 3, shortcut dependence through removal of `hour_of_day`/`day_of_week` from Model A XGBoost plus a time-only model, with an exploratory Model B mirror (`docs/trust-audit-spec.md:21-23`).

## Inputs

- `docs/trust-audit-v2-raw.json` — v2 raw audit evidence.
- `docs/trust-audit-v2.md` — v2 declared-amendment results summary.
- `docs/trust-audit-null.md` — null-scorer follow-up results.
- `docs/trust-audit-results.md` — v1 recorded results.
- `docs/trust-audit-spec.md` — frozen audit specification, limits, and amendments.

## Outputs

- `docs/audit-interpretation.md` only. No file under `models/`, `data/`, or `artifacts/` is written or changed.

## How to run

Not executable. This is a read-only interpretation document; no command is required. Do not rerun audits, training, or tests to reproduce it. All values are quoted from the inputs with file and line citations; only the arithmetic explicitly labelled post-hoc in section 6 is derived.

## Used by

Reviewers, thesis readers, and audit maintainers checking what the recorded PASS/FAIL statuses mean and which failures remain unexplained.

## 1. All audit rows

Overall stored statuses in v2 are Audit 1 `FAIL`, Audit 2 `FAIL`, Audit 3 required `FAIL`, and Audit 3 exploratory `PASS` (`docs/trust-audit-v2-raw.json:1374-1378`). Audit 1b and Audit 1c each stored `PASS` (`docs/trust-audit-v2-raw.json:752-753,756`). Audit 2 v2 records `10 FAIL / 5 PASS / 0 INCONCLUSIVE` (`docs/trust-audit-v2.md:44,147-148`).

Limits: Audit 1a passes iff validation PR-AUC is `<= 1.5 x` the validation fraud rate (`docs/trust-audit-spec.md:64-67`); ROC-AUC outside `[0.4, 0.6]` is a descriptive `unexplained deviation` flag and does not change status (`docs/trust-audit-spec.md:202-203`). Audit 1b requires zero exact forbidden/target-like hits (`docs/trust-audit-spec.md:73-79`). Audit 1c requires every required split/order check and existing test to pass, with recorded K3 streaming evidence reported (`docs/trust-audit-spec.md:81-92`). Audit 2 passes iff `precision_difference <= 0.10` and `0.5 <= alert_rate_ratio <= 2.0` (`docs/trust-audit-spec.md:104-110`). Audit 3 passes iff the no-time relative drop is `<= 0.20` and the time-only PR-AUC is `<= 2 x` validation fraud rate (`docs/trust-audit-spec.md:122-125`); the Model B mirror is exploratory and does not affect required Audit 3 status (`docs/trust-audit-spec.md:129`).

| audit | model | limit | measured | status | source |
|---|---|---|---|---|---|
| 1a | `model_a_logistic` | PR-AUC `<= 0.0223898787069816` (`docs/trust-audit-spec.md:64-65`) | `0.015302744819425182` | PASS | `docs/trust-audit-v2-raw.json:1056-1065` |
| 1a | `model_a_xgboost` | PR-AUC `<= 0.0223898787069816` (`docs/trust-audit-spec.md:64-65`) | `0.017136098259083583` | PASS | `docs/trust-audit-v2-raw.json:1067-1076` |
| 1a | `model_b_logistic` | PR-AUC `<= 0.006244546247818499` (`docs/trust-audit-spec.md:64,66`) | `0.012073010704094625`; ROC-AUC `0.6146656501698647` (`unexplained deviation`) | **FAIL** | `docs/trust-audit-v2-raw.json:886-893,1078-1128` |
| 1a | `model_b_xgboost` | PR-AUC `<= 0.006244546247818499` (`docs/trust-audit-spec.md:64,66`) | `0.003098088890536941`; ROC-AUC `0.37753614344450837` (`unexplained deviation`) | PASS | `docs/trust-audit-v2-raw.json:937-944,1129-1179` |
| 1a | `ieee_primary_logistic` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.04269258830967828` | PASS | `docs/trust-audit-v2-raw.json:987-996,1180-1190` |
| 1a | `ieee_primary_xgboost` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.03946384712357094` | PASS | `docs/trust-audit-v2-raw.json:998-1007,1191-1201` |
| 1a | `ieee_sensitivity_c_logistic` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.04581183789194111` | PASS | `docs/trust-audit-v2-raw.json:1009-1018,1202-1212` |
| 1a | `ieee_sensitivity_c_xgboost` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.04285739593152115` | PASS | `docs/trust-audit-v2-raw.json:1020-1029,1213-1223` |
| 1a | `ieee_secondary_vendor_logistic` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.04992617982596412` | PASS | `docs/trust-audit-v2-raw.json:1031-1040,1224-1234` |
| 1a | `ieee_secondary_vendor_xgboost` | PR-AUC `<= 0.051952091053467445` (`docs/trust-audit-spec.md:64,67`) | `0.03479503225625534` | PASS | `docs/trust-audit-v2-raw.json:1042-1051,1235-1245` |
| 1b | `model_a_logistic` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `27` | PASS | `docs/trust-audit-v2-raw.json:451-470` |
| 1b | `model_a_xgboost` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `27` | PASS | `docs/trust-audit-v2-raw.json:471-490` |
| 1b | `model_a_isolation_forest` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `27` | PASS | `docs/trust-audit-v2-raw.json:491-510` |
| 1b | `model_b_logistic` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `35` | PASS | `docs/trust-audit-v2-raw.json:511-530` |
| 1b | `model_b_xgboost` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `35` | PASS | `docs/trust-audit-v2-raw.json:531-550` |
| 1b | `model_b_isolation_forest` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `35` | PASS | `docs/trust-audit-v2-raw.json:551-570` |
| 1b | `ieee_primary_logistic` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:571-590` |
| 1b | `ieee_primary_xgboost` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:591-610` |
| 1b | `ieee_primary_isolation_forest` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:611-630` |
| 1b | `ieee_sensitivity_c_logistic` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:631-650` |
| 1b | `ieee_sensitivity_c_xgboost` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:651-670` |
| 1b | `ieee_sensitivity_c_isolation_forest` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `66` | PASS | `docs/trust-audit-v2-raw.json:671-690` |
| 1b | `ieee_secondary_vendor_logistic` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `441` | PASS | `docs/trust-audit-v2-raw.json:691-710` |
| 1b | `ieee_secondary_vendor_xgboost` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `441` | PASS | `docs/trust-audit-v2-raw.json:711-730` |
| 1b | `ieee_secondary_vendor_isolation_forest` | zero exact/target-like hits (`docs/trust-audit-spec.md:73-79`) | hits `[]`; count `441` | PASS | `docs/trust-audit-v2-raw.json:731-751` |
| 1c | Model A/B/IEEE combined | split/order checks and existing tests pass; recorded K3 evidence reported (`docs/trust-audit-spec.md:81-92`) | split `12/12` true; test commands `3/3` PASS (runs `5`, `4`, `5` tests); K3 max abs diff `0.0`, NaN mismatches `0`, flag mismatches `0`, hashes unchanged, `fake_broker_only=true`, `real_kafka_broker=false`, `replay_rerun=false` | PASS | `docs/trust-audit-v2-raw.json:755-860` |
| 2 | `model_a_logistic` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.09405940594059403`; alert ratio `3.0289804372041216` | **FAIL** | `docs/trust-audit-v2-raw.json:100-121` |
| 2 | `model_a_xgboost` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.07534246575342463`; alert ratio `2.01311548347241` | **FAIL** | `docs/trust-audit-v2-raw.json:123-144` |
| 2 | `model_a_isolation_forest` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `null` (undefined; `0` test alerts, `docs/trust-audit-results.md:73`); alert ratio `0.0` | **FAIL** | `docs/trust-audit-v2-raw.json:146-167` |
| 2 | `model_b_logistic` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.31512605042016806`; alert ratio `0.41671533474021943` | **FAIL** | `docs/trust-audit-v2-raw.json:169-190` |
| 2 | `model_b_xgboost` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.4`; alert ratio `0.0437726191954012` | **FAIL** | `docs/trust-audit-v2-raw.json:192-213` |
| 2 | `model_b_isolation_forest` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.013513513513513487`; alert ratio `1.036549755068132` | PASS | `docs/trust-audit-v2-raw.json:215-236` |
| 2 | `ieee_primary_logistic` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.004064729031493186`; alert ratio `1.0671363579567341` | PASS | `docs/trust-audit-v2-raw.json:238-259` |
| 2 | `ieee_primary_xgboost` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.4032258064516129`; alert ratio `4.274304955007132` | **FAIL** | `docs/trust-audit-v2-raw.json:261-282` |
| 2 | `ieee_primary_isolation_forest` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.492497320471597`; alert ratio `50.959946219070545` | **FAIL** | `docs/trust-audit-v2-raw.json:284-305` |
| 2 | `ieee_sensitivity_c_logistic` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.006826845386132152`; alert ratio `1.0420135177801593` | PASS | `docs/trust-audit-v2-raw.json:307-328` |
| 2 | `ieee_sensitivity_c_xgboost` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.34413793103448276`; alert ratio `3.072344024461649` | **FAIL** | `docs/trust-audit-v2-raw.json:330-351` |
| 2 | `ieee_sensitivity_c_isolation_forest` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.003123536314320205`; alert ratio `1.174012772155787` | PASS | `docs/trust-audit-v2-raw.json:353-374` |
| 2 | `ieee_secondary_vendor_logistic` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.22863705972434917`; alert ratio `1.9962593512173696` | **FAIL** | `docs/trust-audit-v2-raw.json:376-397` |
| 2 | `ieee_secondary_vendor_xgboost` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.0691505673106409`; alert ratio `1.2107448777969105` | PASS | `docs/trust-audit-v2-raw.json:399-420` |
| 2 | `ieee_secondary_vendor_isolation_forest` | precision diff `<= 0.10`; alert-rate ratio `0.5–2.0` (`docs/trust-audit-spec.md:104-110`) | precision diff `0.45918367346938777`; alert ratio `22.022561967341097` | **FAIL** | `docs/trust-audit-v2-raw.json:422-443` |
| 3 | Model A XGBoost no-time | relative drop `<= 0.20` (`docs/trust-audit-spec.md:122`) | relative drop `0.1827312379389654` (reference `0.5433295244093281`; no-time `0.4440462478052223`; control gap `0.0`) | PASS | `docs/trust-audit-v2-raw.json:1256-1262` |
| 3 | Model A XGBoost time-only | PR-AUC `<= 2 x` validation fraud rate = `0.0298531716093088` (`docs/trust-audit-spec.md:123`) | PR-AUC `0.19052208617994412` (`12.764x` rate, `docs/trust-audit-v2.md:176`) | **FAIL** | `docs/trust-audit-v2-raw.json:1259,1263` |
| 3 | Model A XGBoost overall | both required checks pass (`docs/trust-audit-spec.md:125`) | no-time `PASS`; time-only `FAIL` | **FAIL** | `docs/trust-audit-v2-raw.json:1251,1262-1263` |
| 3 exploratory | Model B XGBoost no-time | relative drop `<= 0.20` (`docs/trust-audit-spec.md:129`) | relative drop `-0.17894687893831585` (reference `0.16230866641023795`; no-time `0.1913532956889903`) | PASS | `docs/trust-audit-v2-raw.json:1298-1302` |
| 3 exploratory | Model B XGBoost time-only | PR-AUC `<= 0.008326061663758` (`docs/trust-audit-spec.md:129`) | `0.0037886712157362513` | PASS | `docs/trust-audit-v2-raw.json:1300,1303,1307` |
| 3 exploratory | Model B XGBoost overall | both exploratory checks pass (`docs/trust-audit-spec.md:129`) | no-time `PASS`; time-only `PASS` | PASS | `docs/trust-audit-v2-raw.json:1294,1302-1303` |
| 3 exploratory (v1 recorded, invalid) | Model B XGBoost no-time | relative drop `<= 0.20` using recorded reference `0.543330` (`docs/trust-audit-results.md:123,126`) | no-time `0.191353`; relative drop `0.647814` | FAIL, marked `INVALID: wrong reference` | `docs/trust-audit-results.md:123,126` |

The v1 exploratory row is superseded by the v2 corrected reference (`docs/trust-audit-v2.md:189-196`); it remains reported because v1 is not rewritten (`docs/trust-audit-v2.md:14-15,224-225`).

## 2. Fail labels

Labels use only `EXPLAINED`, `PARTLY`, or `UNEXPLAINED`. Where no cause is stored, the row says `no cause stated`. Overall Audit 1, Audit 2, and Audit 3 `FAIL` statuses are aggregations of the failing rows below (`docs/trust-audit-spec.md:45`; `docs/trust-audit-v2.md:41-49`); no separate cause is stored for an overall aggregate status.

| audit | model | label | evidence / what is known and what is not |
|---|---|---|---|
| 1a | `model_b_logistic` | **PARTLY** | PR-AUC `0.012073010704094625` exceeds limit `0.006244546247818499` (`docs/trust-audit-v2-raw.json:886-888,892`). The ROC flag is `unexplained deviation` for ROC-AUC `0.6146656501698647` (`docs/trust-audit-v2-raw.json:887,893`), and the v2 limits say the Model B ROC deviations “remain unexplained” (`docs/trust-audit-v2.md:231`); v1 says their cause “is unexplained” and that a shuffled model beating chance does not itself prove leakage (`docs/trust-audit-results.md:35`). Known: multi-seed median PR-AUC `0.008149906780039682`, `6 / 10` above limit, rule outcome `persistent, investigate features` (`docs/trust-audit-v2.md:106`; `docs/trust-audit-v2-raw.json:921-924`), and the null-scorer outcome `null reproduces; test miscalibrated, leakage not supported` (`docs/trust-audit-null.md:19-22`). Not known: the cause of the ROC deviations is unexplained, and no cause is stated for the PR-AUC exceedance beyond the null-scorer's “test miscalibrated” outcome. |
| 2 | `model_a_logistic` | **PARTLY** | Precision difference `0.09405940594059403` passes the `<= 0.10` rule, but alert-rate ratio `3.0289804372041216` exceeds `2.0` (`docs/trust-audit-v2-raw.json:118-120`). Known: “Model A alert-ratio fails coincide with a test/validation prevalence ratio of 2.379” (`docs/trust-audit-results.md:94`; exact ratio `2.3785461869061226`, `docs/trust-audit-v2-raw.json:117`). Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:121`); no cause stated, and the coincidence note is not a cause. |
| 2 | `model_a_xgboost` | **PARTLY** | Precision difference `0.07534246575342463` passes, but alert-rate ratio `2.01311548347241` exceeds `2.0` (`docs/trust-audit-v2-raw.json:141-143`). Known: same Model A prevalence-ratio coincidence note (`docs/trust-audit-results.md:94`; ratio `2.3785461869061226`, `docs/trust-audit-v2-raw.json:140`). Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:144`); no cause stated. |
| 2 | `model_a_isolation_forest` | **PARTLY** | Precision difference is `null` because test precision is undefined with `0` test alerts (`docs/trust-audit-v2-raw.json:155-156,161-165`; `docs/trust-audit-results.md:73`), and alert-rate ratio `0.0` is below `0.5` (`docs/trust-audit-v2-raw.json:165-166`). Known: Model A prevalence ratio `2.3785461869061226` (`docs/trust-audit-v2-raw.json:163`) and the Model A alert-ratio coincidence note (`docs/trust-audit-results.md:94`). Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:167`); no cause stated for zero test alerts or the alert-rate ratio. |
| 2 | `model_b_logistic` | **PARTLY** | Test precision rose from `0.500000` to `0.815126` (`docs/trust-audit-v2.md:154`), so precision difference `0.31512605042016806` exceeds `0.10` (`docs/trust-audit-v2-raw.json:187`); alert ratio `0.41671533474021943` is also below `0.5` (`docs/trust-audit-v2-raw.json:188-189`). Known: “Many thresholds were selected on small validation alert sets, which may inflate validation precision” (`docs/trust-audit-results.md:96`); this is a “may” note, not a confirmed cause. Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:190`); no cause stated for the precision rise or alert-rate ratio drop. |
| 2 | `model_b_xgboost` | **PARTLY** | Test precision rose from `0.500000` to `0.900000` (`docs/trust-audit-v2.md:155`), so precision difference `0.4` exceeds `0.10` (`docs/trust-audit-v2-raw.json:210`); alert ratio `0.0437726191954012` is below `0.5` (`docs/trust-audit-v2-raw.json:211-212`). Known: the same small-validation-alert-set “may inflate validation precision” note (`docs/trust-audit-results.md:96`). Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:213`); no cause stated. |
| 2 | `ieee_primary_xgboost` | **PARTLY** | Precision difference `0.4032258064516129` exceeds `0.10` and alert ratio `4.274304955007132` exceeds `2.0` (`docs/trust-audit-v2-raw.json:279-281`). Known: “IEEE primary XGBoost shows precision 0.50 to 0.097 with prevalence ratio 1.008” (`docs/trust-audit-results.md:95`); the recorded prevalence ratio is `1.0075691767497001` (`docs/trust-audit-v2-raw.json:278`), and the spec records this known failure (`docs/trust-audit-spec.md:112`). Not known: raw `reason` is `null` (`docs/trust-audit-v2-raw.json:282`); no cause stated. |
| 2 | `ieee_primary_isolation_forest` | **UNEXPLAINED** | Precision difference `0.492497320471597` exceeds `0.10`; alert ratio `50.959946219070545` exceeds `2.0` (`docs/trust-audit-v2-raw.json:302-304`). Raw `reason` is `null` (`docs/trust-audit-v2-raw.json:305`); no cause stated. |
| 2 | `ieee_sensitivity_c_xgboost` | **UNEXPLAINED** | Precision difference `0.34413793103448276` exceeds `0.10`; alert ratio `3.072344024461649` exceeds `2.0` (`docs/trust-audit-v2-raw.json:348-350`). Raw `reason` is `null` (`docs/trust-audit-v2-raw.json:351`); no cause stated. |
| 2 | `ieee_secondary_vendor_logistic` | **UNEXPLAINED** | Precision difference `0.22863705972434917` exceeds `0.10`; alert ratio `1.9962593512173696` is within `0.5–2.0`, so it fails precision only (`docs/trust-audit-v2-raw.json:394-396`). Raw `reason` is `null` (`docs/trust-audit-v2-raw.json:397`); no cause stated. |
| 2 | `ieee_secondary_vendor_isolation_forest` | **UNEXPLAINED** | Precision difference `0.45918367346938777` exceeds `0.10`; alert ratio `22.022561967341097` exceeds `2.0` (`docs/trust-audit-v2-raw.json:440-442`). Raw `reason` is `null` (`docs/trust-audit-v2-raw.json:443`); no cause stated. |
| 3 | Model A XGBoost time-only | **PARTLY** | Time-only PR-AUC `0.19052208617994412` exceeds the `2 x` rate limit `0.0298531716093088` (`docs/trust-audit-v2.md:174-176`; `docs/trust-audit-spec.md:123`), while the no-time relative drop `0.1827312379389654` passes the `0.20` limit (`docs/trust-audit-v2.md:171-173,177`). Known: the time-only model uses only `hour_of_day`/`day_of_week` (`docs/trust-audit-spec.md:123`) and exceeds the limit by `12.764x` the fraud rate (`docs/trust-audit-v2.md:176`). Not known: the stored `reason` only restates “time_only PR-AUC exceeds 2x validation fraud rate” (`docs/trust-audit-v2-raw.json:1252`); no underlying cause stated. |
| 3 exploratory (v1 recorded, invalid) | Model B XGBoost no-time | **EXPLAINED** | v1 used `0.543330` instead of the required reference `0.16230866641023795` (`docs/trust-audit-results.md:123,126`; `docs/trust-audit-spec.md:129`), producing relative drop `0.647814` and recorded `FAIL`, marked `INVALID: wrong reference` (`docs/trust-audit-results.md:123`). v2 uses the recorded Model B reference and records `PASS` (`docs/trust-audit-v2.md:191,193-196`). |

## 3. Audit 2 is two-sided

Audit 2 is **two-sided**: `precision_difference = |test precision - validation precision|` (`docs/trust-audit-spec.md:104`) must be `<= 0.10`, and `alert_rate_ratio` must be finite and `0.5 <= alert_rate_ratio <= 2.0` (`docs/trust-audit-spec.md:106-108`). A test-precision rise or fall can fail the precision rule, and an alert-rate ratio below `0.5` or above `2.0` can fail the ratio rule; boundary values are inclusive (`docs/trust-audit-spec.md:110`).

Model B logistic and XGBoost failed the precision rule **because test precision rose**: logistic validation precision `0.500000` to test precision `0.815126`, and XGBoost `0.500000` to `0.900000`; the respective precision differences are `0.315126` and `0.400000`, both `> 0.10` (`docs/trust-audit-v2.md:154-155`; exact values `0.31512605042016806` and `0.4` at `docs/trust-audit-v2-raw.json:187,210`). Both rows also fail the lower alert-rate-ratio bound: `0.416715` and `0.043773` are below `0.5` (`docs/trust-audit-v2.md:154-155`; `docs/trust-audit-v2-raw.json:188,211`). Raw `reason` is `null` for both (`docs/trust-audit-v2-raw.json:190,213`); no cause stated. v1 recorded these rows `INCONCLUSIVE`; v2 records `FAIL` with `val_positives` `458` (`docs/trust-audit-v2.md:145-148`).

## 4. Audit 1a Model B logistic: null-scorer and account concentration

The seed-2026 Model B logistic row failed because shuffled-label validation PR-AUC `0.012073010704094625` exceeded the limit `0.006244546247818499` (`docs/trust-audit-v2-raw.json:886-892`); its ROC-AUC `0.6146656501698647` carries the descriptive flag `unexplained deviation` (`docs/trust-audit-v2-raw.json:887,893`).

The null-scorer follow-up recorded `M = 0.008149906780039682` (the v2 shuffled-label Model B logistic median PR-AUC; `docs/trust-audit-null.md:19`, `docs/trust-audit-v2.md:106`) and 200-draw null `q95 = 0.08351192228463565` (`docs/trust-audit-null.md:21,33`). Because `0.008149906780039682 <= 0.08351192228463565`, the pre-registered outcome is `null reproduces; test miscalibrated, leakage not supported` (`docs/trust-audit-null.md:22`); `M`'s percentile rank in the 200 null draws is `0.535` (`docs/trust-audit-null.md:23,36`). The 200 draws use seeds `2026–2225` (`docs/trust-audit-null.md:10`). The null-scorer document also states the random-direction null is not identical to shuffled-label training and “does not prove absence of leakage” (`docs/trust-audit-null.md:80-81`).

The stored positives-per-account diagnostic reports `110,016` scored rows, `458` positive rows, `1,981` distinct scored accounts, and **`61` distinct positive accounts** (the 61 attacked accounts) with all `458` OOF positive rows occurring in those `61` accounts (`docs/trust-audit-v2.md:125-128,134`; `docs/trust-audit-v2-raw.json:926-929`). It also reports max `16` positives on one positive account, mean `7.508196721311475`, and median `8.0` (`docs/trust-audit-v2.md:129-132`). This diagnostic is descriptive only and does not change any status (`docs/trust-audit-v2.md:134-135,229-230`). The multi-seed outcome (`6 / 10` seeds above limit; `persistent, investigate features`) is also descriptive for Audit 1a and does not replace the seed-2026 status (`docs/trust-audit-v2.md:106,115-116,227-228`).

## 5. Audit 3: time-only fail versus no-time pass

Required Model A XGBoost: the no-time check **passes** with reference PR-AUC `0.5433295244093281`, control PR-AUC `0.5433295244093281`, control gap `0.0`, no-time PR-AUC `0.4440462478052223`, and relative drop `0.1827312379389654 <= 0.20` (`docs/trust-audit-v2-raw.json:1256-1262`; `docs/trust-audit-v2.md:168-173,177`). The time-only check **fails** with PR-AUC `0.19052208617994412` against the `2 x` validation fraud-rate limit `0.0298531716093088`, or `12.764x` the fraud rate (`docs/trust-audit-v2.md:174-176`; limit rule `docs/trust-audit-spec.md:123`). Therefore required Audit 3 status is `FAIL` even though the no-time check passes (`docs/trust-audit-v2.md:179-183`; `docs/trust-audit-v2-raw.json:1251,1262-1263`).

Exploratory Model B XGBoost: the **v1 recorded** row used reference `0.543330`, no-time PR-AUC `0.191353`, relative drop `0.647814`, no-time `FAIL`, time-only PR-AUC `0.003789` `PASS`, overall `FAIL`, and was marked `INVALID: wrong reference` (`docs/trust-audit-results.md:123,126`; `docs/trust-audit-v2.md:189`). The v1 results state that spec section 4 line 129 requires reference `0.16230866641023795` and the recorded row's `0.5433` is invalid (`docs/trust-audit-results.md:126`; `docs/trust-audit-spec.md:129`). The v2 recorded correction uses reference `0.16230866641023795`, no-time PR-AUC `0.1913532956889903`, relative drop `-0.17894687893831585` (`PASS`), time-only PR-AUC `0.0037886712157362513` against limit `0.008326061663758` (`PASS`), and overall exploratory `PASS` (`docs/trust-audit-v2-raw.json:1294-1307`; `docs/trust-audit-v2.md:191`). The v1 derived post-hoc row already computed the same corrected direction (`reference 0.162309`, drop `-0.178947`, `PASS`; `docs/trust-audit-results.md:124`; `docs/trust-audit-v2.md:190`). No pass rule or threshold changed (`docs/trust-audit-v2.md:33-35,193-196`), and the exploratory result never affects required Audit 3 (`docs/trust-audit-spec.md:129`; `docs/trust-audit-v2.md:49-50,196`).

## 6. Exploratory, post-hoc

This section is **NOT a registered result and NOT a change of status**. It is only arithmetic on stored values: divide the Model A alert-rate ratio by the Model A prevalence ratio `2.3785` (the exact stored ratio `2.3785461869061226` rounded to four decimals, `docs/trust-audit-v2-raw.json:117,140,163`; `docs/trust-audit-results.md:71-73` displays `2.379`).

Using the four-decimal `2.3785`:

- `model_a_logistic`: `3.0289804372041216 / 2.3785 = 1.2734834716014807` (stored alert ratio `docs/trust-audit-v2-raw.json:119`; approximate `1.2735`).
- `model_a_xgboost`: `2.01311548347241 / 2.3785 = 0.846380274741396` (stored alert ratio `docs/trust-audit-v2-raw.json:142`; approximate `0.8464`).
- `model_a_isolation_forest`: `0.0 / 2.3785 = 0.0` (stored alert ratio `docs/trust-audit-v2-raw.json:165`).

Using the exact stored prevalence ratio `2.3785461869061226` gives `3.0289804372041216 / 2.3785461869061226 = 1.2734587429408073` for logistic and `2.01311548347241 / 2.3785461869061226 = 0.8463638396237981` for XGBoost; for isolation forest `0.0 / 2.3785461869061226 = 0.0`. These quotients are derived post hoc from quoted stored values, are not stored audit outputs, were not pre-registered, and do not alter any status (`docs/trust-audit-v2-raw.json:1374-1378`). No cause or interpretation is stored for these quotients; no cause stated.

## 7. Limits of this audit

- Pass/fail limits and audit definitions are the author's proposal, not the handbook, and were not externally reviewed; they are “to be confirmed with the guide” (`docs/trust-audit-results.md:156`). Update, 2026-12-27: the project guide has not reviewed the audit definitions or limits. They remain the author's proposal and were not externally reviewed.
- Thresholds and models are frozen; no retuning or threshold change is permitted (`docs/trust-audit-spec.md:193`). The freeze rule requires a dated amendment before an affected run for changes to scope, pass rules, statuses, seeds, thresholds, inputs, outputs, run count, or no-test-use/no-refit rules (`docs/trust-audit-spec.md:13`), and the recorded amendments state that no pass rule or threshold in prior sections changed (`docs/trust-audit-spec.md:218,240`; `docs/trust-audit-v2.md:33-35`).
- v2 is a declared amendment made after seeing v1 and does not rewrite v1 evidence or statuses (`docs/trust-audit-v2.md:14-19,224-225`). Its Model B multi-seed rule is descriptive and does not replace the frozen seed-2026 status rule (`docs/trust-audit-v2.md:227-228`); the positives-per-account diagnostic is descriptive only, not a leakage rule (`docs/trust-audit-v2.md:229-230`).
- No confidence intervals are reported (`docs/trust-audit-results.md:163`; `docs/trust-audit-v2.md:233`). v1 Audit 1a used a single shuffle seed `2026` per estimator (`docs/trust-audit-results.md:161`); v2 adds the ten-seed descriptive check (`docs/trust-audit-v2.md:30-35`).
- Audit 2 reads recorded aggregate metrics only; it cannot separate score-scale drift, prevalence shift, or feature drift, and small positive/alert counts can yield `NaN` precision or unstable ratios (`docs/trust-audit-spec.md:179`). Model B's Isolation Forest drift uses its recorded `146,690`-row window, not the OOF window (`docs/trust-audit-results.md:157`; `docs/trust-audit-v2-raw.json:222`), and Model B OOF scores are pooled across `3` time-ordered folds (`docs/trust-audit-results.md:162`; `docs/trust-audit-v2.md:232`).
- Audit 3 covers only Model A XGBoost time-feature removal and a time-only hour/day model on the frozen train/validation split, plus the exploratory Model B OOF mirror; it does not test every shortcut, estimator, or dataset (`docs/trust-audit-spec.md:180`). No audit accesses the test window, so these audits add no new test-set evidence (`docs/trust-audit-spec.md:183`; `docs/trust-audit-v2.md:234-235`).

## 8. Not claimed

No claim is made that leakage is absent. The null-scorer check supports only its recorded outcome: `M <= q95` yields `null reproduces; test miscalibrated, leakage not supported` (`docs/trust-audit-null.md:22`), and the null distribution “does not prove absence of leakage” (`docs/trust-audit-null.md:81`). A `FAIL` means a rule fixed before the run was not met; it does not by itself prove leakage, and a `PASS` does not prove leakage's absence (`docs/trust-audit-v2.md:236-237`; `docs/trust-audit-results.md:164`). The audits are diagnostics and cannot prove the absence of all leakage, shortcuts, or drift (`docs/trust-audit-spec.md:177`; Audit 1b checks names/contracts, not whether a permitted feature proxies the label, `docs/trust-audit-spec.md:178`). Nothing here asserts a cause where none is stored; rows without a stored cause say `no cause stated`.

## 9. Dated updates

- 2026-12-26: 12 real-broker Kafka tests that were skipped by default (6 in `test_kafka_adapter`, 6 in `test_kafka_integration`) ran against the broker from `docker/docker-compose.yml` (`apache/kafka` 4.4.0, container `trustflow-kafka`) and passed. The run of `test_kafka*.py` had 33 tests, OK, 0 skipped; only those 12 need a broker.
- 2026-12-27: the full suite ran with `TRUSTFLOW_KAFKA=1` and the broker up: 681 tests, OK, 0 skipped, 546.032 s.
- These are test runs. They are not a rerun of Audit 1c. The stored Audit 1c record, including `fake_broker_only=true` and `real_kafka_broker=false`, is unchanged and is not edited.
- During those runs a background Kafka thread printed `OSError` `WinError 10038` while the test still passed. Cause not investigated.
- No claim is made about load, multi-partition behaviour or production readiness.
