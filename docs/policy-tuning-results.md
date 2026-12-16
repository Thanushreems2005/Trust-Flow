# Policy Tuning Results (Validation Only)

**Purpose.** Record the validation-only S2 window and S3 delay tuning that freezes the policy parameters before the evaluation phase.

**Inputs.** The four P1a validation score files under `artifacts/policy_study/` and the frozen validation thresholds and recorded validation precisions in `models/model_a/final_results.json` and `models/ieee_cis/primary/dev_result.json` (read only).

**Outputs.** This document, the full tuning artifact `artifacts/policy_study/tuning_validation.json` (gitignored), and the committed frozen parameter file `configs/policy_frozen_params.json`.

**How to run.** `.venv\Scripts\python.exe -m src.policy.step02_tune_validation`

**Used by.** The P4 policy run, which must read the frozen parameters unchanged, and the P5 results document.

## Method

- Model A (`xgboost`, `logistic`) and IEEE-CIS primary (`xgboost`, `logistic`) were tuned on validation rows only, sorted by `(step, event_sequence)`.
- The frozen threshold and recorded validation precision came from the result JSON files; the recorded budget was recovered from the recorded `tp`, `fp`, and `rows` counts.
- The budget was computed on validation as the share of rows with `score >= frozen_threshold`, and the target precision was computed at that frozen threshold.
- Both computed values had to match the recorded values within `1e-4`; any mismatch would have raised an error.
- S2 used the frozen `W` grid `{24, 48, 168}` and S3 used the frozen `D` grid `{24, 72}` with the P2 strategy implementation, including the frozen-threshold fallbacks and the 24-step S3 blocks.
- The primary gap was `|validation precision - target precision|`, counting zero-alert `NaN` precision as `0`. Ties were broken toward the larger `W` or larger `D`. Zero-alert 24-step blocks were counted on validation.

## Frozen Parameters

| Dataset | Estimator | Chosen W | Chosen D | Frozen threshold | Budget | Target precision |
|---|---|---:|---:|---:|---:|---:|
| Model A | xgboost | 24 | 72 | 0.9763670563697815 | 0.014137310661017933 | 0.5 |
| Model A | logistic | 24 | 72 | 0.9814263007119391 | 0.002599965179037781 | 0.5 |
| IEEE-CIS primary | xgboost | 168 | 24 | 0.4955020546913147 | 0.0021704605611434623 | 0.5 |
| IEEE-CIS primary | logistic | 168 | 24 | 0.14890769243893884 | 0.045857596611964 | 0.20173160173160173 |

## Model B Copy Mapping

Model B copies the Model A choices per estimator without reading any Model B file: Model B `xgboost` copies `chosen_w=24`, `chosen_d=72` from Model A `xgboost`; Model B `logistic` copies `chosen_w=24`, `chosen_d=72` from Model A `logistic`. Model B remains exploratory.

## Full Validation Grid

| Dataset | Estimator | Axis | Value | Primary gap | Zero-alert blocks | Chosen |
|---|---|---|---:|---:|---:|---|
| Model A | xgboost | W | 24 | 0.037291817523533666 | 0 | yes |
| Model A | xgboost | W | 48 | 0.045123726346433746 | 0 | no |
| Model A | xgboost | W | 168 | 0.05071428571428571 | 0 | no |
| Model A | xgboost | D | 24 | 0.04575163398692811 | 0 | no |
| Model A | xgboost | D | 72 | 0.023702031602708784 | 0 | yes |
| Model A | logistic | W | 24 | 0.02358490566037741 | 0 | yes |
| Model A | logistic | W | 48 | 0.02604166666666663 | 0 | no |
| Model A | logistic | W | 168 | 0.06172839506172845 | 0 | no |
| Model A | logistic | D | 24 | 0.009708737864077666 | 0 | no |
| Model A | logistic | D | 72 | 0.002304147465437778 | 0 | yes |
| IEEE-CIS primary | xgboost | W | 24 | 0.052083333333333315 | 1 | no |
| IEEE-CIS primary | xgboost | W | 48 | 0.0736842105263158 | 1 | no |
| IEEE-CIS primary | xgboost | W | 168 | 0.029761904761904767 | 1 | yes |
| IEEE-CIS primary | xgboost | D | 24 | 0.02966101694915252 | 1 | yes |
| IEEE-CIS primary | xgboost | D | 72 | 0.04112554112554112 | 1 | no |
| IEEE-CIS primary | logistic | W | 24 | 0.004243017256715886 | 0 | no |
| IEEE-CIS primary | logistic | W | 48 | 0.0053131821750355135 | 0 | no |
| IEEE-CIS primary | logistic | W | 168 | 0.0036889995439218226 | 0 | yes |
| IEEE-CIS primary | logistic | D | 24 | 0.011998335501103491 | 0 | yes |
| IEEE-CIS primary | logistic | D | 72 | 0.015743698505795295 | 0 | no |

Parameters frozen before any test use.
