# API Fixed HOLD Cut (A13a0)

Purpose: Record how `configs/api_hold_cut.json` derives fixed Model A and Model B
HOLD cuts from development-window data only.
Inputs: Frozen Model A validation rows (steps 501-620, TRANSFER and CASH_OUT),
the frozen Model B dev OOF score archive, the frozen thresholds, and the frozen
joblib SHA-256 constants.
Outputs: The aggregate-only fixed-cut configuration used by the A13a API service;
no row-level lists and no test-window data.
How to run: `.venv\Scripts\python.exe -m src.api.step_derive_hold_cut`
(one-shot; refuses to overwrite an existing `configs/api_hold_cut.json`).
Used by: the A13a API tier logic and the A13a service tests.

## Definition and approximation limit

The fixed-cut approximation of the policy study's per-batch "top 25% of alerts"
rule is chosen for single-event scoring. It is **not a policy-study result**.
The API cannot rank a live batch at scoring time, so a scalar cut is derived
from development alert scores: scores at or above the frozen threshold are
alerts, and the HOLD cut is the 75th percentile of those alert scores.

- `score >= hold_cut` -> `HOLD`
- `threshold <= score < hold_cut` -> `VERIFY`
- `score < threshold` -> `ALLOW`

HOLD share on live traffic can differ from 25% because live scores and alert
volumes need not match the development windows.

## Development sources

- Model A: validation steps 501-620, TRANSFER and CASH_OUT only, scored with
  the frozen XGBoost model through the existing loader; threshold
  `0.9763670563697815`.
- Model B: the `score` array in the A11 dev OOF archive
  `artifacts/ato_policy/oof_scores_model_b_logistic.npz`; threshold
  `0.9896317955829664`.

The derivation refuses Model A test steps 621-743 and Model B test steps
1057-1560, checks both frozen joblib hashes before and after the run, and
writes only aggregate fields (`model`, `threshold`, `n_alerts`, `percentile`,
`hold_cut`, `source_window`) with no lists.
