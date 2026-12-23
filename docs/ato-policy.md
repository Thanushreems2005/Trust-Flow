# ATO Account Policy Study Results
**Purpose.** Record the A11 exploratory ATO account-level policy study for the Model B logistic estimator using regenerated time-ordered OOF scores.
**Inputs.** Frozen Model B feature tables, raw validation-window rows, `models/model_b/dev_selection.json`, and a hash of the frozen joblib; Model B test steps are never used.
**Outputs.** `docs/ato-policy-raw.json` and this markdown generated from that JSON; row-level OOF arrays stay in the gitignored `artifacts/ato_policy/` path.
**How to run.** `.venv\Scripts\python.exe -m src.policy.step_run_ato_policy`
**Used by.** The A11 ATO account-policy record; descriptive only with no pass/fail rule.
**Descriptive only.** `descriptive_only=True`; no pass/fail rule is applied to the fold-3 metrics.

## OOF score regeneration gate

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Scored rows | Positives | Steps | Threshold | TP | FP |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 0.341756 | 0.341756 | 0.000000 | 0.001000 | `True` | 110,016 | 458 | 803-1056 | 0.9896317955829664 | 150 | 150 |

## Fold 1-2 tuning

**P1 selection.** `H=6` with P0 folds-1/2 volume 261 and cap 783 (3x P0).

| H | Eligible | ATO accounts | Accounts caught | ATO events caught/held | Event precision | Alert volume | Median steps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | `True` | 49 | 23 | 137 | 0.344221 | 398 | 0.000 |
| 12 | `True` | 49 | 23 | 138 | 0.273810 | 504 | 0.000 |
| 24 | `True` | 49 | 23 | 141 | 0.191316 | 737 | 0.000 |

**P2 selection.** `m=2`, `k=5`, `q_level=0.99`, `q=0.965410` with P0 folds-1/2 volume 261 and cap 783 (3x P0).

| q level | Folds 1-2 quantile q |
|---:|---:|
| 0.90 | 0.666579 |
| 0.95 | 0.827313 |
| 0.99 | 0.965410 |

| m | k | q level | q | Eligible | ATO accounts | Accounts caught | ATO events caught/held | Event precision | Alert volume | Median steps |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 0.90 | 0.666579 | `False` | 49 | 40 | 210 | 0.054616 | 3,845 | 0.000 |
| 2 | 3 | 0.95 | 0.827313 | `False` | 49 | 30 | 170 | 0.107937 | 1,575 | 0.000 |
| 2 | 3 | 0.99 | 0.965410 | `True` | 49 | 23 | 127 | 0.433447 | 293 | 1.000 |
| 2 | 5 | 0.90 | 0.666579 | `False` | 49 | 42 | 231 | 0.030331 | 7,616 | 0.000 |
| 2 | 5 | 0.95 | 0.827313 | `False` | 49 | 31 | 181 | 0.058977 | 3,069 | 0.000 |
| 2 | 5 | 0.99 | 0.965410 | `True` | 49 | 24 | 133 | 0.294248 | 452 | 1.000 |

## Fold 3 evaluation

**Descriptive only.** Fold 3 is evaluated once with the folds-1/2 selected settings; no pass/fail rule is applied.

| Policy | Settings | Distinct ATO accounts | Accounts caught | ATO events caught/held | Event precision | Alert volume | Median steps |
|---|---|---:|---:|---:|---:|---:|---:|
| P0 | threshold=0.9896317955829664 | 13 | 4 | 24 | 0.615385 | 39 | 0.000 |
| P1 | threshold=0.9896317955829664, H=6 | 13 | 4 | 26 | 0.472727 | 55 | 0.000 |
| P2 | m=2, k=5, q=0.965409699083621 | 13 | 4 | 29 | 0.408451 | 71 | 0.000 |

## Artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| `model_b_logistic` (`models/model_b/final_logistic.joblib`) | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |

## Limits

- exploratory
- fold 3 has few ATO accounts so CIs unreliable
- dev data only
- simulated
- no test claim
