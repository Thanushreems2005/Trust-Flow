# A16 Volume-Capped Isolation Forest Watchdog Study

**Purpose.** Record the preregistered q99/q99.5/q99.8/q99.9 training-fold IF alert grid, the 0.30% pooled IF rate selection, and descriptive Study A/LOSO counts.
**Method.** `3` time-ordered folds; logistic threshold `0.9896317955829664`; IF params `{'max_samples': 2048, 'n_estimators': 300}` on `35` features; grid `q99, q99.5, q99.8, q99.9 on each fold's training-fold anomaly scores`; target IF rate `0.003`; selection `closest pooled IF actual alert rate over the 3 scored folds to 0.30% of events; chosen by volume only, never by accounts caught`; matched-volume control `lowered logistic threshold matched to union pooled alert volume`; scenario use `grouping only; never a model input`.
**Counts.** Scored rows `110,016`; positives `458`; scored ATO accounts `61`; `descriptive_only=True`.

## Gate 1: logistic OOF reproduction

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Rows | Positives | Steps | Threshold | TP | FP |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 0.341755800648 | 0.341755800648 | 0 | 0.001 | `True` | 110,016 | 458 | 803-1056 | 0.989631795583 | 150 | 150 |

## Gate 2: q99 reference reproduction

| Passed | Exact match | IF accounts | Expected IF accounts | IF alerts | Expected IF alerts | Union accounts | Expected union accounts | Union alerts | Expected union alerts | LOSO scenarios | LOSO exact | Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `True` | `True` | 27 | 27 | 1,524 | 1,524 | 39 | 39 | 1,712 | 1,712 | 7 | `True` | 0 |

## Chosen level

Chosen level: `q99.8` selected by pooled IF actual alert rate `0.002872` (`316` alerts) closest to target `0.003000` (abs diff `0.000128`), volume only.

### Chosen level training-fold cut scores

| Fold | Training-fold cut score |
|---:|---:|
| 1 | 0.586739087052 |
| 2 | 0.581563832756 |
| 3 | 0.582000212061 |

## Grid level results

| Level | Fraction | Pooled IF alert rate | Pooled IF alerts | Logistic caught (of 61) | IF caught | IF-only extras | Union caught | Union event precision | Union alerts | Matched-volume logistic caught | Control threshold | LOSO totaling IF/control/union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q99` | 0.01 | 0.013853 | 1,524 | 28 | 27 | 11 | 39 | 0.095210 | 1,712 | 41 | 0.939223476313 | 28/36/36 |
| `q99.5` | 0.005 | 0.007117 | 783 | 28 | 22 | 6 | 34 | 0.159960 | 994 | 35 | 0.963343813605 | 20/31/28 |
| `q99.8` | 0.002 | 0.002872 | 316 | 28 | 17 | 3 | 31 | 0.283364 | 547 | 31 | 0.97913155574 | 16/28/27 |
| `q99.9` | 0.001 | 0.001191 | 131 | 28 | 14 | 2 | 30 | 0.404700 | 383 | 28 | 0.986339567049 | 13/26/26 |

## LOSO counts

Each grid level reports the seven held-out scenarios; matched-volume logistic is lowered to that grid level's pooled union alert volume. The chosen level is `q99.8`.

### LOSO: `q99`

| Held-out scenario | Scored ATO accounts | IF caught | Matched-volume logistic caught | Union caught |
|---|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 3 | 5 | 3 |
| **ato_low_and_slow** | 6 | 3 | 0 | 3 |
| `ato_mixed` | 10 | 6 | 10 | 10 |
| `ato_off_hours` | 8 | 2 | 2 | 3 |
| `ato_transaction_type_deviation` | 8 | 3 | 4 | 3 |
| `ato_unfamiliar_recipient` | 9 | 4 | 6 | 5 |
| `ato_velocity_burst` | 11 | 7 | 9 | 9 |
| **Totals** | **61** | **28** | **36** | **36** |

### LOSO: `q99.5`

| Held-out scenario | Scored ATO accounts | IF caught | Matched-volume logistic caught | Union caught |
|---|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 2 | 4 | 2 |
| **ato_low_and_slow** | 6 | 0 | 0 | 0 |
| `ato_mixed` | 10 | 6 | 10 | 10 |
| `ato_off_hours` | 8 | 2 | 1 | 3 |
| `ato_transaction_type_deviation` | 8 | 1 | 3 | 1 |
| `ato_unfamiliar_recipient` | 9 | 3 | 4 | 4 |
| `ato_velocity_burst` | 11 | 6 | 9 | 8 |
| **Totals** | **61** | **20** | **31** | **28** |

### LOSO: `q99.8`

| Held-out scenario | Scored ATO accounts | IF caught | Matched-volume logistic caught | Union caught |
|---|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 2 | 3 | 2 |
| **ato_low_and_slow** | 6 | 0 | 0 | 0 |
| `ato_mixed` | 10 | 3 | 10 | 10 |
| `ato_off_hours` | 8 | 1 | 1 | 2 |
| `ato_transaction_type_deviation` | 8 | 1 | 1 | 1 |
| `ato_unfamiliar_recipient` | 9 | 3 | 4 | 4 |
| `ato_velocity_burst` | 11 | 6 | 9 | 8 |
| **Totals** | **61** | **16** | **28** | **27** |

### LOSO: `q99.9`

| Held-out scenario | Scored ATO accounts | IF caught | Matched-volume logistic caught | Union caught |
|---|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 1 | 3 | 2 |
| **ato_low_and_slow** | 6 | 0 | 0 | 0 |
| `ato_mixed` | 10 | 3 | 10 | 10 |
| `ato_off_hours` | 8 | 0 | 1 | 1 |
| `ato_transaction_type_deviation` | 8 | 1 | 0 | 1 |
| `ato_unfamiliar_recipient` | 9 | 2 | 4 | 4 |
| `ato_velocity_burst` | 11 | 6 | 8 | 8 |
| **Totals** | **61** | **13** | **26** | **26** |

## Frozen artifact hashes

| Artifact | Path | SHA-256 before | SHA-256 after | Expected | Unchanged |
|---|---|---|---|---|---|
| Model A XGBoost | `models/model_a/final_xgboost.joblib` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic | `models/model_b/final_logistic.joblib` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |
| Model B Isolation Forest | `models/model_b/if_final.joblib` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `True` |

**Runtime seconds.** `550.285`

## Limits

- simulated data
- dev OOF only; Model B test steps 1057-1560 are never scored
- 6-11 attacked accounts per scenario
- counts unstable
- descriptive only; no pass/fail rule
- grid fixed in advance
- no test claim
