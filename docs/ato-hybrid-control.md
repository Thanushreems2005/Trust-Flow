# A15b Matched-Volume Control for Study B

**Purpose.** Record the A15b matched-volume logistic control for each held-out scenario's Study B leave-one-scenario-out run.
**Method.** `3` time-ordered folds; logistic threshold `0.9896317955829664`; IF alert rule `score >= q99 of each fold's training-fold anomaly scores`; control rule `lowered logistic threshold matched to IF pooled alert volume per held-out scenario`; scenario use `grouping only; never a model input`.
**Counts.** Scored rows `110,016`; positives `458`; scored ATO accounts `61`; `descriptive_only=True`.

## Gate: LOSO count reproduction

| Passed | Exact match | Scenarios checked | Source | Mismatches |
|---|---|---:|---|---|
| `True` | `True` | 7 | `docs/ato-hybrid-raw.json` | 0 |

## Control: matched-volume logistic thresholds

| Held-out scenario | Scored ATO accounts | Logistic frozen caught | IF caught | Matched-volume logistic caught | Volume used | Control threshold |
|---|---:|---:|---:|---:|---:|---:|
| `ato_amount_deviation` | 9 | 1 | 3 | 5 | 1,576 | 0.94170608203 |
| `ato_low_and_slow` | 6 | 0 | 3 | 0 | 1,540 | 0.955914493987 |
| `ato_mixed` | 10 | 10 | 6 | 10 | 1,560 | 0.951277215738 |
| `ato_off_hours` | 8 | 1 | 2 | 1 | 1,515 | 0.945075750623 |
| `ato_transaction_type_deviation` | 8 | 0 | 3 | 4 | 1,535 | 0.933265714575 |
| `ato_unfamiliar_recipient` | 9 | 4 | 4 | 6 | 1,590 | 0.95563522047 |
| `ato_velocity_burst` | 11 | 8 | 7 | 9 | 1,611 | 0.949365246158 |
| **Totals** | **61** | **24** | **28** | **35** | **10,927** | |

### Totals

Scenarios `7`; scored attacked accounts `61`; logistic caught `24`; IF caught `28`; matched-volume logistic caught `35`; total volume used `10,927`.

## Frozen artifact hashes

| Artifact | Path | SHA-256 before | SHA-256 after | Expected | Unchanged |
|---|---|---|---|---|---|
| Model A XGBoost | `models/model_a/final_xgboost.joblib` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic | `models/model_b/final_logistic.joblib` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |
| Model B Isolation Forest | `models/model_b/if_final.joblib` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `True` |

**Runtime seconds.** `339.313`

## Limits

- simulated data
- dev OOF only; Model B test steps 1057-1560 are never scored
- 6-11 attacked accounts per scenario
- counts unstable
- descriptive only; no pass/fail rule
- no test claim
