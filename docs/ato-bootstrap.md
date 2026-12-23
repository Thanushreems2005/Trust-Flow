# ATO Account-Clustered Bootstrap Results
**Purpose.** Record the A14 descriptive account-clustered bootstrap for the Model B logistic full OOF scores and the paired graph-ablated OOF scores.
**Inputs.** Required `artifacts/ato_policy/oof_scores_model_b_logistic.npz`, frozen feature tables, `models/model_b/dev_selection.json`, and frozen joblib hashes; Model B test steps are never used.
**Outputs.** `docs/ato-bootstrap-raw.json` and this markdown generated from that JSON; row-level arrays remain in memory only.
**How to run.** `.venv\Scripts\python.exe -m src.audits.step_run_ato_bootstrap`
**Used by.** The A14 ato-bootstrap record; descriptive only with no pass/fail rule.
**Descriptive only.** `descriptive_only=True`; `graph_check_rule=no pass/fail rule`.

## Method

Resample `account_id` with replacement, keeping all rows per chosen account; `2000` resamples, seed `2026`, percentile `95%` CI; skip single-class resamples; paired draws use identical accounts; threshold `0.9896317955829664`.

## Counts

| Scored rows | Positives | Scored accounts | ATO accounts |
|---:|---:|---:|---:|
| 110,016 | 458 | 1,981 | 61 |

## Gate 1: full OOF reproduction

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Scored rows | Positives | Steps | Threshold | TP | FP |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 0.341756 | 0.341756 | 0.000000 | 0.001000 | `True` | 110,016 | 458 | 803-1056 | 0.9896317955829664 | 150 | 150 |

## Part 1: full Model B OOF account-clustered bootstrap

| Metric | Point estimate | 95% CI low | 95% CI high |
|---|---:|---:|---:|
| `pr_auc` | 0.341756 | 0.225882 | 0.450200 |
| `roc_auc` | 0.859222 | 0.807752 | 0.902231 |
| `precision_at_threshold` | 0.500000 | 0.359424 | 0.613499 |
| `recall_at_threshold` | 0.327511 | 0.227678 | 0.425505 |
| `accounts_caught_share` | 0.459016 | 0.333333 | 0.594241 |

Valid resamples: `2000`; skipped single-class: `0`; requested: `2000`; seed: `2026`; CI level: `0.95`.

## Gate 2: ablated OOF reproduction

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Rows | Positives | Features full -> ablated |
|---:|---:|---:|---:|---|---:|---:|---|
| 0.317517 | 0.317517 | 0.000000 | 0.001000 | `True` | 110,016 | 458 | 35 -> 29 |

Removed graph features (`6`):

- `recipient_in_degree_24h`
- `recipient_in_degree_total`
- `recipient_in_degree_this_step`
- `recipient_distinct_senders_total`
- `recipient_age_steps`
- `recipient_burst_ratio`

## Part 2: paired graph check

| Metric | Point estimate | 95% CI low | 95% CI high | CI includes 0 | Resamples | Valid | Skipped | Seed |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `pr_auc_difference_full_minus_ablated` | 0.024238 | 0.008911 | 0.040096 | `False` | 2000 | 2000 | 0 | 2026 |

No pass/fail rule is applied to the paired graph check.

## Frozen artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| Model A XGBoost (`models/model_a/final_xgboost.joblib`) | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |
| Model B logistic (`models/model_b/final_logistic.joblib`) | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `True` |

## Limits

- simulated data
- dev OOF only; Model B test steps 1057-1560 are never scored
- only 61 ATO accounts so CIs are wide
- descriptive only; no pass/fail rule
- one seed (2026); resampling variability only, not model-selection uncertainty
- no test claim
