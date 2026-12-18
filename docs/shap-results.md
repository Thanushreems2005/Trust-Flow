# SHAP Results (Raw)
**Purpose.** Record the S3b native SHAP explanation results for the frozen Model A XGBoost and Model B logistic estimators so feature and layer reliance can be compared with the recorded layer ablations.
**Inputs.** Frozen feature tables and model artifacts under `data/` and `models/` (read-only), saved test scores, `docs/complete-metrics-raw.json`, `configs/reason_codes.json`, and the recorded ablations in `docs/model-results.md`.
**Outputs.** `docs/shap-results-raw.json` and this markdown aggregate; row-level per-alert reason codes stay under gitignored `artifacts/shap/`.
**How to run.** `.venv\Scripts\python.exe -m src.models.step_run_shap`
**Used by.** The S4 results review, the thesis explanation section, and the later deferred S5 tier hook.
**Note:** 1 step = 1 hour. SHAP explains the model, not the cause; all SHAP values are on the log-odds scale, and the layer link is descriptive only, not causal.

## Model A XGBoost (27 features)
- Artifact: `models/model_a/final_xgboost.joblib`; SHA-256 `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09`; unchanged: `True`.
- Saved-score consistency: max abs diff `0.000e+00` (tolerance `1.0e-06`); alerts `1,095` equals recorded TP+FP `1,095` at frozen threshold `0.9763670563697815`.
- Sampling: seed `2026`, no replacement, global sample `5,000` test rows, linear background `none (tree method)`; alerts always included.

### Top 15 features by mean absolute SHAP

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | `recipient_in_degree_total` | 0.824653 |
| 2 | `type_CASH_OUT` | 0.747760 |
| 3 | `day_of_week` | 0.625565 |
| 4 | `hour_of_day` | 0.612819 |
| 5 | `amount` | 0.550153 |
| 6 | `recipient_age_steps` | 0.475033 |
| 7 | `log_amount` | 0.140066 |
| 8 | `recipient_in_degree_24h` | 0.137323 |
| 9 | `recipient_distinct_senders_total` | 0.073453 |
| 10 | `recipient_burst_ratio` | 0.060385 |
| 11 | `type_TRANSFER` | 0.060383 |
| 12 | `recipient_in_degree_this_step` | 0.008307 |
| 13 | `sender_steps_since_last_tx` | 0.000736 |
| 14 | `sender_amount_sum_168` | 0.000089 |
| 15 | `sender_amount_sum_24` | 0.000012 |

### Layer share (M1-M4)

| Layer | Features retained | Mean absolute SHAP total | Share | Note |
|---|---:|---:|---:|---|
| M1 transaction (`m1_transaction`) | 6 | 2.736745 | 0.633984 |  |
| M2 velocity (`m2_velocity`) | 15 | 0.000842 | 0.000195 |  |
| M3 behaviour (`m3_behaviour`) | 0 | 0.000000 | 0.000000 | none retained (0 features) |
| M4 graph (`m4_graph`) | 6 | 1.579153 | 0.365821 |  |

### Additivity and timing checks

| Check | Value |
|---|---:|
| Additivity tolerance | 1.0e-04 |
| Additivity max abs error (sample) | 7.158e-06 |
| Additivity max abs error (alerts) | 7.311e-06 |
| Additivity max abs error (overall) | 7.311e-06 |
| Determinism identical on repeat | `True` (max abs diff 0.000e+00) |
| Alerts explained | 1,095 |
| Alerts with NO_POSITIVE_CONTRIBUTOR | 0 (0.000000 share) |
| Single-row latency median | 22.0630 ms |
| Single-row latency p95 | 39.5619 ms |
| Timing protocol | 50 warm-up dropped, 1,000 measured alert calls |

### How often each feature is the top-1 reason
The first selected reason code is counted for every alert; in `NO_POSITIVE_CONTRIBUTOR` alerts the largest absolute contributor is counted.

| Feature | Alerts where top-1 reason |
|---|---:|
| `hour_of_day` | 807 |
| `amount` | 238 |
| `recipient_in_degree_total` | 50 |
| `log_amount` | 0 |
| `type_CASH_OUT` | 0 |
| `type_TRANSFER` | 0 |
| `day_of_week` | 0 |
| `sender_prior_count` | 0 |
| `sender_tx_count_1` | 0 |
| `sender_amount_sum_1` | 0 |
| `sender_distinct_recipients_1` | 0 |
| `sender_tx_count_6` | 0 |
| `sender_amount_sum_6` | 0 |
| `sender_distinct_recipients_6` | 0 |
| `sender_tx_count_24` | 0 |
| `sender_amount_sum_24` | 0 |
| `sender_distinct_recipients_24` | 0 |
| `sender_tx_count_168` | 0 |
| `sender_amount_sum_168` | 0 |
| `sender_distinct_recipients_168` | 0 |
| `sender_tx_count_this_step` | 0 |
| `sender_steps_since_last_tx` | 0 |
| `recipient_in_degree_24h` | 0 |
| `recipient_in_degree_this_step` | 0 |
| `recipient_distinct_senders_total` | 0 |
| `recipient_age_steps` | 0 |
| `recipient_burst_ratio` | 0 |

### Layer link to recorded ablation increments

| Layer | Features retained | SHAP share | Recorded ablation row | Ablation features | Ablation PR-AUC | Ablation ROC-AUC | Delta PR vs full | Delta ROC vs full |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| M1 transaction | 6 | 0.633984 | M1 | 6 | 0.4659 | 0.8831 | -0.1408 | -0.0519 |
| M2 velocity | 15 | 0.000195 | n/a | n/a | n/a | n/a | n/a | n/a |
| M3 behaviour (none retained (0 features)) | 0 | 0.000000 | n/a | n/a | n/a | n/a | n/a | n/a |
| M4 graph | 6 | 0.365821 | M1+M4 | 12 | 0.6022 | 0.9349 | -0.0045 | -0.0001 |

Full-model reference row: M1+M2+M3+M4 (full) (27 features) PR-AUC 0.6067, ROC-AUC 0.9350, delta PR +0.0000, delta ROC +0.0000.

Descriptive comparison only; not causal, and no significance test was run.

### Illustrative reason-code examples (no row identifiers)

Example 1 (status: `POSITIVE_CONTRIBUTORS`):
- `recipient_in_degree_total` (contribution +2.144568): Number of earlier transactions to this recipient. Observed value: 0; typical value (sample median): 4.
- `day_of_week` (contribution +0.716602): Day of the week, taken from the step over 24 modulo 7. Observed value: 4; typical value (sample median): 0.
- `recipient_age_steps` (contribution +0.491358): Current step minus the first step this recipient was seen as a recipient; zero if never seen before. Observed value: 0; typical value (sample median): 414.

Example 2 (status: `POSITIVE_CONTRIBUTORS`):
- `recipient_in_degree_total` (contribution +2.143210): Number of earlier transactions to this recipient. Observed value: 0; typical value (sample median): 4.
- `day_of_week` (contribution +0.668004): Day of the week, taken from the step over 24 modulo 7. Observed value: 4; typical value (sample median): 0.
- `recipient_age_steps` (contribution +0.483920): Current step minus the first step this recipient was seen as a recipient; zero if never seen before. Observed value: 0; typical value (sample median): 414.

## Model B logistic (35 features)
- Artifact: `models/model_b/final_logistic.joblib`; SHA-256 `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2`; unchanged: `True`.
- Saved-score consistency: max abs diff `0.000e+00` (tolerance `1.0e-06`); alerts `238` equals recorded TP+FP `238` at frozen threshold `0.9896317955829664`.
- Sampling: seed `2026`, no replacement, global sample `5,000` test rows, linear background `2,000 training rows`; alerts always included.

### Top 15 features by mean absolute SHAP

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | `sender_prior_count` | 0.844366 |
| 2 | `log_amount` | 0.827952 |
| 3 | `sender_distinct_recipients_6` | 0.523806 |
| 4 | `off_hours_surprisal` | 0.514160 |
| 5 | `sender_distinct_recipients_168` | 0.435618 |
| 6 | `sender_amount_sum_168` | 0.371164 |
| 7 | `new_recipient_flag` | 0.359151 |
| 8 | `sender_tx_count_this_step` | 0.328038 |
| 9 | `amount` | 0.251015 |
| 10 | `recipient_age_steps` | 0.231921 |
| 11 | `sender_amount_sum_24` | 0.221607 |
| 12 | `sender_tx_count_6` | 0.204572 |
| 13 | `sender_tx_count_1` | 0.175039 |
| 14 | `rare_type_flag` | 0.156501 |
| 15 | `sender_distinct_recipients_1` | 0.153403 |

### Layer share (M1-M4)

| Layer | Features retained | Mean absolute SHAP total | Share | Note |
|---|---:|---:|---:|---|
| M1 transaction (`m1_transaction`) | 9 | 1.367869 | 0.209147 |  |
| M2 velocity (`m2_velocity`) | 16 | 3.734703 | 0.571037 |  |
| M3 behaviour (`m3_behaviour`) | 4 | 1.043839 | 0.159603 |  |
| M4 graph (`m4_graph`) | 6 | 0.393804 | 0.060213 |  |

### Additivity and timing checks

| Check | Value |
|---|---:|
| Additivity tolerance | 1.0e-06 |
| Additivity max abs error (sample) | 3.553e-15 |
| Additivity max abs error (alerts) | 5.329e-15 |
| Additivity max abs error (overall) | 5.329e-15 |
| Determinism identical on repeat | `True` (max abs diff 0.000e+00) |
| Alerts explained | 238 |
| Alerts with NO_POSITIVE_CONTRIBUTOR | 0 (0.000000 share) |
| Single-row latency median | 16.8242 ms |
| Single-row latency p95 | 34.6808 ms |
| Timing protocol | 50 warm-up dropped, 1,000 measured alert calls |

### How often each feature is the top-1 reason
The first selected reason code is counted for every alert; in `NO_POSITIVE_CONTRIBUTOR` alerts the largest absolute contributor is counted.

| Feature | Alerts where top-1 reason |
|---|---:|
| `sender_tx_count_this_step` | 141 |
| `off_hours_surprisal` | 66 |
| `sender_distinct_recipients_6` | 13 |
| `log_amount` | 6 |
| `sender_tx_count_1` | 6 |
| `sender_amount_sum_1` | 3 |
| `sender_amount_sum_24` | 2 |
| `new_recipient_flag` | 1 |
| `amount` | 0 |
| `type_CASH_IN` | 0 |
| `type_CASH_OUT` | 0 |
| `type_DEBIT` | 0 |
| `type_PAYMENT` | 0 |
| `type_TRANSFER` | 0 |
| `hour_of_day` | 0 |
| `day_of_week` | 0 |
| `sender_prior_count` | 0 |
| `has_history` | 0 |
| `sender_distinct_recipients_1` | 0 |
| `sender_tx_count_6` | 0 |
| `sender_amount_sum_6` | 0 |
| `sender_tx_count_24` | 0 |
| `sender_distinct_recipients_24` | 0 |
| `sender_tx_count_168` | 0 |
| `sender_amount_sum_168` | 0 |
| `sender_distinct_recipients_168` | 0 |
| `sender_steps_since_last_tx` | 0 |
| `amount_to_prior_median` | 0 |
| `rare_type_flag` | 0 |
| `recipient_in_degree_24h` | 0 |
| `recipient_in_degree_total` | 0 |
| `recipient_in_degree_this_step` | 0 |
| `recipient_distinct_senders_total` | 0 |
| `recipient_age_steps` | 0 |
| `recipient_burst_ratio` | 0 |

### Layer link to recorded ablation increments

| Layer | Features retained | SHAP share | Recorded ablation row | Ablation features | Ablation PR-AUC | Ablation ROC-AUC | Delta PR vs full | Delta ROC vs full |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| M1 transaction | 9 | 0.209147 | M1 | 9 | 0.0064 | 0.6062 | -0.3439 | -0.2946 |
| M2 velocity | 16 | 0.571037 | M1+M2 | 25 | 0.2416 | 0.8141 | -0.1087 | -0.0867 |
| M3 behaviour | 4 | 0.159603 | M1+M2+M3 | 29 | 0.3487 | 0.9016 | -0.0016 | +0.0008 |
| M4 graph | 6 | 0.060213 | M1+M2+M3+M4 | 35 | 0.3503 | 0.9008 | +0.0000 | +0.0000 |

Full-model reference row: M1+M2+M3+M4 (35 features) PR-AUC 0.3503, ROC-AUC 0.9008, delta PR +0.0000, delta ROC +0.0000.

Descriptive comparison only; not causal, and no significance test was run.

### Illustrative reason-code examples (no row identifiers)

Example 1 (status: `POSITIVE_CONTRIBUTORS`):
- `sender_tx_count_this_step` (contribution +1.939763): Number of earlier transactions by this sender in the same step. Observed value: 2; typical value (sample median): 0.
- `off_hours_surprisal` (contribution +1.700907): Negative natural log of the ratio of earlier sender transactions at this hour of day plus one to sender prior transaction count plus 24; empty when there is too little sender history. Observed value: 4.05468; typical value (sample median): 2.40694.
- `new_recipient_flag` (contribution +1.153314): One when the sender has never sent to this recipient before, otherwise zero. Observed value: 1; typical value (sample median): 0.

Example 2 (status: `POSITIVE_CONTRIBUTORS`):
- `sender_tx_count_this_step` (contribution +3.003229): Number of earlier transactions by this sender in the same step. Observed value: 3; typical value (sample median): 0.
- `sender_distinct_recipients_6` (contribution +1.644233): Number of distinct recipients this sender sent to in the last 6 steps. Observed value: 6; typical value (sample median): 2.
- `off_hours_surprisal` (contribution +1.283171): Negative natural log of the ratio of earlier sender transactions at this hour of day plus one to sender prior transaction count plus 24; empty when there is too little sender history. Observed value: 3.69954; typical value (sample median): 2.40694.

