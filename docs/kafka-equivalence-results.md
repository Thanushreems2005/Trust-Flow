# Kafka streaming equivalence results (Round K3)

Purpose: Record the K3 fake-broker replay comparing streamed features, scores, and flags with the frozen batch artifacts for steps 1-200.
Inputs: Frozen Model A/B feature tables and estimators, K2 CSV reader/producer/fake broker/scorer, and `src/streaming/step01_verify_equivalence.py`.
Outputs: Exact equivalence results, timings, SHA-256 checks, and explicit K3 limits; no model, data, or label artifact is changed.
How to run: `.venv\Scripts\python.exe -m src.streaming.step01_verify_equivalence --max-step 200`
Used by: the K3 gate report, reviewers, and later Kafka demo rounds K4-K6.

## 1 Gate and coverage

- K3 test commit `795fdb5`: red run had 4 missing-module errors and 1 fake-broker header failure; green run passed 5/5 new tests.
- K3 feature commit `a371692`: full repository suite passed 153/153 tests.
- Equivalence run command: `.venv\Scripts\python.exe -m src.streaming.step01_verify_equivalence --max-step 200`
- Replay coverage: all events from step 1 through step 200 for Model B first, then Model A; no lower coverage override was used.
- Tolerance: `1e-9`; any feature, score, NaN-position, flag, or row-count mismatch would stop the run.
- Model B events processed: `88,701`; rows compared: `88,701`; every row is emitted for Model B.
- Model A events processed: `2,382,182`; rows compared: `1,045,328`; Model A compares emitted `TRANSFER`/`CASH_OUT` rows only while the engine processes all rows.
- Result: all feature, score, NaN, and flag checks passed for both models.

## 2 Feature maximum absolute differences

Every compared feature has a maximum absolute difference of `0.0` on both models.

### Model B (35 features)

| Feature | Max abs diff |
|---|---:|
| amount | 0.0 |
| log_amount | 0.0 |
| type_CASH_IN | 0.0 |
| type_CASH_OUT | 0.0 |
| type_DEBIT | 0.0 |
| type_PAYMENT | 0.0 |
| type_TRANSFER | 0.0 |
| hour_of_day | 0.0 |
| day_of_week | 0.0 |
| sender_prior_count | 0.0 |
| has_history | 0.0 |
| sender_tx_count_1 | 0.0 |
| sender_amount_sum_1 | 0.0 |
| sender_distinct_recipients_1 | 0.0 |
| sender_tx_count_6 | 0.0 |
| sender_amount_sum_6 | 0.0 |
| sender_distinct_recipients_6 | 0.0 |
| sender_tx_count_24 | 0.0 |
| sender_amount_sum_24 | 0.0 |
| sender_distinct_recipients_24 | 0.0 |
| sender_tx_count_168 | 0.0 |
| sender_amount_sum_168 | 0.0 |
| sender_distinct_recipients_168 | 0.0 |
| sender_tx_count_this_step | 0.0 |
| sender_steps_since_last_tx | 0.0 |
| amount_to_prior_median | 0.0 |
| new_recipient_flag | 0.0 |
| rare_type_flag | 0.0 |
| off_hours_surprisal | 0.0 |
| recipient_in_degree_24h | 0.0 |
| recipient_in_degree_total | 0.0 |
| recipient_in_degree_this_step | 0.0 |
| recipient_distinct_senders_total | 0.0 |
| recipient_age_steps | 0.0 |
| recipient_burst_ratio | 0.0 |

### Model A (27 features)

| Feature | Max abs diff |
|---|---:|
| amount | 0.0 |
| log_amount | 0.0 |
| type_CASH_OUT | 0.0 |
| type_TRANSFER | 0.0 |
| hour_of_day | 0.0 |
| day_of_week | 0.0 |
| sender_prior_count | 0.0 |
| sender_tx_count_1 | 0.0 |
| sender_amount_sum_1 | 0.0 |
| sender_distinct_recipients_1 | 0.0 |
| sender_tx_count_6 | 0.0 |
| sender_amount_sum_6 | 0.0 |
| sender_distinct_recipients_6 | 0.0 |
| sender_tx_count_24 | 0.0 |
| sender_amount_sum_24 | 0.0 |
| sender_distinct_recipients_24 | 0.0 |
| sender_tx_count_168 | 0.0 |
| sender_amount_sum_168 | 0.0 |
| sender_distinct_recipients_168 | 0.0 |
| sender_tx_count_this_step | 0.0 |
| sender_steps_since_last_tx | 0.0 |
| recipient_in_degree_24h | 0.0 |
| recipient_in_degree_total | 0.0 |
| recipient_in_degree_this_step | 0.0 |
| recipient_distinct_senders_total | 0.0 |
| recipient_age_steps | 0.0 |
| recipient_burst_ratio | 0.0 |

## 3 Score, NaN, and flag checks

| Model | NaN mismatches | Main score max abs diff | Flag mismatches | Per-event emitted | Per-event score max abs diff | Per-event flag mismatches |
|---|---:|---:|---:|---:|---:|---:|
| B | 0 | 0.0 | 0 | 20,000 | 4.440892098500626e-16 | 0 |
| A | 0 | 0.0 | 0 | 20,000 | 0.0 | 0 |

- The per-event path used the real frozen `score_fn` (`FrozenModelAdapter.score_row`) and compared published scores/flags against frozen batch rows scored with the same adapter.
- Model B per-event path processed `20,000` raw events to emit `20,000` scores.
- Model A per-event path processed `54,000` raw events to emit `20,000` scores; the checkpoint was taken after the first `20,000` emitted events.

## 4 Timing and throughput

Timings are informational only and are not a throughput claim.

| Model | Main events processed | Main elapsed (s) | Main events/s | Per-event emitted | Per-event elapsed (s) | Per-event emitted/s |
|---|---:|---:|---:|---:|---:|---:|
| B | 88,701 | 8.371 | 10,595.8 | 20,000 | 40.759 | 490.7 |
| A | 2,382,182 | 675.481 | 3,526.6 | 20,000 | 108.340 | 184.6 |

The main pass processed raw events in bounded 50,000-event broker chunks so the fake broker logs did not retain the entire replay in memory. A 200,000-event state-memory sample measured 323.0 MB of process growth and projected about 3.85 GB for the full PaySim 1-200 state, below the 15.69 GB visible machine memory; the run completed without a memory stop.

## 5 SHA-256 before and after

| Artifact | Before | After | Match |
|---|---|---|---:|
| `models/model_a/final_xgboost.joblib` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | yes |
| `models/model_b/final_logistic.joblib` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | yes |

## 6 Limits and scope

- The replay uses the K2 in-memory `FakeBroker`, not a real Kafka client or broker.
- Coverage is steps 1-200 only; the per-event real-score check covers the first 20,000 emitted events per model.
- The stream uses the default unpruned `StateEngine()` path. Model A's frozen tables were originally built with offline `--prune-state` (`status.json`: `prune_state=true`); the exact 0.0 feature differences confirm the same feature code path despite offline pruning not being available to a stream.
- No test-window labels, label columns, test-score `.npz` files, or label-joining loaders were read; estimators were loaded directly with `joblib.load`.
- No retraining, threshold change, feature-table rewrite, install, or push was performed; both model SHA-256 hashes match before and after.
