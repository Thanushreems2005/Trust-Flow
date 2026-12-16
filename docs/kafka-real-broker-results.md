# Kafka real-broker results (Round K4c)

Purpose: Record the K4c real-Kafka end-to-end score-equivalence run against the frozen batch artifacts and the K4c scope limit.
Inputs: Frozen models/features, K3 `FrozenModelAdapter`/frozen tables, K2 `StreamingScorer`, K4a/K4b Kafka clients/helpers, and the local single-node KRaft broker.
Outputs: Exact transport results, score/flag/sequence counts, timing, SHA-256 checks, and explicit limits; no model, data, label, or feature artifact was changed.
How to run: `.venv\Scripts\python.exe -m src.streaming.step02_verify_kafka_equivalence`
Used by: the K4c gate report, reviewers, and later streaming demo rounds K5-K6.

## 1 Environment and gate evidence

- Broker image: `apache/kafka:4.4.0` in Docker container `trustflow-kafka` (single-node KRaft, left running).
- Python client: `kafka-python` version `3.0.13` in `.venv`.
- K4c transport tests: `tests/test_kafka_transport.py`; red run `1` pass / `6` failures while the script helper was missing, green run `7/7` pass.
- Full offline suite after implementation: `Ran 179 tests`, `OK (skipped=12)`; the skipped tests are the `TRUSTFLOW_KAFKA=1` K4a/K4b real-broker gates.
- Real run command: `.venv\Scripts\python.exe -m src.streaming.step02_verify_kafka_equivalence`
- Topics used unique `k4c` names with one partition per topic; all run topics were deleted at completion. The container was left running.

## 2 Real-broker replay results

| Model | Dataset | Raw events produced | Raw events consumed | Events scored / rows compared | Steps covered | Last step | Elapsed (s) |
|---|---|---:|---:|---:|---|---:|---:|
| B | `synthetic_ato` | 88,701 | 88,701 | 88,701 | 1-200 | 200 | 873.50 |
| A | `paysim` | 300,000 | 300,000 | 130,306 | 1-15 | 15 | 1,759.61 |

- Total model elapsed time: `2,633.12` seconds (`43.89` minutes), below the 60-minute projection stop limit.
- Model B processed and scored every event from steps 1-200.
- Model A processed the first `300,000` raw PaySim events so the engine saw every event, while only the `130,306` emitted rows (imported `MODEL_A_EMITTED_TYPES`) were scored and compared.
- Model A steps covered `1-15` for the first `300,000` raw events; this is the recorded K4c prefix scope, not a full step 1-200 real-broker replay. K3 already verified full steps 1-200 on the fake broker; see `docs/kafka-streaming-spec.md` section 8.

## 3 Score, flag, and sequence checks

| Model | Score max abs diff | Score mismatches | Flag mismatches | Missing sequences | Duplicate sequences | Unexpected sequences | Skips | Late events | State advances |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | `4.440892098500626e-16` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 88,701 |
| A | `0.0` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 300,000 |

- Tolerance was fixed at `1e-9`; no tolerance, flag, schema, ordering, or frequency rule was relaxed.
- Both models used the frozen threshold values: Model B `0.9896317955829664`, Model A `0.9763670563697815`.
- Every published score record had exactly the six-field K1 score schema and no label, balance, or audit field; each expected row was compared in sequence order.
- The run used real Kafka with asynchronous score publication flushed before batched manual offset commits; no exact order or duplicate was lost in this run.

## 4 SHA-256 before and after

| Artifact | Before | After | Match |
|---|---|---|---:|
| `models/model_a/final_xgboost.joblib` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | yes |
| `models/model_b/final_logistic.joblib` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | yes |

## 5 Limits

- Single-node Docker broker only; no production or cluster claim.
- One partition per event topic; no parallelism, scale-out, or throughput claim.
- Producers use `acks=all`; consumers use manual commits after score publication; delivery is at-least-once, with no exactly-once claim.
- The Model A real-broker check covers only the first `300,000` raw events (steps 1-15, emitted rows only); full step 1-200 Model A equivalence remains the K3 fake-broker result.
- The K4b crash/restart test is a clean stop and replay test, not a kill-failover or exactly-once test.
- No model retraining, threshold change, feature-table rewrite, label read, or test-score `.npz` read was performed; both model SHA-256 hashes match before and after.
