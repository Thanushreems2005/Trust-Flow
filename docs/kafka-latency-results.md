# Kafka latency and restart results (Round K5)

Purpose: Record the K5 synchronous real-Kafka per-stage latency, Model B restart rebuild, and process-memory measurements.
Inputs: Frozen Model B artifacts, the synthetic_ato raw stream, the K4a synchronous `KafkaBroker`, and the local single-node KRaft broker.
Outputs: Stage percentiles/shares, rebuild and suppression counts, memory readings, explicit limits, and unimplemented improvement ideas; no model or feature artifact was changed.
How to run: `.venv\Scripts\python.exe -m src.streaming.step03_measure_latency`
Used by: the K5 gate report, reviewers, and later streaming demo rounds K6.

## 1 Gate evidence

- G0 real-broker tests: `Ran 19 tests`, `OK` (`tests.test_kafka_adapter` and `tests.test_kafka_integration` with `TRUSTFLOW_KAFKA=1`).
- K5 broker-free tests: red run `7` failures while the helper module was missing; green run `7/7` pass.
- Full offline suite after implementation: `Ran 186 tests`, `OK (skipped=12)`; the skipped tests are the `TRUSTFLOW_KAFKA=1` real-broker gates.
- Real run used unique `k5` topics, one partition per topic, and deleted all k5 topics at the end.
- The measured design is the current synchronous `KafkaBroker` path; no batching, async commit, or other optimization was implemented.

## 2 Per-event stage latency (first 5,000 Model B events)

All values are milliseconds. The stage samples are per event; shares use the summed end-to-end time.

| Stage | p50 | p95 | p99 | max | Sum (s) | Share of end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| produce-ack | 4.386 | 7.238 | 9.516 | 37.412 | 22.344 | 14.26% |
| poll | 5.128 | 8.427 | 10.863 | 182.550 | 26.499 | 16.91% |
| engine.process_event | 0.087 | 0.166 | 0.405 | 3.192 | 0.503 | 0.32% |
| model score | 5.823 | 12.226 | 20.017 | 44.256 | 32.656 | 20.84% |
| score publish | 4.738 | 7.253 | 9.450 | 19.796 | 23.763 | 15.16% |
| offset commit | 4.695 | 7.536 | 9.419 | 27.790 | 23.874 | 15.23% |
| end-to-end send-to-score-visible | 31.504 | 46.152 | 59.573 | 421.665 | 156.734 | 100.00% |

- End-to-end is the elapsed time from the event send start until a separate score reader sees that score.
- The six additive stages account for about `82.7%` of the summed end-to-end time; the remainder is scheduling, score-reader polling, and gaps between timed calls.
- The synchronous network stages and the per-row frozen model score dominate this laptop measurement; the engine itself is a small fraction.
- Percentiles use linear interpolation over the sorted per-event samples. These are operational measurements, not a service-level claim.

## 3 Restart rebuild

- Replayed all `88,701` Model B events through a fresh `StreamingScorer` and a fresh in-memory engine.
- Read the last-scored marker from the real scores topic: `5000`.
- Suppressed scores: `5,000`; published scores during the rebuild: `83,701`; final scores topic count: `88,701`; no duplicate, missing, or unexpected sequence was found.
- Restart replay including scoring 83,701 new events; pure state rebuild not timed separately: `1,363.299` seconds (`22.72` minutes).
- K3's Model B main engine/feature pass was `8.371` seconds in `docs/kafka-equivalence-results.md`; the K5 rebuild is much slower because it includes real broker polling, frozen model scoring, score publication, and offset commits.
- Process working-set before rebuild: `171,819,008` bytes (`163.86` MiB); after rebuild: `102,248,448` bytes (`97.51` MiB); observed delta: `-69,570,560` bytes (`-66.35` MiB). This single-process reading is noisy and is not an optimization claim.

## 4 SHA-256 before and after

| Artifact | Before | After | Match |
|---|---|---|---:|
| `models/model_a/final_xgboost.joblib` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | `CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09` | yes |
| `models/model_b/final_logistic.joblib` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | `617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2` | yes |

## 5 Limits

- One laptop running Docker Desktop with one local broker; informational only.
- No SLA, no latency guarantee, and no throughput claim.
- One partition per topic and the current synchronous client design only.
- The per-event sample covers the first `5,000` Model B events, not every event in the stream.
- The restart test is a clean process-level rebuild, not a kill-failover or exactly-once test.
- No label, balance, or audit field is present in any event or score; no model, data, or feature-table write was performed.

## 6 What to improve (future work, unimplemented)

- Batch event and score publication to reduce per-record broker round trips.
- Use asynchronous or batched offset commits, while flushing score publication before committing to preserve at-least-once behavior.
