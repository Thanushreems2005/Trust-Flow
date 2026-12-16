# Kafka streaming spec (Round K1)

Purpose: Freeze the demo streaming contract for PaySim/Model A and synthetic_ato/Model B without changing the feature engine or the frozen models.
Inputs: The verified state engine, the frozen feature tables, the frozen model artifacts, and the two raw event CSVs.
Outputs: A decision-complete Kafka demo specification for K2-K6; no runnable code, data, model, or metric artifact.
How to run: Read this document with `docs/feature-spec.md`, `docs/ieee-cis-results.md`, and the K2-K6 implementation commands.
Used by: K2-K6 implementers, reviewers, and the final streaming demo report.

## 1 Purpose and non-goals

Kafka transports events and scores in the demo. It does not detect fraud, does not
replace the batch feature engine, and does not retrain or alter either model.

Non-goals:

- No model change, threshold change, feature change, or retraining.
- No fraud-metric claims, no PR-AUC/ROC-AUC claims, and no comparison with the
  frozen batch metrics.
- No test-window labels, no test-score `.npz` files, and no label columns in any
  event or score.
- No exactly-once claim, no production claim, and no scaling claim.
- No change to `data/` or `models/` contents.

The K1 deliverable is this document only.

## 2 Event contract

### 2.1 Payload and metadata

The engine event is exactly the six fields accepted by `StateEngine`:

| Field | Type | Feature use | Engine evidence |
|---|---|---|---|
| `step` | integer | M1 `hour_of_day`, `day_of_week`; all sender/recipient windows; recipient age | `step % HOURS_PER_DAY` and `(step // STEPS_PER_DAY) % DAYS_PER_WEEK` at `src/feature_engineering/step01_state_engine.py:736-738` |
| `event_sequence` | integer | Event order and `event_id`; engine order guard | `int(event["event_sequence"])` at `:622`; order guard at `:718-724` |
| `nameOrig` | string or integer | Sender key for M2/M3 state; `new_recipient_flag` history | `name_orig = _normalise_account_id(event["nameOrig"])` at `:624`; sender state at `:579-580` |
| `nameDest` | string or integer | Recipient key for M4; `new_recipient_flag` | `name_dest = _normalise_account_id(event["nameDest"])` at `:626`; recipient state at `:581-582` |
| `type` | string | M1 type one-hot; M3 `rare_type_flag`; Model A emission filter | one-hot loop at `:744-746`; rare-type share at `:812-817` |
| `amount` | float | M1 `amount`, `log_amount`; M2 amount sums; M3 prior-median ratio | `features = {"amount": amount}` at `:740`; window sums at `:771-776`; ratio at `:794-802` |

D1 is fixed: `event_id := event_sequence`. The Kafka partition, offset, and
timestamp are message metadata, not payload fields. The payload has no
`event_id`, no label, no balance, and no audit column.

The engine accepts only:

```python
ALLOWED_EVENT_KEYS = frozenset(
    {"step", "event_sequence", "nameOrig", "nameDest", "type", "amount"}
)
```

`src/feature_engineering/step01_state_engine.py:34-36`.

The engine rejects label/audit keys and balance keys:

```python
FORBIDDEN_EVENT_KEYS = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "isATO",
        "ato_scenario",
        "account_compromised",
        "dataset_source",
        "window",
        "recipient_kind",
        "ato_signals",
    }
)
FORBIDDEN_BALANCE_KEYS = frozenset(
    {"oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}
)
```

`src/feature_engineering/step01_state_engine.py:39-56`. Any extra key is rejected
by `_read_event` at `:594-618`.

### 2.2 Dataset order evidence

Only `step` and `event_sequence` were read, in chunks. No label or balance column
was loaded.

| Dataset | Raw rows | Raw `event_sequence`? | Unique `event_sequence` | Non-decreasing `step` | Non-decreasing `event_sequence` |
|---|---:|---|---:|---|---|
| PaySim | 6,362,620 | no; derived as 0-based raw row index | 6,362,620 derived keys | yes | yes by construction |
| synthetic_ato | 675,816 | yes | 675,816 | yes | yes |

PaySim batch derives the key at `src/feature_engineering/step02_build_feature_tables.py:492-495`:

```python
# Derive Model A event_sequence from the 0-based raw row number.
event_sequence = row_offset + index
```

synthetic_ato supplies its key at `:497-499`:

```python
# Use the event_sequence supplied by synthetic_ato.
event_sequence = int(sequence_values[index])
```

The producer must materialise the derived PaySim key in the same way. K2 must
assert uniqueness before publishing.

### 2.3 M1-M4 feature ownership

| Layer | Ownership | Features |
|---|---|---|
| M1 | Per event | `amount`, `log_amount`, `type_{CASH_IN,CASH_OUT,DEBIT,PAYMENT,TRANSFER}`, `hour_of_day`, `day_of_week` |
| M2 | Per sender (`nameOrig`) | `sender_prior_count`, `has_history`, `sender_tx_count_{1,6,24,168}`, `sender_amount_sum_{1,6,24,168}`, `sender_distinct_recipients_{1,6,24,168}`, `sender_tx_count_this_step`, `sender_steps_since_last_tx` |
| M3 | Per sender (`nameOrig`) | `amount_to_prior_median`, `new_recipient_flag` (also reads `nameDest`), `rare_type_flag`, `off_hours_surprisal` |
| M4 | Per recipient (`nameDest`) | `recipient_in_degree_24h`, `recipient_in_degree_total`, `recipient_in_degree_this_step`, `recipient_distinct_senders_total`, `recipient_age_steps`, `recipient_burst_ratio` |

These names and formulas come from `_build_feature_specs` at
`src/feature_engineering/step01_state_engine.py:328-529`.

### 2.4 Frozen feature tables

| Dataset | Frozen tables | Label columns |
|---|---|---|
| Model A | `data/features/model_a/m1_transaction.csv`, `m2_velocity.csv`, `m3_behaviour.csv`, `m4_graph.csv`, `manifest.csv` | none |
| Model B | `data/features/model_b/m1_transaction.csv`, `m2_velocity.csv`, `m3_behaviour.csv`, `m4_graph.csv`, `manifest.csv` | none |

Header-only checks found 10/17/5/7 columns in the four layer files for each
dataset and no label/audit column. The raw labels are joined only by the model
loader, never by the stream:

- `load_model_a(...)` at `src/models/step01_load_training_tables.py:187`.
- `load_model_b(...)` at `:235`.

### 2.5 Frozen model artifacts and feature order

| Model | Scored artifact | Loader | Feature order |
|---|---|---|---|
| Model A | `models/model_a/final_xgboost.joblib` | `joblib.load`; feature contract from `load_model_a` | `models/model_a/dev_selection.json` field `features` (27 kept) and `manifest_features` (35) |
| Model B | `models/model_b/final_logistic.joblib` | `joblib.load`; feature contract from `load_model_b` | `models/model_b/dev_selection.json` field `features` (35) |

The frozen manifests `data/features/model_a/manifest.csv` and
`data/features/model_b/manifest.csv` are the ordered feature source. The saved
estimators also record `feature_names_in_` with 27 and 35 names respectively.

## 3 Topics, keys and partitions

| Topic | Key | Partitions | Producer | Consumer group | Purpose |
|---|---|---|---:|---|---|
| `paysim-events` | `nameOrig` | 1 | Ordered PaySim producer | `paysim-scorer` | All PaySim transaction types; one engine; Model A XGBoost |
| `ato-events` | `nameOrig` | 1 | Ordered synthetic_ato producer | `ato-scorer` | All synthetic_ato transaction types; one engine; Model B logistic |
| `scores` | `model` | 1 | Both scorers | Score reader | Published scores; one record per `(model, event_sequence)` |
| `late-events` | `event_sequence` | 1 | Both scorers | Quarantine reader | Rejected order events with a reason |

Keys are routing metadata. Ordering is guaranteed per key only. The demo uses
one partition for each event topic so the single consumer also sees the global
order required by the engine. This is a demo choice, not a Kafka global-order
claim.

Recommendation: use the **one full-stream consumer** design, not a
`transactions-by-recipient` repartition.

| Option | Sender state | Recipient state | Global order | Extra complexity | Verdict |
|---|---|---|---|---|---|
| Repartition by recipient | incomplete: sender events are spread across partitions | complete | no | extra topic, second engine/join, duplicate state machines | reject for K2-K3 |
| One full stream, 1 partition | complete | complete | yes, by single partition | one consumer, no parallelism | use for the demo |

Model A needs both sender state (`nameOrig`) and recipient state (`nameDest`).
A recipient repartition cannot supply the sender side, and a sender-keyed
repartition cannot supply the recipient side. The single full-stream consumer
is the only topology here that preserves both maps and the engine's global
`(step, event_sequence)` guard.

Partition count: **1 per event topic**. Reason: `process_event` rejects any
backwards `(step, event_sequence)` move at `:718-724`, and the demo must
reproduce batch features for both state keys. More partitions would require a
separate global ordering stage and cannot be claimed as equivalent without that
stage.

Future work (not K2-K6): separate sender-state and recipient-state stages with
an explicit ordering/join contract. This document makes no scaling claim for
that design.

## 4 Consumers and state

- One consumer group per event topic: `paysim-scorer` and `ato-scorer`.
- Each group runs exactly one consumer, one `StateEngine`, and one frozen model.
- State lives in memory in the engine's `_senders` (`nameOrig`) and `_recipients`
  (`nameDest`) dictionaries. “Per-key state” is the sender/recipient state
  object, not a Kafka partition-local cache.
- The engine validates and reads the six fields at `:713-717`, rejects order
  regressions at `:718-724`, prepares sender/recipient windows at `:728-734`,
  computes features from prior state starting at `:740`, records sender state at
  `:865`, records recipient state at `:867`, and returns features at `:873`.
- Features are from state **before** this event's `record` call. The T1 guard is
  `tests/test_features_engine.py:176-204`:
  `test_t1_append_future_does_not_change_earlier_rows` computes a split run and a
  full run, then compares every earlier-row feature dict with
  `_assert_feature_dicts_equal(...)` at `:194-204`.
- State advances exactly once per event by `process_event`. Scoring is a pure
  function of the returned feature dict. K2-K3 do not change the engine and never
  call private `_SenderState.record` or `_RecipientState.record`.
- Cold start is identical to batch: prior sender count `< 5` is cold;
  `has_history` is `1` when `sender.prior_count >= COLD_START_PRIOR_COUNT`.
  Source: `src/feature_engineering/config.py:23` and engine `:753-754`,
  `:787-788`.
- The stream carries all transaction types. The Model A consumer imports
  `MODEL_A_EMITTED_TYPES` from `src/feature_engineering/config.py:47` and scores
  only those rows; it must not copy the tuple. Model B emits and scores all rows.
  Batch applies the same rule at `step02_build_feature_tables.py:504`.

## 5 Delivery and restart

Delivery is at-least-once. The producer may resend; the consumer must not update
state twice for the same event.

Duplicate/replay rule:

- The wrapper keeps an in-memory `last_processed` sequence for the current run.
- Any `event_sequence <= last_processed` is skipped and counted as a skip. It
  does not call `process_event`, so state does not change.
- The skip counter is reset when a restart rebuild begins. It is not the
  durable score-suppression marker.

Publish and commit order:

- Score only after `process_event` returns.
- Publish the score to `scores`.
- Commit the input offset only after the score is published. A publish failure is
  fatal to the process; do not commit and do not continue.
- A duplicate after a published score is skipped and the offset may be committed
  after the skip.

Restart:

- State is in memory and has no snapshot. On restart, replay `paysim-events` or
  `ato-events` from the beginning to rebuild both state maps.
- Read `scores` to find the last published `event_sequence` per model. Rebuild
  the state by replaying every event; suppress publishing any score with
  `event_sequence <= last_scored` for that model.
- The demo limits are explicit: rebuild cost grows with the topic, there are no
  snapshots, and there is no exactly-once claim.
- The committed offset is an operational marker, not the state-rebuild source.
  The `scores` topic is the score-suppression source.

## 6 Late and out-of-order events

The engine raises this error before state mutation:

```python
"out-of-order input: (step, event_sequence) must be non-decreasing; "
f"got {(step, event_sequence)} after {self._last_key}"
```

`src/feature_engineering/step01_state_engine.py:721-724`. The check is before
`self._last_key = ...` at `:726` and before both `record` calls, so a rejected
event cannot change state.

Policy:

- Catch the engine's order `ValueError` for an event with
  `event_sequence > last_processed`.
- Publish the event to `late-events` with a `reason` and the original six-field
  event plus dataset/model provenance.
- Increment a late-event counter. Never call `record`, never mutate state, and
  never publish a score for that event.
- A lower-sequence unique event is treated as a replay under D5 and counted as a
  skip; it is not sent to `late-events`. This is a deliberate demo limit.
- Nothing is silently dropped: skipped events are counted, late events are
  counted and quarantined.

## 7 Outputs

Topic `scores` record:

| Field | Type | Meaning |
|---|---|---|
| `event_sequence` | integer | Event key; equal to `event_id` |
| `model` | string | `model_a_xgboost` or `model_b_logistic` |
| `score` | float | Frozen-model continuous score |
| `flag` | boolean | `score >= frozen threshold`; threshold is read from the frozen artifact, not invented |
| `event_timestamp` | integer or ISO-8601 | Kafka message timestamp at consumption |
| `scored_at` | ISO-8601 UTC | Score emission time |

No label, balance, `isFraud`, `isATO`, or audit field is present. `scores` is one
topic with one partition; `(model, event_sequence)` is the idempotency key.
`late-events` carries dataset/model provenance, `event_sequence`, `reason`, and
the original six-field event; it carries no label or balance.

Frozen flag-threshold source, read-only:

| Scored model | Source file | Key | Value |
|---|---|---|---|
| Model A XGBoost | `models/model_a/dev_selection.json` | `xgboost.threshold` | `0.9763670563697815` |
| Model B logistic | `models/model_b/dev_selection.json` | `logistic.threshold` | `0.9896317955829664` |

The final artefacts mirror the same values at
`models/model_a/final_results.json` key `estimators.xgboost.threshold` and
`models/model_b/final_results.json` key `estimators.logistic.threshold`.
K2 receives the threshold as an argument; it does not load a model or these
files.

## 8 Equivalence

Replay **all events from step 1 through at least step 200** for each dataset.
This exercises the 168-step windows and their expiry. If that is too slow, lower
coverage only with a recorded reason and never below step 170.

K4c real-broker scope decision (recorded): the real-Kafka transport check keeps
Model B at all events from step 1 through step 200 (`88,701` rows) and limits
Model A to the first `300,000` raw PaySim events (steps 1-15; `130,306` emitted
rows compared, with the engine processing all `300,000` raw events). K3 already
proved full Model A step 1-200 feature, score, and flag equivalence on the fake
broker; the K4c Model A prefix is a real-transport check only. No tolerance,
flag, or scoring rule was changed. Results are recorded in
`docs/kafka-real-broker-results.md`.

Measured first with a chunked read of the `step` column only:

- PaySim steps 1-200: **2,382,182 rows** (step 1 = 2,708; step 200 = 8).
- synthetic_ato steps 1-200: **88,701 rows** (step 1 = 447; step 200 = 422).

Exact counts by step, in order:

```text
PaySim
1-10: 2708, 1014, 552, 565, 665, 1660, 6837, 21097, 37628, 35991
11-20: 37241, 36153, 37515, 41485, 44609, 42471, 43361, 49579, 51352, 40625
21-30: 19152, 12635, 6144, 3216, 1598, 440, 41, 4, 4, 8
31-40: 12, 12, 23616, 30904, 29157, 39774, 34000, 31453, 23391, 34270
41-50: 36348, 41304, 45060, 38523, 18500, 12445, 8681, 5693, 764, 6
51-60: 14, 8, 10, 4, 12, 18, 6, 20, 20, 12
61-70: 14, 8, 8, 18, 20, 24, 6, 18, 20, 6
71-80: 20, 14, 8, 22, 8, 4, 10, 10, 10, 10
81-90: 10, 10, 12, 16, 14, 18, 6, 8, 6, 16
91-100: 8, 10, 4444, 10372, 6858, 6350, 685, 14, 8, 6
101-110: 12, 12, 8, 14, 18, 18, 10, 8, 12, 10
111-120: 10, 2, 6, 4, 10, 14, 12, 12, 5740, 3144
121-130: 1074, 414, 52, 4, 10, 6, 14, 8, 21986, 32890
131-140: 36375, 35936, 35147, 32391, 27556, 30340, 32559, 31422, 46054, 37012
141-150: 16434, 12189, 7609, 3523, 1117, 522, 84, 12, 22, 14
151-160: 18, 6, 19475, 29241, 29927, 27603, 29764, 27839, 27561, 27765
161-170: 33049, 40622, 46352, 39102, 16542, 12176, 7946, 3824, 1464, 529
171-180: 14, 10, 14, 10, 8, 10, 17336, 28204, 30534, 31481
181-190: 31749, 31900, 31199, 32175, 37323, 43747, 49083, 39079, 17674, 12669
191-200: 9111, 4314, 1511, 671, 141, 8, 4, 12, 10, 8
```

```text
synthetic_ato
1-10: 447, 423, 445, 451, 467, 423, 424, 408, 462, 445
11-20: 444, 447, 428, 419, 427, 458, 439, 441, 473, 478
21-30: 419, 471, 415, 440, 410, 437, 439, 426, 417, 410
31-40: 454, 420, 435, 427, 436, 471, 444, 436, 437, 417
41-50: 405, 438, 463, 438, 432, 446, 435, 417, 439, 407
51-60: 435, 418, 438, 458, 457, 432, 449, 423, 431, 453
61-70: 426, 432, 461, 450, 479, 480, 476, 469, 437, 493
71-80: 446, 467, 449, 420, 446, 449, 462, 438, 447, 458
81-90: 461, 434, 441, 405, 451, 473, 431, 440, 437, 440
91-100: 470, 453, 443, 424, 432, 452, 453, 464, 419, 436
101-110: 471, 458, 451, 441, 427, 441, 443, 443, 467, 440
111-120: 424, 483, 421, 477, 444, 449, 489, 451, 426, 443
121-130: 432, 398, 430, 474, 470, 429, 428, 431, 446, 414
131-140: 482, 443, 408, 454, 456, 446, 466, 451, 460, 436
141-150: 416, 437, 447, 450, 427, 448, 441, 464, 424, 450
151-160: 472, 448, 448, 476, 441, 444, 475, 466, 448, 478
161-170: 458, 455, 470, 399, 447, 443, 442, 438, 449, 428
171-180: 450, 461, 437, 462, 400, 447, 455, 403, 452, 430
181-190: 459, 448, 419, 435, 437, 478, 445, 441, 470, 451
191-200: 447, 451, 470, 437, 454, 432, 447, 388, 433, 422
```

Verification:

- Replay every event whose step is in 1-200, in order, through one engine.
- For Model A, compare only rows whose type is in the imported
  `MODEL_A_EMITTED_TYPES`; the engine must still process every event to keep
  state equivalent. For Model B, compare every row.
- Compare stream features with the frozen batch feature tables on FEATURE columns
  only. Do not load label, audit, or key columns for comparison.
- Tolerance: absolute difference `<= 1e-9`, and no NaN mismatches.
- Run the same frozen models on both feature sets: Model A XGBoost and Model B
  logistic. Compare scores to `<= 1e-9`.
- The test-score `.npz` files and test labels are NOT used. No metric is computed
  from the stream replay.
- If any feature or score differs beyond tolerance, K3 fails; do not relax the
  tolerance or filter mismatching rows.

## 9 Broker and client

K2-K3 use an in-memory fake broker with the same producer/consumer interface as
the later Kafka path. It imports no Kafka client.

K4 uses single-node Kafka in KRaft mode via Docker. Java is not needed for the
Kafka container. Use the official Apache Kafka image `apache/kafka`; choose and
verify the exact tag in K4, not from memory. D9 requires a single-node KRaft
broker.

Client decision (D7): K4 picks a pure-Python client or runs the client inside
Docker. The pure-Python candidate is `kafka-python`; the Docker-side candidate
is `confluent-kafka`. `kafka-python` is not installed now. The system Python
imports `confluent_kafka`, but its `cimpl` DLL is blocked by an Application
Control policy; the project `.venv` does not contain `confluent_kafka` at all.
Recommended: use `kafka-python` in `.venv` only if K4 can install it; otherwise
run `confluent-kafka` inside Docker. Do not install anything in K1. Verify the
chosen client in K4 and record its exact version then; do not pin a version from
memory.

## 10 Test plan

Names and assertions only; no implementation code.

- `test_D1_event_contract_is_exactly_six_fields`: assert the payload has exactly `step`, `event_sequence`, `nameOrig`, `nameDest`, `type`, `amount`; assert `event_id == event_sequence`; assert labels/balances/audit keys are rejected.
- `test_D2_features_are_from_prior_state`: replay T1's split/full fixture; assert every earlier feature dict is unchanged after appending future events; assert no private `record` call is used.
- `test_D3_one_partition_global_order`: assert one event partition per dataset; assert the consumer sees non-decreasing `(step, event_sequence)` for a 100-event fixture.
- `test_D4_all_types_processed_only_emitted_scored`: assert a non-emitted Model A type changes later sender state but produces no Model A score; assert Model B scores all types.
- `test_D5_duplicate_is_idempotent`: deliver the same `event_sequence` twice; assert one score, one state advance, one skip counter increment.
- `test_D5_offset_commit_after_publish`: fail score publication; assert the offset is not committed and the process exits; on restart assert replay re-emits the score.
- `test_D6_late_event_is_quarantined`: send a higher-sequence event with a regressed step; assert one `late-events` record with a reason, no state mutation, and no score.
- `test_D7_fake_broker_interface`: assert the fake broker exposes the same send/poll/commit surface used by K2-K3 and imports no Kafka client.
- `test_D8_stream_equals_batch_step_coverage`: assert feature allclose and score allclose at `1e-9` for all events from step 1 through step 200 per dataset; assert no test labels or test-score files are read.
- `test_D9_kraft_single_node`: assert the K4 broker is one KRaft node, the topic has one partition, and the producer/consumer round trip succeeds.
- `test_duplicate_event_is_idempotent`: alias-level assertion of score/state/skip counts for a duplicate replay.
- `test_restart_replay_does_not_double_score`: restart, replay from start, assert `(model, event_sequence)` appears once in `scores` and state matches the uninterrupted run.
- `test_no_label_or_balance_in_event`: scan every produced and consumed event; assert no label, `isFraud`, `isATO`, audit, or balance field.
- `test_latency_harness`: run the fake broker with a fixed fixture; record p50/p95 processing latency and counts only; assert no fraud metric is computed.

## 11 Rounds K2-K6

- **K2 — Fake broker and contract:** implement the six-field contract, ordered producer, in-memory broker, and guards; gate all schema, no-label, order, duplicate, and late-event tests.
- **K3 — Streaming features and scores:** run both engines and frozen models over the fake broker; gate step 1-200 feature/score equivalence at `1e-9`.
- **K4 — Real Kafka KRaft:** bring up the single-node Docker broker and chosen client; gate round trip, one-partition order, restart, duplicate, and late-event tests.
- **K5 — Latency and restart harness:** measure processing latency and replay rebuild time; gate the harness and no-double-score assertions; report operational numbers only.
- **K6 — Demo freeze:** package the demo and audit the evidence; gate the full test plan, environment report, and no-label/no-test-label audit.

## 12 Decisions and open items

1. **Step coverage:** replay all events from step 1 through at least step 200 per
   dataset. If that is too slow, lower coverage only with a recorded reason and
   never below step 170. This replaces the former `N = 100,000` rule.
2. **Lower-sequence duplicates are skips:** accepted. D5's
   `<= last_processed` rule counts them and does not send them to `late-events`;
   `late-events` is reserved for engine order errors with a higher sequence.
3. **K4 picks the image tag and client:** accepted. No version is pinned here.

No other open decisions remain for K1.

## 13 Limits

- Single-machine demo only; no production claim.
- At-least-once only; no exactly-once claim.
- State is in memory; no snapshots; restart rebuilds by replaying the topic from
  the start and the cost grows with topic length.
- One partition per event topic; no parallelism and no scale-out claim.
- The fake broker is not Kafka; it imitates only the interface used by K2-K3.
- `confluent_kafka` is blocked by an Application Control policy in the system
  Python and absent from `.venv`; K4 must verify the chosen client.
- Scores are model outputs, not fraud determinations; no metric or causal claim
  is made from the stream.
- No test labels, test-score `.npz` files, or label/balance columns are read or
  placed in any event, score, or quarantine record.
- PaySim `event_sequence` is derived from the 0-based raw row index; the producer
  must materialise it exactly.
- Lower-sequence unique events are treated as replay/skip under D5, not as
  `late-events`; this is a documented demo limit.
