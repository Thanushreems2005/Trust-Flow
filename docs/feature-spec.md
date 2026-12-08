# TrustFlow Feature Specification (F0)

**Purpose.** Define the feature layers, engine contract, output contract, forbidden inputs, tests, layout, and work order for Models A and B. This is a specification only; it contains no code.

**Inputs.** `data/raw/PS_20174392719_1491204439457_log.csv` (PaySim) for Model A and `data/synthetic_ato/synthetic_ato_transactions.csv` (`synthetic_ato`) for Model B.

**Outputs.** One CSV per layer per model under `data/features/<model>/` (gitignored), keyed by `event_sequence`, plus a manifest per layer.

**Used by.** Model A training and evaluation (PaySim, target `isFraud`), Model B training and evaluation (`synthetic_ato`, target `isATO`), and the F5 leak tests.

This document records only the reasons stated in the Round V2-M + F0 brief. It does not invent additional rationale.

## 1. Scope

### Model A (PaySim)

- Source: `data/raw/PS_20174392719_1491204439457_log.csv`.
- Target: `isFraud`.
- Emitted and used for training: `TRANSFER` and `CASH_OUT` rows. The engine still processes ALL rows to update state, so state reflects the full event stream.
- Windows: train steps 1-500, validation steps 501-620, test steps 621-743.

### Model B (`synthetic_ato`)

- Source: `data/synthetic_ato/synthetic_ato_transactions.csv`.
- Target: `isATO`.
- Emitted: all rows.
- Labels exist only in the validation and test windows.
- Windows: history steps 1-720, validation steps 721-1056, test steps 1057-1560.
- Train on the validation window with time-ordered folds; test once on the test window.

## 2. Definitions

- Sender = `nameOrig`.
- Recipient = `nameDest`.
- 1 step = 1 hour.
- Order = `(step, event_sequence)`.
- "Prior" = strictly earlier than the current event in that order.
- Window `W` in `{1, 6, 24, 168}` steps. A window is the last `W` steps before the current step, exclusive of the current step. Earlier events in the same step count only in the same-step features.
- Cold start = fewer than 5 prior sender transactions. Cold start produces `NaN` for baseline-dependent features plus a `has_history` flag.

## 3. Feature table per layer

### M1 transaction

| Feature | Formula | Cold-start rule | Model |
|---|---|---|---|
| `amount` | `amount` | none | A, B |
| `log_amount` | `log(amount)` | none | A, B |
| `type` | one-hot encoding of `type` | none | A, B |
| `hour_of_day` | `step mod 24` | none | A, B |
| `day_of_week` | `(step div 24) mod 7` | none | A, B |

### M2 velocity

All features are per sender. `W` is each of `{1, 6, 24, 168}`.

| Feature | Formula | Cold-start rule | Model |
|---|---|---|---|
| `sender_prior_count` | number of prior sender transactions | none | A, B |
| `has_history` | prior sender transactions >= 5 | none (flag) | A, B |
| `sender_tx_count_W` | prior sender transactions in window `W` | none | A, B |
| `sender_amount_sum_W` | sum of prior sender amounts in window `W` | none | A, B |
| `sender_distinct_recipients_W` | distinct prior recipients of the sender in window `W` | none | A, B |
| `sender_tx_count_this_step` | sender transactions earlier in the same step | none | A, B |
| `sender_steps_since_last_tx` | current step minus the sender's last prior transaction step | none | A, B |

### M3 behaviour

| Feature | Formula | Cold-start rule | Model |
|---|---|---|---|
| `amount_to_prior_median` | `amount / expanding prior median of the sender` | `NaN` if cold | A, B |
| `new_recipient_flag` | 1 if the sender never paid this recipient before, else 0 | defined also when cold | A, B |
| `rare_type_flag` | 1 if the sender's prior share of this type is below 10%, else 0 | `NaN` if cold | A, B |
| `off_hours_surprisal` | `-log((count of sender's prior transactions at this hour_of_day + 1) / (sender prior count + 24))` | `NaN` if cold | A, B |

### M4 graph (recipient side)

| Feature | Formula | Cold-start rule | Model |
|---|---|---|---|
| `recipient_in_degree_24h` | prior transactions to the recipient in the last 24 steps | none | A, B |
| `recipient_in_degree_total` | prior transactions to the recipient | none | A, B |
| `recipient_distinct_senders_total` | distinct prior senders to the recipient | none | A, B |
| `recipient_age_steps` | current step minus the first step the recipient was seen as a recipient; 0 if never | none | A, B |
| `recipient_burst_ratio` | `recipient_in_degree_24h / (recipient prior transactions in the last 168 steps / 7 + 1)` | none | A, B |

No PageRank and no 2-hop features in v1.

## 4. Engine contract

- One stateful engine.
- Compute features from state BEFORE the event, then update state with the event.
- The same code runs offline (batch) and as a one-event-at-a-time stream (Kafka-style).
- Memory plan for 6.36M PaySim rows: chunked reads and per-account state.

## 5. Output contract

- One CSV per layer per model under `data/features/<model>/` (gitignored).
- Keyed by `event_sequence`.
- Plus a manifest per layer with columns: `column`, `layer`, `formula`, `cold-start rule`, `dtype`.
- Labels are NOT stored in feature tables; they are joined at modelling time.

## 6. Forbidden inputs

Copied from the Model input policy in `docs/synthetic-ato-spec.md` and `docs/data-guide.md`:

- Labels and audit columns are never model inputs: `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `account_compromised`, `dataset_source`, `window`, `recipient_kind`, `ato_signals`. `isFlaggedFraud` is PaySim's own rule-based flag, not behaviour.
- Raw account IDs (`nameOrig`, `nameDest`) are identifiers only. They are never numeric or encoded features.
- Destination balance columns (`oldbalanceDest`, `newbalanceDest`) are never model inputs for Model A or Model B, because mule accounts are separable by recipient balance (AUC about 1.0 in `synthetic_ato`, shown in V8). Sender balance columns are also excluded in v1. One ablation with balances is planned later.

## 7. Required tests

| ID | Test | Pass criterion |
|---|---|---|
| T1 | Append-future | Adding later rows never changes an earlier row's features. |
| T2 | Batch == stream | Batch output and one-event-at-a-time output are identical on the same data. |
| T3 | Hand-computed tiny fixture | Every feature matches hand-computed values on a tiny fixture. |
| T4 | No label or audit column | No label or audit column appears in any feature table or manifest. |
| T5 | Same-step input order | Shuffling input file order of rows within the same step and re-sorting by `event_sequence` yields unchanged results. |
| T6 | Independent recompute | An independent plain-pandas recompute of 3 features on a 50k-row sample matches the engine. |

## 8. Proposed layout and naming

> Proposal. The final layout is not yet fixed.

Pipeline-ordered, matching the data layer:

- `src/features/step01_...`
- Tests live in `tests/`.

## 9. Work order and ownership

| Step | Work | Owner |
|---|---|---|
| F1 | Engine + T1-T3 | Engine owner |
| F2 | M1 + M2 on PaySim | Engine owner |
| F3 | M3 + M4 on PaySim | Engine owner |
| F4 | Same engine on `synthetic_ato` | Engine owner |
| F5 | Leak tests T1-T6 plus the independent recompute | Thanu (data and leak-test review) |
| F6 | Baselines with per-scenario evaluation for Model B and a balance-column ablation for Model A | Thanu |

Owner of data and leak-test review: Thanu. Owner of engine: teammate.

## 10. Open parameters

The defaults above are proposed defaults agreed by Thanu on 2026-12-08. Any change needs her approval.
