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
| `log_amount` | `log1p(amount)` | none | A, B |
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
| `recipient_in_degree_this_step` | number of earlier same-step events to this recipient, in `(step, event_sequence)` order | none | A, B |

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
- PaySim has no `event_sequence` column. For PaySim, `event_sequence` is the 0-based row number in the raw file; the raw file is sorted by `step`, so row order is the event order. `synthetic_ato` already provides `event_sequence`, and the engine uses that column.
- No feature uses the balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) or `isFlaggedFraud`. `isFlaggedFraud` remains in the section 6 forbidden list.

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

## 8. Layout and naming

The feature package is `src/feature_engineering/`:

- `src/feature_engineering/__init__.py`
- `src/feature_engineering/config.py`
- `src/feature_engineering/step01_state_engine.py`
- `src/feature_engineering/step02_build_feature_tables.py`
- Tests live in `tests/`.

## 9. Work order and ownership

All steps F1-F6 are owned by Thanu.

| Step | Work | Owner |
|---|---|---|
| F1 | Engine plus T1-T5 on fixtures | Thanu |
| F2 | Run the engine on `synthetic_ato` plus T6 (independent recompute) | Thanu |
| F3 | Run the engine on PaySim chunked | Thanu |
| F4 | Model B baseline | Thanu |
| F5 | Model A baseline plus the balance-column ablation | Thanu |
| F6 | Reports | Thanu |

## 10. Open parameters

The defaults above are proposed defaults agreed by Thanu on 2026-12-08. Any change needs her approval.

## 11. Implementation decisions

This section records the readings chosen where the text above is ambiguous. Each is the simplest reading that matches the written contract.

1. Window boundary. The engine rule `event.step - W <= s <= event.step - 1` is inclusive at the lower edge, so an event exactly `W` steps earlier is inside the window and an event `W + 1` steps earlier is outside. The T3 note that said "exactly W steps earlier is outside" conflicts with that formula; the formula is treated as authoritative.
2. `event_sequence` versus audit columns. `event_sequence` is the required output key, so it appears in every layer CSV. It is not a feature: the manifest lists feature columns only, and the "no label or audit column" rule applies to label/audit features (section 6), not to the key.
3. `sender_steps_since_last_tx` with no prior transaction. The value is undefined and is `NaN`. When the sender has at least one prior transaction the feature is defined even during cold start (prior count below 5).
4. Zero prior median. A prior median of zero gives `NaN` for `amount_to_prior_median`, because the ratio is undefined.
5. `log_amount` at zero. The feature is `log1p(amount)`, so a zero amount gives `0` instead of `-inf`. Negative amounts are not expected in either dataset.
6. Type encoding. One-hot columns are fixed across models as `type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, and `type_TRANSFER`. No raw `type` string column is written.
7. Same-step events. All window features exclude the current step. Only `sender_tx_count_this_step` counts earlier same-step events. Order-prior features (prior count, median, type share, hour histogram, recipients ever paid, recipient totals, distinct senders, first step seen) include earlier same-step events because "prior" is defined by `(step, event_sequence)` order.
8. Cold-start threshold. Cold start is sender prior count below 5, counting earlier same-step events. `has_history` is 0 while cold and 1 otherwise.
9. `new_recipient_flag` during cold start is always defined: it is 1 when the sender never paid this recipient earlier in event order.
10. `recipient_age_steps` for a recipient never seen before the current event is 0. Same-step earlier arrivals already count as seen and also give age 0.
11. Model B ordering. `synthetic_ato` input supplies `event_sequence`; the driver uses it directly. Model A derives `event_sequence` from the 0-based row number across all rows, including rows that are not emitted.
12. Manifest dtypes. Dtypes are the intended output dtypes: counts and flags are integers, ratios and smoothed values are floats, and columns that can be `NaN` are floats.
13. `recipient_in_degree_this_step`. This M4 feature counts earlier events to the recipient in the same step only, in `(step, event_sequence)` order. It is the recipient-side analogue of `sender_tx_count_this_step`; all windowed recipient features still exclude the current step.
14. Exact state pruning is an offline optimisation that needs look-ahead. Before the batch run, the driver reads only `nameOrig` and `nameDest`, integer-encodes the IDs while keeping the letter prefix as a separate flag, and counts each account's occurrences in the sender role and in the recipient role. An account seen only once in a role keeps no state in that role: it is never read again, so computing its single row from empty state gives exactly the same features as storing and then discarding that state. A repeated account is stored normally and freed immediately after its last occurrence in that role, using the pre-pass counters. Features and outputs are unchanged, and the unpruned engine remains the default, so Model B and the streaming path are untouched. A live stream cannot use this optimisation because it has no future occurrences to look ahead to; a stream would evict state by time instead.
