# Old Feature Engineering Notes

This document records the feature engineering that existed before the data-layer cleanup. It is a reference for rebuilding features later. It describes the code that was present on branch `cleanup/restructure` before the old feature code and outputs were removed.

## Scope and definitions

- Current input transaction table for a rebuild: `data/synthetic_ato/synthetic_ato_transactions.csv`; the old notes below were written against the retired v1 dataset.
- Old output tables: `data/processed/features/*.csv`
- Old integrated output: `data/processed/features/integrated_ato_features.csv`
- A transaction is identified by sender `nameOrig`, recipient `nameDest`, `step`, and amount.
- `step` is an hourly step. The old code treated it as a whole, finite number.
- Amounts were required to be finite and positive.
- "Prior" means earlier in the chronological order described below.

## Same-time ordering rule

All old feature builders used the same ordering rule:

1. Sort by `step` ascending.
2. If an `event_sequence` column exists, sort by `event_sequence` ascending next.
3. Use the original input row position as the final stable tie-breaker.
4. Use a stable merge sort.
5. Restore the output to the original input row order after calculation.

When `event_sequence` is absent, transactions in the same `step` are ordered by their original input row order. When `event_sequence` is present, it controls same-step order. The old code required `event_sequence` to be numeric, finite, positive, whole-numbered, non-missing, and unique across the whole input.

## Leakage protection

All old feature builders followed these rules:

- Compute features for the current transaction before adding it to the sender or recipient history.
- Add the current transaction to history only after its features are calculated.
- Do not use future transactions.
- Do not use the current transaction in its own count, sum, average, median, maximum, or velocity features.
- Work on a copy of the input; leave the caller's DataFrame unchanged.
- Restore output rows to the original input order so feature values stay attached to the correct transaction.

The old feature calculations did not use these columns as inputs:

- `isFraud`
- `isATO`
- `ato_scenario`
- `account_compromised`
- `dataset_source`

The old feature calculations also did not use any balance column:

- `oldbalanceOrg`
- `newbalanceOrig`
- `oldbalanceDest`
- `newbalanceDest`

Balance columns and label/scenario columns were passed through into the integrated CSV, but they were not used by the 30 feature formulas below.

## Sender historical features

File: `src/feature_engineering/sender_features.py`

Output: `data/processed/features/sender_historical_features.csv`

Time window: all previous transactions for the same sender, with no rolling cutoff.

| Feature | Formula | Window |
|---|---|---|
| `sender_previous_count` | Number of prior transactions by the same `nameOrig`. | All past sender history |
| `sender_previous_total_amount` | Sum of `amount` over prior transactions by the same sender. | All past sender history |
| `sender_previous_average_amount` | Prior total divided by prior count. `NaN` when the prior count is 0. | All past sender history |
| `sender_previous_median_amount` | Median of prior sender amounts. `NaN` when the prior count is 0. | All past sender history |
| `sender_previous_max_amount` | Maximum prior sender amount. `NaN` when the prior count is 0. | All past sender history |
| `sender_amount_to_average_ratio` | Current `amount` divided by `sender_previous_average_amount`. | Current amount vs all past sender history |
| `sender_amount_to_median_ratio` | Current `amount` divided by `sender_previous_median_amount`. | Current amount vs all past sender history |
| `sender_amount_exceeds_max` | `1` when a prior maximum exists and current `amount` is greater than it; otherwise `0`. | Current amount vs all past sender history |

## Sender velocity features

File: `src/feature_engineering/sender_velocity_features.py`

Output: `data/processed/features/sender_velocity_features.csv`

The old code used inclusive hourly boundaries:

- 1-hour window: prior sender transactions with `step >= current_step - 0`
- 6-hour window: prior sender transactions with `step >= current_step - 5`
- 24-hour window: prior sender transactions with `step >= current_step - 23`

Because the current transaction is excluded, the 1-hour feature can still include earlier transactions from the same hourly `step`.

| Feature | Formula | Window |
|---|---|---|
| `sender_previous_count_1h` | Count of prior sender transactions in the 1-hour window. | `step >= current_step - 0` |
| `sender_previous_count_6h` | Count of prior sender transactions in the 6-hour window. | `step >= current_step - 5` |
| `sender_previous_count_24h` | Count of prior sender transactions in the 24-hour window. | `step >= current_step - 23` |
| `sender_previous_amount_1h` | Sum of prior sender amounts in the 1-hour window. | `step >= current_step - 0` |
| `sender_previous_amount_6h` | Sum of prior sender amounts in the 6-hour window. | `step >= current_step - 5` |
| `sender_previous_amount_24h` | Sum of prior sender amounts in the 24-hour window. | `step >= current_step - 23` |

The implementation kept a per-sender history deque and removed transactions older than the 24-hour boundary before calculating features.

## Recipient historical features

File: `src/feature_engineering/recipient_features.py`

Output: `data/processed/features/recipient_historical_features.csv`

Time window: all previous incoming transactions for the same recipient, with no rolling cutoff.

| Feature | Formula | Window |
|---|---|---|
| `recipient_previous_count` | Number of prior transactions where the current `nameDest` was the recipient. | All past recipient history |
| `recipient_previous_total_amount` | Sum of prior incoming `amount` values for the recipient. | All past recipient history |
| `recipient_previous_average_amount` | Prior incoming total divided by prior incoming count. `NaN` when the prior count is 0. | All past recipient history |
| `recipient_previous_unique_senders` | Number of distinct prior `nameOrig` values that sent to the recipient. | All past recipient history |

## Recipient velocity features

File: `src/feature_engineering/recipient_velocity_features.py`

Output: `data/processed/features/recipient_velocity_features.csv`

The old code used the same inclusive hourly boundaries as sender velocity:

- 1-hour window: prior incoming transactions with `step >= current_step - 0`
- 6-hour window: prior incoming transactions with `step >= current_step - 5`
- 24-hour window: prior incoming transactions with `step >= current_step - 23`

| Feature | Formula | Window |
|---|---|---|
| `recipient_previous_count_1h` | Count of prior incoming recipient transactions in the 1-hour window. | `step >= current_step - 0` |
| `recipient_previous_count_6h` | Count of prior incoming recipient transactions in the 6-hour window. | `step >= current_step - 5` |
| `recipient_previous_count_24h` | Count of prior incoming recipient transactions in the 24-hour window. | `step >= current_step - 23` |
| `recipient_previous_amount_1h` | Sum of prior incoming recipient amounts in the 1-hour window. | `step >= current_step - 0` |
| `recipient_previous_amount_6h` | Sum of prior incoming recipient amounts in the 6-hour window. | `step >= current_step - 5` |
| `recipient_previous_amount_24h` | Sum of prior incoming recipient amounts in the 24-hour window. | `step >= current_step - 23` |

The implementation kept a per-recipient history deque and removed transactions older than the 24-hour boundary before calculating features.

## Sender transaction-type features

File: `src/feature_engineering/sender_transaction_type_features.py`

Output: `data/processed/features/sender_transaction_type_features.csv`

The old code allowed only these transaction types:

- `PAYMENT`
- `TRANSFER`
- `CASH_OUT`
- `DEBIT`

Time window: all previous transactions for the same sender, with no rolling cutoff.

| Feature | Formula | Window |
|---|---|---|
| `sender_previous_payment_count` | Number of prior `PAYMENT` transactions by the same sender. | All past sender history |
| `sender_previous_transfer_count` | Number of prior `TRANSFER` transactions by the same sender. | All past sender history |
| `sender_previous_cash_out_count` | Number of prior `CASH_OUT` transactions by the same sender. | All past sender history |
| `sender_previous_debit_count` | Number of prior `DEBIT` transactions by the same sender. | All past sender history |
| `sender_transaction_type_unseen` | `1` when the current type has zero prior occurrences for this sender; otherwise `0`. | All past sender history |
| `sender_transaction_type_frequency` | Prior count of the current type divided by total prior transactions by the sender. `0.0` when the sender has no history. | All past sender history |

## Old dataset composition

The old integrated output contained:

- original transaction columns
- `event_sequence` when available
- 8 sender historical features
- 6 sender velocity features
- 4 recipient historical features
- 6 recipient velocity features
- 6 sender transaction-type features

Total: 30 engineered feature columns.

## Old validators

The old validators were executable Python modules in `src/feature_engineering/`, not `tests/test_*.py` files.

### Shared input checks

The feature builders checked:

- required columns are present
- transaction table is not empty
- required fields are not null
- `step` is numeric
- `amount` is numeric
- `step` is finite and whole-numbered
- `amount` is finite and positive
- `nameOrig` is a non-empty string
- `nameDest` is a non-empty string where the recipient logic needs it
- supported transaction types only, for the transaction-type builder
- input does not already contain the generated feature columns, for the transaction-type builder
- `event_sequence` is numeric, non-boolean, finite, positive, whole-numbered, non-missing, and unique when present

### `validation.py` — sender historical checks

File: `src/feature_engineering/validation.py`

Checked:

- output row order matches the shuffled input order
- first transaction has zero count, zero total, and `NaN` average, median, and maximum
- second and third transactions have the expected count, total, average, median, and maximum
- sender histories are independent
- amount-to-average ratio is correct
- amount-to-median ratio is correct
- amount-exceeds-maximum flag is correct
- current transaction does not leak into its own history
- original input DataFrame is unchanged
- when `event_sequence` is absent, stable input order resolves same-step ties
- missing required column is rejected
- empty dataset is rejected
- non-positive amount is rejected
- missing sender ID is rejected
- duplicate, missing, and fractional `event_sequence` values are rejected

### `velocity_validation.py` — sender velocity checks

File: `src/feature_engineering/velocity_validation.py`

Checked:

- output row order is preserved
- first sender transaction has zero counts and amounts
- 1-hour, 6-hour, and 24-hour counts and amounts are correct
- same-step transactions are handled correctly
- rolling-window boundaries are correct at steps 11 and 16
- old transactions drop out of the rolling windows
- sender histories are independent
- current transaction does not leak into its own features
- original input is unchanged
- missing required column is rejected
- empty dataset is rejected
- zero amount is rejected
- missing sender ID is rejected
- fractional step is rejected
- infinite amount is rejected
- infinite step is rejected
- same-step chronology follows `event_sequence`
- duplicate, missing, and fractional `event_sequence` values are rejected

### `recipient_validation.py` — recipient historical checks

File: `src/feature_engineering/recipient_validation.py`

Checked:

- output row order is preserved
- first recipient transaction has no history
- previous count, total, average, and unique sender count are correct
- same-step transactions follow original input order when no sequence exists
- same-step transactions follow `event_sequence` when it exists
- repeated senders count once in `recipient_previous_unique_senders`
- recipient histories are independent
- current transaction does not leak into its own history
- original input is unchanged
- missing required column is rejected
- empty dataset is rejected
- invalid `event_sequence` values are rejected

### `recipient_velocity_validation.py` — recipient velocity checks

File: `src/feature_engineering/recipient_velocity_validation.py`

Checked:

- output row order is preserved
- first recipient transaction has zero counts and amounts
- 1-hour, 6-hour, and 24-hour counts and amounts are correct
- same-step transactions are handled correctly
- step 30 removes transactions outside the 24-hour window
- recipient histories are independent
- current transaction does not leak into its own features
- original input is unchanged
- missing required column is rejected
- empty dataset is rejected
- negative amount is rejected
- fractional step is rejected
- same-step chronology follows `event_sequence`
- invalid `event_sequence` values are rejected

### `sender_transaction_type_validation.py` — type-feature checks

File: `src/feature_engineering/sender_transaction_type_validation.py`

Checked:

- output row order is preserved
- output row count matches input row count
- all six expected feature columns exist
- first transaction has zero historical type counts
- first transaction type is marked unseen
- previous `PAYMENT` count is correct
- current `TRANSFER` is excluded from its own historical count
- a previously unused `CASH_OUT` is detected as unseen
- transaction-type frequency is correct
- sender histories are independent
- same-step fallback follows stable input order
- current transaction does not leak into its own history
- same-step history follows `event_sequence`
- malformed `event_sequence` values are rejected
- original input is unchanged
- missing required column is rejected
- empty dataset is rejected
- unsupported transaction type is rejected
- missing sender ID is rejected
- fractional step is rejected

### `integrate_features.py` — integration checks

File: `src/feature_engineering/integrate_features.py`

Checked:

- all five feature files exist
- no feature file is empty
- no feature file has duplicate columns
- transaction identity keys can be built
- identity keys are unique
- duplicate original rows without `event_sequence` fail instead of aligning silently
- every feature file has the same row count as the reference
- `event_sequence` availability matches across files
- original transaction columns match across files
- every reference transaction exists in every feature file
- original transaction values match across files with exact comparison
- every expected feature column exists
- integrated output has no duplicate columns
- integrated output row count matches the reference
- integrated output column count matches the expected count

## Old output files

| File | Feature count |
|---|---:|
| `data/processed/features/sender_historical_features.csv` | 8 |
| `data/processed/features/sender_velocity_features.csv` | 6 |
| `data/processed/features/recipient_historical_features.csv` | 4 |
| `data/processed/features/recipient_velocity_features.csv` | 6 |
| `data/processed/features/sender_transaction_type_features.csv` | 6 |
| `data/processed/features/integrated_ato_features.csv` | 30 |

## Old run order

The old runners were:

```powershell
python -m src.feature_engineering.run_sender_features
python -m src.feature_engineering.run_sender_velocity_features
python -m src.feature_engineering.run_recipient_features
python -m src.feature_engineering.recipient_velocity_features
python -m src.feature_engineering.sender_transaction_type_features
python -m src.feature_engineering.integrate_features
```

The old validation modules were:

```powershell
python -m src.feature_engineering.validation
python -m src.feature_engineering.velocity_validation
python -m src.feature_engineering.recipient_validation
python -m src.feature_engineering.recipient_velocity_validation
python -m src.feature_engineering.sender_transaction_type_validation
```

## Limits of the old feature set

- The feature calculations used only transaction-level, sender, recipient, amount, time, and transaction-type information.
- The old feature set had no graph features.
- The old feature set had no recipient-risk labels. It only had recipient history.
- The synthetic data covered account takeover scenarios only.
- Balance columns were present but were not used by the old feature formulas.
- The old validators checked structural correctness and leakage, not model performance or feature usefulness.
