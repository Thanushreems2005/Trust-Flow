# Purpose: Validate the generated normal synthetic histories before later ATO steps.
# Inputs: data/synthetic/normal_account_histories.csv and shared config constants.
# Outputs: Printed validation errors or a success summary; no files are written.
# How to run: python -m src.data.synthetic.validate_normal_histories
# Used by: developers and pipeline checks after normal-history generation.

"""
Validate normal synthetic transaction histories for TrustFlow.

Checks:
1. Required columns and missing values
2. Transaction amounts and hourly steps
3. Account and recipient counts
4. Transactions per sender
5. ATO and PaySim label correctness
6. Future compromised account metadata
7. Chronological ordering
8. Sender and recipient balance consistency
"""

# Import numpy for finite-value and integer checks.
import numpy as np
# Import pandas to load and inspect the history CSV.
import pandas as pd

# Import the settings that define a valid normal history.
from src.data.synthetic.config import (
    NORMAL_HISTORY_FILE,
    TOTAL_ACCOUNTS,
    COMPROMISED_ACCOUNT_COUNT,
    MERCHANT_COUNT,
    MIN_NORMAL_TRANSACTIONS,
    MAX_NORMAL_TRANSACTIONS,
    NORMAL_HISTORY_HOURS,
)


# Columns expected in the generated dataset
REQUIRED_COLUMNS = [
    "step",
    "event_sequence",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
    "isATO",
    "ato_scenario",
    "dataset_source",
    "account_compromised",
]

# PaySim-specific labels are intentionally null
NULLABLE_LABEL_COLUMNS = [
    "isFraud",
    "isFlaggedFraud",
]

# Floating-point comparison tolerance
BALANCE_TOLERANCE = 0.02


# Check that every column later checks depend on is present.
def check_required_columns(df):
    """Check whether all expected columns exist."""

    # Collect expected columns that are absent from the DataFrame.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    # Report all missing columns in one error message.
    if missing_columns:
        return [
            f"Missing required columns: {missing_columns}"
        ]

    # Return no errors when the schema is complete.
    return []


# Check missing values while allowing the PaySim labels to stay null.
def check_missing_values(df):
    """Check missing values while allowing PaySim labels to be null."""

    # Exclude the nullable label columns from the required-value check.
    columns_to_check = [
        column
        for column in REQUIRED_COLUMNS
        if column not in NULLABLE_LABEL_COLUMNS
    ]

    # Start an empty error list.
    errors = []

    # Count nulls in every required non-label column.
    missing_counts = df[columns_to_check].isnull().sum()

    # Report each column that contains missing values.
    for column, count in missing_counts.items():
        if count > 0:
            errors.append(
                f"{column} contains {count:,} missing values."
            )

    # Confirm that the PaySim labels are null for synthetic rows.
    for column in NULLABLE_LABEL_COLUMNS:
        if df[column].notna().any():
            errors.append(
                f"{column} should be null for synthetic transactions."
            )

    # Return all missing-value errors.
    return errors


# Validate amount, step, and transaction-type values.
def check_transaction_values(df):
    """Validate transaction amounts, steps and transaction types."""

    # Start an empty error list.
    errors = []

    # Reject zero or negative transaction amounts.
    if (df["amount"] <= 0).any():
        errors.append(
            "Found non-positive transaction amounts."
        )

    # Keep normal-history steps inside the configured hourly range.
    if (df["step"] < 1).any() or (
        df["step"] > NORMAL_HISTORY_HOURS
    ).any():
        errors.append(
            "Found transaction steps outside the normal history period."
        )

    # Require numeric amounts so later arithmetic is reliable.
    if not pd.api.types.is_numeric_dtype(df["amount"]):
        errors.append("Transaction amount must be numeric.")

    # Require numeric steps so ordering and range checks work.
    if not pd.api.types.is_numeric_dtype(df["step"]):
        errors.append("Transaction step must be numeric.")

    # Restrict transaction types to the supported PaySim set.
    if not df["type"].isin(
        ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]
    ).all():
        errors.append("Found an unsupported transaction type.")

    # Return all transaction-value errors.
    return errors


# Validate the event sequence that gives rows a stable order.
def check_event_sequence(df):
    """Validate normal-history sequence identity and processing order."""

    # Coerce sequence values to numbers so bad values become missing.
    sequence = pd.to_numeric(df["event_sequence"], errors="coerce")
    # Start an empty error list.
    errors = []

    # Stop early if any sequence value is missing or non-numeric.
    if sequence.isna().any():
        return ["event_sequence contains missing or non-numeric values."]

    # Convert to a NumPy float array for vectorized checks.
    values = sequence.to_numpy(dtype=float)

    # Stop early when there are no sequence values to check.
    if values.size == 0:
        return ["Normal history contains no event_sequence values."]

    # Stop early when any sequence value is infinite or NaN.
    if not np.isfinite(values).all():
        return ["event_sequence must contain finite values."]

    # Require positive whole numbers for sequence values.
    if not (values > 0).all() or not (values % 1 == 0).all():
        errors.append(
            "event_sequence must contain positive whole numbers."
        )

    # Require uniqueness so each event has one stable position.
    if sequence.duplicated().any():
        errors.append("event_sequence values must be unique.")

    # Return basic sequence errors before checking contiguity and order.
    if errors:
        return errors

    # A maximum beyond the row count implies a gap in the sequence.
    if values.max() > len(df):
        return [
            "event_sequence must be contiguous with no missing values."
        ]

    # Build the exact 1..N set expected for a contiguous sequence.
    expected = set(range(1, len(df) + 1))
    # Compare the actual sequence values with the expected set.
    if set(sequence.astype("int64")) != expected:
        errors.append(
            "event_sequence must be contiguous with no missing values."
        )

    # Sort a copy by the required order without changing the input frame.
    ordered = df.assign(event_sequence=sequence).sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
    # Compare the sorted keys with the original key order.
    if not ordered[["step", "event_sequence"]].reset_index(
        drop=True
    ).equals(
        df[["step"]].assign(
            event_sequence=sequence.to_numpy()
        ).reset_index(drop=True)
    ):
        errors.append(
            "Normal-history rows are not ordered by "
            "(step, event_sequence)."
        )

    # Return all sequence errors.
    return errors


# Require the history to cover the full configured normal period.
def check_normal_history_boundaries(df):
    """Require the complete normal-history step range."""

    # Compare the first and last steps with the configured boundaries.
    if (
        df["step"].min() != 1
        or df["step"].max() != NORMAL_HISTORY_HOURS
    ):
        return [
            f"Normal history must span steps 1-{NORMAL_HISTORY_HOURS}."
        ]

    # Return no errors when the full period is present.
    return []


# Validate the sender and recipient populations.
def check_account_counts(df):
    """Validate sender and recipient population sizes."""

    # Start an empty error list.
    errors = []

    # Count distinct sender accounts.
    sender_count = df["nameOrig"].nunique()
    # Count distinct recipient IDs, including merchants.
    recipient_count = df["nameDest"].nunique()

    # Customers plus merchants define the expected recipient universe.
    expected_recipient_count = TOTAL_ACCOUNTS + MERCHANT_COUNT

    # Require every customer to appear as a sender.
    if sender_count != TOTAL_ACCOUNTS:
        errors.append(
            f"Expected {TOTAL_ACCOUNTS:,} sender accounts, "
            f"found {sender_count:,}."
        )

    # Require every expected recipient ID to appear.
    if recipient_count != expected_recipient_count:
        errors.append(
            f"Expected {expected_recipient_count:,} recipient IDs, "
            f"found {recipient_count:,}."
        )

    # Reject rows where the sender and recipient are the same account.
    if df["nameOrig"].eq(df["nameDest"]).any():
        errors.append(
            "Found transactions where sender and recipient are identical."
        )

    # Return all population errors.
    return errors


# Validate the per-sender transaction count range.
def check_sender_transaction_counts(df):
    """Check that each sender has the expected number of transactions."""

    # Count transactions for every sender.
    sender_counts = df.groupby("nameOrig").size()

    # Keep senders whose counts fall outside the configured range.
    invalid_senders = sender_counts[
        ~sender_counts.between(
            MIN_NORMAL_TRANSACTIONS,
            MAX_NORMAL_TRANSACTIONS,
        )
    ]

    # Report how many senders violate the configured range.
    if not invalid_senders.empty:
        return [
            f"{len(invalid_senders):,} senders have transaction "
            "counts outside the configured range."
        ]

    # Return no errors when every sender is inside the range.
    return []


# Validate labels, scenario names, provenance, and compromised metadata.
def check_labels_and_metadata(df):
    """Validate ATO labels, scenario and dataset provenance."""

    # Start an empty error list.
    errors = []

    # Require the ATO label to be binary.
    if not df["isATO"].isin([0, 1]).all():
        errors.append("isATO must contain only 0 or 1.")

    # Require every normal-history ATO label to be zero.
    if df["isATO"].ne(0).any():
        errors.append(
            "Normal history contains transactions with non-zero ATO labels."
        )

    # Require the expected normal-history scenario name.
    if not df["ato_scenario"].eq("normal_history").all():
        errors.append(
            "Unexpected scenario found in normal history."
        )

    # Require the expected synthetic-data provenance marker.
    if not df["dataset_source"].eq("synthetic").all():
        errors.append(
            "Unexpected dataset source value."
        )

    # Require the compromised flag to be binary.
    if not df["account_compromised"].isin([0, 1]).all():
        errors.append(
            "account_compromised must contain only 0 or 1."
        )

    # Count distinct senders marked as future compromised accounts.
    compromised_accounts = (
        df.loc[
            df["account_compromised"] == 1,
            "nameOrig",
        ].nunique()
    )

    # Require the configured number of future compromised senders.
    if compromised_accounts != COMPROMISED_ACCOUNT_COUNT:
        errors.append(
            f"Expected {COMPROMISED_ACCOUNT_COUNT:,} future compromised "
            f"accounts, found {compromised_accounts:,}."
        )

    # Return all label and metadata errors.
    return errors


# Validate that rows are sorted by step and event sequence.
def check_chronological_order(df):
    """Ensure transactions are sorted by step and event sequence."""

    # Sort a copy by the required order.
    expected = df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )

    # Compare the sorted keys with the original key order.
    if not expected[["step", "event_sequence"]].reset_index(
        drop=True
    ).equals(
        df[["step", "event_sequence"]].reset_index(drop=True)
    ):
        return [
            "Transactions are not sorted by (step, event_sequence)."
        ]

    # Return no errors when the file is already ordered.
    return []



# Validate arithmetic and across-row balance continuity for every account.
def check_balance_consistency(df):
    """
    Validate balance arithmetic and account balance continuity.

    Tracks the latest balance of every account, whether it
    appears as a sender or recipient.
    """

    # Start an empty error list.
    errors = []
    # Track the latest known balance for each account ID.
    current_balances = {}

    # Walk through rows in file order so continuity can be checked.
    for row in df.itertuples(index=False):

        # Read the sender ID for this transaction.
        sender = row.nameOrig
        # Read the recipient ID for this transaction.
        recipient = row.nameDest

        # Check sender balance continuity
        if sender in current_balances:

            # Read the last known sender balance.
            previous_balance = current_balances[sender]

            # Detect a gap between the previous closing and current opening balance.
            if abs(
                row.oldbalanceOrg - previous_balance
            ) > BALANCE_TOLERANCE:

                errors.append(
                    f"Sender balance discontinuity for {sender} "
                    f"at step {row.step}."
                )
                break

        # Check recipient balance continuity
        if recipient in current_balances:

            # Read the last known recipient balance.
            previous_balance = current_balances[recipient]

            # Detect a gap between the previous closing and current opening balance.
            if abs(
                row.oldbalanceDest - previous_balance
            ) > BALANCE_TOLERANCE:

                errors.append(
                    f"Recipient balance discontinuity for {recipient} "
                    f"at step {row.step}."
                )
                break

        # Validate sender balance arithmetic
        expected_sender_balance = round(
            row.oldbalanceOrg - row.amount,
            2,
        )

        # Require the recorded sender closing balance to match the subtraction.
        if abs(
            row.newbalanceOrig - expected_sender_balance
        ) > BALANCE_TOLERANCE:

            errors.append(
                f"Sender balance arithmetic mismatch for {sender}."
            )
            break

        # Validate recipient balance arithmetic
        expected_recipient_balance = round(
            row.oldbalanceDest + row.amount,
            2,
        )

        # Require the recorded recipient closing balance to match the addition.
        if abs(
            row.newbalanceDest - expected_recipient_balance
        ) > BALANCE_TOLERANCE:

            errors.append(
                f"Recipient balance arithmetic mismatch for {recipient}."
            )
            break

        # Update latest known balances
        current_balances[sender] = row.newbalanceOrig
        current_balances[recipient] = row.newbalanceDest

    # Return the first balance error, or an empty list when all checks pass.
    return errors


# Run every validation check in dependency order.
def validate_normal_history(df):
    """Run all normal history validation checks."""

    # Start an empty error list.
    errors = []

    # Check columns first because later checks depend on them
    errors.extend(check_required_columns(df))

    # Stop before running checks that need the missing columns.
    if errors:
        return errors

    # Run remaining checks
    validation_checks = [
        check_missing_values,
        check_transaction_values,
        check_event_sequence,
        check_normal_history_boundaries,
        check_account_counts,
        check_sender_transaction_counts,
        check_labels_and_metadata,
        check_chronological_order,
        check_balance_consistency,
    ]

    # Accumulate errors from every remaining check.
    for check in validation_checks:
        errors.extend(check(df))

    # Return all collected errors.
    return errors


# Load the generated CSV, validate it, and print the outcome.
def main():
    """Load and validate the generated normal history dataset."""

    print("=" * 60)
    print("TRUSTFLOW - NORMAL HISTORY VALIDATION")
    print("=" * 60)

    # Load the normal-history CSV and give a clear error if it is absent.
    try:
        df = pd.read_csv(NORMAL_HISTORY_FILE)

    except FileNotFoundError:
        print("\nERROR: Normal history CSV was not found.")
        print(f"Expected location: {NORMAL_HISTORY_FILE}")
        raise SystemExit(1)

    print(f"\nLoaded transactions: {len(df):,}")

    # Run the complete validation suite.
    errors = validate_normal_history(df)

    # Print every error and exit with a failure status.
    if errors:
        print("\nVALIDATION FAILED")

        for index, error in enumerate(errors, start=1):
            print(f"{index}. {error}")

        raise SystemExit(1)

    print("\nAll validation checks passed.")

    print("\n===== VALIDATION SUMMARY =====")
    print(f"Transactions: {len(df):,}")
    print(f"Sender accounts: {df['nameOrig'].nunique():,}")
    print(f"Recipient IDs: {df['nameDest'].nunique():,}")
    print(f"Hourly steps: {df['step'].min()} - {df['step'].max()}")
    print(f"ATO transactions: {df['isATO'].sum():,}")

    print(
        "\nNormal synthetic history is ready for "
        "the next generation phase."
    )


# Run validation only when this file is executed directly.
if __name__ == "__main__":
    main()
