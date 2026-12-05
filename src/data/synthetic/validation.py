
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

import numpy as np
import pandas as pd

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


def check_required_columns(df):
    """Check whether all expected columns exist."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        return [
            f"Missing required columns: {missing_columns}"
        ]

    return []


def check_missing_values(df):
    """Check missing values while allowing PaySim labels to be null."""

    columns_to_check = [
        column
        for column in REQUIRED_COLUMNS
        if column not in NULLABLE_LABEL_COLUMNS
    ]

    errors = []

    missing_counts = df[columns_to_check].isnull().sum()

    for column, count in missing_counts.items():
        if count > 0:
            errors.append(
                f"{column} contains {count:,} missing values."
            )

    for column in NULLABLE_LABEL_COLUMNS:
        if df[column].notna().any():
            errors.append(
                f"{column} should be null for synthetic transactions."
            )

    return errors


def check_transaction_values(df):
    """Validate transaction amounts, steps and transaction types."""

    errors = []

    if (df["amount"] <= 0).any():
        errors.append(
            "Found non-positive transaction amounts."
        )

    if (df["step"] < 1).any() or (
        df["step"] > NORMAL_HISTORY_HOURS
    ).any():
        errors.append(
            "Found transaction steps outside the normal history period."
        )

    if not pd.api.types.is_numeric_dtype(df["amount"]):
        errors.append("Transaction amount must be numeric.")

    if not pd.api.types.is_numeric_dtype(df["step"]):
        errors.append("Transaction step must be numeric.")

    if not df["type"].isin(
        ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]
    ).all():
        errors.append("Found an unsupported transaction type.")

    return errors


def check_event_sequence(df):
    """Validate normal-history sequence identity and processing order."""

    sequence = pd.to_numeric(df["event_sequence"], errors="coerce")
    errors = []

    if sequence.isna().any():
        return ["event_sequence contains missing or non-numeric values."]

    values = sequence.to_numpy(dtype=float)

    if values.size == 0:
        return ["Normal history contains no event_sequence values."]

    if not np.isfinite(values).all():
        return ["event_sequence must contain finite values."]

    if not (values > 0).all() or not (values % 1 == 0).all():
        errors.append(
            "event_sequence must contain positive whole numbers."
        )

    if sequence.duplicated().any():
        errors.append("event_sequence values must be unique.")

    if errors:
        return errors

    if values.max() > len(df):
        return [
            "event_sequence must be contiguous with no missing values."
        ]

    expected = set(range(1, len(df) + 1))
    if set(sequence.astype("int64")) != expected:
        errors.append(
            "event_sequence must be contiguous with no missing values."
        )

    ordered = df.assign(event_sequence=sequence).sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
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

    return errors


def check_normal_history_boundaries(df):
    """Require the complete normal-history step range."""

    if (
        df["step"].min() != 1
        or df["step"].max() != NORMAL_HISTORY_HOURS
    ):
        return [
            f"Normal history must span steps 1-{NORMAL_HISTORY_HOURS}."
        ]

    return []


def check_account_counts(df):
    """Validate sender and recipient population sizes."""

    errors = []

    sender_count = df["nameOrig"].nunique()
    recipient_count = df["nameDest"].nunique()

    expected_recipient_count = TOTAL_ACCOUNTS + MERCHANT_COUNT

    if sender_count != TOTAL_ACCOUNTS:
        errors.append(
            f"Expected {TOTAL_ACCOUNTS:,} sender accounts, "
            f"found {sender_count:,}."
        )

    if recipient_count != expected_recipient_count:
        errors.append(
            f"Expected {expected_recipient_count:,} recipient IDs, "
            f"found {recipient_count:,}."
        )

    if df["nameOrig"].eq(df["nameDest"]).any():
        errors.append(
            "Found transactions where sender and recipient are identical."
        )

    return errors


def check_sender_transaction_counts(df):
    """Check that each sender has the expected number of transactions."""

    sender_counts = df.groupby("nameOrig").size()

    invalid_senders = sender_counts[
        ~sender_counts.between(
            MIN_NORMAL_TRANSACTIONS,
            MAX_NORMAL_TRANSACTIONS,
        )
    ]

    if not invalid_senders.empty:
        return [
            f"{len(invalid_senders):,} senders have transaction "
            "counts outside the configured range."
        ]

    return []


def check_labels_and_metadata(df):
    """Validate ATO labels, scenario and dataset provenance."""

    errors = []

    if not df["isATO"].isin([0, 1]).all():
        errors.append("isATO must contain only 0 or 1.")

    if df["isATO"].ne(0).any():
        errors.append(
            "Normal history contains transactions with non-zero ATO labels."
        )

    if not df["ato_scenario"].eq("normal_history").all():
        errors.append(
            "Unexpected scenario found in normal history."
        )

    if not df["dataset_source"].eq("synthetic").all():
        errors.append(
            "Unexpected dataset source value."
        )

    if not df["account_compromised"].isin([0, 1]).all():
        errors.append(
            "account_compromised must contain only 0 or 1."
        )

    compromised_accounts = (
        df.loc[
            df["account_compromised"] == 1,
            "nameOrig",
        ].nunique()
    )

    if compromised_accounts != COMPROMISED_ACCOUNT_COUNT:
        errors.append(
            f"Expected {COMPROMISED_ACCOUNT_COUNT:,} future compromised "
            f"accounts, found {compromised_accounts:,}."
        )

    return errors


def check_chronological_order(df):
    """Ensure transactions are sorted by step and event sequence."""

    expected = df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )

    if not expected[["step", "event_sequence"]].reset_index(
        drop=True
    ).equals(
        df[["step", "event_sequence"]].reset_index(drop=True)
    ):
        return [
            "Transactions are not sorted by (step, event_sequence)."
        ]

    return []



def check_balance_consistency(df):
    """
    Validate balance arithmetic and account balance continuity.

    Tracks the latest balance of every account, whether it
    appears as a sender or recipient.
    """

    errors = []
    current_balances = {}

    for row in df.itertuples(index=False):

        sender = row.nameOrig
        recipient = row.nameDest

        # Check sender balance continuity
        if sender in current_balances:

            previous_balance = current_balances[sender]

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

            previous_balance = current_balances[recipient]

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

    return errors


def validate_normal_history(df):
    """Run all normal history validation checks."""

    errors = []

    # Check columns first because later checks depend on them
    errors.extend(check_required_columns(df))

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

    for check in validation_checks:
        errors.extend(check(df))

    return errors


def main():
    """Load and validate the generated normal history dataset."""

    print("=" * 60)
    print("TRUSTFLOW - NORMAL HISTORY VALIDATION")
    print("=" * 60)

    try:
        df = pd.read_csv(NORMAL_HISTORY_FILE)

    except FileNotFoundError:
        print("\nERROR: Normal history CSV was not found.")
        print(f"Expected location: {NORMAL_HISTORY_FILE}")
        raise SystemExit(1)

    print(f"\nLoaded transactions: {len(df):,}")

    errors = validate_normal_history(df)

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


if __name__ == "__main__":
    main()
