"""Generate sender transaction-type behavioural features."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_ato_transactions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

OUTPUT_FILE = OUTPUT_DIR / "sender_transaction_type_features.csv"

REQUIRED_COLUMNS = {
    "step",
    "type",
    "nameOrig",
}

TRANSACTION_TYPES = (
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
)

FEATURE_COLUMNS = [
    "sender_previous_payment_count",
    "sender_previous_transfer_count",
    "sender_previous_cash_out_count",
    "sender_previous_debit_count",
    "sender_transaction_type_unseen",
    "sender_transaction_type_frequency",
]

TYPE_FEATURE_MAP = {
    "PAYMENT": "sender_previous_payment_count",
    "TRANSFER": "sender_previous_transfer_count",
    "CASH_OUT": "sender_previous_cash_out_count",
    "DEBIT": "sender_previous_debit_count",
}


# --------------------------------------------------
# 2. Input validation
# --------------------------------------------------

def validate_transactions(transactions: pd.DataFrame) -> None:
    """Validate transaction data before feature engineering."""

    if not isinstance(transactions, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if transactions.empty:
        raise ValueError("Transaction dataset is empty.")

    missing_columns = REQUIRED_COLUMNS - set(transactions.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if transactions[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required columns contain missing values.")

    numeric_steps = pd.to_numeric(
        transactions["step"],
        errors="coerce",
    )

    if numeric_steps.isnull().any():
        raise ValueError("Step values must be numeric.")

    if not np.isfinite(numeric_steps.to_numpy(dtype=float)).all():
        raise ValueError("Step values must be finite.")

    if (numeric_steps % 1 != 0).any():
        raise ValueError("Step values must be whole numbers.")

    if (numeric_steps < 0).any():
        raise ValueError("Step values cannot be negative.")

    if not transactions["nameOrig"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Sender IDs must be non-empty strings.")

    if not transactions["type"].isin(TRANSACTION_TYPES).all():
        invalid_types = sorted(
            set(transactions["type"]) - set(TRANSACTION_TYPES)
        )

        raise ValueError(
            f"Unsupported transaction types: {invalid_types}"
        )

    existing_features = set(FEATURE_COLUMNS) & set(transactions.columns)

    if existing_features:
        raise ValueError(
            "Input already contains feature columns: "
            f"{sorted(existing_features)}"
        )


def _chronological_row_positions(
    transactions: pd.DataFrame,
) -> list[int]:
    """Return row positions ordered by time and event sequence."""

    sort_data = pd.DataFrame({
        "_step": transactions["step"].to_numpy(),
        "_row_position": range(len(transactions)),
    })
    sort_columns = ["_step"]

    if "event_sequence" in transactions.columns:
        sequence = transactions["event_sequence"]
        if (
            pd.api.types.is_bool_dtype(sequence.dtype)
            or not pd.api.types.is_numeric_dtype(sequence.dtype)
        ):
            raise TypeError("'event_sequence' must be numeric.")
        if sequence.isnull().any():
            raise ValueError("'event_sequence' cannot contain missing values.")
        if sequence.duplicated().any():
            raise ValueError("'event_sequence' values must be unique.")

        for value in sequence:
            numeric_value = float(value)
            if (
                not np.isfinite(numeric_value)
                or numeric_value <= 0
                or not numeric_value.is_integer()
            ):
                raise ValueError(
                    "'event_sequence' must contain positive whole numbers."
                )

        sort_data["_event_sequence"] = sequence.to_numpy()
        sort_columns.append("_event_sequence")

    sort_columns.append("_row_position")
    return sort_data.sort_values(
        by=sort_columns,
        kind="mergesort",
    )["_row_position"].tolist()


# --------------------------------------------------
# 3. Feature engineering
# --------------------------------------------------

def build_sender_transaction_type_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical transaction-type features for each sender.

    Only transactions appearing before the current transaction in
    (step, event_sequence) order are included when event_sequence exists;
    otherwise stable input order breaks same-step ties.
    """

    validate_transactions(transactions)

    row_positions = _chronological_row_positions(transactions)
    result = transactions.iloc[row_positions].copy().reset_index(drop=True)

    # Store historical transaction-type counts separately
    # for each sender.
    sender_type_counts = defaultdict(
        lambda: {
            transaction_type: 0
            for transaction_type in TRANSACTION_TYPES
        }
    )

    feature_records = []

    for row in result.itertuples(index=False):

        sender_id = row.nameOrig
        transaction_type = row.type

        historical_counts = sender_type_counts[sender_id]

        total_previous_transactions = sum(
            historical_counts.values()
        )

        current_type_previous_count = historical_counts[
            transaction_type
        ]

        # Historical counts for all four transaction types.
        features = {
            TYPE_FEATURE_MAP[known_type]: historical_counts[known_type]
            for known_type in TRANSACTION_TYPES
        }

        # 1 means this sender has never used this transaction type.
        features["sender_transaction_type_unseen"] = int(
            current_type_previous_count == 0
        )

        # Frequency of the current transaction type in the
        # sender's previous transactions.
        if total_previous_transactions == 0:
            features["sender_transaction_type_frequency"] = 0.0
        else:
            features["sender_transaction_type_frequency"] = (
                current_type_previous_count
                / total_previous_transactions
            )

        feature_records.append(features)

        # Update history only AFTER calculating current features.
        # This prevents the current transaction from leaking
        # into its own historical features.
        historical_counts[transaction_type] += 1

    feature_frame = pd.DataFrame(
        feature_records,
        index=result.index,
    )

    result[FEATURE_COLUMNS] = feature_frame[FEATURE_COLUMNS]

    restore_positions = sorted(
        range(len(row_positions)),
        key=row_positions.__getitem__,
    )
    return result.iloc[restore_positions].reset_index(drop=True)


# --------------------------------------------------
# 4. Run feature engineering on the full dataset
# --------------------------------------------------

def main() -> None:
    """Load data, generate features, and save the output."""

    print("Loading synthetic transactions...")

    transactions = pd.read_csv(INPUT_FILE)

    print(f"Loaded {len(transactions):,} transactions")

    print("\nGenerating sender transaction-type features...")

    result = build_sender_transaction_type_features(transactions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature engineering completed.")
    print(f"Total transactions: {len(result):,}")

    print("\nMissing values:")
    print(result[FEATURE_COLUMNS].isnull().sum().to_string())

    if "ato_scenario" in result.columns:
        print("\nScenario comparison:")

        print(
            result.groupby("ato_scenario")[FEATURE_COLUMNS]
            .mean()
            .round(3)
            .to_string()
        )

    print(f"\nSaved output to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()