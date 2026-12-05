
"""Calculate historical recipient transaction velocity features."""

from collections import defaultdict, deque
import math
from pathlib import Path

import pandas as pd


# Resolve input and output paths from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_ato_transactions.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_FILE = OUTPUT_DIR / "recipient_velocity_features.csv"


REQUIRED_COLUMNS = {
    "step",
    "amount",
    "nameOrig",
    "nameDest",
}


def validate_transactions(transactions: pd.DataFrame) -> None:
    """Validate the transaction dataset before feature engineering."""

    # Check required columns
    missing_columns = REQUIRED_COLUMNS - set(transactions.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Check empty dataset
    if transactions.empty:
        raise ValueError("The transaction dataset is empty.")

    required_data = transactions[
        ["step", "amount", "nameOrig", "nameDest"]
    ]

    # Check missing values
    if required_data.isnull().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    # Check numeric columns
    if not pd.api.types.is_numeric_dtype(transactions["step"]):
        raise TypeError("'step' must be numeric.")

    if not pd.api.types.is_numeric_dtype(transactions["amount"]):
        raise TypeError("'amount' must be numeric.")

    # Check valid hourly steps
    if not transactions["step"].map(
        lambda value: math.isfinite(float(value))
        and float(value).is_integer()
    ).all():
        raise ValueError(
            "'step' must contain finite whole-number hourly steps."
        )

    # Check valid transaction amounts
    if not transactions["amount"].map(
        lambda value: math.isfinite(float(value))
        and float(value) > 0
    ).all():
        raise ValueError(
            "Transaction amounts must be finite and positive."
        )

    # Check sender and recipient IDs
    for column in ["nameOrig", "nameDest"]:

        if not transactions[column].map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
        ).all():

            raise ValueError(
                f"'{column}' must contain non-empty strings."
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
                not math.isfinite(numeric_value)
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


def build_recipient_velocity_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate previous incoming transaction counts and amounts
    for each recipient across 1-hour, 6-hour and 24-hour windows.

    Features:
    - recipient_previous_count_1h
    - recipient_previous_count_6h
    - recipient_previous_count_24h
    - recipient_previous_amount_1h
    - recipient_previous_amount_6h
    - recipient_previous_amount_24h

    Only transactions preceding the current transaction
    are included in the historical calculations.

    Transactions within the same step follow event_sequence when present,
    otherwise stable input order. Output rows retain the original input order.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    validate_transactions(transactions)

    # --------------------------------------------------
    # 2. Sort transactions chronologically
    # --------------------------------------------------

    row_positions = _chronological_row_positions(transactions)
    result = transactions.iloc[row_positions].copy().reset_index(drop=True)

    # --------------------------------------------------
    # 3. Maintain independent recipient histories
    # --------------------------------------------------

    recipient_history = defaultdict(deque)

    # Each entry in a recipient's deque contains:
    # (step, transaction_amount)

    # --------------------------------------------------
    # 4. Store generated feature values
    # --------------------------------------------------

    previous_counts_1h = []
    previous_counts_6h = []
    previous_counts_24h = []

    previous_amounts_1h = []
    previous_amounts_6h = []
    previous_amounts_24h = []

    # --------------------------------------------------
    # 5. Process transactions chronologically
    # --------------------------------------------------

    for row in result.itertuples(index=False):

        recipient = row.nameDest
        current_step = int(row.step)
        current_amount = float(row.amount)

        history = recipient_history[recipient]

        # Remove transactions outside the 24-hour window.
        # A 24-hour window includes current_step - 23
        # through current_step.

        oldest_valid_step = current_step - 23

        while (
            history
            and history[0][0] < oldest_valid_step
        ):
            history.popleft()

        # Calculate the lower boundary of each window.

        one_hour_start = current_step

        six_hour_start = current_step - 5

        twenty_four_hour_start = current_step - 23

        # Calculate previous transaction counts and amounts.
        # The current transaction has NOT been added yet.

        count_1h = 0
        amount_1h = 0.0

        count_6h = 0
        amount_6h = 0.0

        count_24h = len(history)
        amount_24h = sum(
            transaction_amount
            for _, transaction_amount in history
        )

        for previous_step, previous_amount in history:

            # Previous transactions in the current hourly step
            if previous_step >= one_hour_start:

                count_1h += 1
                amount_1h += previous_amount

            # Previous transactions in the last six steps
            if previous_step >= six_hour_start:

                count_6h += 1
                amount_6h += previous_amount

        # Store the calculated features.

        previous_counts_1h.append(count_1h)
        previous_counts_6h.append(count_6h)
        previous_counts_24h.append(count_24h)

        previous_amounts_1h.append(amount_1h)
        previous_amounts_6h.append(amount_6h)
        previous_amounts_24h.append(amount_24h)

        # IMPORTANT:
        # Add the current transaction only AFTER calculating
        # all its historical features.

        history.append(
            (current_step, current_amount)
        )

    # --------------------------------------------------
    # 6. Attach features to the result
    # --------------------------------------------------

    result["recipient_previous_count_1h"] = previous_counts_1h

    result["recipient_previous_count_6h"] = previous_counts_6h

    result["recipient_previous_count_24h"] = previous_counts_24h

    result["recipient_previous_amount_1h"] = previous_amounts_1h

    result["recipient_previous_amount_6h"] = previous_amounts_6h

    result["recipient_previous_amount_24h"] = previous_amounts_24h

    restore_positions = sorted(
        range(len(row_positions)),
        key=row_positions.__getitem__,
    )
    return result.iloc[restore_positions].reset_index(drop=True)


def main() -> None:
    """Load transactions, generate recipient velocity features, and save them."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    transactions = pd.read_csv(INPUT_FILE)
    print(f"Loaded transactions: {len(transactions):,}")

    result = build_recipient_velocity_features(transactions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print(
        "Generated recipient velocity features and saved "
        f"{len(result):,} rows to:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
