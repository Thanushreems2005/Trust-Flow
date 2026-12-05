
"""Calculate historical recipient behaviour features."""

from collections import defaultdict
import math

import pandas as pd


REQUIRED_COLUMNS = {
    "step",
    "amount",
    "nameOrig",
    "nameDest",
}


def validate_transactions(transactions: pd.DataFrame) -> None:
    """Validate the input transaction dataset."""

    # 1. Check required columns.
    missing_columns = REQUIRED_COLUMNS - set(transactions.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # 2. Reject empty datasets.
    if transactions.empty:
        raise ValueError("The transaction dataset is empty.")

    # 3. Check missing values.
    required_data = transactions[
        ["step", "amount", "nameOrig", "nameDest"]
    ]

    if required_data.isnull().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    # 4. Check numeric columns.
    if not pd.api.types.is_numeric_dtype(transactions["step"]):
        raise TypeError("'step' must be numeric.")

    if not pd.api.types.is_numeric_dtype(transactions["amount"]):
        raise TypeError("'amount' must be numeric.")

    # 5. Steps must be finite whole numbers.
    for step in transactions["step"]:

        if not math.isfinite(float(step)):
            raise ValueError(
                "'step' must contain finite values."
            )

        if not float(step).is_integer():
            raise ValueError(
                "'step' must contain whole-number hourly steps."
            )

    # 6. Amounts must be finite and positive.
    for amount in transactions["amount"]:

        if not math.isfinite(float(amount)):
            raise ValueError(
                "Transaction amounts must be finite."
            )

        if amount <= 0:
            raise ValueError(
                "Transaction amounts must be positive."
            )

    # 7. Sender and recipient IDs must be non-empty strings.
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


def build_recipient_historical_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate historical incoming transaction features.

    Features:
    - recipient_previous_count
    - recipient_previous_total_amount
    - recipient_previous_average_amount
    - recipient_previous_unique_senders

    Only transactions preceding the current transaction
    are included in historical calculations.
    """

    # 1. Validate input.
    validate_transactions(transactions)

    # 2. Sort a copy for calculations and retain input positions.
    row_positions = _chronological_row_positions(transactions)
    result = transactions.iloc[row_positions].copy().reset_index(drop=True)

    # 3. Maintain independent history for every recipient.
    recipient_amounts = defaultdict(list)
    recipient_senders = defaultdict(set)

    # 4. Prepare feature storage.
    previous_counts = []
    previous_totals = []
    previous_averages = []
    previous_unique_senders = []

    # 5. Process transactions chronologically.
    for row in result.itertuples(index=False):

        recipient = row.nameDest
        sender = row.nameOrig
        current_amount = float(row.amount)

        # Retrieve this recipient's previous history.
        amounts = recipient_amounts[recipient]
        senders = recipient_senders[recipient]

        # Calculate historical features BEFORE updating history.
        previous_count = len(amounts)
        previous_total = sum(amounts)

        if previous_count == 0:
            previous_average = float("nan")

        else:
            previous_average = (
                previous_total / previous_count
            )

        previous_unique_sender_count = len(senders)

        # Store calculated features.
        previous_counts.append(previous_count)
        previous_totals.append(previous_total)
        previous_averages.append(previous_average)

        previous_unique_senders.append(
            previous_unique_sender_count
        )

        # Update recipient history AFTER feature calculation.
        amounts.append(current_amount)
        senders.add(sender)

    # 6. Attach features to the result.
    result["recipient_previous_count"] = previous_counts

    result["recipient_previous_total_amount"] = previous_totals

    result["recipient_previous_average_amount"] = (
        previous_averages
    )

    result["recipient_previous_unique_senders"] = (
        previous_unique_senders
    )

    restore_positions = sorted(
        range(len(row_positions)),
        key=row_positions.__getitem__,
    )
    return result.iloc[restore_positions].reset_index(drop=True)
