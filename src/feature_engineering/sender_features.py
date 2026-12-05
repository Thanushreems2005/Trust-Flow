
"""Calculate historical and amount-deviation features for senders."""

from collections import defaultdict
from statistics import median
import math

import pandas as pd


REQUIRED_COLUMNS = {
    "step",
    "amount",
    "nameOrig",
}


def validate_transactions(transactions: pd.DataFrame) -> None:
    """Validate the input transaction dataset."""

    missing_columns = REQUIRED_COLUMNS - set(transactions.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if transactions.empty:
        raise ValueError("The transaction dataset is empty.")

    required_data = transactions[
        ["step", "amount", "nameOrig"]
    ]

    if required_data.isnull().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if not pd.api.types.is_numeric_dtype(transactions["step"]):
        raise TypeError("'step' must be numeric.")

    if not pd.api.types.is_numeric_dtype(transactions["amount"]):
        raise TypeError("'amount' must be numeric.")

    # Hourly steps must be finite whole numbers.
    for step in transactions["step"]:

        if not math.isfinite(float(step)):
            raise ValueError("'step' must contain finite values.")

        if not float(step).is_integer():
            raise ValueError(
                "'step' must contain whole-number hourly steps."
            )

    # Transaction amounts must be finite and positive.
    for amount in transactions["amount"]:

        if not math.isfinite(float(amount)):
            raise ValueError(
                "Transaction amounts must be finite."
            )

        if amount <= 0:
            raise ValueError(
                "Transaction amounts must be positive."
            )

    # Sender IDs must be non-empty strings.
    if not transactions["nameOrig"].map(
        lambda sender: isinstance(sender, str)
        and bool(sender.strip())
    ).all():
        raise ValueError(
            "Sender identifiers must be non-empty strings."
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


def build_sender_historical_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate sender behavioural features using only past transactions.

    Processing rules:
    1. Transactions are sorted by step and event_sequence when available.
    2. Stable input order breaks ties when event_sequence is unavailable.
    3. Historical features are calculated before updating sender history.
    4. The input DataFrame is not modified.

    Returns:
        A DataFrame in original input row order containing the original
        transaction columns and eight sender behavioural features.
    """

    # 1. Validate input.
    validate_transactions(transactions)

    # 2. Sort a copy for calculations, retaining positions for restoration.
    row_positions = _chronological_row_positions(transactions)
    result = transactions.iloc[row_positions].copy().reset_index(drop=True)

    # 3. Maintain independent history for each sender.
    sender_history = defaultdict(list)

    previous_counts = []
    previous_totals = []
    previous_averages = []
    previous_medians = []
    previous_maximums = []

    # 4. Calculate historical features.
    for row in result.itertuples(index=False):

        sender = row.nameOrig
        current_amount = float(row.amount)

        previous_amounts = sender_history[sender]

        previous_count = len(previous_amounts)

        if previous_count == 0:

            previous_total = 0.0
            previous_average = float("nan")
            previous_median = float("nan")
            previous_maximum = float("nan")

        else:

            previous_total = sum(previous_amounts)

            previous_average = (
                previous_total / previous_count
            )

            previous_median = median(previous_amounts)

            previous_maximum = max(previous_amounts)

        # Save the features before updating history.
        previous_counts.append(previous_count)
        previous_totals.append(previous_total)
        previous_averages.append(previous_average)
        previous_medians.append(previous_median)
        previous_maximums.append(previous_maximum)

        # Add the current transaction after feature calculation.
        sender_history[sender].append(current_amount)

    # 5. Attach historical features.
    result["sender_previous_count"] = previous_counts

    result["sender_previous_total_amount"] = previous_totals

    result["sender_previous_average_amount"] = previous_averages

    result["sender_previous_median_amount"] = previous_medians

    result["sender_previous_max_amount"] = previous_maximums

    # 6. Calculate amount-deviation features.
    result["sender_amount_to_average_ratio"] = (
        result["amount"]
        / result["sender_previous_average_amount"]
    )

    result["sender_amount_to_median_ratio"] = (
        result["amount"]
        / result["sender_previous_median_amount"]
    )

    result["sender_amount_exceeds_max"] = (
        (
            result["sender_previous_max_amount"].notna()
        )
        & (
            result["amount"]
            > result["sender_previous_max_amount"]
        )
    ).astype("int64")

    restore_positions = sorted(
        range(len(row_positions)),
        key=row_positions.__getitem__,
    )
    return result.iloc[restore_positions].reset_index(drop=True)
