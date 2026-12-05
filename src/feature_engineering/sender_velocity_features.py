
"""Calculate rolling sender transaction velocity features."""

from collections import defaultdict, deque
import math

import pandas as pd


REQUIRED_COLUMNS = {
    "step",
    "amount",
    "nameOrig",
}

WINDOWS = {
    1: "1h",
    6: "6h",
    24: "24h",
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

    for step in transactions["step"]:
        if not math.isfinite(float(step)):
            raise ValueError("'step' must contain finite values.")

        if not float(step).is_integer():
            raise ValueError(
                "'step' must contain whole-number hourly steps."
            )

    for amount in transactions["amount"]:
        if not math.isfinite(float(amount)):
            raise ValueError(
                "'amount' must contain finite values."
            )

        if amount <= 0:
            raise ValueError(
                "Transaction amounts must be positive."
            )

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


def build_sender_velocity_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate previous transaction counts and amounts
    within rolling 1-hour, 6-hour and 24-hour windows.

    Rules:
    1. Process transactions by step and event_sequence when available.
    2. Use stable input order within a step when event_sequence is absent.
    3. Exclude the current transaction from its own features.
    4. Keep each sender's history independent.
    5. Use only the previous 24 hours of history.
    6. Return rows in their original input order.
    """

    # 1. Validate input
    validate_transactions(transactions)

    # 2. Sort a copy for calculations and retain input positions.
    row_positions = _chronological_row_positions(transactions)
    result = transactions.iloc[row_positions].copy().reset_index(drop=True)

    # 3. Store previous transactions separately for each sender.
    # Each entry contains: (step, amount)
    sender_history = defaultdict(deque)

    # 4. Prepare lists for the six output features
    feature_values = {
        f"sender_previous_count_{label}": []
        for label in WINDOWS.values()
    }

    feature_values.update({
        f"sender_previous_amount_{label}": []
        for label in WINDOWS.values()
    })

    # 5. Process transactions one by one
    for row in result.itertuples(index=False):

        current_step = int(row.step)
        current_amount = float(row.amount)
        sender = row.nameOrig

        history = sender_history[sender]

        # Keep only history from the previous 24-hour window.
        earliest_24h_step = current_step - 23

        while (
            history
            and history[0][0] < earliest_24h_step
        ):
            history.popleft()

        # 6. Calculate each window using previous transactions
        for hours, label in WINDOWS.items():

            earliest_step = current_step - hours + 1

            previous_transactions = [
                amount
                for step, amount in history
                if step >= earliest_step
            ]

            previous_count = len(previous_transactions)
            previous_amount = sum(previous_transactions)

            feature_values[
                f"sender_previous_count_{label}"
            ].append(previous_count)

            feature_values[
                f"sender_previous_amount_{label}"
            ].append(previous_amount)

        # 7. Add current transaction AFTER feature calculation.
        # It becomes available to future transactions.
        history.append(
            (current_step, current_amount)
        )

    # 8. Attach all six features to the result
    for feature_name, values in feature_values.items():
        result[feature_name] = values

    restore_positions = sorted(
        range(len(row_positions)),
        key=row_positions.__getitem__,
    )
    return result.iloc[restore_positions].reset_index(drop=True)
