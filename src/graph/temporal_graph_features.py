
from pathlib import Path

import pandas as pd


# =========================================================
# 1. DATASET LOADING
# =========================================================

def get_dataset_path():
    """Return the path to the original PaySim dataset."""

    project_root = Path(__file__).resolve().parents[2]

    return (
        project_root
        / "data"
        / "raw"
        / "PS_20174392719_1491204439457_log.csv"
    )


def load_transactions(nrows=None):
    """
    Load the required PaySim transaction columns.

    nrows=None loads the complete dataset.
    nrows=100000 loads the first 100,000 rows.
    """

    dataset_path = get_dataset_path()

    required_columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud",
    ]

    transactions = pd.read_csv(
        dataset_path,
        usecols=required_columns,
        nrows=nrows,
    )

    print(f"Transactions loaded: {len(transactions)}")

    return transactions


# =========================================================
# 2. SENDER HISTORICAL FEATURES
# =========================================================

def calculate_sender_history_features(transactions):
    """
    Calculate historical sender behaviour.

    Features:
        sender_previous_count
        sender_previous_total_amount
        sender_previous_average_amount

    Only strictly earlier steps are considered.
    Transactions within the same step are not treated
    as historical transactions.
    """

    data = transactions.copy()

    data["_temporal_row_id"] = range(len(data))

    # Aggregate sender activity within each step.
    sender_step = (
        data.groupby(
            ["nameOrig", "step"],
            as_index=False,
            sort=False,
        )
        .agg(
            step_transaction_count=("amount", "count"),
            step_total_amount=("amount", "sum"),
        )
        .sort_values(
            ["nameOrig", "step"],
            kind="stable",
        )
    )

    # Calculate cumulative transaction counts.
    sender_step["cumulative_count"] = (
        sender_step.groupby("nameOrig")[
            "step_transaction_count"
        ].cumsum()
    )

    # Calculate cumulative transaction amounts.
    sender_step["cumulative_amount"] = (
        sender_step.groupby("nameOrig")[
            "step_total_amount"
        ].cumsum()
    )

    # Exclude the current step.
    sender_step["sender_previous_count"] = (
        sender_step["cumulative_count"]
        - sender_step["step_transaction_count"]
    )

    sender_step["sender_previous_total_amount"] = (
        sender_step["cumulative_amount"]
        - sender_step["step_total_amount"]
    )

    # Calculate historical average amount.
    previous_count = sender_step["sender_previous_count"]

    sender_step["sender_previous_average_amount"] = (
        sender_step["sender_previous_total_amount"]
        / previous_count.where(previous_count != 0)
    ).fillna(0)

    # Keep required sender features.
    sender_history = sender_step[
        [
            "nameOrig",
            "step",
            "sender_previous_count",
            "sender_previous_total_amount",
            "sender_previous_average_amount",
        ]
    ]

    # Attach sender history to original transactions.
    result = data.merge(
        sender_history,
        on=["nameOrig", "step"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    # Restore original transaction order.
    result = (
        result.sort_values("_temporal_row_id", kind="stable")
        .drop(columns="_temporal_row_id")
        .reset_index(drop=True)
    )

    return result


# =========================================================
# 3. RECIPIENT HISTORICAL FEATURES
# =========================================================

def calculate_recipient_history_features(transactions):
    """
    Calculate historical recipient/destination behaviour.

    Features:
        recipient_previous_count
        recipient_previous_total_amount
        recipient_previous_average_amount
        recipient_previous_unique_senders

    Only strictly earlier steps are considered.
    """

    data = transactions.copy()

    data["_temporal_row_id"] = range(len(data))

    # -----------------------------------------------------
    # Aggregate recipient activity by step
    # -----------------------------------------------------

    recipient_step = (
        data.groupby(
            ["nameDest", "step"],
            as_index=False,
            sort=False,
        )
        .agg(
            step_transaction_count=("amount", "count"),
            step_total_amount=("amount", "sum"),
        )
        .sort_values(
            ["nameDest", "step"],
            kind="stable",
        )
    )

    # Calculate cumulative incoming transaction count.
    recipient_step["cumulative_count"] = (
        recipient_step.groupby("nameDest")[
            "step_transaction_count"
        ].cumsum()
    )

    # Calculate cumulative incoming transaction amount.
    recipient_step["cumulative_amount"] = (
        recipient_step.groupby("nameDest")[
            "step_total_amount"
        ].cumsum()
    )

    # Exclude current-step transactions.
    recipient_step["recipient_previous_count"] = (
        recipient_step["cumulative_count"]
        - recipient_step["step_transaction_count"]
    )

    recipient_step["recipient_previous_total_amount"] = (
        recipient_step["cumulative_amount"]
        - recipient_step["step_total_amount"]
    )

    # Calculate historical average incoming amount.
    previous_count = recipient_step["recipient_previous_count"]

    recipient_step["recipient_previous_average_amount"] = (
        recipient_step["recipient_previous_total_amount"]
        / previous_count.where(previous_count != 0)
    ).fillna(0)

    # -----------------------------------------------------
    # Calculate historical unique senders
    # -----------------------------------------------------

    # Find the first occurrence of each sender-recipient pair.
    #
    # A sender must only be counted once for a particular
    # recipient, even if the sender transacts with that
    # recipient again in a later step.

    first_pair_activity = (
        data.groupby(
            ["nameDest", "nameOrig"],
            as_index=False,
            sort=False,
        )
        .agg(
            first_seen_step=("step", "min")
        )
    )

    # Count new unique senders appearing in each step.
    new_sender_counts = (
        first_pair_activity.groupby(
            ["nameDest", "first_seen_step"],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "first_seen_step": "step",
                "size": "new_unique_senders",
            }
        )
    )

    # -----------------------------------------------------
    # Attach new sender counts to every recipient step
    # -----------------------------------------------------

    recipient_step = recipient_step.merge(
        new_sender_counts[
            [
                "nameDest",
                "step",
                "new_unique_senders",
            ]
        ],
        on=["nameDest", "step"],
        how="left",
        validate="one_to_one",
    )

    # A recipient may have no new unique senders in a step.
    # Such steps must contribute zero, not erase history.
    recipient_step["new_unique_senders"] = (
        recipient_step["new_unique_senders"]
        .fillna(0)
        .astype("int64")
    )

    # Ensure chronological order before cumulative calculation.
    recipient_step = recipient_step.sort_values(
        ["nameDest", "step"],
        kind="stable",
    )

    # Accumulate unique senders across all previous steps.
    recipient_step["cumulative_unique_senders"] = (
        recipient_step.groupby("nameDest")[
            "new_unique_senders"
        ].cumsum()
    )

    # Exclude senders first appearing in the current step.
    recipient_step["recipient_previous_unique_senders"] = (
        recipient_step["cumulative_unique_senders"]
        - recipient_step["new_unique_senders"]
    )

    # -----------------------------------------------------
    # Prepare recipient historical feature table
    # -----------------------------------------------------

    recipient_history = recipient_step[
        [
            "nameDest",
            "step",
            "recipient_previous_count",
            "recipient_previous_total_amount",
            "recipient_previous_average_amount",
            "recipient_previous_unique_senders",
        ]
    ]

    # Attach recipient history to original transactions.
    result = data.merge(
        recipient_history,
        on=["nameDest", "step"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    # Restore original transaction order.
    result = (
        result.sort_values("_temporal_row_id", kind="stable")
        .drop(columns="_temporal_row_id")
        .reset_index(drop=True)
    )

    return result


# =========================================================
# 4. COMBINED TEMPORAL FEATURE ENGINEERING
# =========================================================

def calculate_all_temporal_features(transactions):
    """
    Calculate all seven temporal historical features.
    """

    print("\nCalculating sender history features...")

    result = calculate_sender_history_features(transactions)

    print("Sender history features completed.")

    print("\nCalculating recipient history features...")

    result = calculate_recipient_history_features(result)

    print("Recipient history features completed.")

    return result


# =========================================================
# 5. DATASET TIME RANGE ANALYSIS
# =========================================================

def analyze_dataset_time_range(transactions):
    """Display the dataset's hourly step distribution."""

    print("\n===== DATASET TIME RANGE =====")

    print("First step:", transactions["step"].min())
    print("Last step:", transactions["step"].max())
    print("Unique steps:", transactions["step"].nunique())

    print("\nTransactions per step:")

    print(
        transactions["step"]
        .value_counts()
        .sort_index()
    )


# =========================================================
# 6. SENDER REPETITION ANALYSIS
# =========================================================

def analyze_sender_repetition(transactions):
    """Analyze repeated sender activity."""

    print("\n===== SENDER REPETITION ANALYSIS =====")

    sender_counts = transactions.groupby("nameOrig").size()

    repeated_senders = sender_counts[sender_counts > 1]

    sender_step_counts = (
        transactions.groupby("nameOrig")["step"].nunique()
    )

    senders_across_steps = sender_step_counts[
        sender_step_counts > 1
    ]

    print(
        "Senders with multiple transactions:",
        len(repeated_senders),
    )

    print(
        "Senders appearing across multiple steps:",
        len(senders_across_steps),
    )

    print("\nSample senders appearing across multiple steps:")

    if len(senders_across_steps) > 0:
        print(senders_across_steps.head(10))
    else:
        print("No senders found across multiple steps.")


# =========================================================
# 7. DISPLAY TEMPORAL FEATURES
# =========================================================

def display_temporal_features(transactions):
    """Display sample rows and feature summaries."""

    feature_columns = [
        "step",
        "nameOrig",
        "nameDest",
        "amount",
        "sender_previous_count",
        "sender_previous_total_amount",
        "sender_previous_average_amount",
        "recipient_previous_count",
        "recipient_previous_total_amount",
        "recipient_previous_average_amount",
        "recipient_previous_unique_senders",
    ]

    print("\n===== COMPLETE TEMPORAL FEATURES =====")

    print("\nFirst 20 rows:")

    print(
        transactions[feature_columns]
        .head(20)
        .to_string(index=False)
    )

    print("\n===== SENDER HISTORY SUMMARY =====")

    print(
        "Transactions with previous sender history:",
        (transactions["sender_previous_count"] > 0).sum(),
    )

    print(
        "Maximum previous sender transactions:",
        transactions["sender_previous_count"].max(),
    )

    print("\n===== RECIPIENT HISTORY SUMMARY =====")

    print(
        "Transactions with previous recipient history:",
        (transactions["recipient_previous_count"] > 0).sum(),
    )

    print(
        "Maximum previous recipient transactions:",
        transactions["recipient_previous_count"].max(),
    )

    print(
        "Maximum previous unique senders:",
        transactions["recipient_previous_unique_senders"].max(),
    )


# =========================================================
# 8. TEST TEMPORAL HISTORY FEATURES
# =========================================================

def test_temporal_history_features():
    """
    Test sender and recipient historical features
    with controlled transaction data.
    """

    print("\n===== TEST TEMPORAL HISTORY FEATURES =====")

    test_data = pd.DataFrame(
        {
            "step": [1, 1, 2, 4, 1, 3, 2, 3, 4],
            "nameOrig": [
                "A", "A", "A", "A",
                "B", "B", "C", "D", "A",
            ],
            "nameDest": [
                "R", "R", "R", "R",
                "R", "R", "R", "R", "R",
            ],
            "amount": [
                500, 1000, 2000, 3000,
                700, 900, 400, 600, 3500,
            ],
        }
    )

    result = calculate_all_temporal_features(test_data)

    # -----------------------------------------------------
    # Sender A at step 2
    # -----------------------------------------------------

    row = result[
        (result["nameOrig"] == "A")
        & (result["step"] == 2)
    ].iloc[0]

    assert row["sender_previous_count"] == 2
    assert row["sender_previous_total_amount"] == 1500
    assert row["sender_previous_average_amount"] == 750

    # -----------------------------------------------------
    # Sender A at step 4
    # -----------------------------------------------------

    row = result[
        (result["nameOrig"] == "A")
        & (result["step"] == 4)
    ].iloc[0]

    assert row["sender_previous_count"] == 3
    assert row["sender_previous_total_amount"] == 3500

    # -----------------------------------------------------
    # Sender B at step 3
    # -----------------------------------------------------

    row = result[
        (result["nameOrig"] == "B")
        & (result["step"] == 3)
    ].iloc[0]

    assert row["sender_previous_count"] == 1
    assert row["sender_previous_total_amount"] == 700
    assert row["sender_previous_average_amount"] == 700

    # -----------------------------------------------------
    # Recipient R at step 2
    # -----------------------------------------------------

    # Step 1:
    # A = 500
    # A = 1000
    # B = 700
    #
    # Count = 3
    # Amount = 2200
    # Unique senders = A and B = 2

    row = result[
        (result["nameOrig"] == "A")
        & (result["step"] == 2)
    ].iloc[0]

    assert row["recipient_previous_count"] == 3
    assert row["recipient_previous_total_amount"] == 2200

    assert abs(
        row["recipient_previous_average_amount"] - (2200 / 3)
    ) < 1e-9

    assert row["recipient_previous_unique_senders"] == 2

    # -----------------------------------------------------
    # Recipient R at step 3
    # -----------------------------------------------------

    # Steps 1 and 2:
    # Count = 3 + 2 = 5
    # Amount = 2200 + 2400 = 4600
    # Unique senders = A, B, C = 3

    row = result[
        (result["nameOrig"] == "B")
        & (result["step"] == 3)
    ].iloc[0]

    assert row["recipient_previous_count"] == 5
    assert row["recipient_previous_total_amount"] == 4600
    assert row["recipient_previous_average_amount"] == 920
    assert row["recipient_previous_unique_senders"] == 3

    # -----------------------------------------------------
    # Recipient R at step 4
    # -----------------------------------------------------

    # Steps 1, 2 and 3:
    # Count = 3 + 2 + 2 = 7
    # Amount = 2200 + 2400 + 1500 = 6100
    # Unique senders = A, B, C, D = 4
    #
    # No new sender appears at step 4.
    # Previous unique sender history must remain 4.

    row = result[
        (result["nameOrig"] == "A")
        & (result["step"] == 4)
    ].iloc[0]

    assert row["recipient_previous_count"] == 7
    assert row["recipient_previous_total_amount"] == 6100

    assert abs(
        row["recipient_previous_average_amount"] - (6100 / 7)
    ) < 1e-9

    assert row["recipient_previous_unique_senders"] == 4

    # -----------------------------------------------------
    # Verify same-step exclusion
    # -----------------------------------------------------

    step_one_rows = result[result["step"] == 1]

    assert (step_one_rows["sender_previous_count"] == 0).all()

    assert (step_one_rows["recipient_previous_count"] == 0).all()

    assert (
        step_one_rows["recipient_previous_unique_senders"] == 0
    ).all()

    # -----------------------------------------------------
    # Verify repeated sender-recipient pair
    # -----------------------------------------------------

    # Sender A already appeared for recipient R.
    # Its later transaction must not count A as new.

    row = result[
        (result["nameOrig"] == "A")
        & (result["step"] == 4)
    ].iloc[0]

    assert row["recipient_previous_unique_senders"] == 4

    # -----------------------------------------------------
    # Verify original row order is preserved
    # -----------------------------------------------------

    assert len(result) == len(test_data)

    assert result["amount"].tolist() == test_data["amount"].tolist()

    assert result["nameOrig"].tolist() == test_data["nameOrig"].tolist()

    print("\nAll sender assertions passed.")
    print("All recipient assertions passed.")
    print("Same-step exclusion test passed.")
    print("Repeated sender-recipient test passed.")
    print("Original row order test passed.")

    print("\nTemporal history test: PASSED")


# =========================================================
# 9. MAIN FUNCTION
# =========================================================

def main():
    """Execute temporal feature engineering."""

    print("===== TEMPORAL GRAPH FEATURE ENGINEERING =====")

    # Run controlled tests first.
    test_temporal_history_features()

    # Load a sample of PaySim.
    transactions = load_transactions(nrows=100000)

    # Analyze the dataset time range.
    analyze_dataset_time_range(transactions)

    # Analyze sender repetition.
    analyze_sender_repetition(transactions)

    # Calculate all seven temporal features.
    transactions = calculate_all_temporal_features(
        transactions
    )

    # Display the results.
    display_temporal_features(transactions)

    print("\n===== TEMPORAL FEATURE ENGINEERING COMPLETED =====")


if __name__ == "__main__":
    main()
