
"""Validate historical and amount-deviation sender features."""

import pandas as pd

from src.feature_engineering.sender_features import (
    build_sender_historical_features,
)


def test_sender_historical_features():
    """Test historical features and amount-deviation calculations."""

    # -----------------------------------------------------
    # 1. Create controlled transaction data
    # -----------------------------------------------------

    transactions = pd.DataFrame(
        [
            # Deliberately placed first in the input.
            # It must be processed last because step = 2.
            {
                "transaction_id": "A3",
                "step": 2,
                "event_sequence": 4,
                "nameOrig": "A",
                "amount": 3000.0,
            },

            # Second transaction for sender A, same step.
            {
                "transaction_id": "A2",
                "step": 1,
                "event_sequence": 3,
                "nameOrig": "A",
                "amount": 2000.0,
            },

            # Sender B has an independent history.
            {
                "transaction_id": "B1",
                "step": 1,
                "event_sequence": 1,
                "nameOrig": "B",
                "amount": 500.0,
            },

            # First transaction for sender A.
            {
                "transaction_id": "A1",
                "step": 1,
                "event_sequence": 2,
                "nameOrig": "A",
                "amount": 1000.0,
            },
        ]
    )

    # Keep a copy to check that the function does not
    # modify the original DataFrame.
    original_transactions = transactions.copy(deep=True)

    # -----------------------------------------------------
    # 2. Generate features
    # -----------------------------------------------------

    result = build_sender_historical_features(transactions)

    # -----------------------------------------------------
    # 3. Output rows retain the deliberately shuffled input order.
    # -----------------------------------------------------

    assert result["transaction_id"].tolist() == (
        transactions["transaction_id"].tolist()
    )

    print("PASS - Original input row order preserved")

    # -----------------------------------------------------
    # 4. Select sender A's transactions
    # -----------------------------------------------------

    sender_a = result.set_index("transaction_id")
    first_a = sender_a.loc["A1"]
    second_a = sender_a.loc["A2"]
    third_a = sender_a.loc["A3"]

    # -----------------------------------------------------
    # 5. Check first transaction for sender A
    # -----------------------------------------------------

    assert first_a["sender_previous_count"] == 0

    assert first_a["sender_previous_total_amount"] == 0.0

    assert pd.isna(
        first_a["sender_previous_average_amount"]
    )

    assert pd.isna(
        first_a["sender_previous_median_amount"]
    )

    assert pd.isna(
        first_a["sender_previous_max_amount"]
    )

    print("PASS - First transaction has no historical baseline")

    # -----------------------------------------------------
    # 6. Check second transaction for sender A
    # -----------------------------------------------------

    # Current amount = 2000
    # Previous amounts = [1000]

    assert second_a["sender_previous_count"] == 1

    assert second_a["sender_previous_total_amount"] == 1000.0

    assert second_a["sender_previous_average_amount"] == 1000.0

    assert second_a["sender_previous_median_amount"] == 1000.0

    assert second_a["sender_previous_max_amount"] == 1000.0

    print("PASS - Historical count, total, average, median and maximum")

    # -----------------------------------------------------
    # 7. Check third transaction for sender A
    # -----------------------------------------------------

    # Current amount = 3000
    # Previous amounts = [1000, 2000]

    assert third_a["sender_previous_count"] == 2

    assert third_a["sender_previous_total_amount"] == 3000.0

    assert third_a["sender_previous_average_amount"] == 1500.0

    assert third_a["sender_previous_median_amount"] == 1500.0

    assert third_a["sender_previous_max_amount"] == 2000.0

    print("PASS - Third transaction historical calculations")

    # -----------------------------------------------------
    # 8. Check sender isolation
    # -----------------------------------------------------

    first_b = result.set_index("transaction_id").loc["B1"]

    assert first_b["sender_previous_count"] == 0

    assert first_b["sender_previous_total_amount"] == 0.0

    assert pd.isna(
        first_b["sender_previous_average_amount"]
    )

    print("PASS - Sender histories remain independent")

    # -----------------------------------------------------
    # 9. Check amount-to-average ratio
    # -----------------------------------------------------

    # Current amount = 3000
    # Historical average = 1500
    # Expected ratio = 2

    assert third_a["sender_amount_to_average_ratio"] == 2.0

    # For sender A's second transaction:
    # Current amount = 2000
    # Historical average = 1000
    # Expected ratio = 2

    assert second_a["sender_amount_to_average_ratio"] == 2.0

    print("PASS - Amount-to-average ratio")

    # -----------------------------------------------------
    # 10. Check amount-to-median ratio
    # -----------------------------------------------------

    assert third_a["sender_amount_to_median_ratio"] == 2.0

    assert second_a["sender_amount_to_median_ratio"] == 2.0

    print("PASS - Amount-to-median ratio")

    # -----------------------------------------------------
    # 11. Check historical maximum comparison
    # -----------------------------------------------------

    # 3000 exceeds the previous maximum of 2000.
    assert third_a["sender_amount_exceeds_max"] == 1

    # 2000 exceeds the previous maximum of 1000.
    assert second_a["sender_amount_exceeds_max"] == 1

    # First transaction has no previous maximum.
    assert first_a["sender_amount_exceeds_max"] == 0

    print("PASS - Historical maximum comparison")

    # -----------------------------------------------------
    # 12. Check no current-transaction leakage
    # -----------------------------------------------------

    # The third transaction's historical total must be
    # 1000 + 2000, not 1000 + 2000 + 3000.

    assert third_a["sender_previous_total_amount"] == 3000.0

    assert third_a["sender_previous_total_amount"] != 6000.0

    print("PASS - No current-transaction leakage")

    # -----------------------------------------------------
    # 13. Check original DataFrame was not modified
    # -----------------------------------------------------

    pd.testing.assert_frame_equal(
        transactions,
        original_transactions,
    )

    print("PASS - Original input DataFrame remains unchanged")

    # Without event_sequence, stable input order resolves same-step ties.
    fallback = transactions.drop(columns=["event_sequence"])
    fallback_result = build_sender_historical_features(fallback)
    fallback_by_id = fallback_result.set_index("transaction_id")

    assert fallback_result["transaction_id"].tolist() == (
        fallback["transaction_id"].tolist()
    )
    assert fallback_by_id.loc["A2", "sender_previous_count"] == 0
    assert fallback_by_id.loc[
        "A1",
        "sender_previous_total_amount",
    ] == 2000.0

    print("PASS - Stable-step fallback and original row order")

    print("\nAll sender feature tests passed.")


def test_invalid_inputs():
    """Check that invalid datasets are rejected."""

    # Missing required column.
    missing_column_data = pd.DataFrame(
        {
            "step": [1],
            "amount": [1000.0],
        }
    )

    try:
        build_sender_historical_features(missing_column_data)
        raise AssertionError("Missing column was not rejected.")
    except ValueError as error:
        assert "Missing required columns" in str(error)

    # Empty dataset.
    empty_data = pd.DataFrame(
        columns=["step", "amount", "nameOrig"]
    )

    try:
        build_sender_historical_features(empty_data)
        raise AssertionError("Empty dataset was not rejected.")
    except ValueError as error:
        assert "empty" in str(error)

    # Non-positive amount.
    invalid_amount_data = pd.DataFrame(
        {
            "step": [1],
            "amount": [0.0],
            "nameOrig": ["A"],
        }
    )

    try:
        build_sender_historical_features(invalid_amount_data)
        raise AssertionError("Non-positive amount was not rejected.")
    except ValueError as error:
        assert "positive" in str(error)

    # Missing sender identifier.
    missing_sender_data = pd.DataFrame(
        {
            "step": [1],
            "amount": [1000.0],
            "nameOrig": [None],
        }
    )

    try:
        build_sender_historical_features(missing_sender_data)
        raise AssertionError("Missing sender was not rejected.")
    except ValueError as error:
        assert "missing values" in str(error)

    print("PASS - Missing required columns rejected")
    print("PASS - Empty dataset rejected")
    print("PASS - Non-positive transaction amount rejected")
    print("PASS - Missing sender identifier rejected")

    print("\nAll invalid-input tests passed.")


def test_invalid_event_sequence():
    """Reject malformed event_sequence metadata when it is supplied."""

    valid = pd.DataFrame(
        {
            "step": [1, 1],
            "event_sequence": [1, 2],
            "amount": [100.0, 200.0],
            "nameOrig": ["A", "A"],
        }
    )

    invalid_cases = [
        (valid.assign(event_sequence=[1, 1]), "unique"),
        (valid.assign(event_sequence=[1, None]), "missing values"),
        (valid.assign(event_sequence=[1, 1.5]), "whole numbers"),
    ]

    for data, expected_message in invalid_cases:
        try:
            build_sender_historical_features(data)
            raise AssertionError(
                "Invalid event_sequence was not rejected."
            )
        except ValueError as error:
            assert expected_message in str(error)

    print("PASS - Duplicate, missing and fractional event_sequence rejected")


if __name__ == "__main__":
    test_sender_historical_features()
    print()
    test_invalid_inputs()
    print()
    test_invalid_event_sequence()
