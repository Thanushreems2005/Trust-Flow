
"""Validate sender velocity feature calculations."""

import pandas as pd

from src.feature_engineering.sender_velocity_features import (
    build_sender_velocity_features,
)


def create_test_data():
    """Create a small dataset with known expected results."""

    return pd.DataFrame([
        {
            "txn_id": "A10_first",
            "step": 10,
            "nameOrig": "A",
            "amount": 300,
        },
        {
            "txn_id": "A8",
            "step": 8,
            "nameOrig": "A",
            "amount": 100,
        },
        {
            "txn_id": "B10",
            "step": 10,
            "nameOrig": "B",
            "amount": 900,
        },
        {
            "txn_id": "A9",
            "step": 9,
            "nameOrig": "A",
            "amount": 200,
        },
        {
            "txn_id": "A10_second",
            "step": 10,
            "nameOrig": "A",
            "amount": 400,
        },
        {
            "txn_id": "A11",
            "step": 11,
            "nameOrig": "A",
            "amount": 500,
        },
        {
            "txn_id": "A16",
            "step": 16,
            "nameOrig": "A",
            "amount": 600,
        },
    ])


def get_transaction(result, transaction_id):
    """Find one transaction using its test identifier."""

    return result.loc[
        result["txn_id"] == transaction_id
    ].iloc[0]


def expect_value_error(data, test_description):
    """
    Confirm that invalid input raises ValueError.

    Unexpected exceptions are allowed to propagate so that
    implementation errors are not mistaken for successful tests.
    """

    try:
        build_sender_velocity_features(data)

    except ValueError:
        print(f"PASS - {test_description}")
        return

    raise AssertionError(
        f"Expected ValueError was not raised: {test_description}"
    )


def test_velocity_features():
    """Test the correctness of sender velocity calculations."""

    original = create_test_data()
    original_copy = original.copy(deep=True)

    result = build_sender_velocity_features(original)

    # Test 1: Feature rows remain aligned with deliberately unsorted input.
    assert result["txn_id"].tolist() == original["txn_id"].tolist()

    print("PASS - Original input row order preserved")

    # Test 2: First transaction for sender A
    first = get_transaction(result, "A8")

    assert first["sender_previous_count_1h"] == 0
    assert first["sender_previous_count_6h"] == 0
    assert first["sender_previous_count_24h"] == 0

    assert first["sender_previous_amount_1h"] == 0
    assert first["sender_previous_amount_6h"] == 0
    assert first["sender_previous_amount_24h"] == 0

    print("PASS - First transaction has no previous history")

    # Test 3: First A transaction at step 10
    first_step_10 = get_transaction(result, "A10_first")

    assert first_step_10["sender_previous_count_1h"] == 0

    assert first_step_10["sender_previous_count_6h"] == 2
    assert first_step_10["sender_previous_amount_6h"] == 300

    assert first_step_10["sender_previous_count_24h"] == 2
    assert first_step_10["sender_previous_amount_24h"] == 300

    print("PASS - 1h, 6h and 24h calculations")

    # Test 4: Second A transaction at the same step
    second_step_10 = get_transaction(result, "A10_second")

    assert second_step_10["sender_previous_count_1h"] == 1
    assert second_step_10["sender_previous_amount_1h"] == 300

    assert second_step_10["sender_previous_count_6h"] == 3
    assert second_step_10["sender_previous_amount_6h"] == 600

    assert second_step_10["sender_previous_count_24h"] == 3
    assert second_step_10["sender_previous_amount_24h"] == 600

    print("PASS - Same-step transaction handling")

    # Test 5: Step 11 window boundaries
    step_11 = get_transaction(result, "A11")

    assert step_11["sender_previous_count_1h"] == 0
    assert step_11["sender_previous_amount_1h"] == 0

    # Steps 6 through 11 include steps 8, 9 and both step-10 rows.
    assert step_11["sender_previous_count_6h"] == 4
    assert step_11["sender_previous_amount_6h"] == 1000

    assert step_11["sender_previous_count_24h"] == 4
    assert step_11["sender_previous_amount_24h"] == 1000

    print("PASS - Rolling window boundaries")

    # Test 6: Step 16
    step_16 = get_transaction(result, "A16")

    assert step_16["sender_previous_count_1h"] == 0
    assert step_16["sender_previous_amount_1h"] == 0

    # Six-hour window: steps 11 through 16.
    assert step_16["sender_previous_count_6h"] == 1
    assert step_16["sender_previous_amount_6h"] == 500

    # Twenty-four-hour window includes all five previous A transactions.
    assert step_16["sender_previous_count_24h"] == 5
    assert step_16["sender_previous_amount_24h"] == 1500

    print("PASS - Old transactions removed from rolling windows")

    # Test 7: Sender B must have independent history
    sender_b = get_transaction(result, "B10")

    assert sender_b["sender_previous_count_1h"] == 0
    assert sender_b["sender_previous_count_6h"] == 0
    assert sender_b["sender_previous_count_24h"] == 0

    assert sender_b["sender_previous_amount_1h"] == 0
    assert sender_b["sender_previous_amount_6h"] == 0
    assert sender_b["sender_previous_amount_24h"] == 0

    print("PASS - Sender histories remain independent")

    # Test 8: Current transaction must not affect its own features
    assert first_step_10["sender_previous_amount_6h"] == 300
    assert second_step_10["sender_previous_amount_6h"] == 600

    print("PASS - No current-transaction leakage")

    # Test 9: Original input must remain unchanged
    pd.testing.assert_frame_equal(original, original_copy)

    print("PASS - Original input DataFrame remains unchanged")

    print("\nAll sender velocity feature tests passed.")

def test_sequence_order_and_validation():
    """Test same-step chronology, row alignment and sequence validation."""

    transactions = pd.DataFrame([
        {"txn_id": "later", "step": 10, "event_sequence": 4,
         "nameOrig": "A", "amount": 400},
        {"txn_id": "previous", "step": 9, "event_sequence": 1,
         "nameOrig": "A", "amount": 50},
        {"txn_id": "middle", "step": 10, "event_sequence": 3,
         "nameOrig": "A", "amount": 200},
        {"txn_id": "first", "step": 10, "event_sequence": 2,
         "nameOrig": "A", "amount": 100},
        {"txn_id": "other", "step": 10, "event_sequence": 5,
         "nameOrig": "B", "amount": 900},
    ])

    result = build_sender_velocity_features(transactions)
    by_id = result.set_index("txn_id")

    assert result["txn_id"].tolist() == transactions["txn_id"].tolist()
    assert by_id.loc["first", "sender_previous_count_1h"] == 0
    assert by_id.loc["first", "sender_previous_count_6h"] == 1
    assert by_id.loc["first", "sender_previous_amount_6h"] == 50
    assert by_id.loc["middle", "sender_previous_count_1h"] == 1
    assert by_id.loc["middle", "sender_previous_amount_1h"] == 100
    assert by_id.loc["later", "sender_previous_count_1h"] == 2
    assert by_id.loc["later", "sender_previous_amount_1h"] == 300
    assert by_id.loc["other", "sender_previous_count_24h"] == 0
    print("PASS - Same-step sequence windows and original row order")

    invalid_cases = [
        (transactions.assign(event_sequence=[4, 1, 3, 2, 2]),
         ValueError),
        (transactions.assign(event_sequence=[4, 1, 3, None, 5]),
         ValueError),
        (transactions.assign(event_sequence=[4, 1, 3, 2.5, 5]),
         ValueError),
    ]
    for invalid, exception_type in invalid_cases:
        expect_value_error(
            invalid,
            "Invalid event_sequence rejected",
        )

    print("PASS - Duplicate, missing and fractional event_sequence rejected")


def test_invalid_inputs():
    """Check that invalid transaction data is rejected."""

    valid_data = create_test_data()

    # Test 1: Missing required column
    invalid = valid_data.drop(columns=["amount"])

    expect_value_error(
        invalid,
        "Missing required columns rejected",
    )

    # Test 2: Empty dataset
    invalid = valid_data.iloc[0:0].copy()

    expect_value_error(
        invalid,
        "Empty dataset rejected",
    )

    # Test 3: Zero transaction amount
    invalid = valid_data.copy()
    invalid["amount"] = invalid["amount"].astype(float)
    invalid.loc[0, "amount"] = 0.0

    expect_value_error(
        invalid,
        "Non-positive transaction amount rejected",
    )

    # Test 4: Missing sender identifier
    invalid = valid_data.copy()
    invalid.loc[0, "nameOrig"] = None

    expect_value_error(
        invalid,
        "Missing sender identifier rejected",
    )

    # Test 5: Fractional hourly step
    invalid = valid_data.copy()
    invalid["step"] = invalid["step"].astype(float)
    invalid.loc[0, "step"] = 10.5

    expect_value_error(
        invalid,
        "Non-integer hourly step rejected",
    )

    # Test 6: Infinite transaction amount
    invalid = valid_data.copy()

    # Convert the column to float before assigning infinity.
    invalid["amount"] = invalid["amount"].astype(float)
    invalid.loc[0, "amount"] = float("inf")

    expect_value_error(
        invalid,
        "Infinite transaction amount rejected",
    )

    # Test 7: Infinite step
    invalid = valid_data.copy()
    invalid["step"] = invalid["step"].astype(float)
    invalid.loc[0, "step"] = float("inf")

    expect_value_error(
        invalid,
        "Infinite hourly step rejected",
    )

    print("\nAll invalid-input tests passed.")


if __name__ == "__main__":
    test_velocity_features()

    print()

    test_sequence_order_and_validation()

    print()

    test_invalid_inputs()
