
"""Validate recipient transaction velocity feature engineering."""

import pandas as pd

from src.feature_engineering.recipient_velocity_features import (
    build_recipient_velocity_features,
)


def run_validations() -> None:
    """Run functional and input-validation tests."""

    transactions = pd.DataFrame([
        {"txn_id": "D8", "step": 8, "amount": 5000,
         "nameOrig": "D", "nameDest": "R"},
        {"txn_id": "A1", "step": 1, "amount": 2000,
         "nameOrig": "A", "nameDest": "R"},
        {"txn_id": "B2", "step": 2, "amount": 3000,
         "nameOrig": "B", "nameDest": "R"},
        {"txn_id": "C3", "step": 3, "amount": 4000,
         "nameOrig": "C", "nameDest": "R"},
        {"txn_id": "E8", "step": 8, "amount": 6000,
         "nameOrig": "E", "nameDest": "R"},
        {"txn_id": "X4", "step": 4, "amount": 700,
         "nameOrig": "X", "nameDest": "S"},
        {"txn_id": "F30", "step": 30, "amount": 9000,
         "nameOrig": "F", "nameDest": "R"},
    ])

    original = transactions.copy(deep=True)

    result = build_recipient_velocity_features(transactions)

    # 1. Feature rows retain their original shuffled input order.
    assert result["txn_id"].tolist() == transactions["txn_id"].tolist()
    print("PASS - Original input row order preserved")

    # 2. First transaction for recipient R has no history
    first = result[result["txn_id"] == "A1"].iloc[0]

    assert first["recipient_previous_count_1h"] == 0
    assert first["recipient_previous_count_6h"] == 0
    assert first["recipient_previous_count_24h"] == 0

    assert first["recipient_previous_amount_1h"] == 0
    assert first["recipient_previous_amount_6h"] == 0
    assert first["recipient_previous_amount_24h"] == 0

    print("PASS - First recipient transaction has no history")

    # 3. Step 3: previous transactions at steps 1 and 2
    step_3 = result[result["step"] == 3].iloc[0]

    assert step_3["recipient_previous_count_1h"] == 0
    assert step_3["recipient_previous_count_6h"] == 2
    assert step_3["recipient_previous_count_24h"] == 2

    assert step_3["recipient_previous_amount_1h"] == 0
    assert step_3["recipient_previous_amount_6h"] == 5000
    assert step_3["recipient_previous_amount_24h"] == 5000

    print("PASS - 1h, 6h and 24h calculations")

    # 4. First transaction at step 8
    # It sees the step 3 transaction, but not itself.
    step_8_first = result[
        (result["step"] == 8)
        & (result["nameOrig"] == "D")
    ].iloc[0]

    assert step_8_first["recipient_previous_count_1h"] == 0
    assert step_8_first["recipient_previous_count_6h"] == 1
    assert step_8_first["recipient_previous_count_24h"] == 3

    assert step_8_first["recipient_previous_amount_1h"] == 0
    assert step_8_first["recipient_previous_amount_6h"] == 4000
    assert step_8_first["recipient_previous_amount_24h"] == 9000

    print("PASS - First transaction within a shared hourly step")

    # 5. Second transaction at step 8
    # It sees the first step 8 transaction due to stable input order.
    step_8_second = result[
        (result["step"] == 8)
        & (result["nameOrig"] == "E")
    ].iloc[0]

    assert step_8_second["recipient_previous_count_1h"] == 1
    assert step_8_second["recipient_previous_count_6h"] == 2
    assert step_8_second["recipient_previous_count_24h"] == 4

    assert step_8_second["recipient_previous_amount_1h"] == 5000
    assert step_8_second["recipient_previous_amount_6h"] == 9000
    assert step_8_second["recipient_previous_amount_24h"] == 14000

    print("PASS - Same-step transaction handling")

    # 6. Step 30: only step 8 transactions remain in the 24h window
    step_30 = result[result["step"] == 30].iloc[0]

    assert step_30["recipient_previous_count_1h"] == 0
    assert step_30["recipient_previous_count_6h"] == 0
    assert step_30["recipient_previous_count_24h"] == 2

    assert step_30["recipient_previous_amount_1h"] == 0
    assert step_30["recipient_previous_amount_6h"] == 0
    assert step_30["recipient_previous_amount_24h"] == 11000

    print("PASS - Rolling window boundaries and old transaction removal")

    # 7. Recipient S must have an independent history
    recipient_s = result[result["nameDest"] == "S"].iloc[0]

    assert recipient_s["recipient_previous_count_1h"] == 0
    assert recipient_s["recipient_previous_count_6h"] == 0
    assert recipient_s["recipient_previous_count_24h"] == 0

    print("PASS - Recipient histories remain independent")

    # 8. Current transaction must not appear in its own history
    assert step_8_second["recipient_previous_amount_24h"] == 14000
    assert step_8_second["recipient_previous_amount_24h"] != 20000

    print("PASS - No current transaction leakage")

    # 9. Original input must remain unchanged
    pd.testing.assert_frame_equal(transactions, original)

    print("PASS - Original input remains unchanged")

    # 10. Missing required columns must be rejected
    missing_column = transactions.drop(columns=["nameDest"])

    try:
        build_recipient_velocity_features(missing_column)
        raise AssertionError("Missing columns were not rejected.")
    except ValueError as error:
        assert "Missing required columns" in str(error)

    print("PASS - Missing columns rejected")

    # 11. Empty datasets must be rejected
    try:
        build_recipient_velocity_features(transactions.iloc[0:0])
        raise AssertionError("Empty dataset was not rejected.")
    except ValueError as error:
        assert "empty" in str(error).lower()

    print("PASS - Empty dataset rejected")

    # 12. Invalid transaction amounts must be rejected
    invalid_amount = transactions.copy()
    invalid_amount.loc[0, "amount"] = -100

    try:
        build_recipient_velocity_features(invalid_amount)
        raise AssertionError("Negative amount was not rejected.")
    except ValueError as error:
        assert "amount" in str(error).lower()

    print("PASS - Invalid transaction amount rejected")

    # 13. Fractional hourly steps must be rejected
    invalid_step = transactions.copy()

    # Convert to float before assigning a fractional value.
    invalid_step["step"] = invalid_step["step"].astype(float)
    invalid_step.loc[0, "step"] = 2.5

    try:
        build_recipient_velocity_features(invalid_step)
        raise AssertionError("Fractional step was not rejected.")
    except ValueError as error:
        assert "step" in str(error).lower()

    print("PASS - Fractional hourly step rejected")

    sequenced = pd.DataFrame([
        {"txn_id": "later", "step": 10, "event_sequence": 4,
         "amount": 400, "nameOrig": "D", "nameDest": "R"},
        {"txn_id": "previous", "step": 9, "event_sequence": 1,
         "amount": 50, "nameOrig": "A", "nameDest": "R"},
        {"txn_id": "middle", "step": 10, "event_sequence": 3,
         "amount": 200, "nameOrig": "C", "nameDest": "R"},
        {"txn_id": "first", "step": 10, "event_sequence": 2,
         "amount": 100, "nameOrig": "B", "nameDest": "R"},
        {"txn_id": "other", "step": 10, "event_sequence": 5,
         "amount": 900, "nameOrig": "X", "nameDest": "S"},
    ])
    sequence_result = build_recipient_velocity_features(sequenced)
    by_id = sequence_result.set_index("txn_id")

    assert sequence_result["txn_id"].tolist() == sequenced["txn_id"].tolist()
    assert by_id.loc["first", "recipient_previous_count_1h"] == 0
    assert by_id.loc["first", "recipient_previous_count_6h"] == 1
    assert by_id.loc["middle", "recipient_previous_count_1h"] == 1
    assert by_id.loc["middle", "recipient_previous_amount_1h"] == 100
    assert by_id.loc["later", "recipient_previous_count_1h"] == 2
    assert by_id.loc["later", "recipient_previous_amount_1h"] == 300
    assert by_id.loc["other", "recipient_previous_count_24h"] == 0
    print("PASS - Sequence-aware same-step recipient velocity")

    for invalid_sequence in ([4, 1, 3, 2, 2], [4, 1, 3, None, 5],
                             [4, 1, 3, 2.5, 5]):
        invalid = sequenced.assign(event_sequence=invalid_sequence)
        try:
            build_recipient_velocity_features(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid event_sequence should raise ValueError"
            )

    print("PASS - Invalid event_sequence values rejected")

    print("\nAll recipient velocity validations passed!")


if __name__ == "__main__":
    run_validations()
