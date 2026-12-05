
"""Validate recipient historical feature engineering."""

import pandas as pd

from src.feature_engineering.recipient_features import (
    build_recipient_historical_features,
)


def run_validations():

    # --------------------------------------------------
    # 1. Create a small dataset for controlled testing
    # --------------------------------------------------

    transactions = pd.DataFrame([
        {"txn_id": "R3_C", "step": 3, "amount": 4000,
         "nameOrig": "C", "nameDest": "R"},
        {"txn_id": "R1_A", "step": 1, "amount": 2000,
         "nameOrig": "A", "nameDest": "R"},
        {"txn_id": "R2_B", "step": 2, "amount": 5000,
         "nameOrig": "B", "nameDest": "R"},
        {"txn_id": "R3_A", "step": 3, "amount": 3000,
         "nameOrig": "A", "nameDest": "R"},
        {"txn_id": "S2_X", "step": 2, "amount": 900,
         "nameOrig": "X", "nameDest": "S"},
        {"txn_id": "R4_D", "step": 4, "amount": 6000,
         "nameOrig": "D", "nameDest": "R"},
    ])

    result = build_recipient_historical_features(transactions)

    # --------------------------------------------------
    # 2. Feature rows retain their original shuffled input order.
    # --------------------------------------------------

    assert result["txn_id"].tolist() == transactions["txn_id"].tolist()

    print("PASS - Original input row order preserved")

    # --------------------------------------------------
    # 3. Check first transaction for recipient R
    # --------------------------------------------------

    first_r = result[
        (result["nameDest"] == "R")
        & (result["step"] == 1)
    ].iloc[0]

    assert first_r["recipient_previous_count"] == 0
    assert first_r["recipient_previous_total_amount"] == 0
    assert pd.isna(first_r["recipient_previous_average_amount"])
    assert first_r["recipient_previous_unique_senders"] == 0

    print("PASS - First recipient transaction has no history")

    # --------------------------------------------------
    # 4. Check historical count, total and average
    # --------------------------------------------------

    step2_r = result[
        (result["nameDest"] == "R")
        & (result["step"] == 2)
    ].iloc[0]

    assert step2_r["recipient_previous_count"] == 1
    assert step2_r["recipient_previous_total_amount"] == 2000
    assert step2_r["recipient_previous_average_amount"] == 2000
    assert step2_r["recipient_previous_unique_senders"] == 1

    print("PASS - Previous count, total and average")

    # --------------------------------------------------
    # 5. Check same-step transaction handling
    # --------------------------------------------------

    step3_r = result[
        (result["nameDest"] == "R")
        & (result["step"] == 3)
    ]

    first_step3 = step3_r.iloc[0]
    second_step3 = step3_r.iloc[1]

    # C's transaction appears first in the original input.
    assert first_step3["nameOrig"] == "C"
    assert first_step3["recipient_previous_count"] == 2
    assert first_step3["recipient_previous_total_amount"] == 7000
    assert first_step3["recipient_previous_unique_senders"] == 2

    # A's transaction appears second in the original input.
    assert second_step3["nameOrig"] == "A"
    assert second_step3["recipient_previous_count"] == 3
    assert second_step3["recipient_previous_total_amount"] == 11000
    assert second_step3["recipient_previous_unique_senders"] == 3

    print("PASS - Same-step transaction handling")

    # --------------------------------------------------
    # 6. Check repeated sender handling
    # --------------------------------------------------

    final_r = result[
        (result["nameDest"] == "R")
        & (result["step"] == 4)
    ].iloc[0]

    assert final_r["recipient_previous_count"] == 4
    assert final_r["recipient_previous_total_amount"] == 14000
    assert final_r["recipient_previous_average_amount"] == 3500

    # A has sent twice, but counts as one unique sender.
    assert final_r["recipient_previous_unique_senders"] == 3

    print("PASS - Repeated senders counted only once")

    # --------------------------------------------------
    # 7. Check recipient histories are independent
    # --------------------------------------------------

    first_s = result[
        (result["nameDest"] == "S")
    ].iloc[0]

    assert first_s["recipient_previous_count"] == 0
    assert first_s["recipient_previous_total_amount"] == 0
    assert first_s["recipient_previous_unique_senders"] == 0

    print("PASS - Recipient histories remain independent")

    # --------------------------------------------------
    # 8. Check current transaction is excluded
    # --------------------------------------------------

    # Before D sends 6000 to R, previous total is 14000.
    # Including the current transaction would incorrectly give 20000.

    assert final_r["recipient_previous_total_amount"] == 14000
    assert final_r["recipient_previous_total_amount"] != 20000

    assert final_r["recipient_previous_count"] == 4

    print("PASS - No current-transaction leakage")

    # --------------------------------------------------
    # 9. Check original input was not modified
    # --------------------------------------------------

    assert transactions["txn_id"].tolist() == [
        "R3_C", "R1_A", "R2_B", "R3_A", "S2_X", "R4_D"
    ]

    assert "recipient_previous_count" not in transactions.columns

    print("PASS - Original input DataFrame unchanged")

    # --------------------------------------------------
    # 10. Check invalid input
    # --------------------------------------------------

    invalid_transactions = transactions.drop(
        columns=["nameDest"]
    )

    try:
        build_recipient_historical_features(invalid_transactions)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing columns should raise ValueError")

    print("PASS - Missing required columns rejected")

    empty_transactions = transactions.iloc[0:0]

    try:
        build_recipient_historical_features(empty_transactions)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty data should raise ValueError")

    print("PASS - Empty dataset rejected")

    # Sequence order, rather than input order, controls same-step history.
    sequenced = pd.DataFrame([
        {"txn_id": "later", "step": 2, "event_sequence": 4,
         "amount": 30, "nameOrig": "D", "nameDest": "R"},
        {"txn_id": "previous", "step": 1, "event_sequence": 1,
         "amount": 10, "nameOrig": "A", "nameDest": "R"},
        {"txn_id": "middle", "step": 2, "event_sequence": 3,
         "amount": 20, "nameOrig": "C", "nameDest": "R"},
        {"txn_id": "first", "step": 2, "event_sequence": 2,
         "amount": 15, "nameOrig": "B", "nameDest": "R"},
    ])
    sequenced_result = build_recipient_historical_features(sequenced)
    by_id = sequenced_result.set_index("txn_id")

    assert sequenced_result["txn_id"].tolist() == sequenced["txn_id"].tolist()
    assert by_id.loc["first", "recipient_previous_count"] == 1
    assert by_id.loc["first", "recipient_previous_total_amount"] == 10
    assert by_id.loc["middle", "recipient_previous_count"] == 2
    assert by_id.loc["middle", "recipient_previous_total_amount"] == 25
    assert by_id.loc["later", "recipient_previous_count"] == 3
    assert by_id.loc["later", "recipient_previous_total_amount"] == 45
    print("PASS - Sequence-aware same-step recipient history")

    for invalid_sequence in ([1, 1, 3, 4], [1, None, 3, 4],
                             [1, 2.5, 3, 4]):
        invalid = sequenced.assign(event_sequence=invalid_sequence)
        try:
            build_recipient_historical_features(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid event_sequence should raise ValueError"
            )

    print("PASS - Invalid event_sequence values rejected")

    print("\nAll recipient feature validations passed!")


if __name__ == "__main__":
    run_validations()
