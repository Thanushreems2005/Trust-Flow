"""Validate sender transaction-type behavioural features."""

import pandas as pd

from pandas.testing import assert_frame_equal

from src.feature_engineering.sender_transaction_type_features import (
    FEATURE_COLUMNS,
    build_sender_transaction_type_features,
)


# --------------------------------------------------
# 1. Small controlled dataset for testing
# --------------------------------------------------

def create_test_transactions() -> pd.DataFrame:
    """
    Create transactions with known histories.

    Sender A:
        Step 1: PAYMENT
        Step 2: PAYMENT
        Step 2: TRANSFER
        Step 3: PAYMENT
        Step 4: CASH_OUT

    Sender B:
        Step 1: DEBIT
        Step 2: CASH_OUT
    """

    return pd.DataFrame(
        {
            "transaction_id": [
                "A1",
                "A2",
                "A3",
                "A4",
                "A5",
                "B1",
                "B2",
            ],
            "step": [
                1,
                2,
                2,
                3,
                4,
                1,
                2,
            ],
            "type": [
                "PAYMENT",
                "PAYMENT",
                "TRANSFER",
                "PAYMENT",
                "CASH_OUT",
                "DEBIT",
                "CASH_OUT",
            ],
            "nameOrig": [
                "A",
                "A",
                "A",
                "A",
                "A",
                "B",
                "B",
            ],
        }
    )


# --------------------------------------------------
# 2. Validation helpers
# --------------------------------------------------

def check(condition: bool, description: str) -> None:
    """Print the result of an individual validation check."""

    if not condition:
        raise AssertionError(f"FAILED: {description}")

    print(f"PASS: {description}")


def expect_exception(
    function,
    expected_exception,
    description: str,
) -> None:
    """Verify that invalid input raises the expected exception."""

    try:
        function()
    except expected_exception:
        print(f"PASS: {description}")
        return

    except Exception as error:
        raise AssertionError(
            f"FAILED: {description}. "
            f"Unexpected exception: {type(error).__name__}: {error}"
        ) from error

    raise AssertionError(
        f"FAILED: {description}. No exception was raised."
    )


# --------------------------------------------------
# 3. Run feature validation checks
# --------------------------------------------------

def main() -> None:

    print("=" * 60)
    print("SENDER TRANSACTION-TYPE FEATURE VALIDATION")
    print("=" * 60)

    transactions = create_test_transactions()

    original_transactions = transactions.copy(deep=True)

    result = build_sender_transaction_type_features(transactions)

    check(
        result["transaction_id"].tolist()
        == transactions["transaction_id"].tolist(),
        "Feature output preserves original input row order",
    )

    # --------------------------------------------------
    # Check 1: Output row count
    # --------------------------------------------------

    check(
        len(result) == len(transactions),
        "Output row count matches input row count",
    )

    # --------------------------------------------------
    # Check 2: All expected feature columns exist
    # --------------------------------------------------

    check(
        all(column in result.columns for column in FEATURE_COLUMNS),
        "All six expected feature columns exist",
    )

    # --------------------------------------------------
    # Check 3: First transaction has no historical counts
    # --------------------------------------------------

    first_transaction = result.loc[
        result["transaction_id"] == "A1"
    ].iloc[0]

    first_counts_are_zero = all(
        first_transaction[column] == 0
        for column in FEATURE_COLUMNS[:4]
    )

    check(
        first_counts_are_zero,
        "First transaction has zero historical type counts",
    )

    # --------------------------------------------------
    # Check 4: First transaction is marked as unseen
    # --------------------------------------------------

    check(
        first_transaction["sender_transaction_type_unseen"] == 1,
        "First transaction type is marked as unseen",
    )

    # --------------------------------------------------
    # Check 5: Historical PAYMENT count
    # --------------------------------------------------

    second_payment = result.loc[
        result["transaction_id"] == "A2"
    ].iloc[0]

    check(
        second_payment["sender_previous_payment_count"] == 1,
        "Previous PAYMENT count is calculated correctly",
    )

    # --------------------------------------------------
    # Check 6: Historical TRANSFER count
    # --------------------------------------------------

    third_transaction = result.loc[
        result["transaction_id"] == "A3"
    ].iloc[0]

    check(
        third_transaction["sender_previous_transfer_count"] == 0,
        "TRANSFER count excludes the current transaction",
    )

    # --------------------------------------------------
    # Check 7: Unseen CASH_OUT
    # --------------------------------------------------

    fifth_transaction = result.loc[
        result["transaction_id"] == "A5"
    ].iloc[0]

    check(
        fifth_transaction["sender_transaction_type_unseen"] == 1,
        "Previously unused CASH_OUT type is detected",
    )

    # --------------------------------------------------
    # Check 8: Historical transaction-type frequency
    # --------------------------------------------------

    fourth_transaction = result.loc[
        result["transaction_id"] == "A4"
    ].iloc[0]

    check(
        abs(
            fourth_transaction["sender_transaction_type_frequency"]
            - (2 / 3)
        ) < 1e-9,
        "Transaction-type frequency is calculated correctly",
    )

    # --------------------------------------------------
    # Check 9: Sender histories are independent
    # --------------------------------------------------

    first_transaction_b = result.loc[
        result["transaction_id"] == "B1"
    ].iloc[0]

    check(
        first_transaction_b["sender_previous_payment_count"] == 0
        and first_transaction_b["sender_previous_debit_count"] == 0,
        "One sender's history does not affect another sender",
    )

    # --------------------------------------------------
    # Check 10: Same-step input order is preserved
    # --------------------------------------------------

    same_step_payment = result.loc[
        result["transaction_id"] == "A2"
    ].iloc[0]

    same_step_transfer = result.loc[
        result["transaction_id"] == "A3"
    ].iloc[0]

    check(
        same_step_payment["sender_previous_payment_count"] == 1
        and same_step_transfer["sender_previous_payment_count"] == 2,
        "Same-step fallback follows stable input order",
    )

    # --------------------------------------------------
    # Check 11: Current transaction does not leak into history
    # --------------------------------------------------

    check(
        first_transaction["sender_transaction_type_frequency"] == 0.0
        and first_transaction["sender_previous_payment_count"] == 0,
        "Current transaction is excluded from its own history",
    )

    sequenced = pd.DataFrame(
        {
            "transaction_id": ["A3", "A1", "A4", "A2"],
            "step": [2, 1, 3, 2],
            "event_sequence": [3, 1, 4, 2],
            "type": ["TRANSFER", "PAYMENT", "PAYMENT", "PAYMENT"],
            "nameOrig": ["A", "A", "A", "A"],
        }
    )
    sequenced_result = build_sender_transaction_type_features(sequenced)
    sequenced_by_id = sequenced_result.set_index("transaction_id")

    check(
        sequenced_result["transaction_id"].tolist()
        == sequenced["transaction_id"].tolist(),
        "Sequence-aware output preserves shuffled input order",
    )
    check(
        sequenced_by_id.loc["A2", "sender_previous_payment_count"] == 1
        and sequenced_by_id.loc[
            "A3", "sender_previous_payment_count"
        ] == 2
        and sequenced_by_id.loc[
            "A3", "sender_transaction_type_unseen"
        ] == 1
        and sequenced_by_id.loc[
            "A4", "sender_previous_payment_count"
        ] == 2
        and sequenced_by_id.loc[
            "A4", "sender_previous_transfer_count"
        ] == 1,
        "Same-step history follows event_sequence and excludes current/future events",
    )

    for invalid_sequence in (
        [3, 1, 4, 3],
        [3, None, 4, 2],
        [3, 1.5, 4, 2],
    ):
        invalid = sequenced.assign(event_sequence=invalid_sequence)
        expect_exception(
            lambda invalid=invalid: (
                build_sender_transaction_type_features(invalid)
            ),
            ValueError,
            "Malformed event_sequence values are rejected",
        )

    # --------------------------------------------------
    # Check 12: Original input is unchanged
    # --------------------------------------------------

    assert_frame_equal(transactions, original_transactions)

    check(
        True,
        "Original input DataFrame remains unchanged",
    )

    # --------------------------------------------------
    # Check 13: Missing required column
    # --------------------------------------------------

    missing_column_data = transactions.drop(columns=["nameOrig"])

    expect_exception(
        lambda: build_sender_transaction_type_features(
            missing_column_data
        ),
        ValueError,
        "Missing required columns are rejected",
    )

    # --------------------------------------------------
    # Check 14: Empty dataset
    # --------------------------------------------------

    empty_data = transactions.iloc[0:0].copy()

    expect_exception(
        lambda: build_sender_transaction_type_features(empty_data),
        ValueError,
        "Empty dataset is rejected",
    )

    # --------------------------------------------------
    # Check 15: Unsupported transaction type
    # --------------------------------------------------

    invalid_type_data = transactions.copy()

    invalid_type_data.loc[0, "type"] = "UNKNOWN"

    expect_exception(
        lambda: build_sender_transaction_type_features(
            invalid_type_data
        ),
        ValueError,
        "Unsupported transaction types are rejected",
    )

    # --------------------------------------------------
    # Check 16: Invalid sender ID
    # --------------------------------------------------

    invalid_sender_data = transactions.copy()

    invalid_sender_data.loc[0, "nameOrig"] = None

    expect_exception(
        lambda: build_sender_transaction_type_features(
            invalid_sender_data
        ),
        ValueError,
        "Missing sender IDs are rejected",
    )

    # --------------------------------------------------
    # Check 17: Fractional step
    # --------------------------------------------------

    invalid_step_data = transactions.copy()

    invalid_step_data["step"] = invalid_step_data["step"].astype(float)

    invalid_step_data.loc[0, "step"] = 1.5

    expect_exception(
        lambda: build_sender_transaction_type_features(
            invalid_step_data
        ),
        ValueError,
        "Fractional step values are rejected",
    )

    # --------------------------------------------------
    # Final result
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()