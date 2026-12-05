
"""Generate recipient historical features for TrustFlow."""

from pathlib import Path

import pandas as pd

from src.feature_engineering.recipient_features import (
    build_recipient_historical_features,
)


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_ato_transactions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

OUTPUT_FILE = OUTPUT_DIR / "recipient_historical_features.csv"


# --------------------------------------------------
# 2. Load synthetic transaction data
# --------------------------------------------------

def load_transactions():

    print("Loading synthetic transactions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    transactions = pd.read_csv(INPUT_FILE)

    print(f"Loaded transactions: {len(transactions):,}")

    return transactions


# --------------------------------------------------
# 3. Generate recipient historical features
# --------------------------------------------------

def generate_features(transactions):

    print("\nCalculating recipient historical features...")

    result = build_recipient_historical_features(
        transactions
    )

    print("Recipient features generated successfully.")

    return result


# --------------------------------------------------
# 4. Save the enriched dataset
# --------------------------------------------------

def save_features(result):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"\nSaved output to: {OUTPUT_FILE}")


# --------------------------------------------------
# 5. Display feature summary
# --------------------------------------------------

def display_feature_summary(result):

    feature_columns = [
        "recipient_previous_count",
        "recipient_previous_total_amount",
        "recipient_previous_average_amount",
        "recipient_previous_unique_senders",
    ]

    print("\n===== RECIPIENT FEATURE SUMMARY =====")

    print(f"Total transactions: {len(result):,}")

    print(
        "Unique recipients:",
        result["nameDest"].nunique()
    )

    print("\nGenerated features:")

    for column in feature_columns:
        print(f"- {column}")

    print("\nTransactions without previous recipient history:")

    first_transactions = (
        result["recipient_previous_count"] == 0
    ).sum()

    print(f"{first_transactions:,}")

    print("\nMissing historical averages:")

    missing_averages = (
        result["recipient_previous_average_amount"].isna()
    ).sum()

    print(f"{missing_averages:,}")


# --------------------------------------------------
# 6. Compare behaviour across scenarios
# --------------------------------------------------

def compare_scenarios(result):

    if "ato_scenario" not in result.columns:
        print("\nScenario comparison skipped: ato_scenario missing.")
        return

    feature_columns = [
        "recipient_previous_count",
        "recipient_previous_total_amount",
        "recipient_previous_average_amount",
        "recipient_previous_unique_senders",
    ]

    print("\n===== SCENARIO COMPARISON =====")

    summary = (
        result
        .groupby("ato_scenario")[feature_columns]
        .agg(["mean", "median", "max"])
        .round(2)
    )

    print(summary.to_string())


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

def main():

    transactions = load_transactions()

    result = generate_features(transactions)

    # Basic output integrity checks
    assert len(result) == len(transactions)

    assert "recipient_previous_count" in result.columns

    assert "recipient_previous_total_amount" in result.columns

    assert "recipient_previous_average_amount" in result.columns

    assert "recipient_previous_unique_senders" in result.columns

    display_feature_summary(result)

    compare_scenarios(result)

    save_features(result)

    print("\nRecipient feature generation completed!")


if __name__ == "__main__":
    main()
