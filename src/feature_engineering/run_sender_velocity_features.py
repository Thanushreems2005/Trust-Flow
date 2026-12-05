
"""Generate rolling sender velocity features for the synthetic ATO dataset."""

from pathlib import Path

import pandas as pd

from src.feature_engineering.sender_velocity_features import (
    build_sender_velocity_features,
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

OUTPUT_FILE = OUTPUT_DIR / "sender_velocity_features.csv"


# --------------------------------------------------
# 2. Main execution
# --------------------------------------------------

def main():

    print("=" * 65)
    print("TRUSTFLOW - SENDER VELOCITY FEATURE GENERATION")
    print("=" * 65)

    # Load the synthetic transaction dataset
    print("\nLoading synthetic transactions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    transactions = pd.read_csv(INPUT_FILE)

    print(f"Loaded transactions: {len(transactions):,}")
    print(
        f"Unique senders: "
        f"{transactions['nameOrig'].nunique():,}"
    )

    # Generate velocity features
    print("\nCalculating sender velocity features...")

    result = build_sender_velocity_features(transactions)

    # List of generated features
    velocity_features = [
        "sender_previous_count_1h",
        "sender_previous_count_6h",
        "sender_previous_count_24h",
        "sender_previous_amount_1h",
        "sender_previous_amount_6h",
        "sender_previous_amount_24h",
    ]

    # Display generated feature names
    print("\nGenerated features:")

    for feature in velocity_features:
        print(f"- {feature}")

    # Check missing values
    print("\nMissing values in generated features:")

    for feature in velocity_features:
        missing_count = result[feature].isna().sum()
        print(f"{feature}: {missing_count}")

    # Save the enriched dataset
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(f"\nSaved feature dataset to:\n{OUTPUT_FILE}")

    # --------------------------------------------------
    # 3. Overall feature summary
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SENDER VELOCITY FEATURE SUMMARY")
    print("=" * 65)

    print(
        result[velocity_features]
        .describe()
        .round(2)
    )

    # --------------------------------------------------
    # 4. Compare normal, ATO and legitimate transactions
    # --------------------------------------------------

    if "scenario_group" in result.columns:

        print("\n" + "=" * 65)
        print("VELOCITY COMPARISON BY SCENARIO")
        print("=" * 65)

        summary = (
            result
            .groupby("scenario_group")[velocity_features]
            .agg(["mean", "median", "max"])
            .round(2)
        )

        print(summary)

    else:
        print(
            "\n'scenario_group' column not found. "
            "Skipping scenario comparison."
        )

    # --------------------------------------------------
    # 5. Display selected ATO transactions
    # --------------------------------------------------

    if "isATO" in result.columns:

        print("\n" + "=" * 65)
        print("SAMPLE ATO TRANSACTIONS")
        print("=" * 65)

        display_columns = [
            "step",
            "nameOrig",
            "amount",
            "isATO",
            *velocity_features,
        ]

        if "scenario_type" in result.columns:
            display_columns.insert(
                4,
                "scenario_type",
            )

        ato_samples = result[
            result["isATO"] == 1
        ][display_columns].head(15)

        print(ato_samples.to_string(index=False))

    print("\n" + "=" * 65)
    print("SENDER VELOCITY FEATURE GENERATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
