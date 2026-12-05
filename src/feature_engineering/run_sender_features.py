
"""Run historical sender feature engineering on the synthetic dataset."""

# Build paths relative to this script, not the terminal folder.
from pathlib import Path

# pandas reads and writes CSV tables.
import pandas as pd

# Add historical sender features to each transaction row.
from src.feature_engineering.sender_features import (
    build_sender_historical_features,
)


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

# Resolve the project root so paths work from any launch folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read the synthetic transaction data generated earlier.
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_ato_transactions.csv"
)

# Store the enriched CSV in the processed features folder.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

# Output CSV: original transactions plus historical sender features.
OUTPUT_FILE = OUTPUT_DIR / "sender_historical_features.csv"


# Run the load, feature calculation, save, and summary steps.
def main():
    # -----------------------------------------------------
    # 1. Load the synthetic transaction dataset
    # -----------------------------------------------------

    # Announce that the existing synthetic data is being read.
    print("Loading synthetic transactions...")

    # Read transaction rows and columns from the input CSV.
    transactions = pd.read_csv(INPUT_FILE)

    # Report the number of loaded transaction rows.
    print(f"Loaded transactions: {len(transactions):,}")

    # -----------------------------------------------------
    # 2. Generate historical sender features
    # -----------------------------------------------------

    # Announce calculation of past-activity features.
    print("\nCalculating historical sender features...")

    # Use only each sender's earlier transactions, not the current one.
    featured_transactions = build_sender_historical_features(
        transactions
    )

    # -----------------------------------------------------
    # 3. Create output directory
    # -----------------------------------------------------

    # Create the output folder if missing; preserve it if it exists.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # 4. Save the feature dataset
    # -----------------------------------------------------

    # Save original rows plus features, without an extra pandas index column.
    featured_transactions.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # -----------------------------------------------------
    # 5. Display a summary
    # -----------------------------------------------------

    # Show five history statistics; the CSV also has three deviation features.
    feature_columns = [
        "sender_previous_count",
        "sender_previous_total_amount",
        "sender_previous_average_amount",
        "sender_previous_median_amount",
        "sender_previous_max_amount",
    ]

    # Print a heading for the summary.
    print("\n===== SENDER FEATURE SUMMARY =====")

    # Each input transaction remains one output row.
    print(f"Total transactions: {len(featured_transactions):,}")

    # Count distinct sender IDs.
    print(
        "Unique senders:",
        featured_transactions["nameOrig"].nunique(),
    )

    # List the history statistics shown below.
    print("\nGenerated features:")

    # Print each selected feature name.
    for column in feature_columns:
        print(f"- {column}")

    # First-time senders have no earlier average.
    print("\nMissing historical averages:")

    # Count rows with no historical average.
    print(
        featured_transactions[
            "sender_previous_average_amount"
        ].isna().sum()
    )

    # Label the preview of the first ten rows.
    print("\nFirst 10 transactions:")

    # Show time, sender, current amount, and history statistics.
    print(
        featured_transactions[
            [
                "step",
                "nameOrig",
                "amount",
                *feature_columns,
            ]
        ].head(10).to_string(index=False)
    )

    # Show where the processed CSV was saved.
    print(f"\nSaved feature dataset: {OUTPUT_FILE}")


# Run main only when this script is executed directly.
if __name__ == "__main__":
    main()
