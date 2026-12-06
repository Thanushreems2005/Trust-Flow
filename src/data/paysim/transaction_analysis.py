# Purpose: Analyze PaySim amounts, zero-value rows, and balance consistency.
# Inputs: The raw PaySim CSV, read through the shared paysim_io helper.
# Outputs: Printed summaries only; no files are written.
# How to run: python -m src.data.paysim.transaction_analysis
# Used by: developers exploring transaction behaviour and tests/test_paysim_data_analysis.py.

"""Amount, zero-amount, and balance-consistency analyses."""

# Import path handling for the direct-script import fallback.
from pathlib import Path
# Import sys so direct execution can add the repository root to the import path.
import sys
# Import typing helpers for readable return contracts.
from typing import Any

# Import pandas for grouping and summary calculations.
import pandas as pd

# Use a relative import when this file is imported as part of the package.
if __package__:
    # Import the shared DataFrame loader from the package.
    from .paysim_io import load_dataset
# Fall back to an absolute import when the file is run directly.
else:
    # Add the repository root so the src package can be imported.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    # Import the shared loader using the full package path.
    from src.data.paysim.paysim_io import load_dataset


# Keep the overall percentile choices in one place.
AMOUNT_PERCENTILES = [0.25, 0.50, 0.75, 0.95, 0.99]
# Keep the grouped percentile choices in one place.
GROUPED_AMOUNT_PERCENTILES = [0.95, 0.99]


# Define the main amount summary.
def analyze_amounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize amounts overall and by PaySim transaction/fraud labels.

    The grouped mean, median, minimum, maximum, and count retain the metrics
    reported by the original amount scripts. Percentiles use pandas' default
    linear interpolation. ``isFraud`` remains a transaction label, not an
    account-takeover ground truth.
    """
    # Keep the amount column in a short local name.
    amount = df["amount"]
    # Return all amount views needed by the report.
    return {
        # Summarize all transactions together.
        "overall": pd.Series({
            # Count non-null amounts.
            "count": amount.count(),
            # Report the average amount.
            "mean": amount.mean(),
            # Report the middle amount.
            "median": amount.median(),
            # Report the smallest amount.
            "min": amount.min(),
            # Report the largest amount.
            "max": amount.max(),
            # Report the combined amount.
            "total": amount.sum(),
        }),
        # Compare amounts for legitimate and fraud-labelled rows.
        "by_fraud": df.groupby("isFraud")["amount"].agg(
            # Keep the common distribution statistics.
            ["count", "mean", "median", "min", "max"]
        ),
        # Compare amounts across transaction types.
        "by_type": df.groupby("type")["amount"].agg(
            # Keep the compact distribution statistics used by the report.
            ["count", "mean", "min", "max"]
        ),
        # Compare amounts across both type and fraud label.
        "by_type_and_fraud": df.groupby(
            # Group by the two categorical columns.
            ["type", "isFraud"]
        # Keep the full set of distribution statistics.
        )["amount"].agg(["count", "mean", "median", "min", "max"]),
        # Report overall amount percentiles.
        "percentiles": amount.quantile(AMOUNT_PERCENTILES),
        # Report high percentiles for each type and fraud-label pair.
        "percentiles_by_type_and_fraud": df.groupby(
            # Group by the two categorical columns.
            ["type", "isFraud"]
        # Report only the upper percentiles used in the analysis.
        )["amount"].quantile(GROUPED_AMOUNT_PERCENTILES),
        # Count zero-amount rows by transaction type.
        "zero_by_type": df.loc[df["amount"] == 0, "type"].value_counts(),
        # Count zero-amount rows by fraud label.
        "zero_by_fraud": df.loc[df["amount"] == 0, "isFraud"].value_counts(),
        # Count all zero-amount rows.
        "zero_count": int((amount == 0).sum()),
        # Report zero-amount rows as a percentage of all rows.
        "zero_percentage": float((amount == 0).mean() * 100),
    }


# Define the balance-consistency comparison.
def analyze_balance_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """Compare recorded balance changes with amount, by transaction type.

    Differences within an absolute tolerance of 0.01 are counted as matching,
    as in the original analysis. PaySim may intentionally omit or model some
    destination balances differently; these differences are descriptive and
    are not a direct fraud indicator or evidence of account compromise.
    """
    # Copy the selected columns so derived fields do not alter the caller's frame.
    result = df.copy()
    # Compare sender balance change with the transaction amount.
    result["sender_difference"] = (
        # Start with the opening sender balance.
        result["oldbalanceOrg"] - result["newbalanceOrig"] - result["amount"]
    )
    # Compare recipient balance change with the transaction amount.
    result["receiver_difference"] = (
        # Start with the opening recipient balance.
        result["newbalanceDest"] - result["oldbalanceDest"] - result["amount"]
    )
    # Keep the first character of the recipient ID to separate customer and merchant IDs.
    result["destination_prefix"] = result["nameDest"].str[0]
    # Return the balance checks and the account-prefix breakdown.
    return {
        # Report the average sender difference for each transaction type.
        "sender_mean_difference_by_type": result.groupby("type")[
            # Use the sender-difference field built above.
            "sender_difference"
        ].mean(),
        # Count sender rows whose balance change matches the amount within tolerance.
        "sender_matches_amount": int(
            # Use a small absolute tolerance because floating-point values are approximate.
            (result["sender_difference"].abs() < 0.01).sum()
        ),
        # Report the average recipient difference for each transaction type.
        "receiver_mean_difference_by_type": result.groupby("type")[
            # Use the recipient-difference field built above.
            "receiver_difference"
        ].mean(),
        # Count recipient rows whose balance change matches the amount within tolerance.
        "receiver_matches_amount": int(
            # Use the same small absolute tolerance for receiver balances.
            (result["receiver_difference"].abs() < 0.01).sum()
        ),
        # Count recipient rows for each ID prefix.
        "destination_prefix_counts": result["destination_prefix"].value_counts(),
        # Summarize recipient differences for each ID prefix.
        "receiver_difference_by_prefix": result.groupby(
            # Group by the customer or merchant prefix.
            "destination_prefix"
        # Keep the count and central tendency for each prefix.
        )["receiver_difference"].agg(["count", "mean", "median"]),
    }


# Define the entry point that prints both analyses.
def run_all() -> None:
    """Load only the needed columns once and print all transaction analyses."""
    # Load only the columns required by these analyses.
    df = load_dataset([
        # Include transaction type and amount.
        "type", "amount", "isFraud", "oldbalanceOrg", "newbalanceOrig",
        # Include recipient balances and recipient ID.
        "oldbalanceDest", "newbalanceDest", "nameDest",
    ])

    # Print a clear section title for amount results.
    print("===== TRANSACTION AMOUNT ANALYSIS =====")
    # Print each amount result with a readable heading.
    for label, result in analyze_amounts(df).items():
        # Turn snake_case labels into titles and print the result below.
        print(f"\n{label.replace('_', ' ').title()}:")
        # Print the calculated result.
        print(result)

    # Print a clear section title for balance results.
    print("\n===== BALANCE CONSISTENCY ANALYSIS =====")
    # Print each balance result with a readable heading.
    for label, result in analyze_balance_consistency(df).items():
        # Turn snake_case labels into titles and print the result below.
        print(f"\n{label.replace('_', ' ').title()}:")
        # Print the calculated result.
        print(result)

    # Print a final line so a completed run is easy to spot.
    print("\nAnalysis completed!")


# Run the analysis when this file is executed directly.
if __name__ == "__main__":
    # Start the printed transaction analysis.
    run_all()
