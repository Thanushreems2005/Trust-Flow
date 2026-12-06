# Purpose: Summarize PaySim transactions, fraud rates, and sender activity by step.
# Inputs: The raw PaySim CSV, read through the shared paysim_io helper.
# Outputs: Printed hourly summaries only; no files are written.
# How to run: python -m src.data.paysim.temporal_analysis
# Used by: developers studying time patterns and tests/test_paysim_data_analysis.py.

"""PaySim hourly transaction, fraud-rate, and sender-activity summaries."""

# Import path handling for the direct-script import fallback.
from pathlib import Path
# Import sys so direct execution can add the repository root to the import path.
import sys
# Import typing helpers for readable return contracts.
from typing import Any

# Import pandas for grouping and cross-tabulation.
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


# Define the simple hourly transaction count.
def analyze_hourly_transactions(df: pd.DataFrame) -> pd.Series:
    """Count transactions per PaySim ``step`` (the simulation's hourly unit)."""
    # Count rows for every step value.
    return df.groupby("step").size()


# Define the hourly fraud summary.
def analyze_fraud_by_hour(df: pd.DataFrame) -> dict[str, Any]:
    """Return hourly fraud counts, rates, peaks, and low-volume-hour metrics.

    ``average_hourly_rate`` is the unweighted mean of the individual hourly
    percentages, not the overall fraud percentage across all transactions.
    The rate denominator is all transactions observed at that step. A 100%
    rate at a very low-volume hour is descriptive only and should be
    interpreted with its transaction count.
    """
    # Count all transactions and fraud-labelled transactions for each step.
    grouped = df.groupby("step")["isFraud"].agg(
        # Count every row at this step.
        total_transactions="size",
        # Add up the fraud labels at this step.
        fraud_transactions="sum",
    )
    # Calculate the fraud percentage for each step.
    grouped["fraud_rate"] = (
        # Divide fraud rows by all rows.
        grouped["fraud_transactions"] / grouped["total_transactions"] * 100
    )
    # Build a two-column count table for fraud labels at each step.
    fraud_counts = pd.crosstab(df["step"], df["isFraud"]).reindex(
        # Always keep both fraud-label columns.
        columns=[0, 1], fill_value=0
    )
    # Rename the count columns for readable output.
    fraud_counts.columns = ["legitimate", "fraud"]

    # Return the hourly metrics used by the report.
    return {
        # Keep the full per-step summary.
        "hourly_summary": grouped,
        # Keep the per-step label counts.
        "hourly_counts": fraud_counts,
        # Show the first ten steps for a quick preview.
        "first_10_hours": grouped.head(10),
        # Find the step with the highest fraud rate.
        "hour_with_highest_rate": grouped["fraud_rate"].idxmax(),
        # Report the highest hourly fraud rate.
        "highest_hourly_rate": grouped["fraud_rate"].max(),
        # Report the unweighted mean of the hourly rates.
        "average_hourly_rate": grouped["fraud_rate"].mean(),
        # Show the ten steps with the highest fraud rates.
        "top_10_hours_by_rate": grouped.sort_values(
            # Sort from highest rate to lowest rate.
            "fraud_rate", ascending=False
        ).head(10),
        # Count steps with twenty or fewer transactions.
        "hours_with_20_or_fewer_transactions": int(
            # Compare each step's transaction count with the threshold.
            (grouped["total_transactions"] <= 20).sum()
        ),
        # Count steps whose fraud rate is exactly one hundred percent.
        "hours_with_100_percent_fraud_rate": int(
            # Compare each step's fraud rate with one hundred.
            (grouped["fraud_rate"] == 100).sum()
        ),
        # Keep the summary row for step twenty-eight.
        "hour_28": grouped.loc[28],
        # Find the step with the largest number of fraud-labelled rows.
        "hour_with_max_fraud_count": fraud_counts["fraud"].idxmax(),
        # Report the largest hourly fraud count.
        "max_fraud_count_in_hour": int(fraud_counts["fraud"].max()),
        # Count steps with no fraud-labelled rows.
        "hours_with_zero_fraud": int((fraud_counts["fraud"] == 0).sum()),
    }


# Define the sender-activity summary by step.
def analyze_sender_activity_per_hour(df: pd.DataFrame) -> dict[str, Any]:
    """Count transactions per sender and simulation hour."""
    # Count rows for each sender-and-step pair.
    activity = df.groupby(["nameOrig", "step"]).size()
    # Return the activity details used by the report.
    return {
        # Show the first twenty sender-and-step pairs.
        "first_20_sender_hour_pairs": activity.head(20),
        # Count distinct sender-and-step pairs.
        "sender_hour_pair_count": len(activity),
        # Count distinct senders in the dataset.
        "unique_senders": int(df["nameOrig"].nunique()),
        # Report the largest number of transactions by one sender in one step.
        "maximum_transactions_by_sender_in_hour": int(activity.max()),
        # Keep the full activity series for reuse.
        "activity": activity,
    }


# Define the entry point that prints all temporal summaries.
def run_all() -> None:
    """Load selected temporal columns once and print the hourly analyses."""
    # Load only the columns required by these analyses.
    df = load_dataset(["step", "isFraud", "nameOrig"])
    # Calculate the hourly transaction counts.
    hourly = analyze_hourly_transactions(df)
    # Print a clear section title for transaction counts.
    print("===== TRANSACTIONS PER HOUR =====")
    # Print how many hourly steps were observed.
    print("Total hours:", hourly.size)
    # Print the first observed step.
    print("First hour:", hourly.index.min())
    # Print the last observed step.
    print("Last hour:", hourly.index.max())
    # Show the first ten hourly counts.
    print("First 10 hours:\n", hourly.head(10))
    # Print the average number of transactions per step.
    print("Average per hour:", round(hourly.mean(), 2))
    # Print the largest hourly transaction count.
    print("Maximum per hour:", hourly.max())
    # Print the smallest hourly transaction count.
    print("Minimum per hour:", hourly.min())

    # Calculate the hourly fraud metrics.
    fraud = analyze_fraud_by_hour(df)
    # Print a clear section title for fraud rates.
    print("\n===== FRAUD ACTIVITY PER HOUR =====")
    # Print each fraud metric with a readable heading.
    for label, result in fraud.items():
        # Skip the full summary table because it is too large for this report.
        if label == "hourly_summary":
            # Move to the next metric.
            continue
        # Turn snake_case labels into titles and print the result below.
        print(f"\n{label.replace('_', ' ').title()}:\n{result}")
    # Explain how the average hourly rate is calculated.
    print(
        "\nInterpretation: average hourly fraud rate is the unweighted mean "
        "of hourly percentages, not the overall dataset fraud percentage."
    )
    # Explain why the step-28 rate needs its transaction count.
    print(
        "Hour 28's rate is based on "
        # Report the exact number of transactions at step twenty-eight.
        f"{int(fraud['hour_28']['total_transactions'])} transactions; "
        "a 100% rate from a small count is not evidence that the hour is "
        "generally high-risk."
    )

    # Calculate sender activity by step.
    sender_hour = analyze_sender_activity_per_hour(df)
    # Print a clear section title for sender activity.
    print("\n===== SENDER ACTIVITY PER HOUR =====")
    # Print each sender metric with a readable heading.
    for label, result in sender_hour.items():
        # Skip the full activity series because it is too large for this report.
        if label != "activity":
            # Turn snake_case labels into titles and print the result below.
            print(f"{label.replace('_', ' ').title()}:\n{result}")
    # Print a final line so a completed run is easy to spot.
    print("\nAnalysis completed!")


# Run the analysis when this file is executed directly.
if __name__ == "__main__":
    # Start the printed temporal analysis.
    run_all()
