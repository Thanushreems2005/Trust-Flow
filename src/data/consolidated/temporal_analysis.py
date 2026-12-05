"""PaySim hourly transaction, fraud-rate, and sender-activity summaries."""

from pathlib import Path
import sys
from typing import Any

import pandas as pd

if __package__:
    from .paysim_io import load_dataset
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.data.consolidated.paysim_io import load_dataset


def analyze_hourly_transactions(df: pd.DataFrame) -> pd.Series:
    """Count transactions per PaySim ``step`` (the simulation's hourly unit)."""
    return df.groupby("step").size()


def analyze_fraud_by_hour(df: pd.DataFrame) -> dict[str, Any]:
    """Return hourly fraud counts, rates, peaks, and low-volume-hour metrics.

    ``average_hourly_rate`` is the unweighted mean of the individual hourly
    percentages, not the overall fraud percentage across all transactions.
    The rate denominator is all transactions observed at that step. A 100%
    rate at a very low-volume hour is descriptive only and should be
    interpreted with its transaction count.
    """
    grouped = df.groupby("step")["isFraud"].agg(
        total_transactions="size",
        fraud_transactions="sum",
    )
    grouped["fraud_rate"] = (
        grouped["fraud_transactions"] / grouped["total_transactions"] * 100
    )
    fraud_counts = pd.crosstab(df["step"], df["isFraud"]).reindex(
        columns=[0, 1], fill_value=0
    )
    fraud_counts.columns = ["legitimate", "fraud"]

    return {
        "hourly_summary": grouped,
        "hourly_counts": fraud_counts,
        "first_10_hours": grouped.head(10),
        "hour_with_highest_rate": grouped["fraud_rate"].idxmax(),
        "highest_hourly_rate": grouped["fraud_rate"].max(),
        "average_hourly_rate": grouped["fraud_rate"].mean(),
        "top_10_hours_by_rate": grouped.sort_values(
            "fraud_rate", ascending=False
        ).head(10),
        "hours_with_20_or_fewer_transactions": int(
            (grouped["total_transactions"] <= 20).sum()
        ),
        "hours_with_100_percent_fraud_rate": int(
            (grouped["fraud_rate"] == 100).sum()
        ),
        "hour_28": grouped.loc[28],
        "hour_with_max_fraud_count": fraud_counts["fraud"].idxmax(),
        "max_fraud_count_in_hour": int(fraud_counts["fraud"].max()),
        "hours_with_zero_fraud": int((fraud_counts["fraud"] == 0).sum()),
    }


def analyze_sender_activity_per_hour(df: pd.DataFrame) -> dict[str, Any]:
    """Count transactions per sender and simulation hour."""
    activity = df.groupby(["nameOrig", "step"]).size()
    return {
        "first_20_sender_hour_pairs": activity.head(20),
        "sender_hour_pair_count": len(activity),
        "unique_senders": int(df["nameOrig"].nunique()),
        "maximum_transactions_by_sender_in_hour": int(activity.max()),
        "activity": activity,
    }


def run_all() -> None:
    """Load selected temporal columns once and print the hourly analyses."""
    df = load_dataset(["step", "isFraud", "nameOrig"])
    hourly = analyze_hourly_transactions(df)
    print("===== TRANSACTIONS PER HOUR =====")
    print("Total hours:", hourly.size)
    print("First hour:", hourly.index.min())
    print("Last hour:", hourly.index.max())
    print("First 10 hours:\n", hourly.head(10))
    print("Average per hour:", round(hourly.mean(), 2))
    print("Maximum per hour:", hourly.max())
    print("Minimum per hour:", hourly.min())

    fraud = analyze_fraud_by_hour(df)
    print("\n===== FRAUD ACTIVITY PER HOUR =====")
    for label, result in fraud.items():
        if label == "hourly_summary":
            continue
        print(f"\n{label.replace('_', ' ').title()}:\n{result}")
    print(
        "\nInterpretation: average hourly fraud rate is the unweighted mean "
        "of hourly percentages, not the overall dataset fraud percentage."
    )
    print(
        "Hour 28's rate is based on "
        f"{int(fraud['hour_28']['total_transactions'])} transactions; "
        "a 100% rate from a small count is not evidence that the hour is "
        "generally high-risk."
    )

    sender_hour = analyze_sender_activity_per_hour(df)
    print("\n===== SENDER ACTIVITY PER HOUR =====")
    for label, result in sender_hour.items():
        if label != "activity":
            print(f"{label.replace('_', ' ').title()}:\n{result}")
    print("\nAnalysis completed!")


if __name__ == "__main__":
    run_all()
