# Purpose: Summarize PaySim accounts, connections, novelty, amounts, and velocity.
# Inputs: The raw PaySim CSV, read through the shared paysim_io helper.
# Outputs: Printed account summaries only; no files are written.
# How to run: python -m src.data.paysim.account_analysis
# Used by: developers exploring account patterns and tests/test_paysim_data_analysis.py.

"""Account, transaction-network, novelty, amount, and velocity summaries.

The words sender/recipient here refer to PaySim's ``nameOrig``/``nameDest``
transaction fields; they do not imply verified real-world account identity.
"""

# Import typing helpers for readable return contracts.
from typing import Any
# Import path handling for the direct-script import fallback.
from pathlib import Path
# Import sys so direct execution can add the repository root to the import path.
import sys

# Import numpy for efficient rolling-window calculations.
import numpy as np
# Import pandas for grouping and summary tables.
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


# Define a helper that counts accounts by transaction count.
def _activity_distribution(activity: pd.Series) -> pd.Series:
    """Count accounts by their transaction count."""
    # Count how many accounts have each activity value and sort the result.
    return activity.value_counts().sort_index()


# Define a helper that finds the busiest rolling window for one account.
def _max_velocity(group: pd.DataFrame, window_hours: int) -> int:
    """Find the maximum count in inclusive integer-step rolling windows."""
    # Sort the account's rows by step so the window scan is ordered.
    ordered = group.sort_values("step")
    # Extract the step values as a NumPy array for fast searching.
    steps = ordered["step"].to_numpy()
    # Extract the per-step transaction counts as a NumPy array.
    counts = ordered["transaction_count"].to_numpy()
    # Build a prefix sum so any window total can be computed quickly.
    cumulative = np.concatenate(([0], np.cumsum(counts)))
    # Find the first step inside each inclusive window.
    left = np.searchsorted(steps, steps - window_hours + 1, side="left")
    # Subtract prefix sums to get each window total.
    totals = cumulative[np.arange(len(counts)) + 1] - cumulative[left]
    # Return the largest window total as a normal Python integer.
    return int(totals.max())


# Define the account-activity summary.
def analyze_account_activity(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize unique accounts and sender/recipient transaction frequencies."""
    # Count transactions sent by each account.
    sender_activity = df.groupby("nameOrig").size()
    # Count transactions received by each account.
    recipient_activity = df.groupby("nameDest").size()
    # Count distinct account IDs across both sender and recipient roles.
    all_accounts = pd.concat(
        # Combine sender and recipient IDs into one series.
        [df["nameOrig"], df["nameDest"]], ignore_index=True
    # Count distinct IDs after combining the two roles.
    ).nunique()
    # Return the account-activity metrics.
    return {
        # Count all transactions.
        "total_transactions": len(df),
        # Count distinct senders.
        "unique_senders": int(df["nameOrig"].nunique()),
        # Count distinct recipients.
        "unique_recipients": int(df["nameDest"].nunique()),
        # Count distinct accounts across both roles.
        "unique_accounts_overall": int(all_accounts),
        # Keep the sender transaction counts.
        "sender_activity": sender_activity,
        # Keep the recipient transaction counts.
        "recipient_activity": recipient_activity,
        # Count senders by how many transactions they sent.
        "sender_distribution": _activity_distribution(sender_activity),
        # Express the sender distribution as percentages.
        "sender_distribution_percent": _activity_distribution(
            # Reuse the sender activity counts.
            sender_activity
        # Divide each count by the number of senders.
        ).div(sender_activity.size).mul(100),
        # Count recipients by how many transactions they received.
        "recipient_distribution": _activity_distribution(recipient_activity),
        # Express the recipient distribution as percentages.
        "recipient_distribution_percent": _activity_distribution(
            # Reuse the recipient activity counts.
            recipient_activity
        # Divide each count by the number of recipients.
        ).div(recipient_activity.size).mul(100),
        # Count senders with more than one transaction.
        "repeated_senders": int((sender_activity > 1).sum()),
        # Count recipients with more than one transaction.
        "repeated_recipients": int((recipient_activity > 1).sum()),
        # Report the largest sender transaction count.
        "maximum_sender_transactions": int(sender_activity.max()),
        # Report the largest recipient transaction count.
        "maximum_recipient_transactions": int(recipient_activity.max()),
        # Show the ten busiest senders.
        "top_senders": sender_activity.sort_values(ascending=False).head(10),
        # Show the ten busiest recipients.
        "top_recipients": recipient_activity.sort_values(ascending=False).head(10),
    }


# Define the account-connection summary.
def analyze_account_connections(df: pd.DataFrame) -> dict[str, Any]:
    """Count distinct sender-recipient pairs and fan-in/fan-out metrics."""
    # Keep one row per distinct sender-recipient pair.
    pairs = df[["nameOrig", "nameDest"]].drop_duplicates()
    # Count distinct recipients contacted by each sender.
    sender_fanout = pairs.groupby("nameOrig")["nameDest"].size()
    # Count distinct senders that contacted each recipient.
    recipient_fanin = pairs.groupby("nameDest")["nameOrig"].size()
    # Return the connection metrics.
    return {
        # Count all transactions.
        "total_transactions": len(df),
        # Count distinct sender-recipient pairs.
        "unique_sender_recipient_pairs": len(pairs),
        # Count transactions that repeat an existing pair.
        "repeated_pair_transactions": len(df) - len(pairs),
        # Keep the per-sender fan-out counts.
        "sender_fanout": sender_fanout,
        # Keep the per-recipient fan-in counts.
        "recipient_fanin": recipient_fanin,
        # Count senders that contacted more than one recipient.
        "senders_with_multiple_recipients": int((sender_fanout > 1).sum()),
        # Count recipients that were contacted by more than one sender.
        "recipients_with_multiple_senders": int((recipient_fanin > 1).sum()),
        # Report the largest distinct-recipient count for one sender.
        "maximum_distinct_recipients": int(sender_fanout.max()),
        # Report the largest distinct-sender count for one recipient.
        "maximum_distinct_senders": int(recipient_fanin.max()),
    }


# Define the recipient-activity summary.
def analyze_recipient_activity(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize incoming transactions and distinct senders per recipient."""
    # Count transactions received by each recipient.
    transactions = df.groupby("nameDest").size()
    # Count distinct senders for each recipient.
    unique_senders = df.groupby("nameDest")["nameOrig"].nunique()
    # Count distinct recipients so percentages use the right denominator.
    total = len(transactions)
    # Count recipients by their incoming transaction count.
    distribution = _activity_distribution(transactions)
    # Convert the distribution counts into percentages.
    percentages = distribution.div(total).mul(100)
    # Return the recipient-activity metrics.
    return {
        # Keep the incoming transaction distribution.
        "transaction_distribution": distribution,
        # Keep the incoming transaction percentages.
        "transaction_distribution_percent": percentages,
        # Keep the distinct-sender count for each recipient.
        "unique_senders_per_recipient": unique_senders,
        # Count recipients contacted by more than one sender.
        "recipients_with_multiple_senders": int((unique_senders > 1).sum()),
        # Report the largest distinct-sender count for one recipient.
        "maximum_unique_senders": int(unique_senders.max()),
        # Show the ten recipients with the most transactions.
        "top_recipients_by_transaction_count": transactions.sort_values(
            # Sort from highest count to lowest count.
            ascending=False
        ).head(10),
        # Show the ten recipients with the most distinct senders.
        "top_recipients_by_unique_senders": unique_senders.sort_values(
            # Sort from highest count to lowest count.
            ascending=False
        ).head(10),
    }


# Define the sender-behaviour summary.
def analyze_sender_behavior(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize sender transaction amounts, fraud labels, and transaction types."""
    # Build amount and fraud statistics for each sender.
    sender_amount = df.groupby("nameOrig").agg(
        # Count each sender's transactions.
        transaction_count=("amount", "count"),
        # Calculate each sender's average amount.
        average_amount=("amount", "mean"),
        # Calculate each sender's median amount.
        median_amount=("amount", "median"),
        # Find each sender's smallest amount.
        minimum_amount=("amount", "min"),
        # Find each sender's largest amount.
        maximum_amount=("amount", "max"),
        # Count each sender's fraud-labelled transactions.
        fraud_transactions=("isFraud", "sum"),
    )
    # Keep only senders with more than one transaction and copy their statistics.
    repeated = sender_amount.loc[sender_amount["transaction_count"] > 1].copy()
    # Calculate the amount range for each repeated sender.
    repeated["amount_range"] = (
        # Subtract the smallest amount from the largest amount.
        repeated["maximum_amount"] - repeated["minimum_amount"]
    )
    # Count distinct transaction types used by each sender.
    sender_type_count = df.groupby("nameOrig")["type"].nunique()
    # Keep the type counts for repeated senders only.
    repeated_type_count = sender_type_count.reindex(repeated.index)
    # Keep fraud counts for repeated senders only.
    fraud_by_sender = df.groupby("nameOrig")["isFraud"].sum().reindex(repeated.index)
    # Return the sender-behaviour metrics.
    return {
        # Count transactions by type across the full dataset.
        "overall_transaction_type_counts": df["type"].value_counts(),
        # Keep the full per-sender amount statistics.
        "sender_amount_statistics": sender_amount,
        # Keep the amount statistics for repeated senders.
        "repeated_sender_amount_statistics": repeated,
        # Report the average amount range for repeated senders.
        "mean_amount_range_for_repeated_senders": repeated["amount_range"].mean(),
        # Report the largest amount range for a repeated sender.
        "maximum_amount_range_for_repeated_senders": repeated["amount_range"].max(),
        # Report the average average-amount value for repeated senders.
        "mean_average_amount_for_repeated_senders": repeated["average_amount"].mean(),
        # Count distinct senders.
        "unique_senders": len(sender_amount),
        # Count senders with more than one transaction.
        "repeated_senders": len(repeated),
        # Report the largest transaction count for one sender.
        "maximum_transactions_by_sender": int(
            # Use the sender transaction-count column.
            sender_amount["transaction_count"].max()
        ),
        # Show repeated senders with the largest amount ranges.
        "top_senders_by_amount_range": repeated.sort_values(
            # Sort from largest range to smallest range.
            "amount_range", ascending=False
        ).head(10),
        # Count repeated senders with at least one fraud-labelled transaction.
        "repeated_senders_with_fraud": int(
            # Compare each repeated sender's fraud count with zero.
            (repeated["fraud_transactions"] > 0).sum()
        ),
        # Count repeated senders whose amounts vary.
        "repeated_senders_with_variable_amounts": int(
            # Compare each repeated sender's amount range with zero.
            (repeated["amount_range"] > 0).sum()
        ),
        # Keep the distinct-type count for each sender.
        "distinct_transaction_types_per_sender": sender_type_count,
        # Count senders by how many distinct transaction types they use.
        "senders_by_distinct_type_count": _activity_distribution(sender_type_count),
        # Count senders that use more than one transaction type.
        "senders_using_multiple_types": int((sender_type_count > 1).sum()),
        # Count repeated senders that use more than one transaction type.
        "repeated_senders_using_multiple_types": int(
            # Compare each repeated sender's type count with one.
            (repeated_type_count > 1).sum()
        ),
        # Count fraud-associated repeated senders that use multiple types.
        "fraud_associated_repeated_senders_using_multiple_types": int(
            # Require both a fraud count and more than one transaction type.
            ((fraud_by_sender > 0) & (repeated_type_count > 1)).sum()
        ),
    }


# Define the recipient-amount summary.
def analyze_recipient_amounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize amount count/mean/median/range for every recipient."""
    # Build amount statistics for each recipient.
    stats = df.groupby("nameDest")["amount"].agg(
        # Count each recipient's transactions.
        transaction_count="count",
        # Calculate each recipient's average amount.
        mean_amount="mean",
        # Calculate each recipient's median amount.
        median_amount="median",
        # Find each recipient's smallest amount.
        min_amount="min",
        # Find each recipient's largest amount.
        max_amount="max",
    )
    # Calculate the amount range for each recipient.
    stats["amount_range"] = stats["max_amount"] - stats["min_amount"]
    # Keep recipients with more than one transaction.
    repeated = stats.loc[stats["transaction_count"] > 1]
    # Return the recipient-amount metrics.
    return {
        # Keep the full per-recipient statistics.
        "recipient_statistics": stats,
        # Count distinct recipients.
        "unique_recipients": len(stats),
        # Count recipients with more than one transaction.
        "recipients_with_multiple_transactions": len(repeated),
        # Summarize the statistics for repeated recipients.
        "repeated_recipient_summary": repeated.describe(),
        # Show recipients with the highest average amount.
        "top_recipients_by_average_amount": stats.sort_values(
            # Sort from highest average to lowest average.
            "mean_amount", ascending=False
        ).head(10),
        # Show recipients with the largest amount range.
        "top_recipients_by_amount_range": stats.sort_values(
            # Sort from largest range to smallest range.
            "amount_range", ascending=False
        ).head(10),
        # Count distinct recipients that appear on fraud-labelled rows.
        "fraud_associated_recipients": int(
            # Select fraud-labelled recipient IDs and count distinct values.
            df.loc[df["isFraud"] == 1, "nameDest"].nunique()
        ),
    }


# Define the compact recipient-connection summary.
def analyze_recipient_connections(df: pd.DataFrame) -> dict[str, Any]:
    """Return each recipient's transaction count and distinct-sender count."""
    # Return the two per-recipient connection metrics.
    return {
        # Count transactions received by each recipient.
        "transactions_per_recipient": df.groupby("nameDest").size(),
        # Count distinct senders for each recipient.
        "unique_senders_per_recipient": df.groupby("nameDest")[
            # Use sender IDs to count distinct senders.
            "nameOrig"
        ].nunique(),
    }


# Define the first-seen versus repeated recipient analysis.
def analyze_sender_recipient_novelty(df: pd.DataFrame) -> dict[str, Any]:
    """Classify first-seen versus repeated sender-recipient transactions.

    Sorting is stable by ``step``; ties therefore retain CSV row order, as in
    the original script. PaySim steps represent hours, so same-hour rows have
    no finer timestamp ordering. First-time means first in this dataset order,
    not first in real-world history.
    """
    # Sort by step with a stable sort so same-step rows keep their CSV order.
    ordered = df.sort_values("step", kind="stable").reset_index(drop=True)
    # Mark the first appearance of each sender-recipient pair.
    ordered["is_new_recipient"] = ~ordered.duplicated(
        # Treat the sender-recipient pair as the identity of the relationship.
        subset=["nameOrig", "nameDest"], keep="first"
    )
    # Count first-seen and repeated relationship rows.
    counts = ordered["is_new_recipient"].value_counts()
    # Read the first-seen count, defaulting to zero if the label is absent.
    new_count = int(counts.get(True, 0))
    # Read the repeated count, defaulting to zero if the label is absent.
    repeat_count = int(counts.get(False, 0))
    # Return the novelty metrics.
    return {
        # Count first-time sender-recipient transactions.
        "first_time_recipient_transactions": new_count,
        # Count transactions with a previously contacted recipient.
        "previously_contacted_recipient_transactions": repeat_count,
        # Report first-time rows as a percentage of all rows.
        "first_time_percentage": new_count / len(ordered) * 100,
        # Report repeated rows as a percentage of all rows.
        "previously_contacted_percentage": repeat_count / len(ordered) * 100,
        # Count novelty rows for each fraud label.
        "novelty_by_fraud_label": ordered.groupby(
            # Group by fraud label and novelty flag.
            ["isFraud", "is_new_recipient"]
        # Put the novelty flag in columns for a readable table.
        ).size().unstack(fill_value=0),
        # Count distinct senders after the stable sort.
        "unique_senders": int(ordered["nameOrig"].nunique()),
        # Count distinct sender-recipient pairs.
        "unique_sender_recipient_pairs": int(
            # Drop duplicate pairs and count the remaining rows.
            ordered[["nameOrig", "nameDest"]].drop_duplicates().shape[0]
        ),
    }


# Define the sender and recipient velocity analysis.
def analyze_velocity(df: pd.DataFrame) -> dict[str, Any]:
    """Measure peak sender and recipient counts in 1/6/24-hour step windows.

    A window ending at step ``s`` includes steps ``s - window + 1`` through
    ``s``. Only accounts with more than one dataset transaction are listed,
    matching the earlier scripts; maximums are nevertheless at least one for
    senders, as those scripts reported.
    """
    # Start an output dictionary that will hold both roles.
    outputs: dict[str, Any] = {}
    # Process senders first and recipients second.
    for role, column in (("sender", "nameOrig"), ("recipient", "nameDest")):
        # Count transactions for each account in this role.
        activity = df.groupby(column).size()
        # Keep only accounts with more than one transaction.
        repeated_ids = activity[activity > 1].index
        # Select repeated accounts and the step column.
        repeated = df.loc[df[column].isin(repeated_ids), [column, "step"]]
        # Count transactions per account per step and name the count column.
        per_step = (
            # Group by account and step.
            repeated.groupby([column, "step"])
            # Count the rows in each group.
            .size()
            # Turn the grouped series into a frame with a named count column.
            .reset_index(name="transaction_count")
        )
        # Start the list of per-account velocity rows.
        results: list[dict[str, Any]] = []
        # Calculate velocity for each repeated account.
        for account, group in per_step.groupby(column):
            # Start an entry with the account identifier.
            entry: dict[str, Any] = {column: account}
            # Calculate the maximum count for each requested window.
            for window in (1, 6, 24):
                # Store the window result under a descriptive key.
                entry[f"transactions_{window}h"] = _max_velocity(group, window)
            # Add the account entry to the list.
            results.append(entry)
        # Build a DataFrame with a stable column order.
        velocity = pd.DataFrame(
            # Use the collected rows.
            results,
            # Keep the account column first, then the three window metrics.
            columns=[
                column,
                "transactions_1h",
                "transactions_6h",
                "transactions_24h",
            ],
        )
        # Store this role's full velocity table.
        outputs[f"{role}_velocity"] = velocity
        # Handle the case where no account has more than one transaction.
        if velocity.empty:
            # Store zero or one defaults for each window.
            for window in (1, 6, 24):
                # Use one as the sender default and zero for recipients.
                outputs[f"{role}_maximum_{window}h"] = (
                    1 if role == "sender" else 0
                )
                # Record that no account exceeded one transaction in the window.
                outputs[f"{role}_accounts_over_one_{window}h"] = 0
            # Keep an empty top-ten table for a consistent output shape.
            outputs[f"{role}_top_10_by_24h"] = velocity
            # Move to the next role.
            continue

        # Summarize the full velocity table when at least one account exists.
        for window in (1, 6, 24):
            # Build the metric column name for this window.
            metric = f"transactions_{window}h"
            # Find the largest value in the metric column.
            maximum = int(velocity[metric].max())
            # Keep the sender maximum at least one, matching the older scripts.
            if role == "sender":
                # Raise the maximum to one when the table is non-empty.
                maximum = max(1, maximum)
            # Store the maximum for this role and window.
            outputs[f"{role}_maximum_{window}h"] = maximum
            # Count accounts that exceeded one transaction in the window.
            outputs[f"{role}_accounts_over_one_{window}h"] = int(
                # Compare each account's window count with one.
                (velocity[metric] > 1).sum()
            )
        # Show the ten fastest accounts by the twenty-four-hour window.
        outputs[f"{role}_top_10_by_24h"] = velocity.sort_values(
            # Sort from highest count to lowest count.
            "transactions_24h", ascending=False
        ).head(10)
    # Return all sender and recipient velocity outputs.
    return outputs


# Define the entry point that prints all account summaries.
def run_all() -> None:
    """Load selected account columns once and print account analyses."""
    # Load only the columns required by these analyses.
    df = load_dataset([
        # Include time, account IDs, type, amount, and fraud label.
        "step", "nameOrig", "nameDest", "type", "amount", "isFraud",
    ])
    # Build the ordered list of analysis sections.
    analyses = [
        # Compare sender and recipient activity.
        ("ACCOUNT ACTIVITY", analyze_account_activity(df)),
        # Compare distinct connections and fan-in/fan-out.
        ("ACCOUNT CONNECTIONS", analyze_account_connections(df)),
        # Summarize recipient activity.
        ("RECIPIENT ACTIVITY", analyze_recipient_activity(df)),
        # Summarize sender amounts, types, and fraud labels.
        ("SENDER BEHAVIOR AND TYPES", analyze_sender_behavior(df)),
        # Summarize recipient amounts.
        ("RECIPIENT AMOUNTS", analyze_recipient_amounts(df)),
        # Summarize recipient connection counts.
        ("RECIPIENT CONNECTIONS", analyze_recipient_connections(df)),
        # Compare first-seen and repeated relationships.
        ("SENDER-RECIPIENT NOVELTY", analyze_sender_recipient_novelty(df)),
        # Measure one-, six-, and twenty-four-hour velocity.
        ("ACCOUNT VELOCITY", analyze_velocity(df)),
    ]
    # Print each analysis section.
    for title, results in analyses:
        # Print a clear section title.
        print(f"\n===== {title} =====")
        # Print each result in the section.
        for label, result in results.items():
            # Limit large DataFrames to twenty rows for readable output.
            if isinstance(result, pd.DataFrame) and len(result) > 20:
                # Print the label and the first twenty rows.
                print(f"{label} (first 20 rows):\n{result.head(20)}")
            # Limit large Series to twenty rows for readable output.
            elif isinstance(result, pd.Series) and len(result) > 20:
                # Print the label and the first twenty rows.
                print(f"{label} (first 20 rows):\n{result.head(20)}")
            # Print small results in full.
            else:
                # Turn snake_case labels into titles and print the result below.
                print(f"{label.replace('_', ' ').title()}:\n{result}")
    # Print a final line so a completed run is easy to spot.
    print("\nAnalysis completed!")


# Run the analysis when this file is executed directly.
if __name__ == "__main__":
    # Start the printed account analysis.
    run_all()
