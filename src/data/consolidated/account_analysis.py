"""Account, transaction-network, novelty, amount, and velocity summaries.

The words sender/recipient here refer to PaySim's ``nameOrig``/``nameDest``
transaction fields; they do not imply verified real-world account identity.
"""

from typing import Any
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__:
    from .paysim_io import load_dataset
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.data.consolidated.paysim_io import load_dataset


def _activity_distribution(activity: pd.Series) -> pd.Series:
    """Count accounts by their transaction count."""
    return activity.value_counts().sort_index()


def _max_velocity(group: pd.DataFrame, window_hours: int) -> int:
    """Find the maximum count in inclusive integer-step rolling windows."""
    ordered = group.sort_values("step")
    steps = ordered["step"].to_numpy()
    counts = ordered["transaction_count"].to_numpy()
    cumulative = np.concatenate(([0], np.cumsum(counts)))
    left = np.searchsorted(steps, steps - window_hours + 1, side="left")
    totals = cumulative[np.arange(len(counts)) + 1] - cumulative[left]
    return int(totals.max())


def analyze_account_activity(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize unique accounts and sender/recipient transaction frequencies."""
    sender_activity = df.groupby("nameOrig").size()
    recipient_activity = df.groupby("nameDest").size()
    all_accounts = pd.concat(
        [df["nameOrig"], df["nameDest"]], ignore_index=True
    ).nunique()
    return {
        "total_transactions": len(df),
        "unique_senders": int(df["nameOrig"].nunique()),
        "unique_recipients": int(df["nameDest"].nunique()),
        "unique_accounts_overall": int(all_accounts),
        "sender_activity": sender_activity,
        "recipient_activity": recipient_activity,
        "sender_distribution": _activity_distribution(sender_activity),
        "sender_distribution_percent": _activity_distribution(
            sender_activity
        ).div(sender_activity.size).mul(100),
        "recipient_distribution": _activity_distribution(recipient_activity),
        "recipient_distribution_percent": _activity_distribution(
            recipient_activity
        ).div(recipient_activity.size).mul(100),
        "repeated_senders": int((sender_activity > 1).sum()),
        "repeated_recipients": int((recipient_activity > 1).sum()),
        "maximum_sender_transactions": int(sender_activity.max()),
        "maximum_recipient_transactions": int(recipient_activity.max()),
        "top_senders": sender_activity.sort_values(ascending=False).head(10),
        "top_recipients": recipient_activity.sort_values(ascending=False).head(10),
    }


def analyze_account_connections(df: pd.DataFrame) -> dict[str, Any]:
    """Count distinct sender-recipient pairs and fan-in/fan-out metrics."""
    pairs = df[["nameOrig", "nameDest"]].drop_duplicates()
    sender_fanout = pairs.groupby("nameOrig")["nameDest"].size()
    recipient_fanin = pairs.groupby("nameDest")["nameOrig"].size()
    return {
        "total_transactions": len(df),
        "unique_sender_recipient_pairs": len(pairs),
        "repeated_pair_transactions": len(df) - len(pairs),
        "sender_fanout": sender_fanout,
        "recipient_fanin": recipient_fanin,
        "senders_with_multiple_recipients": int((sender_fanout > 1).sum()),
        "recipients_with_multiple_senders": int((recipient_fanin > 1).sum()),
        "maximum_distinct_recipients": int(sender_fanout.max()),
        "maximum_distinct_senders": int(recipient_fanin.max()),
    }


def analyze_recipient_activity(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize incoming transactions and distinct senders per recipient."""
    transactions = df.groupby("nameDest").size()
    unique_senders = df.groupby("nameDest")["nameOrig"].nunique()
    total = len(transactions)
    distribution = _activity_distribution(transactions)
    percentages = distribution.div(total).mul(100)
    return {
        "transaction_distribution": distribution,
        "transaction_distribution_percent": percentages,
        "unique_senders_per_recipient": unique_senders,
        "recipients_with_multiple_senders": int((unique_senders > 1).sum()),
        "maximum_unique_senders": int(unique_senders.max()),
        "top_recipients_by_transaction_count": transactions.sort_values(
            ascending=False
        ).head(10),
        "top_recipients_by_unique_senders": unique_senders.sort_values(
            ascending=False
        ).head(10),
    }


def analyze_sender_behavior(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize sender transaction amounts, fraud labels, and transaction types."""
    sender_amount = df.groupby("nameOrig").agg(
        transaction_count=("amount", "count"),
        average_amount=("amount", "mean"),
        median_amount=("amount", "median"),
        minimum_amount=("amount", "min"),
        maximum_amount=("amount", "max"),
        fraud_transactions=("isFraud", "sum"),
    )
    repeated = sender_amount.loc[sender_amount["transaction_count"] > 1].copy()
    repeated["amount_range"] = (
        repeated["maximum_amount"] - repeated["minimum_amount"]
    )
    sender_type_count = df.groupby("nameOrig")["type"].nunique()
    repeated_type_count = sender_type_count.reindex(repeated.index)
    fraud_by_sender = df.groupby("nameOrig")["isFraud"].sum().reindex(repeated.index)
    return {
        "overall_transaction_type_counts": df["type"].value_counts(),
        "sender_amount_statistics": sender_amount,
        "repeated_sender_amount_statistics": repeated,
        "mean_amount_range_for_repeated_senders": repeated["amount_range"].mean(),
        "maximum_amount_range_for_repeated_senders": repeated["amount_range"].max(),
        "mean_average_amount_for_repeated_senders": repeated["average_amount"].mean(),
        "unique_senders": len(sender_amount),
        "repeated_senders": len(repeated),
        "maximum_transactions_by_sender": int(
            sender_amount["transaction_count"].max()
        ),
        "top_senders_by_amount_range": repeated.sort_values(
            "amount_range", ascending=False
        ).head(10),
        "repeated_senders_with_fraud": int(
            (repeated["fraud_transactions"] > 0).sum()
        ),
        "repeated_senders_with_variable_amounts": int(
            (repeated["amount_range"] > 0).sum()
        ),
        "distinct_transaction_types_per_sender": sender_type_count,
        "senders_by_distinct_type_count": _activity_distribution(sender_type_count),
        "senders_using_multiple_types": int((sender_type_count > 1).sum()),
        "repeated_senders_using_multiple_types": int(
            (repeated_type_count > 1).sum()
        ),
        "fraud_associated_repeated_senders_using_multiple_types": int(
            ((fraud_by_sender > 0) & (repeated_type_count > 1)).sum()
        ),
    }


def analyze_recipient_amounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize amount count/mean/median/range for every recipient."""
    stats = df.groupby("nameDest")["amount"].agg(
        transaction_count="count",
        mean_amount="mean",
        median_amount="median",
        min_amount="min",
        max_amount="max",
    )
    stats["amount_range"] = stats["max_amount"] - stats["min_amount"]
    repeated = stats.loc[stats["transaction_count"] > 1]
    return {
        "recipient_statistics": stats,
        "unique_recipients": len(stats),
        "recipients_with_multiple_transactions": len(repeated),
        "repeated_recipient_summary": repeated.describe(),
        "top_recipients_by_average_amount": stats.sort_values(
            "mean_amount", ascending=False
        ).head(10),
        "top_recipients_by_amount_range": stats.sort_values(
            "amount_range", ascending=False
        ).head(10),
        "fraud_associated_recipients": int(
            df.loc[df["isFraud"] == 1, "nameDest"].nunique()
        ),
    }


def analyze_recipient_connections(df: pd.DataFrame) -> dict[str, Any]:
    """Return each recipient's transaction count and distinct-sender count."""
    return {
        "transactions_per_recipient": df.groupby("nameDest").size(),
        "unique_senders_per_recipient": df.groupby("nameDest")[
            "nameOrig"
        ].nunique(),
    }


def analyze_sender_recipient_novelty(df: pd.DataFrame) -> dict[str, Any]:
    """Classify first-seen versus repeated sender-recipient transactions.

    Sorting is stable by ``step``; ties therefore retain CSV row order, as in
    the original script. PaySim steps represent hours, so same-hour rows have
    no finer timestamp ordering. First-time means first in this dataset order,
    not first in real-world history.
    """
    ordered = df.sort_values("step", kind="stable").reset_index(drop=True)
    ordered["is_new_recipient"] = ~ordered.duplicated(
        subset=["nameOrig", "nameDest"], keep="first"
    )
    counts = ordered["is_new_recipient"].value_counts()
    new_count = int(counts.get(True, 0))
    repeat_count = int(counts.get(False, 0))
    return {
        "first_time_recipient_transactions": new_count,
        "previously_contacted_recipient_transactions": repeat_count,
        "first_time_percentage": new_count / len(ordered) * 100,
        "previously_contacted_percentage": repeat_count / len(ordered) * 100,
        "novelty_by_fraud_label": ordered.groupby(
            ["isFraud", "is_new_recipient"]
        ).size().unstack(fill_value=0),
        "unique_senders": int(ordered["nameOrig"].nunique()),
        "unique_sender_recipient_pairs": int(
            ordered[["nameOrig", "nameDest"]].drop_duplicates().shape[0]
        ),
    }


def analyze_velocity(df: pd.DataFrame) -> dict[str, Any]:
    """Measure peak sender and recipient counts in 1/6/24-hour step windows.

    A window ending at step ``s`` includes steps ``s - window + 1`` through
    ``s``. Only accounts with more than one dataset transaction are listed,
    matching the earlier scripts; maximums are nevertheless at least one for
    senders, as those scripts reported.
    """
    outputs: dict[str, Any] = {}
    for role, column in (("sender", "nameOrig"), ("recipient", "nameDest")):
        activity = df.groupby(column).size()
        repeated_ids = activity[activity > 1].index
        repeated = df.loc[df[column].isin(repeated_ids), [column, "step"]]
        per_step = (
            repeated.groupby([column, "step"])
            .size()
            .reset_index(name="transaction_count")
        )
        results: list[dict[str, Any]] = []
        for account, group in per_step.groupby(column):
            entry: dict[str, Any] = {column: account}
            for window in (1, 6, 24):
                entry[f"transactions_{window}h"] = _max_velocity(group, window)
            results.append(entry)
        velocity = pd.DataFrame(
            results,
            columns=[
                column,
                "transactions_1h",
                "transactions_6h",
                "transactions_24h",
            ],
        )
        outputs[f"{role}_velocity"] = velocity
        if velocity.empty:
            for window in (1, 6, 24):
                outputs[f"{role}_maximum_{window}h"] = (
                    1 if role == "sender" else 0
                )
                outputs[f"{role}_accounts_over_one_{window}h"] = 0
            outputs[f"{role}_top_10_by_24h"] = velocity
            continue

        for window in (1, 6, 24):
            metric = f"transactions_{window}h"
            maximum = int(velocity[metric].max())
            if role == "sender":
                maximum = max(1, maximum)
            outputs[f"{role}_maximum_{window}h"] = maximum
            outputs[f"{role}_accounts_over_one_{window}h"] = int(
                (velocity[metric] > 1).sum()
            )
        outputs[f"{role}_top_10_by_24h"] = velocity.sort_values(
            "transactions_24h", ascending=False
        ).head(10)
    return outputs


def run_all() -> None:
    """Load selected account columns once and print account analyses."""
    df = load_dataset([
        "step", "nameOrig", "nameDest", "type", "amount", "isFraud",
    ])
    analyses = [
        ("ACCOUNT ACTIVITY", analyze_account_activity(df)),
        ("ACCOUNT CONNECTIONS", analyze_account_connections(df)),
        ("RECIPIENT ACTIVITY", analyze_recipient_activity(df)),
        ("SENDER BEHAVIOR AND TYPES", analyze_sender_behavior(df)),
        ("RECIPIENT AMOUNTS", analyze_recipient_amounts(df)),
        ("RECIPIENT CONNECTIONS", analyze_recipient_connections(df)),
        ("SENDER-RECIPIENT NOVELTY", analyze_sender_recipient_novelty(df)),
        ("ACCOUNT VELOCITY", analyze_velocity(df)),
    ]
    for title, results in analyses:
        print(f"\n===== {title} =====")
        for label, result in results.items():
            if isinstance(result, pd.DataFrame) and len(result) > 20:
                print(f"{label} (first 20 rows):\n{result.head(20)}")
            elif isinstance(result, pd.Series) and len(result) > 20:
                print(f"{label} (first 20 rows):\n{result.head(20)}")
            else:
                print(f"{label.replace('_', ' ').title()}:\n{result}")
    print("\nAnalysis completed!")


if __name__ == "__main__":
    run_all()
