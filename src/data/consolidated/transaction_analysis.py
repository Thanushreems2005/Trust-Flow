"""Amount, zero-amount, and balance-consistency analyses."""

from pathlib import Path
import sys
from typing import Any

import pandas as pd

if __package__:
    from .paysim_io import load_dataset
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.data.consolidated.paysim_io import load_dataset


AMOUNT_PERCENTILES = [0.25, 0.50, 0.75, 0.95, 0.99]
GROUPED_AMOUNT_PERCENTILES = [0.95, 0.99]


def analyze_amounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize amounts overall and by PaySim transaction/fraud labels.

    The grouped mean, median, minimum, maximum, and count retain the metrics
    reported by the original amount scripts. Percentiles use pandas' default
    linear interpolation. ``isFraud`` remains a transaction label, not an
    account-takeover ground truth.
    """
    amount = df["amount"]
    return {
        "overall": pd.Series({
            "count": amount.count(),
            "mean": amount.mean(),
            "median": amount.median(),
            "min": amount.min(),
            "max": amount.max(),
            "total": amount.sum(),
        }),
        "by_fraud": df.groupby("isFraud")["amount"].agg(
            ["count", "mean", "median", "min", "max"]
        ),
        "by_type": df.groupby("type")["amount"].agg(
            ["count", "mean", "min", "max"]
        ),
        "by_type_and_fraud": df.groupby(
            ["type", "isFraud"]
        )["amount"].agg(["count", "mean", "median", "min", "max"]),
        "percentiles": amount.quantile(AMOUNT_PERCENTILES),
        "percentiles_by_type_and_fraud": df.groupby(
            ["type", "isFraud"]
        )["amount"].quantile(GROUPED_AMOUNT_PERCENTILES),
        "zero_by_type": df.loc[df["amount"] == 0, "type"].value_counts(),
        "zero_by_fraud": df.loc[df["amount"] == 0, "isFraud"].value_counts(),
        "zero_count": int((amount == 0).sum()),
        "zero_percentage": float((amount == 0).mean() * 100),
    }


def analyze_balance_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """Compare recorded balance changes with amount, by transaction type.

    Differences within an absolute tolerance of 0.01 are counted as matching,
    as in the original analysis. PaySim may intentionally omit or model some
    destination balances differently; these differences are descriptive and
    are not a direct fraud indicator or evidence of account compromise.
    """
    result = df.copy()
    result["sender_difference"] = (
        result["oldbalanceOrg"] - result["newbalanceOrig"] - result["amount"]
    )
    result["receiver_difference"] = (
        result["newbalanceDest"] - result["oldbalanceDest"] - result["amount"]
    )
    result["destination_prefix"] = result["nameDest"].str[0]
    return {
        "sender_mean_difference_by_type": result.groupby("type")[
            "sender_difference"
        ].mean(),
        "sender_matches_amount": int(
            (result["sender_difference"].abs() < 0.01).sum()
        ),
        "receiver_mean_difference_by_type": result.groupby("type")[
            "receiver_difference"
        ].mean(),
        "receiver_matches_amount": int(
            (result["receiver_difference"].abs() < 0.01).sum()
        ),
        "destination_prefix_counts": result["destination_prefix"].value_counts(),
        "receiver_difference_by_prefix": result.groupby(
            "destination_prefix"
        )["receiver_difference"].agg(["count", "mean", "median"]),
    }


def run_all() -> None:
    """Load only the needed columns once and print all transaction analyses."""
    df = load_dataset([
        "type", "amount", "isFraud", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "nameDest",
    ])

    print("===== TRANSACTION AMOUNT ANALYSIS =====")
    for label, result in analyze_amounts(df).items():
        print(f"\n{label.replace('_', ' ').title()}:")
        print(result)

    print("\n===== BALANCE CONSISTENCY ANALYSIS =====")
    for label, result in analyze_balance_consistency(df).items():
        print(f"\n{label.replace('_', ' ').title()}:")
        print(result)

    print("\nAnalysis completed!")


if __name__ == "__main__":
    run_all()
