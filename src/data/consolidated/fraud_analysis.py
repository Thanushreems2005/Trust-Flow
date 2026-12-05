"""Exploratory analyses of PaySim's transaction fraud labels and flag."""

from pathlib import Path
import sys
from typing import Any

import pandas as pd

if __package__:
    from .paysim_io import load_dataset
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.data.consolidated.paysim_io import load_dataset


def analyze_flag_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Count combinations of ``isFraud`` and ``isFlaggedFraud``.

    The resulting table compares the simulator's transaction-level fraud label
    with its separate flag. It is not a classification evaluation against
    verified account-takeover incidents.
    """
    return pd.crosstab(
        df["isFraud"],
        df["isFlaggedFraud"],
        dropna=False,
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)


def analyze_fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Count legitimate/fraud-labelled transactions and label rate by type."""
    counts = pd.crosstab(df["type"], df["isFraud"]).reindex(
        columns=[0, 1], fill_value=0
    )
    counts.columns = ["Legitimate", "Fraud"]
    counts["Total"] = counts["Legitimate"] + counts["Fraud"]
    counts["Fraud_Percentage"] = counts["Fraud"].div(counts["Total"]).mul(100)
    return counts


def analyze_fraud_associated_accounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize accounts and transaction details present on fraud-labelled rows.

    These are accounts involved in rows where PaySim's ``isFraud`` is 1. This
    does not establish that an account was taken over or that every account
    appearing on such a row is malicious.
    """
    fraud = df.loc[df["isFraud"] == 1].copy()
    sender_counts = fraud.groupby("nameOrig").size()
    recipient_counts = fraud.groupby("nameDest").size()
    fraud["destination_prefix"] = fraud["nameDest"].str[0]
    return {
        "fraud_transaction_count": len(fraud),
        "unique_fraud_senders": int(fraud["nameOrig"].nunique()),
        "unique_fraud_recipients": int(fraud["nameDest"].nunique()),
        "repeated_fraud_senders": int((sender_counts > 1).sum()),
        "repeated_fraud_recipients": int((recipient_counts > 1).sum()),
        "top_recipients": recipient_counts.sort_values(ascending=False).head(10),
        "top_senders": sender_counts.sort_values(ascending=False).head(10),
        "destination_prefix_counts": fraud["destination_prefix"].value_counts(),
        "transaction_type_counts": fraud["type"].value_counts(),
    }


def run_all() -> None:
    """Load the selected fraud columns once and print all fraud summaries."""
    df = load_dataset([
        "isFraud", "isFlaggedFraud", "type", "nameOrig", "nameDest",
    ])
    print("===== FRAUD FLAG COMBINATIONS =====")
    print(analyze_flag_agreement(df))
    print("\n===== FRAUD BY TRANSACTION TYPE =====")
    print(analyze_fraud_by_type(df).round(4))
    print("\n===== FRAUD-ASSOCIATED ACCOUNT ANALYSIS =====")
    for label, result in analyze_fraud_associated_accounts(df).items():
        print(f"\n{label.replace('_', ' ').title()}:")
        print(result)
    print("\nAnalysis completed!")


if __name__ == "__main__":
    run_all()
