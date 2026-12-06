# Purpose: Explore PaySim's transaction fraud label and separate fraud flag.
# Inputs: The raw PaySim CSV, read through the shared paysim_io helper.
# Outputs: Printed summaries only; no files are written.
# How to run: python -m src.data.paysim.fraud_analysis
# Used by: developers studying fraud labels and tests/test_paysim_data_analysis.py.

"""Exploratory analyses of PaySim's transaction fraud labels and flag."""

# Import path handling for the direct-script import fallback.
from pathlib import Path
# Import sys so direct execution can add the repository root to the import path.
import sys
# Import typing helpers for readable return contracts.
from typing import Any

# Import pandas for cross-tabulation and grouping.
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


# Define the comparison between the fraud label and the simulator flag.
def analyze_flag_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Count combinations of ``isFraud`` and ``isFlaggedFraud``.

    The resulting table compares the simulator's transaction-level fraud label
    with its separate flag. It is not a classification evaluation against
    verified account-takeover incidents.
    """
    # Build a two-by-two count table for the label and flag values.
    return pd.crosstab(
        # Put the fraud label on the rows.
        df["isFraud"],
        # Put the simulator flag on the columns.
        df["isFlaggedFraud"],
        # Keep missing combinations visible instead of dropping them.
        dropna=False,
    # Force both labels into the table so the shape is stable.
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)


# Define the fraud summary by transaction type.
def analyze_fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Count legitimate/fraud-labelled transactions and label rate by type."""
    # Count legitimate and fraud-labelled rows for each transaction type.
    counts = pd.crosstab(df["type"], df["isFraud"]).reindex(
        # Always keep both label columns.
        columns=[0, 1], fill_value=0
    )
    # Rename the numeric label columns for readable output.
    counts.columns = ["Legitimate", "Fraud"]
    # Add a total column for each transaction type.
    counts["Total"] = counts["Legitimate"] + counts["Fraud"]
    # Add the fraud percentage for each transaction type.
    counts["Fraud_Percentage"] = counts["Fraud"].div(counts["Total"]).mul(100)
    # Return the summary table.
    return counts


# Define the account summary for fraud-labelled rows.
def analyze_fraud_associated_accounts(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize accounts and transaction details present on fraud-labelled rows.

    These are accounts involved in rows where PaySim's ``isFraud`` is 1. This
    does not establish that an account was taken over or that every account
    appearing on such a row is malicious.
    """
    # Select fraud-labelled rows and copy them before adding derived fields.
    fraud = df.loc[df["isFraud"] == 1].copy()
    # Count how often each sender appears on a fraud-labelled row.
    sender_counts = fraud.groupby("nameOrig").size()
    # Count how often each recipient appears on a fraud-labelled row.
    recipient_counts = fraud.groupby("nameDest").size()
    # Keep the recipient ID prefix to separate customer and merchant accounts.
    fraud["destination_prefix"] = fraud["nameDest"].str[0]
    # Return the fraud-related account metrics.
    return {
        # Count fraud-labelled transactions.
        "fraud_transaction_count": len(fraud),
        # Count distinct senders on fraud-labelled rows.
        "unique_fraud_senders": int(fraud["nameOrig"].nunique()),
        # Count distinct recipients on fraud-labelled rows.
        "unique_fraud_recipients": int(fraud["nameDest"].nunique()),
        # Count senders that appear more than once on fraud-labelled rows.
        "repeated_fraud_senders": int((sender_counts > 1).sum()),
        # Count recipients that appear more than once on fraud-labelled rows.
        "repeated_fraud_recipients": int((recipient_counts > 1).sum()),
        # Show the ten most frequent recipients.
        "top_recipients": recipient_counts.sort_values(ascending=False).head(10),
        # Show the ten most frequent senders.
        "top_senders": sender_counts.sort_values(ascending=False).head(10),
        # Count fraud-labelled rows by recipient ID prefix.
        "destination_prefix_counts": fraud["destination_prefix"].value_counts(),
        # Count fraud-labelled rows by transaction type.
        "transaction_type_counts": fraud["type"].value_counts(),
    }


# Define the entry point that prints all fraud summaries.
def run_all() -> None:
    """Load the selected fraud columns once and print all fraud summaries."""
    # Load only the columns required by these analyses.
    df = load_dataset([
        # Include both fraud label columns.
        "isFraud", "isFlaggedFraud", "type", "nameOrig", "nameDest",
    ])
    # Print a clear section title for label-flag combinations.
    print("===== FRAUD FLAG COMBINATIONS =====")
    # Print the label and flag cross-tabulation.
    print(analyze_flag_agreement(df))
    # Print a clear section title for fraud by transaction type.
    print("\n===== FRAUD BY TRANSACTION TYPE =====")
    # Print the type summary with rounded percentages.
    print(analyze_fraud_by_type(df).round(4))
    # Print a clear section title for account-level fraud summaries.
    print("\n===== FRAUD-ASSOCIATED ACCOUNT ANALYSIS =====")
    # Print each account summary with a readable heading.
    for label, result in analyze_fraud_associated_accounts(df).items():
        # Turn snake_case labels into titles and print the result below.
        print(f"\n{label.replace('_', ' ').title()}:")
        # Print the calculated result.
        print(result)
    # Print a final line so a completed run is easy to spot.
    print("\nAnalysis completed!")


# Run the analysis when this file is executed directly.
if __name__ == "__main__":
    # Start the printed fraud analysis.
    run_all()
