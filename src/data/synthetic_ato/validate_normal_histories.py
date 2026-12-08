# Purpose: Validate the synthetic ATO normal-history CSV against the contract.
# Inputs: A normal-history CSV path from the command line or the default synthetic ATO path.
# Outputs: A validation report on stdout and a non-zero exit code on failure.
# How to run: python -m src.data.synthetic_ato.validate_normal_histories --history-file data/synthetic_ato/normal_account_histories.csv
# Used by: the Part 2 acceptance run and future synthetic ATO pipeline checks.

# Parse the input path without reading any data.
import argparse

# Exit with a non-zero status when validation fails.
import sys

# Resolve the default file path and validation constants.
from pathlib import Path

# Use pandas for the tabular checks.
import pandas as pd

# Import the shared synthetic ATO constants used by the checks.
from src.data.synthetic_ato.config import (
    BALANCE_TOLERANCE,
    HISTORY_STEPS,
    MIN_NORMAL_TX_PER_CUSTOMER,
    NORMAL_HISTORY_FILE,
    OUTPUT_COLUMNS,
)


# Define the recipient kinds the generator is allowed to write.
ALLOWED_RECIPIENT_KINDS = {"merchant", "favourite", "new", "mule"}


# Validate one DataFrame and return every detected problem.
def validate_normal_histories(frame):
    # Start with no errors.
    errors = []
    # Report an empty file immediately because later checks assume rows.
    if frame.empty:
        # Add the empty-file error.
        errors.append("The normal-history file is empty.")
        # Return early because further checks cannot run.
        return errors
    # Find columns that the contract requires but the file lacks.
    missing_columns = [column for column in OUTPUT_COLUMNS if column not in frame.columns]
    # Stop early when the schema is incomplete.
    if missing_columns:
        # Add one clear schema error.
        errors.append(f"Missing required columns: {missing_columns}")
        # Return early so checks do not raise on missing fields.
        return errors
    # Convert step to numeric while leaving bad text as missing.
    steps = pd.to_numeric(frame["step"], errors="coerce")
    # Reject rows whose step is missing or non-integer.
    invalid_steps = frame.loc[steps.isna() | (steps % 1 != 0)]
    # Add an error when any step is invalid.
    if not invalid_steps.empty:
        # Report how many rows failed the step type check.
        errors.append(f"Non-integer or missing step values: {len(invalid_steps)} rows.")
    # Check the history step range only when all steps are numeric.
    if steps.notna().all():
        # Find rows outside the required history window.
        out_of_range = frame.loc[(steps < 1) | (steps > HISTORY_STEPS)]
        # Add an error when any step is outside the window.
        if not out_of_range.empty:
            # Report how many rows fell outside the history window.
            errors.append(f"Steps outside 1-{HISTORY_STEPS}: {len(out_of_range)} rows.")
    # Convert amount to numeric while marking bad text as missing.
    amounts = pd.to_numeric(frame["amount"], errors="coerce")
    # Reject missing, non-finite, or non-positive amounts.
    bad_amounts = frame.loc[amounts.isna() | (amounts <= 0)]
    # Add an error when any amount is invalid.
    if not bad_amounts.empty:
        # Report how many rows had invalid amounts.
        errors.append(f"Non-positive or invalid amounts: {len(bad_amounts)} rows.")
    # Find transactions whose sender and recipient are the same account.
    self_transfers = frame.loc[frame["nameOrig"] == frame["nameDest"]]
    # Add an error when self-transfers exist.
    if not self_transfers.empty:
        # Report how many self-transfers were found.
        errors.append(f"Self-transfers found: {len(self_transfers)} rows.")
    # List the four balance columns that must stay nonnegative.
    balance_columns = [
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    # Check each balance column separately.
    for column in balance_columns:
        # Convert the balance column to numeric while marking bad text as missing.
        values = pd.to_numeric(frame[column], errors="coerce")
        # Find missing, non-finite, or negative balances.
        bad_values = frame.loc[values.isna() | (values < 0)]
        # Add an error when this balance column is invalid.
        if not bad_values.empty:
            # Report the column and row count.
            errors.append(f"Invalid or negative {column}: {len(bad_values)} rows.")
    # Compute the sender arithmetic difference for each row.
    sender_arithmetic = (
        pd.to_numeric(frame["oldbalanceOrg"], errors="coerce")
        - pd.to_numeric(frame["amount"], errors="coerce")
        - pd.to_numeric(frame["newbalanceOrig"], errors="coerce")
    ).abs()
    # Compute the recipient arithmetic difference for each row.
    recipient_arithmetic = (
        pd.to_numeric(frame["oldbalanceDest"], errors="coerce")
        + pd.to_numeric(frame["amount"], errors="coerce")
        - pd.to_numeric(frame["newbalanceDest"], errors="coerce")
    ).abs()
    # Find rows where either side breaks the balance equation beyond tolerance.
    arithmetic_breaks = (sender_arithmetic > BALANCE_TOLERANCE) | (
        recipient_arithmetic > BALANCE_TOLERANCE
    )
    # Add an error when any arithmetic equation fails.
    if arithmetic_breaks.any():
        # Report how many rows broke the balance arithmetic.
        errors.append(
            f"Balance arithmetic violations: {int(arithmetic_breaks.sum())}"
        )
    # Read the event sequence as an integer series.
    sequence = frame["event_sequence"]
    # Reject duplicate event sequences because they break stable ordering.
    if not sequence.is_unique:
        # Count the duplicate entries for the report.
        duplicate_count = int(sequence.duplicated().sum())
        # Add the duplicate-sequence error.
        errors.append(f"Duplicate event_sequence values: {duplicate_count} rows.")
    # Check contiguity only when the sequence is numeric and unique.
    if pd.api.types.is_numeric_dtype(sequence) and sequence.is_unique:
        # Compare the sorted sequence to the expected 1..N range.
        expected_sequence = pd.RangeIndex(start=1, stop=len(frame) + 1)
        # Convert the actual sorted values to a plain list.
        actual_sequence = sorted(sequence.tolist())
        # Add an error when the sequence is not exactly contiguous.
        if actual_sequence != expected_sequence.tolist():
            # Report the sequence contiguity failure.
            errors.append("event_sequence is not contiguous from 1 to the row count.")
    # Count normal-history transactions per sender.
    sender_counts = frame.groupby("nameOrig").size()
    # Find the customers that fall below the minimum transaction count.
    sparse_customers = sender_counts[sender_counts < MIN_NORMAL_TX_PER_CUSTOMER]
    # Add an error when any customer has too few transactions.
    if not sparse_customers.empty:
        # Report the number of sparse customers.
        errors.append(
            f"Customers below {MIN_NORMAL_TX_PER_CUSTOMER} transactions: "
            f"{len(sparse_customers)}"
        )
    # Check the ATO label column for any non-zero values.
    bad_ato_labels = frame.loc[pd.to_numeric(frame["isATO"], errors="coerce") != 0]
    # Add an error when normal rows carry an ATO label.
    if not bad_ato_labels.empty:
        # Report how many rows had a non-zero isATO value.
        errors.append(f"Rows with isATO not equal to 0: {len(bad_ato_labels)}")
    # Check the scenario label column for non-normal values.
    bad_scenarios = frame.loc[frame["ato_scenario"].astype(str) != "normal_history"]
    # Add an error when the scenario label is wrong.
    if not bad_scenarios.empty:
        # Report how many rows had the wrong scenario label.
        errors.append(f"Rows without normal_history scenario: {len(bad_scenarios)}")
    # Check the fixed history window label.
    bad_windows = frame.loc[frame["window"].astype(str) != "history"]
    # Add an error when rows are outside the history window label.
    if not bad_windows.empty:
        # Report how many rows had the wrong window label.
        errors.append(f"Rows without history window label: {len(bad_windows)}")
    # Check that every row is marked synthetic.
    bad_sources = frame.loc[frame["dataset_source"].astype(str) != "synthetic"]
    # Add an error when any row is not marked synthetic.
    if not bad_sources.empty:
        # Report how many rows had the wrong source label.
        errors.append(f"Rows without synthetic dataset_source: {len(bad_sources)}")
    # Check that every row uses the normal signal label.
    bad_signals = frame.loc[frame["ato_signals"].astype(str) != "normal"]
    # Add an error when any row has a non-normal signal label.
    if not bad_signals.empty:
        # Report how many rows had the wrong signal label.
        errors.append(f"Rows without normal ato_signals: {len(bad_signals)}")
    # Find recipient kinds outside the allowed audit vocabulary.
    bad_recipient_kinds = frame.loc[
        ~frame["recipient_kind"].astype(str).isin(ALLOWED_RECIPIENT_KINDS)
    ]
    # Add an error when unknown recipient kinds appear.
    if not bad_recipient_kinds.empty:
        # Report how many rows had unknown recipient kinds.
        errors.append(f"Unknown recipient_kind values: {len(bad_recipient_kinds)}")
    # Build the sender side of the ledger from the sender balance columns.
    sender_ledger = frame[
        ["event_sequence", "nameOrig", "oldbalanceOrg", "newbalanceOrig"]
    ].rename(
        columns={
            "nameOrig": "account",
            "oldbalanceOrg": "opening",
            "newbalanceOrig": "closing",
        }
    )
    # Build the recipient side of the ledger from the recipient balance columns.
    recipient_ledger = frame[
        ["event_sequence", "nameDest", "oldbalanceDest", "newbalanceDest"]
    ].rename(
        columns={
            "nameDest": "account",
            "oldbalanceDest": "opening",
            "newbalanceDest": "closing",
        }
    )
    # Combine both sides so continuity follows every account across both roles.
    ledger = pd.concat([sender_ledger, recipient_ledger], ignore_index=True)
    # Order each account's events by the global transaction sequence.
    ledger = ledger.sort_values(["account", "event_sequence"], kind="stable")
    # Compare each account's previous closing balance to the next opening balance.
    account_continuity = (
        ledger.groupby("account", sort=False)["closing"].shift(1)
        - ledger["opening"]
    ).abs()
    # Find account events that break continuity beyond tolerance.
    account_breaks = account_continuity > BALANCE_TOLERANCE
    # Add an error when account-level continuity fails.
    if account_breaks.any():
        # Report how many account events broke continuity.
        errors.append(
            f"Account balance continuity breaks: {int(account_breaks.sum())}"
        )
    # Return every error found by the checks.
    return errors


# Parse the validator command-line options.
def parse_args(argv=None):
    # Create the validator argument parser.
    parser = argparse.ArgumentParser(description="Validate synthetic ATO normal histories.")
    # Let callers choose a non-default history file.
    parser.add_argument(
        "--history-file",
        type=Path,
        default=NORMAL_HISTORY_FILE,
        help="Path to the normal-history CSV.",
    )
    # Return the parsed options.
    return parser.parse_args(argv)


# Run the validator from the command line.
def main(argv=None):
    # Parse command-line options.
    args = parse_args(argv)
    # Stop clearly when the file does not exist.
    if not args.history_file.exists():
        # Print the missing-file error.
        print(f"ERROR: history file not found: {args.history_file}")
        # Return a failure exit code.
        return 1
    # Read the normal-history CSV.
    frame = pd.read_csv(args.history_file)
    # Run every contract check.
    errors = validate_normal_histories(frame)
    # Print a clear pass message when no errors were found.
    if not errors:
        # Report the row and customer counts for the pass.
        print(
            f"VALIDATION PASSED: {len(frame):,} rows, "
            f"{frame['nameOrig'].nunique():,} customers."
        )
        # Return a success exit code.
        return 0
    # Print the failure headline.
    print(f"VALIDATION FAILED: {len(errors)} check(s) failed.")
    # Print each error on its own line.
    for error in errors:
        # Prefix each error for readability.
        print(f"- {error}")
    # Return a failure exit code.
    return 1


# Run the command-line entry point only when executed directly.
if __name__ == "__main__":
    # Exit with the validator's status code.
    sys.exit(main())
