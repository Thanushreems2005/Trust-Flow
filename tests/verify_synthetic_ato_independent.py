# Purpose: Independently verify the synthetic_ato CSV against the documented spec and baseline.
# Inputs: data/synthetic_ato/synthetic_ato_transactions.csv and CLI options.
# Outputs: A numbered check table, a V8 leakage table, a V10 ratio snapshot, and a PASS/FAIL summary.
# How to run: python tests/verify_synthetic_ato_independent.py --data-dir data/synthetic_ato
# Used by: manual independent verification after data generation; unittest discovery ignores this file.

# Parse CLI options without importing any src module.
import argparse

# Exit with code 1 when any independent check fails.
import sys

# Match and describe account ID formats with the standard library regex module.
import re

# Resolve the input CSV from the CLI data directory.
from pathlib import Path

# Use numpy for arrays, quantiles, and vectorised checks.
import numpy as np

# Use pandas for CSV loading, grouping, and feature recomputation.
import pandas as pd

# Use scikit-learn only for the independent ROC-AUC calculations.
from sklearn.metrics import roc_auc_score

# Define the exact 19-column combined schema from the spec.
EXPECTED_COLUMNS = [
    # The event step.
    "step",
    # The unique event sequence inside the combined dataset.
    "event_sequence",
    # The transaction type.
    "type",
    # The transaction amount.
    "amount",
    # The sender account ID.
    "nameOrig",
    # The sender balance before the event.
    "oldbalanceOrg",
    # The sender balance after the event.
    "newbalanceOrig",
    # The recipient account ID.
    "nameDest",
    # The recipient balance before the event.
    "oldbalanceDest",
    # The recipient balance after the event.
    "newbalanceDest",
    # The PaySim-style fraud label, intentionally empty here.
    "isFraud",
    # The PaySim-style flagged-fraud label, intentionally empty here.
    "isFlaggedFraud",
    # The account-takeover label.
    "isATO",
    # The scenario label or activity source.
    "ato_scenario",
    # The dataset source label.
    "dataset_source",
    # The compromised-account audit flag.
    "account_compromised",
    # The history, validation, or test window name.
    "window",
    # The recipient-kind audit label.
    "recipient_kind",
    # The audit string describing ATO signals.
    "ato_signals",
]

# Define the integer raw columns.
INTEGER_COLUMNS = [
    # The event step is an integer.
    "step",
    # The event sequence is an integer.
    "event_sequence",
    # The ATO label is an integer.
    "isATO",
    # The compromised flag is an integer.
    "account_compromised",
]

# Define the float raw columns.
FLOAT_COLUMNS = [
    # The amount is a float.
    "amount",
    # The sender opening balance is a float.
    "oldbalanceOrg",
    # The sender closing balance is a float.
    "newbalanceOrig",
    # The recipient opening balance is a float.
    "oldbalanceDest",
    # The recipient closing balance is a float.
    "newbalanceDest",
    # The empty fraud label is read as a float.
    "isFraud",
    # The empty flagged-fraud label is read as a float.
    "isFlaggedFraud",
]

# Define the string raw columns.
STRING_COLUMNS = [
    # The transaction type is a string.
    "type",
    # The sender ID is a string.
    "nameOrig",
    # The recipient ID is a string.
    "nameDest",
    # The scenario label is a string.
    "ato_scenario",
    # The dataset source label is a string.
    "dataset_source",
    # The window label is a string.
    "window",
    # The recipient-kind label is a string.
    "recipient_kind",
    # The signal audit string is a string.
    "ato_signals",
]

# Define the raw labels and audit columns that must never be model features.
AUDIT_COLUMNS = [
    # The ATO label is a target.
    "isATO",
    # The scenario label is audit metadata.
    "ato_scenario",
    # The compromised flag is audit metadata.
    "account_compromised",
    # The source label is audit metadata.
    "dataset_source",
    # The window label is audit metadata.
    "window",
    # The recipient-kind label is audit metadata.
    "recipient_kind",
    # The signal string is audit metadata.
    "ato_signals",
]

# Define raw columns that are legitimate transaction signals, not leakage by themselves.
SIGNAL_COLUMNS = {
    # The amount is a normal transaction input.
    "amount",
}

# Copy the official V2 row counts from docs/synthetic-ato-baseline.md.
V2_EXPECTED_COUNTS = {
    # The combined CSV row count.
    "total": 675816,
    # The normal-history row count.
    "history": 319680,
    # The validation-plus-test row count.
    "post_history": 356136,
    # The positively labelled ATO row count.
    "ato": 1560,
    # The legitimate-lookalike row count.
    "lookalikes": 1894,
}

# Record where the official V2 counts come from.
V2_EXPECTED_SOURCE = "docs/synthetic-ato-baseline.md (Round V2-H baseline)"

# Copy the seed-2026 per-scenario best-feature values from docs/synthetic-ato-baseline.md.
EXPECTED_AUC = {
    # The velocity burst best feature and test AUC.
    "ato_velocity_burst": ("sender_tx_count_this_step", 0.8457),
    # The amount deviation best feature and test AUC.
    "ato_amount_deviation": ("amount_to_prior_median", 0.8836),
    # The unfamiliar recipient best feature and test AUC.
    "ato_unfamiliar_recipient": ("new_recipient_flag", 0.9146),
    # The transaction-type deviation best feature and test AUC.
    "ato_transaction_type_deviation": ("rare_type_flag", 0.7840),
    # The off-hours best feature and test AUC.
    "ato_off_hours": ("off_hours_flag", 0.6551),
    # The low-and-slow best feature and test AUC.
    "ato_low_and_slow": ("sender_tx_count_this_step", 0.6091),
    # The mixed best feature and test AUC.
    "ato_mixed": ("amount_to_prior_median", 0.8737),
}

# Record where the official seed-2026 per-scenario values come from.
EXPECTED_AUC_SOURCE = "docs/synthetic-ato-baseline.md (Round V2-H per-scenario table)"

# Copy the documented amount-ratio bands used for the V10 snapshot.
SCENARIO_RATIO_BANDS = {
    # Amount deviation uses the amount-deviation ratio band.
    "ato_amount_deviation": (1.8, 12.0),
    # Mixed rows use the amount-deviation ratio band.
    "ato_mixed": (1.8, 12.0),
    # Unfamiliar rows use the low-overlap amount band.
    "ato_unfamiliar_recipient": (0.8, 2.0),
    # Type-deviation rows use the unfamiliar amount band.
    "ato_transaction_type_deviation": (0.8, 2.0),
    # Off-hours rows use the unfamiliar amount band.
    "ato_off_hours": (0.8, 2.0),
    # Low-and-slow rows use the closest-to-normal amount band.
    "ato_low_and_slow": (0.6, 1.8),
    # Velocity rows have no fixed amount-ratio band in the spec.
    "ato_velocity_burst": None,
}

# Append one numbered check row to the result list.
def add_result(rows, number, check, measured, expected, passed):
    # Convert the boolean to the visible status text.
    status = "PASS" if passed else "FAIL"
    # Store the five table fields.
    rows.append((number, check, str(measured), str(expected), status))

# Format a numeric value for the visible tables.
def fmt(value):
    # Return a dash for a missing or non-finite value.
    if value is None or not np.isfinite(value):
        # Use a visible placeholder.
        return "NaN"
    # Format real values to four decimal places.
    return f"{value:.4f}"

# Describe an account ID shape as prefix plus numeric length.
def shape_of(value):
    # Match a leading letter prefix and a trailing digit run.
    match = re.fullmatch(r"([A-Za-z]+)([0-9]+)", str(value))
    # Mark anything that does not match.
    if match is None:
        # Return a visible invalid marker.
        return "INVALID"
    # Return the prefix plus the numeric length.
    return f"{match.group(1)}{len(match.group(2))}"

# Compute a Gini coefficient from non-negative counts.
def gini(values):
    # Convert the counts to a sorted float array.
    values = np.sort(np.asarray(values, dtype=float))
    # Handle an empty or all-zero input safely.
    if len(values) == 0 or values.sum() == 0:
        # Return zero when concentration is undefined.
        return 0.0
    # Count the observations.
    n = len(values)
    # Build the cumulative sum of sorted counts.
    cumulative = np.cumsum(values)
    # Return the standard Gini coefficient.
    return float((n + 1.0 - 2.0 * cumulative.sum() / cumulative[-1]) / n)

# Compute the best-direction ROC-AUC for a feature.
def roc_auc_max(labels, values):
    # Convert labels to a binary integer array.
    labels = np.asarray(labels, dtype=int)
    # Convert feature values to a float array.
    values = np.asarray(values, dtype=float)
    # Return NaN when either side has no variation.
    if len(np.unique(labels)) < 2 or len(np.unique(values)) < 2:
        # Signal that the AUC is undefined.
        return float("nan")
    # Score one direction with scikit-learn.
    auc = roc_auc_score(labels, values)
    # Return the better of the two directions.
    return float(max(auc, 1.0 - auc))

# Recompute the documented prior-only features from the CSV.
def compute_features(frame):
    # Sort by the documented event order.
    frame = frame.sort_values(["step", "event_sequence"]).reset_index(drop=True)
    # Mark the first payment from a sender to a recipient.
    frame["new_recipient_flag"] = (~frame.duplicated(["nameOrig", "nameDest"], keep="first")).astype(int)
    # Compute the sender's median amount over strictly earlier events.
    prior_median = frame.groupby("nameOrig", sort=False)["amount"].transform(lambda series: series.shift().expanding().median())
    # Build the amount ratio with the documented no-history fallback.
    frame["amount_to_prior_median"] = np.where(prior_median.isna() | (prior_median == 0), 1.0, frame["amount"] / prior_median)
    # Count the sender's events in the current step up to and including this row.
    frame["sender_tx_count_this_step"] = frame.groupby(["nameOrig", "step"], sort=False).cumcount() + 1
    # Convert the step to the documented hour-of-day value.
    frame["hour"] = frame["step"] % 24
    # Count prior sender events over the full history.
    prior_sender_count = frame.groupby("nameOrig", sort=False).cumcount()
    # Count prior sender events of the same type.
    prior_type_count = frame.groupby(["nameOrig", "type"], sort=False).cumcount()
    # Count prior sender events at the same hour.
    prior_hour_count = frame.groupby(["nameOrig", "hour"], sort=False).cumcount()
    # Compute the sender's prior type share with a zero-history fallback.
    prior_type_share = np.where(prior_sender_count > 0, prior_type_count / prior_sender_count, 0.0)
    # Compute the sender's prior hour share with a zero-history fallback.
    prior_hour_share = np.where(prior_sender_count > 0, prior_hour_count / prior_sender_count, 0.0)
    # Mark rare types using the documented 0.10 prior-share threshold.
    frame["rare_type_flag"] = ((prior_sender_count == 0) | (prior_type_share < 0.10)).astype(int)
    # Mark off-hours rows using the documented 0.10 prior-share threshold.
    frame["off_hours_flag"] = ((prior_sender_count == 0) | (prior_hour_share < 0.10)).astype(int)
    # Return the augmented frame without touching the input file.
    return frame

# Recompute the A9 balance checks from the raw balance columns.
def balance_integrity(frame):
    # Use the documented balance tolerance.
    tolerance = 0.02
    # Count sender arithmetic violations.
    sender_arithmetic = int((np.abs(frame["newbalanceOrig"] - (frame["oldbalanceOrg"] - frame["amount"])) > tolerance).sum())
    # Count recipient arithmetic violations.
    recipient_arithmetic = int((np.abs(frame["newbalanceDest"] - (frame["oldbalanceDest"] + frame["amount"])) > tolerance).sum())
    # Count any negative raw balance.
    negative_balances = int((frame[["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]] < -tolerance).any(axis=1).sum())
    # Count self-transfers.
    self_transfers = int((frame["nameOrig"] == frame["nameDest"]).sum())
    # Keep the last known balance for each account across both roles.
    last_balance = {}
    # Count continuity violations.
    continuity_violations = 0
    # Walk the events in the documented order.
    for row in frame.itertuples(index=False):
        # Check the sender opening balance when the account was seen before.
        if row.nameOrig in last_balance and abs(row.oldbalanceOrg - last_balance[row.nameOrig]) > tolerance:
            # Count one sender continuity violation.
            continuity_violations += 1
        # Check the recipient opening balance when the account was seen before.
        if row.nameDest in last_balance and abs(row.oldbalanceDest - last_balance[row.nameDest]) > tolerance:
            # Count one recipient continuity violation.
            continuity_violations += 1
        # Record the sender closing balance for both future roles.
        last_balance[row.nameOrig] = row.newbalanceOrig
        # Record the recipient closing balance for both future roles.
        last_balance[row.nameDest] = row.newbalanceDest
    # Return all four A9 counts.
    return {
        # The continuity count.
        "continuity": continuity_violations,
        # The combined arithmetic count.
        "arithmetic": sender_arithmetic + recipient_arithmetic,
        # The negative-balance count.
        "negative": negative_balances,
        # The self-transfer count.
        "self": self_transfers,
    }

# Return the V8 leakage-table status for a feature scored in both post-history windows.
def leakage_status(column, validation_auc, test_auc):
    # Allow the documented raw amount signal in either window.
    if column in SIGNAL_COLUMNS:
        # Mark the raw amount as an allowed signal.
        return "SIGNAL"
    # Collect the windows that cross the leakage threshold.
    flagged_windows = []
    # Flag a validation-window feature above the documented threshold.
    if np.isfinite(validation_auc) and validation_auc > 0.60:
        # Record the validation window.
        flagged_windows.append("validation")
    # Flag a test-window feature above the documented threshold.
    if np.isfinite(test_auc) and test_auc > 0.60:
        # Record the test window.
        flagged_windows.append("test")
    # Mark both-window flags explicitly.
    if len(flagged_windows) == 2:
        # Return the both-window status.
        return "FLAG_BOTH"
    # Mark a single-window flag.
    if len(flagged_windows) == 1:
        # Return the named-window status.
        return f"FLAG_{flagged_windows[0].upper()}"
    # Skip a feature that is constant in both windows.
    if not np.isfinite(validation_auc) and not np.isfinite(test_auc):
        # Mark constant or missing features explicitly.
        return "SKIP_CONSTANT"
    # Mark all other features as acceptable.
    return "OK"

# Build the V8 leakage table from validation and test-window rows.
def leakage_table(frame):
    # Select the validation-window rows.
    validation = frame[frame["window"] == "validation"].copy()
    # Select the test-window rows.
    test = frame[frame["window"] == "test"].copy()
    # Extract the validation label once.
    validation_labels = validation["isATO"].astype(int).to_numpy()
    # Extract the test label once.
    test_labels = test["isATO"].astype(int).to_numpy()
    # Start the visible table rows.
    rows = []
    # List every excluded label and audit column.
    for column in AUDIT_COLUMNS:
        # Add an explicit excluded row.
        rows.append((column, "-", "-", "EXCLUDED"))
    # List the two empty PaySim labels.
    for column in ["isFraud", "isFlaggedFraud"]:
        # Add an explicit all-NaN skip row.
        rows.append((column, "-", "-", "SKIP_ALL_NAN"))
    # Point high-cardinality raw IDs to the explicit ID scans below.
    for column in ["nameOrig", "nameDest"]:
        # Add an explicit high-cardinality row.
        rows.append((column, "-", "-", "SCAN_VIA_ID_FIELDS"))
    # Score each transaction-type indicator separately.
    for value in sorted(set(validation["type"].dropna()).union(set(test["type"].dropna()))):
        # Compute the best-direction validation AUC for this type indicator.
        validation_auc = roc_auc_max(validation_labels, (validation["type"] == value).astype(int))
        # Compute the best-direction test AUC for this type indicator.
        test_auc = roc_auc_max(test_labels, (test["type"] == value).astype(int))
        # Add one type-indicator row.
        rows.append((f"type={value}", fmt(validation_auc), fmt(test_auc), leakage_status(f"type={value}", validation_auc, test_auc)))
    # Score each numeric raw column in both windows.
    for column in ["step", "event_sequence", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        # Compute the best-direction validation AUC for the raw column.
        validation_auc = roc_auc_max(validation_labels, validation[column].to_numpy())
        # Compute the best-direction test AUC for the raw column.
        test_auc = roc_auc_max(test_labels, test[column].to_numpy())
        # Add the raw-column row.
        rows.append((column, fmt(validation_auc), fmt(test_auc), leakage_status(column, validation_auc, test_auc)))
    # Compute the validation step-parity AUC.
    validation_parity_auc = roc_auc_max(validation_labels, (validation["step"] % 2).astype(int).to_numpy())
    # Compute the test step-parity AUC.
    test_parity_auc = roc_auc_max(test_labels, (test["step"] % 2).astype(int).to_numpy())
    # Add the step-parity row.
    rows.append(("step_parity", fmt(validation_parity_auc), fmt(test_parity_auc), leakage_status("step_parity", validation_parity_auc, test_parity_auc)))
    # Compute the validation sender ID numeric value.
    validation_orig_numeric = validation["nameOrig"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Compute the test sender ID numeric value.
    test_orig_numeric = test["nameOrig"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Score the validation sender ID numeric value.
    validation_orig_numeric_auc = roc_auc_max(validation_labels, validation_orig_numeric)
    # Score the test sender ID numeric value.
    test_orig_numeric_auc = roc_auc_max(test_labels, test_orig_numeric)
    # Add the sender ID numeric row.
    rows.append(("nameOrig_numeric", fmt(validation_orig_numeric_auc), fmt(test_orig_numeric_auc), leakage_status("nameOrig_numeric", validation_orig_numeric_auc, test_orig_numeric_auc)))
    # Split recipients by their ID prefix so numeric values stay comparable.
    validation_c = validation[validation["nameDest"].astype(str).str.startswith("C")]
    test_c = test[test["nameDest"].astype(str).str.startswith("C")]
    validation_m = validation[validation["nameDest"].astype(str).str.startswith("M")]
    test_m = test[test["nameDest"].astype(str).str.startswith("M")]
    # Compute the validation C-recipient ID numeric value.
    validation_dest_numeric_c = validation_c["nameDest"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Compute the test C-recipient ID numeric value.
    test_dest_numeric_c = test_c["nameDest"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Score the C-recipient ID numeric value in both windows.
    validation_dest_numeric_c_auc = roc_auc_max(validation_c["isATO"].astype(int), validation_dest_numeric_c)
    test_dest_numeric_c_auc = roc_auc_max(test_c["isATO"].astype(int), test_dest_numeric_c)
    # Add the C-prefixed recipient ID numeric row.
    rows.append(("nameDest_numeric_C", fmt(validation_dest_numeric_c_auc), fmt(test_dest_numeric_c_auc), leakage_status("nameDest_numeric_C", validation_dest_numeric_c_auc, test_dest_numeric_c_auc)))
    # Compute the validation M-recipient ID numeric value.
    validation_dest_numeric_m = validation_m["nameDest"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Compute the test M-recipient ID numeric value.
    test_dest_numeric_m = test_m["nameDest"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
    # Score the M-recipient ID numeric value in both windows.
    validation_dest_numeric_m_auc = roc_auc_max(validation_m["isATO"].astype(int), validation_dest_numeric_m)
    test_dest_numeric_m_auc = roc_auc_max(test_m["isATO"].astype(int), test_dest_numeric_m)
    # Add the M-prefixed recipient ID numeric row.
    rows.append(("nameDest_numeric_M", fmt(validation_dest_numeric_m_auc), fmt(test_dest_numeric_m_auc), leakage_status("nameDest_numeric_M", validation_dest_numeric_m_auc, test_dest_numeric_m_auc)))
    # Score the C-recipient opening balance in both windows.
    validation_old_dest_c_auc = roc_auc_max(validation_c["isATO"].astype(int), validation_c["oldbalanceDest"].to_numpy())
    test_old_dest_c_auc = roc_auc_max(test_c["isATO"].astype(int), test_c["oldbalanceDest"].to_numpy())
    # Add the C-recipient opening-balance row.
    rows.append(("oldbalanceDest_C", fmt(validation_old_dest_c_auc), fmt(test_old_dest_c_auc), leakage_status("oldbalanceDest_C", validation_old_dest_c_auc, test_old_dest_c_auc)))
    # Score the C-recipient closing balance in both windows.
    validation_new_dest_c_auc = roc_auc_max(validation_c["isATO"].astype(int), validation_c["newbalanceDest"].to_numpy())
    test_new_dest_c_auc = roc_auc_max(test_c["isATO"].astype(int), test_c["newbalanceDest"].to_numpy())
    # Add the C-recipient closing-balance row.
    rows.append(("newbalanceDest_C", fmt(validation_new_dest_c_auc), fmt(test_new_dest_c_auc), leakage_status("newbalanceDest_C", validation_new_dest_c_auc, test_new_dest_c_auc)))
    # Compute the validation sender ID string length.
    validation_orig_length = validation["nameOrig"].astype(str).str.len().to_numpy()
    # Compute the test sender ID string length.
    test_orig_length = test["nameOrig"].astype(str).str.len().to_numpy()
    # Score the validation sender ID string length.
    validation_orig_length_auc = roc_auc_max(validation_labels, validation_orig_length)
    # Score the test sender ID string length.
    test_orig_length_auc = roc_auc_max(test_labels, test_orig_length)
    # Add the sender ID length row.
    rows.append(("nameOrig_length", fmt(validation_orig_length_auc), fmt(test_orig_length_auc), leakage_status("nameOrig_length", validation_orig_length_auc, test_orig_length_auc)))
    # Compute the validation recipient ID string length.
    validation_dest_length = validation["nameDest"].astype(str).str.len().to_numpy()
    # Compute the test recipient ID string length.
    test_dest_length = test["nameDest"].astype(str).str.len().to_numpy()
    # Score the validation recipient ID string length.
    validation_dest_length_auc = roc_auc_max(validation_labels, validation_dest_length)
    # Score the test recipient ID string length.
    test_dest_length_auc = roc_auc_max(test_labels, test_dest_length)
    # Add the recipient ID length row.
    rows.append(("nameDest_length", fmt(validation_dest_length_auc), fmt(test_dest_length_auc), leakage_status("nameDest_length", validation_dest_length_auc, test_dest_length_auc)))
    # Return the completed leakage table.
    return rows

# Build the V8b mule-ID range and concealment report.
def mule_id_report(frame):
    # Collect the dedicated mule recipient IDs from the audit label.
    mule_ids = set(frame.loc[frame["recipient_kind"] == "mule", "nameDest"].astype(str))
    # Collect every customer ID that appears as a sender or a C-prefixed recipient.
    customer_ids = set(frame.loc[frame["nameOrig"].astype(str).str.startswith("C"), "nameOrig"].astype(str))
    # Add C-prefixed recipients.
    customer_ids.update(frame.loc[frame["nameDest"].astype(str).str.startswith("C"), "nameDest"].astype(str))
    # Remove mules to form the comparison group.
    other_ids = customer_ids - mule_ids
    # Extract trailing numeric IDs for a stable range report.
    def numeric_ids(ids):
        # Return one integer per ID.
        return [int(re.search(r"([0-9]+)$", value).group(1)) for value in ids]
    # Compute the mule numeric IDs.
    mule_numeric = sorted(numeric_ids(mule_ids))
    # Compute the other-customer numeric IDs.
    other_numeric = sorted(numeric_ids(other_ids))
    # Start the per-window AUC report.
    windows = {}
    # Compute the mule-prediction AUC in both post-history windows.
    for window in ("validation", "test"):
        # Select this window.
        window_rows = frame[frame["window"] == window]
        # Keep C-prefixed recipients only so the numeric scale is comparable.
        c_rows = window_rows[window_rows["nameDest"].astype(str).str.startswith("C")]
        # Mark whether the recipient is a mule.
        labels = c_rows["nameDest"].astype(str).isin(mule_ids).astype(int)
        # Extract the recipient numeric ID.
        values = c_rows["nameDest"].astype(str).str.extract(r"([0-9]+)$")[0].astype(float)
        # Score the numeric-ID mule prediction.
        auc = roc_auc_max(labels, values)
        # Store this window's report.
        windows[window] = {
            "auc": auc,
            "c_recipient_rows": int(len(c_rows)),
            "mule_recipient_rows": int(labels.sum()),
        }
    # Return the complete V8b report.
    return {
        "mule_ids": mule_ids,
        "mule_numeric": mule_numeric,
        "other_numeric": other_numeric,
        "windows": windows,
    }

# Print the V8b mule-ID range and AUC table.
def print_mule_id_table(title, report):
    # Print the section title.
    print(title)
    # Print the numeric range header.
    print(f"{'Group':<24} | {'n':>5} | {'min ID':>8} | {'max ID':>8}")
    # Print the range separator.
    print("-" * 54)
    # Print the mule range.
    print(f"{'Mule accounts':<24} | {len(report['mule_numeric']):>5} | {min(report['mule_numeric']):>8} | {max(report['mule_numeric']):>8}")
    # Print the other-customer range.
    print(f"{'Other customers':<24} | {len(report['other_numeric']):>5} | {min(report['other_numeric']):>8} | {max(report['other_numeric']):>8}")
    # Print a blank line before the AUC table.
    print()
    # Print the AUC table title.
    print("Mule-ID AUC (C recipients only; best-direction ROC-AUC)")
    # Print the AUC header.
    print(f"{'Window':<12} | {'C rows':>8} | {'Mule rows':>10} | {'AUC':>8} | Status")
    # Print the AUC separator.
    print("-" * 64)
    # Print both windows.
    for window in ("validation", "test"):
        # Read the window result.
        result = report["windows"][window]
        # Format the AUC.
        auc_text = fmt(result["auc"])
        # Mark the flag status.
        status = "FLAG" if np.isfinite(result["auc"]) and result["auc"] > 0.60 else ("SKIP" if not np.isfinite(result["auc"]) else "OK")
        # Print one window row.
        print(f"{window:<12} | {result['c_recipient_rows']:>8} | {result['mule_recipient_rows']:>10} | {auc_text:>8} | {status}")

# Compute one scenario-feature test ROC-AUC using all non-ATO test rows as negatives.
def scenario_auc(frame, scenario, feature):
    # Select test-window rows.
    test_mask = frame["window"] == "test"
    # Select positive rows for this scenario.
    positive = (frame["ato_scenario"] == scenario) & (frame["isATO"] == 1)
    # Keep scenario positives and all non-ATO rows.
    mask = test_mask & (positive | (frame["isATO"] == 0))
    # Build the binary target.
    labels = positive[mask].astype(int).to_numpy()
    # Extract the feature values.
    values = frame.loc[mask, feature].to_numpy()
    # Return the best-direction test AUC.
    return roc_auc_max(labels, values)

# Print a titled five-column table.
def print_table(title, rows):
    # Print the section title.
    print(title)
    # Print the column header.
    print(f"{'No.':<7} | {'Check':<50} | {'Measured':<62} | {'Expected':<42} | Result")
    # Print the header separator.
    print("-" * 174)
    # Print every row.
    for number, check, measured, expected, status in rows:
        # Print one aligned row.
        print(f"{number:<7} | {check:<50} | {measured:<62} | {expected:<42} | {status}")

# Print the V2 measured-versus-expected counts and their sources.
def print_v2_provenance(counts):
    # Print the section title.
    print("\nV2 count provenance")
    # Print the column header.
    print(f"{'Metric':<14} | {'Measured':>10} | {'Expected':>10} | {'Measured from':<46} | Expected source")
    # Print the header separator.
    print("-" * 140)
    # Define the measured-source labels in report order.
    measured_sources = {
        "total": "len(frame) after CSV load",
        "history": "frame.window == 'history'",
        "post_history": "total - history",
        "ato": "frame.isATO == 1",
        "lookalikes": "frame.ato_scenario startswith 'legitimate_'",
    }
    # Print every V2 count.
    for key in ("total", "history", "post_history", "ato", "lookalikes"):
        # Print one provenance row.
        print(f"{key:<14} | {counts[key]:>10,} | {V2_EXPECTED_COUNTS[key]:>10,} | {measured_sources[key]:<46} | {V2_EXPECTED_SOURCE}")

# Print the four-column V8 leakage table.
def print_leakage_table(title, rows):
    # Print the section title.
    print(title)
    # Print the column header.
    print(f"{'Feature/Column':<38} | {'Validation':<10} | {'Test':<10} | Status")
    # Print the header separator.
    print("-" * 80)
    # Print every leakage row.
    for feature, validation_auc, test_auc, status in rows:
        # Print one aligned leakage row.
        print(f"{feature:<38} | {validation_auc:<10} | {test_auc:<10} | {status}")

# Run all independent checks and return the process exit code.
def main():
    # Build the CLI parser.
    parser = argparse.ArgumentParser(description="Independently verify synthetic_ato from its CSV.")
    # Add the documented data-directory option.
    parser.add_argument("--data-dir", default="data/synthetic_ato", help="Directory containing synthetic_ato_transactions.csv.")
    # Parse the CLI arguments.
    args = parser.parse_args()
    # Resolve the data directory.
    data_dir = Path(args.data_dir)
    # Resolve the combined CSV path.
    dataset_path = data_dir / "synthetic_ato_transactions.csv"
    # Read the combined CSV without modifying it.
    frame = pd.read_csv(dataset_path)
    # Sort by the documented event order.
    frame = frame.sort_values(["step", "event_sequence"]).reset_index(drop=True)
    # Start the numbered check rows.
    rows = []
    # Compute whether the raw column names match exactly.
    columns_ok = list(frame.columns) == EXPECTED_COLUMNS
    # Add the exact-column check.
    add_result(rows, "V1.1", "Raw schema column names and order", f"{len(frame.columns)} columns", "19 exact columns", columns_ok)
    # Check every documented integer dtype.
    integer_ok = all(pd.api.types.is_integer_dtype(frame[column]) for column in INTEGER_COLUMNS)
    # Check every documented float dtype.
    float_ok = all(pd.api.types.is_float_dtype(frame[column]) for column in FLOAT_COLUMNS)
    # Check every documented string dtype.
    string_ok = all(pd.api.types.is_string_dtype(frame[column]) or frame[column].dtype == object for column in STRING_COLUMNS)
    # Combine the dtype results.
    dtypes_ok = integer_ok and float_ok and string_ok
    # Add the dtype check.
    add_result(rows, "V1.2", "Raw dtypes match the schema", f"integer={integer_ok}; float={float_ok}; string={string_ok}", "all documented dtypes", dtypes_ok)
    # Count NaNs outside the two intentionally empty PaySim labels.
    unexpected_nan = int(frame.drop(columns=["isFraud", "isFlaggedFraud"]).isna().sum().sum())
    # Add the unexpected-NaN check.
    add_result(rows, "V1.3", "Unexpected NaNs outside PaySim labels", unexpected_nan, "0", unexpected_nan == 0)
    # Check event-sequence uniqueness.
    event_unique = bool(frame["event_sequence"].is_unique)
    # Add the event-sequence uniqueness check.
    add_result(rows, "V1.4", "event_sequence is unique", event_unique, "True", event_unique)
    # Check that the rows are sorted by step and event_sequence.
    event_sorted = bool(frame["step"].is_monotonic_increasing and frame["event_sequence"].is_monotonic_increasing)
    # Add the row-order check.
    add_result(rows, "V1.5", "Rows sorted by (step, event_sequence)", event_sorted, "True", event_sorted)
    # Count fully duplicated rows.
    duplicate_rows = int(frame.duplicated().sum())
    # Add the duplicate-row check.
    add_result(rows, "V1.6", "Duplicate rows", duplicate_rows, "0", duplicate_rows == 0)
    # Count negative transaction amounts.
    negative_amounts = int((frame["amount"] < 0).sum())
    # Add the negative-amount check.
    add_result(rows, "V1.7", "Negative transaction amounts", negative_amounts, "0", negative_amounts == 0)
    # Count history rows.
    history_count = int((frame["window"] == "history").sum())
    # Count post-history rows.
    post_history_count = len(frame) - history_count
    # Count ATO rows.
    ato_count = int((frame["isATO"] == 1).sum())
    # Count lookalike rows.
    lookalike_count = int(frame["ato_scenario"].fillna("").str.startswith("legitimate_").sum())
    # Collect the V2 measured counts once.
    v2_counts = {
        "total": len(frame),
        "history": history_count,
        "post_history": post_history_count,
        "ato": ato_count,
        "lookalikes": lookalike_count,
    }
    # Check all official V2 counts.
    counts_ok = all(v2_counts[key] == V2_EXPECTED_COUNTS[key] for key in V2_EXPECTED_COUNTS)
    # Build the V2 expected text with its source.
    v2_expected_text = "; ".join(f"{key}={V2_EXPECTED_COUNTS[key]}" for key in ("total", "history", "post_history", "ato", "lookalikes"))
    # Add the V2 count check.
    add_result(rows, "V2", "Documented row counts", "; ".join(f"{key}={value}" for key, value in v2_counts.items()), f"{v2_expected_text} [{V2_EXPECTED_SOURCE}]", counts_ok)
    # Compute the observed step bounds for each window.
    bounds = frame.groupby("window")["step"].agg(["min", "max"])
    # Check the documented window bounds.
    bounds_ok = bool(bounds.loc["history", "min"] == 1 and bounds.loc["history", "max"] == 720 and bounds.loc["validation", "min"] == 721 and bounds.loc["validation", "max"] == 1056 and bounds.loc["test", "min"] == 1057 and bounds.loc["test", "max"] == 1560)
    # Build the expected window label from the step.
    expected_window = np.select([frame["step"] <= 720, frame["step"] <= 1056, frame["step"] <= 1560], ["history", "validation", "test"], default="OUTSIDE")
    # Check every row's window label against its step.
    window_agrees = bool((expected_window == frame["window"].to_numpy()).all())
    # Count ATO labels in history.
    ato_in_history = int(((frame["window"] == "history") & (frame["isATO"] == 1)).sum())
    # Add the V3 window check.
    add_result(rows, "V3", "Window bounds, label agreement, and history labels", f"bounds_ok={bounds_ok}; label_agreement={window_agrees}; ATO_in_history={ato_in_history}", "1-720; 721-1056; 1057-1560; agreement=True; ATO_in_history=0", bool(bounds_ok and window_agrees and ato_in_history == 0))
    # Select ATO rows.
    ato_rows = frame[frame["isATO"] == 1]
    # Build the validation compromised-account set.
    validation_accounts = set(ato_rows.loc[ato_rows["window"] == "validation", "nameOrig"])
    # Build the test compromised-account set.
    test_accounts = set(ato_rows.loc[ato_rows["window"] == "test", "nameOrig"])
    # Count the overlap between the two sets.
    account_overlap = len(validation_accounts & test_accounts)
    # Compute the validation share of compromised accounts.
    validation_share = len(validation_accounts) / (len(validation_accounts) + len(test_accounts))
    # Check disjointness and the about-40/60 split.
    cohorts_ok = account_overlap == 0 and 0.35 <= validation_share <= 0.45
    # Add the V4 cohort check.
    add_result(rows, "V4", "Validation/test compromised-account cohorts", f"validation={len(validation_accounts)}; test={len(test_accounts)}; overlap={account_overlap}; share={validation_share:.3f}", "overlap=0; share about 0.40", cohorts_ok)
    # Build all compromised accounts from ATO rows.
    compromised_accounts = set(ato_rows["nameOrig"])
    # Select normal-history rows.
    history_rows = frame[frame["window"] == "history"]
    # Count history rows for every compromised account.
    history_counts = history_rows[history_rows["nameOrig"].isin(compromised_accounts)].groupby("nameOrig").size()
    # Find compromised accounts with no normal history.
    missing_history = sorted(compromised_accounts - set(history_counts.index))
    # Find the first ATO step for every compromised account.
    first_ato = ato_rows.groupby("nameOrig")["step"].min()
    # Count ATO rows before the history boundary.
    ato_before_history = int((ato_rows["step"] <= 720).sum())
    # Check that all compromised accounts have history and all ATO starts after history.
    time_safe = len(missing_history) == 0 and int(first_ato.min()) > 720 and ato_before_history == 0
    # Add the V5 time-safety check.
    add_result(rows, "V5", "Compromised accounts have prior normal history", f"with_history={len(compromised_accounts) - len(missing_history)}/{len(compromised_accounts)}; min_history={int(history_counts.min())}; min_first_ATO={int(first_ato.min())}; ATO_before_721={ato_before_history}", "all 200; min_first_ATO>720; ATO_before_721=0", time_safe)
    # Recompute the A9 balance counts.
    balances = balance_integrity(frame)
    # Check all four A9 balance conditions.
    balances_ok = balances["continuity"] == 0 and balances["arithmetic"] == 0 and balances["negative"] == 0 and balances["self"] == 0
    # Add the V6 balance check.
    add_result(rows, "V6", "A9 balance integrity from raw columns", f"continuity={balances['continuity']}; arithmetic={balances['arithmetic']}; negative={balances['negative']}; self={balances['self']}", "all counts = 0", balances_ok)
    # Assign each row to ATO, lookalike, or normal for ID hygiene.
    row_class = np.select([frame["isATO"] == 1, frame["ato_scenario"].fillna("").str.startswith("legitimate_")], ["ATO", "lookalike"], default="normal")
    # Start the per-ID-column shape results.
    id_shape_results = {}
    # Check sender and recipient ID formats.
    for column in ["nameOrig", "nameDest"]:
        # Describe every ID in the column.
        shapes = frame[column].astype(str).map(shape_of)
        # Count invalid IDs.
        invalid = int((shapes == "INVALID").sum())
        # Build the shape set for each row class.
        class_shapes = {name: set(shapes[row_class == name]) for name in ["normal", "lookalike", "ATO"]}
        # Check that all three classes share the same shape set.
        identical = len({frozenset(values) for values in class_shapes.values()}) == 1
        # Store the column result.
        id_shape_results[column] = {"invalid": invalid, "identical": identical, "shapes": class_shapes}
    # Describe mule recipient IDs.
    mule_shapes = set(frame.loc[frame["recipient_kind"] == "mule", "nameDest"].astype(str).map(shape_of))
    # Check that mule IDs look like ordinary customer IDs.
    mule_not_identifiable = mule_shapes == {"C6"}
    # Combine the ID-hygiene conditions.
    id_ok = all(result["invalid"] == 0 and result["identical"] for result in id_shape_results.values()) and mule_not_identifiable
    # Build a readable sender-shape summary.
    sender_shapes = sorted(id_shape_results["nameOrig"]["shapes"]["normal"])
    # Build a readable recipient-shape summary.
    recipient_shapes = sorted(id_shape_results["nameDest"]["shapes"]["normal"])
    # Add the V7 ID-hygiene check.
    add_result(rows, "V7", "ID formats and mule-ID concealment", f"sender_shapes={sender_shapes}; recipient_shapes={recipient_shapes}; mule_shapes={sorted(mule_shapes)}; invalid={sum(result['invalid'] for result in id_shape_results.values())}", "same shapes in ATO/lookalike/normal; mules use customer shape", id_ok)
    # Recompute all prior-only features from the CSV.
    frame = compute_features(frame)
    # Build the V8 leakage table.
    leak_rows = leakage_table(frame)
    # Collect leakage flags in either post-history window.
    leak_flags = [row for row in leak_rows if row[3].startswith("FLAG")]
    # Build a readable flag summary with both window values.
    flag_text = "; ".join(f"{row[0]}={row[3]} [{row[1]}/{row[2]}]" for row in leak_flags) if leak_flags else "none"
    # Add the V8 leakage check.
    add_result(rows, "V8", "Validation/test raw leakage above 0.60", f"flags={len(leak_flags)} ({flag_text})", "no non-signal AUC > 0.60 in either window", len(leak_flags) == 0)
    # Build the V8b mule-ID concealment report.
    mule_report = mule_id_report(frame)
    # Collect windows whose mule-ID AUC crosses the leakage threshold.
    mule_flags = [
        window
        for window, result in mule_report["windows"].items()
        if np.isfinite(result["auc"]) and result["auc"] > 0.60
    ]
    # Format both mule-ID AUC values.
    mule_auc_text = "; ".join(
        f"{window}={fmt(mule_report['windows'][window]['auc'])}"
        for window in ("validation", "test")
    )
    # Add the V8b mule-ID concealment check.
    add_result(rows, "V8b", "Mule-ID concealment above 0.60", f"range={min(mule_report['mule_numeric'])}-{max(mule_report['mule_numeric'])}; {mule_auc_text}", "no mule-ID AUC > 0.60", len(mule_flags) == 0)
    # Check each documented scenario against its seed-2026 best-feature AUC.
    for index, (scenario, (feature, expected_auc)) in enumerate(EXPECTED_AUC.items(), start=1):
        # Compute the independent test AUC for the documented feature.
        measured_auc = scenario_auc(frame, scenario, feature)
        # Check the absolute difference from the documented value.
        within_tolerance = np.isfinite(measured_auc) and abs(measured_auc - expected_auc) <= 0.03
        # Add one V9 scenario row.
        add_result(rows, f"V9.{index}", f"{scenario} best test AUC ({feature})", fmt(measured_auc), f"{expected_auc:.4f} +/- 0.03 [{EXPECTED_AUC_SOURCE}]", within_tolerance)
    # Select normal-history rows for V10.
    normal_rows = frame[frame["window"] == "history"]
    # Compute raw per-sender novelty in normal history.
    raw_novelty = float(normal_rows["new_recipient_flag"].mean())
    # Compute post-warm-up per-sender novelty in normal history.
    post_novelty = float(normal_rows.loc[normal_rows["step"] > 240, "new_recipient_flag"].mean())
    # Check the documented A1 post-warm-up band.
    novelty_ok = 0.10 <= post_novelty <= 0.25
    # Add the V10 novelty check.
    add_result(rows, "V10.1", "Normal rows to never-paid recipients", f"post_warmup={fmt(post_novelty)}; raw={fmt(raw_novelty)}", "post-warmup in [0.10, 0.25]", novelty_ok)
    # Count normal-history merchant recipients.
    merchant_counts = normal_rows.loc[normal_rows["recipient_kind"] == "merchant"].groupby("nameDest").size()
    # Compute the merchant recipient in-degree Gini.
    merchant_gini = gini(merchant_counts.to_numpy())
    # Check the documented A4 Gini floor.
    merchant_ok = merchant_gini >= 0.50
    # Add the V10 merchant-concentration check.
    add_result(rows, "V10.2", "Merchant recipient in-degree Gini (normal history)", f"{fmt(merchant_gini)} over {merchant_counts.size} merchants", ">= 0.50", merchant_ok)
    # Select ATO rows for amount-ratio variability.
    ato_ratio_rows = frame[frame["isATO"] == 1]
    # Extract the ATO amount ratios.
    ato_ratios = ato_ratio_rows["amount_to_prior_median"]
    # Count distinct ATO amount ratios.
    ratio_distinct = int(ato_ratios.nunique())
    # Compute the ATO ratio coefficient of variation.
    ratio_cv = float(ato_ratios.std() / ato_ratios.mean())
    # Compute the ATO ratio interquartile range.
    ratio_iqr = float(ato_ratios.quantile(0.75) - ato_ratios.quantile(0.25))
    # Check the documented A5 variability floors.
    ratio_ok = ratio_distinct >= 20 and ratio_cv >= 0.15 and ratio_iqr >= 0.5
    # Add the V10 amount-ratio variability check.
    add_result(rows, "V10.3", "ATO amount-to-prior-median variability", f"distinct={ratio_distinct}; CV={fmt(ratio_cv)}; IQR={fmt(ratio_iqr)}; median={fmt(float(ato_ratios.median()))}", "distinct>=20; CV>=0.15; IQR>=0.5", ratio_ok)
    # Print the verification context.
    print("Independent synthetic_ato verification")
    # Print the dataset path.
    print(f"Dataset: {dataset_path}")
    # Print a blank line before the tables.
    print()
    # Print the full numbered check table.
    print_table("Full check table", rows)
    # Print the V2 count provenance.
    print_v2_provenance(v2_counts)
    # Print a blank line before the leakage table.
    print()
    # Print the V8 leakage table.
    print_leakage_table("V8 leakage table (validation and test rows, best-direction ROC-AUC)", leak_rows)
    # Print a blank line before the V8b table.
    print()
    # Print the V8b mule-ID table.
    print_mule_id_table("V8b mule-ID concealment", mule_report)
    # Print a blank line before the V10 snapshot.
    print()
    # Print the V10 ratio snapshot title.
    print("V10 ATO amount-ratio snapshot (informational; solvency clipping can move ratios)")
    # Print the snapshot header.
    print(f"{'Scenario':<36} | {'n':>5} | {'p05':>8} | {'median':>8} | {'p95':>8} | {'Spec band':<14} | Share in band")
    # Print the snapshot separator.
    print("-" * 122)
    # Print one snapshot row per ATO scenario.
    for scenario in sorted(ato_ratio_rows["ato_scenario"].unique()):
        # Select one scenario's ratios.
        values = ato_ratio_rows.loc[ato_ratio_rows["ato_scenario"] == scenario, "amount_to_prior_median"]
        # Get the documented band.
        band = SCENARIO_RATIO_BANDS.get(scenario)
        # Format the band or mark it as not defined.
        band_text = f"{band[0]}-{band[1]}" if band else "n/a"
        # Compute the share inside the documented band when one exists.
        if band:
            # Count ratios inside the closed band.
            share_in_band = float(((values >= band[0]) & (values <= band[1])).mean())
            # Format the share as a percentage.
            share_text = f"{share_in_band:.1%}"
        else:
            # Mark the share as not applicable.
            share_text = "n/a"
        # Print one scenario snapshot row.
        print(f"{scenario:<36} | {values.size:>5} | {values.quantile(0.05):>8.4f} | {values.median():>8.4f} | {values.quantile(0.95):>8.4f} | {band_text:<14} | {share_text}")
    # Collect all failed rows.
    failures = [row for row in rows if row[4] == "FAIL"]
    # Count the passing rows.
    pass_count = sum(1 for row in rows if row[4] == "PASS")
    # Print a blank line before the summary.
    print()
    # Print the final summary.
    print(f"Summary: PASS={pass_count} FAIL={len(failures)}")
    # Print every failure with its numbers.
    for number, check, measured, expected, status in failures:
        # Print one failure line.
        print(f"FAIL {number} {check}: measured={measured}; expected={expected}")
    # Exit with 1 when any check failed.
    return 1 if failures else 0

# Run main only when invoked as a script.
if __name__ == "__main__":
    # Use the returned check status as the process exit code.
    sys.exit(main())
