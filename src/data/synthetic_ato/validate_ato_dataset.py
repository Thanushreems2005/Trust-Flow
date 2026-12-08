# Purpose: Validate the combined synthetic ATO dataset against the scenario contract.
# Inputs: synthetic_ato_transactions.csv and normal_account_histories.csv.
# Outputs: Printed validation table; exits nonzero when a hard check fails.
# How to run: python -m src.data.synthetic_ato.validate_ato_dataset --input data/synthetic_ato/synthetic_ato_transactions.csv
# Used by: developers and pipeline checks after step02.

# Parse optional input paths without touching any file.
import argparse

# Use math for finite-value checks.
import math

# Resolve paths with pathlib.
from pathlib import Path

# Use numpy for numeric checks and quantiles.
import numpy as np

# Use pandas to load and group the CSVs.
import pandas as pd

# Import the shared synthetic ATO settings used by the checks.
from src.data.synthetic_ato.config import (
    # Import the A5 distinct-ratio threshold.
    A5_MIN_DISTINCT_RATIOS,
    # Import the A5 coefficient-of-variation threshold.
    A5_MIN_CV,
    # Import the A5 interquartile-range threshold.
    A5_MIN_IQR,
    # Import the A6 total lookalike threshold.
    A6_MIN_TOTAL_LOOKALIKE,
    # Import the A6 per-scenario threshold.
    A6_MIN_PER_SCENARIO,
    # Import the A7 compromised-sender threshold.
    A7_MIN_COMPROMISED_MULE_SENDERS,
    # Import the A7 non-ATO mule-share threshold.
    A7_MIN_NON_ATO_MULE_SHARE,
    # Import the A10 per-scenario-per-window threshold.
    A10_MIN_ROWS_PER_SCENARIO_WINDOW,
    # Import the A11 distinct-pair threshold.
    A11_MIN_SIGNAL_PAIRS,
    # Import the A14 outside-window share tolerance.
    A14_OUTSIDE_SHARE_TOLERANCE,
    # Import the A14 sender-step burst share tolerance.
    A14_SENDER_STEP_SHARE_TOLERANCE,
    # Import the A14 activity-rate tolerance.
    A14_ACTIVITY_RATE_TOLERANCE,
    # Import the scenario account counts.
    ATO_SCENARIO_COUNTS,
    # Import the scenario labels in fixed order.
    ATO_SCENARIO_LABELS,
    # Import the earliest allowed ATO step.
    ATO_START_MIN_STEP,
    # Import the balance tolerance.
    BALANCE_TOLERANCE,
    # Import the background scenario label.
    BACKGROUND_SCENARIO,
    # Import the currency precision.
    CENT_PRECISION,
    # Import the compromised-account count.
    COMPROMISED_ACCOUNT_COUNT,
    # Import the customer-profile filename used for A14.
    CUSTOMER_PROFILES_FILE,
    # Import the default seed used by the final ID mapping.
    DEFAULT_SEED,
    # Import the lookalike scenario counts.
    LOOKALIKE_SCENARIO_COUNTS,
    # Import the lookalike scenario labels.
    LOOKALIKE_SCENARIO_LABELS,
    # Import the normal-history scenario label.
    NORMAL_SCENARIO,
    # Import the normal-history input path.
    NORMAL_HISTORY_FILE,
    # Import the exact output column order.
    OUTPUT_COLUMNS,
    # Import the default combined dataset path.
    SYNTHETIC_ATO_FILE,
    # Import the last test step.
    TEST_END,
    # Import the first test step.
    TEST_START,
    # Import the validation cohort share.
    VALIDATION_COHORT_SHARE,
    # Import the last validation step.
    VALIDATION_END,
    # Import the first validation step.
    VALIDATION_START,
    # Import the history length.
    HISTORY_STEPS,
    # Import the total customer count.
    TOTAL_CUSTOMERS,
)

# Reuse the true home-window rule from step01 for A14.
from src.data.synthetic_ato.step01_generate_normal_histories import (
    # Import the wrapping home-window check.
    _hour_in_window,
    # Import the final seeded ID mapping used by both generator steps.
    build_account_id_mapping,
)


# Define the allowed audit recipient kinds.
ALLOWED_RECIPIENT_KINDS = {"favourite", "new", "mule", "merchant", "other"}

# Define the allowed signal names for audit parsing.
ALLOWED_SIGNALS = {
    "normal",
    "background",
    "lookalike",
    "velocity",
    "amount",
    "unfamiliar",
    "off_hours",
    "type",
    "low_slow",
}


# Load the combined dataset and the normal-history input.
def load_data(input_path, normal_input):
    # Resolve the combined dataset path.
    dataset_path = Path(input_path)
    # Resolve the normal-history path.
    normal_path = Path(normal_input)
    # Stop clearly when the combined dataset is missing.
    if not dataset_path.exists():
        # Raise because no validation can run without the combined file.
        raise FileNotFoundError(f"Combined dataset not found: {dataset_path}")
    # Stop clearly when the normal history is missing.
    if not normal_path.exists():
        # Raise because A5 needs observed sender medians.
        raise FileNotFoundError(f"Normal history not found: {normal_path}")
    # Read the combined dataset.
    dataset = pd.read_csv(dataset_path)
    # Read the normal history.
    normal_history = pd.read_csv(normal_path)
    # Return both frames.
    return dataset, normal_history


# Add a check result to the report table.
def add_result(results, name, measured, threshold, passed):
    # Store the check in report order.
    results.append(
        {
            # Keep the check name.
            "check": name,
            # Keep the measured value.
            "measured": measured,
            # Keep the threshold or expected value.
            "threshold": threshold,
            # Keep the boolean outcome.
            "pass": bool(passed),
        }
    )


# Collect structural errors that should stop the run before acceptance checks.
def structural_errors(dataset):
    # Start with no errors.
    errors = []
    # Require the exact output schema.
    if list(dataset.columns) != list(OUTPUT_COLUMNS):
        # Record the schema mismatch.
        errors.append(
            f"Schema mismatch: expected {list(OUTPUT_COLUMNS)}, "
            f"got {list(dataset.columns)}"
        )
    # Stop further column-specific checks when required columns are absent.
    if not set(OUTPUT_COLUMNS).issubset(dataset.columns):
        # Return early because later checks would raise confusing errors.
        return errors
    # Require at least one row.
    if dataset.empty:
        # Record the empty dataset.
        errors.append("Dataset is empty.")
        # Return early because later checks cannot run.
        return errors
    # Require unique event sequence values.
    if dataset["event_sequence"].duplicated().any():
        # Record the duplicate sequence count.
        errors.append(
            f"Duplicate event_sequence rows: {int(dataset['event_sequence'].duplicated().sum())}"
        )
    # Require contiguous event sequence values from one.
    expected_sequences = list(range(1, len(dataset) + 1))
    # Compare the file order to the expected sequence.
    if dataset["event_sequence"].tolist() != expected_sequences:
        # Record the broken sequence.
        errors.append("event_sequence is not contiguous from 1 in file order.")
    # Require the file to be ordered by step and sequence.
    ordered = dataset.sort_values(["step", "event_sequence"], kind="mergesort")
    # Compare row positions without altering the frame.
    if ordered.index.tolist() != dataset.index.tolist():
        # Record the ordering failure.
        errors.append("Dataset is not ordered by (step, event_sequence).")
    # Require steps inside the configured total length.
    bad_steps = dataset.loc[
        (dataset["step"] < 1) | (dataset["step"] > TEST_END)
    ]
    # Record any step outside the total timeline.
    if not bad_steps.empty:
        # Add the count to the error list.
        errors.append(f"Rows outside steps 1-{TEST_END}: {len(bad_steps)}")
    # Require all window labels to be known.
    bad_window_labels = dataset.loc[
        ~dataset["window"].isin({"history", "validation", "test"})
    ]
    # Record unknown window labels.
    if not bad_window_labels.empty:
        # Add the count to the error list.
        errors.append(f"Rows with unknown window labels: {len(bad_window_labels)}")
    # Build the expected window label for every step.
    expected_window = np.where(
        dataset["step"] <= HISTORY_STEPS,
        "history",
        np.where(
            dataset["step"] <= VALIDATION_END,
            "validation",
            "test",
        ),
    )
    # Compare the labels to the step-derived labels.
    if not (dataset["window"].to_numpy() == expected_window).all():
        # Record the wrong-label count.
        errors.append(
            "Rows whose window label does not match their step: "
            f"{int((dataset['window'].to_numpy() != expected_window).sum())}"
        )
    # Require history steps to stop at the history boundary.
    history_rows = dataset.loc[dataset["window"] == "history"]
    # Record history rows after step 720.
    if not history_rows.empty and history_rows["step"].max() > HISTORY_STEPS:
        # Add a clear boundary error.
        errors.append("History rows appear after step 720.")
    # Require validation steps to start after history.
    validation_rows = dataset.loc[dataset["window"] == "validation"]
    # Record validation rows before step 721.
    if not validation_rows.empty and validation_rows["step"].min() < VALIDATION_START:
        # Add a clear boundary error.
        errors.append("Validation rows appear before step 721.")
    # Require test steps to start after validation.
    test_rows = dataset.loc[dataset["window"] == "test"]
    # Record test rows before step 1057.
    if not test_rows.empty and test_rows["step"].min() < TEST_START:
        # Add a clear boundary error.
        errors.append("Test rows appear before step 1057.")
    # Require binary isATO values.
    bad_isato = dataset.loc[~dataset["isATO"].isin({0, 1})]
    # Record non-binary labels.
    if not bad_isato.empty:
        # Add the count to the error list.
        errors.append(f"Rows with non-binary isATO: {len(bad_isato)}")
    # Require binary account_compromised values.
    bad_compromised = dataset.loc[~dataset["account_compromised"].isin({0, 1})]
    # Record non-binary compromised labels.
    if not bad_compromised.empty:
        # Add the count to the error list.
        errors.append(
            f"Rows with non-binary account_compromised: {len(bad_compromised)}"
        )
    # Require allowed recipient kinds.
    bad_recipient_kinds = dataset.loc[
        ~dataset["recipient_kind"].isin(ALLOWED_RECIPIENT_KINDS)
    ]
    # Record unknown recipient kinds.
    if not bad_recipient_kinds.empty:
        # Add the count to the error list.
        errors.append(f"Rows with unknown recipient_kind: {len(bad_recipient_kinds)}")
    # Require all ATO rows to start after history.
    bad_ato_steps = dataset.loc[
        (dataset["isATO"] == 1) & (dataset["step"] < ATO_START_MIN_STEP)
    ]
    # Record ATO rows before step 721.
    if not bad_ato_steps.empty:
        # Add the count to the error list.
        errors.append(f"ATO rows before step 721: {len(bad_ato_steps)}")
    # Require every ATO row to use an ATO scenario label.
    bad_ato_labels = dataset.loc[
        (dataset["isATO"] == 1)
        & ~dataset["ato_scenario"].isin(ATO_SCENARIO_LABELS)
    ]
    # Record ATO rows with non-ATO labels.
    if not bad_ato_labels.empty:
        # Add the count to the error list.
        errors.append(f"ATO rows with unknown scenario labels: {len(bad_ato_labels)}")
    # Require every non-ATO row to avoid ATO labels.
    bad_non_ato_labels = dataset.loc[
        (dataset["isATO"] == 0)
        & dataset["ato_scenario"].isin(ATO_SCENARIO_LABELS)
    ]
    # Record non-ATO rows with ATO labels.
    if not bad_non_ato_labels.empty:
        # Add the count to the error list.
        errors.append(
            f"Non-ATO rows with ATO labels: {len(bad_non_ato_labels)}"
        )
    # Require known non-ATO labels.
    known_non_ato = (
        {NORMAL_SCENARIO, BACKGROUND_SCENARIO}
        | set(LOOKALIKE_SCENARIO_LABELS)
    )
    # Find unknown non-ATO labels.
    bad_non_ato_unknown = dataset.loc[
        (dataset["isATO"] == 0)
        & ~dataset["ato_scenario"].isin(known_non_ato)
    ]
    # Record unknown non-ATO labels.
    if not bad_non_ato_unknown.empty:
        # Add the count to the error list.
        errors.append(
            f"Non-ATO rows with unknown labels: {len(bad_non_ato_unknown)}"
        )
    # Require all ATO rows to be marked compromised.
    bad_ato_compromised = dataset.loc[
        (dataset["isATO"] == 1) & (dataset["account_compromised"] != 1)
    ]
    # Record ATO rows without the compromised label.
    if not bad_ato_compromised.empty:
        # Add the count to the error list.
        errors.append(
            f"ATO rows without account_compromised=1: {len(bad_ato_compromised)}"
        )
    # Require lookalike rows to be marked non-compromised.
    bad_lookalike_compromised = dataset.loc[
        dataset["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS)
        & (dataset["account_compromised"] != 0)
    ]
    # Record lookalike rows with compromised labels.
    if not bad_lookalike_compromised.empty:
        # Add the count to the error list.
        errors.append(
            "Lookalike rows with account_compromised!=0: "
            f"{len(bad_lookalike_compromised)}"
        )
    # Require numeric amount and balance columns.
    numeric_columns = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    # Check each numeric column for missing or non-finite values.
    for column in numeric_columns:
        # Convert the column to numeric values.
        values = pd.to_numeric(dataset[column], errors="coerce")
        # Count missing or non-finite values.
        bad_count = int((~np.isfinite(values)).sum())
        # Record any invalid values.
        if bad_count:
            # Add the column-specific count.
            errors.append(f"Invalid {column} values: {bad_count}")
    # Return the structural errors.
    return errors


# Check that ATO and lookalike accounts satisfy the cohort plan.
def cohort_checks(dataset, results):
    # Select ATO rows.
    ato_rows = dataset.loc[dataset["isATO"] == 1]
    # Count distinct compromised senders.
    ato_accounts = int(ato_rows["nameOrig"].nunique())
    # Check the total compromised account count.
    add_result(
        results,
        "ATC compromised accounts",
        ato_accounts,
        COMPROMISED_ACCOUNT_COUNT,
        ato_accounts == COMPROMISED_ACCOUNT_COUNT,
    )
    # Require one ATO scenario per compromised sender.
    scenario_counts = ato_rows.groupby("nameOrig")["ato_scenario"].nunique()
    # Count senders with more than one ATO scenario.
    multi_scenario = int((scenario_counts > 1).sum())
    # Check that no sender mixes ATO scenarios.
    add_result(
        results,
        "ATO accounts with one scenario",
        multi_scenario,
        0,
        multi_scenario == 0,
    )
    # Require each sender to stay in one window.
    window_counts = ato_rows.groupby("nameOrig")["window"].nunique()
    # Count senders that appear in both windows.
    multi_window = int((window_counts > 1).sum())
    # Check that no sender crosses the fixed split.
    add_result(
        results,
        "ATO accounts in one window",
        multi_window,
        0,
        multi_window == 0,
    )
    # Check each scenario's account count and validation split.
    for scenario in ATO_SCENARIO_LABELS:
        # Select this scenario's ATO rows.
        scenario_rows = ato_rows.loc[ato_rows["ato_scenario"] == scenario]
        # Count distinct senders in the scenario.
        account_count = int(scenario_rows["nameOrig"].nunique())
        # Count senders in validation.
        validation_accounts = int(
            scenario_rows.loc[scenario_rows["window"] == "validation", "nameOrig"].nunique()
        )
        # Compute the expected validation count by sorted-cohort share.
        expected_validation = int(ATO_SCENARIO_COUNTS[scenario] * VALIDATION_COHORT_SHARE)
        # Check the scenario account count.
        add_result(
            results,
            f"Accounts {scenario}",
            account_count,
            ATO_SCENARIO_COUNTS[scenario],
            account_count == ATO_SCENARIO_COUNTS[scenario],
        )
        # Check the scenario validation account split.
        add_result(
            results,
            f"Validation accounts {scenario}",
            validation_accounts,
            expected_validation,
            validation_accounts == expected_validation,
        )
    # Select lookalike rows.
    lookalike_rows = dataset.loc[
        dataset["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS)
    ]
    # Count distinct lookalike senders.
    lookalike_accounts = int(lookalike_rows["nameOrig"].nunique())
    # Check the total lookalike account count.
    add_result(
        results,
        "Lookalike accounts",
        lookalike_accounts,
        sum(LOOKALIKE_SCENARIO_COUNTS.values()),
        lookalike_accounts == sum(LOOKALIKE_SCENARIO_COUNTS.values()),
    )
    # Require compromised and lookalike sender sets to be disjoint.
    overlap = set(ato_rows["nameOrig"]) & set(lookalike_rows["nameOrig"])
    # Check the overlap size.
    add_result(
        results,
        "Compromised/lookalike overlap",
        len(overlap),
        0,
        len(overlap) == 0,
    )
    # Check each lookalike scenario's account count.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Count distinct senders in this lookalike scenario.
        account_count = int(
            lookalike_rows.loc[
                lookalike_rows["ato_scenario"] == scenario,
                "nameOrig",
            ].nunique()
        )
        # Check the scenario account count.
        add_result(
            results,
            f"Accounts {scenario}",
            account_count,
            LOOKALIKE_SCENARIO_COUNTS[scenario],
            account_count == LOOKALIKE_SCENARIO_COUNTS[scenario],
        )


# Compute the outside-home-window share for a set of rows.
def _outside_share(rows, home_windows):
    # Return NaN when there are no rows to score.
    if len(rows) == 0:
        # Use NaN so the caller can report unavailable data.
        return float("nan")
    # Read each sender's true home-window start.
    starts = rows["nameOrig"].map(
        lambda account: home_windows.get(account, (None, None))[0]
    )
    # Read each sender's true home-window length.
    lengths = rows["nameOrig"].map(
        lambda account: home_windows.get(account, (None, None))[1]
    )
    # Return NaN when any sender lacks a profile.
    if starts.isna().any() or lengths.isna().any():
        # Use NaN so the caller can report missing profiles.
        return float("nan")
    # Map each step to the hour of day used by step01.
    hours = rows["step"] % 24
    # Count rows outside the sender's true home window.
    outside_count = 0
    # Visit every row once.
    for hour, start, length in zip(hours, starts, lengths):
        # Test the wrapping home window exactly as step01 does.
        if not _hour_in_window(int(hour), int(start), int(length)):
            # Count this row as outside.
            outside_count += 1
    # Return the outside share.
    return outside_count / len(rows)


# Compute the share of sender-steps with two or more transactions.
def _sender_step_burst_share(rows):
    # Return NaN when there are no rows to score.
    if len(rows) == 0:
        # Use NaN so the caller can report unavailable data.
        return float("nan")
    # Count transactions for every sender-step pair.
    counts = rows.groupby(["nameOrig", "step"], sort=False).size()
    # Return the share of sender-steps with at least two transactions.
    return float((counts >= 2).mean())


# Compute A14 background-consistency metrics against normal history.
def compute_a14_metrics(dataset, profiles_path):
    # Resolve the profile path.
    profiles_path = Path(profiles_path)
    # Report unavailability without raising when profiles are absent.
    if not profiles_path.exists():
        # Return an explicit unavailable result.
        return {
            "available": False,
            "reason": "customer_profiles.csv not found",
            "profiles_path": str(profiles_path),
        }
    # Read the ground-truth customer profiles.
    profiles = pd.read_csv(profiles_path)
    # Require the identity and home-window columns used by A14.
    required = {
        "customer_id",
        "home_window_start",
        "home_window_length",
    }
    # Find any missing required columns.
    missing_columns = required - set(profiles.columns)
    # Report unavailable metrics when the profile schema is incomplete.
    if missing_columns:
        # Return an explicit unavailable result.
        return {
            "available": False,
            "reason": f"missing profile columns: {sorted(missing_columns)}",
            "profiles_path": str(profiles_path),
        }
    # Build the true home-window lookup used by A14.
    home_windows = {
        row.customer_id: (row.home_window_start, row.home_window_length)
        for row in profiles.itertuples(index=False)
    }
    # Select normal-history rows.
    history_rows = dataset.loc[
        (dataset["ato_scenario"] == NORMAL_SCENARIO)
        & (dataset["isATO"] == 0)
    ]
    # Select normal post-history background rows.
    post_rows = dataset.loc[
        (dataset["ato_scenario"] == BACKGROUND_SCENARIO)
        & (dataset["isATO"] == 0)
    ]
    # Compute the history outside-window share.
    history_outside = _outside_share(history_rows, home_windows)
    # Compute the post-history outside-window share.
    post_outside = _outside_share(post_rows, home_windows)
    # Compute the history sender-step burst share.
    history_burst = _sender_step_burst_share(history_rows)
    # Compute the post-history sender-step burst share.
    post_burst = _sender_step_burst_share(post_rows)
    # Count the post-history steps used by the activity-rate denominator.
    post_steps = TEST_END - VALIDATION_START + 1
    # Compute history transactions per customer per 100 steps.
    history_rate = (
        len(history_rows) / (TOTAL_CUSTOMERS * HISTORY_STEPS) * 100
        if TOTAL_CUSTOMERS and HISTORY_STEPS
        else float("nan")
    )
    # Compute post-history transactions per customer per 100 steps.
    post_rate = (
        len(post_rows) / (TOTAL_CUSTOMERS * post_steps) * 100
        if TOTAL_CUSTOMERS and post_steps
        else float("nan")
    )
    # Compute the absolute outside-share gap.
    outside_delta = abs(post_outside - history_outside)
    # Compute the absolute burst-share gap.
    burst_delta = abs(post_burst - history_burst)
    # Compute the relative activity-rate gap.
    rate_delta = (
        abs(post_rate - history_rate) / history_rate
        if history_rate
        else float("inf")
    )
    # Return every A14 metric and gap.
    return {
        "available": True,
        "profiles_path": str(profiles_path),
        "history_outside": history_outside,
        "post_outside": post_outside,
        "outside_delta": outside_delta,
        "history_burst": history_burst,
        "post_burst": post_burst,
        "burst_delta": burst_delta,
        "history_rate": history_rate,
        "post_rate": post_rate,
        "rate_delta": rate_delta,
    }


# Check A14 background consistency against the observed normal history.
def background_checks(dataset, profiles_path, results):
    # Compute the A14 metrics.
    metrics = compute_a14_metrics(dataset, profiles_path)
    # Report every A14 component as unavailable when profiles are missing.
    if not metrics["available"]:
        # Add the outside-share result.
        add_result(
            results,
            "A14a outside-window share",
            "unavailable",
            "profiles",
            False,
        )
        # Add the sender-step burst result.
        add_result(
            results,
            "A14b sender-step burst share",
            "unavailable",
            "profiles",
            False,
        )
        # Add the activity-rate result.
        add_result(
            results,
            "A14c activity rate",
            "unavailable",
            "profiles",
            False,
        )
        # Stop because no A14 component can be computed.
        return
    # Add the outside-window share result.
    add_result(
        results,
        "A14a outside-window share",
        f"{metrics['post_outside']:.4f}/{metrics['history_outside']:.4f}",
        f"|d|<={A14_OUTSIDE_SHARE_TOLERANCE}",
        metrics["outside_delta"] <= A14_OUTSIDE_SHARE_TOLERANCE,
    )
    # Add the sender-step burst result.
    add_result(
        results,
        "A14b sender-step burst share",
        f"{metrics['post_burst']:.4f}/{metrics['history_burst']:.4f}",
        f"|d|<={A14_SENDER_STEP_SHARE_TOLERANCE}",
        metrics["burst_delta"] <= A14_SENDER_STEP_SHARE_TOLERANCE,
    )
    # Add the activity-rate result.
    add_result(
        results,
        "A14c activity rate",
        f"{metrics['post_rate']:.2f}/{metrics['history_rate']:.2f}",
        f"rel<={A14_ACTIVITY_RATE_TOLERANCE}",
        metrics["rate_delta"] <= A14_ACTIVITY_RATE_TOLERANCE,
    )


# Check A5, A6, A7, and A10 row-volume requirements.
def volume_checks(dataset, normal_history, results):
    # Compute the observed normal-history median per sender.
    observed_medians = normal_history.groupby("nameOrig")["amount"].median()
    # Select ATO rows.
    ato_rows = dataset.loc[dataset["isATO"] == 1].copy()
    # Attach the observed median for each ATO sender.
    ato_rows["observed_median"] = ato_rows["nameOrig"].map(observed_medians)
    # Stop clearly if an ATO sender lacks a history median.
    if ato_rows["observed_median"].isna().any():
        # Raise because A5 needs an observed baseline.
        raise ValueError("Some ATO senders lack normal-history medians.")
    # Compute the realized amount ratios against observed medians.
    ratios = ato_rows["amount"] / ato_rows["observed_median"]
    # Count distinct ratios at six decimals to ignore floating-point noise.
    distinct_ratios = int(ratios.round(6).nunique())
    # Compute the coefficient of variation.
    cv = float(ratios.std(ddof=0) / ratios.mean())
    # Compute the interquartile range.
    iqr = float(ratios.quantile(0.75) - ratios.quantile(0.25))
    # Check A5 distinct ratios.
    add_result(
        results,
        "A5 distinct ATO amount ratios",
        distinct_ratios,
        A5_MIN_DISTINCT_RATIOS,
        distinct_ratios >= A5_MIN_DISTINCT_RATIOS,
    )
    # Check A5 coefficient of variation.
    add_result(
        results,
        "A5 amount-ratio CV",
        f"{cv:.4f}",
        f">={A5_MIN_CV}",
        cv >= A5_MIN_CV,
    )
    # Check A5 interquartile range.
    add_result(
        results,
        "A5 amount-ratio IQR",
        f"{iqr:.4f}",
        f">={A5_MIN_IQR}",
        iqr >= A5_MIN_IQR,
    )
    # Select lookalike rows.
    lookalike_rows = dataset.loc[
        dataset["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS)
    ]
    # Check the total lookalike row count.
    add_result(
        results,
        "A6 total lookalike rows",
        len(lookalike_rows),
        A6_MIN_TOTAL_LOOKALIKE,
        len(lookalike_rows) >= A6_MIN_TOTAL_LOOKALIKE,
    )
    # Check each lookalike scenario's row count.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Count rows for this lookalike scenario.
        count = int((lookalike_rows["ato_scenario"] == scenario).sum())
        # Check the per-scenario floor.
        add_result(
            results,
            f"A6 rows {scenario}",
            count,
            A6_MIN_PER_SCENARIO,
            count >= A6_MIN_PER_SCENARIO,
        )
    # Build the final seeded ID mapping used by the generator.
    account_mapping = build_account_id_mapping(DEFAULT_SEED)
    # Build the relabelled mule ID set from the canonical mule range.
    mule_ids = {
        relabelled
        for canonical, relabelled in account_mapping.items()
        if int(canonical[1:]) > TOTAL_CUSTOMERS
    }
    # Select rows whose recipient is a mule.
    mule_rows = dataset.loc[dataset["nameDest"].isin(mule_ids)]
    # Count distinct compromised senders into the mule pool.
    compromised_mule_senders = int(
        mule_rows.loc[mule_rows["isATO"] == 1, "nameOrig"].nunique()
    )
    # Check the A7 compromised-sender count.
    add_result(
        results,
        "A7 compromised senders to mules",
        compromised_mule_senders,
        A7_MIN_COMPROMISED_MULE_SENDERS,
        compromised_mule_senders >= A7_MIN_COMPROMISED_MULE_SENDERS,
    )
    # Count mule rows from non-ATO senders.
    non_ato_mule_rows = int((mule_rows["isATO"] == 0).sum())
    # Compute the non-ATO mule share.
    non_ato_mule_share = (
        non_ato_mule_rows / len(mule_rows) if len(mule_rows) else 0.0
    )
    # Check the A7 non-ATO mule share.
    add_result(
        results,
        "A7 non-ATO mule-row share",
        f"{non_ato_mule_share:.4f}",
        f">={A7_MIN_NON_ATO_MULE_SHARE}",
        non_ato_mule_share >= A7_MIN_NON_ATO_MULE_SHARE,
    )
    # Check A10 row volume for every scenario and window.
    for scenario in ATO_SCENARIO_LABELS:
        # Select this scenario's ATO rows.
        scenario_rows = ato_rows.loc[ato_rows["ato_scenario"] == scenario]
        # Count validation positives.
        validation_count = int((scenario_rows["window"] == "validation").sum())
        # Count test positives.
        test_count = int((scenario_rows["window"] == "test").sum())
        # Check validation volume.
        add_result(
            results,
            f"A10 validation rows {scenario}",
            validation_count,
            A10_MIN_ROWS_PER_SCENARIO_WINDOW,
            validation_count >= A10_MIN_ROWS_PER_SCENARIO_WINDOW,
        )
        # Check test volume.
        add_result(
            results,
            f"A10 test rows {scenario}",
            test_count,
            A10_MIN_ROWS_PER_SCENARIO_WINDOW,
            test_count >= A10_MIN_ROWS_PER_SCENARIO_WINDOW,
        )


# Check A9 balance integrity over the whole combined file.
def balance_checks(dataset, results):
    # Start with no known balances.
    balances = {}
    # Count continuity violations.
    continuity_violations = 0
    # Count arithmetic violations.
    arithmetic_violations = 0
    # Count negative balances.
    negative_balances = 0
    # Count self-transfers.
    self_transfers = 0
    # Walk rows in file order.
    for row in dataset.itertuples(index=False):
        # Read the sender.
        sender = row.nameOrig
        # Read the recipient.
        recipient = row.nameDest
        # Check for self-transfers.
        if sender == recipient:
            # Count the self-transfer.
            self_transfers += 1
        # Round the sender opening balance.
        sender_old = round(float(row.oldbalanceOrg), CENT_PRECISION)
        # Round the sender closing balance.
        sender_new = round(float(row.newbalanceOrig), CENT_PRECISION)
        # Round the recipient opening balance.
        recipient_old = round(float(row.oldbalanceDest), CENT_PRECISION)
        # Round the recipient closing balance.
        recipient_new = round(float(row.newbalanceDest), CENT_PRECISION)
        # Round the amount.
        amount = round(float(row.amount), CENT_PRECISION)
        # Check sender continuity against the latest known balance.
        if sender in balances and abs(balances[sender] - sender_old) > BALANCE_TOLERANCE:
            # Count the sender continuity violation.
            continuity_violations += 1
        # Check recipient continuity against the latest known balance.
        if (
            recipient in balances
            and abs(balances[recipient] - recipient_old) > BALANCE_TOLERANCE
        ):
            # Count the recipient continuity violation.
            continuity_violations += 1
        # Check sender arithmetic.
        if abs((sender_old - amount) - sender_new) > BALANCE_TOLERANCE:
            # Count the sender arithmetic violation.
            arithmetic_violations += 1
        # Check recipient arithmetic.
        if abs((recipient_old + amount) - recipient_new) > BALANCE_TOLERANCE:
            # Count the recipient arithmetic violation.
            arithmetic_violations += 1
        # Count negative closing balances.
        if sender_new < 0:
            # Count the negative sender balance.
            negative_balances += 1
        # Count negative recipient balances.
        if recipient_new < 0:
            # Count the negative recipient balance.
            negative_balances += 1
        # Update the sender balance.
        balances[sender] = sender_new
        # Update the recipient balance.
        balances[recipient] = recipient_new
    # Check continuity violations.
    add_result(
        results,
        "A9 continuity violations",
        continuity_violations,
        0,
        continuity_violations == 0,
    )
    # Check arithmetic violations.
    add_result(
        results,
        "A9 arithmetic violations",
        arithmetic_violations,
        0,
        arithmetic_violations == 0,
    )
    # Check negative balances.
    add_result(
        results,
        "A9 negative balances",
        negative_balances,
        0,
        negative_balances == 0,
    )
    # Check self-transfers.
    add_result(
        results,
        "A9 self-transfers",
        self_transfers,
        0,
        self_transfers == 0,
    )


# Check A11 mixed-scenario signal audit.
def mixed_checks(dataset, results):
    # Select mixed rows.
    mixed_rows = dataset.loc[dataset["ato_scenario"] == "ato_mixed"]
    # Parse every mixed row's signal list.
    parsed_signals = [
        [signal for signal in str(value).split("|") if signal]
        for value in mixed_rows["ato_signals"]
    ]
    # Count rows with fewer than two signals.
    low_signal_rows = sum(1 for signals in parsed_signals if len(signals) < 2)
    # Check that every mixed row carries at least two signals.
    add_result(
        results,
        "A11 mixed rows with <2 signals",
        low_signal_rows,
        0,
        low_signal_rows == 0,
    )
    # Build distinct signal pairs in a stable order.
    distinct_pairs = {
        tuple(sorted(set(signals)))
        for signals in parsed_signals
        if len(signals) >= 2
    }
    # Remove any signal name that is not in the allowed set.
    unknown_signals = sorted(
        {
            signal
            for signals in parsed_signals
            for signal in signals
            if signal not in ALLOWED_SIGNALS
        }
    )
    # Check the distinct pair count.
    add_result(
        results,
        "A11 distinct mixed signal pairs",
        len(distinct_pairs),
        A11_MIN_SIGNAL_PAIRS,
        len(distinct_pairs) >= A11_MIN_SIGNAL_PAIRS,
    )
    # Check for unknown signal names.
    add_result(
        results,
        "A11 unknown signal names",
        len(unknown_signals),
        0,
        len(unknown_signals) == 0,
    )
    # Check that mixed rows use only ATO-positive labels.
    non_ato_mixed = int((mixed_rows["isATO"] != 1).sum())
    # Record the mixed-label check.
    add_result(
        results,
        "A11 mixed rows not ATO",
        non_ato_mixed,
        0,
        non_ato_mixed == 0,
    )


# Print the validation table and return whether all checks passed.
def print_report(results, structural):
    # Print the structural section first.
    print("Synthetic ATO validation")
    print("=" * 78)
    # Stop before the table when structural checks failed.
    if structural:
        # Report each structural error.
        for error in structural:
            print(f"STRUCTURAL FAIL: {error}")
        # Return failure.
        return False
    # Print the table header.
    print(f"{'Check':<38} {'Measured':>14} {'Threshold':>12} {'Result':>8}")
    # Print a separator.
    print("-" * 78)
    # Start with all checks passing.
    all_passed = True
    # Print each result row.
    for row in results:
        # Convert the measured value to text.
        measured = str(row["measured"])
        # Convert the threshold to text.
        threshold = str(row["threshold"])
        # Read the outcome label.
        outcome = "PASS" if row["pass"] else "FAIL"
        # Print the formatted row.
        print(f"{row['check']:<38} {measured:>14} {threshold:>12} {outcome:>8}")
        # Mark the report as failed when any row fails.
        all_passed = all_passed and row["pass"]
    # Print the final verdict.
    print("-" * 78)
    print("VALIDATION PASSED" if all_passed else "VALIDATION FAILED")
    # Return the aggregate outcome.
    return all_passed


# Parse command-line options and validate the dataset.
def main(argv=None):
    # Create the argument parser.
    parser = argparse.ArgumentParser(
        description="Validate the combined synthetic ATO dataset."
    )
    # Add the combined dataset option.
    parser.add_argument(
        "--input",
        default=str(SYNTHETIC_ATO_FILE),
        help="Path to synthetic_ato_transactions.csv.",
    )
    # Add the normal-history option.
    parser.add_argument(
        "--normal-input",
        default=str(NORMAL_HISTORY_FILE),
        help="Path to normal_account_histories.csv.",
    )
    # Parse the options.
    args = parser.parse_args(argv)
    # Load both files.
    dataset, normal_history = load_data(args.input, args.normal_input)
    # Run structural checks first.
    structural = structural_errors(dataset)
    # Print structural failures before any acceptance table.
    if structural:
        # Print the failed report.
        print_report([], structural)
        # Return a failure status.
        return 1
    # Start with no acceptance rows.
    results = []
    # Run cohort checks.
    cohort_checks(dataset, results)
    # Run volume checks.
    volume_checks(dataset, normal_history, results)
    # Resolve the profiles beside the normal-history input.
    profiles_path = Path(args.normal_input).parent / CUSTOMER_PROFILES_FILE.name
    # Run A14 background-consistency checks.
    background_checks(dataset, profiles_path, results)
    # Run balance checks.
    balance_checks(dataset, results)
    # Run mixed checks.
    mixed_checks(dataset, results)
    # Print the report and return the aggregate status.
    return 0 if print_report(results, structural) else 1


# Run the validator when executed directly.
if __name__ == "__main__":
    # Exit with the validator's status.
    raise SystemExit(main())