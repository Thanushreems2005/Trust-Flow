# Purpose: Diagnose the combined synthetic ATO dataset and run the single-rule test.
# Inputs: synthetic_ato_transactions.csv, shared synthetic ATO config constants, and CLI options.
# Outputs: Printed acceptance/AUC/seed tables and optional CSV reports under the output directory.
# How to run: python -m src.data.synthetic_ato.diagnose_ato_dataset --input data/synthetic_ato/synthetic_ato_transactions.csv --verbose
# Used by: manual acceptance review and the Round V2-3b diagnostics run.

# Parse command-line options without touching any file.
import argparse

# Use bisect for prior-median and trailing in-degree lookups.
import bisect

# Use deterministic deques and counters for windowed sender features.
from collections import Counter, deque

# Use subprocess to regenerate the two extra A13 seeds without changing generator behaviour.
import subprocess

# Use sys.executable so the runner uses the same Python environment.
import sys

# Use temporary directories for A13 seed runs.
import tempfile

# Measure runtime for the diagnostics and the A13 limit.
import time

# Resolve input and output paths with pathlib.
from pathlib import Path

# Use numpy for AUC, PR-AUC, and logistic regression.
import numpy as np

# Use pandas to load and group the combined CSV.
import pandas as pd

# Import the shared synthetic ATO settings used by the checks.
from src.data.synthetic_ato.config import (
    # Import the A1 lower band.
    A1_POST_WARMUP_LOW,
    # Import the A1 upper band.
    A1_POST_WARMUP_HIGH,
    # Import the A2 maximum-velocity threshold.
    A2_MIN_MAX_PER_SENDER_STEP,
    # Import the A2 sender-step threshold.
    A2_MIN_SENDER_STEPS,
    # Import the A3 median-ratio threshold.
    A3_MIN_MEDIAN_RATIO,
    # Import the A4 Gini threshold.
    A4_MIN_MERCHANT_GINI,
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
    # Import the informational A8 test AUC ceiling.
    A8_ROC_AUC_MAX,
    # Import the amended A8 test AUC ceiling.
    A8_ROC_AUC_AMENDED_MAX,
    # Import the amended A8 test PR-AUC ceiling.
    A8_PR_AUC_MAX,
    # Import the informational original A8 minimum signal AUC.
    A8_ROC_AUC_MIN_SIGNAL,
    # Import the amended A8b best single-feature floor.
    A8B_MIN_BEST_SINGLE_ROC_AUC,
    # Import the amended A8b logistic floor.
    A8B_MIN_LOGISTIC_ROC_AUC,
    # Import the A8b bootstrap resample count.
    A8B_BOOTSTRAP_RESAMPLES,
    # Import the A8b bootstrap seed.
    A8B_BOOTSTRAP_SEED,
    # Import the A10 per-scenario-per-window threshold.
    A10_MIN_ROWS_PER_SCENARIO_WINDOW,
    # Import the A11 distinct-pair threshold.
    A11_MIN_SIGNAL_PAIRS,
    # Import the A13 runtime limit.
    A13_RUNTIME_LIMIT_SECONDS,
    # Import the A14 outside-window share tolerance.
    A14_OUTSIDE_SHARE_TOLERANCE,
    # Import the A14 sender-step burst share tolerance.
    A14_SENDER_STEP_SHARE_TOLERANCE,
    # Import the A14 activity-rate tolerance.
    A14_ACTIVITY_RATE_TOLERANCE,
    # Import the accepted seeds for A13 reporting.
    ACCEPTANCE_SEEDS,
    # Import the scenario account counts.
    ATO_SCENARIO_COUNTS,
    # Import the ATO scenario labels.
    ATO_SCENARIO_LABELS,
    # Import the earliest ATO step.
    ATO_START_MIN_STEP,
    # Import the balance tolerance.
    BALANCE_TOLERANCE,
    # Import the background scenario label.
    BACKGROUND_SCENARIO,
    # Import the currency precision.
    CENT_PRECISION,
    # Import the profile filename used beside the combined input.
    CUSTOMER_PROFILES_FILE,
    # Import the default seed used by the final ID mapping.
    DEFAULT_SEED,
    # Import the history length.
    HISTORY_STEPS,
    # Import the lookalike scenario labels.
    LOOKALIKE_SCENARIO_LABELS,
    # Import the L2 penalty for the A8 logistic fit.
    LOGISTIC_L2_PENALTY,
    # Import the learning rate for the A8 logistic fit.
    LOGISTIC_LEARNING_RATE,
    # Import the iteration count for the A8 logistic fit.
    LOGISTIC_ITERATIONS,
    # Import the merchant count for the A4 denominator.
    MERCHANT_COUNT,
    # Import the normal-history label.
    NORMAL_SCENARIO,
    # Import the exact combined schema.
    OUTPUT_COLUMNS,
    # Import the rare-prior-share threshold.
    RARE_PRIOR_SHARE_THRESHOLD,
    # Import the default combined dataset path.
    SYNTHETIC_ATO_FILE,
    # Import the default synthetic ATO data directory.
    SYNTHETIC_ATO_DATA_DIR,
    # Import the last test step.
    TEST_END,
    # Import the total customer count for mule IDs.
    TOTAL_CUSTOMERS,
    # Import the warm-up boundary for A1.
    WARM_UP_STEPS,
)

# Reuse the final seeded ID mapping for A7 mule detection.
from src.data.synthetic_ato.step01_generate_normal_histories import (
    # Import the mapping builder shared with generation and validation.
    build_account_id_mapping,
)

# Reuse the validator's A14 metric computation so both reports agree.
from src.data.synthetic_ato.validate_ato_dataset import (
    # Import the shared A14 metric helper.
    compute_a14_metrics,
)


# Define the seven A8 feature names in fixed report order.
FEATURE_NAMES = (
    "amount_to_prior_median",
    "sender_tx_count_this_step",
    "new_recipient_flag",
    "rare_type_flag",
    "off_hours_flag",
    "recipient_trailing_24h_in_degree",
    "recipient_total_in_degree",
)

# Define the four informational windowed sender features.
WINDOWED_FEATURE_NAMES = (
    "sender_tx_count_last_24",
    "sender_tx_count_last_168",
    "sender_amount_sum_last_168",
    "sender_distinct_recipients_last_168",
)

# Define the informational scenario comparisons in fixed report order.
WINDOWED_DIAGNOSTIC_SCENARIOS = (
    "ato_low_and_slow",
    "ato_velocity_burst",
    "ato_off_hours",
)

# Define the window labels used by the fixed temporal split.
WINDOW_LABELS = ("validation", "test")

# Define the audit signals accepted by the A11 parser.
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

# Define the default directory for saved diagnostic reports.
DEFAULT_DIAGNOSTICS_DIR = SYNTHETIC_ATO_DATA_DIR / "diagnostics"


# Hold the runtime choices for one diagnostic invocation.
class DiagnosticsOptions:
    # Store the selected input path.
    input_path = SYNTHETIC_ATO_FILE

    # Store the selected report directory.
    output_dir = DEFAULT_DIAGNOSTICS_DIR

    # Store whether reports should be written.
    save = False

    # Store whether verbose tables should be printed.
    verbose = False

    # Store whether the A13 seed run should execute.
    a13 = False

    # Store whether the informational windowed tables should be computed.
    windowed = False


# Parse command-line options and return an options object.
def parse_args(argv=None):
    # Create the argument parser with the diagnostic description.
    parser = argparse.ArgumentParser(
        description="Diagnose the combined synthetic ATO dataset."
    )
    # Add the combined input path option.
    parser.add_argument(
        "--input",
        type=Path,
        default=SYNTHETIC_ATO_FILE,
        help="Combined synthetic_ato_transactions.csv path.",
    )
    # Add the report output directory option.
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DIAGNOSTICS_DIR,
        help="Directory for CSV reports when --save is used.",
    )
    # Add the save switch.
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write CSV reports to the output directory.",
    )
    # Add the verbose switch.
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the full A-table and scenario x feature AUC table.",
    )
    # Add the A13 seed-run switch.
    parser.add_argument(
        "--a13",
        action="store_true",
        help="Generate seeds 2027 and 2028 and report seed stability.",
    )
    # Add the optional windowed low-and-slow switch.
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Compute and print the informational 7+4 windowed low_and_slow tables.",
    )
    # Parse the supplied arguments.
    args = parser.parse_args(argv)
    # Create the options object.
    options = DiagnosticsOptions()
    # Store the input path.
    options.input_path = args.input
    # Store the output directory.
    options.output_dir = args.output_dir
    # Store the save switch.
    options.save = args.save
    # Store the verbose switch.
    options.verbose = args.verbose
    # Store the A13 switch.
    options.a13 = args.a13
    # Store the windowed diagnostic switch.
    options.windowed = args.windowed
    # Return the populated options.
    return options


# Load and validate the combined dataset before any diagnosis.
def load_dataset(input_path):
    # Resolve the input path.
    input_path = Path(input_path)
    # Stop clearly when the dataset is missing.
    if not input_path.exists():
        # Raise because no diagnostics can run without the combined file.
        raise FileNotFoundError(f"Combined dataset not found: {input_path}")
    # Read the combined dataset.
    dataset = pd.read_csv(input_path)
    # Require the exact schema so later column selections are safe.
    if list(dataset.columns) != list(OUTPUT_COLUMNS):
        # Raise with both schemas for a fast fix.
        raise ValueError(
            f"Schema mismatch: expected {list(OUTPUT_COLUMNS)}, "
            f"got {list(dataset.columns)}"
        )
    # Convert every numeric column needed by the checks.
    numeric_columns = [
        "step",
        "event_sequence",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isATO",
        "account_compromised",
    ]
    # Visit each numeric column in fixed order.
    for column in numeric_columns:
        # Coerce with errors=raise so malformed text is not hidden.
        dataset[column] = pd.to_numeric(dataset[column], errors="raise")
    # Require unique event sequence values.
    if dataset["event_sequence"].duplicated().any():
        # Raise because feature history depends on strict event order.
        raise ValueError("event_sequence values must be unique.")
    # Require contiguous event sequence values from one.
    expected_sequence = list(range(1, len(dataset) + 1))
    # Compare the file order to the expected sequence.
    if dataset["event_sequence"].tolist() != expected_sequence:
        # Raise because the file is not in the required event order.
        raise ValueError("event_sequence values must be contiguous from 1.")
    # Require the file to be ordered by step and event sequence.
    ordered = dataset.sort_values(["step", "event_sequence"], kind="mergesort")
    # Compare row positions without changing the caller's frame.
    if ordered.index.tolist() != dataset.index.tolist():
        # Raise because prior features would otherwise be undefined.
        raise ValueError("Dataset must be ordered by (step, event_sequence).")
    # Return the validated frame.
    return dataset


# Return the median of an already sorted list.
def _median_sorted(values):
    # Handle the empty case explicitly.
    if not values:
        # Return zero so callers can use it as a neutral fallback.
        return 0.0
    # Read the list length.
    length = len(values)
    # Find the middle index.
    middle = length // 2
    # Return the odd-length middle value.
    if length % 2:
        # Return the exact middle value.
        return float(values[middle])
    # Return the average of the two middle values.
    return float(values[middle - 1] + values[middle]) / 2.0


# Build the seven observable prior-only A8 features for every row.
def build_feature_frame(dataset):
    # Start with no prior recipients per sender.
    seen_by_sender = {}
    # Start with no prior sorted amount lists per sender.
    amounts_by_sender = {}
    # Start with no prior type counts per sender.
    type_counts_by_sender = {}
    # Start with no prior hour counts per sender.
    hour_counts_by_sender = {}
    # Start with no prior same-step sender counts.
    sender_step_counts = {}
    # Start with no prior recipient step lists.
    recipient_steps = {}
    # Start with no prior recipient totals.
    recipient_totals = {}
    # Preallocate one list per output feature.
    amount_to_prior_median = []
    # Preallocate the same-step sender count list.
    sender_tx_count_this_step = []
    # Preallocate the new-recipient flag list.
    new_recipient_flag = []
    # Preallocate the rare-type flag list.
    rare_type_flag = []
    # Preallocate the off-hours flag list.
    off_hours_flag = []
    # Preallocate the trailing-24h in-degree list.
    recipient_trailing_24h_in_degree = []
    # Preallocate the total in-degree list.
    recipient_total_in_degree = []
    # Walk rows in the verified prior-first order.
    for row in dataset.itertuples(index=False):
        # Read the sender.
        sender = row.nameOrig
        # Read the recipient.
        recipient = row.nameDest
        # Read the step as an integer.
        step = int(row.step)
        # Read the amount as a float.
        amount = float(row.amount)
        # Read the transaction type.
        transaction_type = row.type
        # Compute the hour-of-day mapping used by the data.
        hour = step % 24
        # Read this sender's prior sorted amount list.
        sender_amounts = amounts_by_sender.get(sender)
        # Use a neutral ratio when the sender has no prior amount.
        if sender_amounts:
            # Compute the sender's prior median amount.
            prior_median = _median_sorted(sender_amounts)
            # Compute the current amount ratio against the prior median.
            ratio = amount / prior_median if prior_median > 0 else 1.0
        else:
            # Use one so the first observation is neutral.
            ratio = 1.0
        # Store the amount-to-prior-median feature.
        amount_to_prior_median.append(float(ratio))
        # Read the prior same-step sender count.
        prior_same_step = sender_step_counts.get((sender, step), 0)
        # Store the prior same-step count feature.
        sender_tx_count_this_step.append(float(prior_same_step))
        # Read the sender's prior seen-recipient set.
        sender_seen = seen_by_sender.get(sender)
        # Mark the recipient as new when it was never seen before this row.
        is_new_recipient = 0 if sender_seen and recipient in sender_seen else 1
        # Store the new-recipient flag.
        new_recipient_flag.append(float(is_new_recipient))
        # Read the sender's prior type counts.
        type_counts = type_counts_by_sender.get(sender, {})
        # Compute the number of prior sender rows.
        prior_type_total = sum(type_counts.values())
        # Compute the prior share of the current type.
        prior_type_share = (
            type_counts.get(transaction_type, 0) / prior_type_total
            if prior_type_total
            else 0.0
        )
        # Mark the type as rare when it was absent or below the prior-share threshold.
        is_rare_type = (
            1
            if prior_type_total == 0
            or prior_type_share < RARE_PRIOR_SHARE_THRESHOLD
            else 0
        )
        # Store the rare-type flag.
        rare_type_flag.append(float(is_rare_type))
        # Read the sender's prior hour counts.
        hour_counts = hour_counts_by_sender.get(sender, {})
        # Compute the number of prior sender rows for the hour view.
        prior_hour_total = sum(hour_counts.values())
        # Compute the prior share of the current hour.
        prior_hour_share = (
            hour_counts.get(hour, 0) / prior_hour_total
            if prior_hour_total
            else 0.0
        )
        # Mark the hour as off-hours when it was absent or below the prior-share threshold.
        is_off_hours = (
            1
            if prior_hour_total == 0
            or prior_hour_share < RARE_PRIOR_SHARE_THRESHOLD
            else 0
        )
        # Store the off-hours flag.
        off_hours_flag.append(float(is_off_hours))
        # Read the recipient's prior step list.
        prior_recipient_steps = recipient_steps.get(recipient, [])
        # Count prior recipient rows in the trailing 24 steps, including earlier same-step rows.
        trailing_start = step - 24
        # Find the first prior step at or after the trailing start.
        trailing_index = bisect.bisect_left(prior_recipient_steps, trailing_start)
        # Compute the trailing count.
        trailing_count = len(prior_recipient_steps) - trailing_index
        # Store the trailing-24h in-degree feature.
        recipient_trailing_24h_in_degree.append(float(trailing_count))
        # Read the recipient's prior total in-degree.
        total_in_degree = recipient_totals.get(recipient, 0)
        # Store the total in-degree feature.
        recipient_total_in_degree.append(float(total_in_degree))
        # Add the current recipient to the sender's prior-seen set.
        seen_by_sender.setdefault(sender, set()).add(recipient)
        # Add the current amount to the sender's sorted prior-amount list.
        bisect.insort(amounts_by_sender.setdefault(sender, []), amount)
        # Add the current type to the sender's prior type counts.
        sender_type_counts = type_counts_by_sender.setdefault(sender, {})
        # Increment the current type count.
        sender_type_counts[transaction_type] = sender_type_counts.get(transaction_type, 0) + 1
        # Add the current hour to the sender's prior hour counts.
        sender_hour_counts = hour_counts_by_sender.setdefault(sender, {})
        # Increment the current hour count.
        sender_hour_counts[hour] = sender_hour_counts.get(hour, 0) + 1
        # Increment the sender's same-step count for later rows.
        sender_step_counts[(sender, step)] = prior_same_step + 1
        # Append the step to the recipient's sorted prior step list.
        recipient_steps.setdefault(recipient, []).append(step)
        # Increment the recipient's prior total in-degree for later rows.
        recipient_totals[recipient] = total_in_degree + 1
    # Build the feature frame with the original row index.
    features = pd.DataFrame(
        {
            "amount_to_prior_median": amount_to_prior_median,
            "sender_tx_count_this_step": sender_tx_count_this_step,
            "new_recipient_flag": new_recipient_flag,
            "rare_type_flag": rare_type_flag,
            "off_hours_flag": off_hours_flag,
            "recipient_trailing_24h_in_degree": recipient_trailing_24h_in_degree,
            "recipient_total_in_degree": recipient_total_in_degree,
        },
        index=dataset.index,
    )
    # Return the feature frame.
    return features


# Build four informational windowed sender features from strictly earlier rows.
def build_windowed_features(dataset):
    # Start with no per-sender trailing windows.
    sender_windows = {}
    # Preallocate one list per output feature.
    tx_count_last_24 = []
    # Preallocate the 168-step tx count list.
    tx_count_last_168 = []
    # Preallocate the 168-step amount sum list.
    amount_sum_last_168 = []
    # Preallocate the 168-step distinct-recipient count list.
    distinct_recipients_last_168 = []
    # Walk rows in the verified prior-first order.
    for row in dataset.itertuples(index=False):
        # Read the sender.
        sender = row.nameOrig
        # Read the step as an integer.
        step = int(row.step)
        # Read the amount as a float.
        amount = float(row.amount)
        # Read the recipient.
        recipient = row.nameDest
        # Create the sender's trailing-window state on first use.
        state = sender_windows.get(sender)
        # Build the state when this sender is new.
        if state is None:
            # Store independent 24-step and 168-step deques plus a recipient counter.
            state = {
                "last_24": deque(),
                "last_168": deque(),
                "amount_sum_168": 0.0,
                "recipient_counts_168": Counter(),
            }
            # Register the state for later rows.
            sender_windows[sender] = state
        # Drop 24-step rows at or before the exclusive lookback boundary.
        while state["last_24"] and state["last_24"][0][0] <= step - 24:
            # Remove the oldest 24-step row.
            state["last_24"].popleft()
        # Drop 168-step rows at or before the exclusive lookback boundary.
        while state["last_168"] and state["last_168"][0][0] <= step - 168:
            # Remove the oldest 168-step row.
            _, old_amount, old_recipient = state["last_168"].popleft()
            # Remove its amount from the trailing sum.
            state["amount_sum_168"] -= old_amount
            # Decrement its recipient count.
            state["recipient_counts_168"][old_recipient] -= 1
            # Drop zero recipient counts so distinct counts stay exact.
            if state["recipient_counts_168"][old_recipient] == 0:
                # Remove the empty recipient entry.
                del state["recipient_counts_168"][old_recipient]
        # Record the prior 24-step sender transaction count.
        tx_count_last_24.append(float(len(state["last_24"])))
        # Record the prior 168-step sender transaction count.
        tx_count_last_168.append(float(len(state["last_168"])))
        # Record the prior 168-step sender amount sum.
        amount_sum_last_168.append(float(state["amount_sum_168"]))
        # Record the prior 168-step distinct-recipient count.
        distinct_recipients_last_168.append(float(len(state["recipient_counts_168"])))
        # Add the current row only after its features are recorded.
        state["last_24"].append((step, amount, recipient))
        # Add the current row to the 168-step window.
        state["last_168"].append((step, amount, recipient))
        # Add its amount to the 168-step sum.
        state["amount_sum_168"] += amount
        # Increment its recipient count.
        state["recipient_counts_168"][recipient] += 1
    # Build the windowed feature frame with the original row index.
    return pd.DataFrame(
        {
            "sender_tx_count_last_24": tx_count_last_24,
            "sender_tx_count_last_168": tx_count_last_168,
            "sender_amount_sum_last_168": amount_sum_last_168,
            "sender_distinct_recipients_last_168": distinct_recipients_last_168,
        },
        index=dataset.index,
    )


# Standardise, fit, and score one logistic comparison without changing A8 checks.
def _fit_and_score_logistic(validation_features, validation_labels,
                            test_features, test_labels):
    # Compute validation means for standardisation.
    means = validation_features.mean(axis=0)
    # Compute validation standard deviations for standardisation.
    standard_deviations = validation_features.std(axis=0)
    # Replace zero deviations with one.
    standard_deviations = np.where(standard_deviations == 0, 1.0, standard_deviations)
    # Standardise validation features with validation statistics only.
    validation_standardised = (validation_features - means) / standard_deviations
    # Standardise test features with the same validation statistics.
    test_standardised = (test_features - means) / standard_deviations
    # Fit the logistic model on the validation comparison.
    weights = fit_logistic(validation_standardised, validation_labels.astype(float))
    # Score the test rows with the fitted model.
    test_logits = weights[0] + test_standardised @ weights[1:]
    # Convert logits to probabilities.
    test_probabilities = _sigmoid(test_logits)
    # Compute the test ROC-AUC.
    test_auc = roc_auc(test_probabilities, test_labels)
    # Return the scores and AUC.
    return test_probabilities, test_auc


# Compute the informational 7-feature versus 7+4 windowed comparison.
def compute_windowed_diagnostics(dataset, features, windowed_features):
    # Read the seven A8 features in fixed report order.
    base_matrix = features.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    # Append the four windowed features in fixed report order.
    extended_matrix = np.column_stack([
        base_matrix,
        windowed_features.loc[:, list(WINDOWED_FEATURE_NAMES)].to_numpy(dtype=float),
    ])
    # Read the validation-window mask.
    validation_mask = dataset["window"].eq("validation").to_numpy()
    # Read the test-window mask.
    test_mask = dataset["window"].eq("test").to_numpy()
    # Read the ATO-positive mask.
    ato_mask = dataset["isATO"].eq(1).to_numpy()
    # Read the non-ATO negative mask.
    negative_mask = dataset["isATO"].eq(0).to_numpy()
    # Read the scenario labels.
    scenario_values = dataset["ato_scenario"].to_numpy()
    # Start with no informational rows.
    rows = []
    # Compute each requested scenario.
    for scenario_index, scenario in enumerate(WINDOWED_DIAGNOSTIC_SCENARIOS):
        # Build the validation positive mask for this scenario.
        validation_positive = validation_mask & ato_mask & (scenario_values == scenario)
        # Build the validation negative mask.
        validation_negative = validation_mask & negative_mask
        # Build the test positive mask for this scenario.
        test_positive = test_mask & ato_mask & (scenario_values == scenario)
        # Build the test negative mask.
        test_negative = test_mask & negative_mask
        # Combine validation rows for this comparison.
        validation_rows = validation_positive | validation_negative
        # Combine test rows for this comparison.
        test_rows = test_positive | test_negative
        # Read validation labels.
        validation_labels = validation_positive[validation_rows]
        # Read test labels.
        test_labels = test_positive[test_rows]
        # Stop when either window lacks both classes.
        if not validation_labels.any() or not test_labels.any() or validation_labels.all() or test_labels.all():
            # Record an unavailable informational row.
            rows.append({
                "scenario": scenario,
                "validation_positives": int(validation_positive.sum()),
                "test_positives": int(test_positive.sum()),
                "base_auc": float("nan"),
                "base_se": float("nan"),
                "windowed_auc": float("nan"),
                "windowed_se": float("nan"),
                "delta": float("nan"),
            })
            # Move to the next scenario.
            continue
        # Fit the seven-feature logistic on validation.
        base_scores, base_auc = _fit_and_score_logistic(
            base_matrix[validation_rows],
            validation_labels,
            base_matrix[test_rows],
            test_labels,
        )
        # Fit the seven-plus-four-feature logistic on validation.
        windowed_scores, windowed_auc = _fit_and_score_logistic(
            extended_matrix[validation_rows],
            validation_labels,
            extended_matrix[test_rows],
            test_labels,
        )
        # Compute the seeded bootstrap standard error for the base model.
        base_se = bootstrap_roc_auc_se(
            base_scores,
            test_labels,
            A8B_BOOTSTRAP_RESAMPLES,
            A8B_BOOTSTRAP_SEED + 100 + scenario_index * 2,
        )
        # Compute the seeded bootstrap standard error for the windowed model.
        windowed_se = bootstrap_roc_auc_se(
            windowed_scores,
            test_labels,
            A8B_BOOTSTRAP_RESAMPLES,
            A8B_BOOTSTRAP_SEED + 101 + scenario_index * 2,
        )
        # Record this scenario's informational comparison.
        rows.append({
            "scenario": scenario,
            "validation_positives": int(validation_positive.sum()),
            "test_positives": int(test_positive.sum()),
            "base_auc": base_auc,
            "base_se": base_se,
            "windowed_auc": windowed_auc,
            "windowed_se": windowed_se,
            "delta": windowed_auc - base_auc if math_is_finite(windowed_auc) and math_is_finite(base_auc) else float("nan"),
        })
    # Return the informational rows.
    return rows


# ---------------------------------------------------------
# SHARED ACCEPTANCE HELPERS
# ---------------------------------------------------------

# Build one printable check-result record.
def _result(check_id, name, measured, threshold, passed):
    # Return the check in the report's consistent shape.
    return {
        "id": check_id,
        "check": name,
        "measured": measured,
        "threshold": threshold,
        "passed": bool(passed),
    }


# Build a fixed merchant-ID list for the A4 denominator.
def _merchant_ids():
    # Return all configured merchant IDs in ascending order.
    return [f"M{index:05d}" for index in range(1, MERCHANT_COUNT + 1)]


# Build the dedicated mule-ID set for A7.
def _mule_ids(seed=DEFAULT_SEED):
    # Build the final seeded ID mapping used by the generator.
    mapping = build_account_id_mapping(seed)
    # Return the relabelled mule IDs from the canonical mule range.
    return {
        relabelled
        for canonical, relabelled in mapping.items()
        if int(canonical[1:]) > TOTAL_CUSTOMERS
    }


# Compute the Gini coefficient for a nonnegative count vector.
def _gini(values):
    # Convert the input to a flat float array.
    counts = np.asarray(values, dtype=float).ravel()
    # Return zero when there are no values.
    if counts.size == 0:
        # Treat an empty population as zero concentration.
        return 0.0
    # Return zero when every count is zero.
    total = counts.sum()
    # Guard against a zero total.
    if total <= 0:
        # Treat no activity as zero concentration.
        return 0.0
    # Sort counts ascending for the standard Gini formula.
    counts = np.sort(counts)
    # Build the one-based rank vector.
    ranks = np.arange(1, counts.size + 1, dtype=float)
    # Compute the Gini coefficient.
    gini = (2.0 * np.sum(ranks * counts) / (counts.size * total)) - (
        (counts.size + 1.0) / counts.size
    )
    # Clamp tiny floating-point noise into the valid range.
    return float(min(max(gini, 0.0), 1.0))


# ---------------------------------------------------------
# A1-A7 CHECKS
# ---------------------------------------------------------

# Compute the raw and post-warm-up normal new-recipient rates.
def check_a1(dataset):
    # Start with no recipient history per sender.
    seen_by_sender = {}
    # Count raw normal rows.
    raw_total = 0
    # Count raw new-recipient normal rows.
    raw_new = 0
    # Count post-warm-up normal rows.
    post_total = 0
    # Count post-warm-up new-recipient normal rows.
    post_new = 0
    # Select the normal-history mask once.
    normal_mask = dataset["ato_scenario"].eq(NORMAL_SCENARIO).to_numpy()
    # Walk rows in strict event order.
    for row_index, row in enumerate(dataset.itertuples(index=False)):
        # Read the sender's prior-seen set.
        sender_seen = seen_by_sender.setdefault(row.nameOrig, set())
        # Determine whether this recipient was unseen for this sender.
        is_new = row.nameDest not in sender_seen
        # Update only normal-history denominators and numerators.
        if normal_mask[row_index]:
            # Count the raw normal row.
            raw_total += 1
            # Count the raw new-recipient row.
            raw_new += int(is_new)
            # Keep only rows strictly after the warm-up boundary for the banded rate.
            if int(row.step) > WARM_UP_STEPS:
                # Count the post-warm-up row.
                post_total += 1
                # Count the post-warm-up new-recipient row.
                post_new += int(is_new)
        # Add the current recipient to the sender's prior-seen set.
        sender_seen.add(row.nameDest)
    # Compute the raw novelty rate.
    raw_rate = raw_new / raw_total if raw_total else float("nan")
    # Compute the post-warm-up novelty rate.
    post_rate = post_new / post_total if post_total else float("nan")
    # Check the post-warm-up band.
    passed = (
        math_is_finite(post_rate)
        and A1_POST_WARMUP_LOW <= post_rate <= A1_POST_WARMUP_HIGH
    )
    # Return one A1 row with both reported values.
    return _result(
        "A1",
        "A1 normal new-recipient rate",
        f"raw={raw_rate:.4f}; post={post_rate:.4f}",
        f"post in [{A1_POST_WARMUP_LOW}, {A1_POST_WARMUP_HIGH}]",
        passed,
    )


# Return whether a float is finite without importing the whole math module.
def math_is_finite(value):
    # Use numpy's finite check so NaN and infinity are both rejected.
    return bool(np.isfinite(value))


# Compute the normal per-step activity checks.
def check_a2(dataset):
    # Select normal-history rows only.
    normal = dataset.loc[dataset["ato_scenario"] == NORMAL_SCENARIO]
    # Count normal rows per sender and step.
    per_step = normal.groupby(["nameOrig", "step"], sort=True).size()
    # Compute the maximum normal transactions in one sender-step.
    maximum = int(per_step.max()) if len(per_step) else 0
    # Count sender-steps with at least two normal transactions.
    sender_steps = int((per_step >= 2).sum())
    # Require both the maximum and the count.
    passed = (
        maximum >= A2_MIN_MAX_PER_SENDER_STEP
        and sender_steps >= A2_MIN_SENDER_STEPS
    )
    # Return the A2 row.
    return _result(
        "A2",
        "A2 normal per-step activity",
        f"max={maximum}; sender_steps={sender_steps}",
        f"max>={A2_MIN_MAX_PER_SENDER_STEP}; steps>={A2_MIN_SENDER_STEPS}",
        passed,
    )


# Compute A3 from realised history-row medians, never the profile file.
def check_a3(dataset):
    # Select normal-history rows only.
    normal = dataset.loc[dataset["ato_scenario"] == NORMAL_SCENARIO]
    # Compute one realised median amount per sender.
    medians = normal.groupby("nameOrig", sort=True)["amount"].median()
    # Require at least two senders before taking percentiles.
    if len(medians) >= 2 and medians.quantile(0.10) > 0:
        # Compute the p90/p10 median ratio.
        ratio = float(medians.quantile(0.90) / medians.quantile(0.10))
    else:
        # Mark the ratio undefined when the fixture is too small.
        ratio = float("nan")
    # Check the A3 threshold.
    passed = math_is_finite(ratio) and ratio >= A3_MIN_MEDIAN_RATIO
    # Return the A3 row.
    return _result(
        "A3",
        "A3 realised median amount ratio",
        f"{ratio:.4f}" if math_is_finite(ratio) else "nan",
        f">={A3_MIN_MEDIAN_RATIO}",
        passed,
    )


# Compute A4 merchant in-degree concentration.
def check_a4(dataset):
    # Select normal-history rows only.
    normal = dataset.loc[dataset["ato_scenario"] == NORMAL_SCENARIO]
    # Select merchant recipients by their ID prefix.
    merchants = normal.loc[normal["nameDest"].str.startswith("M"), "nameDest"]
    # Count receipts for every observed merchant.
    observed_counts = merchants.value_counts()
    # Reindex onto all configured merchants so zero-receipt hubs are included.
    counts = observed_counts.reindex(_merchant_ids(), fill_value=0)
    # Compute the Gini coefficient.
    gini = _gini(counts.to_numpy())
    # Check the A4 threshold.
    passed = gini >= A4_MIN_MERCHANT_GINI
    # Return the A4 row.
    return _result(
        "A4",
        "A4 merchant in-degree Gini",
        f"{gini:.4f}",
        f">={A4_MIN_MERCHANT_GINI}",
        passed,
    )


# Compute A5 amount-ratio variation against realised history medians.
def check_a5(dataset):
    # Select normal-history rows for the observed medians.
    normal = dataset.loc[dataset["ato_scenario"] == NORMAL_SCENARIO]
    # Compute observed median amounts per sender.
    observed_medians = normal.groupby("nameOrig", sort=True)["amount"].median()
    # Select ATO rows.
    ato = dataset.loc[dataset["isATO"] == 1].copy()
    # Attach the observed median for each ATO sender.
    ato["observed_median"] = ato["nameOrig"].map(observed_medians)
    # Drop rows without an observed baseline so the ratios remain defined.
    ato = ato.loc[ato["observed_median"].notna() & (ato["observed_median"] > 0)]
    # Compute realized amount ratios.
    ratios = ato["amount"] / ato["observed_median"]
    # Count distinct ratios at six decimals.
    distinct = int(ratios.round(6).nunique()) if len(ratios) else 0
    # Compute the coefficient of variation.
    cv = float(ratios.std(ddof=0) / ratios.mean()) if len(ratios) and ratios.mean() else float("nan")
    # Compute the interquartile range.
    iqr = (
        float(ratios.quantile(0.75) - ratios.quantile(0.25))
        if len(ratios)
        else float("nan")
    )
    # Require every A5 condition.
    passed = (
        distinct >= A5_MIN_DISTINCT_RATIOS
        and math_is_finite(cv)
        and cv >= A5_MIN_CV
        and math_is_finite(iqr)
        and iqr >= A5_MIN_IQR
    )
    # Return the A5 row.
    return _result(
        "A5",
        "A5 ATO amount not constant",
        f"distinct={distinct}; CV={cv:.4f}; IQR={iqr:.4f}",
        f"distinct>={A5_MIN_DISTINCT_RATIOS}; CV>={A5_MIN_CV}; IQR>={A5_MIN_IQR}",
        passed,
    )


# Compute A6 lookalike volume.
def check_a6(dataset):
    # Select lookalike rows.
    lookalike = dataset.loc[
        dataset["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS)
    ]
    # Count all lookalike rows.
    total = int(len(lookalike))
    # Start with no per-scenario counts.
    per_scenario = {}
    # Count every lookalike scenario in fixed order.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Count this lookalike scenario's rows.
        per_scenario[scenario] = int((lookalike["ato_scenario"] == scenario).sum())
    # Compute the smallest per-scenario count.
    minimum = min(per_scenario.values()) if per_scenario else 0
    # Find a scenario with the minimum count for a short label.
    minimum_scenario = min(per_scenario, key=per_scenario.get) if per_scenario else "none"
    # Require the total and every scenario floor.
    passed = (
        total >= A6_MIN_TOTAL_LOOKALIKE
        and all(count >= A6_MIN_PER_SCENARIO for count in per_scenario.values())
    )
    # Return the A6 row.
    return _result(
        "A6",
        "A6 lookalike volume",
        f"total={total}; min={minimum} ({minimum_scenario})",
        f"total>={A6_MIN_TOTAL_LOOKALIKE}; each>={A6_MIN_PER_SCENARIO}",
        passed,
    )


# Compute A7 mule graph signal.
def check_a7(dataset, seed=DEFAULT_SEED):
    # Build the dedicated mule ID set for this seed.
    mule_ids = _mule_ids(seed)
    # Select rows whose recipient is in the dedicated mule pool.
    mule_rows = dataset.loc[dataset["nameDest"].isin(mule_ids)]
    # Count distinct compromised senders into the mule pool.
    compromised_senders = int(
        mule_rows.loc[mule_rows["isATO"] == 1, "nameOrig"].nunique()
    )
    # Count mule rows from non-ATO senders.
    non_ato_rows = int((mule_rows["isATO"] == 0).sum())
    # Compute the non-ATO mule share.
    non_ato_share = non_ato_rows / len(mule_rows) if len(mule_rows) else 0.0
    # Require both A7 conditions.
    passed = (
        compromised_senders >= A7_MIN_COMPROMISED_MULE_SENDERS
        and non_ato_share >= A7_MIN_NON_ATO_MULE_SHARE
    )
    # Return the A7 row.
    return _result(
        "A7",
        "A7 mule graph signal",
        f"senders={compromised_senders}; nonATO_share={non_ato_share:.4f}",
        f"senders>={A7_MIN_COMPROMISED_MULE_SENDERS}; share>={A7_MIN_NON_ATO_MULE_SHARE}",
        passed,
    )


# ---------------------------------------------------------
# A9-A11 CHECKS
# ---------------------------------------------------------

# Compute A9 balance integrity over the whole combined file.
def check_a9(dataset):
    # Start with no known balances.
    balances = {}
    # Count continuity violations.
    continuity = 0
    # Count arithmetic violations.
    arithmetic = 0
    # Count negative closing balances.
    negative = 0
    # Count self-transfers.
    self_transfers = 0
    # Walk rows in file order.
    for row in dataset.itertuples(index=False):
        # Read the sender.
        sender = row.nameOrig
        # Read the recipient.
        recipient = row.nameDest
        # Count self-transfers.
        if sender == recipient:
            # Increment the self-transfer counter.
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
            # Increment the continuity counter.
            continuity += 1
        # Check recipient continuity against the latest known balance.
        if (
            recipient in balances
            and abs(balances[recipient] - recipient_old) > BALANCE_TOLERANCE
        ):
            # Increment the continuity counter.
            continuity += 1
        # Check sender arithmetic.
        if abs((sender_old - amount) - sender_new) > BALANCE_TOLERANCE:
            # Increment the arithmetic counter.
            arithmetic += 1
        # Check recipient arithmetic.
        if abs((recipient_old + amount) - recipient_new) > BALANCE_TOLERANCE:
            # Increment the arithmetic counter.
            arithmetic += 1
        # Count a negative sender closing balance.
        if sender_new < 0:
            # Increment the negative-balance counter.
            negative += 1
        # Count a negative recipient closing balance.
        if recipient_new < 0:
            # Increment the negative-balance counter.
            negative += 1
        # Update the sender balance for later rows.
        balances[sender] = sender_new
        # Update the recipient balance for later rows.
        balances[recipient] = recipient_new
    # Require zero violations everywhere.
    passed = continuity == 0 and arithmetic == 0 and negative == 0 and self_transfers == 0
    # Return the A9 row.
    return _result(
        "A9",
        "A9 balance integrity",
        (
            f"continuity={continuity}; arithmetic={arithmetic}; "
            f"negative={negative}; self={self_transfers}"
        ),
        "all=0",
        passed,
    )


# Compute A10 time boundaries and per-window scenario volume.
def check_a10(dataset):
    # Count rows outside the total timeline.
    bad_steps = int(
        ((dataset["step"] < 1) | (dataset["step"] > TEST_END)).sum()
    )
    # Count ATO rows before step 721.
    early_ato = int(
        ((dataset["isATO"] == 1) & (dataset["step"] < ATO_START_MIN_STEP)).sum()
    )
    # Select ATO rows.
    ato = dataset.loc[dataset["isATO"] == 1]
    # Start with no per-scenario-window counts.
    counts = {}
    # Count every scenario in every window.
    for scenario in ATO_SCENARIO_LABELS:
        # Select this scenario's ATO rows.
        scenario_rows = ato.loc[ato["ato_scenario"] == scenario]
        # Count validation positives.
        counts[(scenario, "validation")] = int(
            (scenario_rows["window"] == "validation").sum()
        )
        # Count test positives.
        counts[(scenario, "test")] = int((scenario_rows["window"] == "test").sum())
    # Compute the smallest validation count.
    min_validation = min(
        counts[(scenario, "validation")] for scenario in ATO_SCENARIO_LABELS
    )
    # Compute the smallest test count.
    min_test = min(counts[(scenario, "test")] for scenario in ATO_SCENARIO_LABELS)
    # Require all boundary and volume conditions.
    passed = (
        bad_steps == 0
        and early_ato == 0
        and all(count >= A10_MIN_ROWS_PER_SCENARIO_WINDOW for count in counts.values())
    )
    # Return the A10 row.
    return _result(
        "A10",
        "A10 time boundaries",
        (
            f"bad_steps={bad_steps}; early_ATO={early_ato}; "
            f"min_val={min_validation}; min_test={min_test}"
        ),
        f"bad=0; early=0; each>={A10_MIN_ROWS_PER_SCENARIO_WINDOW}",
        passed,
    )


# Compute A11 mixed-scenario signal audit.
def check_a11(dataset):
    # Select mixed rows.
    mixed = dataset.loc[dataset["ato_scenario"] == "ato_mixed"]
    # Parse every mixed row's signal list.
    parsed = [
        [signal for signal in str(value).split("|") if signal]
        for value in mixed["ato_signals"]
    ]
    # Compute the minimum signal count per mixed row.
    minimum_signals = min((len(signals) for signals in parsed), default=0)
    # Build distinct signal-pair combinations in a stable order.
    distinct_pairs = {
        tuple(sorted(set(signals))) for signals in parsed if len(signals) >= 2
    }
    # Find unknown signal names.
    unknown_signals = {
        signal
        for signals in parsed
        for signal in signals
        if signal not in ALLOWED_SIGNALS
    }
    # Require at least two signals on every row, enough pairs, and no unknown names.
    passed = (
        len(mixed) > 0
        and minimum_signals >= 2
        and len(distinct_pairs) >= A11_MIN_SIGNAL_PAIRS
        and len(unknown_signals) == 0
    )
    # Return the A11 row.
    return _result(
        "A11",
        "A11 mixed signal audit",
        (
            f"min_signals={minimum_signals}; pairs={len(distinct_pairs)}; "
            f"unknown={len(unknown_signals)}"
        ),
        f"min>=2; pairs>={A11_MIN_SIGNAL_PAIRS}; unknown=0",
        passed,
    )


# Compute A14 background consistency against the normal history.
def check_a14(dataset, profiles_path):
    # Treat a missing path as unavailable rather than raising.
    if profiles_path is None:
        # Build an unavailable metric bundle.
        metrics = {"available": False}
    else:
        # Compute the shared A14 metrics.
        metrics = compute_a14_metrics(dataset, profiles_path)
    # Return three failing rows when profiles are unavailable.
    if not metrics["available"]:
        # Return the unavailable A14 rows.
        return [
            _result(
                "A14a",
                "A14a outside-window share",
                "unavailable",
                "profiles",
                False,
            ),
            _result(
                "A14b",
                "A14b sender-step burst share",
                "unavailable",
                "profiles",
                False,
            ),
            _result(
                "A14c",
                "A14c activity rate",
                "unavailable",
                "profiles",
                False,
            ),
        ]
    # Return the three A14 rows with post/history pairs.
    return [
        _result(
            "A14a",
            "A14a outside-window share",
            f"{metrics['post_outside']:.4f}/{metrics['history_outside']:.4f}",
            f"|d|<={A14_OUTSIDE_SHARE_TOLERANCE}",
            metrics["outside_delta"] <= A14_OUTSIDE_SHARE_TOLERANCE,
        ),
        _result(
            "A14b",
            "A14b sender-step burst share",
            f"{metrics['post_burst']:.4f}/{metrics['history_burst']:.4f}",
            f"|d|<={A14_SENDER_STEP_SHARE_TOLERANCE}",
            metrics["burst_delta"] <= A14_SENDER_STEP_SHARE_TOLERANCE,
        ),
        _result(
            "A14c",
            "A14c activity rate",
            f"{metrics['post_rate']:.2f}/{metrics['history_rate']:.2f}",
            f"rel<={A14_ACTIVITY_RATE_TOLERANCE}",
            metrics["rate_delta"] <= A14_ACTIVITY_RATE_TOLERANCE,
        ),
    ]


# ---------------------------------------------------------
# ORACLE: OFF-HOURS EXPLANATION ONLY
# This oracle is never an A8 feature and never an acceptance check.
# ---------------------------------------------------------

# Return whether an hour lies inside a wrapping home window.
def _hour_in_true_window(hour, start, length):
    # Use modular arithmetic so windows can wrap past midnight.
    return (hour - start) % 24 < length


# Compute the true-home-window off-hours oracle for explanation only.
def compute_off_hours_oracle(dataset, profiles_path):
    # Resolve the profile path.
    profiles_path = Path(profiles_path)
    # Report unavailability without failing diagnostics when profiles are absent.
    if not profiles_path.exists():
        # Return an explicit unavailable result for small fixtures.
        return {
            "available": False,
            "profiles_path": str(profiles_path),
            "windows": {},
        }
    # Read the ground-truth customer profiles.
    profiles = pd.read_csv(profiles_path)
    # Require the identity and home-window columns used by the oracle.
    required = {
        "customer_id",
        "home_window_start",
        "home_window_length",
    }
    # Find missing profile columns.
    missing_columns = required - set(profiles.columns)
    # Stop clearly when the profile schema is incomplete.
    if missing_columns:
        # Raise because the oracle cannot infer true home windows.
        raise ValueError(
            f"Missing profile columns for off-hours oracle: {sorted(missing_columns)}"
        )
    # Build a customer-to-home-window map.
    home_windows = {}
    # Visit every profile row.
    for row in profiles.itertuples(index=False):
        # Store the true start and length for this customer.
        home_windows[row.customer_id] = (
            int(row.home_window_start),
            int(row.home_window_length),
        )
    # Find dataset senders without a profile.
    missing_senders = sorted(set(dataset["nameOrig"]) - set(home_windows))
    # Stop clearly when the oracle cannot score every row.
    if missing_senders:
        # Raise with a short sample of the missing IDs.
        raise ValueError(
            f"Missing profiles for off-hours oracle senders: {missing_senders[:5]}"
        )
    # Start with no outside-window scores.
    outside_scores = []
    # Walk rows in the verified order.
    for row in dataset.itertuples(index=False):
        # Read the sender's true home window.
        start, length = home_windows[row.nameOrig]
        # Score outside as one and inside as zero.
        outside_scores.append(
            0.0
            if _hour_in_true_window(int(row.step) % 24, start, length)
            else 1.0
        )
    # Build a score series aligned to the dataset index.
    outside = pd.Series(outside_scores, index=dataset.index, dtype=float)
    # Start with no per-window oracle results.
    windows = {}
    # Compute the oracle in both fixed windows.
    for window in WINDOW_LABELS:
        # Select this window.
        window_mask = dataset["window"].eq(window)
        # Select off-hours ATO positives.
        positive = (
            window_mask
            & dataset["isATO"].eq(1)
            & dataset["ato_scenario"].eq("ato_off_hours")
        )
        # Select all non-ATO negatives in the same window.
        negative = window_mask & dataset["isATO"].eq(0)
        # Combine positives and negatives for the ROC-AUC comparison.
        rows = positive | negative
        # Compute the true-outside ROC-AUC.
        auc = roc_auc(outside[rows].to_numpy(), positive[rows].to_numpy())
        # Compute the share of off-hours positives outside the true window.
        outside_share = (
            float(outside[positive].mean()) if positive.any() else float("nan")
        )
        # Store this window's explanation metrics.
        windows[window] = {
            "roc_auc": auc,
            "outside_share": outside_share,
            "positives": int(positive.sum()),
            "negatives": int(negative.sum()),
        }
    # Return the oracle result with the profile source.
    return {
        "available": True,
        "profiles_path": str(profiles_path),
        "windows": windows,
    }


# Print the off-hours oracle and its plain-language interpretation.
def print_off_hours_oracle(oracle, observed_test_auc):
    # Print the clearly labelled oracle heading.
    print("\nORACLE (off-hours explanation only; not an A8 feature or acceptance check)")
    # Print the profile source.
    print(f"Profiles: {oracle['profiles_path']}")
    # Handle missing profiles explicitly.
    if not oracle["available"]:
        # Report that the oracle could not run.
        print("Oracle unavailable: customer_profiles.csv was not found.")
        # Stop after the unavailable message.
        return
    # Print every window's oracle result.
    for window in WINDOW_LABELS:
        # Read the window result.
        result = oracle["windows"][window]
        # Format the ROC-AUC.
        auc_text = (
            f"{result['roc_auc']:.4f}"
            if math_is_finite(result["roc_auc"])
            else "nan"
        )
        # Format the outside share.
        share_text = (
            f"{result['outside_share']:.4f}"
            if math_is_finite(result["outside_share"])
            else "nan"
        )
        # Print the window metrics.
        print(
            f"{window}: outside_true_window ROC-AUC={auc_text}; "
            f"outside_share={share_text}; "
            f"positives={result['positives']}; negatives={result['negatives']}"
        )
    # Read the two shares for the interpretation rule.
    shares = [
        oracle["windows"][window]["outside_share"]
        for window in WINDOW_LABELS
    ]
    # Format the observed A8 flag AUC for comparison.
    observed_text = (
        f"{observed_test_auc:.4f}"
        if math_is_finite(observed_test_auc)
        else "nan"
    )
    # Treat the generator as matching the 80% spec when both shares are near it.
    generator_matches_spec = all(
        math_is_finite(share) and 0.70 <= share <= 0.90
        for share in shares
    )
    # Read the test-window oracle AUC for the interpretation.
    test_oracle_auc = oracle["windows"]["test"]["roc_auc"]
    # Format the test-window oracle AUC.
    test_oracle_text = (
        f"{test_oracle_auc:.4f}"
        if math_is_finite(test_oracle_auc)
        else "nan"
    )
    # State the interpretation plainly.
    if generator_matches_spec and math_is_finite(test_oracle_auc) and test_oracle_auc > 0.75:
        # Explain that the observed flag lags the strong true-window oracle.
        print(
            f"Interpretation: off-hours rows are outside the true home window at "
            f"the specified rate, and the true-window oracle is strong "
            f"(test AUC {test_oracle_text}). The weaker observed off_hours_flag "
            f"(test AUC {observed_text}) is therefore a feature-definition gap, "
            f"not a background-generator bug."
        )
    elif generator_matches_spec:
        # Report the matching share with a still-weak oracle.
        print(
            f"Interpretation: off-hours rows are outside the true home window at "
            f"the specified rate, but the true-window oracle remains weak "
            f"(test AUC {test_oracle_text}); the observed off_hours_flag "
            f"(test AUC {observed_text}) still needs explanation."
        )
    else:
        # Explain that the generator share is the likely cause.
        print(
            f"Interpretation: the outside share does not match the specified 80%, "
            f"so the weak observed off_hours_flag (test AUC {observed_text}) "
            f"points to a generator bug."
        )


# ---------------------------------------------------------
# A8 SINGLE-RULE TEST
# ---------------------------------------------------------

# Compute ROC-AUC from scores and binary labels using average tie ranks.
def roc_auc(scores, labels):
    # Convert scores to a flat float array.
    scores = np.asarray(scores, dtype=float)
    # Convert labels to a flat boolean array.
    labels = np.asarray(labels, dtype=bool)
    # Count positives.
    positive_count = int(labels.sum())
    # Derive the negative count.
    negative_count = int(labels.size - positive_count)
    # Return NaN when either class is missing.
    if positive_count == 0 or negative_count == 0:
        # A one-class AUC is undefined.
        return float("nan")
    # Sort scores ascending while keeping deterministic tie order.
    order = np.argsort(scores, kind="mergesort")
    # Read the sorted scores.
    sorted_scores = scores[order]
    # Find unique score groups and their first positions and counts.
    _, first_positions, counts = np.unique(
        sorted_scores,
        return_index=True,
        return_counts=True,
    )
    # Compute the average one-based rank for each tie group.
    average_ranks = first_positions + (counts + 1.0) / 2.0
    # Expand each group rank back to its rows.
    sorted_ranks = np.repeat(average_ranks, counts)
    # Allocate the ranks in the original row order.
    ranks = np.empty(scores.size, dtype=float)
    # Place the sorted ranks back into the original positions.
    ranks[order] = sorted_ranks
    # Compute the Mann-Whitney ROC-AUC formula.
    auc = (
        ranks[labels].sum() - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    # Return the scalar AUC.
    return float(auc)


# Compute a seeded bootstrap standard error for a test ROC-AUC.
def bootstrap_roc_auc_se(scores, labels, resamples, seed):
    # Convert scores to a flat float array.
    scores = np.asarray(scores, dtype=float)
    # Convert labels to a flat boolean array.
    labels = np.asarray(labels, dtype=bool)
    # Read the row count.
    row_count = int(scores.size)
    # Return NaN when there are no rows to resample.
    if row_count == 0:
        # A bootstrap standard error is undefined without rows.
        return float("nan")
    # Create a deterministic generator for this scenario.
    generator = np.random.default_rng(seed)
    # Start with no finite bootstrap values.
    values = []
    # Draw the requested number of bootstrap samples.
    for _ in range(resamples):
        # Sample row indices with replacement.
        indices = generator.integers(0, row_count, row_count)
        # Compute the resampled ROC-AUC.
        value = roc_auc(scores[indices], labels[indices])
        # Keep only finite resampled values.
        if math_is_finite(value):
            # Record the resampled AUC.
            values.append(value)
    # Return NaN when too few resamples had both classes.
    if len(values) < 2:
        # A standard error needs at least two finite resamples.
        return float("nan")
    # Return the sample standard deviation of the bootstrap AUCs.
    return float(np.std(values, ddof=1))


# Compute PR-AUC as step-wise average precision.
def pr_auc(scores, labels):
    # Convert scores to a flat float array.
    scores = np.asarray(scores, dtype=float)
    # Convert labels to a flat boolean array.
    labels = np.asarray(labels, dtype=bool)
    # Count positives.
    positive_count = int(labels.sum())
    # Return NaN when there are no positives.
    if positive_count == 0:
        # PR-AUC is undefined without positives.
        return float("nan")
    # Sort scores descending while keeping deterministic tie order.
    order = np.argsort(-scores, kind="mergesort")
    # Read the sorted scores.
    sorted_scores = scores[order]
    # Read the sorted labels.
    sorted_labels = labels[order]
    # Compute cumulative true positives.
    true_positives = np.cumsum(sorted_labels)
    # Compute cumulative predicted positives.
    predicted_positives = np.arange(1, sorted_labels.size + 1, dtype=float)
    # Compute precision at every rank.
    precision = true_positives / predicted_positives
    # Compute recall at every rank.
    recall = true_positives / positive_count
    # Find the last rank of every distinct score group.
    group_ends = np.r_[
        np.where(np.diff(sorted_scores) != 0)[0],
        sorted_labels.size - 1,
    ]
    # Read precision at the end of each score group.
    grouped_precision = precision[group_ends]
    # Read recall at the end of each score group.
    grouped_recall = recall[group_ends]
    # Integrate precision over recall steps.
    average_precision = float(
        np.sum(np.diff(np.r_[0.0, grouped_recall]) * grouped_precision)
    )
    # Return the scalar average precision.
    return average_precision


# Compute a numerically stable sigmoid.
def _sigmoid(values):
    # Clip logits so exp cannot overflow.
    clipped = np.clip(values, -50.0, 50.0)
    # Return the logistic function.
    return 1.0 / (1.0 + np.exp(-clipped))


# Fit the A8 logistic model with full-batch gradient descent.
def fit_logistic(features, labels):
    # Read the row count.
    row_count = features.shape[0]
    # Add an intercept column at position zero.
    design = np.column_stack([np.ones(row_count, dtype=float), features])
    # Start every coefficient at zero.
    weights = np.zeros(design.shape[1], dtype=float)
    # Run the specified number of full-batch updates.
    for _ in range(LOGISTIC_ITERATIONS):
        # Compute predicted probabilities.
        predictions = _sigmoid(design @ weights)
        # Compute the unpenalized gradient.
        gradient = design.T @ (predictions - labels) / row_count
        # Apply L2 penalty to non-intercept coefficients.
        gradient[1:] += (LOGISTIC_L2_PENALTY / row_count) * weights[1:]
        # Take one learning-rate step.
        weights -= LOGISTIC_LEARNING_RATE * gradient
    # Return the fitted coefficients.
    return weights


# Compute the A8 single-rule table and logistic comparison.
def compute_a8(dataset, features):
    # Read the feature matrix in fixed report order.
    feature_matrix = features.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    # Read the validation-window mask.
    validation_mask = dataset["window"].eq("validation").to_numpy()
    # Read the test-window mask.
    test_mask = dataset["window"].eq("test").to_numpy()
    # Read the ATO-positive mask.
    ato_mask = dataset["isATO"].eq(1).to_numpy()
    # Read the non-ATO negative mask.
    negative_mask = dataset["isATO"].eq(0).to_numpy()
    # Read the scenario labels.
    scenario_values = dataset["ato_scenario"].to_numpy()
    # Start with no scenario-feature rows.
    table = []
    # Start with no logistic comparison rows.
    logistic_rows = []
    # Compute every ATO scenario in fixed order.
    for scenario_index, scenario in enumerate(ATO_SCENARIO_LABELS):
        # Build the validation positive mask for this scenario.
        val_positive = validation_mask & ato_mask & (scenario_values == scenario)
        # Build the validation negative mask.
        val_negative = validation_mask & negative_mask
        # Build the test positive mask for this scenario.
        test_positive = test_mask & ato_mask & (scenario_values == scenario)
        # Build the test negative mask.
        test_negative = test_mask & negative_mask
        # Combine validation rows for this scenario comparison.
        val_rows = val_positive | val_negative
        # Combine test rows for this scenario comparison.
        test_rows = test_positive | test_negative
        # Read validation labels.
        val_labels = val_positive[val_rows]
        # Read test labels.
        test_labels = test_positive[test_rows]
        # Start with no best feature for the scenario.
        best_feature_name = None
        # Start with an undefined best single-feature AUC.
        best_single = float("nan")
        # Start with no best-feature test scores.
        best_test_scores = None
        # Compute every feature for this scenario.
        for feature_index, feature_name in enumerate(FEATURE_NAMES):
            # Read validation feature values for this comparison.
            val_values = feature_matrix[val_rows, feature_index]
            # Read test feature values for this comparison.
            test_values = feature_matrix[test_rows, feature_index]
            # Compute the validation AUC in the ascending direction.
            val_auc = roc_auc(val_values, val_labels)
            # Choose the ascending direction when it is at least as good.
            if math_is_finite(val_auc) and val_auc >= 0.5:
                # Record the chosen direction.
                direction = ">="
                # Record the selected validation AUC.
                selected_val_auc = val_auc
                # Score the test rows in the ascending direction.
                test_scores = test_values
                # Reuse the ascending test AUC.
                test_auc = roc_auc(test_scores, test_labels)
            else:
                # Record the descending direction.
                direction = "<="
                # Flip the validation AUC into the selected direction.
                selected_val_auc = 1.0 - val_auc if math_is_finite(val_auc) else float("nan")
                # Score the test rows in the descending direction.
                test_scores = -test_values
                # Compute the descending test AUC directly.
                test_auc = roc_auc(test_scores, test_labels)
            # Compute the test PR-AUC in the selected direction.
            test_pr = pr_auc(test_scores, test_labels)
            # Store this scenario-feature row.
            table.append({
                "scenario": scenario,
                "feature": feature_name,
                "direction": direction,
                "validation_roc_auc": selected_val_auc,
                "test_roc_auc": test_auc,
                "test_pr_auc": test_pr,
                "informational_below_0_90": bool(
                    math_is_finite(test_auc) and test_auc < A8_ROC_AUC_MAX
                ),
            })
            # Replace the best feature when this test AUC is finite and higher.
            if math_is_finite(test_auc) and (
                not math_is_finite(best_single) or test_auc > best_single
            ):
                # Record the best single-feature AUC.
                best_single = test_auc
                # Record the best feature name.
                best_feature_name = feature_name
                # Keep the selected-direction scores for the bootstrap.
                best_test_scores = test_scores
        # Compute the informational bootstrap standard error for the best feature.
        best_single_se = (
            bootstrap_roc_auc_se(
                best_test_scores,
                test_labels,
                A8B_BOOTSTRAP_RESAMPLES,
                A8B_BOOTSTRAP_SEED + scenario_index,
            )
            if best_test_scores is not None
            else float("nan")
        )
        # Fit a logistic model only when both classes exist in both windows.
        if (
            val_positive.any()
            and val_negative.any()
            and test_positive.any()
            and test_negative.any()
        ):
            # Read validation features.
            val_features = feature_matrix[val_rows]
            # Read test features.
            test_features = feature_matrix[test_rows]
            # Compute validation means for standardisation.
            means = val_features.mean(axis=0)
            # Compute validation standard deviations for standardisation.
            standard_deviations = val_features.std(axis=0)
            # Replace zero deviations with one.
            standard_deviations = np.where(
                standard_deviations == 0,
                1.0,
                standard_deviations,
            )
            # Standardise validation features with validation statistics only.
            val_standardised = (val_features - means) / standard_deviations
            # Standardise test features with the same validation statistics.
            test_standardised = (test_features - means) / standard_deviations
            # Fit the logistic model on the validation comparison.
            weights = fit_logistic(val_standardised, val_labels.astype(float))
            # Score the test rows with the fitted model.
            test_logits = (
                weights[0] + test_standardised @ weights[1:]
            )
            # Convert logits to probabilities.
            test_probabilities = _sigmoid(test_logits)
            # Compute the logistic test ROC-AUC.
            logistic_auc = roc_auc(test_probabilities, test_labels)
        else:
            # Mark the logistic AUC undefined for a one-class comparison.
            logistic_auc = float("nan")
        # Store the logistic comparison row.
        logistic_rows.append({
            "scenario": scenario,
            "best_single_feature": best_feature_name,
            "best_single_test_roc_auc": best_single,
            "best_single_test_roc_auc_se": best_single_se,
            "informational_best_single_above_0_60": bool(
                math_is_finite(best_single)
                and best_single > A8_ROC_AUC_MIN_SIGNAL
            ),
            "logistic_test_roc_auc": logistic_auc,
        })
    # Compute the maximum finite test AUC across all scenario-feature pairs.
    finite_pair_aucs = [
        row["test_roc_auc"]
        for row in table
        if math_is_finite(row["test_roc_auc"])
    ]
    # Compute the maximum finite test PR-AUC across all scenario-feature pairs.
    finite_pair_prs = [
        row["test_pr_auc"]
        for row in table
        if math_is_finite(row["test_pr_auc"])
    ]
    # Find the pair with the maximum test AUC for reporting.
    if finite_pair_aucs:
        # Find the maximum test AUC.
        maximum_pair_auc = max(finite_pair_aucs)
        # Find the row carrying the maximum.
        maximum_row = max(
            (row for row in table if math_is_finite(row["test_roc_auc"])),
            key=lambda row: row["test_roc_auc"],
        )
        # Build the maximum-pair label.
        maximum_label = f"{maximum_row['scenario']}/{maximum_row['feature']}"
    else:
        # Mark the maximum undefined.
        maximum_pair_auc = float("nan")
        # Mark the maximum label undefined.
        maximum_label = "none"
    # Find the pair with the maximum test PR-AUC for reporting.
    if finite_pair_prs:
        # Find the maximum test PR-AUC.
        maximum_pair_pr = max(finite_pair_prs)
        # Find the row carrying the maximum.
        maximum_pr_row = max(
            (row for row in table if math_is_finite(row["test_pr_auc"])),
            key=lambda row: row["test_pr_auc"],
        )
        # Build the maximum-PR-pair label.
        maximum_pr_label = f"{maximum_pr_row['scenario']}/{maximum_pr_row['feature']}"
    else:
        # Mark the maximum PR-AUC undefined.
        maximum_pair_pr = float("nan")
        # Mark the maximum-PR-pair label undefined.
        maximum_pr_label = "none"
    # Count pairs that still exceed the original informational AUC ceiling.
    above_original_auc = sum(
        auc >= A8_ROC_AUC_MAX for auc in finite_pair_aucs
    )
    # Require every scenario-feature pair to stay below both amended ceilings.
    a_pass = (
        len(finite_pair_aucs) == len(table)
        and len(finite_pair_prs) == len(table)
        and all(auc < A8_ROC_AUC_AMENDED_MAX for auc in finite_pair_aucs)
        and all(pr < A8_PR_AUC_MAX for pr in finite_pair_prs)
    )
    # Build a best-AUC map for the signal-floor check.
    best_by_scenario = {}
    # Visit scenarios in fixed order.
    for scenario in ATO_SCENARIO_LABELS:
        # Collect finite test AUCs for this scenario.
        values = [
            row["test_roc_auc"]
            for row in table
            if row["scenario"] == scenario and math_is_finite(row["test_roc_auc"])
        ]
        # Store the best value or NaN.
        best_by_scenario[scenario] = max(values) if values else float("nan")
    # Find scenarios below the original informational signal floor.
    old_weak_scenarios = [
        scenario
        for scenario, value in best_by_scenario.items()
        if not math_is_finite(value) or value <= A8_ROC_AUC_MIN_SIGNAL
    ]
    # Build a logistic map for the A8b and A8c checks.
    logistic_by_scenario = {
        row["scenario"]: row for row in logistic_rows
    }
    # Find scenarios below either amended A8b floor.
    weak_scenarios = [
        scenario
        for scenario in ATO_SCENARIO_LABELS
        if (
            not math_is_finite(best_by_scenario[scenario])
            or best_by_scenario[scenario] <= A8B_MIN_BEST_SINGLE_ROC_AUC
            or not math_is_finite(
                logistic_by_scenario[scenario]["logistic_test_roc_auc"]
            )
            or logistic_by_scenario[scenario]["logistic_test_roc_auc"]
            <= A8B_MIN_LOGISTIC_ROC_AUC
        )
    ]
    # Require every scenario to clear both amended floors.
    b_pass = len(weak_scenarios) == 0
    # Check the two scenarios named by A8(c).
    c_failures = []
    # Visit the two required comparison scenarios.
    for scenario in ("ato_mixed", "ato_low_and_slow"):
        # Read the logistic row.
        row = logistic_by_scenario[scenario]
        # Compare the logistic test AUC with the best single feature.
        if (
            not math_is_finite(row["logistic_test_roc_auc"])
            or not math_is_finite(row["best_single_test_roc_auc"])
            or row["logistic_test_roc_auc"] <= row["best_single_test_roc_auc"]
        ):
            # Record the failure.
            c_failures.append(scenario)
    # Require both logistic comparisons to beat the best single feature.
    c_pass = len(c_failures) == 0
    # Compute the minimum best single-feature AUC for reporting.
    min_best_single = (
        min(best_by_scenario.values())
        if all(math_is_finite(value) for value in best_by_scenario.values())
        else float("nan")
    )
    # Read every scenario's logistic AUC.
    logistic_values = [
        logistic_by_scenario[scenario]["logistic_test_roc_auc"]
        for scenario in ATO_SCENARIO_LABELS
    ]
    # Compute the minimum logistic AUC for reporting.
    min_logistic = (
        min(logistic_values)
        if all(math_is_finite(value) for value in logistic_values)
        else float("nan")
    )
    # Build the three A8 result rows.
    results = [
        _result(
            "A8a",
            "A8a amended single-rule ceiling",
            (
                f"max_ROC={maximum_pair_auc:.4f} ({maximum_label}); "
                f"max_PR={maximum_pair_pr:.4f} ({maximum_pr_label}); "
                f"above_0.90={above_original_auc}"
            )
            if math_is_finite(maximum_pair_auc) and math_is_finite(maximum_pair_pr)
            else (
                f"max_ROC={maximum_pair_auc:.4f}; "
                f"max_PR={maximum_pair_pr:.4f}; "
                f"above_0.90={above_original_auc}"
            ),
            f"ROC<{A8_ROC_AUC_AMENDED_MAX} and PR<{A8_PR_AUC_MAX}; info AUC<{A8_ROC_AUC_MAX}",
            a_pass,
        ),
        _result(
            "A8b",
            "A8b learnability per scenario",
            (
                f"min_best={min_best_single:.4f}; "
                f"min_logistic={min_logistic:.4f}; "
                f"weak={','.join(weak_scenarios) if weak_scenarios else 'none'}; "
                f"old_0.60_weak="
                f"{','.join(old_weak_scenarios) if old_weak_scenarios else 'none'}"
            )
            if math_is_finite(min_best_single) and math_is_finite(min_logistic)
            else (
                f"weak={','.join(weak_scenarios) if weak_scenarios else 'none'}; "
                f"old_0.60_weak="
                f"{','.join(old_weak_scenarios) if old_weak_scenarios else 'none'}"
            ),
            (
                f"best>{A8B_MIN_BEST_SINGLE_ROC_AUC} and "
                f"logistic>{A8B_MIN_LOGISTIC_ROC_AUC}; "
                f"info old>{A8_ROC_AUC_MIN_SIGNAL}"
            ),
            b_pass,
        ),
        _result(
            "A8c",
            "A8c logistic beats best single",
            (
                f"mixed={logistic_by_scenario['ato_mixed']['logistic_test_roc_auc']:.4f}"
                f"/{logistic_by_scenario['ato_mixed']['best_single_test_roc_auc']:.4f}; "
                f"low_slow={logistic_by_scenario['ato_low_and_slow']['logistic_test_roc_auc']:.4f}"
                f"/{logistic_by_scenario['ato_low_and_slow']['best_single_test_roc_auc']:.4f}"
            )
            if all(
                math_is_finite(logistic_by_scenario[scenario]["logistic_test_roc_auc"])
                and math_is_finite(logistic_by_scenario[scenario]["best_single_test_roc_auc"])
                for scenario in ("ato_mixed", "ato_low_and_slow")
            )
            else f"failing={','.join(c_failures) if c_failures else 'none'}",
            "logistic>best for mixed and low_slow",
            c_pass,
        ),
    ]
    # Return the A8 results, full table, and logistic table.
    return results, table, logistic_rows


# ---------------------------------------------------------
# EVALUATION AND REPORTING
# ---------------------------------------------------------

# Run every A1-A14 check and return the report tables.
def evaluate_dataset(
    dataset,
    profiles_path=None,
    include_windowed=False,
    seed=DEFAULT_SEED,
):
    # Build the observable features once for all rows.
    features = build_feature_frame(dataset)
    # Build the optional informational windowed features only when requested.
    windowed_features = build_windowed_features(dataset) if include_windowed else None
    # Start the acceptance rows with A1 through A7.
    results = [
        check_a1(dataset),
        check_a2(dataset),
        check_a3(dataset),
        check_a4(dataset),
        check_a5(dataset),
        check_a6(dataset),
        check_a7(dataset, seed),
    ]
    # Run the A8 single-rule test.
    a8_results, a8_table, logistic_rows = compute_a8(dataset, features)
    # Compute the optional informational windowed comparison for each seed.
    windowed_diagnostics = (
        compute_windowed_diagnostics(dataset, features, windowed_features)
        if include_windowed
        else []
    )
    # Append the A8 detail rows.
    results.extend(a8_results)
    # Append A9 through A11.
    results.extend([
        check_a9(dataset),
        check_a10(dataset),
        check_a11(dataset),
    ])
    # Append the A14 background-consistency rows.
    results.extend(check_a14(dataset, profiles_path))
    # Build the per-check summary used by A13.
    summary = {row["id"]: row["passed"] for row in results}
    # Aggregate the three A8 parts into one A8 result.
    summary["A8"] = summary["A8a"] and summary["A8b"] and summary["A8c"]
    # Aggregate the three A14 parts into one A14 result.
    summary["A14"] = summary["A14a"] and summary["A14b"] and summary["A14c"]
    # Return the report bundle.
    return {
        "results": results,
        "summary": summary,
        "a8_table": a8_table,
        "logistic_rows": logistic_rows,
        "windowed_diagnostics": windowed_diagnostics,
        "features": features,
    }


# Print a short dataset summary.
def print_summary(dataset, elapsed):
    # Count all rows.
    total_rows = len(dataset)
    # Count history rows.
    history_rows = int((dataset["window"] == "history").sum())
    # Count validation rows.
    validation_rows = int((dataset["window"] == "validation").sum())
    # Count test rows.
    test_rows = int((dataset["window"] == "test").sum())
    # Count ATO rows.
    ato_rows = int((dataset["isATO"] == 1).sum())
    # Count lookalike rows.
    lookalike_rows = int(
        dataset["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS).sum()
    )
    # Count compromised senders.
    compromised_accounts = int(
        dataset.loc[dataset["isATO"] == 1, "nameOrig"].nunique()
    )
    # Print the summary heading.
    print("Synthetic ATO diagnostics")
    # Print a separator.
    print("=" * 88)
    # Print the row counts.
    print(
        f"Rows: total={total_rows:,}; history={history_rows:,}; "
        f"validation={validation_rows:,}; test={test_rows:,}"
    )
    # Print the scenario counts.
    print(
        f"Rows: ATO={ato_rows:,}; lookalike={lookalike_rows:,}; "
        f"compromised_senders={compromised_accounts:,}"
    )
    # Print the measured runtime.
    print(f"Runtime so far: {elapsed:.2f}s")


# Print the compact acceptance table.
def print_acceptance_table(results):
    # Print the section heading.
    print("\nAcceptance table")
    # Print the table header.
    print(f"{'ID':<5} {'Check':<32} {'Measured':<54} {'Threshold':<40} {'Result':<6}")
    # Print a separator.
    print("-" * 142)
    # Print every check row in report order.
    for row in results:
        # Choose the result label.
        outcome = "PASS" if row["passed"] else "FAIL"
        # Print the formatted row.
        print(
            f"{row['id']:<5} {row['check']:<32} {row['measured']:<54} "
            f"{row['threshold']:<40} {outcome:<6}"
        )


# Print the full scenario x feature AUC table.
def print_a8_table(a8_table):
    # Print the section heading.
    print("\nScenario x feature AUC table")
    # Print the table header.
    print(
        f"{'Scenario':<34} {'Feature':<34} {'Dir':<3} "
        f"{'Val AUC':>9} {'Test AUC':>9} {'Test PR':>9} {'Info<0.90':>9}"
    )
    # Print a separator.
    print("-" * 116)
    # Print every scenario-feature row.
    for row in a8_table:
        # Format the validation AUC.
        val_auc = (
            f"{row['validation_roc_auc']:.4f}"
            if math_is_finite(row["validation_roc_auc"])
            else "nan"
        )
        # Format the test AUC.
        test_auc = (
            f"{row['test_roc_auc']:.4f}"
            if math_is_finite(row["test_roc_auc"])
            else "nan"
        )
        # Format the test PR-AUC.
        test_pr = (
            f"{row['test_pr_auc']:.4f}"
            if math_is_finite(row["test_pr_auc"])
            else "nan"
        )
        # Format the informational original-ceiling flag.
        info_flag = "yes" if row["informational_below_0_90"] else "no"
        # Print the formatted row.
        print(
            f"{row['scenario']:<34} {row['feature']:<34} {row['direction']:<3} "
            f"{val_auc:>9} {test_auc:>9} {test_pr:>9} {info_flag:>9}"
        )


# Print the per-scenario best-feature and logistic comparison table.
def print_logistic_table(logistic_rows):
    # Print the section heading.
    print("\nPer-scenario best single feature and logistic test AUC")
    # Print the table header.
    print(
        f"{'Scenario':<34} {'Best feature':<34} {'Test AUC':>10} "
        f"{'SE':>8} {'Logistic':>10} {'Info>0.60':>10}"
    )
    # Print a separator.
    print("-" * 112)
    # Print every per-scenario comparison row.
    for row in logistic_rows:
        # Read the best feature name or a clear placeholder.
        feature = row["best_single_feature"] or "none"
        # Format the best single-feature AUC.
        best = (
            f"{row['best_single_test_roc_auc']:.4f}"
            if math_is_finite(row["best_single_test_roc_auc"])
            else "nan"
        )
        # Format the bootstrap standard error.
        standard_error = (
            f"{row['best_single_test_roc_auc_se']:.4f}"
            if math_is_finite(row["best_single_test_roc_auc_se"])
            else "nan"
        )
        # Format the logistic AUC.
        logistic = (
            f"{row['logistic_test_roc_auc']:.4f}"
            if math_is_finite(row["logistic_test_roc_auc"])
            else "nan"
        )
        # Format the informational original 0.60 check.
        old_flag = "yes" if row["informational_best_single_above_0_60"] else "no"
        # Print the formatted row.
        print(
            f"{row['scenario']:<34} {feature:<34} {best:>10} "
            f"{standard_error:>8} {logistic:>10} {old_flag:>10}"
        )


# Print one informational windowed-feature comparison table.
def _print_windowed_table(title, seed_rows, scenarios):
    # Print the section title.
    print(f"\n{title}")
    # Print the table header.
    print(
        f"{'Seed':<14} | {'Scenario':<20} | {'Test pos':>8} | "
        f"{'7 AUC':>8} | {'7 SE':>8} | {'+4 AUC':>8} | {'+4 SE':>8} | {'Delta':>8}"
    )
    # Print the header separator.
    print("-" * 122)
    # Print every seed and requested scenario.
    for seed_row in seed_rows:
        # Read the seed's informational rows.
        diagnostics = seed_row.get("windowed_diagnostics", [])
        # Visit scenarios in fixed report order.
        for scenario in scenarios:
            # Find the matching row.
            result = next(
                (row for row in diagnostics if row["scenario"] == scenario),
                None,
            )
            # Skip a missing scenario.
            if result is None:
                # Move to the next scenario.
                continue
            # Format the base AUC.
            base_auc = f"{result['base_auc']:.4f}" if math_is_finite(result["base_auc"]) else "nan"
            # Format the base standard error.
            base_se = f"{result['base_se']:.4f}" if math_is_finite(result["base_se"]) else "nan"
            # Format the windowed AUC.
            windowed_auc = f"{result['windowed_auc']:.4f}" if math_is_finite(result["windowed_auc"]) else "nan"
            # Format the windowed standard error.
            windowed_se = f"{result['windowed_se']:.4f}" if math_is_finite(result["windowed_se"]) else "nan"
            # Format the delta.
            delta = f"{result['delta']:.4f}" if math_is_finite(result["delta"]) else "nan"
            # Print one table row.
            print(
                f"{seed_row['label']:<14} | {scenario:<20} | {result['test_positives']:>8} | "
                f"{base_auc:>8} | {base_se:>8} | {windowed_auc:>8} | {windowed_se:>8} | {delta:>8}"
            )


# Print the low-and-slow diagnostic and its two control scenarios.
def print_windowed_diagnostics(seed_rows):
    # Print the required three-row low-and-slow table.
    _print_windowed_table(
        "Informational ato_low_and_slow: 7-feature vs 7+4 windowed logistic (not an acceptance check; no threshold)",
        seed_rows,
        ("ato_low_and_slow",),
    )
    # Print the velocity and off-hours controls.
    _print_windowed_table(
        "Informational controls: 7-feature vs 7+4 windowed logistic",
        seed_rows,
        ("ato_velocity_burst", "ato_off_hours"),
    )


# Write the diagnostic CSV reports.
def save_reports(evaluation, output_dir):
    # Resolve the output directory.
    output_dir = Path(output_dir)
    # Create the directory only when reports are requested.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Build the acceptance-report frame.
    acceptance = pd.DataFrame([
        {
            "id": row["id"],
            "check": row["check"],
            "measured": row["measured"],
            "threshold": row["threshold"],
            "result": "PASS" if row["passed"] else "FAIL",
        }
        for row in evaluation["results"]
    ])
    # Resolve the acceptance report path.
    acceptance_path = output_dir / "acceptance_checks.csv"
    # Write the acceptance report.
    acceptance.to_csv(acceptance_path, index=False)
    # Print the saved path.
    print(f"Saved report: {acceptance_path}")
    # Build the A8 table frame.
    a8_frame = pd.DataFrame(evaluation["a8_table"])
    # Resolve the A8 report path.
    a8_path = output_dir / "scenario_feature_auc.csv"
    # Write the A8 report.
    a8_frame.to_csv(a8_path, index=False)
    # Print the saved path.
    print(f"Saved report: {a8_path}")
    # Build the logistic comparison frame.
    logistic_frame = pd.DataFrame(evaluation["logistic_rows"])
    # Resolve the logistic report path.
    logistic_path = output_dir / "logistic_comparison.csv"
    # Write the logistic report.
    logistic_frame.to_csv(logistic_path, index=False)
    # Print the saved path.
    print(f"Saved report: {logistic_path}")


# ---------------------------------------------------------
# A13 SEED STABILITY
# ---------------------------------------------------------

# Generate one seed into a temporary directory and evaluate it.
def _generate_and_evaluate_seed(seed, remaining_seconds, verbose, include_windowed):
    # Record the seed run start for budget accounting.
    seed_started = time.perf_counter()
    # Create a temporary directory that is removed after evaluation.
    with tempfile.TemporaryDirectory(prefix=f"trustflow-ato-seed-{seed}-") as temporary:
        # Resolve the temporary directory path.
        temp_dir = Path(temporary)
        # Build the step01 command.
        step01_command = [
            sys.executable,
            "-m",
            "src.data.synthetic_ato.step01_generate_normal_histories",
            "--output-dir",
            str(temp_dir),
            "--seed",
            str(seed),
        ]
        # Build the step02 command.
        step02_command = [
            sys.executable,
            "-m",
            "src.data.synthetic_ato.step02_generate_ato_scenarios",
            "--normal-input",
            str(temp_dir / "normal_account_histories.csv"),
            "--output-dir",
            str(temp_dir),
            "--seed",
            str(seed),
        ]
        # Run step01 under the remaining A13 budget.
        step01 = subprocess.run(
            step01_command,
            capture_output=True,
            text=True,
            timeout=max(1.0, remaining_seconds),
        )
        # Raise when step01 fails.
        if step01.returncode != 0:
            # Include the captured error text for a direct fix.
            raise RuntimeError(
                f"step01 failed for seed {seed}: {step01.stderr.strip()}"
            )
        # Show step01 output only in verbose mode.
        if verbose and step01.stdout.strip():
            # Print the captured generator output.
            print(step01.stdout.strip())
        # Recompute the remaining budget after step01.
        remaining_after_step01 = remaining_seconds - (
            time.perf_counter() - seed_started
        )
        # Stop before step02 when the A13 budget is already exhausted.
        if remaining_after_step01 <= 0:
            # Raise a timeout-style error for the caller.
            raise TimeoutError(f"A13 budget exhausted before seed {seed} step02")
        # Run step02 under the remaining A13 budget.
        step02 = subprocess.run(
            step02_command,
            capture_output=True,
            text=True,
            timeout=remaining_after_step01,
        )
        # Raise when step02 fails.
        if step02.returncode != 0:
            # Include the captured error text for a direct fix.
            raise RuntimeError(
                f"step02 failed for seed {seed}: {step02.stderr.strip()}"
            )
        # Show step02 output only in verbose mode.
        if verbose and step02.stdout.strip():
            # Print the captured generator output.
            print(step02.stdout.strip())
        # Load the generated combined dataset.
        dataset = load_dataset(temp_dir / "synthetic_ato_transactions.csv")
        # Evaluate the generated dataset with its generated profiles.
        return evaluate_dataset(
            dataset,
            temp_dir / CUSTOMER_PROFILES_FILE.name,
            include_windowed=include_windowed,
            seed=seed,
        )


# Print the A13 seed x check table.
def print_seed_table(seed_rows):
    # Define the checks shown in the seed table.
    checks = [
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "A7",
        "A8",
        "A9",
        "A10",
        "A11",
        "A14",
    ]
    # Print the section heading.
    print("\nA13 seed x check table")
    # Build the header with every check name.
    header = f"{'Seed':<14} {'Runtime(s)':>10} " + " ".join(
        f"{check:>4}" for check in checks
    )
    # Print the header.
    print(header)
    # Print a separator.
    print("-" * len(header))
    # Print every seed row.
    for row in seed_rows:
        # Format the runtime.
        runtime = f"{row['runtime']:.2f}"
        # Format every check result.
        cells = " ".join(
            f"{'PASS' if row['summary'].get(check) else 'FAIL':>4}"
            for check in checks
        )
        # Print the seed row.
        print(f"{row['label']:<14} {runtime:>10} {cells}")
    # Print a final note when the run timed out.
    if any(row.get("timeout") for row in seed_rows):
        # Report the timeout condition.
        print("A13 stopped because the runtime limit was exceeded.")


# Run the A13 seed-stability workflow.
def run_a13(options):
    # Record the total A13 start time.
    started = time.perf_counter()
    # Compute the hard deadline.
    deadline = started + A13_RUNTIME_LIMIT_SECONDS
    # Load the current combined dataset.
    dataset = load_dataset(options.input_path)
    # Record the current-input evaluation start.
    current_start = time.perf_counter()
    # Evaluate the current input as the 2026 baseline.
    current_evaluation = evaluate_dataset(
        dataset,
        options.input_path.parent / CUSTOMER_PROFILES_FILE.name,
        include_windowed=options.windowed,
    )
    # Record the current-input evaluation time.
    current_runtime = time.perf_counter() - current_start
    # Start the seed rows with the current input.
    seed_rows = [{
        "label": "2026 (input)",
        "runtime": current_runtime,
        "summary": current_evaluation["summary"],
        "logistic_rows": current_evaluation["logistic_rows"],
        "a8_table": current_evaluation["a8_table"],
        "windowed_diagnostics": current_evaluation["windowed_diagnostics"],
        "timeout": False,
    }]
    # Save current-input reports when requested.
    if options.save:
        # Write the current-input reports.
        save_reports(current_evaluation, options.output_dir)
    # Visit the non-baseline acceptance seeds in configured order.
    for seed in ACCEPTANCE_SEEDS:
        # Skip the already-evaluated default seed.
        if seed == 2026:
            # Move to the next seed.
            continue
        # Stop when the runtime limit has already been exceeded.
        if time.perf_counter() >= deadline:
            # Record a timeout row for this seed.
            seed_rows.append({
                "label": str(seed),
                "runtime": time.perf_counter() - started,
                "summary": {},
                "logistic_rows": [],
                "a8_table": [],
                "windowed_diagnostics": [],
                "timeout": True,
            })
            # Stop the seed loop.
            break
        # Compute the remaining budget.
        remaining = deadline - time.perf_counter()
        # Record the seed run start.
        seed_start = time.perf_counter()
        # Print a status line before the long run.
        print(f"Generating and evaluating seed {seed}...")
        # Run generation and evaluation under the remaining budget.
        try:
            # Generate and evaluate this seed.
            evaluation = _generate_and_evaluate_seed(
                seed,
                remaining,
                options.verbose,
                options.windowed,
            )
        except (subprocess.TimeoutExpired, RuntimeError, TimeoutError) as error:
            # Report the failure reason.
            print(f"Seed {seed} failed: {error}")
            # Record a failing timeout-style row.
            seed_rows.append({
                "label": str(seed),
                "runtime": time.perf_counter() - seed_start,
                "summary": {},
                "logistic_rows": [],
                "a8_table": [],
                "windowed_diagnostics": [],
                "timeout": True,
            })
            # Stop because the budget or generator failed.
            break
        # Record the seed runtime.
        seed_runtime = time.perf_counter() - seed_start
        # Append the seed summary.
        seed_rows.append({
            "label": str(seed),
            "runtime": seed_runtime,
            "summary": evaluation["summary"],
            "logistic_rows": evaluation["logistic_rows"],
            "a8_table": evaluation["a8_table"],
            "windowed_diagnostics": evaluation["windowed_diagnostics"],
            "timeout": False,
        })
        # Stop after the seed run when the overall limit is now exceeded.
        if time.perf_counter() > deadline:
            # Report the limit condition.
            print("A13 runtime limit exceeded after seed completion.")
            # Stop the seed loop.
            break
    # Print the seed x check table.
    print_seed_table(seed_rows)
    # Print the per-scenario table for every completed seed.
    for row in seed_rows:
        # Skip timeout rows without evaluation details.
        if row.get("logistic_rows"):
            # Label the seed before its per-scenario table.
            print(f"\nSeed {row['label']} per-scenario table")
            # Print the per-scenario best-feature and logistic table.
            print_logistic_table(row["logistic_rows"])
    # Print the informational windowed-feature tables only when requested.
    if options.windowed:
        # Print the 3-seed low-and-slow and control tables.
        print_windowed_diagnostics(seed_rows)
    # Print the full scenario x feature table for seed 2026 only.
    if seed_rows and seed_rows[0].get("a8_table"):
        # Label the full informational table.
        print("\nSeed 2026 full scenario x feature table (informational)")
        # Print the full scenario x feature test AUC and PR-AUC table.
        print_a8_table(seed_rows[0]["a8_table"])
    # Write the seed report when requested.
    if options.save:
        # Build the seed-table frame.
        seed_frame = pd.DataFrame([
            {
                "seed": row["label"],
                "runtime_seconds": row["runtime"],
                "timeout": row["timeout"],
                **{
                    check: bool(row["summary"].get(check))
                    for check in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A14")
                },
            }
            for row in seed_rows
        ])
        # Resolve the seed report path.
        seed_path = Path(options.output_dir) / "seed_stability.csv"
        # Create the output directory.
        Path(options.output_dir).mkdir(parents=True, exist_ok=True)
        # Write the seed report.
        seed_frame.to_csv(seed_path, index=False)
        # Print the saved path.
        print(f"Saved report: {seed_path}")
    # Compute the total A13 runtime.
    total_runtime = time.perf_counter() - started
    # Print the total runtime.
    print(f"A13 total runtime: {total_runtime:.2f}s")
    # Fail when any row timed out or any check failed.
    passed = (
        total_runtime <= A13_RUNTIME_LIMIT_SECONDS
        and all(not row["timeout"] for row in seed_rows)
        and all(all(row["summary"].get(check) for check in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A14")) for row in seed_rows)
    )
    # Return success only when A13 passes.
    return 0 if passed else 1


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

# Parse options and run diagnostics or A13.
def main(argv=None):
    # Parse the command-line options.
    options = parse_args(argv)
    # Run the A13 workflow when requested.
    if options.a13:
        # Return the A13 status.
        return run_a13(options)
    # Load the combined dataset.
    dataset = load_dataset(options.input_path)
    # Record the diagnostic start time.
    started = time.perf_counter()
    # Run every acceptance check with the profiles beside the input.
    evaluation = evaluate_dataset(
        dataset,
        options.input_path.parent / CUSTOMER_PROFILES_FILE.name,
        include_windowed=options.windowed,
    )
    # Measure the runtime.
    elapsed = time.perf_counter() - started
    # Print the short summary.
    print_summary(dataset, elapsed)
    # Print the compact acceptance table.
    print_acceptance_table(evaluation["results"])
    # Find the observed off-hours flag row for oracle comparison.
    off_hours_row = next(
        (
            row
            for row in evaluation["a8_table"]
            if row["scenario"] == "ato_off_hours"
            and row["feature"] == "off_hours_flag"
        ),
        None,
    )
    # Read the observed test AUC or use NaN when the row is absent.
    observed_off_hours_auc = (
        off_hours_row["test_roc_auc"] if off_hours_row else float("nan")
    )
    # Resolve the profiles beside the combined input.
    profiles_path = options.input_path.parent / CUSTOMER_PROFILES_FILE.name
    # Compute the explanation-only off-hours oracle.
    off_hours_oracle = compute_off_hours_oracle(dataset, profiles_path)
    # Print the oracle and its interpretation.
    print_off_hours_oracle(off_hours_oracle, observed_off_hours_auc)
    # Print the full A8 tables only when verbose was requested.
    if options.verbose:
        # Print the scenario x feature AUC table.
        print_a8_table(evaluation["a8_table"])
        # Print the logistic comparison table.
        print_logistic_table(evaluation["logistic_rows"])
    # Print the seed-2026 informational windowed comparison only when requested.
    if options.windowed:
        # Print the 2026 low-and-slow and control tables.
        print_windowed_diagnostics([{
            "label": "2026 (input)",
            "windowed_diagnostics": evaluation["windowed_diagnostics"],
        }])
    # Save the CSV reports only when requested.
    if options.save:
        # Write the acceptance and A8 reports.
        save_reports(evaluation, options.output_dir)
    # Print the final runtime.
    print(f"Runtime: {elapsed:.2f}s")
    # Return success only when every acceptance check passed.
    return 0 if all(evaluation["summary"].values()) else 1


# Run the CLI when this module is executed directly.
if __name__ == "__main__":
    # Exit with the diagnostic status.
    raise SystemExit(main())