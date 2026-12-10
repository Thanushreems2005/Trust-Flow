# Purpose: Independently recompute selected features with plain pandas and compare them with the engine tables.
# Inputs: --input transaction CSV, --model A or B, and the matching data/features/<model>/*.csv tables.
# Outputs: PASS/FAIL and mismatch counts for the recomputed Model A or Model B features.
# How to run: .venv\Scripts\python.exe tests\verify_features_independent.py --model B --input data/synthetic_ato/synthetic_ato_transactions.csv
# Used by: the F2/F3 independent recompute checks; it deliberately does not import anything from src.feature_engineering.

# Parse the optional input and model arguments.
import argparse

# Use numpy for exact equality with NaN-aware comparisons.
import numpy as np

# Use pandas for the independent groupby, expanding-median, and merge operations.
import pandas as pd

# Define the default Model B raw input path.
DEFAULT_MODEL_B_INPUT = "data/synthetic_ato/synthetic_ato_transactions.csv"

# Define the default Model A raw input path.
DEFAULT_MODEL_A_INPUT = "data/raw/PS_20174392719_1491204439457_log.csv"

# Define the default feature-table directories.
DEFAULT_FEATURE_DIRS = {
    "A": "data/features/model_a",
    "B": "data/features/model_b",
}

# Compare only the first 50,000 events for Model B, as in F2.
DEFAULT_SAMPLE_ROWS = {"A": 200000, "B": 50000}

# List the exact feature names compared per model.
FEATURES = {
    "A": (
        "sender_tx_count_24",
        "new_recipient_flag",
        "recipient_in_degree_24h",
        "recipient_in_degree_total",
    ),
    "B": (
        "sender_tx_count_24",
        "new_recipient_flag",
        "recipient_in_degree_24h",
        "amount_to_prior_median",
    ),
}


# Count the prior events for each group inside an inclusive step-window that excludes the current step.
def prior_step_window_count(frame, group_column, window_steps):
    # Sort by the documented event order before any per-group window calculation.
    ordered = frame.sort_values(["step", "event_sequence"]).reset_index(drop=True)
    # Prepare an output array in the ordered frame.
    counts = np.zeros(len(ordered), dtype=np.int64)
    # Walk every sender or recipient group.
    for _, group in ordered.groupby(group_column, sort=False):
        # Read the group's nondecreasing step values.
        steps = group["step"].to_numpy(dtype=np.int64)
        # Find the first row at or after the inclusive lower bound step-W.
        lower = np.searchsorted(steps, steps - window_steps, side="left")
        # Find the first row at or after the current step, which excludes the current step.
        upper = np.searchsorted(steps, steps, side="left")
        # Count rows in [step-W, step-1] for each event.
        counts[group.index.to_numpy()] = upper - lower
    # Return ordered counts with the ordered frame so the key column can be reused.
    return ordered, counts


# Compare one expected feature against one engine feature with NaN equal to NaN.
def compare_feature(name, expected, actual):
    # Convert both sides to float arrays for a single comparison rule.
    expected_values = np.asarray(expected, dtype=float)
    # Convert the engine values to floats too.
    actual_values = np.asarray(actual, dtype=float)
    # Treat matching NaNs as equal.
    both_nan = np.isnan(expected_values) & np.isnan(actual_values)
    # Compare finite values exactly.
    equal = (expected_values == actual_values) | both_nan
    # Count every mismatch.
    mismatch_count = int((~equal).sum())
    # Count the expected NaN rows for context.
    expected_nan_count = int(np.isnan(expected_values).sum())
    # Print the required PASS or FAIL line with mismatch counts.
    print(
        f"{name}: {'PASS' if mismatch_count == 0 else 'FAIL'} "
        f"mismatches={mismatch_count} compared={len(expected_values)} "
        f"expected_nan_rows={expected_nan_count}"
    )
    # Return the mismatch count for the process exit status.
    return mismatch_count


# Read and order the raw rows needed for the independent recompute.
def load_sample(input_path, model, sample_rows):
    # Model B supplies its own event_sequence and is read then ordered like the driver.
    if model == "B":
        # Read only the columns needed for the four independent features.
        raw = pd.read_csv(
            input_path,
            usecols=["step", "event_sequence", "nameOrig", "nameDest", "amount"],
        )
        # Sort the whole raw file by the documented event order.
        raw = raw.sort_values(["step", "event_sequence"]).reset_index(drop=True)
        # Keep the requested number of events for the independent recompute.
        return raw.head(sample_rows).copy()
    # Model A has no event_sequence; the 0-based raw row number is the event key.
    raw = pd.read_csv(
        input_path,
        usecols=["step", "type", "nameOrig", "nameDest", "amount"],
        nrows=sample_rows,
    )
    # Assign the 0-based event_sequence exactly as the driver does.
    raw.insert(1, "event_sequence", np.arange(len(raw), dtype=np.int64))
    # Sort by the documented event order before window calculations.
    return raw.sort_values(["step", "event_sequence"]).reset_index(drop=True)


# Recompute the requested features on the sample and return an ordered frame.
def recompute_features(sample, model):
    # Recompute sender_tx_count_24 with prior-step windows that exclude the current step.
    sender_ordered, sender_counts = prior_step_window_count(sample, "nameOrig", 24)
    # Store the recomputed sender window count on the ordered sample.
    sender_ordered["sender_tx_count_24_independent"] = sender_counts

    # Recompute recipient_in_degree_24h with the same prior-step window rule.
    recipient_ordered, recipient_counts = prior_step_window_count(sample, "nameDest", 24)
    # Store the recomputed recipient window count on the ordered sample.
    recipient_ordered["recipient_in_degree_24h_independent"] = recipient_counts

    # Build a fully ordered sample with both window features.
    ordered = sender_ordered.copy()
    # Align the recipient counts by the unique event key instead of row position.
    recipient_lookup = recipient_ordered.set_index("event_sequence")[
        "recipient_in_degree_24h_independent"
    ]
    # Map the recipient count onto the fully ordered sample.
    ordered["recipient_in_degree_24h_independent"] = ordered["event_sequence"].map(
        recipient_lookup
    )

    # Mark the first payment from a sender to a recipient in event order.
    ordered["new_recipient_flag_independent"] = (
        ~ordered.duplicated(["nameOrig", "nameDest"], keep="first")
    ).astype(int)

    # Count prior incoming events per recipient for the total in-degree.
    ordered["recipient_in_degree_total_independent"] = ordered.groupby(
        "nameDest", sort=False
    ).cumcount()

    # Model B also compares the amount-to-prior-median ratio.
    if model == "B":
        # Count prior sender events for the cold-start threshold.
        prior_sender_count = ordered.groupby("nameOrig", sort=False).cumcount()
        # Compute the sender's expanding prior median using a one-row shift.
        prior_median = ordered.groupby("nameOrig", sort=False)["amount"].transform(
            lambda series: series.shift().expanding().median()
        )
        # Divide the amount by the prior median.
        amount_ratio = ordered["amount"] / prior_median
        # Apply the cold-start and zero-median NaN rules from the spec.
        ordered["amount_to_prior_median_independent"] = amount_ratio.where(
            (prior_sender_count >= 5) & (prior_median != 0), np.nan
        )
    # Return the ordered independent frame.
    return ordered


# Run the independent recompute and return a nonzero exit code on any mismatch.
def main(argv=None):
    # Create the argument parser for the input, model, and optional overrides.
    parser = argparse.ArgumentParser(
        description="Compare engine feature tables with a plain-pandas recompute."
    )
    # Choose the model so the feature set and defaults are explicit.
    parser.add_argument(
        "--model",
        choices=["A", "B"],
        default="B",
        type=str.upper,
        help="A uses PaySim; B uses synthetic_ato (default B).",
    )
    # Allow an explicit input path; otherwise use the model default.
    parser.add_argument(
        "--input",
        default=None,
        help="Input transaction CSV path (defaults to the model raw file).",
    )
    # Allow an explicit feature directory; otherwise use the model default.
    parser.add_argument(
        "--feature-dir",
        default=None,
        help="Feature-table directory (defaults to data/features/model_<a|b>).",
    )
    # Allow an explicit sample size; otherwise use 200,000 for A and 50,000 for B.
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Number of leading events to recompute (default A=200000, B=50000).",
    )
    # Parse the options.
    args = parser.parse_args(argv)
    # Resolve the model-specific defaults.
    model = args.model
    # Resolve the raw input path.
    input_path = args.input or (
        DEFAULT_MODEL_A_INPUT if model == "A" else DEFAULT_MODEL_B_INPUT
    )
    # Resolve the feature-table directory.
    feature_dir = args.feature_dir or DEFAULT_FEATURE_DIRS[model]
    # Resolve the sample size.
    sample_rows = args.sample_rows or DEFAULT_SAMPLE_ROWS[model]

    # Read and order the sample.
    sample = load_sample(input_path, model, sample_rows)
    # Recompute the independent features on the sample.
    ordered = recompute_features(sample, model)

    # Read the engine tables that contain the compared features.
    m2 = pd.read_csv(f"{feature_dir}/m2_velocity.csv")
    # Read the behaviour layer for the new-recipient flag and ratio.
    m3 = pd.read_csv(f"{feature_dir}/m3_behaviour.csv")
    # Read the graph layer for recipient in-degree.
    m4 = pd.read_csv(f"{feature_dir}/m4_graph.csv")
    # Start the engine frame from the engine keys and their steps.
    engine = ordered[["event_sequence", "step"]].merge(
        m2, on="event_sequence", how="inner"
    )
    # Merge the behaviour features by the unique key.
    engine = engine.merge(m3, on="event_sequence", how="inner")
    # Merge the graph feature by the unique key.
    engine = engine.merge(m4, on="event_sequence", how="inner")
    # Sort the engine frame by the same event order.
    engine = engine.sort_values(["step", "event_sequence"]).reset_index(drop=True)
    # Index the independent values by the unique event key for exact alignment.
    independent = ordered.set_index("event_sequence")

    # Compare every required feature and collect the mismatch total.
    mismatches = 0
    # Compare each feature in the required order.
    for name in FEATURES[model]:
        # Map the independent recompute onto the engine keys.
        expected = engine["event_sequence"].map(
            independent[f"{name}_independent"]
        )
        # Use the engine table column for this feature.
        actual = engine[name]
        # Compare and print the result.
        mismatches += compare_feature(name, expected, actual)

    # Print the final overall status.
    print(f"OVERALL: {'PASS' if mismatches == 0 else 'FAIL'} total_mismatches={mismatches}")
    # Return success only when every feature matched.
    return 0 if mismatches == 0 else 1


# Run the comparison when this file is executed directly.
if __name__ == "__main__":
    # Raise SystemExit with the comparison status.
    raise SystemExit(main())
