# Purpose: Scan features for single-feature leakage against Model B's isATO or Model A's isFraud.
# Inputs: --model A or B, --input raw CSV, and data/features/<model>/*.csv plus labels joined only here.
# Outputs: A printed feature AUC table with >0.95 flags, plus the Model B scenario baseline table.
# How to run: .venv\Scripts\python.exe tests\scan_feature_leakage.py --model A --input data/raw/PS_20174392719_1491204439457_log.csv
# Used by: the F2/F3 leakage scans; labels are joined here only and are never written to a feature table.

# Parse the optional model and path arguments.
import argparse

# Use numpy for the rank-based ROC-AUC and NaN handling.
import numpy as np

# Use pandas for joining feature tables, labels, and scenario metadata.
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

# Define the layer names in merge order.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Define the leakage flag threshold from the F2/F3 briefs.
LEAKAGE_FLAG_THRESHOLD = 0.95

# Define the Model A train and validation step windows from the feature spec.
MODEL_A_TRAIN_STEPS = (1, 500)
MODEL_A_VALIDATION_STEPS = (501, 620)

# Define the seed-2026 per-scenario baseline values from docs/synthetic-ato-baseline.md.
BASELINE_AUC = {
    "ato_velocity_burst": ("sender_tx_count_this_step", 0.8457),
    "ato_amount_deviation": ("amount_to_prior_median", 0.8836),
    "ato_unfamiliar_recipient": ("new_recipient_flag", 0.9146),
}

# Define the allowed baseline tolerance from the F2 brief.
BASELINE_TOLERANCE = 0.02


# Compute ROC-AUC from scores and binary labels with average tie ranks.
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
    # Find unique score groups with their first positions and counts.
    _, first_positions, counts = np.unique(
        sorted_scores,
        return_index=True,
        return_counts=True,
    )
    # Compute the average one-based rank for each tie group.
    average_ranks = first_positions + (counts + 1.0) / 2.0
    # Expand each group rank back to its rows.
    sorted_ranks = np.repeat(average_ranks, counts)
    # Allocate ranks in the original row order.
    ranks = np.empty(scores.size, dtype=float)
    # Place the sorted ranks back into the original positions.
    ranks[order] = sorted_ranks
    # Compute the Mann-Whitney ROC-AUC formula.
    auc = (
        ranks[labels].sum() - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    # Return the scalar AUC.
    return float(auc)


# Return the two directions of a raw AUC as a best-direction value.
def best_direction_auc(auc):
    # Return NaN unchanged when the AUC is undefined.
    if not np.isfinite(auc):
        # Signal an undefined result.
        return float("nan")
    # Choose the better of the original and reversed directions.
    return float(max(auc, 1.0 - auc))


# Format a value for the printed tables.
def fmt(value):
    # Show NaN for missing or non-finite values.
    if value is None or not np.isfinite(value):
        # Use a visible placeholder.
        return "NaN"
    # Show four decimal places otherwise.
    return f"{value:.4f}"


# Read and merge all Model B feature layers and the raw labels by event_sequence.
def load_joined_model_b(input_path, feature_dir):
    # Read the manifest to get the feature column order.
    manifest = pd.read_csv(f"{feature_dir}/manifest.csv")
    # Start the feature frame from the first layer.
    features = pd.read_csv(f"{feature_dir}/{LAYER_NAMES[0]}.csv")
    # Merge every later layer on the unique event key.
    for layer in LAYER_NAMES[1:]:
        # Read the next layer table.
        layer_frame = pd.read_csv(f"{feature_dir}/{layer}.csv")
        # Merge the layer features by event_sequence.
        features = features.merge(layer_frame, on="event_sequence", how="inner")
    # Read the label and scenario columns from the raw file.
    labels = pd.read_csv(
        input_path,
        usecols=["event_sequence", "isATO", "ato_scenario", "window"],
    )
    # Join labels to features only here in the leak scan.
    joined = features.merge(labels, on="event_sequence", how="inner")
    # Return the joined frame and the manifest feature order.
    return joined, list(manifest["column"])


# Compute the Model B leakage table over validation and test rows.
def leakage_rows_model_b(joined, feature_columns):
    # Prepare the result rows.
    rows = []
    # Compute one row per feature.
    for column in feature_columns:
        # Read the validation subset.
        validation = joined[joined["window"] == "validation"]
        # Read the test subset.
        test = joined[joined["window"] == "test"]
        # Drop validation rows with a missing feature value.
        validation_valid = validation[validation[column].notna()]
        # Drop test rows with a missing feature value.
        test_valid = test[test[column].notna()]
        # Count the dropped validation rows.
        validation_dropped = len(validation) - len(validation_valid)
        # Count the dropped test rows.
        test_dropped = len(test) - len(test_valid)
        # Compute the best-direction validation AUC.
        validation_auc = best_direction_auc(
            roc_auc(validation_valid[column], validation_valid["isATO"])
        )
        # Compute the best-direction test AUC.
        test_auc = best_direction_auc(
            roc_auc(test_valid[column], test_valid["isATO"])
        )
        # Flag the feature when either window exceeds the threshold.
        flagged = (
            (np.isfinite(validation_auc) and validation_auc > LEAKAGE_FLAG_THRESHOLD)
            or (np.isfinite(test_auc) and test_auc > LEAKAGE_FLAG_THRESHOLD)
        )
        # Store the printed row values.
        rows.append(
            (
                column,
                validation_auc,
                validation_dropped,
                test_auc,
                test_dropped,
                "FLAG" if flagged else "ok",
            )
        )
    # Return the full leakage table.
    return rows


# Compute one Model B scenario-feature test AUC using validation for direction and test for scoring.
def scenario_auc(joined, scenario, feature):
    # Build the validation scenario positive mask.
    validation_positive = (
        (joined["window"] == "validation")
        & (joined["isATO"] == 1)
        & (joined["ato_scenario"] == scenario)
    )
    # Build the validation negative mask from all non-ATO validation rows.
    validation_negative = (joined["window"] == "validation") & (joined["isATO"] == 0)
    # Keep validation positives and negatives for direction selection.
    validation_mask = validation_positive | validation_negative
    # Drop validation rows with a missing feature value.
    validation_values = joined.loc[validation_mask, feature]
    # Build the validation labels in the same row order.
    validation_labels = validation_positive[validation_mask]
    # Keep only non-NaN validation rows.
    validation_keep = validation_values.notna()
    # Compute the ascending validation AUC.
    validation_auc = roc_auc(
        validation_values[validation_keep],
        validation_labels[validation_keep],
    )
    # Choose the ascending direction unless the validation AUC is below 0.5.
    ascending = np.isfinite(validation_auc) and validation_auc >= 0.5
    # Build the test scenario positive mask.
    test_positive = (
        (joined["window"] == "test")
        & (joined["isATO"] == 1)
        & (joined["ato_scenario"] == scenario)
    )
    # Build the test negative mask from all non-ATO test rows.
    test_negative = (joined["window"] == "test") & (joined["isATO"] == 0)
    # Keep test positives and negatives for scoring.
    test_mask = test_positive | test_negative
    # Read test feature values.
    test_values = joined.loc[test_mask, feature]
    # Build test labels in the same row order.
    test_labels = test_positive[test_mask]
    # Keep only non-NaN test rows.
    test_keep = test_values.notna()
    # Count dropped test rows.
    dropped = int((~test_keep).sum())
    # Reverse the test values when the selected direction is descending.
    selected_values = test_values[test_keep] if ascending else -test_values[test_keep]
    # Compute the test AUC in the selected direction.
    test_auc = roc_auc(selected_values, test_labels[test_keep])
    # Return the measured test AUC, selected direction, and dropped count.
    return test_auc, (">=" if ascending else "<="), dropped


# Compute the Model A per-feature train and validation leakage table.
def leakage_rows_model_a(input_path, feature_dir):
    # Read only the label and step columns from the raw file.
    labels = pd.read_csv(input_path, usecols=["step", "isFraud"])
    # Read the raw steps as a compact integer array indexed by event_sequence.
    raw_steps = labels["step"].to_numpy(dtype=np.int32)
    # Read the raw labels as a compact integer array indexed by event_sequence.
    raw_fraud = labels["isFraud"].to_numpy(dtype=np.int8)
    # Read the manifest to preserve the declared feature order.
    manifest = pd.read_csv(f"{feature_dir}/manifest.csv")
    # Prepare the result rows.
    rows = []
    # Walk every feature layer.
    for layer in LAYER_NAMES:
        # Read this layer's key and feature columns.
        frame = pd.read_csv(f"{feature_dir}/{layer}.csv")
        # Map each emitted row to its raw step through the event key.
        row_steps = raw_steps[frame["event_sequence"].to_numpy()]
        # Build the Model A train-window mask.
        train_mask = (row_steps >= MODEL_A_TRAIN_STEPS[0]) & (
            row_steps <= MODEL_A_TRAIN_STEPS[1]
        )
        # Build the Model A validation-window mask.
        validation_mask = (row_steps >= MODEL_A_VALIDATION_STEPS[0]) & (
            row_steps <= MODEL_A_VALIDATION_STEPS[1]
        )
        # Map each emitted row to its raw fraud label through the event key.
        row_fraud = raw_fraud[frame["event_sequence"].to_numpy()]
        # Read the train labels once for this layer.
        train_labels = row_fraud[train_mask]
        # Read the validation labels once for this layer.
        validation_labels = row_fraud[validation_mask]
        # Walk the manifest features that belong to this layer.
        for column in manifest.loc[manifest["layer"] == layer, "column"]:
            # Read this feature as floats.
            values = frame[column].to_numpy(dtype=float)
            # Read the train values.
            train_values = values[train_mask]
            # Keep only defined train values.
            train_keep = ~np.isnan(train_values)
            # Read the validation values.
            validation_values = values[validation_mask]
            # Keep only defined validation values.
            validation_keep = ~np.isnan(validation_values)
            # Count the train rows dropped for this feature.
            train_dropped = int((~train_keep).sum())
            # Count the validation rows dropped for this feature.
            validation_dropped = int((~validation_keep).sum())
            # Compute the best-direction train AUC.
            train_auc = best_direction_auc(
                roc_auc(train_values[train_keep], train_labels[train_keep])
            )
            # Compute the best-direction validation AUC.
            validation_auc = best_direction_auc(
                roc_auc(
                    validation_values[validation_keep],
                    validation_labels[validation_keep],
                )
            )
            # Flag the feature when either window exceeds the threshold.
            flagged = (
                (np.isfinite(train_auc) and train_auc > LEAKAGE_FLAG_THRESHOLD)
                or (
                    np.isfinite(validation_auc)
                    and validation_auc > LEAKAGE_FLAG_THRESHOLD
                )
            )
            # Store the printed row values.
            rows.append(
                (
                    column,
                    train_auc,
                    train_dropped,
                    validation_auc,
                    validation_dropped,
                    "FLAG" if flagged else "ok",
                )
            )
    # Return the full Model A leakage table.
    return rows


# Print the Model A leakage table and its top ten features by AUC.
def print_model_a_report(input_path, feature_dir):
    # Compute every feature's train and validation leakage row.
    rows = leakage_rows_model_a(input_path, feature_dir)
    # Print the Model A table title.
    print(
        "Model A feature leakage scan (best-direction ROC-AUC, "
        "TRANSFER+CASH_OUT emitted rows, NaN rows dropped)"
    )
    # Print the table header.
    print(
        f"{'feature':<38} | {'train_auc':>9} | {'train_drop':>10} | "
        f"{'val_auc':>8} | {'val_drop':>8} | status"
    )
    # Print the header separator.
    print("-" * 102)
    # Print every feature row.
    for column, train_auc, train_dropped, validation_auc, validation_dropped, status in rows:
        # Print one aligned feature row.
        print(
            f"{column:<38} | {fmt(train_auc):>9} | {train_dropped:>10} | "
            f"{fmt(validation_auc):>8} | {validation_dropped:>8} | {status}"
        )
    # Count flagged features.
    flagged_count = sum(1 for row in rows if row[-1] == "FLAG")
    # Print the flagged count.
    print(f"Flagged features above {LEAKAGE_FLAG_THRESHOLD:.2f}: {flagged_count}")

    # Rank features by the larger of the two finite window AUCs.
    def rank_key(row):
        # Read the two AUCs.
        train_auc, validation_auc = row[1], row[3]
        # Ignore undefined AUCs when ranking.
        finite = [value for value in (train_auc, validation_auc) if np.isfinite(value)]
        # Use negative infinity for an all-NaN feature.
        return max(finite) if finite else float("-inf")

    # Sort a copy by descending AUC.
    top_rows = sorted(rows, key=rank_key, reverse=True)[:10]
    # Print a blank line before the top-ten table.
    print("")
    # Print the top-ten title.
    print("Top 10 Model A features by max(train_auc, validation_auc)")
    # Print the top-ten header.
    print(f"{'rank':>4} | {'feature':<38} | {'train_auc':>9} | {'val_auc':>8}")
    # Print the header separator.
    print("-" * 70)
    # Print each top feature.
    for rank, row in enumerate(top_rows, start=1):
        # Print one ranked row.
        print(
            f"{rank:>4} | {row[0]:<38} | {fmt(row[1]):>9} | {fmt(row[3]):>8}"
        )


# Print the Model B leakage table and scenario baseline comparison.
def print_model_b_report(input_path, feature_dir):
    # Load the joined feature and label frame.
    joined, feature_columns = load_joined_model_b(input_path, feature_dir)
    # Compute every feature's leakage row.
    rows = leakage_rows_model_b(joined, feature_columns)
    # Print the leakage table title.
    print("Feature leakage scan (best-direction ROC-AUC, NaN rows dropped)")
    # Print the table header.
    print(
        f"{'feature':<38} | {'val_auc':>8} | {'val_drop':>8} | "
        f"{'test_auc':>8} | {'test_drop':>9} | status"
    )
    # Print the header separator.
    print("-" * 96)
    # Print every feature row.
    for column, validation_auc, validation_dropped, test_auc, test_dropped, status in rows:
        # Print one aligned feature row.
        print(
            f"{column:<38} | {fmt(validation_auc):>8} | {validation_dropped:>8} | "
            f"{fmt(test_auc):>8} | {test_dropped:>9} | {status}"
        )
    # Count flagged features.
    flagged_count = sum(1 for row in rows if row[-1] == "FLAG")
    # Print the flagged count.
    print(f"Flagged features above {LEAKAGE_FLAG_THRESHOLD:.2f}: {flagged_count}")

    # Print a blank line before the baseline comparison.
    print("")
    # Print the baseline comparison title.
    print("Per-scenario best-feature test AUC versus seed-2026 baseline")
    # Print the comparison header.
    print(
        f"{'scenario':<30} | {'feature':<28} | {'measured':>9} | "
        f"{'baseline':>9} | {'diff':>8} | {'direction':>9} | {'dropped':>7} | status"
    )
    # Print the header separator.
    print("-" * 132)
    # Compute every scenario baseline comparison.
    for scenario, (feature, baseline) in BASELINE_AUC.items():
        # Compute the scenario test AUC with validation-selected direction.
        measured, direction, dropped = scenario_auc(joined, scenario, feature)
        # Compute the signed difference from the baseline.
        difference = measured - baseline if np.isfinite(measured) else float("nan")
        # Check the absolute difference against the tolerance.
        within_tolerance = (
            np.isfinite(difference) and abs(difference) <= BASELINE_TOLERANCE
        )
        # Print one comparison row.
        print(
            f"{scenario:<30} | {feature:<28} | {fmt(measured):>9} | "
            f"{baseline:>9.4f} | {fmt(difference):>8} | {direction:>9} | "
            f"{dropped:>7} | {'PASS' if within_tolerance else 'FAIL'}"
        )


# Run the leakage scan for the selected model.
def main(argv=None):
    # Create the argument parser for the model and paths.
    parser = argparse.ArgumentParser(
        description="Scan feature tables for single-feature target leakage."
    )
    # Choose the model so the label and window rules are explicit.
    parser.add_argument(
        "--model",
        choices=["A", "B"],
        default="B",
        type=str.upper,
        help="A uses PaySim isFraud; B uses synthetic_ato isATO (default B).",
    )
    # Allow an explicit raw input path; otherwise use the model default.
    parser.add_argument(
        "--input",
        default=None,
        help="Raw transaction CSV path (defaults to the model raw file).",
    )
    # Allow an explicit feature directory; otherwise use the model default.
    parser.add_argument(
        "--feature-dir",
        default=None,
        help="Feature-table directory (defaults to data/features/model_<a|b>).",
    )
    # Parse the options.
    args = parser.parse_args(argv)
    # Resolve the model.
    model = args.model
    # Resolve the raw input path.
    input_path = args.input or (
        DEFAULT_MODEL_A_INPUT if model == "A" else DEFAULT_MODEL_B_INPUT
    )
    # Resolve the feature-table directory.
    feature_dir = args.feature_dir or DEFAULT_FEATURE_DIRS[model]
    # Run the matching report.
    if model == "A":
        # Print the Model A train/validation leakage report.
        print_model_a_report(input_path, feature_dir)
    else:
        # Print the original Model B leakage and scenario report.
        print_model_b_report(input_path, feature_dir)


# Run the scan when this file is executed directly.
if __name__ == "__main__":
    # Start the leakage scan.
    main()
