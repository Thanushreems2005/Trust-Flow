# Purpose: Produce the F2/F3 feature sanity report for a model without writing labels into features.
# Inputs: --model A or B, --input raw CSV, and data/features/<model>/*.csv plus labels read only for this report.
# Outputs: A printed report and an optional text file with counts, NaN rates, ranges, and Model A fraud rates.
# How to run: .venv\Scripts\python.exe tests\report_feature_sanity.py --model A --input data/raw/PS_20174392719_1491204439457_log.csv
# Used by: the F3 sanity report; labels are joined here only and are never written to a feature table.

# Parse the model and path options.
import argparse

# Use numpy for exact inf and NaN checks.
import numpy as np

# Use pandas for reading, joining, and grouped statistics.
import pandas as pd

# Define the default raw input paths.
DEFAULT_INPUTS = {
    "A": "data/raw/PS_20174392719_1491204439457_log.csv",
    "B": "data/synthetic_ato/synthetic_ato_transactions.csv",
}

# Define the default feature-table directories.
DEFAULT_FEATURE_DIRS = {
    "A": "data/features/model_a",
    "B": "data/features/model_b",
}

# Define the layer names in merge order.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Define the Model A step windows from the feature spec.
MODEL_A_WINDOWS = (
    ("train", 1, 500),
    ("validation", 501, 620),
    ("test", 621, 743),
)

# Define the window display order for Model B.
MODEL_B_WINDOWS = ("history", "validation", "test")


# Format a nullable float for the table.
def fmt(value):
    # Show NaN for missing values.
    if value is None or not np.isfinite(value):
        # Use a visible placeholder.
        return "NaN"
    # Show six decimal places for rates.
    return f"{value:.6f}"


# Read every layer, verify the keys, and merge the features.
def load_features(feature_dir):
    # Read the manifest to get the feature column order.
    manifest = pd.read_csv(f"{feature_dir}/manifest.csv")
    # Start with the first layer.
    features = pd.read_csv(f"{feature_dir}/{LAYER_NAMES[0]}.csv")
    # Prepare per-layer diagnostics.
    layer_rows = []
    # Record the first layer's rows and key uniqueness.
    layer_rows.append(
        (
            LAYER_NAMES[0],
            len(features),
            bool(features["event_sequence"].is_unique),
        )
    )
    # Merge every later layer by the unique key.
    for layer in LAYER_NAMES[1:]:
        # Read the next layer.
        layer_frame = pd.read_csv(f"{feature_dir}/{layer}.csv")
        # Record its rows and key uniqueness.
        layer_rows.append(
            (
                layer,
                len(layer_frame),
                bool(layer_frame["event_sequence"].is_unique),
            )
        )
        # Merge the layer features by the key.
        features = features.merge(layer_frame, on="event_sequence", how="inner")
    # Check that every later layer has the same key sequence as the first.
    key_identical = {}
    # Re-read the first-layer key once.
    first_keys = pd.read_csv(
        f"{feature_dir}/{LAYER_NAMES[0]}.csv", usecols=["event_sequence"]
    )["event_sequence"].to_numpy()
    # Compare each later layer's key order.
    for layer in LAYER_NAMES[1:]:
        # Read the layer key only.
        layer_keys = pd.read_csv(
            f"{feature_dir}/{layer}.csv", usecols=["event_sequence"]
        )["event_sequence"].to_numpy()
        # Record whether the key order matches the first layer.
        key_identical[layer] = bool(np.array_equal(first_keys, layer_keys))
    # Return the merged features, manifest order, layer diagnostics, and key checks.
    return features, list(manifest["column"]), layer_rows, key_identical


# Read only the labels and window rule needed for the report.
def load_labels(input_path, model):
    # Model B already stores event_sequence and its window name.
    if model == "B":
        # Read only the columns needed for the report.
        labels = pd.read_csv(
            input_path, usecols=["event_sequence", "isATO", "window"]
        )
        # Rename the target for the shared report code.
        labels = labels.rename(columns={"isATO": "label"})
        # Return the joined label frame.
        return labels[["event_sequence", "label", "window"]]
    # Model A has no event_sequence, so the 0-based row number is the key.
    raw = pd.read_csv(input_path, usecols=["step", "isFraud"])
    # Build the event key exactly as the driver does.
    raw.insert(0, "event_sequence", np.arange(len(raw), dtype=np.int64))
    # Rename the target for the shared report code.
    raw = raw.rename(columns={"isFraud": "label"})
    # Start with an undefined window column.
    raw["window"] = None
    # Assign the three Model A step windows.
    for name, lower, upper in MODEL_A_WINDOWS:
        # Mark every row inside this step range.
        raw.loc[(raw["step"] >= lower) & (raw["step"] <= upper), "window"] = name
    # Keep only rows that fall inside a modelled window.
    raw = raw[raw["window"].notna()].copy()
    # Return the trimmed label frame.
    return raw[["event_sequence", "label", "window"]]


# Build the complete sanity report as a list of lines.
def build_report(model, input_path, feature_dir):
    # Load and validate the feature layers.
    features, feature_columns, layer_rows, key_identical = load_features(
        feature_dir
    )
    # Load labels only for this report.
    labels = load_labels(input_path, model)
    # Join labels to emitted feature rows by event_sequence.
    joined = features.merge(labels, on="event_sequence", how="inner")
    # Start the report lines.
    lines = []
    # Print the report title.
    lines.append(f"# Model {model} feature sanity report")
    # Print a blank line.
    lines.append("")
    # Print the label-join coverage for context.
    lines.append(f"Feature rows: {len(features):,}")
    # Print the joined row count.
    lines.append(f"Joined label rows: {len(joined):,}")
    # Print the layer diagnostics.
    for layer, rows, unique in layer_rows:
        # Print one layer summary line.
        lines.append(
            f"{layer}: rows={rows:,} event_sequence_unique={unique}"
        )
    # Print the cross-layer key identity checks.
    for layer in LAYER_NAMES[1:]:
        # Print one key comparison.
        lines.append(
            f"{layer}: event_sequence_identical_to_m1={key_identical[layer]}"
        )
    # Print a blank line before the window summaries.
    lines.append("")

    # Determine the window order for this model.
    if model == "A":
        # Use the Model A train/validation/test order.
        window_order = [name for name, _, _ in MODEL_A_WINDOWS]
    else:
        # Use the Model B history/validation/test order.
        window_order = list(MODEL_B_WINDOWS)
    # Print the has_history share by window.
    lines.append("## has_history share by window")
    # Walk the windows in display order.
    for window in window_order:
        # Select this window's rows.
        window_rows = joined[joined["window"] == window]
        # Compute the share with history.
        share = (
            float(window_rows["has_history"].mean())
            if len(window_rows)
            else float("nan")
        )
        # Print the window share.
        lines.append(f"{window}: {fmt(share)}")
    # Print a blank line.
    lines.append("")

    # Print the NaN rate per feature per window.
    lines.append("## NaN rate per feature per window")
    # Build the header with one column per window.
    header = f"{'feature':<38} | " + " | ".join(
        f"{window:>10}" for window in window_order
    )
    # Print the header.
    lines.append(header)
    # Print the separator.
    lines.append("-" * len(header))
    # Walk every feature in manifest order.
    for column in feature_columns:
        # Start the row with the feature name.
        parts = [f"{column:<38}"]
        # Compute the NaN rate for each window.
        for window in window_order:
            # Select this window's rows.
            window_rows = joined[joined["window"] == window]
            # Compute the NaN rate, or NaN when the window is empty.
            rate = (
                float(window_rows[column].isna().mean())
                if len(window_rows)
                else float("nan")
            )
            # Add the formatted rate.
            parts.append(f"{fmt(rate):>10}")
        # Print the completed row.
        lines.append(" | ".join(parts))
    # Print a blank line.
    lines.append("")

    # Print overall min, median, and max per feature.
    lines.append("## Overall min, median, max per feature")
    # Print the header.
    header = f"{'feature':<38} | {'min':>18} | {'median':>18} | {'max':>18}"
    # Print the header.
    lines.append(header)
    # Print the separator.
    lines.append("-" * len(header))
    # Walk every feature in manifest order.
    for column in feature_columns:
        # Read the numeric values once.
        values = features[column]
        # Compute the minimum, median, and maximum.
        lines.append(
            f"{column:<38} | {values.min():>18.6g} | "
            f"{values.median():>18.6g} | {values.max():>18.6g}"
        )
    # Print a blank line.
    lines.append("")

    # Count non-finite values that are not NaN (that is, infinities).
    lines.append("## Infinite values")
    # Collect features with any infinite value.
    infinite_features = []
    # Walk every feature.
    for column in feature_columns:
        # Read numeric values as floats.
        values = features[column].to_numpy(dtype=float)
        # Count positive and negative infinities.
        infinite_count = int(np.isinf(values).sum())
        # Keep features that contain an infinity.
        if infinite_count:
            # Record the feature and its infinite count.
            infinite_features.append((column, infinite_count))
    # Print none when no feature has an infinity.
    if not infinite_features:
        # Match the F2 report wording.
        lines.append("none")
    else:
        # Print each feature with infinities.
        for column, count in infinite_features:
            # Print one feature count.
            lines.append(f"{column}: {count:,}")
    # Print a blank line.
    lines.append("")

    # Add the Model A has_history and fraud-rate diagnostics.
    if model == "A":
        # Print the Model A extra section title.
        lines.append("## Model A emitted-row has_history and fraud rate")
        # Count all emitted rows in the joined label frame.
        total_rows = len(joined)
        # Count emitted rows with history.
        with_history = joined[joined["has_history"] == 1]
        # Count emitted rows without history.
        without_history = joined[joined["has_history"] == 0]
        # Compute the has_history share among emitted rows.
        history_share = float(len(with_history) / total_rows) if total_rows else float("nan")
        # Compute the fraud rate when has_history is one.
        fraud_with = (
            float(with_history["label"].mean())
            if len(with_history)
            else float("nan")
        )
        # Compute the fraud rate when has_history is zero.
        fraud_without = (
            float(without_history["label"].mean())
            if len(without_history)
            else float("nan")
        )
        # Print the share.
        lines.append(
            f"emitted_rows_with_has_history_1: {len(with_history):,}"
            f"/{total_rows:,} = {fmt(history_share)}"
        )
        # Print the fraud rate for rows with history.
        lines.append(
            f"fraud_rate_has_history_1: {fmt(fraud_with)} "
            f"(rows={len(with_history):,})"
        )
        # Print the fraud rate for rows without history.
        lines.append(
            f"fraud_rate_has_history_0: {fmt(fraud_without)} "
            f"(rows={len(without_history):,})"
        )
        # End the report with a newline marker.
        lines.append("")
    # Return the report lines.
    return lines


# Run the report and optionally write it to a text file.
def main(argv=None):
    # Create the argument parser.
    parser = argparse.ArgumentParser(
        description="Build a feature sanity report for Model A or Model B."
    )
    # Choose the model.
    parser.add_argument(
        "--model",
        choices=["A", "B"],
        default="B",
        type=str.upper,
        help="A uses PaySim; B uses synthetic_ato (default B).",
    )
    # Allow an explicit input path.
    parser.add_argument(
        "--input",
        default=None,
        help="Raw transaction CSV path (defaults to the model raw file).",
    )
    # Allow an explicit feature directory.
    parser.add_argument(
        "--feature-dir",
        default=None,
        help="Feature-table directory (defaults to data/features/model_<a|b>).",
    )
    # Allow an explicit report output path.
    parser.add_argument(
        "--output-report",
        default=None,
        help="Optional text file path for the report.",
    )
    # Parse the options.
    args = parser.parse_args(argv)
    # Resolve the model.
    model = args.model
    # Resolve the input path.
    input_path = args.input or DEFAULT_INPUTS[model]
    # Resolve the feature directory.
    feature_dir = args.feature_dir or DEFAULT_FEATURE_DIRS[model]
    # Build the report lines.
    lines = build_report(model, input_path, feature_dir)
    # Join the lines into printable text.
    text = "\n".join(lines) + "\n"
    # Print the report.
    print(text, end="")
    # Write the optional report file.
    if args.output_report:
        # Use pathlib for a clean parent mkdir.
        from pathlib import Path

        # Resolve the output path.
        output_path = Path(args.output_report)
        # Create the parent directory when needed.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Write the report text.
        output_path.write_text(text, encoding="utf-8")


# Run the report when this file is executed directly.
if __name__ == "__main__":
    # Start the report.
    main()
