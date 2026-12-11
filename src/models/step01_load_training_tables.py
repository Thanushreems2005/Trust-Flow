# Purpose: Load the frozen feature tables and join labels only at modelling time for Models A and B.
# Inputs: data/features/model_a, data/features/model_b, and the raw PaySim and synthetic_ato CSV files.
# Outputs: In-memory frames with event_sequence, label, step, window, and manifest feature columns, plus split views.
# How to run: python -m src.models.step01_load_training_tables --model a|b (prints split counts for a sanity check).
# Used by: step02_train_model_b.py, step03_train_model_a.py, step04_ablations.py, and tests/test_models_pipeline.py.

# Parse the optional CLI model selector.
import argparse

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for raw row indices and label arrays.
import numpy as np

# Use pandas for every table join and split.
import pandas as pd

# Resolve the repository root as three levels above src/models/step01_load_training_tables.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Point at the frozen Model A feature directory.
MODEL_A_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_a"

# Point at the frozen Model B feature directory.
MODEL_B_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_b"

# Point at the raw PaySim file used only for Model A labels.
MODEL_A_RAW_PATH = REPO_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"

# Point at the raw synthetic_ato file used only for Model B labels and audit columns.
MODEL_B_RAW_PATH = REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv"

# Keep only the two PaySim transaction types specified by the protocol.
MODEL_A_TYPES = ("TRANSFER", "CASH_OUT")

# Freeze the Model A train, validation, and test windows by step.
MODEL_A_WINDOWS = {
    "train": (1, 500),
    "validation": (501, 620),
    "test": (621, 743),
}

# Freeze the Model B training window name taken from the raw file.
MODEL_B_TRAIN_WINDOW = "validation"

# Freeze the Model B test window name taken from the raw file.
MODEL_B_TEST_WINDOW = "test"

# Freeze the allowed raw window labels for Model B.
MODEL_B_WINDOW_VALUES = ("history", "validation", "test")

# List columns that must never become model inputs, including balance fields and audit fields.
FORBIDDEN_FEATURE_COLUMNS = {
    "event_sequence",
    "label",
    "step",
    "window",
    "isFraud",
    "isFlaggedFraud",
    "isATO",
    "ato_scenario",
    "dataset_source",
    "account_compromised",
    "ato_signals",
    "nameOrig",
    "nameDest",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
}

# List the four balance columns reserved exclusively for the Model A balance ablation.
MODEL_A_BALANCE_COLUMNS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


# Read a manifest and return its rows and layer order.
def read_manifest(feature_dir):
    # Resolve the manifest path.
    path = Path(feature_dir) / "manifest.csv"
    # Read the manifest.
    manifest = pd.read_csv(path)
    # Require the four expected manifest columns.
    required = {"column", "layer", "formula", "dtype"}
    # Detect a malformed manifest.
    missing = required.difference(manifest.columns)
    # Refuse to continue without the manifest schema.
    if missing:
        # Report the missing columns.
        raise RuntimeError(f"manifest {path} missing columns: {sorted(missing)}")
    # Refuse duplicate feature names.
    if manifest["column"].duplicated().any():
        # Report the duplicated names.
        raise RuntimeError(f"manifest {path} has duplicate feature columns")
    # Return the manifest for layer and feature selection.
    return manifest


# Return manifest layers in their first-seen order.
def manifest_layers(manifest):
    # Deduplicate while preserving the manifest's declared layer order.
    return list(dict.fromkeys(manifest["layer"].tolist()))


# Load the requested layer tables and verify that they describe the same rows in the same order.
def load_feature_tables(feature_dir, layers=None):
    # Read the manifest first so feature columns come from the frozen definition.
    manifest = read_manifest(feature_dir)
    # Use every manifest layer unless the caller asks for a subset.
    selected_layers = manifest_layers(manifest) if layers is None else list(layers)
    # Verify every requested layer exists in the manifest.
    unknown = set(selected_layers).difference(set(manifest_layers(manifest)))
    # Refuse unknown layer names.
    if unknown:
        # Report the unknown layers.
        raise RuntimeError(f"unknown layers requested: {sorted(unknown)}")
    # Prepare the per-layer tables.
    frames = []
    # Prepare the expected feature order across the selected layers.
    expected_columns = []
    # Walk the selected layers in the requested order.
    for layer in selected_layers:
        # Resolve the layer table path.
        path = Path(feature_dir) / f"{layer}.csv"
        # Read the layer table.
        frame = pd.read_csv(path)
        # Require the event key.
        if "event_sequence" not in frame.columns:
            # Refuse a table without the join key.
            raise RuntimeError(f"{path} is missing event_sequence")
        # Require one row per event.
        if not frame["event_sequence"].is_unique:
            # Refuse duplicate event keys.
            raise RuntimeError(f"{path} has duplicate event_sequence values")
        # Read the manifest columns for this layer.
        layer_columns = manifest.loc[manifest["layer"] == layer, "column"].tolist()
        # Detect features missing from the table.
        missing = set(layer_columns).difference(frame.columns)
        # Refuse a table that does not match its manifest.
        if missing:
            # Report the missing features.
            raise RuntimeError(f"{path} missing manifest columns: {sorted(missing)}")
        # Keep only the event key and manifest features in manifest order.
        frames.append(frame[["event_sequence", *layer_columns]].copy())
        # Extend the expected feature order.
        expected_columns.extend(layer_columns)
    # Refuse an empty selection.
    if not frames:
        # Report the empty layer selection.
        raise RuntimeError("no feature layers selected")
    # Start from the first layer table.
    combined = frames[0]
    # Append the remaining layers after confirming identical event keys in identical order.
    for frame in frames[1:]:
        # Require the same event keys in the same order for a positional concat.
        if not combined["event_sequence"].equals(frame["event_sequence"]):
            # Refuse misaligned layer tables.
            raise RuntimeError("feature layers have different event_sequence order or length")
        # Append the layer features without repeating the key.
        combined = pd.concat(
            [combined, frame.drop(columns=["event_sequence"])],
            axis=1,
        )
    # Convert the combined features to float32 to reduce tree and linear model memory.
    combined[expected_columns] = combined[expected_columns].astype(np.float32)
    # Return the features and the manifest.
    return combined, manifest, expected_columns


# Assert that no forbidden label, audit, identity, or balance column entered the feature list.
def assert_no_forbidden_features(feature_columns):
    # Compute the intersection with the forbidden set.
    forbidden = sorted(set(feature_columns).intersection(FORBIDDEN_FEATURE_COLUMNS))
    # Refuse any overlap.
    if forbidden:
        # Report the forbidden inputs.
        raise RuntimeError(f"forbidden feature columns selected: {forbidden}")


# Load Model A features, join PaySim labels by raw row index, and assign protocol windows.
def load_model_a(feature_dir=MODEL_A_FEATURE_DIR, raw_path=MODEL_A_RAW_PATH):
    # Load all four frozen feature layers.
    features, manifest, feature_columns = load_feature_tables(feature_dir)
    # Read only the raw columns needed for the label join.
    raw = pd.read_csv(raw_path, usecols=["step", "type", "isFraud"])
    # Recreate the zero-based raw row index used as the Model A event key.
    raw.insert(0, "event_sequence", np.arange(len(raw), dtype=np.int64))
    # Keep only the two protocol transaction types.
    emitted = raw.loc[raw["type"].isin(MODEL_A_TYPES), ["event_sequence", "step", "isFraud"]].copy()
    # Join labels onto the emitted feature rows.
    merged = features.merge(
        emitted,
        on="event_sequence",
        how="inner",
        validate="one_to_one",
    )
    # Require every feature row to receive exactly one label and no extra raw row to appear.
    if len(merged) != len(features) or len(merged) != len(emitted):
        # Report the mismatch before any model sees the data.
        raise RuntimeError(
            "Model A label join mismatch: "
            f"features={len(features):,} emitted={len(emitted):,} merged={len(merged):,}"
        )
    # Rename the raw target to the common label column.
    merged = merged.rename(columns={"isFraud": "label"})
    # Assign the frozen train, validation, and test windows by step.
    merged["window"] = np.select(
        [
            merged["step"].between(*MODEL_A_WINDOWS["train"]),
            merged["step"].between(*MODEL_A_WINDOWS["validation"]),
            merged["step"].between(*MODEL_A_WINDOWS["test"]),
        ],
        ["train", "validation", "test"],
        default="outside",
    )
    # Refuse rows outside the frozen windows.
    if bool((merged["window"] == "outside").any()):
        # Report how many rows fell outside the protocol.
        outside = int((merged["window"] == "outside").sum())
        # Stop so the protocol is never silently extended.
        raise RuntimeError(f"Model A has {outside:,} rows outside the frozen windows")
    # Cast the label to int64 for metrics.
    merged["label"] = merged["label"].astype(np.int64)
    # Return the merged frame, feature columns, and manifest.
    return merged, feature_columns, manifest


# Load Model B features, join synthetic_ato labels and audit columns by event_sequence.
def load_model_b(feature_dir=MODEL_B_FEATURE_DIR, raw_path=MODEL_B_RAW_PATH):
    # Load all four frozen feature layers.
    features, manifest, feature_columns = load_feature_tables(feature_dir)
    # Read only the raw columns needed for labels, windows, and the lookalike check.
    raw = pd.read_csv(
        raw_path,
        usecols=["event_sequence", "step", "isATO", "ato_scenario", "window"],
    )
    # Require one row per event in the raw file.
    if not raw["event_sequence"].is_unique:
        # Refuse a duplicate raw key.
        raise RuntimeError("Model B raw file has duplicate event_sequence values")
    # Refuse unexpected window names.
    unexpected_windows = sorted(set(raw["window"].unique()).difference(set(MODEL_B_WINDOW_VALUES)))
    # Stop on an unknown window label.
    if unexpected_windows:
        # Report the unexpected values.
        raise RuntimeError(f"unexpected Model B window values: {unexpected_windows}")
    # Join labels and audit columns onto the features.
    merged = features.merge(
        raw,
        on="event_sequence",
        how="inner",
        validate="one_to_one",
    )
    # Require an exact one-to-one join in both directions.
    if len(merged) != len(features) or len(merged) != len(raw):
        # Report the mismatch before any model sees the data.
        raise RuntimeError(
            "Model B label join mismatch: "
            f"features={len(features):,} raw={len(raw):,} merged={len(merged):,}"
        )
    # Rename the raw target to the common label column.
    merged = merged.rename(columns={"isATO": "label"})
    # Cast the label to int64 for metrics.
    merged["label"] = merged["label"].astype(np.int64)
    # Return the merged frame, feature columns, and manifest.
    return merged, feature_columns, manifest


# Split Model A into the frozen train, validation, and test windows.
def split_model_a(frame):
    # Return the three named windows in protocol order.
    return {
        name: frame.loc[frame["window"] == name].copy()
        for name in ("train", "validation", "test")
    }


# Split Model B into the validation training window and the held-out test window.
def split_model_b(frame):
    # Use the validation window for training because history has no positives.
    return {
        MODEL_B_TRAIN_WINDOW: frame.loc[frame["window"] == MODEL_B_TRAIN_WINDOW].copy(),
        MODEL_B_TEST_WINDOW: frame.loc[frame["window"] == MODEL_B_TEST_WINDOW].copy(),
    }


# Drop Model A features that are constant or all-NaN on the training window and print the list.
def select_model_a_features(train_frame, feature_columns):
    # Count distinct values including NaN to detect constants.
    distinct = train_frame[feature_columns].nunique(dropna=False)
    # Detect all-NaN columns independently for a clear reason.
    all_nan = train_frame[feature_columns].isna().all()
    # Prepare the kept features.
    kept = []
    # Prepare the dropped-feature records.
    dropped = []
    # Walk every manifest feature.
    for name in feature_columns:
        # Drop an all-NaN training feature first.
        if bool(all_nan[name]):
            # Record the reason.
            dropped.append({"column": name, "reason": "all-NaN on train"})
        # Drop a constant training feature next.
        elif int(distinct[name]) <= 1:
            # Record the reason.
            dropped.append({"column": name, "reason": "constant on train"})
        # Keep every usable feature.
        else:
            # Add the feature to the kept list.
            kept.append(name)
    # Print the dropped list for the required audit trail.
    print("[Model A] dropped columns from TRAIN:")
    # Print a clear empty marker when nothing was dropped.
    if not dropped:
        # State that no columns were dropped.
        print("[Model A]   (none)")
    # Print each dropped column and reason.
    for row in dropped:
        # Show the column and reason.
        print(f"[Model A]   {row['column']} ({row['reason']})")
    # Return the kept columns and the dropped records.
    return kept, dropped


# Build a float32 model matrix from manifest feature columns only.
def feature_matrix(frame, feature_columns, allow_forbidden=False):
    # Refuse forbidden columns before constructing anything unless the labelled balance ablation opts in.
    if not allow_forbidden:
        # Enforce the deployable-input contract.
        assert_no_forbidden_features(feature_columns)
    # Allow only the four balance columns through the ablation exception.
    else:
        # Compute any forbidden non-balance column that was requested.
        non_balance = sorted(
            set(feature_columns).intersection(FORBIDDEN_FEATURE_COLUMNS - set(MODEL_A_BALANCE_COLUMNS))
        )
        # Refuse labels, audits, identities, and keys even inside the ablation path.
        if non_balance:
            # Report the invalid columns.
            raise RuntimeError(f"only balance columns may bypass the forbidden check: {non_balance}")
    # Return a positional matrix to align with label arrays.
    return frame.loc[:, feature_columns].astype(np.float32).reset_index(drop=True)


# Read PaySim balance columns by raw row index for the ablation only.
def load_model_a_balance_columns(raw_path=MODEL_A_RAW_PATH):
    # Read exactly the four forbidden balance columns.
    raw = pd.read_csv(raw_path, usecols=MODEL_A_BALANCE_COLUMNS)
    # Recreate the zero-based raw row index used by the feature tables.
    raw.insert(0, "event_sequence", np.arange(len(raw), dtype=np.int64))
    # Return the balance lookup for the ablation script only.
    return raw


# Print label counts for the protocol windows.
def print_window_counts(model_name, windows):
    # Walk the provided windows in order.
    for name, frame in windows.items():
        # Count rows.
        rows = int(len(frame))
        # Count positives.
        positives = int(frame["label"].sum())
        # Print the count line.
        print(f"[{model_name}] {name}: rows={rows:,} positives={positives:,}")


# Run a small loader sanity print when invoked as a module.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Load Model A or B training tables.")
    # Require the model selector.
    parser.add_argument("--model", choices=("a", "b"), required=True)
    # Parse arguments.
    args = parser.parse_args()
    # Handle Model A.
    if args.model == "a":
        # Load labels and features.
        frame, feature_columns, _ = load_model_a()
        # Split the protocol windows.
        windows = split_model_a(frame)
        # Print counts.
        print_window_counts("Model A", windows)
        # Select training features and print the dropped list.
        select_model_a_features(windows["train"], feature_columns)
    # Handle Model B.
    else:
        # Load labels and features.
        frame, feature_columns, _ = load_model_b()
        # Split the protocol windows.
        windows = split_model_b(frame)
        # Print counts.
        print_window_counts("Model B", windows)
        # Print the history count separately because it has no model role.
        history = frame.loc[frame["window"] == "history"]
        # Show the zero-positive history rows.
        print(f"[Model B] history: rows={len(history):,} positives={int(history['label'].sum()):,}")
        # Confirm all manifest features are used for Model B.
        print(f"[Model B] manifest features used: {len(feature_columns)}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Run the loader sanity print.
    main()
