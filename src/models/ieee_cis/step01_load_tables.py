# Purpose: Load IEEE-CIS feature tables and labels behind frozen window and test-label guards.
# Inputs: Frozen feature-table CSVs under data/features/ieee_cis and raw labels from train_transaction.csv.
# Outputs: In-memory frames carrying only requested windows and manifest features, plus split and drop helpers.
# How to run: Imported by the Round I3a development stage; no test window is loaded without allow_test=True.
# Used by: src/models/ieee_cis/step02_develop_models.py and tests/test_ieee_cis_models.py.

# Resolve feature-table paths with pathlib.
from pathlib import Path

# Use numpy for window assignment and finite checks.
import numpy as np

# Use pandas for bounded label reads and feature-table joins.
import pandas as pd

# Import the frozen split, path, and feature-contract constants.
from src.models.ieee_cis.config import (
    CONFIG_NAMES,
    DEFAULT_FEATURE_ROOT,
    DEFAULT_INPUT_PATH,
    FORBIDDEN_FEATURE_NAMES,
    INPUT_PATH,
    PRIMARY_DIRECTORY,
    SENSITIVITY_DIRECTORY,
    STEP_SECONDS,
    TARGET_LIKE_SUBSTRINGS,
    TRAIN_END_TRANSACTION_DT,
    VALIDATION_END_TRANSACTION_DT,
    VENDOR_DIRECTORY,
    WINDOW_NAMES,
)

# Define the default chunk size used to keep label reads bounded.
DEFAULT_LABEL_CHUNK_ROWS = 100000

# Define the exact label-read columns without any feature column.
LABEL_COLUMNS = ("TransactionID", "TransactionDT", "isFraud")

# Define the join keys carried by every output table.
JOIN_KEY_COLUMNS = ("TransactionID", "event_sequence")

# Define the manifest schema required for every IEEE-CIS table.
MANIFEST_COLUMNS = ("column", "layer", "formula", "cold-start rule", "dtype")


# Return the frozen window label for every observed transaction timestamp.
def transaction_windows(transaction_dt):
    # Read the timestamps as signed 64-bit integers.
    values = np.asarray(transaction_dt, dtype=np.int64)
    # Apply the frozen train end and validation end in order.
    return np.select(
        [
            values <= int(TRAIN_END_TRANSACTION_DT),
            values <= int(VALIDATION_END_TRANSACTION_DT),
        ],
        ["train", "validation"],
        default="test",
    )


# Validate a requested window tuple against the frozen names and the test-label guard.
def validate_windows(windows, allow_test):
    # Normalise the requested windows to a tuple.
    requested = tuple(windows)
    # Refuse an empty request.
    if not requested:
        # Explain the non-empty requirement.
        raise ValueError("at least one window must be requested")
    # Detect any unknown window name.
    unknown = sorted(set(requested).difference(set(WINDOW_NAMES)))
    # Refuse unknown names before reading any file.
    if unknown:
        # Report the invalid names.
        raise ValueError(f"unknown IEEE-CIS windows requested: {unknown}")
    # Refuse test access unless the caller explicitly opens the final-stage guard.
    if "test" in requested and not allow_test:
        # Explain how the explicit guard is opened.
        raise RuntimeError(
            "the IEEE-CIS test window is guarded; pass allow_test=True only in the "
            "single explicit final-stage run"
        )
    # Return the validated tuple.
    return requested


# Load only the requested label windows in bounded chunks and never retain the others.
def load_ieee_cis_labels(
    input_csv=INPUT_PATH,
    windows=("train", "validation"),
    allow_test=False,
    chunksize=DEFAULT_LABEL_CHUNK_ROWS,
):
    # Validate the window request and the test guard before opening any file.
    requested = validate_windows(windows, allow_test)
    # Require a positive chunk size.
    if int(chunksize) <= 0:
        # Explain the chunk-size requirement.
        raise ValueError("chunksize must be a positive integer")
    # Prepare the retained chunk frames.
    retained = []
    # Read only the three label and ordering columns in bounded chunks.
    for chunk in pd.read_csv(
        input_csv,
        usecols=list(LABEL_COLUMNS),
        chunksize=int(chunksize),
    ):
        # Assign the frozen window to every row in this chunk.
        chunk_windows = transaction_windows(chunk["TransactionDT"])
        # Keep only the requested windows from this chunk.
        keep = np.isin(chunk_windows, requested)
        # Skip a chunk with no requested rows.
        if not bool(keep.any()):
            # Continue without retaining any unrequested label.
            continue
        # Select the requested rows and their window labels.
        selected = chunk.loc[keep, list(LABEL_COLUMNS)].copy()
        # Attach the matching window values.
        selected["window"] = chunk_windows[keep]
        # Retain the requested rows only.
        retained.append(selected)
    # Build an empty frame with the expected schema when no row was retained.
    if not retained:
        # Return an empty typed frame so callers can merge safely.
        return pd.DataFrame(
            {
                "TransactionID": pd.Series(dtype="int64"),
                "step": pd.Series(dtype="int64"),
                "window": pd.Series(dtype="object"),
                "label": pd.Series(dtype="float64"),
            }
        )
    # Combine the requested chunks.
    labels = pd.concat(retained, ignore_index=True)
    # Rename the raw target to the common label column.
    labels = labels.rename(columns={"isFraud": "label"})
    # Derive the protocol hour bucket from the raw timestamp.
    labels["step"] = (labels["TransactionDT"] // int(STEP_SECONDS)).astype(np.int64)
    # Drop the raw timestamp because it is a forbidden model input.
    labels = labels.drop(columns=["TransactionDT"])
    # Refuse duplicate transaction identifiers.
    if bool(labels["TransactionID"].duplicated().any()):
        # Report the duplicate key problem.
        raise RuntimeError("IEEE-CIS label reader found duplicate TransactionID values")
    # Return only the label, window, step, and join key columns.
    return labels.loc[:, ["TransactionID", "step", "window", "label"]].reset_index(drop=True)


# Read one frozen manifest and verify its schema and unique feature names.
def read_manifest(manifest_path):
    # Read the manifest CSV.
    manifest = pd.read_csv(manifest_path)
    # Detect a missing schema column.
    missing = [name for name in MANIFEST_COLUMNS if name not in manifest.columns]
    # Refuse a malformed manifest.
    if missing:
        # Report the missing schema columns.
        raise RuntimeError(f"manifest {manifest_path} missing columns: {missing}")
    # Refuse duplicate feature names.
    if bool(manifest["column"].duplicated().any()):
        # Report the duplicate feature problem.
        raise RuntimeError(f"manifest {manifest_path} has duplicate feature columns")
    # Return the validated manifest.
    return manifest


# Resolve manifest layers in their first-seen order.
def manifest_layers(manifest):
    # Deduplicate while preserving declaration order.
    return list(dict.fromkeys(manifest["layer"].tolist()))


# Read one layer table with the manifest feature order and join keys.
def read_layer_table(directory, manifest, layer):
    # Resolve the layer table path.
    path = directory / f"{layer}.csv"
    # Read the manifest feature columns for this layer.
    layer_columns = manifest.loc[manifest["layer"] == layer, "column"].tolist()
    # Refuse an empty layer definition.
    if not layer_columns:
        # Report the empty layer.
        raise RuntimeError(f"manifest layer {layer} has no features")
    # Build a float32 read map for the features plus int64 join keys.
    dtype_map = {name: "float32" for name in layer_columns}
    # Keep the transaction id as a signed integer.
    dtype_map["TransactionID"] = "int64"
    # Keep the event order as a signed integer.
    dtype_map["event_sequence"] = "int64"
    # Read only the manifest features and join keys.
    frame = pd.read_csv(path, dtype=dtype_map, usecols=[*JOIN_KEY_COLUMNS, *layer_columns])
    # Require one row per event.
    if not bool(frame["event_sequence"].is_unique):
        # Refuse duplicate event keys.
        raise RuntimeError(f"{path} has duplicate event_sequence values")
    # Require one row per transaction.
    if not bool(frame["TransactionID"].is_unique):
        # Refuse duplicate transaction identifiers.
        raise RuntimeError(f"{path} has duplicate TransactionID values")
    # Return the table in the manifest order.
    return frame.loc[:, [*JOIN_KEY_COLUMNS, *layer_columns]].reset_index(drop=True)


# Load one frozen manifest directory and merge its layers positionally.
def load_manifest_layers(directory):
    # Read the manifest first so feature order comes from the frozen definition.
    manifest = read_manifest(directory / "manifest.csv")
    # Read the available layers in manifest order.
    layers = manifest_layers(manifest)
    # Prepare the per-layer frames.
    frames = []
    # Prepare the ordered feature names.
    feature_names = []
    # Walk every layer in order.
    for layer in layers:
        # Read the layer with only manifest features and join keys.
        frame = read_layer_table(directory, manifest, layer)
        # Keep the frame for the merge.
        frames.append(frame)
        # Extend the feature order.
        feature_names.extend(manifest.loc[manifest["layer"] == layer, "column"].tolist())
    # Refuse an empty table set.
    if not frames:
        # Report the empty manifest.
        raise RuntimeError(f"manifest {directory / 'manifest.csv'} has no layers")
    # Start from the first layer.
    combined = frames[0]
    # Append the remaining layers after checking identical row order.
    for frame in frames[1:]:
        # Require the same transaction and event order for a positional concat.
        if not combined.loc[:, list(JOIN_KEY_COLUMNS)].equals(frame.loc[:, list(JOIN_KEY_COLUMNS)]):
            # Refuse misaligned layer tables.
            raise RuntimeError(f"feature layers under {directory} have different row order")
        # Append only the new features.
        combined = pd.concat(
            [combined, frame.drop(columns=list(JOIN_KEY_COLUMNS))],
            axis=1,
        )
    # Return the combined frame, manifest, and ordered features.
    return combined.reset_index(drop=True), manifest, feature_names


# Load the frozen feature tables for one of the three configurations.
def load_ieee_cis_features(config_name, feature_root=DEFAULT_FEATURE_ROOT):
    # Refuse an unknown configuration before reading any file.
    if config_name not in CONFIG_NAMES:
        # Report the supported configurations.
        raise ValueError(f"unknown IEEE-CIS configuration: {config_name}")
    # Resolve the feature root path.
    root = feature_root if isinstance(feature_root, Path) else Path(feature_root)
    # Load the primary table for the primary and secondary configurations.
    if config_name in ("primary", "secondary_vendor"):
        # Resolve the primary directory.
        primary_dir = root / PRIMARY_DIRECTORY
        # Load all four primary layers.
        primary, primary_manifest, primary_features = load_manifest_layers(primary_dir)
    # Load the sensitivity-C table for the sensitivity configuration.
    if config_name == "sensitivity_c":
        # Resolve the sensitivity directory.
        sensitivity_dir = root / SENSITIVITY_DIRECTORY
        # Load all four sensitivity layers.
        primary, primary_manifest, primary_features = load_manifest_layers(sensitivity_dir)
    # Return the primary or sensitivity features unchanged for those configurations.
    if config_name in ("primary", "sensitivity_c"):
        # Return the combined table and its metadata.
        return primary, primary_manifest, primary_features
    # Resolve the vendor directory for the secondary configuration.
    vendor_dir = root / VENDOR_DIRECTORY
    # Load the vendor table.
    vendor, vendor_manifest, vendor_features = load_manifest_layers(vendor_dir)
    # Require identical transaction and event order before merging.
    if not primary.loc[:, list(JOIN_KEY_COLUMNS)].equals(vendor.loc[:, list(JOIN_KEY_COLUMNS)]):
        # Refuse a misaligned vendor table.
        raise RuntimeError("primary and vendor feature tables have different row order")
    # Merge the primary and vendor features by join keys.
    combined = pd.concat(
        [primary, vendor.drop(columns=list(JOIN_KEY_COLUMNS))],
        axis=1,
    )
    # Combine the manifests in primary-then-vendor order.
    manifest = pd.concat([primary_manifest, vendor_manifest], ignore_index=True)
    # Combine the feature names in primary-then-vendor order.
    feature_names = list(primary_features) + list(vendor_features)
    # Return the secondary table and its metadata.
    return combined.reset_index(drop=True), manifest, feature_names


# Load one guarded IEEE-CIS frame with only the requested windows.
def load_ieee_cis_frame(
    config_name,
    windows=("train", "validation"),
    allow_test=False,
    input_csv=INPUT_PATH,
    feature_root=DEFAULT_FEATURE_ROOT,
):
    # Validate the window request and test guard before reading labels.
    requested = validate_windows(windows, allow_test)
    # Load only the requested label windows.
    labels = load_ieee_cis_labels(input_csv, windows=requested, allow_test=allow_test)
    # Load the frozen feature tables for the selected configuration.
    features, manifest, feature_names = load_ieee_cis_features(config_name, feature_root)
    # Join the requested labels onto the feature rows.
    merged = features.merge(
        labels,
        on="TransactionID",
        how="inner",
        validate="one_to_one",
    )
    # Require every requested label row to receive exactly one feature row.
    if len(merged) != len(labels):
        # Report the mismatch before any estimator sees the frame.
        raise RuntimeError(
            "IEEE-CIS label join mismatch: "
            f"labels={len(labels):,} merged={len(merged):,}"
        )
    # Confirm only requested windows survived the join.
    present = sorted(merged["window"].unique().tolist())
    # Refuse an unexpected window label.
    if not set(present).issubset(set(requested)):
        # Report the unexpected windows.
        raise RuntimeError(f"unexpected IEEE-CIS windows after join: {present}")
    # Return the frame in a stable column order.
    ordered_columns = [
        "TransactionID",
        "event_sequence",
        "step",
        "window",
        "label",
        *feature_names,
    ]
    # Return the frame, ordered features, and manifest.
    return merged.loc[:, ordered_columns].reset_index(drop=True), feature_names, manifest


# Split a loaded frame into the windows that are present.
def split_ieee_cis(frame):
    # Walk the frozen window order and keep only present windows.
    return {
        name: frame.loc[frame["window"] == name].copy()
        for name in WINDOW_NAMES
        if bool((frame["window"] == name).any())
    }


# Refuse any forbidden label, key, identity, or target-like feature name.
def assert_no_forbidden_features(feature_columns):
    # Prepare the violations.
    violations = []
    # Walk every requested feature name.
    for name in feature_columns:
        # Normalise the name once.
        text = str(name)
        # Check exact forbidden names.
        if text in FORBIDDEN_FEATURE_NAMES:
            # Record the exact violation.
            violations.append(text)
        # Check every raw id_ string field by prefix.
        elif text.startswith("id_"):
            # Record the identity violation.
            violations.append(text)
        # Check target-like substrings.
        elif any(substring in text.lower() for substring in TARGET_LIKE_SUBSTRINGS):
            # Record the target-like violation.
            violations.append(text)
    # Refuse any overlap.
    if violations:
        # Report the forbidden inputs.
        raise RuntimeError(f"forbidden IEEE-CIS feature columns selected: {sorted(set(violations))}")


# Drop features that are constant or all-NaN on the training window only.
def select_ieee_cis_features(train_frame, feature_columns):
    # Count distinct values including NaN to detect constants.
    distinct = train_frame.loc[:, feature_columns].nunique(dropna=False)
    # Detect all-NaN columns independently for a clear reason.
    all_nan = train_frame.loc[:, feature_columns].isna().all()
    # Prepare the kept features.
    kept = []
    # Prepare the dropped-feature records.
    dropped = []
    # Walk every manifest feature in order.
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
    print("[IEEE-CIS] dropped columns from TRAIN:")
    # Print a clear empty marker when nothing was dropped.
    if not dropped:
        # State that no columns were dropped.
        print("[IEEE-CIS]   (none)")
    # Print each dropped column and reason.
    for row in dropped:
        # Show the column and reason.
        print(f"[IEEE-CIS]   {row['column']} ({row['reason']})")
    # Return the kept columns and the dropped records.
    return kept, dropped


# Build a float32 model matrix from manifest feature columns only.
def feature_matrix(frame, feature_columns):
    # Refuse forbidden columns before constructing anything.
    assert_no_forbidden_features(feature_columns)
    # Return a positional float32 matrix to align with label arrays.
    return frame.loc[:, feature_columns].astype(np.float32).reset_index(drop=True)
