# Purpose: Load and validate read-only Elliptic files, encode labelled nodes only, and guard split-time access.
# Inputs: Read-only Elliptic CSVs under data/external/elliptic and the frozen Model A dev_selection JSON.
# Outputs: Validated toy or real frames, binary label arrays with unknown unscored, frozen params, and SHA-256 hashes.
# How to run: Imported by src.elliptic.study, src.elliptic.step_run_elliptic, and tests.test_elliptic.
# Used by: The A19 loader contract, feature assembly, and future one-shot study runner; never writes data or models.

# Use json to read the frozen Model A parameter file without modifying it.
import json

# Use hashlib to hash frozen artifacts without rewriting them.
import hashlib

# Resolve default data, model, and artifact paths with pathlib.
from pathlib import Path

# Use numpy for label mapping, split masks, and numeric checks.
import numpy as np

# Use pandas for the Elliptic tables and toy frames.
import pandas as pd

# Fix the observed headerless feature width so schema drift is refused.
EXPECTED_FEATURE_COLUMNS = 167

# Fix the local feature slice positions recorded in the pre-registered spec.
LOCAL_COLUMN_SLICE = slice(2, 95)

# Fix the dataset aggregate feature slice positions recorded in the pre-registered spec.
AGGREGATE_COLUMN_SLICE = slice(95, 167)

# Allow only the observed Elliptic class codes in the class table.
ALLOWED_CLASS_CODES = frozenset({"1", "2", "unknown"})

# Map class code 1 to illicit positive and class code 2 to licit negative.
CLASS_TO_BINARY = {"1": 1.0, "2": 0.0}

# Fix the inclusive training time-step bounds pre-registered in the spec.
TRAIN_STEP_BOUNDS = (1, 29)

# Fix the inclusive validation time-step bounds pre-registered in the spec.
VALIDATION_STEP_BOUNDS = (30, 34)

# Fix the inclusive test time-step bounds pre-registered in the spec.
TEST_STEP_BOUNDS = (35, 49)

# Fix the frozen Model A XGBoost params exactly as read from the frozen file.
EXPECTED_XGBOOST_PARAMS = {
    "colsample_bytree": 0.9,
    "learning_rate": 0.05,
    "max_depth": 5,
    "min_child_weight": 2,
    "n_estimators": 300,
    "reg_lambda": 1.0,
    "subsample": 0.9,
}

# Fix the frozen Model A, Model B logistic, and IF joblib hashes required unchanged before and after a study run.
FROZEN_ARTIFACT_HASHES = {
    "models/model_a/final_xgboost.joblib": "cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09",
    "models/model_b/final_logistic.joblib": "617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2",
    "models/model_b/if_final.joblib": "d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d",
}

# Resolve the default read-only Elliptic directory.
DEFAULT_ELLIPTIC_DATA_DIR = Path("data/external/elliptic")

# Resolve the default frozen Model A selection JSON.
DEFAULT_DEV_SELECTION_PATH = Path("models/model_a/dev_selection.json")


# Refuse schema drift instead of assuming the observed column layout.
def validate_feature_frame(features):
    # Require a pandas-like frame so column positions and uniqueness checks are explicit.
    if not isinstance(features, pd.DataFrame):
        # Report the wrong input type with a clear contract error.
        raise ValueError("feature frame must be a pandas DataFrame")
    # Require exactly the observed 167 headerless columns.
    if int(features.shape[1]) != EXPECTED_FEATURE_COLUMNS:
        # Refuse a feature table whose width differs from the preregistered schema.
        raise ValueError(
            f"expected {EXPECTED_FEATURE_COLUMNS} feature columns, got {features.shape[1]}"
        )
    # Require at least one node row so downstream splits are meaningful.
    if int(features.shape[0]) == 0:
        # Refuse an empty feature table instead of silently producing empty results.
        raise ValueError("feature frame must contain at least one node row")
    # Read the node identifiers from positional column zero.
    node_ids = features.iloc[:, 0]
    # Refuse missing node identifiers.
    if bool(node_ids.isna().any()):
        # Report the missing node id condition.
        raise ValueError("feature frame contains missing node ids")
    # Require node identifiers to be unique so joins and splits are unambiguous.
    if not bool(node_ids.is_unique):
        # Refuse duplicate node ids before any feature use.
        raise ValueError("feature frame contains duplicate node ids")
    # Read the integer time steps from positional column one.
    steps = pd.to_numeric(features.iloc[:, 1], errors="coerce")
    # Refuse non-numeric or missing time steps.
    if bool(steps.isna().any()):
        # Report the malformed time-step column.
        raise ValueError("feature frame contains missing or non-numeric time steps")
    # Read time-step values as float for integrality and range checks.
    step_values = steps.to_numpy(dtype=float)
    # Require every time step to be an exact integer.
    if not bool(np.all(step_values == np.floor(step_values))):
        # Refuse fractional time steps that would not match integer window rules.
        raise ValueError("feature frame time steps must be integers")
    # Require every time step to lie inside the observed 1-49 range.
    if bool(np.any((step_values < 1) | (step_values > 49))):
        # Refuse out-of-range steps before any split selection.
        raise ValueError("feature frame time steps must lie between 1 and 49")
    # Return the validated frame unchanged so callers keep the original read-only values.
    return features


# Refuse class schema drift and unsupported class codes.
def validate_class_frame(classes):
    # Require a pandas frame with the observed two-column header.
    if not isinstance(classes, pd.DataFrame):
        # Report the wrong class table type.
        raise ValueError("class frame must be a pandas DataFrame")
    # Require the exact txId and class column order.
    if list(classes.columns) != ["txId", "class"]:
        # Refuse renamed or reordered class columns.
        raise ValueError("class frame columns must be exactly ['txId', 'class']")
    # Refuse missing txId values.
    if bool(classes["txId"].isna().any()):
        # Report the missing node id.
        raise ValueError("class frame contains missing txId values")
    # Require unique node identifiers in the class table.
    if not bool(classes["txId"].is_unique):
        # Refuse duplicate class rows.
        raise ValueError("class frame contains duplicate txId values")
    # Convert class codes to strings for exact allowed-code comparison.
    codes = classes["class"].astype(str)
    # Require every class code to be one of the observed allowed codes.
    unexpected = sorted(set(codes.unique().tolist()) - set(ALLOWED_CLASS_CODES))
    # Raise if any unsupported code appears.
    if unexpected:
        # Report the unsupported codes without printing any row data.
        raise ValueError(f"unsupported class codes: {unexpected}")
    # Return the validated frame unchanged.
    return classes


# Refuse malformed or duplicated directed edge tables.
def validate_edge_frame(edges):
    # Require a pandas frame with the observed two-column header.
    if not isinstance(edges, pd.DataFrame):
        # Report the wrong edge table type.
        raise ValueError("edge frame must be a pandas DataFrame")
    # Require the exact txId1 and txId2 column order.
    if list(edges.columns) != ["txId1", "txId2"]:
        # Refuse renamed or reordered edge columns.
        raise ValueError("edge frame columns must be exactly ['txId1', 'txId2']")
    # Refuse missing edge endpoints.
    if bool(edges["txId1"].isna().any()) or bool(edges["txId2"].isna().any()):
        # Report the missing endpoint condition.
        raise ValueError("edge frame contains missing endpoints")
    # Refuse self-loop edges because the preregistered graph uses distinct directed pairs.
    if bool((edges["txId1"] == edges["txId2"]).any()):
        # Report the self-loop condition.
        raise ValueError("edge frame contains self-loop edges")
    # Refuse duplicate directed edge pairs to keep degrees and counts unambiguous.
    if bool(edges.duplicated(subset=["txId1", "txId2"]).any()):
        # Report the duplicate directed edge condition.
        raise ValueError("edge frame contains duplicate directed edges")
    # Return the validated frame unchanged.
    return edges


# Refuse cross-file id mismatches between feature, class, and edge tables.
def validate_dataset(features, classes, edges):
    # Re-run feature schema validation so callers cannot bypass it.
    validate_feature_frame(features)
    # Re-run class schema validation so callers cannot bypass it.
    validate_class_frame(classes)
    # Re-run edge schema validation so callers cannot bypass it.
    validate_edge_frame(edges)
    # Read the feature node id set.
    feature_ids = set(features.iloc[:, 0].tolist())
    # Read the class node id set.
    class_ids = set(classes["txId"].tolist())
    # Require class rows to cover exactly the same nodes as the feature table.
    if class_ids != feature_ids:
        # Refuse mismatched feature and class node universes.
        raise ValueError("class node ids must match feature node ids exactly")
    # Read the edge endpoint sets.
    left_ids = set(edges["txId1"].tolist())
    # Read the right endpoint set.
    right_ids = set(edges["txId2"].tolist())
    # Require every edge endpoint to exist in the feature node table.
    if not (left_ids | right_ids).issubset(feature_ids):
        # Refuse dangling edge endpoints.
        raise ValueError("edge endpoints must all exist in the feature node table")
    # Return None because validation has no output payload.
    return None


# Encode class codes to binary labels while keeping unknown nodes explicitly unscored.
def encode_binary_labels(classes):
    # Validate the class frame first so unsupported codes raise consistently.
    validate_class_frame(classes)
    # Copy the node ids to keep the input frame unchanged.
    tx_ids = classes["txId"].copy()
    # Read class codes as strings for exact mapping.
    codes = classes["class"].astype(str)
    # Map illicit to 1, licit to 0, and unknown to NaN so labels are never invented.
    labels = codes.map(CLASS_TO_BINARY).astype(float)
    # Mark labelled nodes as every node whose class code is not unknown.
    is_labelled = codes.ne("unknown")
    # Return a compact encoding table aligned with the input class row order.
    return pd.DataFrame(
        {
            "txId": tx_ids.to_numpy(),
            "label": labels.to_numpy(dtype=float),
            "is_labelled": is_labelled.to_numpy(dtype=bool),
        }
    )


# Read the frozen Model A XGBoost params and refuse hidden tuning drift.
def load_frozen_xgboost_params(path=DEFAULT_DEV_SELECTION_PATH):
    # Resolve the path without writing to models/.
    source = Path(path)
    # Parse the frozen JSON file read-only.
    payload = json.loads(source.read_text(encoding="utf-8"))
    # Require the expected xgboost params container.
    if not isinstance(payload, dict) or "xgboost" not in payload:
        # Refuse a file without the frozen Model A XGBoost block.
        raise ValueError("frozen params file missing xgboost block")
    # Read the nested params dictionary.
    params = payload["xgboost"].get("params")
    # Require a dictionary of frozen params.
    if not isinstance(params, dict):
        # Refuse a missing or non-dictionary params block.
        raise ValueError("frozen params file missing xgboost.params dictionary")
    # Require the exact frozen parameter keys with no additions or omissions.
    if set(params.keys()) != set(EXPECTED_XGBOOST_PARAMS.keys()):
        # Report the key drift without tuning.
        raise ValueError("frozen xgboost params keys do not match expected params")
    # Check every parameter value against the frozen expectation.
    for key, expected in EXPECTED_XGBOOST_PARAMS.items():
        # Read the loaded value as a float for comparison.
        value = params[key]
        # Refuse non-numeric values before comparison.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            # Report the malformed parameter type.
            raise ValueError(f"frozen xgboost param {key} must be numeric")
        # Require the loaded value to equal the frozen expected value.
        if abs(float(value) - float(expected)) > 1e-12:
            # Refuse any parameter drift.
            raise ValueError(
                f"frozen xgboost param {key} changed: expected={expected} actual={value}"
            )
    # Return a copy of the exact frozen params for model construction.
    return dict(EXPECTED_XGBOOST_PARAMS)


# Select row positions for one fixed time-window split and block premature test access.
def select_split_indices(steps, split, final_stage=False):
    # Read the time-step vector as integers.
    step_values = np.asarray(steps, dtype=int)
    # Map each allowed split name to its preregistered inclusive bounds.
    bounds = {
        "train": TRAIN_STEP_BOUNDS,
        "validation": VALIDATION_STEP_BOUNDS,
        "test": TEST_STEP_BOUNDS,
    }
    # Refuse unknown split names.
    if split not in bounds:
        # Report the invalid split name.
        raise ValueError(f"unknown split: {split}")
    # Refuse any test-window access before the explicit final scoring stage.
    if split == "test" and not bool(final_stage):
        # Explain that test steps are intentionally unreachable early.
        raise ValueError("test steps are unreachable before the final scoring stage")
    # Read the inclusive lower and upper bounds for the requested split.
    lower, upper = bounds[split]
    # Build the inclusive time-step mask.
    mask = (step_values >= lower) & (step_values <= upper)
    # Return the matching row positions as plain integers.
    return [int(index) for index in np.flatnonzero(mask).tolist()]


# Guard development-stage arrays against any accidental test-window step.
def assert_development_steps(steps, stage_label="development"):
    # Read the steps as integers.
    step_values = np.asarray(steps, dtype=int)
    # Identify any step inside the preregistered test window.
    test_mask = (step_values >= TEST_STEP_BOUNDS[0]) & (
        step_values <= TEST_STEP_BOUNDS[1]
    )
    # Refuse any test step seen outside the final scoring stage.
    if bool(test_mask.any()):
        # Report the stage and the forbidden step count only, no row data.
        raise ValueError(
            f"{stage_label} received {int(test_mask.sum())} test-window steps before final scoring"
        )
    # Return None on success.
    return None


# Compute a SHA-256 digest for one read-only artifact file.
def compute_sha256(path):
    # Create an incremental SHA-256 hasher.
    digest = hashlib.sha256()
    # Open the file read-only and stream chunks.
    with Path(path).open("rb") as handle:
        # Read fixed-size chunks to avoid holding large artifacts in memory.
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            # Update the digest with each chunk.
            digest.update(chunk)
    # Return the lowercase hexadecimal digest.
    return digest.hexdigest()


# Verify the frozen joblib hashes before and after a study run.
def verify_frozen_artifacts(project_root=None):
    # Resolve the project root where the relative frozen paths live.
    root = Path.cwd() if project_root is None else Path(project_root)
    # Accumulate observed hashes by relative path.
    observed = {}
    # Check each frozen artifact contract.
    for relative_path, expected_hash in FROZEN_ARTIFACT_HASHES.items():
        # Resolve the artifact path from the project root.
        artifact_path = root / relative_path
        # Refuse a missing frozen artifact.
        if not artifact_path.exists():
            # Report the missing path.
            raise RuntimeError(f"missing frozen artifact: {relative_path}")
        # Hash the artifact read-only.
        actual_hash = compute_sha256(artifact_path)
        # Refuse any hash drift.
        if actual_hash != expected_hash:
            # Report the mismatch without modifying the artifact.
            raise RuntimeError(
                f"frozen artifact hash mismatch for {relative_path}: expected={expected_hash} actual={actual_hash}"
            )
        # Record the verified hash for before/after comparison.
        observed[relative_path] = actual_hash
    # Return the verified hash mapping.
    return observed


# Load and validate the real read-only Elliptic tables for the future one-shot study run.
def load_elliptic_data(data_dir=DEFAULT_ELLIPTIC_DATA_DIR):
    # Resolve the read-only Elliptic directory.
    directory = Path(data_dir)
    # Resolve each observed CSV path without writing anything.
    features_path = directory / "elliptic_txs_features.csv"
    # Resolve the class labels path.
    classes_path = directory / "elliptic_txs_classes.csv"
    # Resolve the edge list path.
    edges_path = directory / "elliptic_txs_edgelist.csv"
    # Refuse a missing feature file.
    if not features_path.exists():
        # Report the missing feature path.
        raise FileNotFoundError(f"missing Elliptic feature file: {features_path}")
    # Refuse a missing class file.
    if not classes_path.exists():
        # Report the missing class path.
        raise FileNotFoundError(f"missing Elliptic class file: {classes_path}")
    # Refuse a missing edge file.
    if not edges_path.exists():
        # Report the missing edge path.
        raise FileNotFoundError(f"missing Elliptic edge file: {edges_path}")
    # Read the headerless 167-column feature table read-only.
    features = pd.read_csv(features_path, header=None)
    # Read the class table read-only.
    classes = pd.read_csv(classes_path)
    # Read the edge list read-only.
    edges = pd.read_csv(edges_path)
    # Assert the cross-file schema and id contract before returning anything.
    validate_dataset(features, classes, edges)
    # Return the validated tables with no row-level printing.
    return features, classes, edges
