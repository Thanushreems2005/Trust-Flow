# Purpose: Save validation-window scores for Model A and IEEE-CIS primary without refitting or touching test rows.
# Inputs: Frozen feature tables, raw labels filtered to the validation window, frozen feature lists, and frozen joblib estimators.
# Outputs: artifacts/policy_study/validation_scores_<dataset>_<estimator>.npz with the same columns as the saved test files.
# How to run: .venv\Scripts\python.exe -m src.policy.step01_score_validation
# Used by: the P1 policy study (S1-S4 threshold comparison); it never writes inside data/ or models/.

# Parse the dataset, estimator, and output options.
import argparse

# Resolve repository and artifact paths from this file location.
from pathlib import Path

# Describe the frozen dataset contract without repeating literals.
from dataclasses import dataclass

# Persist and reload frozen estimators without refitting.
import joblib

# Build and check score arrays.
import numpy as np

# Read raw labels in bounded chunks so test rows are never retained.
import pandas as pd

# Reuse the shared threshold metrics for the printed reproduction check.
from src.models.model_utils import binary_metrics, load_json

# Reuse the frozen Model A feature tables and matrix builder without calling load_model_a.
from src.models.step01_load_training_tables import (
    MODEL_A_FEATURE_DIR,
    MODEL_A_RAW_PATH,
    MODEL_A_TYPES,
    feature_matrix as model_a_feature_matrix,
    load_feature_tables as load_model_a_feature_tables,
)

# Reuse the IEEE-CIS guarded label loader and frozen feature contract.
from src.models.ieee_cis.step01_load_tables import (
    feature_matrix as ieee_feature_matrix,
    load_ieee_cis_features,
    load_ieee_cis_labels,
)

# Resolve the repository root as two levels above src/policy/step01_score_validation.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Point at the frozen Model A final results that record the shared feature list and thresholds.
MODEL_A_FINAL_RESULTS_PATH = REPO_ROOT / "models" / "model_a" / "final_results.json"

# Point at the frozen Model A dev selection used by that final run.
MODEL_A_DEV_SELECTION_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Point at the frozen Model A estimators that produced the saved test scores.
MODEL_A_ARTIFACT_DIR = REPO_ROOT / "models" / "model_a"

# Point at the frozen IEEE-CIS primary configuration directory.
IEEE_PRIMARY_DIR = REPO_ROOT / "models" / "ieee_cis" / "primary"

# Keep the default output inside the gitignored policy-study artifact folder.
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "policy_study"

# Fix the two estimators that P1a covers for both datasets.
ESTIMATOR_NAMES = ("logistic", "xgboost")

# Fix the two datasets that P1a covers; Model B is deliberately absent.
DATASET_NAMES = ("model_a", "ieee_cis_primary")

# Read raw PaySim rows in chunks so the full file is never held in memory.
LABEL_CHUNK_ROWS = 200000


# Hold the frozen window, count, and schema contract for one dataset.
@dataclass(frozen=True)
class DatasetSpec:
    # Name the output dataset key used in the filename.
    dataset: str
    # Freeze the inclusive validation step range.
    validation_steps: tuple
    # Freeze the inclusive test step range only as a forbidden boundary.
    test_steps: tuple
    # Freeze the recorded validation row count.
    expected_rows: int
    # Freeze the recorded validation positive count.
    expected_positives: int
    # Freeze the required score-file columns in their saved order.
    columns: tuple


# Define the Model A contract from models/model_a/dev_selection.json and final_results.json.
MODEL_A_SPEC = DatasetSpec(
    # Use the dataset key that the output filename expects.
    dataset="model_a",
    # Use the frozen PaySim validation steps.
    validation_steps=(501, 620),
    # Record the frozen PaySim test steps so the guard has a hard boundary.
    test_steps=(621, 743),
    # Use the recorded validation row count.
    expected_rows=86155,
    # Use the recorded validation positive count.
    expected_positives=1286,
    # Mirror the Model A test-score columns exactly.
    columns=("event_sequence", "step", "label", "score"),
)

# Define the IEEE-CIS primary contract from models/ieee_cis/primary/dev_result.json.
IEEE_SPEC = DatasetSpec(
    # Use the dataset key that the output filename expects.
    dataset="ieee_cis_primary",
    # Use the frozen IEEE-CIS validation hour steps.
    validation_steps=(3081, 3736),
    # Record the frozen IEEE-CIS test steps; the 3736 boundary hour is shared.
    test_steps=(3736, 4391),
    # Use the recorded validation row count.
    expected_rows=75560,
    # Use the recorded validation positive count.
    expected_positives=2617,
    # Mirror the IEEE-CIS test-score columns exactly.
    columns=("TransactionID", "event_sequence", "step", "label", "score"),
)

# Index the two frozen dataset contracts by name.
DATASET_SPECS = {"model_a": MODEL_A_SPEC, "ieee_cis_primary": IEEE_SPEC}


# Return one frozen dataset contract or refuse an unknown name.
def dataset_spec(dataset):
    # Reject an unsupported dataset before reading anything.
    if dataset not in DATASET_SPECS:
        # Report the supported dataset names.
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(DATASET_SPECS)}")
    # Return the frozen contract.
    return DATASET_SPECS[dataset]


# Resolve the required score-file path for one dataset and estimator.
def validation_scores_path(output_dir, dataset, estimator):
    # Require a known dataset so filenames cannot drift.
    dataset_spec(dataset)
    # Require one of the two frozen estimator names.
    if estimator not in ESTIMATOR_NAMES:
        # Report the supported estimator names.
        raise ValueError(f"unknown estimator {estimator!r}; expected one of {list(ESTIMATOR_NAMES)}")
    # Build the exact documented filename.
    return Path(output_dir) / f"validation_scores_{dataset}_{estimator}.npz"


# Refuse an output directory inside the read-only data/ or models/ trees.
def assert_output_dir_allowed(output_dir):
    # Resolve the requested directory so relative paths cannot escape the check.
    resolved = Path(output_dir).resolve()
    # Compare it with the two protected repository roots.
    for protected_name in ("data", "models"):
        # Resolve the protected root once.
        protected = (REPO_ROOT / protected_name).resolve()
        # Refuse the protected root itself and anything inside it.
        if resolved == protected or protected in resolved.parents:
            # Explain why the output location is refused.
            raise ValueError(f"refusing to write inside {protected_name}/: {resolved}")


# Check the frame and scores and build the exact arrays that the npz file must hold.
def build_validation_arrays(
    frame,
    scores,
    dataset,
    expected_rows=None,
    expected_positives=None,
):
    # Read the frozen contract for this dataset.
    spec = dataset_spec(dataset)
    # Require every needed column before any array is built.
    missing = [name for name in spec.columns if name != "score" and name not in frame.columns]
    # Refuse a frame that cannot satisfy the saved schema.
    if missing:
        # Report the missing columns explicitly.
        raise ValueError(f"{dataset} frame is missing required columns: {missing}")
    # Read scores as float64 so the npz dtype matches the saved test files.
    score_values = np.asarray(scores, dtype=np.float64)
    # Require one score per frame row.
    if score_values.ndim != 1 or score_values.size != len(frame):
        # Report the alignment problem before anything is written.
        raise ValueError(
            f"{dataset} score length {score_values.size} does not match frame rows {len(frame)}"
        )
    # Require every score to be finite so later metrics cannot inherit NaN or infinity.
    if not bool(np.isfinite(score_values).all()):
        # Report how many scores are unusable.
        bad = int((~np.isfinite(score_values)).sum())
        # Refuse the file rather than saving an unusable score vector.
        raise ValueError(f"{dataset} has {bad} non-finite scores")
    # Read the row count that the caller expects, defaulting to the recorded count.
    want_rows = int(spec.expected_rows if expected_rows is None else expected_rows)
    # Refuse a frame that is not the recorded validation window size.
    if len(frame) != want_rows:
        # Report both counts so the drift is visible.
        raise ValueError(f"{dataset} row count {len(frame)} does not match expected {want_rows}")
    # Read steps as int64 to match the saved test files.
    step_values = frame["step"].to_numpy(dtype=np.int64)
    # Read the inclusive validation bounds.
    validation_low, validation_high = spec.validation_steps
    # Refuse any row before the frozen validation window.
    if int(step_values.min()) < int(validation_low):
        # Report the earliest offending step.
        raise ValueError(f"{dataset} has step {int(step_values.min())} before validation window")
    # Refuse any row after the frozen validation window, which excludes the test future.
    if int(step_values.max()) > int(validation_high):
        # Report the latest offending step.
        raise ValueError(f"{dataset} has step {int(step_values.max())} beyond validation window")
    # Read labels as int64 to match the saved test files.
    label_values = frame["label"].to_numpy(dtype=np.int64)
    # Require the binary label contract.
    if not bool(np.isin(label_values, (0, 1)).all()):
        # Report the invalid labels rather than guessing their meaning.
        raise ValueError(f"{dataset} labels must be binary 0/1")
    # Use the explicit positive count, or the recorded count only for a full recorded run.
    want_positives = expected_positives
    # Default to the recorded count when the caller did not downsize the expected row count.
    if want_positives is None and expected_rows is None:
        # Apply the frozen positive count to the real validation window.
        want_positives = spec.expected_positives
    # Refuse a frame whose positive count does not match the required value.
    if want_positives is not None and int(label_values.sum()) != int(want_positives):
        # Report both counts so a join drift is visible.
        raise ValueError(
            f"{dataset} positives {int(label_values.sum())} do not match expected {want_positives}"
        )
    # Refuse an IEEE-CIS frame that still carries a non-validation window label.
    if "window" in frame.columns and not bool((frame["window"] == "validation").all()):
        # Report the unexpected window values.
        raise ValueError(f"{dataset} contains non-validation window rows")
    # Build the payload in the frozen column order.
    arrays = {}
    # Copy the join key or keys that this dataset's saved files carry.
    for name in ("TransactionID", "event_sequence"):
        # Copy only keys present in the frozen schema.
        if name in spec.columns:
            # Store the key as int64.
            arrays[name] = frame[name].to_numpy(dtype=np.int64)
    # Store the validated step column.
    arrays["step"] = step_values
    # Store the validated label column.
    arrays["label"] = label_values
    # Store the validated finite score column.
    arrays["score"] = score_values
    # Return the checked arrays.
    return arrays


# Score a matrix with the positive-class column exactly as the saved test files did.
def predict_positive_scores(model, matrix):
    # Require the supervised probability interface used by both frozen estimator types.
    if not hasattr(model, "predict_proba"):
        # Refuse an object that cannot produce the expected positive-class score.
        raise ValueError("estimator has no predict_proba; refusing an unsupervised score path")
    # Read the positive-class probability column.
    scores = np.asarray(model.predict_proba(matrix)[:, 1], dtype=np.float64)
    # Refuse a non-finite score vector rather than saving it.
    if not bool(np.isfinite(scores).all()):
        # Report how many scores are unusable.
        raise ValueError(f"estimator produced {int((~np.isfinite(scores)).sum())} non-finite scores")
    # Return the finite float64 vector.
    return scores


# Write one checked payload to a compressed npz file.
def save_validation_scores(path, arrays, config=None, estimator=None):
    # Refuse an output location inside the read-only data/ or models/ trees.
    assert_output_dir_allowed(Path(path).parent)
    # Resolve the target path.
    target = Path(path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Build the payload from the checked arrays.
    payload = dict(arrays)
    # Record the configuration scalar only for files that mirror the IEEE schema.
    if config is not None:
        # Store the configuration name as a scalar string.
        payload["config"] = np.asarray(str(config))
    # Record the estimator scalar only for files that mirror the IEEE schema.
    if estimator is not None:
        # Store the estimator name as a scalar string.
        payload["estimator"] = np.asarray(str(estimator))
    # Write the compressed archive without pickle.
    np.savez_compressed(target, **payload)
    # Return the resolved path for reporting.
    return target


# Read frozen feature lists from the Model A final and dev records and require agreement.
def load_model_a_frozen_features():
    # Read the final results that produced the saved test scores.
    final = load_json(MODEL_A_FINAL_RESULTS_PATH)
    # Read the dev selection that the final run rechecked.
    dev = load_json(MODEL_A_DEV_SELECTION_PATH)
    # Read the final feature list in its frozen manifest order.
    final_features = [str(name) for name in final["features"]]
    # Read the dev feature list for the agreement check.
    dev_features = [str(name) for name in dev["features"]]
    # Refuse a feature contract that changed between dev and final.
    if final_features != dev_features:
        # Explain which artifact disagrees.
        raise RuntimeError("Model A dev and final feature lists differ")
    # Load the frozen feature tables to confirm the manifest still defines these names.
    _, manifest, feature_columns = load_model_a_feature_tables(MODEL_A_FEATURE_DIR)
    # Refuse any frozen feature that is no longer in the manifest.
    if not set(final_features).issubset(set(feature_columns)):
        # Report the names that disappeared.
        missing = sorted(set(final_features).difference(feature_columns))
        # Stop rather than score with a drifted table.
        raise RuntimeError(f"Model A frozen features missing from manifest: {missing}")
    # Return the frozen feature order and the final payload.
    return final_features, final


# Read only the Model A validation labels and merge them onto the frozen feature rows.
def load_model_a_validation_frame():
    # Read the frozen feature tables once.
    features, _, _ = load_model_a_feature_tables(MODEL_A_FEATURE_DIR)
    # Read the frozen validation bounds.
    validation_low, validation_high = MODEL_A_SPEC.validation_steps
    # Track the raw row offset so event_sequence still matches the zero-based raw index.
    offset = 0
    # Collect only validation rows from every chunk.
    chunks = []
    # Read the raw PaySim columns needed for labels and window selection.
    for chunk in pd.read_csv(
        MODEL_A_RAW_PATH,
        usecols=["step", "type", "isFraud"],
        chunksize=LABEL_CHUNK_ROWS,
    ):
        # Recreate the zero-based raw row index for this chunk.
        chunk.insert(0, "event_sequence", np.arange(offset, offset + len(chunk), dtype=np.int64))
        # Advance the offset for the next chunk.
        offset += len(chunk)
        # Keep only the protocol transaction types and the validation steps.
        keep = (
            chunk["type"].isin(MODEL_A_TYPES)
            & chunk["step"].between(int(validation_low), int(validation_high))
        )
        # Retain only the rows that belong to the validation window.
        selected = chunk.loc[keep, ["event_sequence", "step", "isFraud"]].copy()
        # Skip a chunk with no validation row.
        if selected.empty:
            # Continue without retaining anything.
            continue
        # Keep this chunk's validation rows.
        chunks.append(selected)
    # Refuse a raw read that produced no validation row.
    if not chunks:
        # Explain that the validation window could not be built.
        raise RuntimeError("Model A validation window produced no raw labels")
    # Combine the validation-only chunks.
    labels = pd.concat(chunks, ignore_index=True)
    # Rename the raw target to the common label column.
    labels = labels.rename(columns={"isFraud": "label"})
    # Require one label per event before merging.
    if not bool(labels["event_sequence"].is_unique):
        # Refuse duplicated raw keys.
        raise RuntimeError("Model A validation labels have duplicate event_sequence values")
    # Keep the feature rows that match the validation labels only.
    kept_features = features.loc[features["event_sequence"].isin(labels["event_sequence"])]
    # Join the labels and their frozen steps onto those feature rows.
    merged = kept_features.merge(
        labels[["event_sequence", "step", "label"]],
        on="event_sequence",
        how="inner",
        validate="one_to_one",
    )
    # Require every validation label to receive exactly one feature row.
    if len(merged) != len(labels):
        # Report the join mismatch before scoring.
        raise RuntimeError(
            f"Model A validation join mismatch: labels={len(labels)} merged={len(merged)}"
        )
    # Attach the validation window label so the guard can check it.
    merged["window"] = "validation"
    # Return the validation-only frame.
    return merged.reset_index(drop=True)


# Read only the IEEE-CIS validation labels and merge them onto the frozen primary features.
def load_ieee_validation_frame():
    # Load the frozen primary feature tables.
    features, _, feature_names = load_ieee_cis_features("primary")
    # Load only the validation labels behind the existing guard; test rows are never retained.
    labels = load_ieee_cis_labels(windows=("validation",), allow_test=False)
    # Join the validation labels onto the feature rows.
    merged = features.merge(
        labels,
        on="TransactionID",
        how="inner",
        validate="one_to_one",
    )
    # Require every validation label to receive exactly one feature row.
    if len(merged) != len(labels):
        # Report the join mismatch before scoring.
        raise RuntimeError(
            f"IEEE-CIS validation join mismatch: labels={len(labels)} merged={len(merged)}"
        )
    # Return the validation-only frame and the manifest feature names.
    return merged.reset_index(drop=True), feature_names


# Read both frozen IEEE-CIS feature records and require the same frozen feature order.
def load_ieee_frozen_features():
    # Read the XGBoost freeze record.
    xgboost_record = load_json(IEEE_PRIMARY_DIR / "frozen_xgboost.json")
    # Read the logistic freeze record.
    logistic_record = load_json(IEEE_PRIMARY_DIR / "frozen_logistic.json")
    # Read the XGBoost feature order.
    xgboost_features = [str(name) for name in xgboost_record["features"]]
    # Read the logistic feature order.
    logistic_features = [str(name) for name in logistic_record["features"]]
    # Refuse a split feature contract before scoring either estimator.
    if xgboost_features != logistic_features:
        # Explain which records disagree.
        raise RuntimeError("IEEE-CIS primary frozen feature orders differ between estimators")
    # Return the shared feature order and both records.
    return xgboost_features, xgboost_record, logistic_record


# Score one dataset and estimator, then write the checked validation score file.
def score_one_dataset(dataset, estimator, output_dir):
    # Read the frozen contract for the requested dataset.
    spec = dataset_spec(dataset)
    # Branch on the dataset loader that mirrors the original scoring path.
    if dataset == "model_a":
        # Load the validation-only Model A frame.
        frame = load_model_a_validation_frame()
        # Read the frozen feature order and final results.
        features, final = load_model_a_frozen_features()
        # Load the frozen estimator that produced the saved test scores.
        model = joblib.load(MODEL_A_ARTIFACT_DIR / f"final_{estimator}.joblib")
        # Build the float32 matrix with the frozen feature order.
        matrix = model_a_feature_matrix(frame, features)
        # Read the frozen threshold used by the saved test scores.
        threshold = float(final["estimators"][estimator]["threshold"])
        # Mirror the Model A test-file schema without metadata scalars.
        metadata = {}
    else:
        # Load the validation-only IEEE-CIS frame.
        frame, manifest_features = load_ieee_validation_frame()
        # Read the frozen feature order and both freeze records.
        features, xgboost_record, logistic_record = load_ieee_frozen_features()
        # Refuse a frozen feature order that is not in the manifest.
        if not set(features).issubset(set(manifest_features)):
            # Report the names that disappeared.
            missing = sorted(set(features).difference(manifest_features))
            # Stop rather than score with a drifted table.
            raise RuntimeError(f"IEEE-CIS frozen features missing from manifest: {missing}")
        # Load the frozen estimator that produced the saved test scores.
        model = joblib.load(IEEE_PRIMARY_DIR / f"frozen_{estimator}.joblib")
        # Build the float32 matrix with the frozen feature order.
        matrix = ieee_feature_matrix(frame, features)
        # Read the frozen threshold from the matching freeze record.
        record = xgboost_record if estimator == "xgboost" else logistic_record
        # Store the threshold for the reproduction check.
        threshold = float(record["threshold"])
        # Mirror the IEEE test-file metadata scalars.
        metadata = {"config": "primary", "estimator": estimator}
    # Score validation rows with the positive-class column only.
    scores = predict_positive_scores(model, matrix)
    # Build the checked payload with the recorded row and positive counts.
    arrays = build_validation_arrays(
        frame,
        scores,
        dataset,
        expected_rows=spec.expected_rows,
        expected_positives=spec.expected_positives,
    )
    # Resolve the required output path.
    path = validation_scores_path(output_dir, dataset, estimator)
    # Write the checked payload with only the metadata that matches the saved schema.
    save_validation_scores(path, arrays, **metadata)
    # Compute precision at the frozen threshold for the reproduction check printout.
    metrics = binary_metrics(frame["label"].to_numpy(dtype=int), scores, threshold)
    # Report the saved file and its evidence line.
    print(
        f"[policy-study] {dataset}/{estimator}: rows={len(frame):,} "
        f"positives={int(frame['label'].sum()):,} threshold={threshold:.6f} "
        f"precision={metrics['precision_at_threshold']:.6f} -> {path}"
    )
    # Return a small record for the caller.
    return {
        "dataset": dataset,
        "estimator": estimator,
        "path": str(path),
        "rows": int(len(frame)),
        "positives": int(frame["label"].sum()),
        "threshold": float(threshold),
        "precision_at_threshold": float(metrics["precision_at_threshold"]),
    }


# Score every requested dataset and estimator in a stable order.
def run(datasets, estimators, output_dir):
    # Refuse an output location inside the read-only data/ or models/ trees.
    assert_output_dir_allowed(output_dir)
    # Prepare the per-file records.
    results = []
    # Walk the requested datasets in order.
    for dataset in datasets:
        # Walk the requested estimators in order.
        for estimator in estimators:
            # Score and save one file.
            results.append(score_one_dataset(dataset, estimator, output_dir))
    # Return every result record.
    return results


# Parse the command line and run the requested files.
def main():
    # Build the command line.
    parser = argparse.ArgumentParser(description="Save validation scores for the policy study.")
    # Allow a dataset subset while keeping the same frozen contracts.
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=list(DATASET_NAMES))
    # Allow an estimator subset while keeping the same frozen contracts.
    parser.add_argument("--estimators", nargs="+", choices=ESTIMATOR_NAMES, default=list(ESTIMATOR_NAMES))
    # Allow an explicit output directory that is still checked against data/ and models/.
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    # Parse the arguments.
    args = parser.parse_args()
    # Run every requested dataset and estimator.
    run(
        # Deduplicate the requested dataset order.
        list(dict.fromkeys(args.datasets)),
        # Deduplicate the requested estimator order.
        list(dict.fromkeys(args.estimators)),
        # Resolve the requested output directory.
        Path(args.output_dir),
    )


# Guard the command-line entry point.
if __name__ == "__main__":
    # Run the requested validation scoring.
    main()
