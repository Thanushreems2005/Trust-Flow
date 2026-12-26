# Purpose: Run the pre-registered A19 Elliptic graph-structure study once and write aggregate-only JSON.
# Inputs: Read-only Elliptic CSVs under data/external/elliptic and frozen Model A dev_selection params.
# Outputs: One aggregate-only docs/elliptic-raw.json with metrics, bootstrap summaries, verdicts, and frozen hash guards.
# How to run: .venv\Scripts\python.exe -m src.elliptic.step_run_elliptic
# Used by: The future A19b one-shot study run; A19a does not execute this module.

# Use argparse to expose optional read-only data and single output paths.
import argparse

# Use json to serialize aggregate results with explicit non-finite handling.
import json

# Use math to detect non-finite metric values before JSON serialization.
import math

# Resolve output, data, and frozen-params paths with pathlib.
from pathlib import Path

# Use numpy for labels, split masks, and array indexing.
import numpy as np

# Use pandas for the node frame passed to structural feature computation.
import pandas as pd

# Import loader guards and frozen parameter loading.
from src.elliptic.loader import (
    DEFAULT_DEV_SELECTION_PATH,
    DEFAULT_ELLIPTIC_DATA_DIR,
    assert_development_steps,
    encode_binary_labels,
    load_elliptic_data as _loader_load_elliptic_data,
    load_frozen_xgboost_params,
    select_split_indices,
    validate_dataset,
    verify_frozen_artifacts,
)

# Import same-step structural feature computation.
from src.elliptic.structural import compute_structural_features

# Import study helpers for feature matrices, frozen model families, metrics, bootstrap, and verdict.
from src.elliptic.study import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EXPLORATORY_WINDOWS,
    FEATURE_SET_KEYS,
    MODEL_NAMES,
    build_feature_matrices,
    choose_validation_threshold,
    compute_binary_metrics,
    decide_graph_verdict,
    fit_logistic,
    fit_xgboost,
    paired_step_bootstrap,
    predict_scores,
)

# Fix the one-shot aggregate output path pre-registered in docs/elliptic-spec.md.
DEFAULT_OUTPUT_PATH = Path("docs/elliptic-raw.json")

# Fix the maximum allowed list length in the aggregate-only JSON output.
MAX_LIST_LENGTH = 1000


# Refuse to overwrite or rerun when the one-shot raw output already exists.
def assert_output_absent(output_path=DEFAULT_OUTPUT_PATH):
    # Resolve the output path for the existence guard.
    target = Path(output_path)
    # Refuse any existing output file before loading data or models.
    if target.exists():
        # Report the one-shot guard condition without touching the file.
        raise RuntimeError(
            f"one-shot guard refused: output already exists: {target}"
        )
    # Return None when the output path is absent.
    return None


# Refuse aggregate-only output containing any list longer than 1,000 elements.
def assert_aggregates_only(value, path="root"):
    # Recurse into dictionaries so nested lists are also checked.
    if isinstance(value, dict):
        # Walk every key and nested value.
        for key, nested in value.items():
            # Validate each nested value and report its path on failure.
            assert_aggregates_only(nested, f"{path}.{key}")
        # Return None after all nested values pass.
        return None
    # Recurse into lists and tuples after checking their length.
    if isinstance(value, (list, tuple)):
        # Refuse any list longer than the pre-registered aggregate-only limit.
        if len(value) > MAX_LIST_LENGTH:
            # Report the offending path and length without printing values.
            raise ValueError(
                f"aggregate-only output list at {path} has length {len(value)} > {MAX_LIST_LENGTH}"
            )
        # Validate every element inside the allowed-length list.
        for index, element in enumerate(value):
            # Pass the indexed path for any nested violation.
            assert_aggregates_only(element, f"{path}[{index}]")
        # Return None after all list elements pass.
        return None
    # Return None for scalar values.
    return None


# Wrap the read-only Elliptic loader so tests can assert guard ordering with a mock.
def load_elliptic_data(data_dir=DEFAULT_ELLIPTIC_DATA_DIR):
    # Delegate to the validating loader without writing any data file.
    return _loader_load_elliptic_data(data_dir)


# Convert numpy scalars and non-finite floats into strict JSON-serializable values.
def _json_safe(value):
    # Recurse into dictionaries with string keys.
    if isinstance(value, dict):
        # Preserve every aggregate field in deterministic insertion order.
        return {str(key): _json_safe(nested) for key, nested in value.items()}
    # Recurse into lists and tuples as JSON arrays.
    if isinstance(value, (list, tuple)):
        # Convert each element recursively.
        return [_json_safe(element) for element in value]
    # Convert numpy booleans to plain booleans.
    if isinstance(value, (bool, np.bool_)):
        # Return the plain boolean value.
        return bool(value)
    # Convert numpy integers to plain integers.
    if isinstance(value, (int, np.integer)):
        # Return the plain integer value.
        return int(value)
    # Convert floats and numpy floats while mapping non-finite values to null.
    if isinstance(value, (float, np.floating)):
        # Read the float value.
        number = float(value)
        # Use null for non-finite metrics so strict JSON stays valid.
        return number if math.isfinite(number) else None
    # Return strings and null values unchanged.
    if value is None or isinstance(value, str):
        # Return the scalar unchanged.
        return value
    # Refuse unexpected object types so no row data can enter the aggregate output.
    raise TypeError(f"unsupported aggregate output type: {type(value).__name__}")


# Compute summary metrics and counts for one split from labelled rows only.
def _split_counts(labels, indices, labelled_mask):
    # Select the labelled rows belonging to this split.
    selected = indices[labelled_mask[indices]]
    # Read binary labels for those labelled rows.
    y = labels[selected].astype(int)
    # Count all rows in the split including unknown nodes.
    rows = int(len(indices))
    # Count rows that carry illicit or licit labels.
    labelled_rows = int(len(selected))
    # Count illicit positive rows.
    positives = int(y.sum())
    # Return only aggregate counts, never node identifiers.
    return {
        "rows": rows,
        "labelled_rows": labelled_rows,
        "positives": positives,
    }


# Deliver score pairs that form a selected paired contrast for one model family.
def _paired_summary(y_true, scores_a, scores_b, steps):
    # Call the pre-registered paired whole-step bootstrap with fixed draws and seed.
    return paired_step_bootstrap(
        y_true,
        scores_a,
        scores_b,
        steps,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )


# Execute the full pre-registered study once and write aggregate-only JSON.
def run_study(
    output_path=DEFAULT_OUTPUT_PATH,
    data_dir=DEFAULT_ELLIPTIC_DATA_DIR,
    dev_selection_path=DEFAULT_DEV_SELECTION_PATH,
):
    # Resolve the single output path before any data loading.
    target = Path(output_path)
    # Apply the one-shot guard before hashing, loading, or fitting anything.
    assert_output_absent(target)
    # Verify frozen model artifact hashes before the run for the before/after guard.
    hashes_before = verify_frozen_artifacts()
    # Read the exact frozen Model A XGBoost params without tuning.
    xgboost_params = load_frozen_xgboost_params(dev_selection_path)
    # Load and validate the read-only Elliptic tables once.
    features, classes, edges = load_elliptic_data(data_dir)
    # Assert the cross-file schema and id contract again before use.
    validate_dataset(features, classes, edges)
    # Normalise node identifiers to int64 keys for deterministic joins.
    feature_ids = features.iloc[:, 0].astype(np.int64).to_numpy()
    # Read all integer time steps in feature row order.
    steps = features.iloc[:, 1].astype(int).to_numpy(dtype=int)
    # Read the per-node class code strings without modifying the class file.
    class_ids = classes["txId"].astype(np.int64).to_numpy()
    # Encode illicit as 1, licit as 0, and unknown as unscored NaN.
    encoded = encode_binary_labels(classes)
    # Build the label lookup by normalised node id.
    label_lookup = dict(
        zip(class_ids.tolist(), encoded["label"].to_numpy(dtype=float).tolist())
    )
    # Build the labelled-node lookup by normalised node id.
    labelled_lookup = dict(
        zip(
            class_ids.tolist(),
            encoded["is_labelled"].to_numpy(dtype=bool).tolist(),
        )
    )
    # Align binary labels to the feature-table row order.
    labels = np.asarray([label_lookup[int(node)] for node in feature_ids], dtype=float)
    # Align labelled masks to the feature-table row order.
    labelled = np.asarray(
        [bool(labelled_lookup[int(node)]) for node in feature_ids], dtype=bool
    )
    # Build a minimal node frame with no class column for structural feature computation.
    nodes = pd.DataFrame({"txId": feature_ids, "time_step": steps})
    # Compute all six same-step structural features using unknown nodes as graph structure too.
    structural = compute_structural_features(nodes, edges)
    # Build the four pre-registered feature matrices and their feature names.
    matrices, feature_names = build_feature_matrices(features, structural)
    # Select labelled training rows from steps 1-29.
    train_indices = np.asarray(select_split_indices(steps, "train"), dtype=int)
    # Assert training rows contain no test-window steps.
    assert_development_steps(steps[train_indices], "train")
    # Select labelled validation rows from steps 30-34.
    validation_indices = np.asarray(select_split_indices(steps, "validation"), dtype=int)
    # Assert validation rows contain no test-window steps.
    assert_development_steps(steps[validation_indices], "validation")
    # Keep only labelled training rows for fitting and threshold-independent model work.
    train_labelled = train_indices[labelled[train_indices]]
    # Keep only labelled validation rows for threshold selection.
    validation_labelled = validation_indices[labelled[validation_indices]]
    # Read binary training labels for the labelled training rows only.
    y_train = labels[train_labelled].astype(int)
    # Read binary validation labels for the labelled validation rows only.
    y_val = labels[validation_labelled].astype(int)
    # Refuse a training split lacking either class.
    if np.unique(y_train).size < 2:
        # Report the invalid training split.
        raise RuntimeError("training split must contain both illicit and licit labels")
    # Refuse a validation split lacking either class.
    if np.unique(y_val).size < 2:
        # Report the invalid validation split.
        raise RuntimeError("validation split must contain both illicit and licit labels")
    # Store fitted models in memory only for final test scoring.
    fitted_models = {}
    # Store validation thresholds keyed by model family and feature-set key.
    thresholds = {}
    # Store aggregate validation results keyed by model family and feature-set key.
    validation_results = {}
    # Fit and validate every model family and feature set using development steps only.
    for model_name in MODEL_NAMES:
        # Initialise the aggregate validation block for this model family.
        validation_results[model_name] = {}
        # Initialise the threshold block for this model family.
        thresholds[model_name] = {}
        # Walk the four pre-registered feature sets.
        for feature_key in FEATURE_SET_KEYS:
            # Select the labelled training feature matrix for this feature set.
            x_train = matrices[feature_key][train_labelled]
            # Fit the model family with frozen settings or fixed logistic C=0.1.
            if model_name == "xgboost":
                # Fit XGBoost with frozen Model A params and training-only positive weight.
                model = fit_xgboost(xgboost_params, x_train, y_train)
            else:
                # Fit the fixed median-fill, standardisation, and logistic pipeline.
                model = fit_logistic(x_train, y_train)
            # Keep the fitted model in memory only for the final test stage.
            fitted_models[(model_name, feature_key)] = model
            # Score the labelled validation rows with the fitted model.
            validation_scores = predict_scores(
                model, matrices[feature_key][validation_labelled]
            )
            # Choose the threshold maximizing validation recall at precision >= 0.50.
            threshold, rule = choose_validation_threshold(y_val, validation_scores)
            # Record the threshold chosen without test-step access.
            thresholds[model_name][feature_key] = float(threshold)
            # Compute validation metrics at the chosen threshold.
            validation_metrics = compute_binary_metrics(
                y_val, validation_scores, threshold
            )
            # Store validation thresholds, rule, and aggregate metrics.
            validation_results[model_name][feature_key] = {
                "threshold": float(threshold),
                "rule": rule,
                "metrics": validation_metrics,
            }
    # Enter the explicit final scoring stage only after all models and thresholds are frozen.
    final_stage = True
    # Select test rows steps 35-49 only inside the final scoring stage.
    test_indices = np.asarray(
        select_split_indices(steps, "test", final_stage=final_stage), dtype=int
    )
    # Keep only labelled test rows for the single final scoring pass.
    test_labelled = test_indices[labelled[test_indices]]
    # Read binary test labels for labelled test rows only.
    y_test = labels[test_labelled].astype(int)
    # Read test time steps in the labelled test row order for whole-step bootstrap.
    test_steps = steps[test_labelled]
    # Refuse a test split lacking either class.
    if np.unique(y_test).size < 2:
        # Report the invalid test split.
        raise RuntimeError("test split must contain both illicit and licit labels")
    # Store aggregate test results keyed by model family and feature-set key.
    test_results = {model_name: {} for model_name in MODEL_NAMES}
    # Store aggregate exploratory subwindow results keyed by model family and feature-set key.
    exploratory_results = {model_name: {} for model_name in MODEL_NAMES}
    # Keep test scores in memory only for the paired step bootstrap.
    test_scores = {model_name: {} for model_name in MODEL_NAMES}
    # Score each frozen model exactly once on the labelled test rows.
    for model_name in MODEL_NAMES:
        # Walk the four feature sets for this model family.
        for feature_key in FEATURE_SET_KEYS:
            # Retrieve the frozen-validation model fitted on training rows only.
            model = fitted_models[(model_name, feature_key)]
            # Score the labelled test rows once with the fixed validation threshold.
            scores = predict_scores(model, matrices[feature_key][test_labelled])
            # Keep the test scores in memory only for bootstrap resampling.
            test_scores[model_name][feature_key] = scores
            # Read the validation-selected threshold frozen before test scoring.
            threshold = thresholds[model_name][feature_key]
            # Compute aggregate test metrics at the frozen threshold.
            test_metrics = compute_binary_metrics(y_test, scores, threshold)
            # Store the model's threshold and test metrics.
            test_results[model_name][feature_key] = {
                "threshold": float(threshold),
                "metrics": test_metrics,
            }
            # Compute the two labelled exploratory test subwindows with no verdict.
            window_results = {}
            # Walk the pre-registered exploratory split points 35-42 and 43-49.
            for window_name, (lower, upper) in EXPLORATORY_WINDOWS.items():
                # Build the exploratory subwindow mask inside labelled test rows.
                window_mask = (test_steps >= lower) & (test_steps <= upper)
                # Compute aggregate metrics using the same frozen threshold.
                window_results[window_name] = {
                    "label": "exploratory",
                    "steps": [int(lower), int(upper)],
                    "rows": int(window_mask.sum()),
                    "metrics": compute_binary_metrics(
                        y_test[window_mask], scores[window_mask], threshold
                    ),
                }
            # Store the labelled exploratory results separately from the confirmatory test result.
            exploratory_results[model_name][feature_key] = window_results
    # Store paired whole-step bootstrap results for the two pre-registered contrasts.
    paired_differences = {}
    # Walk both model families for paired contrasts.
    for model_name in MODEL_NAMES:
        # Compute (b)-(a) with identical whole-step draws for both members.
        b_minus_a = _paired_summary(
            y_test,
            test_scores[model_name]["b"],
            test_scores[model_name]["a"],
            test_steps,
        )
        # Compute (d)-(c) with identical whole-step draws for both members.
        d_minus_c = _paired_summary(
            y_test,
            test_scores[model_name]["d"],
            test_scores[model_name]["c"],
            test_steps,
        )
        # Record both paired contrast summaries for this model family.
        paired_differences[model_name] = {
            "b_minus_a": b_minus_a,
            "d_minus_c": d_minus_c,
        }
    # Apply the fixed SUPPORTED / NOT SUPPORTED rule to both models and contrasts.
    verdict = decide_graph_verdict(paired_differences)
    # Read class-code counts as aggregate integers only.
    class_counts = (
        classes["class"].astype(str).value_counts().sort_index().to_dict()
    )
    # Remove test-step rows from all earlier calculations by only reading test indices now.
    test_counts = _split_counts(labels, test_indices, labelled)
    # Build split counts for train, validation, and test labelled rows only.
    split_counts = {
        "train": _split_counts(labels, train_indices, labelled),
        "validation": _split_counts(labels, validation_indices, labelled),
        "test": test_counts,
    }
    # Count labelled exploratory window rows from the labelled test steps only.
    split_counts["exploratory_steps_35_42"] = {
        "steps": [35, 42],
        "labelled_rows": int(np.sum((test_steps >= 35) & (test_steps <= 42))),
    }
    # Count the second labelled exploratory window rows.
    split_counts["exploratory_steps_43_49"] = {
        "steps": [43, 49],
        "labelled_rows": int(np.sum((test_steps >= 43) & (test_steps <= 49))),
    }
    # Verify frozen hashes after all model fitting and scoring and before writing output.
    hashes_after = verify_frozen_artifacts()
    # Refuse any frozen artifact change between before and after checks.
    if hashes_after != hashes_before:
        # Report the hash guard failure.
        raise RuntimeError("frozen artifact hashes changed during the study run")
    # Build the aggregate-only output payload with no row-level data.
    payload = {
        "study": "A19 Elliptic graph-structure study",
        "spec_path": "docs/elliptic-spec.md",
        "status": "one-shot pre-registered study output",
        "dataset": {
            "feature_columns": int(features.shape[1]),
            "node_rows": int(features.shape[0]),
            "edge_rows": int(edges.shape[0]),
            "class_codes": sorted(str(code) for code in class_counts.keys()),
            "class_counts": {
                str(code): int(count) for code, count in class_counts.items()
            },
            "time_step_bounds": {"min": int(steps.min()), "max": int(steps.max())},
        },
        "feature_sets": {
            feature_key: {
                "width": int(matrices[feature_key].shape[1]),
                "names": list(feature_names[feature_key]),
            }
            for feature_key in FEATURE_SET_KEYS
        },
        "splits": {
            "train": {"steps": [1, 29], "counts": split_counts["train"]},
            "validation": {"steps": [30, 34], "counts": split_counts["validation"]},
            "test": {"steps": [35, 49], "counts": split_counts["test"]},
            "exploratory": {
                "label": "exploratory",
                "steps_35_42": split_counts["exploratory_steps_35_42"],
                "steps_43_49": split_counts["exploratory_steps_43_49"],
            },
        },
        "frozen_xgboost_params": dict(xgboost_params),
        "validation": validation_results,
        "test": test_results,
        "exploratory_test_windows": exploratory_results,
        "bootstrap": {
            "unit": "whole_time_step",
            "resamples": int(BOOTSTRAP_RESAMPLES),
            "seed": int(BOOTSTRAP_SEED),
            "paired_differences": paired_differences,
        },
        "verdict": verdict,
        "frozen_artifact_hashes_before": hashes_before,
        "frozen_artifact_hashes_after": hashes_after,
        "limits": [
            "Elliptic features are anonymised; feature semantics are not interpreted.",
            "Nodes are transactions, not accounts; no account-level policy claim follows.",
            "Structural features use same-step edges only and ignore cross-step edges.",
            "The test window has 15 time steps, so whole-step bootstrap resolution is limited.",
        ],
    }
    # Convert numpy values and non-finite floats to strict JSON values.
    safe_payload = _json_safe(payload)
    # Refuse any list longer than 1,000 before writing the aggregate-only output.
    assert_aggregates_only(safe_payload)
    # Re-check the one-shot guard immediately before creating the output file.
    assert_output_absent(target)
    # Ensure the output parent directory exists without touching data or models.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Create the output exclusively so a concurrent or existing file is never overwritten.
    try:
        # Open in exclusive text mode to enforce the one-shot contract atomically.
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            # Serialize strict JSON with no large or row-level arrays.
            json.dump(safe_payload, handle, indent=2, allow_nan=False)
            # End the JSON document with one newline.
            handle.write("\n")
    except FileExistsError as error:
        # Convert an exclusive-create race into the same one-shot refusal error.
        raise RuntimeError(
            f"one-shot guard refused: output already exists: {target}"
        ) from error
    # Return the aggregate payload for callers that want a summary in memory.
    return safe_payload


# Parse optional single-run paths and invoke the one-shot study.
def main(argv=None):
    # Build an argument parser with pre-registered defaults.
    parser = argparse.ArgumentParser(
        description="Run the A19 Elliptic graph-structure study once."
    )
    # Allow overriding only the single output path.
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    # Allow overriding the read-only data directory.
    parser.add_argument("--data-dir", default=str(DEFAULT_ELLIPTIC_DATA_DIR))
    # Allow overriding the frozen Model A selection path read-only.
    parser.add_argument("--dev-selection", default=str(DEFAULT_DEV_SELECTION_PATH))
    # Parse the supplied command-line arguments.
    args = parser.parse_args(argv)
    # Invoke the one-shot runner with the parsed paths.
    payload = run_study(
        output_path=Path(args.output),
        data_dir=Path(args.data_dir),
        dev_selection_path=Path(args.dev_selection),
    )
    # Print only aggregate verdict and counts, never row data or identifiers.
    print(
        json.dumps(
            {
                "output": str(args.output),
                "verdict": payload["verdict"]["label"],
                "node_rows": payload["dataset"]["node_rows"],
                "edge_rows": payload["dataset"]["edge_rows"],
            },
            sort_keys=True,
        )
    )
    # Return zero on a successful one-shot run.
    return 0


# Run the CLI only when invoked as a module script.
if __name__ == "__main__":
    # Use the process exit code from main.
    raise SystemExit(main())
