# Purpose: Run the frozen S3b SHAP explanation pass for Model A XGBoost and Model B logistic and write aggregate results.
# Inputs: Frozen feature tables, frozen model artifacts, frozen saved test scores, recorded complete metrics, recorded ablations, and configs/reason_codes.json; all data/ and models/ paths are read-only.
# Outputs: Row-level per-alert reason codes under gitignored artifacts/shap/ plus committed docs/shap-results-raw.json and docs/shap-results.md with no row-level keys.
# How to run: .venv\Scripts\python.exe -m src.models.step_run_shap
# Used by: the S3b SHAP results round, the S4 results review, and the later S5 tier hook.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 hashes before and after the run to prove model artifacts are unchanged.
import hashlib

# Read committed configs and metrics and write the aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Measure single-row explanation latency with a monotonic high-resolution timer.
import time

# Load frozen estimators only; never refit or modify them.
import joblib

# Use numpy for scores, sampling, arrays, and summary timing statistics.
import numpy as np

# Use xgboost's native DMatrix and output_margin for tree additivity checks.
import xgboost as xgb

# Import frozen feature loaders, split helpers, and the feature-matrix builder.
from src.models.step01_load_training_tables import (
    feature_matrix,
    load_model_a,
    load_model_b,
    split_model_a,
    split_model_b,
)

# Import the pure SHAP helpers committed in S3a.
from src.models.shap_explain import (
    LAYER_NAMES,
    assert_no_forbidden_output_fields,
    deterministic_sample,
    layer_totals,
    linear_shap_contributions,
    top_reason_codes,
    tree_shap_contributions,
    validate_reason_codes,
)

# Resolve the repository root as three levels above src/models/step_run_shap.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Point at the committed complete metrics JSON used for alert-count consistency.
COMPLETE_METRICS_PATH = REPO_ROOT / "docs" / "complete-metrics-raw.json"

# Point at the committed reason-code map drafted from docs/feature-spec.md.
REASON_CODES_PATH = REPO_ROOT / "configs" / "reason_codes.json"

# Keep row-level outputs under the gitignored SHAP artifact directory.
ROW_LEVEL_DIR = REPO_ROOT / "artifacts" / "shap"

# Write the committed aggregate JSON here.
RESULTS_RAW_PATH = REPO_ROOT / "docs" / "shap-results-raw.json"

# Write the committed aggregate markdown here.
RESULTS_MD_PATH = REPO_ROOT / "docs" / "shap-results.md"

# Keep the frozen sampling seed from docs/shap-spec.md.
SEED = 2026

# Keep the frozen global-sample size from docs/shap-spec.md.
GLOBAL_SAMPLE_ROWS = 5000

# Keep the frozen Model B linear background size from docs/shap-spec.md.
BACKGROUND_ROWS = 2000

# Keep the frozen saved-score consistency tolerance from docs/shap-spec.md.
SCORE_TOLERANCE = 1e-6

# Keep the frozen tree additivity tolerance from docs/shap-spec.md.
TREE_ADDITIVITY_TOLERANCE = 1e-4

# Keep the frozen linear additivity tolerance from docs/shap-spec.md.
LINEAR_ADDITIVITY_TOLERANCE = 1e-6

# Keep the frozen warm-up count dropped before latency measurement.
TIMING_WARMUP = 50

# Keep the frozen measured single-row call count for latency.
TIMING_MEASURED = 1000

# List keys that may never appear in a committed aggregate JSON payload.
ROW_LEVEL_KEYS = frozenset(
    {
        "event_sequence",
        "step",
        "label",
        "score",
        "TransactionID",
        "nameOrig",
        "nameDest",
    }
)

# Map internal layer names to the short M1-M4 labels used in reports.
LAYER_DISPLAY = {
    "m1_transaction": "M1 transaction",
    "m2_velocity": "M2 velocity",
    "m3_behaviour": "M3 behaviour",
    "m4_graph": "M4 graph",
}

# Record the frozen ablation increments copied from docs/model-results.md.
RECORDED_ABLATIONS = {
    "model_a": {
        "estimator": "XGBoost",
        "rows": {
            "M1": {
                "layers": "M1",
                "features": 6,
                "pr_auc": 0.4659,
                "roc_auc": 0.8831,
                "delta_pr_vs_full": -0.1408,
                "delta_roc_vs_full": -0.0519,
            },
            "M1+M4": {
                "layers": "M1+M4",
                "features": 12,
                "pr_auc": 0.6022,
                "roc_auc": 0.9349,
                "delta_pr_vs_full": -0.0045,
                "delta_roc_vs_full": -0.0001,
            },
            "full": {
                "layers": "M1+M2+M3+M4 (full)",
                "features": 27,
                "pr_auc": 0.6067,
                "roc_auc": 0.9350,
                "delta_pr_vs_full": 0.0000,
                "delta_roc_vs_full": 0.0000,
            },
        },
    },
    "model_b": {
        "estimator": "logistic",
        "rows": {
            "M1": {
                "layers": "M1",
                "features": 9,
                "pr_auc": 0.0064,
                "roc_auc": 0.6062,
                "delta_pr_vs_full": -0.3439,
                "delta_roc_vs_full": -0.2946,
            },
            "M1+M2": {
                "layers": "M1+M2",
                "features": 25,
                "pr_auc": 0.2416,
                "roc_auc": 0.8141,
                "delta_pr_vs_full": -0.1087,
                "delta_roc_vs_full": -0.0867,
            },
            "M1+M2+M3": {
                "layers": "M1+M2+M3",
                "features": 29,
                "pr_auc": 0.3487,
                "roc_auc": 0.9016,
                "delta_pr_vs_full": -0.0016,
                "delta_roc_vs_full": 0.0008,
            },
            "full": {
                "layers": "M1+M2+M3+M4",
                "features": 35,
                "pr_auc": 0.3503,
                "roc_auc": 0.9008,
                "delta_pr_vs_full": 0.0000,
                "delta_roc_vs_full": 0.0000,
            },
        },
    },
}

# Define the two frozen model/estimator runs in scope.
MODEL_CONFIGS = {
    "model_a": {
        "model_label": "Model A",
        "estimator_name": "xgboost",
        "estimator_label": "XGBoost",
        "kind": "tree",
        "artifact_path": REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib",
        "scores_path": REPO_ROOT / "models" / "model_a" / "final_xgboost_test_scores.npz",
        "results_path": REPO_ROOT / "models" / "model_a" / "final_results.json",
        "row_level_path": ROW_LEVEL_DIR / "model_a_xgboost_alert_reasons.jsonl",
        "row_level_relative": "artifacts/shap/model_a_xgboost_alert_reasons.jsonl",
        "ablation_key": "model_a",
    },
    "model_b": {
        "model_label": "Model B",
        "estimator_name": "logistic",
        "estimator_label": "logistic",
        "kind": "linear",
        "artifact_path": REPO_ROOT / "models" / "model_b" / "final_logistic.joblib",
        "scores_path": REPO_ROOT / "models" / "model_b" / "final_logistic_test_scores.npz",
        "results_path": REPO_ROOT / "models" / "model_b" / "final_results.json",
        "row_level_path": ROW_LEVEL_DIR / "model_b_logistic_alert_reasons.jsonl",
        "row_level_relative": "artifacts/shap/model_b_logistic_alert_reasons.jsonl",
        "ablation_key": "model_b",
    },
}


# Format one numeric value compactly for a plain-English reason line.
def _format_value(value):
    # Convert to a plain float so numpy scalars and strings behave predictably.
    number = float(value)
    # Render non-finite values explicitly instead of raising.
    if not np.isfinite(number):
        # Use the standard NaN label for missing values.
        return "NaN"
    # Render whole numbers without a trailing decimal point.
    if number.is_integer():
        # Return the integer text.
        return str(int(number))
    # Format fractional values with six significant digits and trim noise.
    return f"{number:.6g}"


# Convert a numeric value to a JSON-safe float or None for non-finite values.
def _json_number(value):
    # Convert to a plain float first.
    number = float(value)
    # Keep finite values as floats and replace non-finite values with null.
    return number if np.isfinite(number) else None


# Build the plain-English reason line: definition + observed value + sample-median typical value.
def format_reason_line(definition, observed_value, typical_value):
    # Join the three required parts with explicit labels for the observed and typical values.
    return (
        f"{definition} Observed value: {_format_value(observed_value)}; "
        f"typical value (sample median): {_format_value(typical_value)}."
    )


# Require recomputed test scores to match saved scores within the frozen tolerance.
def check_score_consistency(recomputed_scores, saved_scores, tolerance=SCORE_TOLERANCE):
    # Flatten both arrays to 1-D float vectors.
    recomputed = np.asarray(recomputed_scores, dtype=float).reshape(-1)
    # Flatten the saved score vector to the same shape convention.
    saved = np.asarray(saved_scores, dtype=float).reshape(-1)
    # Reject different score lengths before subtracting.
    if recomputed.shape != saved.shape:
        # Report both shapes to make the mismatch actionable.
        raise ValueError(
            f"score length mismatch: recomputed={recomputed.shape} saved={saved.shape}"
        )
    # Reject an empty score vector because consistency is undefined.
    if recomputed.size == 0:
        # Stop the run with a clear message.
        raise ValueError("score consistency check received no rows")
    # Reject any non-finite score so comparisons never silently pass on NaN.
    if not (bool(np.all(np.isfinite(recomputed))) and bool(np.all(np.isfinite(saved)))):
        # Stop the run when either score vector contains NaN or infinity.
        raise ValueError("score consistency check found non-finite scores")
    # Compute the largest absolute difference between recomputed and saved scores.
    max_error = float(np.max(np.abs(recomputed - saved)))
    # Stop the run when the maximum error exceeds the frozen tolerance.
    if max_error > float(tolerance):
        # Report the measured maximum and tolerance for diagnosis.
        raise ValueError(
            f"recomputed scores differ from saved scores by {max_error:.12g} "
            f"(tolerance {float(tolerance):.12g})"
        )
    # Return the measured maximum error for the aggregate report.
    return max_error


# Require the recomputed alert count to equal the recorded TP+FP count.
def check_alert_count(alert_count, expected_count):
    # Convert both counts to plain integers for an exact comparison.
    actual = int(alert_count)
    # Convert the expected recorded count to an integer.
    expected = int(expected_count)
    # Stop the run when the alert count does not match the recorded count.
    if actual != expected:
        # Report both counts for diagnosis.
        raise ValueError(
            f"alert count mismatch: recomputed={actual} recorded_tp_plus_fp={expected}"
        )
    # Return the matched count.
    return actual


# Recursively reject any forbidden row-level key from a committed aggregate payload.
def assert_no_row_level_keys(payload):
    # Walk dictionaries and lists with a small recursive helper.
    def _walk(node):
        # Inspect dictionary keys at this level.
        if isinstance(node, dict):
            # Find forbidden row-level keys present in this mapping.
            found = [key for key in node.keys() if str(key) in ROW_LEVEL_KEYS]
            # Stop when any forbidden key is present.
            if found:
                # Report the offending keys.
                raise ValueError(f"row-level keys present in aggregate output: {found}")
            # Continue into every nested value.
            for value in node.values():
                # Recurse into the child value.
                _walk(value)
        # Inspect every item in a list or tuple.
        elif isinstance(node, (list, tuple)):
            # Walk each child item.
            for item in node:
                # Recurse into the child item.
                _walk(item)
    # Start the recursive walk at the payload root.
    _walk(payload)
    # Return None when the payload is clean.
    return None


# Read one committed JSON file.
def _load_json(path):
    # Open the file as UTF-8 text.
    with Path(path).open("r", encoding="utf-8") as handle:
        # Decode and return the JSON payload.
        return json.load(handle)


# Write one deterministic JSON file without NaN tokens.
def _write_json(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Ensure the parent directory exists.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open the file as UTF-8 text.
    with target.open("w", encoding="utf-8") as handle:
        # Write readable deterministic JSON with no NaN literals.
        json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
        # End the file with a newline.
        handle.write("\n")


# Compute the SHA-256 hex digest of one model artifact.
def _sha256(path):
    # Read the unchanged artifact bytes and hash them.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Build the frozen train/test matrices and feature metadata for one model without using labels.
def _build_model_matrices(model_key, config):
    # Handle Model A with the frozen kept-feature list from final_results.json.
    if model_key == "model_a":
        # Load Model A features and protocol windows through the frozen loader.
        frame, manifest_columns, manifest = load_model_a()
        # Split into the frozen train and test windows.
        windows = split_model_a(frame)
        # Read the frozen kept feature list from final model results.
        final_results = _load_json(config["results_path"])
        # Use exactly the 27 frozen kept features.
        feature_names = list(final_results["features"])
        # Keep the train window frame for matrix construction only.
        train_frame = windows["train"]
        # Keep the test window frame for matrix construction only.
        test_frame = windows["test"]
        # Record the train window row count.
        train_rows = int(len(train_frame))
    # Handle Model B with all 35 manifest features.
    else:
        # Load Model B features and protocol windows through the frozen loader.
        frame, manifest_columns, manifest = load_model_b()
        # Split into the frozen validation-training and test windows.
        windows = split_model_b(frame)
        # Read the frozen final results payload for threshold lookup.
        final_results = _load_json(config["results_path"])
        # Use all 35 frozen manifest features in manifest layer order.
        feature_names = list(manifest_columns)
        # Use the validation window as the frozen Model B training matrix.
        train_frame = windows["validation"]
        # Use the held-out test window as the frozen Model B test matrix.
        test_frame = windows["test"]
        # Record the train window row count.
        train_rows = int(len(train_frame))
    # Build the train matrix with only frozen feature columns.
    x_train = feature_matrix(train_frame, feature_names)
    # Build the test matrix with only frozen feature columns.
    x_test = feature_matrix(test_frame, feature_names)
    # Extract the manifest feature-to-layer mapping for layer summaries.
    feature_to_layer = dict(zip(manifest["column"], manifest["layer"]))
    # Return the matrices, names, frames, layer map, final results, and row count.
    return (
        x_train,
        x_test,
        feature_names,
        train_frame,
        test_frame,
        feature_to_layer,
        final_results,
        train_rows,
    )


# Build per-alert reason-code records with observed and sample-median typical values.
def _build_alert_records(
    model_key,
    feature_names,
    x_alerts,
    alert_event_sequences,
    alert_contributions,
    sample_medians,
    reason_map,
):
    # Prepare the ordered row-level alert records.
    alert_records = []
    # Count alerts with no positive contributor.
    no_positive_count = 0
    # Initialise top-1 reason counts for every feature to zero.
    top1_counts = {name: 0 for name in feature_names}
    # Walk every explained alert row in test order.
    for position in range(len(x_alerts)):
        # Select the top positive reason codes or the no-positive fallback.
        selected = top_reason_codes(
            alert_contributions[position],
            feature_names,
            reason_map,
            top_k=3,
        )
        # Read the selected status.
        status = selected["status"]
        # Build enriched reason-code entries for this alert.
        entries = []
        # Walk each selected feature entry.
        for entry in selected["reason_codes"]:
            # Read the feature name.
            feature = entry["feature"]
            # Read the observed raw feature value for this alert row.
            observed = float(x_alerts.iloc[position][feature])
            # Read the sample-median typical value for this feature.
            typical = float(sample_medians[feature])
            # Format the full plain-English reason line.
            reason_line = format_reason_line(
                reason_map[feature],
                observed,
                typical,
            )
            # Append the row-level reason-code record.
            entries.append(
                {
                    "feature": feature,
                    "definition": reason_map[feature],
                    "observed_value": _json_number(observed),
                    "typical_value": _json_number(typical),
                    "contribution": float(entry["shap_value"]),
                    "reason": reason_line,
                }
            )
        # Count the no-positive fallback case.
        if status == "NO_POSITIVE_CONTRIBUTOR":
            # Increment the no-positive alert counter.
            no_positive_count += 1
        # Count the top-1 feature for this alert when one was selected.
        if entries:
            # Increment the first selected feature's top-1 count.
            top1_counts[entries[0]["feature"]] += 1
        # Append the full row-level alert record with its allowed row key.
        alert_records.append(
            {
                "event_sequence": int(alert_event_sequences[position]),
                "status": status,
                "reason_codes": entries,
            }
        )
    # Return the row-level records, no-positive count, and top-1 counts.
    return alert_records, no_positive_count, top1_counts


# Write row-level per-alert reason codes only under the gitignored artifacts/shap directory.
def _write_row_level_output(path, model_key, estimator_name, alert_records):
    # Resolve the output path.
    target = Path(path)
    # Ensure the gitignored artifact directory exists.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open the JSONL file for writing.
    with target.open("w", encoding="utf-8") as handle:
        # Write one JSON line per alert in deterministic alert order.
        for record in alert_records:
            # Add the model and estimator labels for readability.
            line_payload = {
                "model": model_key,
                "estimator": estimator_name,
                "event_sequence": record["event_sequence"],
                "status": record["status"],
                "reason_codes": record["reason_codes"],
            }
            # Write the JSON line with no NaN literals.
            handle.write(json.dumps(line_payload, allow_nan=False) + "\n")


# Measure single-row explanation latency with warm-up calls dropped.
def _measure_timing(explain_one, x_alerts):
    # Read the number of alert rows available for cycling.
    alert_count = int(len(x_alerts))
    # Refuse to time an empty alert set.
    if alert_count == 0:
        # Stop with a clear message.
        raise ValueError("cannot measure timing without alert rows")
    # Run the warm-up calls on cycling alert rows and discard them.
    for index in range(TIMING_WARMUP):
        # Select one cycling alert row outside the timer.
        row = x_alerts.iloc[[index % alert_count]]
        # Make one warm-up explanation call.
        explain_one(row)
    # Prepare the measured per-call durations in milliseconds.
    times_ms = []
    # Run the measured single-row explanation calls.
    for offset in range(TIMING_MEASURED):
        # Select one cycling alert row outside the timer.
        row = x_alerts.iloc[[(TIMING_WARMUP + offset) % alert_count]]
        # Start the high-resolution timer.
        start = time.perf_counter()
        # Run one single-row explanation call.
        explain_one(row)
        # Stop the timer and convert seconds to milliseconds.
        times_ms.append((time.perf_counter() - start) * 1000.0)
    # Convert the timing list to a numpy array for percentiles.
    durations = np.asarray(times_ms, dtype=float)
    # Return the fixed timing protocol summary.
    return {
        "warmup_calls_dropped": TIMING_WARMUP,
        "measured_calls": TIMING_MEASURED,
        "median_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
        "unit": "single-row SHAP contribution call",
        "cycling": "alert rows cycled in test order when fewer than 1,000 alerts exist",
    }


# Build the layer-link comparison rows from SHAP layer shares and recorded ablation increments.
def _build_layer_link(model_key, layer_rows):
    # Read the recorded ablation block for this model.
    recorded = RECORDED_ABLATIONS[model_key]
    # Map each SHAP layer to the matching recorded ablation row.
    if model_key == "model_a":
        # Model A's recorded ablation has M1, M1+M4, and full rows; M2/M3 have no standalone row.
        recorded_by_layer = {
            "m1_transaction": recorded["rows"]["M1"],
            "m2_velocity": None,
            "m3_behaviour": None,
            "m4_graph": recorded["rows"]["M1+M4"],
        }
    # Map Model B's cumulative ablation rows to M1-M4.
    else:
        # Model B's recorded ablation has cumulative M1, M1+M2, M1+M2+M3, and full rows.
        recorded_by_layer = {
            "m1_transaction": recorded["rows"]["M1"],
            "m2_velocity": recorded["rows"]["M1+M2"],
            "m3_behaviour": recorded["rows"]["M1+M2+M3"],
            "m4_graph": recorded["rows"]["full"],
        }
    # Prepare the layer-link rows.
    link_rows = []
    # Walk the four fixed layers in order.
    for layer_row in layer_rows:
        # Read the internal layer name.
        layer = layer_row["layer"]
        # Read the matching recorded ablation row or None.
        ablation = recorded_by_layer[layer]
        # Build one descriptive comparison row.
        link_rows.append(
            {
                "layer": layer,
                "layer_label": LAYER_DISPLAY[layer],
                "features_retained": layer_row["features_retained"],
                "shap_share": layer_row["share"],
                "none_retained_note": layer_row["note"],
                "recorded_ablation_row": None if ablation is None else ablation["layers"],
                "recorded_ablation_features": None if ablation is None else ablation["features"],
                "recorded_pr_auc": None if ablation is None else ablation["pr_auc"],
                "recorded_roc_auc": None if ablation is None else ablation["roc_auc"],
                "recorded_delta_pr_vs_full": None
                if ablation is None
                else ablation["delta_pr_vs_full"],
                "recorded_delta_roc_vs_full": None
                if ablation is None
                else ablation["delta_roc_vs_full"],
            }
        )
    # Return the layer-link rows and the full-model reference row.
    return {
        "rows": link_rows,
        "full_model_reference": recorded["rows"]["full"],
        "ablated_estimator": recorded["estimator"],
        "note": "Descriptive comparison only; not causal and no significance test was run.",
    }


# Choose two illustrative alerts for the markdown without emitting row identifiers.
def _choose_examples(alert_records):
    # Prefer the first two alerts with positive contributors in test order.
    positive = [
        record for record in alert_records if record["status"] == "POSITIVE_CONTRIBUTORS"
    ][:2]
    # Fill from any alerts if fewer than two positive alerts exist.
    if len(positive) < 2:
        # Walk alerts in test order to fill the remaining example slots.
        for record in alert_records:
            # Stop once two examples are collected.
            if len(positive) >= 2:
                # Exit the fill loop.
                break
            # Append a record not already chosen.
            if record not in positive:
                # Add the fallback example.
                positive.append(record)
    # Strip row identifiers and scores from each illustrative example.
    examples = []
    # Walk the chosen records.
    for record in positive:
        # Keep only the status and reason-code entries.
        examples.append(
            {
                "status": record["status"],
                "reason_codes": [
                    {
                        "feature": item["feature"],
                        "observed_value": item["observed_value"],
                        "typical_value": item["typical_value"],
                        "contribution": item["contribution"],
                        "reason": item["reason"],
                    }
                    for item in record["reason_codes"]
                ],
            }
        )
    # Return the two illustrative examples.
    return examples


# Explain one frozen model/estimator and produce its aggregate dictionary.
def _explain_model(model_key, config, reason_map, complete_metrics):
    # Record the artifact hash before loading to verify it stays unchanged.
    hash_before = _sha256(config["artifact_path"])
    # Build the frozen train/test matrices and metadata without using labels.
    (
        x_train,
        x_test,
        feature_names,
        train_frame,
        test_frame,
        feature_to_layer,
        final_results,
        train_rows,
    ) = _build_model_matrices(model_key, config)
    # Validate that no forbidden feature name entered the matrix column list.
    assert_no_forbidden_output_fields(feature_names)
    # Validate that every explained feature has a written reason-code line.
    validate_reason_codes(reason_map, feature_names)
    # Load the frozen final estimator without refitting.
    estimator = joblib.load(config["artifact_path"])
    # Recompute test scores as positive-class probabilities.
    recomputed_scores = estimator.predict_proba(x_test)[:, 1].astype(float)
    # Load the frozen saved test scores from the gitignored model directory.
    with np.load(config["scores_path"], allow_pickle=True) as score_archive:
        # Copy the saved score vector into memory.
        saved_scores = np.asarray(score_archive["score"], dtype=float).copy()
    # Run the first consistency check on recomputed versus saved scores.
    score_max_error = check_score_consistency(
        recomputed_scores,
        saved_scores,
        tolerance=SCORE_TOLERANCE,
    )
    # Read the frozen validation threshold from final_results.json.
    threshold = float(final_results["estimators"][config["estimator_name"]]["threshold"])
    # Select every alert with score greater than or equal to the frozen threshold.
    alert_mask = recomputed_scores >= threshold
    # Count the selected alerts without using labels.
    alert_count = int(np.sum(alert_mask))
    # Read the recorded complete-metrics block for this model/estimator.
    recorded_block = complete_metrics[model_key][config["estimator_name"]]
    # Compute the recorded TP+FP alert count from complete metrics.
    recorded_tp_plus_fp = int(recorded_block["tp"]) + int(recorded_block["fp"])
    # Run the second consistency check on alert count.
    checked_alert_count = check_alert_count(alert_count, recorded_tp_plus_fp)
    # Print both first-stage consistency checks.
    print(
        f"[SHAP/{model_key}] score max abs diff={score_max_error:.3e} "
        f"alerts={checked_alert_count:,} recorded_tp_plus_fp={recorded_tp_plus_fp:,}"
    )
    # Draw the frozen no-replacement global test sample with seed 2026.
    sample_indices = deterministic_sample(len(x_test), GLOBAL_SAMPLE_ROWS, seed=SEED)
    # Build the sampled test matrix in sampled row order.
    x_sample = x_test.iloc[sample_indices].reset_index(drop=True)
    # Locate alert row positions in test order without using labels.
    alert_positions = np.flatnonzero(alert_mask)
    # Build the alert feature matrix in test order.
    x_alerts = x_test.iloc[alert_positions].reset_index(drop=True)
    # Read only the allowed row-level event key for alert rows.
    alert_event_sequences = test_frame["event_sequence"].to_numpy()[alert_positions]
    # Explain the sample and alerts with the model-specific native method.
    if config["kind"] == "tree":
        # Compute native exact TreeSHAP contributions for the global sample.
        sample_contributions, sample_base = tree_shap_contributions(estimator, x_sample)
        # Compute raw XGBoost margins for the global sample.
        sample_margins = estimator.get_booster().predict(
            xgb.DMatrix(x_sample),
            output_margin=True,
        )
        # Reconstruct margins from contributions plus the base value.
        sample_reconstructed = sample_contributions.sum(axis=1) + sample_base
        # Measure the sample additivity maximum absolute error.
        sample_additivity_max = float(
            np.max(np.abs(sample_reconstructed - sample_margins))
        )
        # Compute native exact TreeSHAP contributions for every alert row.
        alert_contributions, alert_base = tree_shap_contributions(estimator, x_alerts)
        # Compute raw XGBoost margins for every alert row.
        alert_margins = estimator.get_booster().predict(
            xgb.DMatrix(x_alerts),
            output_margin=True,
        )
        # Reconstruct alert margins from contributions plus the base value.
        alert_reconstructed = alert_contributions.sum(axis=1) + alert_base
        # Measure the alert additivity maximum absolute error.
        alert_additivity_max = float(
            np.max(np.abs(alert_reconstructed - alert_margins))
        )
        # Read the frozen additivity tolerance for the tree method.
        additivity_tolerance = TREE_ADDITIVITY_TOLERANCE
        # Define the single-row explanation call for latency timing.
        explain_one = lambda row_frame: tree_shap_contributions(estimator, row_frame)
        # Draw no linear background for the tree model.
        background_rows = None
        # Prepare the repeat determinism check on the same sample.
        repeat_contributions, repeat_base = tree_shap_contributions(estimator, x_sample)
        # Measure the maximum repeat difference.
        determinism_max_diff = float(
            np.max(np.abs(sample_contributions - repeat_contributions))
        )
        # Check exact base equality too.
        determinism_identical = bool(
            determinism_max_diff == 0.0 and sample_base == repeat_base
        )
    # Explain the sample and alerts with analytic linear SHAP for the logistic pipeline.
    else:
        # Draw the frozen no-replacement Model B background from training rows.
        background_indices = deterministic_sample(len(x_train), BACKGROUND_ROWS, seed=SEED)
        # Build the background matrix in sampled training-row order.
        background = x_train.iloc[background_indices].reset_index(drop=True)
        # Record the actual background size for the aggregate report.
        background_rows = int(len(background))
        # Compute analytic linear SHAP contributions for the global sample.
        sample_contributions, sample_base = linear_shap_contributions(
            estimator,
            x_sample,
            background,
        )
        # Compute the pipeline decision function after imputer and scaler.
        sample_margins = estimator.decision_function(x_sample)
        # Reconstruct margins from contributions plus the base value.
        sample_reconstructed = sample_contributions.sum(axis=1) + sample_base
        # Measure the sample additivity maximum absolute error.
        sample_additivity_max = float(
            np.max(np.abs(sample_reconstructed - sample_margins))
        )
        # Compute analytic linear SHAP contributions for every alert row.
        alert_contributions, alert_base = linear_shap_contributions(
            estimator,
            x_alerts,
            background,
        )
        # Compute the pipeline decision function for every alert row.
        alert_margins = estimator.decision_function(x_alerts)
        # Reconstruct alert margins from contributions plus the base value.
        alert_reconstructed = alert_contributions.sum(axis=1) + alert_base
        # Measure the alert additivity maximum absolute error.
        alert_additivity_max = float(
            np.max(np.abs(alert_reconstructed - alert_margins))
        )
        # Read the frozen additivity tolerance for the linear method.
        additivity_tolerance = LINEAR_ADDITIVITY_TOLERANCE
        # Define the single-row explanation call for latency timing.
        explain_one = lambda row_frame: linear_shap_contributions(
            estimator,
            row_frame,
            background,
        )
        # Prepare the repeat determinism check on the same sample and background.
        repeat_contributions, repeat_base = linear_shap_contributions(
            estimator,
            x_sample,
            background,
        )
        # Measure the maximum repeat difference.
        determinism_max_diff = float(
            np.max(np.abs(sample_contributions - repeat_contributions))
        )
        # Check exact base equality too.
        determinism_identical = bool(
            determinism_max_diff == 0.0 and sample_base == repeat_base
        )
    # Compute the overall additivity maximum across sample and alerts.
    overall_additivity_max = float(max(sample_additivity_max, alert_additivity_max))
    # Stop the run when additivity exceeds the frozen tolerance.
    if overall_additivity_max > additivity_tolerance:
        # Report the measured maximum and tolerance.
        raise ValueError(
            f"{model_key} additivity error {overall_additivity_max:.12g} "
            f"exceeds tolerance {additivity_tolerance:.12g}"
        )
    # Stop the run when repeated explanations are not identical.
    if not determinism_identical:
        # Report the measured repeat difference.
        raise ValueError(
            f"{model_key} repeated explanation differed by {determinism_max_diff:.12g}"
        )
    # Compute per-feature mean absolute SHAP on the global sample.
    mean_abs = np.mean(np.abs(sample_contributions), axis=0)
    # Sort feature indices by descending mean absolute SHAP with stable ties.
    sorted_indices = sorted(
        range(len(feature_names)),
        key=lambda index: (-float(mean_abs[index]), index),
    )
    # Build the top-15 feature list.
    top15 = [
        {
            "rank": rank,
            "feature": feature_names[index],
            "mean_abs_shap": float(mean_abs[index]),
        }
        for rank, index in enumerate(sorted_indices[:15], start=1)
    ]
    # Aggregate feature mean absolute SHAP totals by layer.
    layer_totals_map = layer_totals(mean_abs, feature_names, feature_to_layer)
    # Compute the overall feature total for layer shares.
    overall_total = float(sum(layer_totals_map.values()))
    # Count retained features in each layer.
    layer_counts = {layer: 0 for layer in LAYER_NAMES}
    # Walk each retained feature name.
    for name in feature_names:
        # Increment its layer feature count.
        layer_counts[feature_to_layer[name]] += 1
    # Build the ordered layer summary rows.
    layer_rows = []
    # Walk the four fixed layers in order.
    for layer in LAYER_NAMES:
        # Read this layer's feature count.
        count = int(layer_counts[layer])
        # Read this layer's mean absolute SHAP total.
        layer_total = float(layer_totals_map[layer])
        # Compute this layer's share of the overall feature total.
        share = float(layer_total / overall_total) if overall_total > 0.0 else 0.0
        # Label Model A's empty M3 layer exactly as required by the spec.
        note = (
            "none retained (0 features)"
            if (model_key == "model_a" and layer == "m3_behaviour")
            else ""
        )
        # Append one layer summary row.
        layer_rows.append(
            {
                "layer": layer,
                "display_name": LAYER_DISPLAY[layer],
                "features_retained": count,
                "mean_abs_shap_total": layer_total,
                "share": share,
                "note": note,
            }
        )
    # Compute sample medians used as the typical value in reason lines.
    sample_medians = x_sample.median(axis=0, skipna=True)
    # Build per-alert row-level reason records.
    alert_records, no_positive_count, top1_counts = _build_alert_records(
        model_key,
        feature_names,
        x_alerts,
        alert_event_sequences,
        alert_contributions,
        sample_medians,
        reason_map,
    )
    # Write row-level alert reason codes only to the gitignored artifact path.
    _write_row_level_output(
        config["row_level_path"],
        model_key,
        config["estimator_name"],
        alert_records,
    )
    # Measure single-row explanation latency over the frozen protocol.
    timing = _measure_timing(explain_one, x_alerts)
    # Build two illustrative reason-code examples with no row identifiers.
    examples = _choose_examples(alert_records)
    # Build the descriptive layer-link comparison.
    layer_link = _build_layer_link(model_key, layer_rows)
    # Sort top-1 reason counts by descending count and stable feature order.
    top1_rows = [
        {"feature": name, "top1_count": int(top1_counts[name])}
        for name in sorted(
            feature_names,
            key=lambda name: (-int(top1_counts[name]), feature_names.index(name)),
        )
    ]
    # Compute the share of alerts with no positive contributor.
    no_positive_share = (
        float(no_positive_count / alert_count) if alert_count > 0 else 0.0
    )
    # Recompute the artifact hash after explanation to prove it is unchanged.
    hash_after = _sha256(config["artifact_path"])
    # Stop the run if the model artifact changed.
    if hash_after != hash_before:
        # Report the before and after hashes.
        raise RuntimeError(
            f"{config['artifact_path']} changed during SHAP run: "
            f"{hash_before} -> {hash_after}"
        )
    # Print a compact progress line for this model.
    print(
        f"[SHAP/{model_key}] overall_total={overall_total:.6f} "
        f"additivity_max={overall_additivity_max:.3e} "
        f"no_positive_share={no_positive_share:.6f} "
        f"latency_median_ms={timing['median_ms']:.4f}"
    )
    # Assemble the aggregate dictionary for this model.
    return {
        "model": config["model_label"],
        "estimator": config["estimator_label"],
        "feature_count": len(feature_names),
        "features": feature_names,
        "artifact": config["artifact_path"].relative_to(REPO_ROOT).as_posix(),
        "artifact_sha256": hash_after,
        "artifact_unchanged": True,
        "test_rows": int(len(x_test)),
        "train_rows": int(train_rows),
        "sampling": {
            "seed": SEED,
            "replacement": False,
            "global_sample_rows": int(len(sample_indices)),
            "background_rows": background_rows,
        },
        "consistency": {
            "saved_scores_max_abs_diff": score_max_error,
            "saved_score_tolerance": SCORE_TOLERANCE,
            "alert_count": checked_alert_count,
            "recorded_tp_plus_fp": recorded_tp_plus_fp,
            "frozen_threshold": threshold,
        },
        "additivity": {
            "method": "native exact TreeSHAP" if config["kind"] == "tree" else "analytic linear SHAP",
            "tolerance": additivity_tolerance,
            "max_abs_error_sample": sample_additivity_max,
            "max_abs_error_alerts": alert_additivity_max,
            "max_abs_error_overall": overall_additivity_max,
            "passed": True,
        },
        "determinism": {
            "identical_on_repeat": determinism_identical,
            "max_abs_diff": determinism_max_diff,
        },
        "top15_features": top15,
        "overall_mean_abs_shap_total": overall_total,
        "layer_importance": layer_rows,
        "no_positive_contributor": {
            "alert_count": int(no_positive_count),
            "share_of_alerts": no_positive_share,
        },
        "top1_reason_counts": top1_rows,
        "timing": timing,
        "examples": examples,
        "layer_link": layer_link,
        "row_level_output": config["row_level_relative"],
    }


# Format a float compactly for markdown tables.
def _md_float(value, digits=6):
    # Render non-finite values explicitly.
    if value is None or not np.isfinite(float(value)):
        # Return a clear not-applicable marker.
        return "n/a"
    # Format to the requested decimal places.
    return f"{float(value):.{digits}f}"


# Format a share as a decimal fraction with six places.
def _md_share(value):
    # Format the share value.
    return f"{float(value):.6f}"


# Format a signed delta with explicit sign and four places.
def _md_delta(value):
    # Render missing values explicitly.
    if value is None:
        # Return a not-applicable marker.
        return "n/a"
    # Format with an explicit plus or minus sign.
    return f"{float(value):+.4f}"


# Render the top15 feature table lines for one model.
def _render_top15(lines, top15):
    # Write the table heading row.
    lines.append("| Rank | Feature | Mean absolute SHAP |")
    # Write the table alignment row.
    lines.append("|---:|---|---:|")
    # Write one row per top feature.
    for item in top15:
        # Append the formatted feature row.
        lines.append(
            f"| {item['rank']} | `{item['feature']}` | {_md_float(item['mean_abs_shap'], 6)} |"
        )


# Render the layer importance table lines for one model.
def _render_layers(lines, layer_rows):
    # Write the table heading row.
    lines.append("| Layer | Features retained | Mean absolute SHAP total | Share | Note |")
    # Write the table alignment row.
    lines.append("|---|---:|---:|---:|---|")
    # Write one row per fixed layer.
    for row in layer_rows:
        # Keep the required none-retained label visible.
        note = row["note"] if row["note"] else ""
        # Append the formatted layer row.
        lines.append(
            f"| {row['display_name']} (`{row['layer']}`) | {row['features_retained']} | "
            f"{_md_float(row['mean_abs_shap_total'], 6)} | {_md_share(row['share'])} | {note} |"
        )


# Render the top-1 reason count table lines for one model.
def _render_top1(lines, top1_rows):
    # Write the table heading row.
    lines.append("| Feature | Alerts where top-1 reason |")
    # Write the table alignment row.
    lines.append("|---|---:|")
    # Write one row per feature in descending count order.
    for row in top1_rows:
        # Append the formatted top-1 count row.
        lines.append(f"| `{row['feature']}` | {row['top1_count']} |")


# Render the layer-link table lines for one model.
def _render_layer_link(lines, layer_link):
    # Write the table heading row.
    lines.append(
        "| Layer | Features retained | SHAP share | Recorded ablation row | "
        "Ablation features | Ablation PR-AUC | Ablation ROC-AUC | Delta PR vs full | Delta ROC vs full |"
    )
    # Write the table alignment row.
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    # Write one row per fixed layer.
    for row in layer_link["rows"]:
        # Read the required none-retained label when present.
        layer_name = row["layer_label"]
        # Add the exact none-retained note for Model A M3.
        if row["none_retained_note"]:
            # Append the required note in parentheses.
            layer_name = f"{layer_name} ({row['none_retained_note']})"
        # Append the formatted layer-link row.
        lines.append(
            f"| {layer_name} | {row['features_retained']} | {_md_share(row['shap_share'])} | "
            f"{row['recorded_ablation_row'] if row['recorded_ablation_row'] else 'n/a'} | "
            f"{row['recorded_ablation_features'] if row['recorded_ablation_features'] is not None else 'n/a'} | "
            f"{_md_float(row['recorded_pr_auc'], 4)} | {_md_float(row['recorded_roc_auc'], 4)} | "
            f"{_md_delta(row['recorded_delta_pr_vs_full'])} | "
            f"{_md_delta(row['recorded_delta_roc_vs_full'])} |"
        )
    # Record the full-model reference row underneath the table.
    full = layer_link["full_model_reference"]
    # Add the full-model reference sentence.
    lines.append("")
    # State the full-model reference values.
    lines.append(
        f"Full-model reference row: {full['layers']} ({full['features']} features) "
        f"PR-AUC {_md_float(full['pr_auc'], 4)}, ROC-AUC {_md_float(full['roc_auc'], 4)}, "
        f"delta PR {_md_delta(full['delta_pr_vs_full'])}, "
        f"delta ROC {_md_delta(full['delta_roc_vs_full'])}."
    )


# Render the two illustrative reason-code examples for one model.
def _render_examples(lines, examples):
    # Write one subsection per illustrative example.
    for index, example in enumerate(examples, start=1):
        # Show the example status without any row identifier.
        lines.append(f"Example {index} (status: `{example['status']}`):")
        # Write one bullet per selected reason code.
        for item in example["reason_codes"]:
            # Format the contribution with a sign.
            contribution = f"{item['contribution']:+.6f}"
            # Append the reason line and contribution.
            lines.append(
                f"- `{item['feature']}` (contribution {contribution}): {item['reason']}"
            )
        # Add a spacer line between examples.
        lines.append("")


# Render the committed markdown results document from the aggregate payload.
def render_markdown(payload):
    # Prepare the markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# SHAP Results (Raw)")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the S3b native SHAP explanation results for the frozen "
        "Model A XGBoost and Model B logistic estimators so feature and layer reliance "
        "can be compared with the recorded layer ablations."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Frozen feature tables and model artifacts under `data/` and `models/` "
        "(read-only), saved test scores, `docs/complete-metrics-raw.json`, "
        "`configs/reason_codes.json`, and the recorded ablations in `docs/model-results.md`."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/shap-results-raw.json` and this markdown aggregate; row-level "
        "per-alert reason codes stay under gitignored `artifacts/shap/`."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.models.step_run_shap`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The S4 results review, the thesis explanation section, and the later "
        "deferred S5 tier hook."
    )
    # Add the required scale note.
    lines.append(
        "**Note:** 1 step = 1 hour. SHAP explains the model, not the cause; all SHAP values "
        "are on the log-odds scale, and the layer link is descriptive only, not causal."
    )
    # Add a blank line before the model sections.
    lines.append("")
    # Write one section per model in fixed order.
    for model_key in ("model_a", "model_b"):
        # Read this model's aggregate block.
        block = payload["models"][model_key]
        # Write the model section heading.
        lines.append(
            f"## {block['model']} {block['estimator']} ({block['feature_count']} features)"
        )
        # State the artifact hash and that it was unchanged.
        lines.append(
            f"- Artifact: `{block['artifact']}`; SHA-256 `{block['artifact_sha256']}`; "
            f"unchanged: `{block['artifact_unchanged']}`."
        )
        # State the consistency checks.
        consistency = block["consistency"]
        lines.append(
            f"- Saved-score consistency: max abs diff "
            f"`{consistency['saved_scores_max_abs_diff']:.3e}` (tolerance "
            f"`{consistency['saved_score_tolerance']:.1e}`); alerts "
            f"`{consistency['alert_count']:,}` equals recorded TP+FP "
            f"`{consistency['recorded_tp_plus_fp']:,}` at frozen threshold "
            f"`{consistency['frozen_threshold']}`."
        )
        # State the sampling protocol.
        sampling = block["sampling"]
        background_text = (
            "none (tree method)"
            if sampling["background_rows"] is None
            else f"{sampling['background_rows']:,} training rows"
        )
        # Append the sampling summary line.
        lines.append(
            f"- Sampling: seed `{sampling['seed']}`, no replacement, global sample "
            f"`{sampling['global_sample_rows']:,}` test rows, linear background "
            f"`{background_text}`; alerts always included."
        )
        # Add the blank line before the top-15 table.
        lines.append("")
        # Write the top-15 subsection heading.
        lines.append("### Top 15 features by mean absolute SHAP")
        # Add a blank line before the table.
        lines.append("")
        # Render the top15 table.
        _render_top15(lines, block["top15_features"])
        # Add a blank line after the table.
        lines.append("")
        # Write the layer-share subsection heading.
        lines.append("### Layer share (M1-M4)")
        # Add a blank line before the table.
        lines.append("")
        # Render the layer table.
        _render_layers(lines, block["layer_importance"])
        # Add a blank line after the table.
        lines.append("")
        # Write the checks subsection heading.
        lines.append("### Additivity and timing checks")
        # Add a blank line before the checks table.
        lines.append("")
        # Write the checks table heading.
        lines.append("| Check | Value |")
        # Write the checks table alignment row.
        lines.append("|---|---:|")
        # Add the additivity tolerance row.
        additivity = block["additivity"]
        lines.append(f"| Additivity tolerance | {additivity['tolerance']:.1e} |")
        # Add the sample additivity maximum row.
        lines.append(
            f"| Additivity max abs error (sample) | {additivity['max_abs_error_sample']:.3e} |"
        )
        # Add the alert additivity maximum row.
        lines.append(
            f"| Additivity max abs error (alerts) | {additivity['max_abs_error_alerts']:.3e} |"
        )
        # Add the overall additivity maximum row.
        lines.append(
            f"| Additivity max abs error (overall) | {additivity['max_abs_error_overall']:.3e} |"
        )
        # Add the determinism row.
        lines.append(
            f"| Determinism identical on repeat | `{block['determinism']['identical_on_repeat']}` "
            f"(max abs diff {block['determinism']['max_abs_diff']:.3e}) |"
        )
        # Add the alert count row.
        lines.append(f"| Alerts explained | {consistency['alert_count']:,} |")
        # Add the no-positive alert count row.
        no_positive = block["no_positive_contributor"]
        lines.append(
            f"| Alerts with NO_POSITIVE_CONTRIBUTOR | {no_positive['alert_count']:,} "
            f"({no_positive['share_of_alerts']:.6f} share) |"
        )
        # Read the timing summary.
        timing = block["timing"]
        lines.append(
            f"| Single-row latency median | {timing['median_ms']:.4f} ms |"
        )
        lines.append(
            f"| Single-row latency p95 | {timing['p95_ms']:.4f} ms |"
        )
        lines.append(
            f"| Timing protocol | {timing['warmup_calls_dropped']} warm-up dropped, "
            f"{timing['measured_calls']:,} measured alert calls |"
        )
        # Add a blank line after the checks table.
        lines.append("")
        # Write the top-1 reason count subsection heading.
        lines.append("### How often each feature is the top-1 reason")
        # Note the fallback counting rule.
        lines.append(
            "The first selected reason code is counted for every alert; in "
            "`NO_POSITIVE_CONTRIBUTOR` alerts the largest absolute contributor is counted."
        )
        # Add a blank line before the table.
        lines.append("")
        # Render the top-1 reason table.
        _render_top1(lines, block["top1_reason_counts"])
        # Add a blank line after the table.
        lines.append("")
        # Write the layer-link subsection heading.
        lines.append("### Layer link to recorded ablation increments")
        # Add a blank line before the table.
        lines.append("")
        # Render the layer-link table.
        _render_layer_link(lines, block["layer_link"])
        # Note the descriptive-only status.
        lines.append("")
        # Add the required descriptive-only note.
        lines.append(
            "Descriptive comparison only; not causal, and no significance test was run."
        )
        # Add a blank line before the examples.
        lines.append("")
        # Write the illustrative examples subsection heading.
        lines.append("### Illustrative reason-code examples (no row identifiers)")
        # Add a blank line before the examples.
        lines.append("")
        # Render the two examples.
        _render_examples(lines, block["examples"])
    # Join the markdown lines with newline endings.
    return "\n".join(lines) + "\n"


# Run the full SHAP explanation pass and write both committed aggregate outputs.
def main():
    # Read the committed complete metrics JSON for the alert-count check.
    complete_metrics = _load_json(COMPLETE_METRICS_PATH)
    # Read the committed reason-code map.
    reason_map = _load_json(REASON_CODES_PATH)
    # Explain both frozen models in fixed order.
    model_results = {}
    # Walk each model configuration.
    for model_key, config in MODEL_CONFIGS.items():
        # Run the model explanation pass and store its aggregate block.
        model_results[model_key] = _explain_model(
            model_key,
            config,
            reason_map,
            complete_metrics,
        )
    # Assemble the top-level committed aggregate payload.
    payload = {
        "spec": "docs/shap-spec.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "note": "1 step = 1 hour. SHAP explains the model, not the cause.",
        "models": model_results,
    }
    # Reject any forbidden row-level key before writing committed aggregates.
    assert_no_row_level_keys(payload)
    # Write the committed raw aggregate JSON.
    _write_json(RESULTS_RAW_PATH, payload)
    # Render the committed markdown results document.
    markdown = render_markdown(payload)
    # Write the committed markdown results document.
    RESULTS_MD_PATH.write_text(markdown, encoding="utf-8")
    # Print the final output paths for the run log.
    print(f"[SHAP] wrote {RESULTS_RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[SHAP] wrote {RESULTS_MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the SHAP explanation pass.
    main()
