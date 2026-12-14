# Purpose: Hold pure helpers for the IEEE-CIS Round I3b guarded final stage.
# Inputs: In-memory labels, scores, steps, feature frames, and artifact paths; no model fitting happens here.
# Outputs: Final-stage paths, seven-day slices, single-feature AUC scans, score-file IO, and block-bootstrap checks.
# How to run: Imported by src/models/ieee_cis/step03_final_stage.py and tests/test_ieee_cis_final.py.
# Used by: The IEEE-CIS final test scoring, interval, time-slice, and feature-scan diagnostics.
from pathlib import Path  # Resolve artifact paths with pathlib.
import numpy as np  # Use arrays for metrics, slices, and score files.
import pandas as pd  # Use DataFrames for feature scans.
from sklearn.metrics import average_precision_score, roc_auc_score  # Use the project's standard ranking metrics.
from src.models.f7_utils import (  # Reuse the existing F7 block-bootstrap helpers.
    assign_blocks,  # Assign whole-block ids.
    block_summary,  # Report the block counts and partial tail.
    bootstrap_metric_ci,  # Compute point metrics and whole-block intervals.
)  # Finish the F7 helper import.
# Freeze the estimator order used by the final stage.
FINAL_ESTIMATOR_NAMES = ("logistic", "xgboost", "isolation_forest")  # Keep the frozen estimator order.
# Define the 24-step block size for the primary and secondary final intervals.
FINAL_BLOCK_SIZES = {"primary": 24, "sensitivity_c": 12, "secondary_vendor": 24}  # Use 12 steps for sensitivity and 24 otherwise.
# Read the spec's resample count.
FINAL_BOOTSTRAP_RESAMPLES = 2000  # Section 10 fixes 2,000 replicates.
# Read the spec's bootstrap seed.
FINAL_BOOTSTRAP_SEED = 2026  # Section 10 fixes seed 2026.
# Define the seven-day slice width in hour steps.
FINAL_SLICE_STEPS = 168  # Seven days times 24 hour steps.
# Resolve the per-configuration final-run guard log path.
def final_runs_path(artifact_root, config_name):  # Build one guard log path.
    return Path(artifact_root) / str(config_name) / "final_runs.jsonl"  # Resolve the append-only log path.
# Resolve the per-estimator test-score npz path.
def test_scores_path(artifact_root, config_name, estimator_name):  # Build one score file path.
    return Path(artifact_root) / str(config_name) / f"test_scores_{estimator_name}.npz"  # Resolve the compressed score path.
# Resolve the final test-metrics JSON path.
def final_metrics_path(artifact_root, config_name):  # Build one metrics path.
    return Path(artifact_root) / str(config_name) / "final_metrics.json"  # Resolve the metrics path.
# Resolve the final bootstrap JSON path.
def final_bootstrap_path(artifact_root, config_name):  # Build one bootstrap path.
    return Path(artifact_root) / str(config_name) / "final_bootstrap.json"  # Resolve the bootstrap path.
# Resolve the final time-slice JSON path.
def final_time_slices_path(artifact_root, config_name):  # Build one time-slice path.
    return Path(artifact_root) / str(config_name) / "final_time_slices.json"  # Resolve the time-slice path.
# Resolve the final single-feature AUC JSON path.
def final_single_feature_path(artifact_root, config_name):  # Build one feature-scan path.
    return Path(artifact_root) / str(config_name) / "single_feature_auc.json"  # Resolve the feature-scan path.
# Assign seven-day slice ids from the frozen first TransactionDT step.
def time_slice_ids(steps, first_step, slice_steps=FINAL_SLICE_STEPS):  # Build deterministic slice ids.
    values = np.asarray(steps, dtype=np.int64)  # Read steps as integers.
    if int(slice_steps) <= 0:  # Reject a non-positive slice width.
        raise ValueError(f"slice_steps must be positive, got {slice_steps}")  # Report the invalid width.
    relative = values - int(first_step)  # Shift the global first step to zero.
    if bool(np.any(relative < 0)):  # Reject steps before the frozen first step.
        raise ValueError("steps contain values before the first TransactionDT step")  # Report the invalid input.
    return (relative // int(slice_steps)).astype(np.int64)  # Return zero-based slice ids.
# Compute PR-AUC and ROC-AUC for each non-empty seven-day slice.
def time_slice_metrics(steps, labels, scores, first_step, slice_steps=FINAL_SLICE_STEPS):  # Build the slice table.
    step_values = np.asarray(steps, dtype=np.int64)  # Read steps as integers.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    s = np.asarray(scores, dtype=float)  # Read scores as floats.
    if not (step_values.size == y.size == s.size):  # Require aligned arrays.
        raise ValueError("steps, labels, and scores must have the same length")  # Report a shape mismatch.
    ids = time_slice_ids(step_values, first_step, slice_steps)  # Assign slice ids.
    rows = []  # Prepare the per-slice rows.
    for slice_id in sorted(int(value) for value in np.unique(ids)):  # Walk each non-empty slice in order.
        mask = ids == slice_id  # Select the slice rows.
        slice_labels = y[mask]  # Read slice labels.
        slice_scores = s[mask]  # Read slice scores.
        positives = int(slice_labels.sum())  # Count slice positives.
        total = int(slice_labels.size)  # Count slice rows.
        if 0 < positives < total:  # Compute ranking metrics only when both classes exist.
            pr_auc = float(average_precision_score(slice_labels, slice_scores))  # Compute slice PR-AUC.
            roc_auc = float(roc_auc_score(slice_labels, slice_scores))  # Compute slice ROC-AUC.
        else:  # Leave one-class slices undefined.
            pr_auc = float("nan")  # Signal an undefined PR-AUC.
            roc_auc = float("nan")  # Signal an undefined ROC-AUC.
        start_step = int(first_step) + slice_id * int(slice_steps)  # Compute the slice start step.
        end_step = start_step + int(slice_steps) - 1  # Compute the slice end step.
        rows.append(  # Record one slice row.
            {  # Start the slice dictionary.
                "slice_id": slice_id,  # Store the slice id.
                "start_step": start_step,  # Store the inclusive start step.
                "end_step": end_step,  # Store the inclusive end step.
                "rows": total,  # Store the slice row count.
                "positives": positives,  # Store the slice positive count.
                "pr_auc": pr_auc,  # Store the slice PR-AUC.
                "roc_auc": roc_auc,  # Store the slice ROC-AUC.
            }  # Finish the slice dictionary.
        )  # Finish the row append.
    return rows  # Return every slice row.
# Compute univariate ROC-AUC on finite feature rows only.
def single_feature_auc(values, labels):  # Build one feature AUC.
    x = np.asarray(values, dtype=float)  # Read feature values as floats.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    if x.size != y.size:  # Require aligned arrays.
        raise ValueError("values and labels must have the same length")  # Report a shape mismatch.
    keep = np.isfinite(x)  # Keep finite feature values only.
    kept_values = x[keep]  # Read finite feature values.
    kept_labels = y[keep]  # Read matching labels.
    if kept_labels.size == 0:  # Require at least one finite row.
        return float("nan")  # Signal an undefined AUC.
    if int(kept_labels.sum()) in (0, kept_labels.size):  # Require both classes.
        return float("nan")  # Signal an undefined AUC.
    if np.unique(kept_values).size < 2:  # Handle a constant feature explicitly.
        return 0.5  # Use the chance ROC-AUC for a constant score.
    return float(roc_auc_score(kept_labels, kept_values))  # Return the finite univariate AUC.
# Scan every frozen feature on one window and flag extreme raw AUC values.
def single_feature_scan(frame, features, window_name):  # Build the feature-scan rows.
    y = frame["label"].to_numpy(dtype=int)  # Read row-aligned labels.
    rows = []  # Prepare the scan rows.
    for feature in features:  # Walk every kept feature in frozen order.
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)  # Read numeric values and coerce bad cells to NaN.
        auc = single_feature_auc(values, y)  # Compute the raw univariate AUC.
        if not np.isfinite(auc):  # Handle an undefined AUC.
            flag = "undefined"  # Mark an undefined scan.
        elif auc >= 0.90:  # Flag the high direction from section 12.
            flag = "high"  # Mark the high flag.
        elif auc <= 0.10:  # Flag the low direction from section 12.
            flag = "low"  # Mark the low flag.
        else:  # Handle the ordinary range.
            flag = "none"  # Mark no flag.
        rows.append(  # Record one feature row.
            {  # Start the feature dictionary.
                "window": str(window_name),  # Store the window name.
                "feature": str(feature),  # Store the feature name.
                "auc": float(auc),  # Store the raw AUC.
                "flag": flag,  # Store the flag.
            }  # Finish the feature dictionary.
        )  # Finish the row append.
    return rows  # Return every feature row.
# Save one estimator's per-row test scores and keys to a compressed npz file.
def save_test_scores(path, frame, scores, config_name, estimator_name):  # Write the score file.
    target = Path(path)  # Resolve the target path.
    target.parent.mkdir(parents=True, exist_ok=True)  # Create the parent directory when needed.
    score_array = np.asarray(scores, dtype=np.float64)  # Read scores as float64.
    if score_array.size != len(frame):  # Require one score per test row.
        raise ValueError("score length must match the test frame")  # Report a length mismatch.
    np.savez_compressed(  # Write the compressed archive.
        target,  # Store the target path.
        TransactionID=frame["TransactionID"].to_numpy(dtype=np.int64),  # Store transaction ids.
        event_sequence=frame["event_sequence"].to_numpy(dtype=np.int64),  # Store event order keys.
        step=frame["step"].to_numpy(dtype=np.int64),  # Store hour-step values.
        label=frame["label"].to_numpy(dtype=np.int64),  # Store test labels.
        score=score_array,  # Store per-row scores.
        config=np.asarray(str(config_name)),  # Store the configuration name.
        estimator=np.asarray(str(estimator_name)),  # Store the estimator name.
    )  # Finish the archive write.
# Load one estimator's per-row test scores and metadata.
def load_test_scores(path):  # Read the score file.
    with np.load(Path(path), allow_pickle=False) as data:  # Open the archive without pickle loading.
        return {key: data[key] for key in data.files}  # Copy every array and metadata value.
# Run the whole-block bootstrap wrapper and report blocks per window.
def bootstrap_scores(labels, scores, threshold, steps, block_size, n_resamples, seed):  # Build the bootstrap payload.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    s = np.asarray(scores, dtype=float)  # Read scores as floats.
    step_values = np.asarray(steps, dtype=np.int64)  # Read steps as integers.
    if not (step_values.size == y.size == s.size):  # Require aligned arrays.
        raise ValueError("steps, labels, and scores must have the same length")  # Report a shape mismatch.
    if step_values.size == 0:  # Reject an empty test window.
        raise ValueError("bootstrap requires at least one scored test row")  # Report the empty input.
    test_start = int(step_values.min())  # Use the first observed test step as the block origin.
    block_ids = assign_blocks(step_values, test_start, block_size)  # Assign whole-block ids from the test start.
    summary = block_summary(block_ids, block_size, test_start, step_values)  # Summarise the block counts and partial tail.
    bootstrap = bootstrap_metric_ci(y, s, float(threshold), block_ids, int(n_resamples), int(seed))  # Compute point metrics and intervals.
    return {  # Return the bootstrap wrapper payload.
        "block_size": int(block_size),  # Store the block width.
        "block_summary": summary,  # Store the blocks-per-window summary.
        "bootstrap": bootstrap,  # Store the F7 bootstrap payload.
    }  # Finish the wrapper payload.
# Require every bootstrap point estimate to equal the direct unresampled metric.
def assert_bootstrap_point_matches(bootstrap, direct_metrics, tolerance=1e-9):  # Check the point-estimate contract.
    point = bootstrap["point"]  # Read the bootstrap point metrics.
    pairs = (  # List the four checked metric pairs.
        ("pr_auc", "pr_auc"),  # Check PR-AUC.
        ("roc_auc", "roc_auc"),  # Check ROC-AUC.
        ("precision", "precision_at_threshold"),  # Check threshold precision.
        ("recall", "recall_at_threshold"),  # Check threshold recall.
    )  # Finish the pair list.
    for left_key, right_key in pairs:  # Walk every checked metric.
        left = float(point[left_key])  # Read the bootstrap point estimate.
        if right_key in direct_metrics:  # Prefer the direct binary-metrics key.
            right = float(direct_metrics[right_key])  # Read the direct metric value.
        else:  # Fall back to the same key used by the bootstrap point.
            right = float(direct_metrics[left_key])  # Read the same-name direct metric.
        if np.isnan(left) and np.isnan(right):  # Treat two NaNs as equal.
            continue  # Move to the next metric.
        if abs(left - right) > float(tolerance):  # Refuse any mismatch above tolerance.
            raise AssertionError(f"bootstrap point mismatch for {left_key}: {left} != {right}")  # Report the mismatch.
