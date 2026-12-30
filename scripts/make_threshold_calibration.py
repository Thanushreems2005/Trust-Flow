# Purpose: Generate the P7 threshold-sweep and quantile-bin reliability figure and bounded aggregate JSON from stored test-window scores.
# Inputs: Accepted primary test-score NPZ archives under models/ and docs/complete-metrics-raw.json, all read-only.
# Outputs: docs/threshold-calibration-raw.json (aggregates, lists <=200 points) and docs/figures/figP7_threshold_calibration.png (7.0 in wide, 200 dpi).
# How to run: .venv\Scripts\python.exe scripts\make_threshold_calibration.py [--force]
# Used by: docs/figures.md, docs/threshold-calibration-raw.json, docs/figures/figP7_threshold_calibration.png, and tests/test_make_threshold_calibration.py.

# Use argparse for the one-shot overwrite guard and optional --force switch.
import argparse

# Use json to read stored complete metrics and write the aggregate threshold payload.
import json

# Use math to handle the stored NaN precision convention for an empty prediction set.
import math

# Use sys to print guard errors to stderr and expose command exit status.
import sys

# Use pathlib to resolve repository-relative input and output paths.
from pathlib import Path

# Use numpy to load stored score arrays and compute threshold and quantile-bin aggregates.
import numpy as np

# Use matplotlib for headless 200 dpi PNG rendering of the six panels.
import matplotlib

# Select the non-interactive Agg backend so generation works in tests and CI without a display.
matplotlib.use("Agg")

# Use pyplot to create the 2 x 3 threshold and quantile-bin figure.
import matplotlib.pyplot as plt

# Use Line2D to build shared figure-legend handles for curves and reference lines.
from matplotlib.lines import Line2D

# Resolve the repository root from this script so defaults work from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Point the default stored metrics input at docs/complete-metrics-raw.json.
DEFAULT_METRICS_PATH = REPO_ROOT / "docs" / "complete-metrics-raw.json"

# Point the default aggregate JSON output at docs/threshold-calibration-raw.json.
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs" / "threshold-calibration-raw.json"

# Point the default figure output at docs/figures/figP7_threshold_calibration.png.
DEFAULT_OUTPUT_FIGURE = REPO_ROOT / "docs" / "figures" / "figP7_threshold_calibration.png"

# Cap every stored sweep list at the task's 200-point maximum.
MAX_POINTS = 200

# Compute the required 10 equal-count quantile bins for each reliability check.
CALIBRATION_BINS = 10

# Render the paper figure at 200 dpi.
DPI = 200

# Set the figure canvas width to exactly 7.0 inches as required for P7.
FIGURE_WIDTH_IN = 7.0

# Set the figure canvas height tall enough for two rows and a shared legend without overlap.
FIGURE_HEIGHT_IN = 5.8

# Require recomputed frozen-threshold metrics to agree with stored metrics within the task's 1e-6 tolerance.
METRIC_TOLERANCE = 1e-6

# State explicitly in the aggregate JSON that scores are not calibrated probabilities.
INTERPRETATION_NOTE = "Scores are ranking outputs, not calibrated probabilities; deviation from the diagonal does not establish probability calibration."

# List estimator keys in the task's requested archive order.
ESTIMATOR_KEYS = ("xgboost", "logistic", "isolation_forest")

# Map each stored estimator key to the label shown in the figure legend and titles.
ESTIMATOR_DISPLAY = {
    # Display label for the XGBoost curve.
    "xgboost": "XGBoost",
    # Display label for the logistic curve.
    "logistic": "Logistic",
    # Display label for the Isolation Forest curve.
    "isolation_forest": "Isolation Forest",
# Finish the estimator display-label mapping.
}

# List the three dataset columns and the final estimator required in each row-1 sweep panel.
DATASET_FINAL_ESTIMATORS = {
    # Model A uses its XGBoost final model.
    "model_a": "xgboost",
    # Model B uses its logistic final model.
    "model_b": "logistic",
    # IEEE-CIS uses its logistic final model.
    "ieee_cis_primary": "logistic",
# Finish the final-estimator mapping.
}

# List the three accepted primary datasets with their titles and three archive paths each.
DATASET_SPECS = (
    # Model A uses its three final test-score archives.
    {
        # Stored metrics key for Model A.
        "key": "model_a",
        # Figure column title for Model A.
        "display_name": "Model A",
        # Map each estimator to its accepted primary test-score archive.
        "archives": {
            # Model A XGBoost test-score archive.
            "xgboost": REPO_ROOT / "models" / "model_a" / "final_xgboost_test_scores.npz",
            # Model A logistic test-score archive.
            "logistic": REPO_ROOT / "models" / "model_a" / "final_logistic_test_scores.npz",
            # Model A Isolation Forest test-score archive.
            "isolation_forest": REPO_ROOT / "models" / "model_a" / "if_final_test_scores.npz",
        # Finish the Model A archive map.
        },
    # Finish the Model A dataset specification.
    },
    # Model B uses its three final test-score archives.
    {
        # Stored metrics key for Model B.
        "key": "model_b",
        # Figure column title for Model B.
        "display_name": "Model B",
        # Map each estimator to its accepted primary test-score archive.
        "archives": {
            # Model B XGBoost test-score archive.
            "xgboost": REPO_ROOT / "models" / "model_b" / "final_xgboost_test_scores.npz",
            # Model B logistic test-score archive.
            "logistic": REPO_ROOT / "models" / "model_b" / "final_logistic_test_scores.npz",
            # Model B Isolation Forest test-score archive.
            "isolation_forest": REPO_ROOT / "models" / "model_b" / "if_final_test_scores.npz",
        # Finish the Model B archive map.
        },
    # Finish the Model B dataset specification.
    },
    # IEEE-CIS uses only its primary test-score archives.
    {
        # Stored metrics key for IEEE-CIS primary.
        "key": "ieee_cis_primary",
        # Figure column title for IEEE-CIS.
        "display_name": "IEEE-CIS",
        # Map each estimator to its accepted primary test-score archive.
        "archives": {
            # IEEE-CIS primary XGBoost test-score archive.
            "xgboost": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_xgboost.npz",
            # IEEE-CIS primary logistic test-score archive.
            "logistic": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_logistic.npz",
            # IEEE-CIS primary Isolation Forest test-score archive.
            "isolation_forest": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_isolation_forest.npz",
        # Finish the IEEE-CIS primary archive map.
        },
    # Finish the IEEE-CIS primary dataset specification.
    },
# Finish the ordered dataset specification tuple.
)

# Read one stored JSON file as UTF-8 and fail clearly when it is missing.
def _load_json(path):
    # Normalise the input path to a Path instance.
    source = Path(path)
    # Stop with a clear error when a required stored input is absent.
    if not source.is_file():
        # Raise a descriptive FileNotFoundError naming the missing input.
        raise FileNotFoundError(f"Stored metrics file not found: {source}")
    # Parse and return the stored JSON object.
    return json.loads(source.read_text(encoding="utf-8"))


# Load labels and scores from one stored NPZ test-score archive without pickle.
def _load_scores(path):
    # Normalise the input archive path to a Path instance.
    source = Path(path)
    # Stop with a clear error when an accepted archive is missing.
    if not source.is_file():
        # Raise a descriptive FileNotFoundError naming the missing archive.
        raise FileNotFoundError(f"Stored score archive not found: {source}")
    # Open the archive read-only and require plain arrays rather than pickled objects.
    with np.load(source, allow_pickle=False) as archive:
        # List required keys absent from this archive.
        missing = [key for key in ("label", "score") if key not in archive.files]
        # Refuse archives that lack the required label or score arrays.
        if missing:
            # Raise a clear error naming the archive and missing keys.
            raise KeyError(f"Missing keys {missing} in score archive: {source}")
        # Read stored labels as a flat integer array.
        labels = np.asarray(archive["label"], dtype=np.int64).ravel()
        # Read stored scores as a flat floating-point array.
        scores = np.asarray(archive["score"], dtype=np.float64).ravel()
    # Require labels and scores to have identical row counts.
    if labels.shape != scores.shape:
        # Raise a clear error when the stored arrays disagree in length.
        raise ValueError(f"Label and score lengths differ in {source}")
    # Refuse empty archives because no curve or metric can be derived.
    if labels.size == 0:
        # Raise a clear error naming the empty archive.
        raise ValueError(f"Empty score archive: {source}")
    # Require stored labels to be binary zero/one values.
    if not np.all(np.isin(labels, (0, 1))):
        # Raise a clear error when labels contain unexpected values.
        raise ValueError(f"Non-binary labels in score archive: {source}")
    # Return the validated labels and scores for metric computation.
    return labels, scores


# Compute precision, recall, and F1 across the full unique-score threshold sweep plus the frozen threshold.
def _full_threshold_sweep(labels, scores, frozen_threshold):
    # Sort rows by stored score while preserving deterministic tie order.
    order = np.argsort(scores, kind="mergesort")
    # Reorder stored scores into ascending order for searchsorted threshold lookup.
    sorted_scores = scores[order]
    # Reorder stored labels to match the sorted scores.
    sorted_labels = labels[order]
    # Count all stored positive labels once for recall and false-negative counts.
    total_positives = int(np.sum(sorted_labels))
    # Read the total number of stored test rows.
    row_count = int(sorted_scores.size)
    # Collect every distinct stored score as a threshold candidate.
    unique_scores = np.unique(sorted_scores)
    # Add the exact frozen threshold so the sweep contains the stored operating point.
    thresholds = np.unique(np.concatenate((unique_scores, np.array([float(frozen_threshold)], dtype=np.float64))))
    # Find the first sorted score at or above each threshold under the >= convention.
    first_positive = np.searchsorted(sorted_scores, thresholds, side="left")
    # Build a leading-zero cumulative sum of sorted positive labels.
    cumulative_positives = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(sorted_labels, dtype=np.int64)))
    # Count true positives at or above each threshold as total positives minus positives below it.
    true_positives = total_positives - cumulative_positives[first_positive]
    # Count predicted positives at or above each threshold from the suffix row count.
    predicted_positives = row_count - first_positive
    # Count false positives as predicted positives minus true positives.
    false_positives = predicted_positives - true_positives
    # Count false negatives as total positives minus true positives.
    false_negatives = total_positives - true_positives
    # Compute precision while mapping empty predicted-positive sets to 0.0.
    precision = np.divide(
        # Use the true-positive count as the numerator.
        true_positives.astype(np.float64),
        # Use the predicted-positive count as the denominator.
        predicted_positives.astype(np.float64),
        # Allocate an output array of the required floating-point shape.
        out=np.zeros(true_positives.shape, dtype=np.float64),
        # Only divide where at least one prediction is positive.
        where=predicted_positives > 0,
    # Finish the safe precision division.
    )
    # Compute recall while mapping an empty positive-label set to all zeros.
    recall = (
        # Divide true positives by total stored positives.
        true_positives.astype(np.float64) / float(total_positives)
        # Fall back to zeros only when the archive has no positive labels.
        if total_positives
        # Allocate a zero recall array matching the sweep length otherwise.
        else np.zeros(true_positives.shape, dtype=np.float64)
    # Finish the recall calculation.
    )
    # Build the F1 denominator from twice true positives plus false positives and false negatives.
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    # Compute F1 while mapping undefined denominators to 0.0.
    f1 = np.divide(
        # Use twice the true-positive count as the F1 numerator.
        2.0 * true_positives.astype(np.float64),
        # Use the count-derived F1 denominator.
        f1_denominator.astype(np.float64),
        # Allocate an output array of the required floating-point shape.
        out=np.zeros(true_positives.shape, dtype=np.float64),
        # Only divide where the F1 denominator is non-zero.
        where=f1_denominator > 0,
    # Finish the safe F1 division.
    )
    # Return the full sweep arrays for downsampling and aggregate serialization.
    return thresholds, precision, recall, f1


# Select at most MAX_POINTS sweep indices while preserving both endpoints and the exact frozen threshold.
def _select_sweep_indices(length, frozen_index, max_points=MAX_POINTS):
    # Keep every index when the full sweep already respects the maximum point cap.
    if length <= max_points:
        # Return all indices in ascending order.
        return np.arange(length, dtype=int)
    # Reserve the two endpoints and the frozen threshold index in the selected set.
    required = np.unique(np.array([0, length - 1, int(frozen_index)], dtype=int))
    # Read how many additional evenly spaced indices can still be selected.
    remaining = max_points - int(required.size)
    # Stop immediately if the required indices already fill the point budget.
    if remaining <= 0:
        # Return the reserved required indices sorted in ascending order.
        return required[:max_points]
    # Build every valid index in the full sweep.
    all_indices = np.arange(length, dtype=int)
    # Exclude the already reserved indices from the optional sampling pool.
    available = np.setdiff1d(all_indices, required)
    # Choose evenly spaced positions across the optional indices.
    positions = np.unique(np.rint(np.linspace(0, available.size - 1, remaining)).astype(int))
    # Combine the reserved indices with the evenly spaced optional selections.
    selected = np.union1d(required, available[positions])
    # Fill any remaining slots deterministically if rounding collapsed optional positions.
    if selected.size < max_points:
        # List optional indices that were not selected yet.
        leftover = np.setdiff1d(available, selected)
        # Add enough leftover indices to reach the exact point cap.
        selected = np.union1d(selected, leftover[: max_points - selected.size])
    # Return the selected indices sorted in ascending threshold order.
    return np.sort(selected)


# Compute 10 equal-count quantile bins of mean score versus observed fraud rate.
def _calibration_curve(labels, scores, n_bins=CALIBRATION_BINS):
    # Sort rows by stored score while preserving deterministic tie order.
    order = np.argsort(scores, kind="mergesort")
    # Reorder stored scores into ascending order for quantile-bin splitting.
    sorted_scores = scores[order]
    # Reorder stored labels to match the sorted scores.
    sorted_labels = labels[order]
    # Split sorted row positions into equal-count contiguous quantile bins.
    chunks = np.array_split(np.arange(sorted_scores.size), n_bins)
    # Initialise the mean-score list for each non-empty bin.
    mean_scores = []
    # Initialise the observed-fraud-rate list for each non-empty bin.
    observed_rates = []
    # Initialise the row-count list for each non-empty bin.
    bin_rows = []
    # Initialise the positive-count list for each non-empty bin.
    bin_positives = []
    # Visit each equal-count quantile chunk in ascending score order.
    for chunk in chunks:
        # Skip an empty chunk only if a tiny dataset had fewer rows than bins.
        if chunk.size == 0:
            # Continue to the next quantile chunk without adding an undefined bin.
            continue
        # Record the mean stored score for this quantile bin.
        mean_scores.append(float(np.mean(sorted_scores[chunk])))
        # Record the observed fraud rate for this quantile bin.
        observed_rates.append(float(np.mean(sorted_labels[chunk])))
        # Record the number of stored rows in this quantile bin.
        bin_rows.append(int(chunk.size))
        # Record the number of fraud labels in this quantile bin.
        bin_positives.append(int(np.sum(sorted_labels[chunk])))
    # Return the aggregate quantile-bin record without any raw rows or identifiers.
    return {
        # Store the mean-score axis label without claiming calibrated probability.
        "x_label": "Mean predicted score",
        # Store the observed-fraud-rate axis label.
        "y_label": "Observed fraud rate",
        # Describe the equal-count quantile binning used for the check.
        "binning": "equal-count quantile bins (deciles)",
        # Store the requested number of quantile bins.
        "bin_count": n_bins,
        # Store the observed bin count produced by the equal-count split.
        "actual_bin_count": len(mean_scores),
        # Store the mean score coordinates for the non-empty bins.
        "x": mean_scores,
        # Store the observed fraud rate coordinates for the non-empty bins.
        "y": observed_rates,
        # Store the aggregate row count for each bin.
        "bin_rows": bin_rows,
        # Store the aggregate positive count for each bin.
        "bin_positives": bin_positives,
        # Store the number of plotted quantile-bin points.
        "point_count": len(mean_scores),
    # Finish the calibration-check aggregate record.
    }


# Build the aggregate threshold and quantile-bin payload from stored scores and stored complete metrics.
def build_threshold_payload(metrics_path=DEFAULT_METRICS_PATH):
    # Read the stored complete metrics JSON that supplies frozen thresholds and reference values.
    stored_metrics = _load_json(metrics_path)
    # Build the ordered dataset mapping for the aggregate output.
    datasets = {}
    # Walk the three accepted primary dataset specifications in column order.
    for spec in DATASET_SPECS:
        # Read the stored metrics key for this dataset.
        dataset_key = spec["key"]
        # Refuse a metrics file missing the required dataset block.
        if dataset_key not in stored_metrics:
            # Raise a clear error naming the missing dataset key.
            raise KeyError(f"Missing dataset {dataset_key!r} in {metrics_path}")
        # Read the stored per-estimator metrics for this dataset.
        dataset_metrics = stored_metrics[dataset_key]
        # Build the ordered estimator mapping for this dataset.
        estimators_payload = {}
        # Track the dataset row count from stored metrics for prevalence.
        dataset_rows = None
        # Track the dataset positive count from stored metrics for prevalence.
        dataset_positives = None
        # Walk every required estimator archive for this dataset.
        for estimator_key in ESTIMATOR_KEYS:
            # Refuse a metrics file missing the required estimator block.
            if estimator_key not in dataset_metrics:
                # Raise a clear error naming the missing estimator key.
                raise KeyError(f"Missing estimator {estimator_key!r} in dataset {dataset_key!r}")
            # Read the stored frozen metrics record for this estimator.
            stored = dataset_metrics[estimator_key]
            # Resolve the accepted primary score archive for this estimator.
            archive_path = spec["archives"][estimator_key]
            # Load stored labels and scores from the archive without re-scoring.
            labels, scores = _load_scores(archive_path)
            # Read the stored test row count needed for validation and prevalence.
            stored_rows = int(stored["rows"])
            # Read the stored positive count needed for validation and prevalence.
            stored_positives = int(stored["positives"])
            # Require archive rows to equal the stored complete-metrics row count.
            if labels.size != stored_rows:
                # Raise a clear error when the archive and stored metrics disagree.
                raise ValueError(f"Row count mismatch for {dataset_key}/{estimator_key}")
            # Require archive positives to equal the stored complete-metrics positive count.
            if int(labels.sum()) != stored_positives:
                # Raise a clear error when the archive and stored labels disagree.
                raise ValueError(f"Positive count mismatch for {dataset_key}/{estimator_key}")
            # Record the stored dataset totals once for prevalence metadata.
            if dataset_rows is None:
                # Store stored dataset row count.
                dataset_rows = stored_rows
                # Store stored dataset positive count.
                dataset_positives = stored_positives
            # Read the stored frozen threshold value from complete-metrics-raw.json.
            frozen_threshold = float(stored["threshold"])
            # Compute the complete unique-score sweep including the exact frozen threshold.
            full_thresholds, full_precision, full_recall, full_f1 = _full_threshold_sweep(
                # Pass stored labels into the sweep computation.
                labels,
                # Pass stored scores into the sweep computation.
                scores,
                # Pass the stored frozen threshold into the sweep computation.
                frozen_threshold,
            # Finish the full-sweep computation call.
            )
            # Find the exact frozen-threshold index in the full sorted sweep.
            frozen_full_index = int(np.searchsorted(full_thresholds, frozen_threshold))
            # Require the located full-sweep threshold to equal the stored frozen threshold exactly.
            if float(full_thresholds[frozen_full_index]) != frozen_threshold:
                # Raise a clear error if the frozen threshold is missing from the sweep.
                raise ValueError(f"Frozen threshold missing from sweep for {dataset_key}/{estimator_key}")
            # Read precision computed from stored scores at the frozen threshold.
            frozen_precision = float(full_precision[frozen_full_index])
            # Read recall computed from stored scores at the frozen threshold.
            frozen_recall = float(full_recall[frozen_full_index])
            # Read F1 computed from stored scores at the frozen threshold.
            frozen_f1 = float(full_f1[frozen_full_index])
            # Read the stored reference precision value for validation.
            stored_precision = float(stored["precision"])
            # Replace the stored NaN precision convention with 0.0 for empty prediction sets.
            expected_precision = 0.0 if math.isnan(stored_precision) else stored_precision
            # Refuse a sweep precision that disagrees with the stored reference beyond tolerance.
            if abs(frozen_precision - expected_precision) > METRIC_TOLERANCE:
                # Raise a clear error naming the mismatching dataset and estimator.
                raise ValueError(f"Precision mismatch for {dataset_key}/{estimator_key}")
            # Read the stored reference recall value for validation.
            stored_recall = float(stored["recall"])
            # Refuse a sweep recall that disagrees with the stored reference beyond tolerance.
            if abs(frozen_recall - stored_recall) > METRIC_TOLERANCE:
                # Raise a clear error naming the mismatching dataset and estimator.
                raise ValueError(f"Recall mismatch for {dataset_key}/{estimator_key}")
            # Read the stored reference F1 value for validation.
            stored_f1 = float(stored["f1"])
            # Refuse a sweep F1 that disagrees with the stored reference beyond tolerance.
            if abs(frozen_f1 - stored_f1) > METRIC_TOLERANCE:
                # Raise a clear error naming the mismatching dataset and estimator.
                raise ValueError(f"F1 mismatch for {dataset_key}/{estimator_key}")
            # Select at most 200 sweep indices preserving endpoints and the frozen threshold.
            selected_indices = _select_sweep_indices(full_thresholds.size, frozen_full_index)
            # Downsample the sweep thresholds to plain JSON-serializable floats.
            selected_thresholds = [float(full_thresholds[index]) for index in selected_indices]
            # Downsample the sweep precision values to plain JSON-serializable floats.
            selected_precision = [float(full_precision[index]) for index in selected_indices]
            # Downsample the sweep recall values to plain JSON-serializable floats.
            selected_recall = [float(full_recall[index]) for index in selected_indices]
            # Downsample the sweep F1 values to plain JSON-serializable floats.
            selected_f1 = [float(full_f1[index]) for index in selected_indices]
            # Find the frozen threshold position inside the downsampled sweep.
            frozen_selected_index = int(np.where(selected_indices == frozen_full_index)[0][0])
            # Compute 10 equal-count quantile bins of mean score versus observed fraud rate.
            calibration_curve = _calibration_curve(labels, scores, CALIBRATION_BINS)
            # Build the aggregate estimator record with bounded sweeps and scalar summaries.
            estimators_payload[estimator_key] = {
                # Store the estimator display label used by figure titles and legend.
                "display_name": ESTIMATOR_DISPLAY[estimator_key],
                # Store the accepted primary archive relative path for traceability.
                "score_archive": archive_path.relative_to(REPO_ROOT).as_posix(),
                # Store archive test row count.
                "rows": stored_rows,
                # Store archive positive count.
                "positives": stored_positives,
                # Store the frozen threshold read from complete-metrics-raw.json.
                "frozen_threshold": frozen_threshold,
                # Store the frozen-threshold operating point counts from stored metrics and computed metrics.
                "frozen_operating_point": {
                    # Store stored true-positive count.
                    "tp": int(stored["tp"]),
                    # Store stored false-positive count.
                    "fp": int(stored["fp"]),
                    # Store stored false-negative count.
                    "fn": int(stored["fn"]),
                    # Store stored true-negative count.
                    "tn": int(stored["tn"]),
                    # Store precision computed from stored scores at the frozen threshold.
                    "precision": frozen_precision,
                    # Store recall computed from stored scores at the frozen threshold.
                    "recall": frozen_recall,
                    # Store F1 computed from stored scores at the frozen threshold.
                    "f1": frozen_f1,
                # Finish the frozen operating point record.
                },
                # Store the downsampled threshold sweep and its bounded metric lists.
                "threshold_sweep": {
                    # Store threshold axis label.
                    "x_label": "Threshold",
                    # Store combined metric axis label.
                    "y_label": "Precision / recall / F1",
                    # Store at most 200 threshold coordinates.
                    "thresholds": selected_thresholds,
                    # Store at most 200 precision values aligned with thresholds.
                    "precision": selected_precision,
                    # Store at most 200 recall values aligned with thresholds.
                    "recall": selected_recall,
                    # Store at most 200 F1 values aligned with thresholds.
                    "f1": selected_f1,
                    # Store the number of downsampled sweep points.
                    "point_count": len(selected_thresholds),
                    # Store the downsampled index of the exact frozen threshold.
                    "frozen_index": frozen_selected_index,
                    # Describe the sweep downsampling policy for traceability.
                    "downsampling": "evenly spaced unique-score thresholds preserving endpoints and frozen threshold",
                # Finish the threshold sweep record.
                },
                # Store the 10-bin quantile calibration-check aggregate.
                "calibration_curve": calibration_curve,
            # Finish the estimator aggregate record.
            }
        # Build the dataset aggregate record with its curve and prevalence metadata.
        datasets[dataset_key] = {
            # Store the dataset display label used by figure column titles.
            "display_name": spec["display_name"],
            # Store the final estimator chosen for this dataset's figure panels.
            "final_estimator": DATASET_FINAL_ESTIMATORS[dataset_key],
            # Store stored test row count for this dataset.
            "rows": dataset_rows,
            # Store stored positive count for this dataset.
            "positives": dataset_positives,
            # Store stored positive prevalence for aggregate context.
            "prevalence": float(dataset_positives) / float(dataset_rows) if dataset_rows else 0.0,
            # Store all three estimator aggregate records.
            "estimators": estimators_payload,
        # Finish the dataset aggregate record.
        }
    # Return the aggregate-only payload with point-cap metadata and the calibration caveat.
    return {
        # Record the maximum allowed number of sweep points per curve.
        "max_points": MAX_POINTS,
        # Record the requested quantile bin count.
        "calibration_bins": CALIBRATION_BINS,
        # Record the explicit note that scores are not calibrated probabilities.
        "interpretation_note": INTERPRETATION_NOTE,
        # Record the ordered aggregate datasets and curves.
        "datasets": datasets,
    # Finish the aggregate payload.
    }


# Write the aggregate threshold payload to JSON, creating its parent directory when needed.
def write_raw_json(payload, output_path=DEFAULT_OUTPUT_JSON):
    # Normalise the output path to a Path instance.
    destination = Path(output_path)
    # Create the output directory if it does not exist yet.
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Serialize the aggregate payload with deterministic indentation and no NaN tokens.
    text = json.dumps(payload, indent=2, allow_nan=False)
    # Write the JSON text as UTF-8 with a trailing newline.
    destination.write_text(text + "\n", encoding="utf-8")
    # Return the written path for callers and CLI reporting.
    return destination


# Draw the 2 x 3 threshold-sweep and quantile-bin reliability figure from the aggregate payload.
def write_figure(payload, output_path=DEFAULT_OUTPUT_FIGURE):
    # Normalise the output path to a Path instance.
    destination = Path(output_path)
    # Create the figure output directory if it does not exist yet.
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Set compact paper typography with every font size at or above 6 pt.
    style = {
        # Use DejaVu Sans for portable text rendering.
        "font.family": "DejaVu Sans",
        # Set the base font size to 7 pt.
        "font.size": 7.0,
        # Hide top spines across all six panels.
        "axes.spines.top": False,
        # Hide right spines across all six panels.
        "axes.spines.right": False,
        # Set line widths thin enough for six compact panels.
        "axes.linewidth": 0.6,
        # Set panel titles to 7.5 pt.
        "axes.titlesize": 7.5,
        # Set axis labels to 7 pt.
        "axes.labelsize": 7.0,
        # Set x tick labels to 6 pt.
        "xtick.labelsize": 6.0,
        # Set y tick labels to 6 pt.
        "ytick.labelsize": 6.0,
        # Set figure suptitle size to 9 pt.
        "figure.titlesize": 9.0,
    # Finish the local style mapping.
    }
    # Define colourblind-safe colours for precision, recall, and F1 curves.
    precision_colour = "#0072B2"
    # Use vermilion for recall curves.
    recall_colour = "#D55E00"
    # Use green for F1 curves.
    f1_colour = "#009E73"
    # Use grey for the quantile-bin curve and reference lines.
    reference_colour = "#6E6E6E"
    # Apply the local style only while creating and saving this figure.
    with plt.rc_context(style):
        # Create a 2 x 3 panel grid on a 7.0-inch-wide constrained canvas.
        fig, axes = plt.subplots(
            # Two rows separate threshold sweeps above quantile-bin reliability checks.
            2,
            # Three columns separate Model A, Model B, and IEEE-CIS.
            len(DATASET_SPECS),
            # Fix the figure width to 7.0 inches and height to the compact paper height.
            figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
            # Use constrained layout to prevent overlap among titles, labels, and axes.
            layout="constrained",
        # Finish the subplots call.
        )
        # Walk the three dataset columns in the required left-to-right order.
        for column_index, spec in enumerate(DATASET_SPECS):
            # Read the aggregate dataset record for this column.
            dataset = payload["datasets"][spec["key"]]
            # Read the final estimator key required for this dataset's two panels.
            final_estimator = dataset["final_estimator"]
            # Read the aggregate record for the final estimator.
            record = dataset["estimators"][final_estimator]
            # Select the top threshold-sweep axis for this dataset column.
            sweep_ax = axes[0][column_index]
            # Select the bottom quantile-bin reliability axis for this dataset column.
            calibration_ax = axes[1][column_index]
            # Read the threshold sweep aggregate record.
            sweep = record["threshold_sweep"]
            # Draw the frozen-threshold vertical line first so metric curves stay on top.
            sweep_ax.axvline(record["frozen_threshold"], color=reference_colour, linestyle="--", linewidth=0.9, zorder=1)
            # Draw the precision-versus-threshold curve from stored aggregate points.
            sweep_ax.plot(sweep["thresholds"], sweep["precision"], color=precision_colour, linewidth=1.2, zorder=2)
            # Draw the recall-versus-threshold curve from stored aggregate points.
            sweep_ax.plot(sweep["thresholds"], sweep["recall"], color=recall_colour, linewidth=1.2, zorder=2)
            # Draw the F1-versus-threshold curve from stored aggregate points.
            sweep_ax.plot(sweep["thresholds"], sweep["f1"], color=f1_colour, linewidth=1.2, zorder=2)
            # Set the threshold axis to the complete score range.
            sweep_ax.set_xlim(0.0, 1.0)
            # Set the metric axis to the complete precision/recall/F1 range with headroom.
            sweep_ax.set_ylim(0.0, 1.02)
            # Label the threshold-sweep x axis.
            sweep_ax.set_xlabel("Threshold")
            # Label the threshold-sweep y axis.
            sweep_ax.set_ylabel("Metric value")
            # Title the top panel with the dataset and final estimator names.
            sweep_ax.set_title(f"{dataset['display_name']} ({record['display_name']})")
            # Read the quantile-bin calibration-check aggregate record.
            calibration = record["calibration_curve"]
            # Draw the diagonal chance/reference line first so the quantile-bin curve stays on top.
            calibration_ax.plot([0.0, 1.0], [0.0, 1.0], color="#8C8C8C", linestyle=":", linewidth=0.9, zorder=1)
            # Draw the 10-bin mean-score versus observed-fraud-rate check curve.
            calibration_ax.plot(
                # Use mean stored score as the bin x coordinate.
                calibration["x"],
                # Use observed fraud rate as the bin y coordinate.
                calibration["y"],
                # Use the quantile-bin reference colour for the line and markers.
                color=reference_colour,
                # Connect quantile-bin points with a thin line.
                linewidth=1.2,
                # Mark each quantile bin with a small circle.
                marker="o",
                # Size markers so they remain visible in the compact panel.
                markersize=3.6,
                # Draw only the quantile-bin points with connecting line.
                zorder=2,
            # Finish the quantile-bin curve plot call.
            )
            # Set the mean-score axis to the complete score range.
            calibration_ax.set_xlim(0.0, 1.0)
            # Set the observed-fraud-rate axis to the complete rate range for honest diagonal comparison.
            calibration_ax.set_ylim(0.0, 1.0)
            # Label the quantile-bin x axis without claiming calibrated probabilities.
            calibration_ax.set_xlabel("Mean predicted score")
            # Label the quantile-bin y axis.
            calibration_ax.set_ylabel("Observed fraud rate")
            # Title the bottom panel as a reliability check, not a calibration claim.
            calibration_ax.set_title(f"{dataset['display_name']} — quantile bins")
        # Build shared legend handles for the three threshold-sweep metrics.
        legend_handles = [
            # Add one legend handle for each row-1 metric curve.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the precision curve colour.
                color=precision_colour,
                # Match the precision curve line width.
                linewidth=1.2,
                # Label the precision curve.
                label="Precision",
            # Finish the precision legend handle.
            ),
            # Add the recall legend handle next.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the recall curve colour.
                color=recall_colour,
                # Match the recall curve line width.
                linewidth=1.2,
                # Label the recall curve.
                label="Recall",
            # Finish the recall legend handle.
            ),
            # Add the F1 legend handle next.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the F1 curve colour.
                color=f1_colour,
                # Match the F1 curve line width.
                linewidth=1.2,
                # Label the F1 curve.
                label="F1",
            # Finish the F1 legend handle.
            ),
            # Add the 10-bin quantile curve legend handle.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the quantile-bin curve colour.
                color=reference_colour,
                # Match the quantile-bin curve line width.
                linewidth=1.2,
                # Match the quantile-bin circle marker.
                marker="o",
                # Match the quantile-bin marker size.
                markersize=3.6,
                # Label the quantile-bin curve as a reliability check.
                label="10 quantile bins",
            # Finish the quantile-bin legend handle.
            ),
            # Add the frozen-threshold vertical reference legend handle.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the frozen-threshold reference colour.
                color=reference_colour,
                # Match the frozen-threshold dashed style.
                linestyle="--",
                # Match the frozen-threshold line width.
                linewidth=0.9,
                # Label the frozen threshold reference line.
                label="Frozen threshold",
            # Finish the frozen-threshold legend handle.
            ),
            # Add the diagonal reference legend handle.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the diagonal reference colour.
                color="#8C8C8C",
                # Match the diagonal dotted style.
                linestyle=":",
                # Match the diagonal line width.
                linewidth=0.9,
                # Label the diagonal reference line.
                label="Diagonal",
            # Finish the diagonal legend handle.
            ),
        # Close the shared legend handle list.
        ]
        # Place the shared legend outside the lower edge so it cannot overlap data panels.
        fig.legend(
            # Draw all shared handles in the figure-level legend.
            handles=legend_handles,
            # Anchor the legend below the bottom row under constrained layout.
            loc="outside lower center",
            # Arrange the six handles in three columns over two compact rows.
            ncol=3,
            # Remove the legend frame to save space.
            frameon=False,
            # Keep legend text at the minimum required 6 pt size.
            fontsize=6.0,
            # Shorten legend handles so entries fit within the 7-inch width.
            handlelength=1.4,
            # Reduce spacing between legend columns.
            columnspacing=1.0,
        # Finish the figure-level legend call.
        )
        # Add a compact figure title above all six panels.
        fig.suptitle("Threshold sweeps and quantile-bin reliability checks", fontsize=9.0)
        # Save the 7.0-inch-wide figure at 200 dpi without tight bbox cropping.
        fig.savefig(destination, dpi=DPI)
        # Close the figure to release memory after writing.
        plt.close(fig)
    # Return the written figure path for callers and CLI reporting.
    return destination


# Parse command-line options for output overrides and the one-shot force flag.
def parse_args(argv=None):
    # Create an argument parser describing the threshold-calibration generator.
    parser = argparse.ArgumentParser(description="Generate P7 threshold-sweep and quantile-bin figures from stored scores.")
    # Add the one-shot overwrite guard escape hatch required by the task.
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    # Allow tests and callers to redirect the aggregate JSON output path.
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Aggregate JSON output path.")
    # Allow tests and callers to redirect the figure PNG output path.
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_OUTPUT_FIGURE, help="Figure PNG output path.")
    # Return the parsed command-line arguments.
    return parser.parse_args(argv)


# Run the generator with the one-shot overwrite guard checked before any heavy computation.
def main(argv=None):
    # Parse command-line arguments to obtain output paths and force state.
    args = parse_args(argv)
    # Build the list of output paths that already exist on disk.
    existing_outputs = [path for path in (Path(args.output_json), Path(args.output_figure)) if path.exists()]
    # Refuse to overwrite any existing output unless the caller supplied --force.
    if existing_outputs and not args.force:
        # Format the existing paths for a clear error message.
        names = ", ".join(str(path) for path in existing_outputs)
        # Print the refusal message to stderr with the required --force hint.
        print(f"Refusing to overwrite existing output: {names}. Use --force to overwrite.", file=sys.stderr)
        # Return a nonzero exit status so scripts and tests see the refusal.
        return 1
    # Build the aggregate payload from the accepted stored scores and metrics.
    payload = build_threshold_payload(DEFAULT_METRICS_PATH)
    # Write the aggregate JSON output to the requested path.
    json_path = write_raw_json(payload, args.output_json)
    # Write the 2 x 3 threshold and quantile-bin figure to the requested path.
    figure_path = write_figure(payload, args.output_figure)
    # Print the written JSON path for command-line feedback.
    print(json_path)
    # Print the written figure path for command-line feedback.
    print(figure_path)
    # Return zero to indicate successful generation.
    return 0


# Execute the CLI only when this file is run as a script.
if __name__ == "__main__":
    # Exit with the status returned by main.
    raise SystemExit(main())
