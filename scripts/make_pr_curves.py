# Purpose: Generate the A38 PR/ROC figure and bounded aggregate curve JSON from stored test-window scores and frozen metrics.
# Inputs: Accepted primary test-score NPZ archives under models/ and docs/complete-metrics-raw.json, all read-only.
# Outputs: docs/pr-curves-raw.json (aggregates, <=200 points per curve, AP/AUC) and docs/figures/figP6_pr_roc_curves.png (7.0 in wide, 200 dpi).
# How to run: .venv\Scripts\python.exe scripts\make_pr_curves.py [--force]
# Used by: docs/figures.md, docs/pr-curves-raw.json, docs/figures/figP6_pr_roc_curves.png, and tests/test_make_pr_curves.py.

# Use argparse for the one-shot overwrite guard and optional --force switch.
import argparse

# Use json to read stored complete metrics and write the aggregate curve payload.
import json

# Use sys to print guard errors to stderr and expose command exit status.
import sys

# Use pathlib to resolve repository-relative input and output paths.
from pathlib import Path

# Use numpy to load stored score arrays and downsample curve coordinates.
import numpy as np

# Use matplotlib for headless 200 dpi PNG rendering of the six panels.
import matplotlib

# Select the non-interactive Agg backend so generation works in tests and CI without a display.
matplotlib.use("Agg")

# Use pyplot to create the 2 x 3 PR/ROC figure.
import matplotlib.pyplot as plt

# Use Line2D to build shared figure-legend handles for curves and reference lines.
from matplotlib.lines import Line2D

# Use sklearn precision_recall_curve to derive the stored-score PR curve coordinates.
from sklearn.metrics import precision_recall_curve

# Use sklearn average_precision_score to compute AP from stored test-window scores.
from sklearn.metrics import average_precision_score

# Use sklearn roc_curve to derive the stored-score ROC curve coordinates.
from sklearn.metrics import roc_curve

# Use sklearn roc_auc_score to compute ROC AUC from stored test-window scores.
from sklearn.metrics import roc_auc_score

# Resolve the repository root from this script so defaults work from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Point the default stored metrics input at docs/complete-metrics-raw.json.
DEFAULT_METRICS_PATH = REPO_ROOT / "docs" / "complete-metrics-raw.json"

# Point the default aggregate JSON output at docs/pr-curves-raw.json.
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs" / "pr-curves-raw.json"

# Point the default figure output at docs/figures/figP6_pr_roc_curves.png.
DEFAULT_OUTPUT_FIGURE = REPO_ROOT / "docs" / "figures" / "figP6_pr_roc_curves.png"

# Cap every stored curve point list at the task's 200-point maximum.
MAX_POINTS = 200

# Render the paper figure at 200 dpi.
DPI = 200

# Set the figure canvas width to exactly 7.0 inches as required for P6.
FIGURE_WIDTH_IN = 7.0

# Set the figure canvas height tall enough for two rows and a shared legend without overlap.
FIGURE_HEIGHT_IN = 5.8

# Require recomputed AP and AUC to agree with stored metrics within the task's 1e-6 tolerance.
METRIC_TOLERANCE = 1e-6

# List estimator keys in the task's requested curve order.
ESTIMATOR_KEYS = ("xgboost", "logistic", "isolation_forest")

# Map each stored estimator key to the label shown in the figure legend.
ESTIMATOR_DISPLAY = {
    # Display label for the XGBoost curve.
    "xgboost": "XGBoost",
    # Display label for the logistic curve.
    "logistic": "Logistic",
    # Display label for the Isolation Forest curve.
    "isolation_forest": "Isolation Forest",
# Finish the estimator display-label mapping.
}

# Use an Okabe-Ito colourblind-safe colour for each estimator curve.
ESTIMATOR_COLOURS = {
    # Blue identifies the XGBoost curve.
    "xgboost": "#0072B2",
    # Vermilion identifies the logistic curve.
    "logistic": "#D55E00",
    # Green identifies the Isolation Forest curve.
    "isolation_forest": "#009E73",
# Finish the estimator colour mapping.
}

# Use neutral grey for prevalence and chance reference lines.
REFERENCE_COLOUR = "#6E6E6E"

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


# Downsample paired curve coordinates to at most MAX_POINTS while keeping both endpoints.
def _downsample(x_values, y_values):
    # Convert curve x coordinates to a floating array for deterministic serialization.
    x_array = np.asarray(x_values, dtype=np.float64).ravel()
    # Convert curve y coordinates to a floating array for deterministic serialization.
    y_array = np.asarray(y_values, dtype=np.float64).ravel()
    # Require paired coordinate arrays to have identical lengths.
    if x_array.size != y_array.size:
        # Raise a clear error when curve coordinates are not paired.
        raise ValueError("Curve x and y arrays must have equal length")
    # Read the original number of coordinate pairs.
    length = x_array.size
    # Keep every point when the curve is already within the point cap.
    if length <= MAX_POINTS:
        # Select every original coordinate index in order.
        indices = np.arange(length, dtype=int)
    # Otherwise choose evenly spaced indices including the first and last points.
    else:
        # Use rounded linspace positions and sort unique indices to preserve order.
        indices = np.unique(np.rint(np.linspace(0, length - 1, MAX_POINTS)).astype(int))
    # Return the selected x coordinates as plain JSON-serializable floats.
    return [float(x_array[index]) for index in indices], [float(y_array[index]) for index in indices]


# Compute a ratio from stored counts while mapping a zero denominator to 0.0.
def _safe_ratio(numerator, denominator):
    # Return the floating ratio only when the denominator is non-zero.
    if denominator:
        # Convert both stored counts to floats before dividing.
        return float(numerator) / float(denominator)
    # Use 0.0 when stored counts give an undefined ratio such as zero predicted positives.
    return 0.0


# Build the aggregate curve payload from stored scores and stored complete metrics.
def build_curves_payload(metrics_path=DEFAULT_METRICS_PATH):
    # Read the stored complete metrics JSON that supplies frozen counts and stored AUCs.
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
        # Walk the three required estimators in figure-curve order.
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
            # Read the stored test row count needed for prevalence and validation.
            stored_rows = int(stored["rows"])
            # Read the stored positive count needed for prevalence and validation.
            stored_positives = int(stored["positives"])
            # Require archive rows to equal the stored complete-metrics row count.
            if labels.size != stored_rows:
                # Raise a clear error when the archive and stored metrics disagree.
                raise ValueError(f"Row count mismatch for {dataset_key}/{estimator_key}")
            # Require archive positives to equal the stored complete-metrics positive count.
            if int(labels.sum()) != stored_positives:
                # Raise a clear error when the archive and stored labels disagree.
                raise ValueError(f"Positive count mismatch for {dataset_key}/{estimator_key}")
            # Record the first estimator's stored dataset totals for the prevalence line.
            if dataset_rows is None:
                # Store stored dataset row count.
                dataset_rows = stored_rows
                # Store stored dataset positive count.
                dataset_positives = stored_positives
            # Compute average precision directly from stored labels and scores.
            computed_ap = float(average_precision_score(labels, scores))
            # Compute ROC AUC directly from stored labels and scores.
            computed_auc = float(roc_auc_score(labels, scores))
            # Read the stored PR-AUC value for parity validation.
            stored_pr_auc = float(stored["pr_auc"])
            # Read the stored ROC-AUC value for parity validation.
            stored_roc_auc = float(stored["roc_auc"])
            # Refuse a stored-score AP that disagrees with complete-metrics-raw.json.
            if abs(computed_ap - stored_pr_auc) > METRIC_TOLERANCE:
                # Raise a clear error naming the mismatching dataset and estimator.
                raise ValueError(f"AP mismatch for {dataset_key}/{estimator_key}")
            # Refuse a stored-score AUC that disagrees with complete-metrics-raw.json.
            if abs(computed_auc - stored_roc_auc) > METRIC_TOLERANCE:
                # Raise a clear error naming the mismatching dataset and estimator.
                raise ValueError(f"ROC AUC mismatch for {dataset_key}/{estimator_key}")
            # Compute full PR curve coordinates from stored labels and scores.
            precision_values, recall_values, _pr_thresholds = precision_recall_curve(labels, scores)
            # Compute full ROC curve coordinates from stored labels and scores.
            fpr_values, tpr_values, _roc_thresholds = roc_curve(labels, scores, drop_intermediate=False)
            # Downsample PR recall coordinates to at most 200 points.
            pr_x, pr_y = _downsample(recall_values, precision_values)
            # Downsample ROC false-positive-rate coordinates to at most 200 points.
            roc_x, roc_y = _downsample(fpr_values, tpr_values)
            # Read stored frozen true-positive count for the operating point marker.
            tp = int(stored["tp"])
            # Read stored frozen false-positive count for the operating point marker.
            fp = int(stored["fp"])
            # Read stored frozen false-negative count for the operating point marker.
            fn = int(stored["fn"])
            # Read stored frozen true-negative count for the operating point marker.
            tn = int(stored["tn"])
            # Build the frozen operating point from the stored tp/fp/fn/tn counts.
            operating_point = {
                # Store frozen true positives from complete-metrics-raw.json.
                "tp": tp,
                # Store frozen false positives from complete-metrics-raw.json.
                "fp": fp,
                # Store frozen false negatives from complete-metrics-raw.json.
                "fn": fn,
                # Store frozen true negatives from complete-metrics-raw.json.
                "tn": tn,
                # Store PR precision derived from stored tp and fp.
                "precision": _safe_ratio(tp, tp + fp),
                # Store PR recall derived from stored tp and fn.
                "recall": _safe_ratio(tp, tp + fn),
                # Store ROC false-positive rate derived from stored fp and tn.
                "fpr": _safe_ratio(fp, fp + tn),
                # Store ROC true-positive rate derived from stored tp and fn.
                "tpr": _safe_ratio(tp, tp + fn),
            # Close the frozen operating point dictionary.
            }
            # Build the aggregate estimator record with bounded curves and scalar metrics.
            estimators_payload[estimator_key] = {
                # Store the estimator display label used by the figure.
                "display_name": ESTIMATOR_DISPLAY[estimator_key],
                # Store the accepted primary archive relative path for traceability.
                "score_archive": archive_path.relative_to(REPO_ROOT).as_posix(),
                # Store archive test row count.
                "rows": stored_rows,
                # Store archive positive count.
                "positives": stored_positives,
                # Store frozen validation-selected threshold from complete-metrics-raw.json.
                "frozen_threshold": stored["threshold"],
                # Store the frozen operating point counts and derived coordinates.
                "operating_point": operating_point,
                # Store the downsampled PR curve and its computed AP.
                "pr_curve": {
                    # Store PR curve x-coordinate name.
                    "x_label": "Recall",
                    # Store PR curve y-coordinate name.
                    "y_label": "Precision",
                    # Store at most 200 recall coordinates.
                    "x": pr_x,
                    # Store at most 200 precision coordinates.
                    "y": pr_y,
                    # Store the number of downsampled PR points.
                    "point_count": len(pr_x),
                    # Store AP recomputed from stored scores.
                    "average_precision": computed_ap,
                    # Store the complete-metrics PR-AUC reference value.
                    "stored_pr_auc": stored_pr_auc,
                # Finish the PR curve record.
                },
                # Store the downsampled ROC curve and its computed AUC.
                "roc_curve": {
                    # Store ROC curve x-coordinate name.
                    "x_label": "False positive rate",
                    # Store ROC curve y-coordinate name.
                    "y_label": "True positive rate",
                    # Store at most 200 false-positive-rate coordinates.
                    "x": roc_x,
                    # Store at most 200 true-positive-rate coordinates.
                    "y": roc_y,
                    # Store the number of downsampled ROC points.
                    "point_count": len(roc_x),
                    # Store ROC AUC recomputed from stored scores.
                    "roc_auc": computed_auc,
                    # Store the complete-metrics ROC-AUC reference value.
                    "stored_roc_auc": stored_roc_auc,
                # Finish the ROC curve record.
                },
            # Finish the estimator aggregate record.
            # Close the estimator aggregate record dictionary.
            }
        # Build the dataset aggregate record with its curve and prevalence metadata.
        datasets[dataset_key] = {
            # Store the dataset display label used by the figure column title.
            "display_name": spec["display_name"],
            # Store stored test row count for this dataset.
            "rows": dataset_rows,
            # Store stored positive count for this dataset.
            "positives": dataset_positives,
            # Store stored positive prevalence used by the dashed PR reference line.
            "prevalence": _safe_ratio(dataset_positives, dataset_rows),
            # Store all three estimator aggregate records in curve order.
            "estimators": estimators_payload,
        # Finish the dataset aggregate record.
        }
    # Return the aggregate-only payload with its 200-point cap metadata.
    return {
        # Record the maximum allowed number of curve points per coordinate list.
        "max_points": MAX_POINTS,
        # Record the ordered aggregate datasets and curves.
        "datasets": datasets,
    # Finish the aggregate payload.
    }


# Write the aggregate curve payload to JSON, creating its parent directory when needed.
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


# Draw the 2 x 3 PR/ROC figure from the aggregate payload only.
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
    # Apply the local style only while creating and saving this figure.
    with plt.rc_context(style):
        # Create a 2 x 3 panel grid on a 7.0-inch-wide constrained canvas.
        fig, axes = plt.subplots(
            # Two rows separate PR curves above ROC curves.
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
            # Select the top PR axis for this dataset column.
            pr_ax = axes[0][column_index]
            # Select the bottom ROC axis for this dataset column.
            roc_ax = axes[1][column_index]
            # Draw the dashed prevalence baseline first so estimator curves and markers stay on top.
            pr_ax.axhline(dataset["prevalence"], color=REFERENCE_COLOUR, linestyle="--", linewidth=0.8, zorder=1)
            # Draw the diagonal chance line first so ROC curves and markers stay on top.
            roc_ax.plot([0.0, 1.0], [0.0, 1.0], color=REFERENCE_COLOUR, linestyle="--", linewidth=0.8, zorder=1)
            # Draw all three estimator curves before markers so no curve hides an operating point.
            for estimator_key in ESTIMATOR_KEYS:
                # Read the aggregate estimator record for this curve.
                record = dataset["estimators"][estimator_key]
                # Use the estimator's fixed colourblind-safe curve colour.
                colour = ESTIMATOR_COLOURS[estimator_key]
                # Read the downsampled PR curve record.
                pr_curve = record["pr_curve"]
                # Draw the PR curve from stored-score recall and precision coordinates.
                pr_ax.plot(pr_curve["x"], pr_curve["y"], color=colour, linewidth=1.2, zorder=2)
                # Read the downsampled ROC curve record.
                roc_curve_record = record["roc_curve"]
                # Draw the ROC curve from stored-score false-positive and true-positive rates.
                roc_ax.plot(roc_curve_record["x"], roc_curve_record["y"], color=colour, linewidth=1.2, zorder=2)
            # Draw every frozen operating point after curves so all six markers remain visible.
            for estimator_key in ESTIMATOR_KEYS:
                # Read the aggregate estimator record for this operating point.
                record = dataset["estimators"][estimator_key]
                # Use the estimator's fixed colourblind-safe marker colour.
                colour = ESTIMATOR_COLOURS[estimator_key]
                # Read the frozen threshold operating point for this estimator.
                operating_point = record["operating_point"]
                # Mark the frozen threshold operating point on the PR panel.
                pr_ax.plot(
                    # Use the stored-count-derived recall as the PR marker x coordinate.
                    [operating_point["recall"]],
                    # Use the stored-count-derived precision as the PR marker y coordinate.
                    [operating_point["precision"]],
                    # Use a circle marker for the frozen threshold operating point.
                    marker="o",
                    # Size the marker so it remains visible in the compact panel.
                    markersize=4.6,
                    # Fill the marker with the same colour as its curve.
                    markerfacecolor=colour,
                    # Outline the marker in black for contrast on overlapping curves.
                    markeredgecolor="black",
                    # Use a thin marker outline.
                    markeredgewidth=0.6,
                    # Draw only the marker with no connecting line.
                    linestyle="none",
                    # Place markers above all curves and reference lines.
                    zorder=5,
                    # Keep markers fully visible when a frozen point lies on the axes boundary.
                    clip_on=False,
                # Finish the PR operating point marker call.
                )
                # Mark the frozen threshold operating point on the ROC panel.
                roc_ax.plot(
                    # Use the stored-count-derived false-positive rate as marker x.
                    [operating_point["fpr"]],
                    # Use the stored-count-derived true-positive rate as marker y.
                    [operating_point["tpr"]],
                    # Use a circle marker for the frozen threshold operating point.
                    marker="o",
                    # Match the PR marker size for consistent visual weight.
                    markersize=4.6,
                    # Fill the ROC marker with the estimator curve colour.
                    markerfacecolor=colour,
                    # Outline the ROC marker in black for contrast.
                    markeredgecolor="black",
                    # Use a thin marker outline.
                    markeredgewidth=0.6,
                    # Draw only the marker with no connecting line.
                    linestyle="none",
                    # Place markers above all curves and reference lines.
                    zorder=5,
                    # Keep markers fully visible when a frozen point lies on the axes boundary.
                    clip_on=False,
                # Finish the ROC operating point marker call.
                )
            # Set both PR axes to the complete probability range.
            pr_ax.set_xlim(0.0, 1.0)
            # Give the precision axis a little headroom above 1.0 for readability.
            pr_ax.set_ylim(0.0, 1.02)
            # Label the PR x axis with recall.
            pr_ax.set_xlabel("Recall")
            # Label the PR y axis with precision.
            pr_ax.set_ylabel("Precision")
            # Title the PR panel with the dataset display name.
            pr_ax.set_title(f"{dataset['display_name']} — PR")
            # Set both ROC axes to the complete false/true-positive range.
            roc_ax.set_xlim(0.0, 1.0)
            # Give the true-positive axis a little headroom above 1.0.
            roc_ax.set_ylim(0.0, 1.02)
            # Label the ROC x axis with the false-positive rate.
            roc_ax.set_xlabel("False positive rate")
            # Label the ROC y axis with the true-positive rate.
            roc_ax.set_ylabel("True positive rate")
            # Title the ROC panel with the dataset display name.
            roc_ax.set_title(f"{dataset['display_name']} — ROC")
        # Build shared legend handles for the three estimator curves.
        legend_handles = [
            # Add one colour swatch per estimator in the same order as the curves.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the estimator curve colour.
                color=ESTIMATOR_COLOURS[estimator_key],
                # Match the estimator curve line width.
                linewidth=1.2,
                # Label the handle with the estimator display name.
                label=ESTIMATOR_DISPLAY[estimator_key],
            # Finish one estimator legend handle.
            )
            # Visit estimators in required display order.
            for estimator_key in ESTIMATOR_KEYS
        # Finish the estimator legend handles list.
        ]
        # Add one legend handle explaining the frozen threshold operating point marker.
        legend_handles.append(
            # Use a circle marker with a black outline matching the plotted markers.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Use no connecting line for the marker-only handle.
                linestyle="none",
                # Use a circle marker matching the operating point marker.
                marker="o",
                # Set a legible marker size in the legend.
                markersize=4.2,
                # Fill the legend marker in white so its outline stays visible.
                markerfacecolor="white",
                # Outline the legend marker in black.
                markeredgecolor="black",
                # Label the handle as the frozen threshold operating point.
                label="Frozen threshold operating point",
            # Finish the operating point legend handle.
            )
        # Close the operating point legend append call.
        )
        # Add one shared legend handle explaining prevalence and chance reference lines.
        legend_handles.append(
            # Use the same grey dashed style as the plotted reference lines.
            Line2D(
                # Use an empty x sequence for a legend-only handle.
                [],
                # Use an empty y sequence for a legend-only handle.
                [],
                # Match the reference line colour.
                color=REFERENCE_COLOUR,
                # Match the reference line dashed style.
                linestyle="--",
                # Match the reference line width.
                linewidth=0.8,
                # Label the handle for both PR prevalence and ROC chance lines.
                label="PR prevalence / ROC chance",
            # Finish the reference line legend handle.
            )
        # Close the reference line legend append call.
        )
        # Place the shared legend outside the lower edge so it cannot overlap data panels.
        fig.legend(
            # Draw all shared handles in the figure-level legend.
            handles=legend_handles,
            # Anchor the legend below the bottom row under constrained layout.
            loc="outside lower center",
            # Arrange the five handles in three columns over two compact rows.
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
        fig.suptitle("Test-window precision-recall and ROC curves", fontsize=9.0)
        # Save the 7.0-inch-wide figure at 200 dpi without tight bbox cropping.
        fig.savefig(destination, dpi=DPI)
        # Close the figure to release memory after writing.
        plt.close(fig)
    # Return the written figure path for callers and CLI reporting.
    return destination


# Parse command-line options for output overrides and the one-shot force flag.
def parse_args(argv=None):
    # Create an argument parser describing the PR/ROC curve generator.
    parser = argparse.ArgumentParser(description="Generate PR/ROC curve figure and aggregate JSON from stored scores.")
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
    payload = build_curves_payload(DEFAULT_METRICS_PATH)
    # Write the aggregate JSON output to the requested path.
    json_path = write_raw_json(payload, args.output_json)
    # Write the 2 x 3 PR/ROC figure to the requested path.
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
