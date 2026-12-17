# Purpose: Compute complete binary classification metrics from saved test scores and frozen thresholds, and render the P6 report.
# Inputs: Saved test score npz files and frozen metric/threshold JSON files under models/ only; no data/ file is opened and no model is refit or rescored.
# Outputs: docs/complete-metrics-raw.json and docs/complete-metrics.md for all nine estimator/dataset combinations plus one do-nothing row per dataset.
# How to run: .venv\Scripts\python.exe -m src.models.step_report_complete_metrics
# Used by: the P6 complete-metrics report, its tests, and the thesis complete-metrics table.

# Parse optional output paths while keeping the documented default commands simple.
import argparse

# Read and write the metrics payload and source JSON files deterministically.
import json

# Use math.isnan and math.isclose for explicit NaN and tolerance handling.
import math

# Resolve repository-relative artifact and documentation paths from this file location.
from pathlib import Path

# Load saved label and score arrays without changing or writing them.
import numpy as np


# Resolve the repository root once from src/models/step_report_complete_metrics.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Define the estimator order used consistently in raw JSON and Markdown tables.
ESTIMATOR_ORDER = ("xgboost", "logistic", "isolation_forest")

# Define the dataset order used consistently in raw JSON and Markdown tables.
DATASET_ORDER = ("model_a", "model_b", "ieee_cis_primary")

# Map raw dataset keys to the human-readable table headings.
DATASET_DISPLAY_NAMES = {
    # Name the PaySim recipient-risk dataset clearly.
    "model_a": "Model A",
    # Name the synthetic account-takeover dataset clearly.
    "model_b": "Model B",
    # Name the primary IEEE-CIS configuration clearly.
    "ieee_cis_primary": "IEEE-CIS primary",
}

# Map raw estimator keys to the display labels used in the report.
ESTIMATOR_DISPLAY_NAMES = {
    # Label the all-negative baseline row explicitly.
    "do_nothing": "Do nothing",
    # Match the estimator capitalization used elsewhere in the project docs.
    "xgboost": "XGBoost",
    # Keep the logistic label consistent with the saved artifact name.
    "logistic": "Logistic",
    # Keep the unsupervised estimator label consistent with the saved artifact name.
    "isolation_forest": "Isolation Forest",
}

# Freeze the exact reporting note required for the report header.
REQUIRED_NOTE = (
    "computed from saved test scores and frozen thresholds; reporting only, no selection; "
    "accuracy is not used to rank because do-nothing scores within 0.5 points of every model"
)

# List the count fields that must agree exactly with recomputed confusion counts.
COUNT_FIELDS = ("rows", "positives", "tp", "fp", "fn", "tn")

# List the recorded metric fields that can be recomputed from counts and the saved labels.
RECORDED_METRIC_MAP = {
    # Map the saved accuracy name to the recomputed accuracy field.
    "accuracy_at_threshold": "accuracy",
    # Map the saved precision name to the recomputed precision field.
    "precision_at_threshold": "precision",
    # Map the saved recall name to the recomputed recall field.
    "recall_at_threshold": "recall",
}

# Pair top-level recorded metric names with the recomputed fields they must match.
TOP_LEVEL_METRIC_MAP = {
    # Check the top-level test row count when a source JSON records it.
    "test_rows": "rows",
    # Check the top-level test positive count when a source JSON records it.
    "test_positives": "positives",
    # Check the top-level do-nothing accuracy when a source JSON records it.
    "do_nothing_accuracy": "do_nothing_accuracy",
    # Check the top-level test fraud rate against recomputed prevalence.
    "test_fraud_rate": "positive_rate",
}


# Return NaN for a zero denominator and the plain ratio otherwise.
def _safe_ratio(numerator, denominator):
    # Return NaN when division is undefined so reported zero-denominator metrics are explicit.
    if denominator == 0:
        # Signal an undefined metric without raising a division-by-zero error.
        return float("nan")
    # Convert to plain float so JSON and Markdown formatting are deterministic.
    return float(numerator) / float(denominator)


# Compute Matthews correlation coefficient with NaN for a zero denominator.
def matthews_corrcoef(tp, fp, fn, tn):
    # Convert counts to Python integers so large products do not overflow fixed-width integers.
    tp_i, fp_i, fn_i, tn_i = int(tp), int(fp), int(fn), int(tn)
    # Form the four-factor denominator used by the MCC definition.
    denominator_squared = (
        (tp_i + fp_i) * (tp_i + fn_i) * (tn_i + fp_i) * (tn_i + fn_i)
    )
    # Return NaN when any marginal is zero, making MCC undefined by convention.
    if denominator_squared <= 0:
        # Match the required zero-denominator NaN behavior.
        return float("nan")
    # Compute the numerator from the agreed true and false cells.
    numerator = (tp_i * tn_i) - (fp_i * fn_i)
    # Return the signed numerator divided by the geometric-mean denominator.
    return float(numerator) / math.sqrt(float(denominator_squared))


# Compute the complete binary metric set from four toy or real confusion cells.
def classification_metrics(tp, fp, fn, tn):
    # Cast every cell to a plain integer before validating it.
    tp_i, fp_i, fn_i, tn_i = int(tp), int(fp), int(fn), int(tn)
    # Reject negative counts because confusion cells cannot be negative.
    if min(tp_i, fp_i, fn_i, tn_i) < 0:
        # Raise a clear input error instead of producing impossible metrics.
        raise ValueError("confusion counts must be non-negative")
    # Count all rows from the four cells so conservation is explicit in the output.
    rows = tp_i + fp_i + fn_i + tn_i
    # Count observed positives from the positive truth rows.
    positives = tp_i + fn_i
    # Compute accuracy as the share of correct predictions over all rows.
    accuracy = _safe_ratio(tp_i + tn_i, rows)
    # Compute precision as the share of flagged rows that are positive.
    precision = _safe_ratio(tp_i, tp_i + fp_i)
    # Compute recall as the share of positive rows that are flagged.
    recall = _safe_ratio(tp_i, tp_i + fn_i)
    # Compute specificity as the share of negative rows that are not flagged.
    specificity = _safe_ratio(tn_i, tn_i + fp_i)
    # Compute F1 directly from counts to avoid zero-division ambiguity.
    f1 = _safe_ratio(2 * tp_i, (2 * tp_i) + fp_i + fn_i)
    # Compute balanced accuracy only when both class recalls are defined.
    balanced_accuracy = (
        # Average recall and specificity when both terms are finite.
        (recall + specificity) / 2.0
        # Return NaN when either class is absent from the denominator.
        if math.isfinite(recall) and math.isfinite(specificity)
        # Keep the undefined case explicit.
        else float("nan")
    )
    # Compute MCC using the zero-denominator NaN rule.
    mcc = matthews_corrcoef(tp_i, fp_i, fn_i, tn_i)
    # Return every required count and metric with stable plain types.
    return {
        # Store true positives as an integer.
        "tp": tp_i,
        # Store false positives as an integer.
        "fp": fp_i,
        # Store false negatives as an integer.
        "fn": fn_i,
        # Store true negatives as an integer.
        "tn": tn_i,
        # Store total rows so count conservation is directly checkable.
        "rows": rows,
        # Store observed positives for prevalence and do-nothing checks.
        "positives": positives,
        # Store accuracy from the recomputed counts.
        "accuracy": accuracy,
        # Store precision from the recomputed counts.
        "precision": precision,
        # Store recall from the recomputed counts.
        "recall": recall,
        # Store specificity from the recomputed counts.
        "specificity": specificity,
        # Store F1 from the recomputed counts.
        "f1": f1,
        # Store balanced accuracy from recall and specificity.
        "balanced_accuracy": balanced_accuracy,
        # Store MCC from the four-cell formula.
        "mcc": mcc,
    }


# Build the all-negative prediction row for one dataset.
def do_nothing_metrics(rows, positives):
    # Convert row and positive counts to integers before validation.
    rows_i, positives_i = int(rows), int(positives)
    # Reject impossible prevalence inputs so the baseline row cannot hide bad counts.
    if rows_i < 0 or positives_i < 0 or positives_i > rows_i:
        # Raise a clear error rather than silently producing negative cells.
        raise ValueError("rows and positives must satisfy 0 <= positives <= rows")
    # Compute the underlying counts and metrics for an all-negative predictor.
    metrics = classification_metrics(
        # Predict no positives.
        tp=0,
        # Predict no positives.
        fp=0,
        # Miss every observed positive.
        fn=positives_i,
        # Correctly leave every observed negative unflagged.
        tn=rows_i - positives_i,
    )
    # Set the do-nothing MCC to zero by the required baseline convention even though the denominator is zero.
    metrics["mcc"] = 0.0
    # Return the complete do-nothing row.
    return metrics


# Derive confusion counts from labels and scores using the inclusive frozen-threshold rule.
def confusion_counts(labels, scores, threshold):
    # Convert labels to a flat integer array so comparisons are stable.
    y = np.asarray(labels, dtype=np.int64).ravel()
    # Convert scores to a flat floating-point array so the threshold comparison is explicit.
    s = np.asarray(scores, dtype=np.float64).ravel()
    # Reject mismatched label and score lengths before indexing.
    if y.size != s.size:
        # Stop with a clear error when a score file is internally inconsistent.
        raise ValueError("labels and scores must have the same length")
    # Reject labels outside the binary contract so arithmetic remains meaningful.
    if not bool(np.all((y == 0) | (y == 1))):
        # Stop with a clear error instead of silently treating unexpected labels as negatives.
        raise ValueError("labels must contain only 0 and 1")
    # Apply the required inclusive flag rule score >= frozen threshold.
    flagged = s >= float(threshold)
    # Count true positives where a positive row is flagged.
    tp = int(np.sum((y == 1) & flagged))
    # Count false positives where a negative row is flagged.
    fp = int(np.sum((y == 0) & flagged))
    # Count false negatives where a positive row is not flagged.
    fn = int(np.sum((y == 1) & ~flagged))
    # Count true negatives where a negative row is not flagged.
    tn = int(np.sum((y == 0) & ~flagged))
    # Return all four cells plus the row count and observed positive count.
    return {
        # Store true positives.
        "tp": tp,
        # Store false positives.
        "fp": fp,
        # Store false negatives.
        "fn": fn,
        # Store true negatives.
        "tn": tn,
        # Store the total row count from the label array.
        "rows": int(y.size),
        # Store the observed positive count from the label array.
        "positives": int(y.sum()),
    }


# Compare one recorded value with one recomputed value using NaN-aware tolerance.
def _values_match(recorded, recomputed):
    # Treat two undefined numeric values as matching so recorded NaN counts do not fail validation.
    if isinstance(recorded, (int, float)) and isinstance(recomputed, (int, float)):
        # Check the both-NaN case before numeric conversion.
        if math.isnan(float(recorded)) or math.isnan(float(recomputed)):
            # Match only when both values are NaN.
            return math.isnan(float(recorded)) and math.isnan(float(recomputed))
        # Compare finite numbers with a tight tolerance for floating-point ordering noise.
        return math.isclose(float(recorded), float(recomputed), rel_tol=1e-12, abs_tol=1e-12)
    # Fall back to equality for non-numeric values.
    return recorded == recomputed


# Raise a clear stop-and-report error when one recorded value disagrees with recomputation.
def _require_match(dataset, estimator, field, recorded, recomputed):
    # Compare the recorded and recomputed values with the shared NaN-aware helper.
    if not _values_match(recorded, recomputed):
        # Build a diagnostic that identifies the exact artifact row and field.
        raise RuntimeError(
            f"recorded {field} disagrees for {dataset}/{estimator}: "
            f"recorded={recorded!r}, recomputed={recomputed!r}"
        )


# Validate every recorded count and recomputable metric before any output is written.
def _validate_recorded_metrics(
    dataset,
    estimator,
    recorded_metrics,
    computed_row,
    frozen_threshold,
    recorded_threshold,
    top_level_source=None,
):
    # Check each recorded confusion or row count for exact agreement.
    for field in COUNT_FIELDS:
        # Validate only fields that the source JSON actually records.
        if field in recorded_metrics:
            # Compare integer counts exactly through the shared diagnostic guard.
            if int(recorded_metrics[field]) != int(computed_row[field]):
                # Stop and report the specific count disagreement.
                raise RuntimeError(
                    f"recorded count {field} disagrees for {dataset}/{estimator}: "
                    f"recorded={recorded_metrics[field]!r}, recomputed={computed_row[field]!r}"
                )
    # Check each recorded recomputable metric against its recomputed counterpart.
    for recorded_field, computed_field in RECORDED_METRIC_MAP.items():
        # Validate only fields present in the source JSON.
        if recorded_field in recorded_metrics:
            # Stop and report any metric disagreement.
            _require_match(
                dataset,
                estimator,
                recorded_field,
                recorded_metrics[recorded_field],
                computed_row[computed_field],
            )
    # Compute observed prevalence from the recomputed counts for rate checks.
    prevalence = _safe_ratio(computed_row["positives"], computed_row["rows"])
    # Compute do-nothing accuracy from the same observed prevalence.
    do_nothing_accuracy = 1.0 - prevalence
    # Check recorded rate and baseline fields that are recomputable from counts.
    rate_checks = {
        # Check the recorded positive rate when present.
        "positive_rate": prevalence,
        # Check the recorded random PR-AUC baseline when present.
        "random_pr_auc": prevalence,
        # Check the recorded do-nothing accuracy when present.
        "do_nothing_accuracy": do_nothing_accuracy,
    }
    # Walk each optional recorded rate field.
    for recorded_field, recomputed_value in rate_checks.items():
        # Validate only fields present in the source metrics JSON.
        if recorded_field in recorded_metrics:
            # Stop and report any rate disagreement.
            _require_match(
                dataset,
                estimator,
                recorded_field,
                recorded_metrics[recorded_field],
                recomputed_value,
            )
    # Check the metric-level threshold copy when the source JSON records it.
    if "threshold" in recorded_metrics:
        # Require the metric threshold to match the frozen threshold read from the source JSON.
        _require_match(
            dataset,
            estimator,
            "metric threshold",
            recorded_metrics["threshold"],
            float(frozen_threshold),
        )
    # Require the estimator-level threshold to match the frozen threshold.
    if recorded_threshold is not None:
        # Stop and report any mismatch between threshold copies.
        _require_match(
            dataset,
            estimator,
            "frozen threshold",
            recorded_threshold,
            float(frozen_threshold),
        )
    # Validate optional top-level recorded rows and metrics when a source document is provided.
    if top_level_source is not None:
        # Build the recomputed dictionary used by the top-level checks.
        top_computed = {
            # Map top-level rows to the recomputed row count.
            "rows": computed_row["rows"],
            # Map top-level positives to the recomputed positive count.
            "positives": computed_row["positives"],
            # Map top-level do-nothing accuracy to the recomputed baseline value.
            "do_nothing_accuracy": do_nothing_accuracy,
            # Map top-level fraud rate to the recomputed observed prevalence.
            "positive_rate": prevalence,
        }
        # Walk each top-level field that may be recorded in the source JSON.
        for recorded_field, computed_field in TOP_LEVEL_METRIC_MAP.items():
            # Validate only fields present at the source document top level.
            if recorded_field in top_level_source:
                # Require exact or tightly matching agreement with recomputation.
                _require_match(
                    dataset,
                    estimator,
                    recorded_field,
                    top_level_source[recorded_field],
                    top_computed[computed_field],
                )


# Read a JSON file as UTF-8 so numeric values preserve their saved precision.
def _load_json(path):
    # Load the file with the standard library parser used by the model pipeline.
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Load only the saved label and score columns from one score archive.
def _load_score_columns(path):
    # Open the archive in read-only context so no score artifact is modified.
    with np.load(path) as payload:
        # Copy the label column into a flat integer array.
        labels = np.asarray(payload["label"], dtype=np.int64).copy()
        # Copy the score column into a flat float array.
        scores = np.asarray(payload["score"], dtype=np.float64).copy()
    # Return both arrays without touching any model or row-level output.
    return labels, scores


# Resolve the score archive, threshold source, and recorded metrics source for one row.
def _resolve_row_sources(repo_root, dataset, estimator):
    # Handle the IEEE-CIS primary layout separately because its score names and threshold file differ.
    if dataset == "ieee_cis_primary":
        # Build the primary score path using the saved test_scores_<estimator>.npz convention.
        score_path = repo_root / "models" / "ieee_cis" / "primary" / f"test_scores_{estimator}.npz"
        # Load validation-frozen thresholds from the primary dev result JSON.
        dev_source = _load_json(repo_root / "models" / "ieee_cis" / "primary" / "dev_result.json")
        # Read the frozen threshold for this estimator.
        threshold = dev_source["frozen"][estimator]["threshold"]
        # Load final test metrics and CIs from the primary final_metrics JSON.
        final_source = _load_json(repo_root / "models" / "ieee_cis" / "primary" / "final_metrics.json")
        # Read the estimator-level recorded metrics dictionary.
        recorded_metrics = final_source["metrics"][estimator]["metrics"]
        # Keep the estimator threshold copy separate so both copies can be checked.
        recorded_threshold = final_source["metrics"][estimator].get("threshold")
        # Read the recorded bootstrap CI dictionary for PR-AUC and ROC-AUC.
        ci_source = final_source["bootstrap"][estimator]["bootstrap"]["ci"]
        # Return all sources plus the top-level final metrics document for count checks.
        return score_path, threshold, recorded_metrics, recorded_threshold, ci_source, final_source
    # Build the isolation-forest score path using its saved if_final archive name.
    if estimator == "isolation_forest":
        # Resolve the isolation-forest test score archive for the requested model dataset.
        score_path = repo_root / "models" / dataset / "if_final_test_scores.npz"
        # Load the matching isolation-forest final results JSON.
        results_source = _load_json(repo_root / "models" / dataset / "if_final_results.json")
        # Read the top-level frozen threshold from the isolation-forest result.
        threshold = results_source["threshold"]
        # Read the top-level recorded test metrics dictionary.
        recorded_metrics = results_source["test_metrics"]
        # There is no separate estimator threshold copy in this JSON shape.
        recorded_threshold = results_source["test_metrics"].get("threshold")
        # Resolve the shared hardening bootstrap file for A/B ranking-metric CIs.
        bootstrap_path = repo_root / "models" / "hardening" / "bootstrap_ci.json"
        # Read the hardening bootstrap payload only when it exists.
        hardening_source = _load_json(bootstrap_path) if bootstrap_path.exists() else {}
        # Select 24-step primary block CIs for this dataset and estimator.
        hardening_ci = (
            hardening_source.get("block_results", {})
            .get("24", {})
            .get(f"{dataset}/{estimator}", {})
            .get("bootstrap", {})
            .get("ci", {})
        )
        # Return all sources plus the top-level isolation-forest results document.
        return score_path, threshold, recorded_metrics, recorded_threshold, hardening_ci, results_source
    # Build the supervised score path using the saved final_<estimator>_test_scores.npz convention.
    score_path = repo_root / "models" / dataset / f"final_{estimator}_test_scores.npz"
    # Load the shared supervised final results JSON for this model dataset.
    results_source = _load_json(repo_root / "models" / dataset / "final_results.json")
    # Select this estimator's record inside the shared estimators dictionary.
    estimator_source = results_source["estimators"][estimator]
    # Read the estimator's frozen threshold.
    threshold = estimator_source["threshold"]
    # Read the estimator's recorded test metrics dictionary.
    recorded_metrics = estimator_source["test_metrics"]
    # Keep the saved metric threshold copy for validation.
    recorded_threshold = estimator_source["test_metrics"].get("threshold")
    # Resolve the shared hardening bootstrap file for A/B ranking-metric CIs.
    bootstrap_path = repo_root / "models" / "hardening" / "bootstrap_ci.json"
    # Read the hardening bootstrap payload only when it exists.
    hardening_source = _load_json(bootstrap_path) if bootstrap_path.exists() else {}
    # Select 24-step primary block CIs for this dataset and estimator.
    hardening_ci = (
        hardening_source.get("block_results", {})
        .get("24", {})
        .get(f"{dataset}/{estimator}", {})
        .get("bootstrap", {})
        .get("ci", {})
    )
    # Return all sources plus the shared top-level final results document.
    return score_path, threshold, recorded_metrics, recorded_threshold, hardening_ci, results_source


# Convert one recorded CI pair into a plain two-float list or None when not recorded.
def _normalize_ci(ci_payload, metric):
    # Read the requested ranking-metric interval from the source CI dictionary.
    interval = ci_payload.get(metric) if isinstance(ci_payload, dict) else None
    # Return None when no two-sided interval is available.
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        # Signal an absent interval so the report shows n/a instead of inventing bounds.
        return None
    # Convert both endpoints to plain floats without recomputing the interval.
    return [float(interval[0]), float(interval[1])]


# Require a recorded ranking metric to exist because it is copied rather than recomputed.
def _require_recorded_metric(dataset, estimator, recorded_metrics, field):
    # Stop with a diagnostic if the source JSON lacks the requested copied metric.
    if field not in recorded_metrics:
        # Make the missing provenance explicit rather than silently filling a value.
        raise RuntimeError(f"recorded metric {field} is missing for {dataset}/{estimator}")
    # Return the recorded value unchanged so no ranking metric is recomputed.
    return float(recorded_metrics[field])


# Build one estimator row after computing counts, validating records, and copying ranking metrics.
def _build_estimator_row(repo_root, dataset, estimator):
    # Resolve every read-only input path and source dictionary for this row.
    (
        score_path,
        threshold,
        recorded_metrics,
        recorded_threshold,
        ci_source,
        top_level_source,
    ) = _resolve_row_sources(repo_root, dataset, estimator)
    # Load the saved labels and scores without refitting or rescoring any model.
    labels, scores = _load_score_columns(score_path)
    # Compute confusion counts under the inclusive frozen-threshold flag rule.
    counts = confusion_counts(labels, scores, threshold)
    # Compute all complete metrics from the recomputed confusion cells.
    computed = classification_metrics(
        counts["tp"],
        counts["fp"],
        counts["fn"],
        counts["tn"],
    )
    # Validate every recorded count and recomputable metric before accepting the row.
    _validate_recorded_metrics(
        dataset,
        estimator,
        recorded_metrics,
        computed,
        threshold,
        recorded_threshold,
        top_level_source,
    )
    # Copy the recorded PR-AUC and ROC-AUC point values without recomputing them.
    pr_auc = _require_recorded_metric(dataset, estimator, recorded_metrics, "pr_auc")
    # Copy the recorded ROC-AUC point value without recomputing it.
    roc_auc = _require_recorded_metric(dataset, estimator, recorded_metrics, "roc_auc")
    # Copy the recorded PR-AUC confidence interval when present in the source JSON.
    pr_auc_ci = _normalize_ci(ci_source, "pr_auc")
    # Copy the recorded ROC-AUC confidence interval when present in the source JSON.
    roc_auc_ci = _normalize_ci(ci_source, "roc_auc")
    # Build the metrics-only row with stable ordering and plain JSON-compatible values.
    return {
        # Record the frozen threshold applied to the saved scores.
        "threshold": float(threshold),
        # Store true positives from the recomputed row.
        "tp": computed["tp"],
        # Store false positives from the recomputed row.
        "fp": computed["fp"],
        # Store false negatives from the recomputed row.
        "fn": computed["fn"],
        # Store true negatives from the recomputed row.
        "tn": computed["tn"],
        # Store total rows from the recomputed row.
        "rows": computed["rows"],
        # Store observed positives from the recomputed row.
        "positives": computed["positives"],
        # Store accuracy from the recomputed row.
        "accuracy": computed["accuracy"],
        # Store precision from the recomputed row.
        "precision": computed["precision"],
        # Store recall from the recomputed row.
        "recall": computed["recall"],
        # Store specificity from the recomputed row.
        "specificity": computed["specificity"],
        # Store F1 from the recomputed row.
        "f1": computed["f1"],
        # Store balanced accuracy from the recomputed row.
        "balanced_accuracy": computed["balanced_accuracy"],
        # Store MCC from the recomputed row.
        "mcc": computed["mcc"],
        # Store the copied PR-AUC point metric.
        "pr_auc": pr_auc,
        # Store the copied PR-AUC CI or null when unavailable.
        "pr_auc_ci": pr_auc_ci,
        # Store the copied ROC-AUC point metric.
        "roc_auc": roc_auc,
        # Store the copied ROC-AUC CI or null when unavailable.
        "roc_auc_ci": roc_auc_ci,
        # Keep the saved rows and positives available for cross-estimator consistency checks.
        "_labels": labels,
    }


# Build the all-negative baseline row with dataset prevalence and standard ranking baselines.
def _build_do_nothing_row(rows, positives):
    # Compute the required all-negative counts and binary metrics.
    computed = do_nothing_metrics(rows=rows, positives=positives)
    # Compute observed prevalence so the baseline accuracy equals one minus prevalence.
    prevalence = _safe_ratio(positives, rows)
    # Build the metrics-only do-nothing row.
    return {
        # Mark the threshold as not applicable for the all-negative rule.
        "threshold": None,
        # Store zero true positives.
        "tp": computed["tp"],
        # Store zero false positives.
        "fp": computed["fp"],
        # Store all observed positives as false negatives.
        "fn": computed["fn"],
        # Store all observed negatives as true negatives.
        "tn": computed["tn"],
        # Store total rows from the computed baseline.
        "rows": computed["rows"],
        # Store observed positives from the computed baseline.
        "positives": computed["positives"],
        # Store baseline accuracy equal to one minus prevalence.
        "accuracy": computed["accuracy"],
        # Store undefined precision as NaN when no row is flagged.
        "precision": computed["precision"],
        # Store zero recall for all-negative predictions.
        "recall": computed["recall"],
        # Store one specificity for all-negative predictions.
        "specificity": computed["specificity"],
        # Store zero F1 for all-negative predictions.
        "f1": computed["f1"],
        # Store balanced accuracy of 0.5 for all-negative predictions.
        "balanced_accuracy": computed["balanced_accuracy"],
        # Store the required zero MCC baseline convention.
        "mcc": computed["mcc"],
        # Use the observed prevalence as the random PR-AUC baseline with no recorded CI.
        "pr_auc": prevalence,
        # Record no CI because the constant-score baseline has no bootstrap interval recorded.
        "pr_auc_ci": None,
        # Use 0.5 as the standard constant-score ROC-AUC baseline with no recorded CI.
        "roc_auc": 0.5,
        # Record no CI because the constant-score baseline has no bootstrap interval recorded.
        "roc_auc_ci": None,
    }


# Build the full report dictionary for all three datasets and nine estimators.
def build_report(repo_root=REPO_ROOT):
    # Create the top-level ordered dataset mapping.
    report = {}
    # Walk datasets in the declared report order.
    for dataset in DATASET_ORDER:
        # Build estimator rows first so the shared row and positive counts can seed the baseline.
        estimator_rows = {}
        # Keep the first estimator's labels for cross-estimator label alignment checks.
        reference_labels = None
        # Keep the first estimator's row and positive counts for the dataset baseline.
        dataset_rows = None
        # Keep the first estimator's positive count for the dataset baseline.
        dataset_positives = None
        # Walk estimators in the declared report order.
        for estimator in ESTIMATOR_ORDER:
            # Compute, validate, and copy one estimator row from saved artifacts.
            row = _build_estimator_row(repo_root, dataset, estimator)
            # Extract labels before removing the internal consistency-only key.
            labels = row.pop("_labels")
            # Record the first estimator's labels as the dataset alignment reference.
            if reference_labels is None:
                # Save the reference labels for later estimator comparisons.
                reference_labels = labels
            # Verify every estimator scored the exact same labels in the same order.
            elif not bool(np.array_equal(reference_labels, labels)):
                # Stop and report an artifact inconsistency rather than mixing row scopes.
                raise RuntimeError(f"score label arrays disagree across estimators for {dataset}")
            # Bind the dataset baseline counts from the first estimator when not yet set.
            if dataset_rows is None:
                # Store the dataset test row count.
                dataset_rows = row["rows"]
                # Store the dataset positive count.
                dataset_positives = row["positives"]
            # Verify later estimators share the same row count and positives.
            elif row["rows"] != dataset_rows or row["positives"] != dataset_positives:
                # Stop and report an inconsistent dataset row scope.
                raise RuntimeError(f"row or positive counts disagree across estimators for {dataset}")
            # Store the validated metrics-only estimator row.
            estimator_rows[estimator] = row
        # Build the all-negative baseline row from the validated dataset counts.
        baseline_row = _build_do_nothing_row(dataset_rows, dataset_positives)
        # Insert the do-nothing row first so Markdown and raw JSON share the required order.
        report[dataset] = {
            # Place the do-nothing row first in every dataset table.
            "do_nothing": baseline_row,
            # Append estimator rows in the canonical order.
            **estimator_rows,
        }
    # Return the complete validated metrics payload.
    return report


# Format a metric value for Markdown with explicit NaN and n/a handling.
def _format_metric(value, places=6):
    # Show n/a for values that are not recorded or not applicable.
    if value is None:
        # Mark absent values without inventing a number.
        return "n/a"
    # Show NaN explicitly for undefined metrics with zero denominators.
    if isinstance(value, float) and math.isnan(value):
        # Match the repository's NaN convention for undefined precision.
        return "NaN"
    # Format finite values to the declared number of decimal places for table readability.
    return f"{float(value):.{places}f}"


# Format a point metric and copied confidence interval for one Markdown cell.
def _format_point_with_ci(point, interval):
    # Format the copied point metric first.
    point_text = _format_metric(point)
    # Show n/a for an absent CI instead of inventing bounds.
    if interval is None:
        # Mark the interval as not recorded.
        return f"{point_text} (n/a)"
    # Format the interval endpoints from the copied source values.
    low_text = _format_metric(interval[0])
    # Format the upper endpoint from the copied source values.
    high_text = _format_metric(interval[1])
    # Append the two-sided interval in square brackets.
    return f"{point_text} [{low_text}, {high_text}]"


# Build one Markdown table string for a dataset.
def _render_dataset_table(dataset_rows):
    # Start with the complete metrics header required for every estimator and baseline row.
    lines = [
        # Name and define every reported column in one table.
        "| Estimator | Threshold | TP | FP | FN | TN | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | MCC | PR-AUC (95% CI) | ROC-AUC (95% CI) |",
        # Set numeric columns right-aligned and keep the estimator text left-aligned.
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    # Walk rows in report order so do-nothing is always first.
    for estimator, row in dataset_rows.items():
        # Convert counts to plain decimal strings for table parsing.
        count_text = lambda key: str(int(row[key]))
        # Render one complete row using the shared formatters.
        lines.append(
            # Start the row with the display estimator label.
            f"| {ESTIMATOR_DISPLAY_NAMES[estimator]} "
            # Show the frozen threshold or n/a for the do-nothing baseline.
            f"| {_format_metric(row['threshold'])} "
            # Show true positives.
            f"| {count_text('tp')} "
            # Show false positives.
            f"| {count_text('fp')} "
            # Show false negatives.
            f"| {count_text('fn')} "
            # Show true negatives.
            f"| {count_text('tn')} "
            # Show accuracy to six decimal places.
            f"| {_format_metric(row['accuracy'])} "
            # Show precision with NaN for undefined denominators.
            f"| {_format_metric(row['precision'])} "
            # Show recall to six decimal places.
            f"| {_format_metric(row['recall'])} "
            # Show specificity to six decimal places.
            f"| {_format_metric(row['specificity'])} "
            # Show F1 to six decimal places.
            f"| {_format_metric(row['f1'])} "
            # Show balanced accuracy to six decimal places.
            f"| {_format_metric(row['balanced_accuracy'])} "
            # Show MCC with zero for the do-nothing baseline.
            f"| {_format_metric(row['mcc'])} "
            # Show copied PR-AUC and its CI.
            f"| {_format_point_with_ci(row['pr_auc'], row['pr_auc_ci'])} "
            # Close the row with copied ROC-AUC and its CI.
            f"| {_format_point_with_ci(row['roc_auc'], row['roc_auc_ci'])} |"
        )
    # Join the table lines with newline characters.
    return "\n".join(lines)


# Render the complete Markdown report with the required header, notes, and three tables.
def render_markdown(report):
    # Start the document with the title and the exact required reporting note.
    lines = [
        # Title the complete metrics document.
        "# Complete Metrics",
        "",
        # Preserve the exact required note wording in one contiguous line.
        f"> {REQUIRED_NOTE}",
        "",
        # State the purpose of the report in the required five-field header.
        "**Purpose.** Report complete binary classification metrics at frozen validation thresholds for all nine estimator/dataset combinations, plus one all-negative do-nothing row per dataset, as a reporting-only table without model selection.",
        # State the read-only inputs in the required five-field header.
        "**Inputs.** Saved test score archives under `models/model_a/`, `models/model_b/`, and `models/ieee_cis/primary/`; frozen thresholds and recorded metrics in `models/model_a/final_results.json`, `models/model_a/if_final_results.json`, `models/model_b/final_results.json`, `models/model_b/if_final_results.json`, `models/ieee_cis/primary/dev_result.json`, and `models/ieee_cis/primary/final_metrics.json`; and recorded Model A/B bootstrap intervals in `models/hardening/bootstrap_ci.json`. No file under `data/` or `models/` is modified, and no model is refit or rescored.",
        # State the outputs in the required five-field header.
        "**Outputs.** This document and `docs/complete-metrics-raw.json`. The raw JSON contains metrics, counts, thresholds, and copied confidence intervals only; it contains no row-level data and no `event_sequence`, `step`, `label`, or `score` arrays.",
        # State how to rerun the report in the required five-field header.
        "**How to run.** `.venv\\Scripts\\python.exe -m src.models.step_report_complete_metrics`. The unit checks run with `.venv\\Scripts\\python.exe -m unittest tests.test_complete_metrics -v`.",
        # State downstream use in the required five-field header.
        "**Used by.** The thesis complete-metrics table and the reporting audit of saved test-score artifacts.",
        "",
        # Explain the threshold rule so the confusion cells are unambiguous.
        "A row is flagged when its saved test score is greater than or equal to the frozen validation threshold. Confidence intervals are copied from the recorded source JSON files and are not recomputed. Model A/B intervals use the 24-step primary blocks from `models/hardening/bootstrap_ci.json`; IEEE-CIS primary intervals use the 24-step blocks recorded in `models/ieee_cis/primary/final_metrics.json`. PR-AUC and ROC-AUC point values are likewise copied from the recorded artifacts without recomputation.",
        "",
        # Explain the metric definitions and the do-nothing baseline convention.
        "Accuracy is `(TP + TN) / rows`, precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, specificity is `TN / (TN + FP)`, F1 is `2TP / (2TP + FP + FN)`, balanced accuracy is `(recall + specificity) / 2`, and MCC is `(TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`. Zero-denominator precision is reported as `NaN`; zero-denominator MCC returns `NaN` by formula, except that the do-nothing row uses the required baseline convention MCC `0`. The do-nothing row predicts no positives, so its accuracy is `1 - prevalence`, its balanced accuracy is `0.5`, its precision is `NaN`, and its count cells satisfy `TP + FP + FN + TN = rows`; its PR-AUC is shown as the observed prevalence baseline and its ROC-AUC as the constant-score `0.5` baseline, neither with a recorded CI. Markdown cells display six decimal places; `docs/complete-metrics-raw.json` retains full precision.",
        "",
    ]
    # Render each dataset table with the do-nothing row first.
    for dataset in DATASET_ORDER:
        # Add a heading naming the dataset.
        lines.append(f"## {DATASET_DISPLAY_NAMES[dataset]}")
        # Leave one blank line before the table.
        lines.append("")
        # Append the complete metrics table for this dataset.
        lines.append(_render_dataset_table(report[dataset]))
        # Leave one blank line after the table.
        lines.append("")
    # Join every Markdown line with newline characters and a final newline.
    return "\n".join(lines).rstrip() + "\n"


# Parse optional output locations while preserving read-only model inputs.
def _parse_args(argv=None):
    # Create the command-line parser with a concise description.
    parser = argparse.ArgumentParser(description="Report complete metrics from saved test scores.")
    # Default to the committed raw metrics document.
    parser.add_argument("--json-out", type=Path, default=REPO_ROOT / "docs" / "complete-metrics-raw.json")
    # Default to the committed Markdown report.
    parser.add_argument("--markdown-out", type=Path, default=REPO_ROOT / "docs" / "complete-metrics.md")
    # Return parsed arguments so main can write only the requested output paths.
    return parser.parse_args(argv)


# Run validation, build the report, and write only the two requested output files.
def main(argv=None):
    # Parse output location arguments.
    args = _parse_args(argv)
    # Compute and validate every row before opening any output file.
    report = build_report(REPO_ROOT)
    # Serialize the metrics-only payload with deterministic indentation and Python NaN support.
    json_text = json.dumps(report, indent=2, allow_nan=True) + "\n"
    # Create the JSON output parent directory if needed.
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    # Write the raw metrics JSON only after all validation checks pass.
    args.json_out.write_text(json_text, encoding="utf-8")
    # Render the complete Markdown report from the same validated payload.
    markdown_text = render_markdown(report)
    # Create the Markdown output parent directory if needed.
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    # Write the Markdown report to the requested output path.
    args.markdown_out.write_text(markdown_text, encoding="utf-8")
    # Report the two written paths so the command output records what changed.
    print(f"wrote {args.json_out}")
    # Report the Markdown output path as well.
    print(f"wrote {args.markdown_out}")
    # Return a successful exit code.
    return 0


# Execute the report only when the module is run as a script.
if __name__ == "__main__":
    # Propagate the script exit code to the shell.
    raise SystemExit(main())
