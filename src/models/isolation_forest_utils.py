# Purpose: Hold shared Isolation Forest helpers, raw entity loaders, and validation-only metric helpers.
# Inputs: Frozen feature matrices, validation labels, raw PaySim/synthetic_ato entity columns, and score files.
# Outputs: Median fills, fitted Isolation Forests, anomaly scores, validation selections, scenario metrics, and slices.
# How to run: Imported by step05_isolation_forest_model_b.py, step06_isolation_forest_model_a.py, and step07_leak_hardening.py.
# Used by: the F6 unsupervised and hardening stages; this module never fits on test labels.

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for arrays, medians, score operations, and slice masks.
import numpy as np

# Use pandas for raw entity CSV loading and frame copies.
import pandas as pd

# Use the canonical Isolation Forest implementation.
from sklearn.ensemble import IsolationForest

# Use ranking metrics for validation-only candidate selection.
from sklearn.metrics import average_precision_score, roc_auc_score

# Keep the required Isolation Forest hyperparameter grid.
ISOLATION_FOREST_CANDIDATES = (
    {"n_estimators": 100, "max_samples": 256},
    {"n_estimators": 100, "max_samples": 2048},
    {"n_estimators": 300, "max_samples": 256},
    {"n_estimators": 300, "max_samples": 2048},
)

# Freeze the deterministic seed used by every Isolation Forest.
ISOLATION_FOREST_RANDOM_STATE = 0

# Freeze the seven Model B scenario names used by the required per-scenario table.
MODEL_B_SCENARIOS = (
    "ato_velocity_burst",
    "ato_amount_deviation",
    "ato_unfamiliar_recipient",
    "ato_transaction_type_deviation",
    "ato_off_hours",
    "ato_low_and_slow",
    "ato_mixed",
)

# Freeze the two PaySim transaction types used by Model A.
MODEL_A_TYPES = ("TRANSFER", "CASH_OUT")

# Resolve the repository root as three levels above src/models/isolation_forest_utils.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Point at the raw PaySim file used only for label and entity audits.
MODEL_A_RAW_PATH = REPO_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"

# Point at the raw synthetic_ato file used only for label, window, and entity audits.
MODEL_B_RAW_PATH = REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv"


# Compute fit-window medians and fill the fit and evaluation frames without using evaluation data.
def median_fill(fit_frame, feature_names, *evaluation_frames):
    # Build the fit-frame median for every manifest feature.
    medians = fit_frame.loc[:, feature_names].median()
    # Detect an undefined median caused by an all-NaN fit feature.
    if bool(medians.isna().any()):
        # Report the feature that cannot be filled from the fit window.
        missing = sorted(medians.index[medians.isna()].tolist())
        # Stop rather than silently inventing a fill value.
        raise RuntimeError(f"undefined fit-window median for: {missing}")
    # Convert medians to plain floats for JSON storage.
    median_values = {name: float(medians[name]) for name in feature_names}
    # Copy the fit frame before filling.
    filled_fit = fit_frame.copy()
    # Fill only the declared feature columns.
    filled_fit[feature_names] = filled_fit[feature_names].fillna(median_values)
    # Prepare the filled evaluation frames.
    filled_evaluations = []
    # Walk every evaluation frame in the caller's order.
    for frame in evaluation_frames:
        # Copy the evaluation frame before filling.
        filled = frame.copy()
        # Fill only the declared feature columns with fit-window medians.
        filled[feature_names] = filled[feature_names].fillna(median_values)
        # Append the filled frame.
        filled_evaluations.append(filled)
    # Detect any remaining missing value after the fill.
    if bool(filled_fit[feature_names].isna().any().any()):
        # Stop because Isolation Forest cannot accept NaN.
        raise RuntimeError("fit frame still has NaN after median fill")
    # Return the recorded medians, filled fit frame, and filled evaluation frames.
    return median_values, filled_fit, filled_evaluations


# Fill one or more frames with already-recorded fit-window medians.
def median_fill_recorded(frame, feature_names, median_values):
    # Copy the frame before filling.
    filled = frame.copy()
    # Fill only the declared feature columns.
    filled[feature_names] = filled[feature_names].fillna(median_values)
    # Detect any remaining missing value.
    if bool(filled[feature_names].isna().any().any()):
        # Stop because Isolation Forest cannot accept NaN.
        raise RuntimeError("frame still has NaN after recorded median fill")
    # Return the filled frame.
    return filled


# Build one deterministic Isolation Forest from a candidate configuration.
def isolation_forest_factory(params):
    # Read the required tree count.
    n_estimators = int(params["n_estimators"])
    # Read the required sample cap.
    max_samples = int(params["max_samples"])
    # Return a deterministic forest with all cores.
    return IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination="auto",
        random_state=ISOLATION_FOREST_RANDOM_STATE,
        n_jobs=-1,
    )


# Fit one Isolation Forest without any labels.
def fit_isolation_forest(params, x_fit):
    # Build the forest from the frozen candidate configuration.
    model = isolation_forest_factory(params)
    # Fit only on the unlabelled fit-window features.
    model.fit(x_fit)
    # Return the fitted forest.
    return model


# Convert score_samples into an anomaly score where larger means more anomalous.
def anomaly_scores(model, x_values):
    # Negate score_samples as required by the F6 protocol.
    return -model.score_samples(x_values)


# Choose one candidate by validation PR-AUC only, with ROC-AUC as a deterministic tie-break.
def select_isolation_forest_candidates(x_fit, y_valid, x_valid, candidates):
    # Prepare one result per candidate.
    results = []
    # Walk the frozen hyperparameter grid.
    for params in candidates:
        # Fit the candidate on the unlabelled fit window.
        model = fit_isolation_forest(params, x_fit)
        # Score the validation window with the anomaly score.
        scores = anomaly_scores(model, x_valid)
        # Compute validation PR-AUC only when both classes exist.
        pr_auc = (
            float(average_precision_score(y_valid, scores))
            if 0 < int(np.sum(y_valid)) < len(y_valid)
            else float("nan")
        )
        # Compute validation ROC-AUC only when both classes exist.
        roc_auc = (
            float(roc_auc_score(y_valid, scores))
            if 0 < int(np.sum(y_valid)) < len(y_valid)
            else float("nan")
        )
        # Record the candidate and its validation ranking metrics.
        results.append(
            {
                "params": dict(params),
                "validation_pr_auc": pr_auc,
                "validation_roc_auc": roc_auc,
            }
        )
    # Choose the candidate with the best finite PR-AUC and then the best ROC-AUC.
    best = max(
        results,
        key=lambda item: (
            item["validation_pr_auc"] if np.isfinite(item["validation_pr_auc"]) else -1.0,
            item["validation_roc_auc"] if np.isfinite(item["validation_roc_auc"]) else -1.0,
        ),
    )
    # Return the best candidate and every candidate result.
    return best, results


# Compute one scenario ROC-AUC and recall at the frozen threshold.
def per_scenario_metrics(frame, scores, threshold, scenarios=MODEL_B_SCENARIOS):
    # Read labels as a flat integer array.
    labels = frame["label"].to_numpy(dtype=int)
    # Read scenario names as strings with blank values preserved.
    scenario_values = frame["ato_scenario"].fillna("").astype(str).to_numpy()
    # Select every test negative for each scenario comparison.
    negative_mask = labels == 0
    # Prepare the scenario rows.
    rows = []
    # Walk every required scenario in the documented order.
    for scenario in scenarios:
        # Select positive rows for this scenario.
        positive_mask = (labels == 1) & (scenario_values == scenario)
        # Count scenario positives.
        positive_count = int(positive_mask.sum())
        # Compute the scenario AUC against all negatives when positives exist.
        if positive_count == 0:
            # Return NaN for a missing scenario.
            auc = float("nan")
        # Otherwise compute the scenario ROC-AUC.
        else:
            # Combine scenario positives with every negative row.
            combined_labels = np.concatenate(
                [np.ones(positive_count, dtype=int), np.zeros(int(negative_mask.sum()), dtype=int)]
            )
            # Combine the matching scores.
            combined_scores = np.concatenate([scores[positive_mask], scores[negative_mask]])
            # Compute the scenario ROC-AUC.
            auc = float(roc_auc_score(combined_labels, combined_scores))
        # Compute recall at the frozen threshold when positives exist.
        recall = (
            float((scores[positive_mask] >= float(threshold)).mean())
            if positive_count
            else float("nan")
        )
        # Record the scenario row.
        rows.append(
            {
                "scenario": scenario,
                "positives": positive_count,
                "roc_auc": auc,
                "recall_at_threshold": recall,
            }
        )
    # Return every scenario row.
    return rows


# Compute the false-positive rate on lookalike rows only.
def lookalike_false_positive_rate(frame, scores, threshold):
    # Read labels as a flat integer array.
    labels = frame["label"].to_numpy(dtype=int)
    # Read scenario names as a pandas string series.
    scenarios = frame["ato_scenario"].fillna("").astype(str)
    # Select negative lookalike rows by their documented prefix.
    lookalike_mask = (labels == 0) & scenarios.str.startswith("legitimate_").to_numpy()
    # Count lookalike rows.
    rows = int(lookalike_mask.sum())
    # Count flagged lookalike rows at the frozen threshold.
    flagged = int((scores[lookalike_mask] >= float(threshold)).sum())
    # Compute the false-positive rate.
    fpr = float(flagged / rows) if rows else float("nan")
    # Return the lookalike FPR details.
    return {"rows": rows, "flagged": flagged, "fpr": fpr, "threshold": float(threshold)}


# Save one test-score array set with its keys and labels for later hardening.
def save_test_scores(path, frame, scores):
    # Resolve the target path.
    target = Path(path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Save the event key, step, label, and score arrays.
    np.savez_compressed(
        target,
        event_sequence=frame["event_sequence"].to_numpy(dtype=np.int64),
        step=frame["step"].to_numpy(dtype=np.int64),
        label=frame["label"].to_numpy(dtype=np.int64),
        score=np.asarray(scores, dtype=float),
    )
    # Return the resolved path.
    return target


# Load one saved test-score array set.
def load_test_scores(path):
    # Open the compressed array file.
    with np.load(path) as payload:
        # Return plain arrays for each stored field.
        return {name: payload[name] for name in payload.files}


# Split the test step range into three equal-width time slices.
def equal_step_slices(steps):
    # Read the minimum test step.
    min_step = int(np.min(steps))
    # Read the maximum test step.
    max_step = int(np.max(steps))
    # Build three equal-width boundaries over the inclusive step range.
    edges = np.linspace(float(min_step), float(max_step) + 1.0, 4)
    # Prepare the slice rows.
    slices = []
    # Walk the three slice intervals.
    for index in range(3):
        # Read the lower boundary.
        lower = float(edges[index])
        # Read the upper boundary.
        upper = float(edges[index + 1])
        # Include the final step in the last slice.
        if index == 2:
            # Build the final inclusive mask.
            mask = (steps >= lower) & (steps <= float(max_step))
        # Use a half-open interval for the first two slices.
        else:
            # Build the half-open mask.
            mask = (steps >= lower) & (steps < upper)
        # Record the slice number and boundaries.
        slices.append(
            {
                "slice": index + 1,
                "step_lower": lower,
                "step_upper": upper,
                "mask": mask,
            }
        )
    # Return the slice definitions.
    return slices


# Compute metrics for the three equal-width test time slices.
def time_slice_metrics(frame, scores, threshold):
    # Read the test steps as integers.
    steps = frame["step"].to_numpy(dtype=np.int64)
    # Read the test labels as integers.
    labels = frame["label"].to_numpy(dtype=int)
    # Build the three equal-width slices.
    slices = equal_step_slices(steps)
    # Import the shared metric helper only when this function is called.
    from src.models.model_utils import binary_metrics

    # Prepare the metric rows.
    rows = []
    # Walk each time slice.
    for definition in slices:
        # Read the slice mask.
        mask = definition["mask"]
        # Read the slice labels.
        slice_labels = labels[mask]
        # Read the slice scores.
        slice_scores = scores[mask]
        # Read the slice steps.
        slice_steps = steps[mask]
        # Compute the full metric block at the frozen threshold.
        metrics = binary_metrics(slice_labels, slice_scores, threshold)
        # Record the slice boundaries and metrics.
        rows.append(
            {
                "slice": definition["slice"],
                "step_lower": float(definition["step_lower"]),
                "step_upper": float(definition["step_upper"]),
                "step_min": int(slice_steps.min()) if len(slice_steps) else None,
                "step_max": int(slice_steps.max()) if len(slice_steps) else None,
                "metrics": metrics,
            }
        )
    # Return the time-slice rows.
    return rows


# Load raw PaySim rows needed for the Model A entity-overlap audit.
def load_model_a_entities(raw_path=MODEL_A_RAW_PATH):
    # Read only the audit columns and preserve raw row order.
    frame = pd.read_csv(raw_path, usecols=["step", "type", "isFraud", "nameDest"])
    # Recreate the zero-based raw row index used as the Model A event key.
    frame.insert(0, "event_sequence", np.arange(len(frame), dtype=np.int64))
    # Return the raw entity frame.
    return frame


# Load raw synthetic_ato rows needed for the Model B sender-overlap audit.
def load_model_b_entities(raw_path=MODEL_B_RAW_PATH):
    # Read only the audit columns by event key.
    frame = pd.read_csv(raw_path, usecols=["event_sequence", "window", "isATO", "nameOrig"])
    # Return the raw entity frame.
    return frame
