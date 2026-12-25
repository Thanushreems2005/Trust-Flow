# Purpose: Assemble the four fixed Elliptic feature sets, fit frozen-model families, compute metrics, and run the paired step bootstrap.
# Inputs: Toy or validated feature/structural frames, binary labels, scores, and time-step arrays.
# Outputs: Feature matrices and names, validation thresholds, metric dictionaries, bootstrap summaries, and graph verdict labels.
# How to run: Imported by src.elliptic.step_run_elliptic and exercised on toy arrays by tests.test_elliptic.
# Used by: The A19 study runner and the frozen-protocol tests.

# Use numpy for feature matrix operations, thresholds, and bootstrap sampling.
import numpy as np

# Use pandas for frame validation and structural feature alignment.
import pandas as pd

# Use scikit-learn PR/ROC metrics for the preregistered ranking metrics.
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# Use scikit-learn preprocessing and logistic regression fixed at C=0.1.
from sklearn.impute import SimpleImputer

# Use standardisation fitted on training rows only inside the logistic pipeline.
from sklearn.preprocessing import StandardScaler

# Use the fixed logistic regression family with balanced class weights.
from sklearn.linear_model import LogisticRegression

# Use the pipeline so median fill and scaling are fitted on train only.
from sklearn.pipeline import Pipeline

# Import the structural column order used to build feature sets (b) and (d).
from src.elliptic.structural import STRUCTURAL_COLUMNS

# Import the observed feature width and local/aggregate slices for fixed feature layout.
from src.elliptic.loader import (
    AGGREGATE_COLUMN_SLICE,
    EXPECTED_FEATURE_COLUMNS,
    LOCAL_COLUMN_SLICE,
)

# Fix the repository random seed used by the frozen XGBoost and logistic models.
RANDOM_STATE = 0

# Fix the logistic regularisation strength required by the preregistration.
LOGISTIC_C = 0.1

# Fix the validation precision floor for threshold selection.
PRECISION_TARGET = 0.50

# Fix the pre-registered bootstrap draw count.
BOOTSTRAP_RESAMPLES = 2000

# Fix the pre-registered bootstrap seed.
BOOTSTRAP_SEED = 2026

# Fix the four feature-set keys in the preregistered order.
FEATURE_SET_KEYS = ("a", "b", "c", "d")

# Fix the two model family names reported for every feature set.
MODEL_NAMES = ("xgboost", "logistic")

# Fix exploratory test subwindow bounds reported separately and labelled exploratory.
EXPLORATORY_WINDOWS = {
    "steps_35_42": (35, 42),
    "steps_43_49": (43, 49),
}


# Build the four pre-registered feature matrices aligned to the feature-table row order.
def build_feature_matrices(features, structural):
    # Require the observed 167-column layout so positional slices are valid.
    if int(features.shape[1]) != EXPECTED_FEATURE_COLUMNS:
        # Refuse a feature table whose width differs from the preregistered schema.
        raise ValueError(
            f"expected {EXPECTED_FEATURE_COLUMNS} feature columns, got {features.shape[1]}"
        )
    # Require the structural table to provide txId and all six structural columns.
    if "txId" not in structural.columns or any(
        column not in structural.columns for column in STRUCTURAL_COLUMNS
    ):
        # Refuse an incomplete structural feature table.
        raise ValueError("structural frame missing txId or structural columns")
    # Normalise node ids to int64 keys so toy float ids and int ids align safely.
    node_keys = features.iloc[:, 0].astype(np.int64).to_numpy()
    # Require unique node ids before alignment.
    if len(np.unique(node_keys)) != len(node_keys):
        # Refuse duplicate feature rows before building matrices.
        raise ValueError("feature frame contains duplicate node ids")
    # Build a structural copy with the same normalised join key.
    aligned_source = structural.copy()
    # Add the normalised node key without using any label information.
    aligned_source["_node_key"] = aligned_source["txId"].astype(np.int64).to_numpy()
    # Require exactly one structural row per node id.
    if not bool(pd.Index(aligned_source["_node_key"]).is_unique):
        # Refuse duplicate structural rows.
        raise ValueError("structural frame contains duplicate node ids")
    # Index structural rows by normalised node key for deterministic alignment.
    indexed = aligned_source.set_index("_node_key")
    # Require structural rows for every feature node id.
    if not set(node_keys.tolist()).issubset(set(indexed.index.tolist())):
        # Refuse a structural table missing any feature node.
        raise ValueError("structural frame is missing one or more feature node ids")
    # Select the six structural columns in the fixed order and feature row order.
    structural_values = indexed.loc[node_keys, list(STRUCTURAL_COLUMNS)].to_numpy(
        dtype=float
    )
    # Read the 93 local dataset features from positional columns 2-94.
    local_values = features.iloc[:, LOCAL_COLUMN_SLICE].to_numpy(dtype=float)
    # Read the 72 dataset aggregate features from positional columns 95-166.
    aggregate_values = features.iloc[:, AGGREGATE_COLUMN_SLICE].to_numpy(dtype=float)
    # Build set (a): local features only.
    matrix_a = np.ascontiguousarray(local_values)
    # Build set (b): local features plus our six structural features.
    matrix_b = np.ascontiguousarray(np.hstack([local_values, structural_values]))
    # Build set (c): local features plus dataset aggregate features.
    matrix_c = np.ascontiguousarray(np.hstack([local_values, aggregate_values]))
    # Build set (d): local, dataset aggregate, and our structural features.
    matrix_d = np.ascontiguousarray(
        np.hstack([local_values, aggregate_values, structural_values])
    )
    # Store the four matrices under the preregistered keys.
    matrices = {"a": matrix_a, "b": matrix_b, "c": matrix_c, "d": matrix_d}
    # Name the 93 local feature columns without using label-like wording.
    local_names = [f"local_{index:03d}" for index in range(1, 94)]
    # Name the 72 aggregate feature columns without using label-like wording.
    aggregate_names = [f"aggregate_{index:03d}" for index in range(1, 73)]
    # Keep the six structural names exactly as pre-registered.
    structural_names = list(STRUCTURAL_COLUMNS)
    # Name each feature set in the same column order as its matrix.
    names = {
        "a": list(local_names),
        "b": list(local_names) + list(structural_names),
        "c": list(local_names) + list(aggregate_names),
        "d": list(local_names) + list(aggregate_names) + list(structural_names),
    }
    # Return both matrices and names so callers can verify widths and absence of labels.
    return matrices, names


# Choose the validation threshold maximizing recall subject to precision at least 0.50.
def choose_validation_threshold(y_true, scores):
    # Read labels as a flat integer array.
    y = np.asarray(y_true, dtype=int)
    # Read scores as a flat float array.
    s = np.asarray(scores, dtype=float)
    # Compute the precision-recall curve with candidate thresholds.
    precision, recall, thresholds = precision_recall_curve(y, s)
    # Drop the last precision point because it has no matching threshold.
    precision = precision[:-1]
    # Drop the last recall point for the same reason.
    recall = recall[:-1]
    # Fall back to 0.5 when no threshold exists, matching repository protocol code.
    if thresholds.size == 0:
        # Return the fixed fallback threshold and its recorded rule.
        return 0.5, "fallback 0.5 (no thresholds)"
    # Mark thresholds whose precision reaches the pre-registered floor.
    at_target = precision >= PRECISION_TARGET
    # Prefer the precision-floor rule whenever any threshold qualifies.
    if bool(at_target.any()):
        # Choose the maximum recall among qualifying thresholds in curve order.
        index = int(np.argmax(np.where(at_target, recall, -1.0)))
        # Return the selected threshold and the exact rule string.
        return float(thresholds[index]), "precision>=0.50 (max recall)"
    # Compute F1 for every threshold when the precision floor is unreachable.
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    # Choose the maximum-F1 threshold as the preregistered fallback.
    index = int(np.argmax(f1))
    # Return the fallback threshold and its recorded rule.
    return float(thresholds[index]), "max F1 (50% precision unreachable)"


# Compute PR-AUC, ROC-AUC, precision, and recall at one fixed threshold.
def compute_binary_metrics(y_true, scores, threshold):
    # Read labels as a flat integer array.
    y = np.asarray(y_true, dtype=int)
    # Read scores as a flat float array.
    s = np.asarray(scores, dtype=float)
    # Apply the inclusive positive rule score >= threshold.
    predicted_positive = s >= float(threshold)
    # Count true positives at the threshold.
    true_positives = int(np.sum(predicted_positive & (y == 1)))
    # Count false positives at the threshold.
    false_positives = int(np.sum(predicted_positive & (y == 0)))
    # Count false negatives at the threshold.
    false_negatives = int(np.sum((~predicted_positive) & (y == 1)))
    # Compute precision, defaulting to zero when nothing is predicted positive.
    denominator_precision = true_positives + false_positives
    # Guard the zero-denominator precision case.
    precision = (
        float(true_positives) / float(denominator_precision)
        if denominator_precision > 0
        else 0.0
    )
    # Compute recall, defaulting to zero when there are no positives.
    denominator_recall = true_positives + false_negatives
    # Guard the zero-denominator recall case.
    recall = (
        float(true_positives) / float(denominator_recall)
        if denominator_recall > 0
        else 0.0
    )
    # Compute the primary PR-AUC ranking metric and ROC-AUC secondary metric.
    pr_auc = float(average_precision_score(y, s))
    # Compute the secondary ROC-AUC ranking metric.
    roc_auc = float(roc_auc_score(y, s))
    # Return all aggregate metrics plus counts needed to interpret them.
    return {
        "rows": int(y.size),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "predicted_positives": int(predicted_positive.sum()),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
    }


# Expand sampled time steps into the row positions belonging to every sampled step.
def expand_step_indices(steps, sampled_steps):
    # Read the row time steps as integers.
    step_values = np.asarray(steps, dtype=int)
    # Read the sampled time steps as integers in draw order.
    sampled = np.asarray(sampled_steps, dtype=int)
    # Precompute the row positions for each distinct time step.
    indices_by_step = {
        int(step): np.flatnonzero(step_values == step)
        for step in np.unique(step_values)
    }
    # Accumulate row-index blocks in sampled-step order.
    blocks = []
    # Walk every sampled time step with replacement preserved.
    for step in sampled:
        # Normalise the sampled step to a plain integer key.
        key = int(step)
        # Refuse a sampled step that does not exist in the row array.
        if key not in indices_by_step:
            # Report the missing time step.
            raise ValueError(f"sampled step {key} not present in steps")
        # Add all row positions of this step so whole steps are resampled.
        blocks.append(indices_by_step[key])
    # Return an empty integer array when there are no sampled steps.
    if not blocks:
        # Return an empty index array with integer dtype.
        return np.empty(0, dtype=int)
    # Concatenate the full-step blocks into one row-index array.
    return np.concatenate(blocks).astype(int)


# Run a paired whole-step bootstrap of PR-AUC differences with deterministic seed.
def paired_step_bootstrap(
    y_true,
    scores_a,
    scores_b,
    steps,
    resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
):
    # Read labels as a flat integer array.
    y = np.asarray(y_true, dtype=int)
    # Read the first model scores as a flat float array.
    s_a = np.asarray(scores_a, dtype=float)
    # Read the second model scores as a flat float array.
    s_b = np.asarray(scores_b, dtype=float)
    # Read whole-time-step labels as integers.
    step_values = np.asarray(steps, dtype=int)
    # Refuse mismatched array lengths before bootstrap indexing.
    if not (len(y) == len(s_a) == len(s_b) == len(step_values)):
        # Report the length mismatch.
        raise ValueError("labels, both score arrays, and steps must have equal length")
    # Read the distinct time steps in deterministic sorted order.
    unique_steps = np.unique(step_values)
    # Refuse an empty time-step set.
    if unique_steps.size == 0:
        # Report the empty bootstrap input.
        raise ValueError("steps array must contain at least one time step")
    # Precompute row positions per time step for whole-step draws.
    indices_by_step = {
        int(step): np.flatnonzero(step_values == step)
        for step in unique_steps.tolist()
    }
    # Compute the full-window point PR-AUC difference a minus b.
    point_estimate = float(
        average_precision_score(y, s_a) - average_precision_score(y, s_b)
    )
    # Create the seeded generator so bootstrap draws are reproducible.
    rng = np.random.default_rng(int(seed))
    # Accumulate valid paired PR-AUC differences.
    differences = []
    # Count draws skipped because a class is missing.
    skipped_resamples = 0
    # Draw the fixed number of bootstrap resamples.
    for _ in range(int(resamples)):
        # Sample distinct time steps with replacement.
        drawn_steps = rng.choice(unique_steps, size=unique_steps.size, replace=True)
        # Expand whole sampled time steps into row positions.
        row_indices = expand_step_indices(step_values, drawn_steps)
        # Read resampled labels for single-class detection.
        resampled_y = y[row_indices]
        # Skip draws lacking either class because PR-AUC is undefined there.
        if np.unique(resampled_y).size < 2:
            # Count the skipped draw.
            skipped_resamples += 1
            # Continue to the next bootstrap draw.
            continue
        # Compute PR-AUC for model a on the identical whole-step draw.
        auc_a = float(average_precision_score(resampled_y, s_a[row_indices]))
        # Compute PR-AUC for model b on the same whole-step draw.
        auc_b = float(average_precision_score(resampled_y, s_b[row_indices]))
        # Store the paired difference a minus b.
        differences.append(float(auc_a - auc_b))
    # Count valid draws that contributed to the percentile interval.
    valid_resamples = len(differences)
    # Compute the 95% percentile interval when at least one valid draw exists.
    if valid_resamples > 0:
        # Read the 2.5th and 97.5th percentiles of paired differences.
        ci_low, ci_high = np.percentile(
            np.asarray(differences, dtype=float), [2.5, 97.5]
        )
        # Convert interval bounds to plain floats.
        ci_low = float(ci_low)
        # Convert the upper bound to a plain float.
        ci_high = float(ci_high)
    else:
        # Use NaN bounds when no valid draws were available.
        ci_low = float("nan")
        # Use NaN upper bound for the same reason.
        ci_high = float("nan")
    # Return aggregate-only bootstrap fields with no resampled differences stored.
    return {
        "comparison": "first_minus_second",
        "point_estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "resamples": int(resamples),
        "valid_resamples": int(valid_resamples),
        "skipped_resamples": int(skipped_resamples),
        "seed": int(seed),
        "ci_entirely_positive": bool(valid_resamples > 0 and ci_low > 0.0),
        "ci_excludes_zero": bool(
            valid_resamples > 0 and (ci_low > 0.0 or ci_high < 0.0)
        ),
    }


# Apply the pre-registered verdict rule to one paired difference summary.
def paired_gain_supported(summary):
    # Read the full-data point difference.
    point_estimate = float(summary.get("point_estimate", float("nan")))
    # Read the lower bootstrap interval bound.
    ci_low = float(summary.get("ci_low", float("nan")))
    # Require a finite positive point gain and an interval entirely above zero.
    return bool(
        np.isfinite(point_estimate)
        and np.isfinite(ci_low)
        and point_estimate > 0.0
        and ci_low > 0.0
    )


# Apply the pre-registered graph verdict across both model families and both contrasts.
def decide_graph_verdict(per_model):
    # Refuse a verdict input missing either required model family.
    if any(model_name not in per_model for model_name in MODEL_NAMES):
        # Report the missing model family.
        raise ValueError("per_model must include xgboost and logistic summaries")
    # Accumulate per-model contrast support decisions.
    details = {}
    # Evaluate each required model family separately.
    for model_name in MODEL_NAMES:
        # Read the model's paired contrast summaries.
        contrasts = per_model[model_name]
        # Require both pre-registered paired contrasts.
        if any(
            key not in contrasts for key in ("b_minus_a", "d_minus_c")
        ):
            # Refuse missing contrast summaries.
            raise ValueError(
                f"{model_name} must include b_minus_a and d_minus_c summaries"
            )
        # Apply the fixed rule to the (b)-(a) contrast.
        b_supported = paired_gain_supported(contrasts["b_minus_a"])
        # Apply the fixed rule to the (d)-(c) contrast.
        d_supported = paired_gain_supported(contrasts["d_minus_c"])
        # Record both contrast decisions and the combined model decision.
        details[model_name] = {
            "b_minus_a_supported": bool(b_supported),
            "d_minus_c_supported": bool(d_supported),
            "supported": bool(b_supported and d_supported),
        }
    # Require every model family to support both contrasts for a SUPPORTED verdict.
    overall_supported = all(
        details[model_name]["supported"] for model_name in MODEL_NAMES
    )
    # Return the fixed label and the supporting decision details.
    return {
        "label": "SUPPORTED" if overall_supported else "NOT SUPPORTED",
        "rule": "SUPPORTED only when both paired contrasts have positive point gain and a positive 95% bootstrap interval for both model families",
        "per_model": details,
    }


# Fit the frozen XGBoost family using exact pre-registered parameters and training-only class weight.
def fit_xgboost(params, x_train, y_train):
    # Import xgboost lazily so toy tests that never fit stay lightweight.
    from xgboost import XGBClassifier

    # Read training labels as integers.
    y = np.asarray(y_train, dtype=int)
    # Count training positives.
    positives = int(y.sum())
    # Count training negatives.
    negatives = int(y.size - positives)
    # Compute scale_pos_weight from training labels only.
    scale_pos_weight = (float(negatives) / float(positives)) if positives else 1.0
    # Copy the frozen params without changing any value.
    settings = dict(params)
    # Build the deterministic histogram classifier matching the repository protocol.
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **settings,
    )
    # Fit only on the labelled training rows and columns supplied by the caller.
    model.fit(np.asarray(x_train, dtype=float), y)
    # Return the fitted model for validation and final test scoring.
    return model


# Fit the fixed logistic pipeline with median fill and standardisation fitted on train only.
def fit_logistic(x_train, y_train):
    # Build the frozen preprocessing and logistic pipeline.
    model = Pipeline(
        [
            # Median-fill missing values using training medians only.
            ("imputer", SimpleImputer(strategy="median")),
            # Standardise columns using training statistics only.
            ("scaler", StandardScaler()),
            # Fit the pre-registered balanced logistic model with C=0.1.
            (
                "model",
                LogisticRegression(
                    C=LOGISTIC_C,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    # Fit only on the labelled training rows and columns supplied by the caller.
    model.fit(np.asarray(x_train, dtype=float), np.asarray(y_train, dtype=int))
    # Return the fitted pipeline for validation and final test scoring.
    return model


# Compute positive-class scores from one fitted model.
def predict_scores(model, x_data):
    # Request the positive-class probability column and return a flat float array.
    return np.asarray(
        model.predict_proba(np.asarray(x_data, dtype=float))[:, 1], dtype=float
    )
