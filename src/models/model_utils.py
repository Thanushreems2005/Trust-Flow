# Purpose: Hold the shared modelling utilities for protocol selection, metrics, ablations, and final-run guards.
# Inputs: In-memory numpy arrays, scikit-learn estimators, and JSON/log paths under the gitignored models/ directory.
# Outputs: Thresholds, metric dictionaries, cross-validation choices, saved JSON/artifacts, and final-run log entries.
# How to run: Imported by src/models/step02_train_model_b.py, step03_train_model_a.py, and step04_ablations.py.
# Used by: the F4/F5 model pipeline; this module never reads or writes feature tables itself.

# Use JSON for saved metrics and append-only final-run logs.
import json

# Read the command line so final runs are logged with the exact command.
import sys

# Record wall-clock timestamps in final-run logs.
from datetime import datetime, timezone

# Resolve log and artifact paths with pathlib.
from pathlib import Path

# Use numpy for threshold selection and NaN-safe feature scans.
import numpy as np

# Use scikit-learn for ranking metrics and time-ordered folds.
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
# Use the canonical time-series splitter for expanding in-window folds.
from sklearn.model_selection import TimeSeriesSplit
# Build the logistic baseline as an impute-scale-classify pipeline.
from sklearn.pipeline import Pipeline
# Impute missing feature values with the training-window median.
from sklearn.impute import SimpleImputer
# Standardise features using training-window statistics.
from sklearn.preprocessing import StandardScaler
# Fit the protocol logistic regression with balanced class weights.
from sklearn.linear_model import LogisticRegression
# Fit the protocol gradient-boosted tree model with native NaN handling.
from xgboost import XGBClassifier

# Set one deterministic random seed for the whole modelling pipeline.
RANDOM_STATE = 0

# Target the threshold rule at fifty percent precision, as required by the protocol.
THRESHOLD_PRECISION_TARGET = 0.50

# Report recall at these two precision levels on the test window.
RECALL_PRECISION_LEVELS = (0.50, 0.20)

# Flag a single feature as leaky above this train-window AUC.
LEAKAGE_THRESHOLD = 0.95

# Use three expanding folds inside the Model B training window.
N_TIME_FOLDS = 3


# Return one finite float or NaN so every metric is safe to serialise.
def _finite(value):
    # Convert numpy scalars to plain floats first.
    result = float(value)
    # Return NaN for infinities and keep finite values unchanged.
    return result if np.isfinite(result) else float("nan")


# Select the lowest threshold whose precision reaches the target, or the max-F1 fallback.
def choose_threshold(y_true, scores):
    # Read labels and scores as flat arrays.
    y = np.asarray(y_true, dtype=int)
    # Read scores as finite floats.
    s = np.asarray(scores, dtype=float)
    # Compute the precision-recall curve with thresholds.
    precision, recall, thresholds = precision_recall_curve(y, s)
    # Drop the final precision/recall point because it has no matching threshold.
    precision = precision[:-1]
    # Drop the final recall point for the same reason.
    recall = recall[:-1]
    # Fall back to 0.5 when the score has no usable thresholds.
    if thresholds.size == 0:
        # State that no precision target could be evaluated.
        return 0.5, "fallback 0.5 (no thresholds)"
    # Mark thresholds whose precision reaches the required target.
    at_target = precision >= THRESHOLD_PRECISION_TARGET
    # Use the target rule when at least one threshold reaches it.
    if bool(at_target.any()):
        # Choose the maximum recall among the qualifying thresholds.
        index = int(np.argmax(np.where(at_target, recall, -1.0)))
        # Return that threshold and the rule actually used.
        return float(thresholds[index]), "precision>=0.50 (max recall)"
    # Compute F1 for every threshold when the precision target is unreachable.
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    # Choose the maximum-F1 threshold.
    index = int(np.argmax(f1))
    # Return that threshold and the fallback rule.
    return float(thresholds[index]), "max F1 (50% precision unreachable)"


# Compute recall at a target test precision using the threshold that first reaches it.
def recall_at_precision(y_true, scores, target_precision):
    # Read labels and scores as flat arrays.
    y = np.asarray(y_true, dtype=int)
    # Read scores as finite floats.
    s = np.asarray(scores, dtype=float)
    # Compute the precision-recall curve.
    precision, recall, thresholds = precision_recall_curve(y, s)
    # Drop the final point that has no threshold.
    precision = precision[:-1]
    # Drop the final recall point too.
    recall = recall[:-1]
    # Require the target to be reachable by at least one threshold.
    if not bool((precision >= target_precision).any()):
        # Return NaN because the precision level is unreachable.
        return float("nan"), float("nan")
    # Choose the maximum recall among qualifying thresholds.
    index = int(np.argmax(np.where(precision >= target_precision, recall, -1.0)))
    # Return the recall and its threshold.
    return float(recall[index]), float(thresholds[index])


# Compute all required binary metrics at one fixed decision threshold.
def binary_metrics(y_true, scores, threshold):
    # Read labels and scores as flat arrays.
    y = np.asarray(y_true, dtype=int)
    # Read scores as finite floats.
    s = np.asarray(scores, dtype=float)
    # Count rows and positives for the do-nothing baseline.
    row_count = int(y.size)
    # Count the positive class.
    positive_count = int(y.sum())
    # Compute the positive rate used as the random PR-AUC baseline.
    positive_rate = positive_count / row_count if row_count else float("nan")
    # Initialise the metric dictionary.
    metrics = {
        "rows": row_count,
        "positives": positive_count,
        "positive_rate": _finite(positive_rate),
        "do_nothing_accuracy": _finite(1.0 - positive_rate),
        "random_pr_auc": _finite(positive_rate),
    }
    # Compute PR-AUC only when both classes exist.
    metrics["pr_auc"] = (
        _finite(average_precision_score(y, s))
        if 0 < positive_count < row_count
        else float("nan")
    )
    # Compute ROC-AUC only when both classes exist.
    metrics["roc_auc"] = (
        _finite(roc_auc_score(y, s))
        if 0 < positive_count < row_count
        else float("nan")
    )
    # Compute recall at each required precision level on this same window.
    for level in RECALL_PRECISION_LEVELS:
        # Read the recall at this precision target.
        recall_value, threshold_value = recall_at_precision(y, s, level)
        # Name the keys by percentage so the result table is explicit.
        suffix = f"{int(level * 100)}"
        # Store the recall value.
        metrics[f"recall_at_{suffix}_precision"] = _finite(recall_value)
        # Store the threshold that produced that recall.
        metrics[f"threshold_at_{suffix}_precision"] = _finite(threshold_value)
    # Apply the frozen decision threshold to produce labels.
    predicted = (s >= float(threshold)).astype(int)
    # Build the confusion matrix in explicit [negative, positive] order.
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    # Store the confusion-matrix entries as plain integers.
    metrics["threshold"] = float(threshold)
    # Store the true negatives.
    metrics["tn"] = int(tn)
    # Store the false positives.
    metrics["fp"] = int(fp)
    # Store the false negatives.
    metrics["fn"] = int(fn)
    # Store the true positives.
    metrics["tp"] = int(tp)
    # Compute precision at the frozen threshold.
    metrics["precision_at_threshold"] = _finite(
        tp / (tp + fp) if (tp + fp) else float("nan")
    )
    # Compute recall at the frozen threshold.
    metrics["recall_at_threshold"] = _finite(
        tp / (tp + fn) if (tp + fn) else float("nan")
    )
    # Compute accuracy at the frozen threshold, for reference only.
    metrics["accuracy_at_threshold"] = _finite(
        (tp + tn) / row_count if row_count else float("nan")
    )
    # Return the complete metric dictionary.
    return metrics


# Build three expanding, time-ordered train/validation index folds.
def time_ordered_folds(row_count, n_splits=N_TIME_FOLDS):
    # Use the canonical expanding splitter over rows already in event order.
    splitter = TimeSeriesSplit(n_splits=n_splits)
    # Create a trivial index array because the splitter needs a row count.
    indices = np.arange(row_count)
    # Materialise the train/validation index pairs.
    return list(splitter.split(indices))


# Choose hyperparameters by mean PR-AUC on the expanding folds.
def select_with_expanding_folds(estimator_factory, candidates, x_values, y_values):
    # Read labels as a flat integer array.
    y = np.asarray(y_values, dtype=int)
    # Prepare the per-candidate diagnostics.
    results = []
    # Evaluate every candidate configuration.
    for params in candidates:
        # Collect fold PR-AUC values.
        fold_scores = []
        # Walk the time-ordered folds.
        for train_index, valid_index in time_ordered_folds(len(y)):
            # Build the fold training labels.
            y_train = y[train_index]
            # Build the fold validation labels.
            y_valid = y[valid_index]
            # Skip a fold that has only one class in validation.
            if int(y_valid.sum()) in (0, len(y_valid)):
                # Record an undefined fold score.
                fold_scores.append(float("nan"))
                # Continue to the next fold.
                continue
            # Build a fresh estimator for this fold.
            estimator = estimator_factory(params, y_train)
            # Fit on the fold training rows.
            estimator.fit(x_values.iloc[train_index], y_train)
            # Score the fold validation rows.
            fold_scores.append(
                float(average_precision_score(y_valid, estimator.predict_proba(x_values.iloc[valid_index])[:, 1]))
            )
        # Compute the mean of the defined fold scores.
        defined = [score for score in fold_scores if np.isfinite(score)]
        # Use NaN when no fold was defined.
        mean_score = float(np.mean(defined)) if defined else float("nan")
        # Record the candidate and its score spread.
        results.append(
            {
                "params": params,
                "mean_pr_auc": mean_score,
                "fold_pr_auc": fold_scores,
            }
        )
    # Choose the candidate with the best finite mean PR-AUC.
    best = max(results, key=lambda item: item["mean_pr_auc"] if np.isfinite(item["mean_pr_auc"]) else -1.0)
    # Return the best result and every candidate result.
    return best, results


# Keep the fold predictions for threshold selection without retraining inside the helper.
def out_of_fold_predictions(estimator_factory, params, x_values, y_values):
    # Read labels as a flat integer array.
    y = np.asarray(y_values, dtype=int)
    # Allocate out-of-fold scores in row order.
    oof_scores = np.full(len(y), np.nan, dtype=float)
    # Walk the time-ordered folds.
    for train_index, valid_index in time_ordered_folds(len(y)):
        # Build the fold training labels.
        y_train = y[train_index]
        # Build a fresh estimator for this fold.
        estimator = estimator_factory(params, y_train)
        # Fit on the fold training rows.
        estimator.fit(x_values.iloc[train_index], y_train)
        # Store predictions for the fold validation rows.
        oof_scores[valid_index] = estimator.predict_proba(x_values.iloc[valid_index])[:, 1]
    # Return every out-of-fold score.
    return oof_scores


# Build the final estimator with the frozen hyperparameters.
def fit_final(estimator_factory, params, x_values, y_values):
    # Read labels as a flat integer array.
    y = np.asarray(y_values, dtype=int)
    # Build the estimator using the frozen parameters and training labels.
    estimator = estimator_factory(params, y)
    # Fit the estimator on the full training window.
    estimator.fit(x_values, y)
    # Return the fitted estimator.
    return estimator


# Print the required time-split ranges and positive counts.
def print_time_splits(model_name, windows):
    # Print a clear heading for the time-split check.
    print(f"[{model_name}] time-split check")
    # Walk the windows in the provided order.
    for name, frame in windows.items():
        # Read the step range for this window.
        step_min = int(frame["step"].min()) if len(frame) else -1
        # Read the maximum step for this window.
        step_max = int(frame["step"].max()) if len(frame) else -1
        # Count rows in the window.
        rows = int(len(frame))
        # Count positives in the window.
        positives = int(frame["label"].sum()) if len(frame) else 0
        # Print the range and positive count.
        print(
            f"[{model_name}] {name}: steps {step_min}-{step_max} "
            f"rows={rows:,} positives={positives:,}"
        )


# Compute a single-feature best-direction train AUC for every feature.
def single_feature_scan(x_values, y_values, feature_names):
    # Read labels as a flat integer array.
    y = np.asarray(y_values, dtype=int)
    # Prepare the feature scan rows.
    rows = []
    # Walk every feature in manifest order.
    for name in feature_names:
        # Read one feature column as floats.
        values = np.asarray(x_values[name], dtype=float)
        # Keep only finite values for this feature.
        keep = np.isfinite(values)
        # Read the matching labels.
        labels = y[keep]
        # Skip a feature with one class or no rows.
        if len(labels) == 0 or int(labels.sum()) in (0, len(labels)):
            # Record an undefined AUC.
            auc = float("nan")
        else:
            # Compute the raw ascending AUC.
            raw_auc = float(roc_auc_score(labels, values[keep]))
            # Convert it to the best direction so either direction flags leakage.
            auc = max(raw_auc, 1.0 - raw_auc)
        # Record the feature and its AUC.
        rows.append((name, auc))
    # Sort by descending AUC while keeping undefined values last.
    rows.sort(key=lambda item: item[1] if np.isfinite(item[1]) else -1.0, reverse=True)
    # Return the sorted scan.
    return rows


# Print a single-feature scan and flag features above the leakage threshold.
def print_single_feature_scan(model_name, scan_rows):
    # Print a clear heading.
    print(f"[{model_name}] single-feature train scan (best-direction ROC-AUC)")
    # Prepare the flagged list.
    flagged = []
    # Print every feature with its AUC.
    for name, auc in scan_rows:
        # Format undefined AUCs explicitly.
        auc_text = f"{auc:.4f}" if np.isfinite(auc) else "NaN"
        # Print one aligned line.
        print(f"[{model_name}]   {name:<38} {auc_text:>8}")
        # Record features above the leakage threshold.
        if np.isfinite(auc) and auc > LEAKAGE_THRESHOLD:
            # Add the feature to the flagged list.
            flagged.append((name, auc))
    # Print the flagged count.
    print(f"[{model_name}] single-feature flags above {LEAKAGE_THRESHOLD:.2f}: {len(flagged)}")
    # Return the flagged list for the saved results.
    return flagged


# Build the protocol logistic pipeline with training-only imputation and scaling.
def logistic_factory(params, y_train):
    # Build a fresh pipeline so every fold has independent fitted preprocessing.
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=float(params.get("C", 1.0)),
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


# Build the protocol XGBoost model with the training-window positive weight.
def xgboost_factory(params, y_train):
    # Read the fold or full training labels.
    y = np.asarray(y_train, dtype=int)
    # Count positives.
    positives = int(y.sum())
    # Count negatives.
    negatives = int(len(y) - positives)
    # Compute scale_pos_weight from the training labels only.
    scale_pos_weight = (negatives / positives) if positives else 1.0
    # Copy the frozen tree parameters.
    settings = dict(params)
    # Return a deterministic histogram tree with native NaN handling.
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=float(scale_pos_weight),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **settings,
    )


# Return the top gain importances with real feature names.
def top_gain_importances(model, feature_names, top_n=15):
    # Read the booster gain scores.
    raw_scores = model.get_booster().get_score(importance_type="gain")
    # Prepare the name-mapped scores.
    mapped = {}
    # Resolve XGBoost's f0-style names or preserved DataFrame names.
    for key, value in raw_scores.items():
        # Keep a real feature name unchanged.
        if key in feature_names:
            # Use the real name.
            name = key
        # Translate an f<number> key through the manifest order.
        elif key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(feature_names):
            # Use the manifest feature at that position.
            name = feature_names[int(key[1:])]
        # Keep any unexpected key visible rather than hiding it.
        else:
            # Use the raw key.
            name = key
        # Store the score by name.
        mapped[name] = float(value)
    # Sort by descending gain and keep the requested count.
    return sorted(mapped.items(), key=lambda item: item[1], reverse=True)[:top_n]


# Print the top gain importances for one fitted XGBoost model.
def print_top_importances(model_name, importances):
    # Print a clear heading.
    print(f"[{model_name}] XGBoost top gain importances")
    # Print one aligned line per importance.
    for rank, (name, value) in enumerate(importances, start=1):
        # Show the rank, feature, and gain.
        print(f"[{model_name}]   {rank:>2}. {name:<38} {value:>12.4f}")


# Run the label-shuffle check with either a holdout window or out-of-fold scores.
def label_shuffle_roc_auc(estimator_factory, params, x_train, y_train, x_eval=None, y_eval=None):
    # Read the true training labels.
    y = np.asarray(y_train, dtype=int)
    # Seed the shuffle deterministically.
    rng = np.random.default_rng(RANDOM_STATE)
    # Copy the labels before shuffling.
    shuffled = y.copy()
    # Shuffle the training labels in place.
    rng.shuffle(shuffled)
    # Use a separate holdout when the caller provides one.
    if x_eval is not None and y_eval is not None:
        # Fit on the shuffled training labels.
        estimator = estimator_factory(params, shuffled)
        # Fit the estimator.
        estimator.fit(x_train, shuffled)
        # Score the unchanged holdout.
        scores = estimator.predict_proba(x_eval)[:, 1]
        # Read the unchanged holdout labels.
        true_labels = np.asarray(y_eval, dtype=int)
    # Otherwise use time-ordered out-of-fold predictions on the shuffled train labels.
    else:
        # Produce out-of-fold scores.
        scores = out_of_fold_predictions(estimator_factory, params, x_train, shuffled)
        # Compare against the unchanged training labels.
        true_labels = y
    # Keep finite scores.
    keep = np.isfinite(scores)
    # Read the matching labels.
    labels = true_labels[keep]
    # Return NaN when only one class remains.
    if len(labels) == 0 or int(labels.sum()) in (0, len(labels)):
        # Signal an undefined shuffle AUC.
        return float("nan")
    # Return the shuffle-check ROC-AUC.
    return _finite(roc_auc_score(labels, scores[keep]))


# Print one labelled metric block for a model and estimator.
def print_metric_block(model_name, estimator_name, metrics):
    # Print the heading.
    print(f"[{model_name}/{estimator_name}] metrics")
    # Print the row and positive counts.
    print(
        f"[{model_name}/{estimator_name}]   rows={metrics['rows']:,} "
        f"positives={metrics['positives']:,} positive_rate={metrics['positive_rate']:.6f}"
    )
    # Print the ranking metrics.
    print(
        f"[{model_name}/{estimator_name}]   PR-AUC={metrics['pr_auc']:.4f} "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )
    # Print recall at the two required precision levels.
    print(
        f"[{model_name}/{estimator_name}]   recall@50%prec="
        f"{metrics['recall_at_50_precision']:.4f} "
        f"recall@20%prec={metrics['recall_at_20_precision']:.4f}"
    )
    # Print the confusion matrix at the frozen threshold.
    print(
        f"[{model_name}/{estimator_name}]   threshold={metrics['threshold']:.6f} "
        f"tn={metrics['tn']:,} fp={metrics['fp']:,} "
        f"fn={metrics['fn']:,} tp={metrics['tp']:,}"
    )
    # Print the baselines.
    print(
        f"[{model_name}/{estimator_name}]   do_nothing_accuracy="
        f"{metrics['do_nothing_accuracy']:.6f} random_pr_auc={metrics['random_pr_auc']:.6f}"
    )


# Read one JSON payload from disk.
def load_json(path):
    # Open the JSON file.
    with Path(path).open("r", encoding="utf-8") as handle:
        # Return the decoded payload.
        return json.load(handle)


# Save one JSON payload under the gitignored models/ directory.
def save_json(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write readable JSON.
    with target.open("w", encoding="utf-8") as handle:
        # Serialise deterministically.
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        # End with a newline.
        handle.write("\n")


# Refuse a second final run unless the caller explicitly forces it, and log every final run.
def final_run_guard(log_path, force, context):
    # Resolve the run-log path.
    target = Path(log_path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Detect an existing non-empty run log.
    already_ran = target.exists() and target.stat().st_size > 0
    # Refuse a repeat final run unless force is set.
    if already_ran and not force:
        # Explain how to override deliberately.
        raise RuntimeError(
            f"final stage already ran and is logged at {target}; "
            "pass --force to run it again"
        )
    # Build the log entry with the exact command and context.
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "argv": list(sys.argv),
        "context": context,
    }
    # Append one JSON line to the run log.
    with target.open("a", encoding="utf-8") as handle:
        # Write the entry and a newline.
        handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    # Return the resolved log path for reporting.
    return target
