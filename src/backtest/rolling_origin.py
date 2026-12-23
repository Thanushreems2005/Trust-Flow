# Purpose: Hold pure rolling-origin window bounds, test-window guards, in-memory window fitting, thresholding, and summary helpers for Model A.
# Inputs: In-memory pandas frames with step/label/feature columns, frozen feature names, estimator factory/params, and the frozen test-range constant.
# Outputs: Per-window rows counts, eval metrics, alert rates, summaries, and clock-step bounds; no file I/O and no test-window use.
# How to run: Imported by tests/test_rolling_backtest.py and src/backtest/step_run_rolling_backtest.py.
# Used by: the A10 rolling-origin backtest runner; every model fit happens in memory only.

# Use numpy for step masks, array conversion, and summary statistics.
import numpy as np

# Import the frozen feature-matrix helper so windows use the deployable-input contract.
from src.models.step01_load_training_tables import feature_matrix

# Import the frozen threshold rule, metric helper, and fitting wrapper.
from src.models.model_utils import binary_metrics, choose_threshold, fit_final

# Freeze the Model A test window so no helper can touch steps 621-743.
MODEL_A_TEST_RANGE = (621, 743)

# Freeze the five rolling-origin window end steps in required order.
WINDOW_ENDS = (320, 380, 440, 500, 560)

# Freeze the 60-step width of every validation and eval segment.
WINDOW_WIDTH = 60

# Name the metrics reported as min/mean/max across the five windows.
SUMMARY_METRICS = (
    "eval_pr_auc",
    "eval_roc_auc",
    "eval_precision",
    "eval_recall",
    "eval_alert_rate",
    "validation_alert_rate",
    "alert_rate_ratio",
    "eval_base_rate",
)


# Refuse any step that falls inside the forbidden Model A test range.
def assert_no_test_steps(steps, test_range=MODEL_A_TEST_RANGE):
    # Read step values as finite floats.
    values = np.asarray(steps, dtype=float)
    # Require a finite ordered test range.
    low, high = test_range
    # Refuse a malformed range before comparing values.
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        # Report the malformed test range.
        raise ValueError("test_range must be a finite (low, high) pair")
    # Refuse non-finite step values because they cannot be placed in a window.
    if not np.isfinite(values).all():
        # Report the non-finite steps.
        raise ValueError("steps contain non-finite values")
    # Detect any step inside the inclusive forbidden test window.
    if np.any((values >= low) & (values <= high)):
        # Stop when a test-window step appears.
        raise ValueError(
            f"Model A test-window steps {int(low)}-{int(high)} are forbidden"
        )
    # Return None so the guard reads as a check.
    return None


# Refuse a clock-step interval that overlaps the forbidden test range.
def _assert_bounds_outside_test(bounds, test_range):
    # Unpack the inclusive interval.
    low, high = bounds
    # Require finite ordered bounds.
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        # Report the malformed bounds.
        raise ValueError("window bounds must be a finite (low, high) pair")
    # Read the forbidden range endpoints.
    test_low, test_high = test_range
    # Detect an inclusive overlap between the window interval and the test range.
    if low <= test_high and high >= test_low:
        # Stop before any window construction can use test steps.
        raise ValueError(
            f"window bounds ({int(low)}, {int(high)}) overlap the forbidden "
            f"Model A test window {int(test_low)}-{int(test_high)}"
        )
    # Return None after the overlap check.
    return None


# Build exact inclusive train, validation, and eval bounds for one window end T.
def window_bounds(T, width=WINDOW_WIDTH, test_range=MODEL_A_TEST_RANGE):
    # Require an integer T that leaves room for a non-empty training window.
    T_int = int(T)
    # Refuse non-integer T silently changing the window definition.
    if float(T) != float(T_int):
        # Report the non-integer window end.
        raise ValueError("T must be an integer step")
    # Require a positive window width.
    width_int = int(width)
    # Refuse widths that do not produce a full training history.
    if width_int <= 0 or T_int <= width_int:
        # Report the invalid width/T combination.
        raise ValueError("width must be positive and T must exceed width")
    # Train uses every step at or below T-60.
    train = (1, T_int - width_int)
    # Validation uses steps strictly above T-60 and at or below T.
    validation = (T_int - width_int + 1, T_int)
    # Eval uses steps strictly above T and at or below T+60.
    evaluation = (T_int + 1, T_int + width_int)
    # Refuse any interval that would touch the Model A test range.
    for bounds in (train, validation, evaluation):
        # Check this window segment against the frozen test range.
        _assert_bounds_outside_test(bounds, test_range)
    # Return the exact window specification.
    return {
        "T": T_int,
        "train": train,
        "validation": validation,
        "eval": evaluation,
    }


# Build all five frozen rolling-origin window specifications in order.
def rolling_window_specs(ends=WINDOW_ENDS, width=WINDOW_WIDTH, test_range=MODEL_A_TEST_RANGE):
    # Build one exact specification per frozen T.
    return [window_bounds(T, width=width, test_range=test_range) for T in ends]


# Materialize one inclusive step interval while refusing test-window rows.
def slice_steps(frame, bounds, test_range=MODEL_A_TEST_RANGE):
    # Require a step column before filtering.
    if "step" not in frame.columns:
        # Report the missing step column.
        raise ValueError("frame must contain a step column")
    # Refuse bounds that overlap the forbidden test range.
    _assert_bounds_outside_test(bounds, test_range)
    # Unpack the inclusive bounds.
    low, high = bounds
    # Read step values as floats for a deterministic mask.
    step_values = np.asarray(frame["step"], dtype=float)
    # Select only rows inside the inclusive interval.
    selected = frame.loc[(step_values >= low) & (step_values <= high)].copy()
    # Re-check the selected rows for any test-window step.
    assert_no_test_steps(selected["step"], test_range)
    # Return the selected rows.
    return selected


# Evaluate one rolling-origin window with validation-only thresholding and one eval score.
def evaluate_rolling_window(
    frame,
    features,
    T,
    estimator_factory,
    params,
    test_range=MODEL_A_TEST_RANGE,
    width=WINDOW_WIDTH,
):
    # Compute exact inclusive bounds for this T.
    bounds = window_bounds(T, width=width, test_range=test_range)
    # Materialize the training window while refusing test rows.
    train_frame = slice_steps(frame, bounds["train"], test_range)
    # Materialize the validation window while refusing test rows.
    validation_frame = slice_steps(frame, bounds["validation"], test_range)
    # Materialize the eval window while refusing test rows.
    eval_frame = slice_steps(frame, bounds["eval"], test_range)
    # Refuse empty windows because every metric or fit would be undefined.
    if len(train_frame) == 0 or len(validation_frame) == 0 or len(eval_frame) == 0:
        # Report the empty window problem.
        raise ValueError(f"rolling window T={bounds['T']} has an empty segment")
    # Build the training matrix from the frozen feature list.
    x_train = feature_matrix(train_frame, features)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the validation matrix from the same features.
    x_valid = feature_matrix(validation_frame, features)
    # Read validation labels positionally.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Build the eval matrix from the same features.
    x_eval = feature_matrix(eval_frame, features)
    # Read eval labels positionally.
    y_eval = eval_frame["label"].to_numpy(dtype=int)
    # Fit the frozen estimator on the training window in memory only.
    model = fit_final(estimator_factory, params, x_train, y_train)
    # Score validation once for validation-only threshold selection.
    validation_scores = np.asarray(model.predict_proba(x_valid)[:, 1], dtype=float)
    # Choose the threshold with the frozen precision rule and frozen fallback.
    threshold, threshold_rule = choose_threshold(y_valid, validation_scores)
    # Compute validation metrics at the chosen threshold.
    validation_metrics = binary_metrics(y_valid, validation_scores, threshold)
    # Score eval once at the validation-derived threshold.
    eval_scores = np.asarray(model.predict_proba(x_eval)[:, 1], dtype=float)
    # Compute eval metrics at the same threshold.
    eval_metrics = binary_metrics(y_eval, eval_scores, threshold)
    # Count validation alerts as the precision denominator.
    validation_alerts = int(validation_metrics["tp"] + validation_metrics["fp"])
    # Count eval alerts as the eval alert-rate numerator.
    eval_alerts = int(eval_metrics["tp"] + eval_metrics["fp"])
    # Compute validation alert rate safely.
    validation_alert_rate = (
        validation_alerts / int(validation_metrics["rows"])
        if int(validation_metrics["rows"]) > 0
        else None
    )
    # Compute eval alert rate safely.
    eval_alert_rate = (
        eval_alerts / int(eval_metrics["rows"])
        if int(eval_metrics["rows"]) > 0
        else None
    )
    # Compute eval/validation alert-rate ratio only when validation rate is positive.
    if validation_alert_rate is not None and validation_alert_rate > 0.0 and eval_alert_rate is not None:
        # Divide eval rate by validation rate.
        alert_rate_ratio = float(eval_alert_rate / validation_alert_rate)
    # Leave the ratio undefined when the validation rate is zero.
    else:
        # Store None so JSON serialization stays strict.
        alert_rate_ratio = None
    # Return every required per-window value in a flat record.
    return {
        "T": int(bounds["T"]),
        "train_steps": [int(bounds["train"][0]), int(bounds["train"][1])],
        "validation_steps": [int(bounds["validation"][0]), int(bounds["validation"][1])],
        "eval_steps": [int(bounds["eval"][0]), int(bounds["eval"][1])],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "validation_rows": int(len(validation_frame)),
        "validation_positives": int(y_valid.sum()),
        "eval_rows": int(len(eval_frame)),
        "eval_positives": int(y_eval.sum()),
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "eval_pr_auc": float(eval_metrics["pr_auc"]),
        "eval_roc_auc": float(eval_metrics["roc_auc"]),
        "eval_precision": float(eval_metrics["precision_at_threshold"]),
        "eval_recall": float(eval_metrics["recall_at_threshold"]),
        "eval_alert_rate": float(eval_alert_rate) if eval_alert_rate is not None else None,
        "validation_alert_rate": float(validation_alert_rate) if validation_alert_rate is not None else None,
        "alert_rate_ratio": alert_rate_ratio,
        "eval_base_rate": float(eval_metrics["positive_rate"]),
    }


# Run every frozen rolling-origin window for one estimator in order.
def run_rolling_backtest(
    frame,
    features,
    estimator_factory,
    params,
    window_ends=WINDOW_ENDS,
    width=WINDOW_WIDTH,
    test_range=MODEL_A_TEST_RANGE,
):
    # Collect one evaluated row per requested window end.
    rows = []
    # Walk the window ends in frozen order.
    for T in window_ends:
        # Evaluate this window and append its row.
        rows.append(
            evaluate_rolling_window(
                frame,
                features,
                T,
                estimator_factory,
                params,
                test_range=test_range,
                width=width,
            )
        )
    # Return all window rows.
    return rows


# Compute min, mean, and max across window rows for every reported metric.
def summarize_windows(rows, metric_names=SUMMARY_METRICS):
    # Prepare the per-metric summary dictionary.
    summary = {}
    # Walk every reported metric in fixed order.
    for metric in metric_names:
        # Collect finite numeric values from the window rows.
        values = []
        # Inspect each window row.
        for row in rows:
            # Read the metric value when present.
            value = row.get(metric)
            # Keep only finite numeric values.
            if value is not None and np.isfinite(float(value)):
                # Append the metric value as a float.
                values.append(float(value))
        # Build the summary block for this metric.
        if values:
            # Compute min, mean, and max over the finite values.
            summary[metric] = {
                "min": float(np.min(values)),
                "mean": float(np.mean(values)),
                "max": float(np.max(values)),
            }
        # Keep explicit nulls if no finite value exists.
        else:
            # Store null summaries without NaN literals.
            summary[metric] = {"min": None, "mean": None, "max": None}
    # Return the summary dictionary.
    return summary
