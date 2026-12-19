# Purpose: Implement Audit 3 shortcut-dependence plumbing (sections 4, 5, 6, 11.2, and 12) with validation-only reference loading, alignment, isolated Model A control/no-time/time-only fits, and an exploratory Model B OOF mirror.
# Inputs: A caller-supplied repo root and allowed reference path, in-memory event/label/score arrays, named-column feature frames, a fresh-estimator builder, a reference PR-AUC, and time-column names only; tests use temporary toy archives.
# Outputs: Reference PR-AUC dictionaries or INCONCLUSIVE reasons, an alignment cross-check, required Model A PR-AUCs/statuses/reasons, and an explicitly labelled exploratory Model B PR-AUC/status dictionary.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_shortcut -v
# Used by: A3b-4 red/green verification and the A3 trust-audit runner; the runner remains responsible for real permitted inputs and the single run.

# Use gc to reclaim every fresh diagnostic model after scoring as section 6 requires.
import gc  # Standard-library garbage collector.
# Use math for finite checks on reference, drop, gap, and time-only rate operands.
import math  # Standard-library numeric predicate helper.
# Use Path to resolve the single permitted npz path under the caller's repo root.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy for toy/reference arrays, OOF score storage, and row slicing.
import numpy as np  # Standard repository numeric dependency.
# Use average_precision_score for the frozen section 4 PR-AUC metric.
from sklearn.metrics import average_precision_score  # Frozen ranking metric implementation.
# Import the frozen section 1 and section 4 status rules from A2a.
from src.audits.trust_audit_core import aggregate_status, no_time_status, time_only_status  # Reuse tested status rules.
# Import the section 5 npz allowlist, window map, and no-test guard from A2b.
from src.audits.trust_audit_guards import assert_no_test_rows, assert_npz_allowed, model_window  # Reuse tested guards.
# Import the tested section 12.4 exception-isolation helper from A3b-3.
from src.audits.trust_audit_shuffle import run_isolated  # Reuse the tested isolation wrapper.
# Import the frozen Model B expanding-fold routine used by the exploratory mirror.
from src.models.model_utils import time_ordered_folds  # Frozen TimeSeriesSplit(n_splits=3) routine.

# Freeze the section 1 INCONCLUSIVE status spelling for local result construction.
INCONCLUSIVE = "INCONCLUSIVE"  # Section 1 status when a required value is missing or undefined.
# Freeze the Model A label used by the section 2 window map.
MODEL_A = "Model A"  # Model A step-window name.
# Freeze the first permitted Model A validation step from section 4.
VALIDATION_FIRST_STEP = 501  # Inclusive validation start.
# Freeze the last permitted Model A validation step from section 4.
VALIDATION_LAST_STEP = 620  # Inclusive validation end.
# Freeze the recorded full-model validation PR-AUC used only as a descriptive cross-check.
RECORDED_MODEL_A_PR_AUC = 0.5433  # Section 4 recorded reference value.
# Freeze the default time-feature pair removed by the required and exploratory checks.
DEFAULT_TIME_COLS = ("hour_of_day", "day_of_week")  # Section 4 time columns.
# Freeze the section 4 no-time relative-drop limit for readable reporting.
NO_TIME_DROP_LIMIT = 0.20  # Required no-time relative-drop limit.
# Freeze the amendment 11.2 control-gap tolerance for readable reporting.
CONTROL_GAP_TOLERANCE = 0.05  # Required control-gap tolerance.
# Freeze the section 4 time-only rate multiplier for readable reporting.
TIME_ONLY_RATE_FACTOR = 2.0  # Time-only PR-AUC limit multiplier.


# Build one INCONCLUSIVE result with a non-empty reason.
def _inconclusive(reason):  # Return the shared inconclusive dictionary.
    # Convert the reason to text so callers always receive a reportable string.
    text = str(reason)  # Normalise the reason text.
    # Return the section 1 status with the explicit reason.
    return {"status": INCONCLUSIVE, "reason": text}  # Inconclusive result shape.


# Convert a value to a float without crashing on malformed caller input.
def _safe_float(value):  # Return a float or NaN.
    # Attempt the standard float conversion.
    try:  # Isolate malformed numeric inputs.
        # Return the converted value.
        return float(value)  # Numeric operand.
    # Treat conversion failures as an undefined numeric operand.
    except (TypeError, ValueError):  # Malformed numeric input.
        # Return NaN so status helpers can mark the check INCONCLUSIVE.
        return float("nan")  # Undefined operand.


# Resolve the already-allowlisted relative npz path under the caller's repo root.
def _resolve_relative(repo_root, rel_path):  # Return a safe path under repo_root.
    # Normalise separators before splitting the relative path.
    text = str(rel_path).replace("\\", "/")  # Host-independent separator form.
    # Split into non-empty components.
    parts = [part for part in text.split("/") if part]  # Path components.
    # Join only those components under the caller's root.
    return Path(repo_root).joinpath(*parts)  # Keep the load under the supplied root.


# Compute the section 4 relative drop only when its operands are finite and the reference is positive.
def _relative_drop(reference, no_time):  # Return the raw relative drop or NaN.
    # Require a positive finite reference and a finite no-time metric.
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(no_time):  # Undefined operand guard.
        # Return NaN so the report keeps the undefined value visible.
        return float("nan")  # Undefined relative drop.
    # Apply the section 4 relative-drop formula.
    return (reference - no_time) / reference  # Section 4 relative drop.


# Compute the amendment 11.2 control gap only when its operands are finite and the reference is positive.
def _control_gap(reference, control):  # Return the raw control gap or NaN.
    # Require a positive finite reference and a finite control metric.
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(control):  # Undefined operand guard.
        # Return NaN so the report keeps the undefined value visible.
        return float("nan")  # Undefined control gap.
    # Apply the amendment 11.2 control-gap formula.
    return abs(control - reference) / reference  # Amendment 11.2 control gap.


# Compute PR-AUC only when both label classes exist.
def _pr_auc(labels, scores):  # Return a plain float or NaN.
    # Read labels as a flat integer array.
    y = np.asarray(labels, dtype=int).reshape(-1)  # Label vector.
    # Read scores as a flat float array.
    s = np.asarray(scores, dtype=float).reshape(-1)  # Score vector.
    # Count positives for the class-presence guard.
    positives = int(y.sum())  # Positive count.
    # Treat an empty or single-class vector as undefined ranking.
    if y.size == 0 or positives == 0 or positives == y.size:  # Undefined ranking condition.
        # Return NaN because average precision needs both classes.
        return float("nan")  # Undefined PR-AUC.
    # Compute the frozen section 4 metric.
    return float(average_precision_score(y, s))  # Section 4 PR-AUC.


# Select named columns from a pandas-like frame or positional columns from an array.
def _select_columns(matrix, columns):  # Return the selected feature matrix.
    # Prefer label-based pandas selection when the frame exposes loc.
    if hasattr(matrix, "loc"):  # DataFrame branch.
        # Select the requested named columns without mutating the frame.
        return matrix.loc[:, list(columns)]  # Named-column selection.
    # Fall back to positional numpy selection.
    return np.asarray(matrix)[:, list(columns)]  # Positional selection.


# Select integer rows from a pandas-like frame or numpy array.
def _take_rows(matrix, indices):  # Return the selected rows.
    # Prefer pandas positional slicing when the frame exposes iloc.
    if hasattr(matrix, "iloc"):  # DataFrame branch.
        # Select the requested row positions without mutating the frame.
        return matrix.iloc[indices]  # Positional pandas rows.
    # Fall back to numpy positional indexing.
    return np.asarray(matrix)[indices]  # Positional numpy rows.


# Read a PR-AUC from a successful isolated result.
def _result_pr_auc(result):  # Return a float or NaN.
    # Require a mapping with a pr_auc value.
    if not isinstance(result, dict) or "pr_auc" not in result:  # Missing metric guard.
        # Return NaN when the isolated check did not produce a metric.
        return float("nan")  # Undefined metric.
    # Convert the reported metric safely.
    return _safe_float(result["pr_auc"])  # Reported PR-AUC.


# Read an isolated execution failure reason for reporting.
def _failure_reason(name, result):  # Return a reason string or None.
    # Only INCONCLUSIVE isolated results carry execution failures.
    if isinstance(result, dict) and result.get("status") == INCONCLUSIVE:  # Isolated failure check.
        # Prefer the recorded exception class and message.
        error_class = result.get("error_class", "Exception")  # Exception class name.
        # Read the recorded exception message.
        error_text = result.get("error", "execution failed")  # Exception message.
        # Build a labelled reason for the caller.
        return f"{name}: {error_class}: {error_text}"  # Labelled failure reason.
    # Return None when the isolated check succeeded.
    return None  # No failure reason.


# Fit one fresh diagnostic estimator on selected columns and score validation rows.
def _fit_columns_pr(build_estimator, X_fit, y_fit, X_score, y_score, columns):  # Return one PR-AUC dict.
    # Initialise the estimator reference so cleanup is safe on early failures.
    estimator = None  # No model exists before the builder call.
    # Guarantee model deletion and memory collection after every fit attempt.
    try:  # Section 6 cleanup boundary.
        # Select the same named columns from the training window.
        fit_matrix = _select_columns(X_fit, columns)  # Training feature matrix.
        # Select the same named columns from the validation window.
        score_matrix = _select_columns(X_score, columns)  # Validation feature matrix.
        # Build a fresh diagnostic estimator from the unchanged training labels.
        estimator = build_estimator(y_fit)  # Fresh audit model, never a frozen saved model.
        # Fit only on the training window and unchanged labels.
        estimator.fit(fit_matrix, y_fit)  # Section 4 diagnostic fit.
        # Score only the validation window and take positive-class probabilities.
        scores = np.asarray(estimator.predict_proba(score_matrix), dtype=float)[:, 1]  # Validation-only scores.
        # Compute PR-AUC against unchanged validation labels.
        return {"pr_auc": _pr_auc(y_score, scores)}  # Section 4 metric.
    # Delete the fitted model and collect memory after scoring or failure.
    finally:  # Cleanup block for the diagnostic model.
        # Drop the local estimator reference when a model was built.
        if estimator is not None:  # Model-created branch.
            # Release the fitted diagnostic estimator.
            del estimator  # Remove the local model reference.
        # Reclaim memory after this isolated fit.
        gc.collect()  # Section 6 cleanup after each fit.


# Fit one fresh Model B OOF check on selected columns without shuffling labels or rows.
def _oof_columns_pr(build_estimator, X, y, columns):  # Return OOF PR-AUC and scored-row counts.
    # Build the frozen three expanding time-ordered folds in event order.
    folds = time_ordered_folds(int(y.size))  # Frozen TimeSeriesSplit(n_splits=3) folds.
    # Allocate OOF scores with NaN in the unscored initial block.
    oof_scores = np.full(int(y.size), np.nan, dtype=float)  # NaN marks unscored rows.
    # Walk every frozen expanding fold in order.
    for train_index, valid_index in folds:  # One fold of the frozen OOF protocol.
        # Initialise the fold estimator reference so cleanup is safe on early failures.
        estimator = None  # No fold model exists before the builder call.
        # Guarantee model deletion and memory collection after every fold fit attempt.
        try:  # Section 6 cleanup boundary.
            # Select the requested columns once for this fold's frame.
            fold_matrix = _select_columns(X, columns)  # Fold feature frame.
            # Build a fresh fold estimator from the unchanged fold training labels.
            estimator = build_estimator(y[train_index])  # Fresh audit model, never a saved model.
            # Fit only on the fold's training rows and unchanged labels.
            estimator.fit(_take_rows(fold_matrix, train_index), y[train_index])  # Fold training fit.
            # Score only the fold's validation rows.
            fold_scores = np.asarray(estimator.predict_proba(_take_rows(fold_matrix, valid_index)), dtype=float)[:, 1]  # Fold validation scores.
            # Store fold validation scores positionally in the full OOF array.
            oof_scores[valid_index] = fold_scores  # Keep the initial block NaN.
        # Delete the fold model and collect memory after scoring or failure.
        finally:  # Cleanup block for the fold model.
            # Drop the local fold estimator reference when a model was built.
            if estimator is not None:  # Model-created branch.
                # Release the fitted fold estimator.
                del estimator  # Remove the local fold model reference.
            # Reclaim memory after this fold fit.
            gc.collect()  # Section 6 cleanup after each fold fit.
    # Drop the NaN unscored initial block before computing any metric.
    keep = np.isfinite(oof_scores)  # Rows that received a finite OOF score.
    # Read unchanged labels on scored rows only.
    scored_labels = y[keep]  # Unchanged OOF scoring labels.
    # Read finite OOF scores on scored rows only.
    scored_scores = oof_scores[keep]  # OOF scores for scored rows.
    # Count scored rows for the section 4 validation-rate denominator.
    scored_rows = int(scored_labels.size)  # Scored row count.
    # Count unchanged positives among scored rows.
    positives = int(scored_labels.sum())  # Scored positive count.
    # Return the OOF metric and counts needed by the exploratory statuses.
    return {"pr_auc": _pr_auc(scored_labels, scored_scores), "rows": scored_rows, "positives": positives, "folds": len(folds)}  # OOF result shape.


# Load the single permitted validation-only reference npz and compute its PR-AUC.
def reference_from_npz(repo_root, rel_path):  # Return reference metrics or an INCONCLUSIVE reason.
    # Refuse any other npz path before opening any file.
    assert_npz_allowed(rel_path)  # Section 5 allowlist guard fires first.
    # Resolve the allowlisted relative path under the caller's repo root.
    path = _resolve_relative(repo_root, rel_path)  # Safe path under the supplied root.
    # Isolate file and array-shape failures as INCONCLUSIVE rather than crashes.
    try:  # Reference-read boundary.
        # Open the npz without pickle support and close it after array extraction.
        with np.load(path, allow_pickle=False) as data:  # Section 5 read-only reference archive.
            # List the required section 4 arrays.
            required = ("event_sequence", "step", "label", "score")  # Required array names.
            # Find every required array that is absent.
            missing = [key for key in required if key not in data.files]  # Missing-array list.
            # Return INCONCLUSIVE with the missing array names.
            if missing:  # Missing-key branch.
                # Name every absent required array.
                return _inconclusive("missing npz array(s): " + ", ".join(missing))  # Missing-key reason.
            # Read the step array before any metric computation.
            step_values = np.asarray(data["step"])  # Step values.
            # Require a one-dimensional step vector so each row has one window.
            if step_values.ndim != 1:  # Step-shape guard.
                # Return INCONCLUSIVE rather than guessing a window.
                return _inconclusive("npz step array must be one-dimensional")  # Step-shape reason.
            # Convert every step to an integer without crashing on malformed values.
            try:  # Step-conversion boundary.
                # Build the integer step list.
                step_ints = [int(value) for value in step_values]  # Integer steps.
            # Treat malformed step values as an undefined reference.
            except (TypeError, ValueError) as exc:  # Malformed step values.
                # Return INCONCLUSIVE with the conversion failure.
                return _inconclusive(f"npz step array is not integral: {type(exc).__name__}: {exc}")  # Step-conversion reason.
            # Map every step through the frozen Model A window helper.
            windows = [model_window(MODEL_A, step) for step in step_ints]  # Frozen window names.
            # Refuse any test-window step through the frozen section 5 guard.
            try:  # No-test guard boundary.
                # The guard raises when any mapped step is test.
                assert_no_test_rows(windows)  # Section 5 no-test guard.
            # Convert the guard violation into an INCONCLUSIVE reference result.
            except ValueError as exc:  # Test-window step detected.
                # Identify the first forbidden test step for the reason.
                bad_step = next((step for step, window in zip(step_ints, windows) if window == "test"), None)  # First test step.
                # Return INCONCLUSIVE without computing any metric.
                return _inconclusive(f"npz step {bad_step} is in the forbidden test window: {exc}")  # Test-window reason.
            # Find the first step that is outside the required validation window.
            bad_window = next(((step, window) for step, window in zip(step_ints, windows) if window != "validation"), None)  # First non-validation step.
            # Return INCONCLUSIVE for train, history, test, or unassigned steps.
            if bad_window is not None:  # Non-validation branch.
                # Name the offending step and its frozen window.
                return _inconclusive(f"npz step {bad_window[0]} is {bad_window[1]}, not validation (501-620)")  # Window-range reason.
            # Read the remaining reference arrays.
            event_sequence = np.asarray(data["event_sequence"])  # Event order.
            # Read labels as the unchanged reference labels.
            label = np.asarray(data["label"])  # Reference labels.
            # Read scores as the saved reference scores.
            score = np.asarray(data["score"])  # Reference scores.
            # Require one-dimensional event, label, and score vectors.
            if event_sequence.ndim != 1 or label.ndim != 1 or score.ndim != 1:  # Shape guard.
                # Return INCONCLUSIVE for malformed array shapes.
                return _inconclusive("npz arrays event_sequence, label, and score must be one-dimensional")  # Shape reason.
            # Require matching lengths before scoring.
            if event_sequence.shape != label.shape or label.shape != score.shape:  # Length guard.
                # Return INCONCLUSIVE with the observed lengths.
                return _inconclusive(f"npz array length mismatch: event_sequence={event_sequence.size}, label={label.size}, score={score.size}")  # Length reason.
            # Require a non-empty reference.
            if label.size == 0:  # Empty-reference guard.
                # Return INCONCLUSIVE because no metric can be defined.
                return _inconclusive("npz reference is empty")  # Empty-reference reason.
            # Convert labels and scores for the frozen metric.
            try:  # Metric-conversion boundary.
                # Read labels as integers.
                labels_int = label.astype(int)  # Integer labels.
                # Read scores as floats.
                scores_float = score.astype(float)  # Float scores.
                # Compute the frozen average_precision_score metric.
                pr_auc = float(average_precision_score(labels_int, scores_float))  # Section 4 PR-AUC.
            # Treat malformed arrays as an undefined reference.
            except (TypeError, ValueError) as exc:  # Metric-conversion failure.
                # Return INCONCLUSIVE with the failure details.
                return _inconclusive(f"npz arrays could not be scored: {type(exc).__name__}: {exc}")  # Metric-failure reason.
            # Count reference rows.
            rows = int(labels_int.size)  # Reference row count.
            # Count reference positives.
            positives = int(labels_int.sum())  # Reference positive count.
            # Return the required reference fields plus status for alignment callers.
            return {"status": "PASS", "reason": None, "pr_auc": pr_auc, "rows": rows, "positives": positives, "event_sequence": event_sequence, "label": label}  # Reference result.
    # Treat file-open failures as an INCONCLUSIVE reference result.
    except (OSError, ValueError) as exc:  # File-read failure.
        # Return INCONCLUSIVE with the exception class and message.
        return _inconclusive(f"npz load failed: {type(exc).__name__}: {exc}")  # Load-failure reason.


# Check that the reference and validation rows align by event sequence and unchanged labels.
def check_reference_alignment(ref, val_event_sequence, val_label, recorded_pr=RECORDED_MODEL_A_PR_AUC):  # Return alignment status and cross-check.
    # Require a mapping reference so missing fields can be reported rather than crashing.
    if not isinstance(ref, dict):  # Reference-type guard.
        # Return INCONCLUSIVE for a malformed reference.
        return _inconclusive("reference is not a dictionary")  # Reference-type reason.
    # Propagate an INCONCLUSIVE reference load as the alignment result.
    if ref.get("status") == INCONCLUSIVE:  # Reference-load failure branch.
        # Preserve the reference reason when available.
        return _inconclusive("reference is INCONCLUSIVE: " + str(ref.get("reason", "no reason recorded")))  # Reference-failure reason.
    # List the reference fields needed for alignment and the cross-check.
    required = ("pr_auc", "event_sequence", "label")  # Required reference fields.
    # Find every absent reference field.
    missing = [key for key in required if key not in ref]  # Missing-field list.
    # Return INCONCLUSIVE when the reference cannot be aligned.
    if missing:  # Missing-field branch.
        # Name every missing reference field.
        return _inconclusive("reference missing field(s): " + ", ".join(missing))  # Missing-field reason.
    # Convert the reference and validation arrays without crashing on malformed input.
    try:  # Array-conversion boundary.
        # Read reference event sequence.
        ref_events = np.asarray(ref["event_sequence"])  # Reference events.
        # Read reference labels as integers.
        ref_labels = np.asarray(ref["label"], dtype=int)  # Reference labels.
        # Read validation event sequence.
        val_events = np.asarray(val_event_sequence)  # Validation events.
        # Read validation labels as integers.
        val_labels = np.asarray(val_label, dtype=int)  # Validation labels.
    # Treat malformed arrays as an undefined alignment.
    except (TypeError, ValueError) as exc:  # Array-conversion failure.
        # Return INCONCLUSIVE with the conversion failure.
        return _inconclusive(f"alignment arrays could not be read: {type(exc).__name__}: {exc}")  # Conversion reason.
    # Require one-dimensional event and label vectors.
    if ref_events.ndim != 1 or ref_labels.ndim != 1 or val_events.ndim != 1 or val_labels.ndim != 1:  # Shape guard.
        # Return INCONCLUSIVE for malformed alignment shapes.
        return _inconclusive("alignment arrays must be one-dimensional")  # Shape reason.
    # Require event and label lengths to match inside each side.
    if ref_events.shape != ref_labels.shape or val_events.shape != val_labels.shape:  # Internal-length guard.
        # Return INCONCLUSIVE when event/label lengths differ.
        return _inconclusive("event_sequence/label length mismatch")  # Internal-length reason.
    # Require the reference and validation row counts to match.
    if ref_events.size != val_events.size:  # Row-count guard.
        # Return INCONCLUSIVE with both row counts.
        return _inconclusive(f"row count mismatch: reference {ref_events.size}, validation {val_events.size}")  # Row-count reason.
    # Sort both sides by event sequence for alignment.
    ref_order = np.argsort(ref_events, kind="stable")  # Reference sort order.
    # Sort validation rows by event sequence for alignment.
    val_order = np.argsort(val_events, kind="stable")  # Validation sort order.
    # Read reference events in sorted order.
    ref_sorted_events = ref_events[ref_order]  # Sorted reference events.
    # Read validation events in sorted order.
    val_sorted_events = val_events[val_order]  # Sorted validation events.
    # Require the sorted event sequences to match.
    if not np.array_equal(ref_sorted_events, val_sorted_events):  # Event-alignment guard.
        # Return INCONCLUSIVE when event sequences differ.
        return _inconclusive("event_sequence mismatch after sorting")  # Event-mismatch reason.
    # Read reference labels in sorted order.
    ref_sorted_labels = ref_labels[ref_order]  # Sorted reference labels.
    # Read validation labels in sorted order.
    val_sorted_labels = val_labels[val_order]  # Sorted validation labels.
    # Require unchanged labels to match after event alignment.
    if not np.array_equal(ref_sorted_labels, val_sorted_labels):  # Label-alignment guard.
        # Return INCONCLUSIVE when labels differ.
        return _inconclusive("label mismatch after sorting")  # Label-mismatch reason.
    # Convert the reference PR-AUC and recorded value for the descriptive cross-check.
    try:  # Cross-check-conversion boundary.
        # Read the reference metric.
        pr_auc = float(ref["pr_auc"])  # Reference PR-AUC.
        # Read the caller-supplied recorded value.
        recorded = float(recorded_pr)  # Recorded cross-check value.
    # Treat malformed values as an undefined cross-check.
    except (TypeError, ValueError) as exc:  # Cross-check-conversion failure.
        # Return INCONCLUSIVE with the conversion failure.
        return _inconclusive(f"reference pr_auc or recorded value is not numeric: {type(exc).__name__}: {exc}")  # Cross-check reason.
    # Require finite metrics before reporting the descriptive cross-check.
    if not math.isfinite(pr_auc) or not math.isfinite(recorded):  # Non-finite guard.
        # Return INCONCLUSIVE when the cross-check cannot be computed.
        return _inconclusive("reference pr_auc or recorded value is non-finite")  # Non-finite reason.
    # Compute the descriptive absolute cross-check without changing any status rule.
    cross_check = abs(pr_auc - recorded)  # Section 4 descriptive cross-check.
    # Return alignment success with the cross-check and row summary.
    return {"status": "PASS", "reason": None, "cross_check": cross_check, "pr_auc": pr_auc, "rows": int(ref_events.size), "positives": int(ref_sorted_labels.sum())}  # Alignment result.


# Run the required Model A control, no-time, and time-only diagnostic fits.
def audit3_model_a(build_estimator, X_train, y_train, X_val, y_val, reference_pr, time_cols=DEFAULT_TIME_COLS):  # Return required Audit 3 metrics and statuses.
    # Read the training feature names from the supplied frame.
    train_columns = list(getattr(X_train, "columns", []))  # Training feature order.
    # Read the validation feature names from the supplied frame.
    val_columns = list(getattr(X_val, "columns", []))  # Validation feature names.
    # Normalise the requested time columns to a list.
    time_list = list(time_cols)  # Requested time features.
    # Find every requested time column absent from either window.
    missing = [name for name in time_list if name not in train_columns or name not in val_columns]  # Missing time columns.
    # Read unchanged training labels without mutating the caller's array.
    y_train_array = np.asarray(y_train, dtype=int)  # Training labels.
    # Read unchanged validation labels without mutating the caller's array.
    y_val_array = np.asarray(y_val, dtype=int)  # Validation labels.
    # Count validation rows for the time-only rate rule.
    val_rows = int(y_val_array.size)  # Validation row count.
    # Count validation positives for the time-only rate rule.
    val_positives = int(y_val_array.sum())  # Validation positive count.
    # Convert the reference PR-AUC safely for status rules and reporting.
    reference_value = _safe_float(reference_pr)  # Reference PR-AUC.
    # Return INCONCLUSIVE before any fit when a time column is missing.
    if missing:  # Missing-time-column branch.
        # Build the explicit missing-column reason.
        reason = "missing time column(s): " + ", ".join(missing)  # Missing-column reason.
        # Return the required result shape without attempting any fit.
        return {"status": INCONCLUSIVE, "reason": reason, "reasons": [reason], "reference_pr_auc": reference_value, "control_pr_auc": float("nan"), "no_time_pr_auc": float("nan"), "time_only_pr_auc": float("nan"), "relative_drop": float("nan"), "control_gap": float("nan"), "no_time_status": INCONCLUSIVE, "time_only_status": INCONCLUSIVE, "val_rows": val_rows, "val_positives": val_positives, "fits": {}}  # Missing-column result.
    # Keep every training feature for the full control model.
    control_columns = train_columns  # Section 11.2 full-feature control.
    # Remove the requested time columns for the no-time model.
    no_time_columns = [name for name in train_columns if name not in time_list]  # Section 4 no-time features.
    # Keep only the requested time columns for the time-only model.
    time_only_columns = time_list  # Section 4 time-only features.
    # Fit the full control model in isolation.
    control_result = run_isolated(_fit_columns_pr, build_estimator, X_train, y_train_array, X_val, y_val_array, control_columns)  # Section 11.2 control fit.
    # Fit the no-time model in isolation.
    no_time_result = run_isolated(_fit_columns_pr, build_estimator, X_train, y_train_array, X_val, y_val_array, no_time_columns)  # Section 4 no-time fit.
    # Fit the time-only model in isolation.
    time_only_result = run_isolated(_fit_columns_pr, build_estimator, X_train, y_train_array, X_val, y_val_array, time_only_columns)  # Section 4 time-only fit.
    # Read the control PR-AUC or NaN on failure.
    control_pr = _result_pr_auc(control_result)  # Control PR-AUC.
    # Read the no-time PR-AUC or NaN on failure.
    no_time_pr = _result_pr_auc(no_time_result)  # No-time PR-AUC.
    # Read the time-only PR-AUC or NaN on failure.
    time_only_pr = _result_pr_auc(time_only_result)  # Time-only PR-AUC.
    # Apply the section 4 and 11.2 no-time rule.
    no_time_check = no_time_status(reference_value, no_time_pr, control_pr)  # No-time status.
    # Apply the section 4 time-only rule against the validation fraud rate.
    time_only_check = time_only_status(time_only_pr, val_positives, val_rows)  # Time-only status.
    # Aggregate the two required checks exactly as section 4 requires.
    overall = aggregate_status([no_time_check, time_only_check])  # Required Audit 3 status.
    # Compute the raw relative drop for reporting.
    relative_drop = _relative_drop(reference_value, no_time_pr)  # Raw relative drop.
    # Compute the raw control gap for reporting.
    control_gap = _control_gap(reference_value, control_pr)  # Raw control gap.
    # Collect every isolated execution failure reason.
    reasons = [reason for reason in (_failure_reason("control", control_result), _failure_reason("no_time", no_time_result), _failure_reason("time_only", time_only_result)) if reason]  # Isolated failure reasons.
    # Add a reporting reason when the no-time rule is INCONCLUSIVE without an execution failure.
    if no_time_check == INCONCLUSIVE and not any(reason.startswith("control:") or reason.startswith("no_time:") for reason in reasons):  # Inconclusive no-time branch.
        # State the rule that blocked PASS/FAIL.
        reasons.append("no_time check is INCONCLUSIVE under section 4/11.2")  # No-time inconclusive reason.
    # Add a reporting reason when the time-only rule is INCONCLUSIVE without an execution failure.
    if time_only_check == INCONCLUSIVE and not any(reason.startswith("time_only:") for reason in reasons):  # Inconclusive time-only branch.
        # State the rule that blocked PASS/FAIL.
        reasons.append("time_only check is INCONCLUSIVE under section 4")  # Time-only inconclusive reason.
    # Add a reporting reason when the no-time check fails.
    if no_time_check == "FAIL":  # No-time failure branch.
        # Cite the frozen relative-drop limit.
        reasons.append("no_time relative drop exceeds 0.20")  # No-time failure reason.
    # Add a reporting reason when the time-only check fails.
    if time_only_check == "FAIL":  # Time-only failure branch.
        # Cite the frozen rate limit.
        reasons.append("time_only PR-AUC exceeds 2x validation fraud rate")  # Time-only failure reason.
    # Return every required metric, raw value, status, and reason.
    return {"status": overall, "reason": "; ".join(reasons) if reasons else None, "reasons": reasons, "reference_pr_auc": reference_value, "control_pr_auc": control_pr, "no_time_pr_auc": no_time_pr, "time_only_pr_auc": time_only_pr, "relative_drop": relative_drop, "control_gap": control_gap, "no_time_status": no_time_check, "time_only_status": time_only_check, "val_rows": val_rows, "val_positives": val_positives, "fits": {"control": control_result, "no_time": no_time_result, "time_only": time_only_result}}  # Required Model A result.


# Run the exploratory Model B OOF mirror without shuffling and without changing required status.
def audit3_model_b_exploratory(build_estimator, X, y, reference_pr, time_cols=DEFAULT_TIME_COLS):  # Return exploratory OOF metrics and statuses.
    # Read the feature names from the supplied frame.
    columns = list(getattr(X, "columns", []))  # Feature order.
    # Normalise the requested time columns to a list.
    time_list = list(time_cols)  # Requested time features.
    # Find every requested time column absent from the frame.
    missing = [name for name in time_list if name not in columns]  # Missing time columns.
    # Read unchanged labels without mutating the caller's array.
    y_array = np.asarray(y, dtype=int)  # Training-window labels.
    # Count rows for the reporting shape.
    row_count = int(y_array.size)  # Training-window row count.
    # Count positives for the reporting shape.
    positive_count = int(y_array.sum())  # Training-window positive count.
    # Convert the reference PR-AUC safely for status rules and reporting.
    reference_value = _safe_float(reference_pr)  # Exploratory reference PR-AUC.
    # Return INCONCLUSIVE before any OOF fit when a time column is missing.
    if missing:  # Missing-time-column branch.
        # Build the explicit missing-column reason.
        reason = "missing time column(s): " + ", ".join(missing)  # Missing-column reason.
        # Return the exploratory result shape without attempting any fold fit.
        return {"status": INCONCLUSIVE, "exploratory": True, "reason": reason, "reasons": [reason], "reference_pr_auc": reference_value, "no_time_pr_auc": float("nan"), "time_only_pr_auc": float("nan"), "relative_drop": float("nan"), "no_time_status": INCONCLUSIVE, "time_only_status": INCONCLUSIVE, "scored_rows": 0, "positives": 0, "rate": float("nan"), "limit": float("nan"), "folds": 0, "fits": {}}  # Missing-column exploratory result.
    # Remove the requested time columns for the no-time OOF model.
    no_time_columns = [name for name in columns if name not in time_list]  # Section 4 no-time features.
    # Keep only the requested time columns for the time-only OOF model.
    time_only_columns = time_list  # Section 4 time-only features.
    # Run the no-time OOF check in isolation without shuffling labels or rows.
    no_time_result = run_isolated(_oof_columns_pr, build_estimator, X, y_array, no_time_columns)  # Exploratory no-time OOF check.
    # Run the time-only OOF check in isolation without shuffling labels or rows.
    time_only_result = run_isolated(_oof_columns_pr, build_estimator, X, y_array, time_only_columns)  # Exploratory time-only OOF check.
    # Read the no-time OOF PR-AUC or NaN on failure.
    no_time_pr = _result_pr_auc(no_time_result)  # No-time OOF PR-AUC.
    # Read the time-only OOF PR-AUC or NaN on failure.
    time_only_pr = _result_pr_auc(time_only_result)  # Time-only OOF PR-AUC.
    # Read the OOF scored-row count from the time-only result when available.
    time_rows = int(time_only_result.get("rows", 0)) if isinstance(time_only_result, dict) and "rows" in time_only_result else row_count  # Time-only scored rows.
    # Read the OOF positives from the time-only result when available.
    time_positives = int(time_only_result.get("positives", 0)) if isinstance(time_only_result, dict) and "positives" in time_only_result else positive_count  # Time-only scored positives.
    # Apply the same section 4 relative-drop rule to the exploratory no-time result.
    no_time_check = no_time_status(reference_value, no_time_pr, reference_value)  # Exploratory no-time status without a separate 11.2 control fit.
    # Apply the same section 4 2x rate rule to the exploratory time-only result.
    time_only_check = time_only_status(time_only_pr, time_positives, time_rows)  # Exploratory time-only status.
    # Aggregate only the exploratory checks into their own status.
    overall = aggregate_status([no_time_check, time_only_check])  # Exploratory-only status.
    # Compute the raw exploratory relative drop for reporting.
    relative_drop = _relative_drop(reference_value, no_time_pr)  # Raw exploratory relative drop.
    # Compute the exploratory scored-row rate for reporting.
    rate = (time_positives / time_rows) if time_rows else float("nan")  # OOF scored-row rate.
    # Compute the exploratory time-only limit for reporting.
    limit = (TIME_ONLY_RATE_FACTOR * rate) if time_rows else float("nan")  # OOF time-only limit.
    # Read the frozen fold count from the time-only result when available.
    fold_count = int(time_only_result.get("folds", 0)) if isinstance(time_only_result, dict) and "folds" in time_only_result else 0  # OOF fold count.
    # Collect every isolated execution failure reason.
    reasons = [reason for reason in (_failure_reason("no_time", no_time_result), _failure_reason("time_only", time_only_result)) if reason]  # Exploratory failure reasons.
    # Add a reporting reason when the exploratory no-time rule is INCONCLUSIVE without an execution failure.
    if no_time_check == INCONCLUSIVE and not any(reason.startswith("no_time:") for reason in reasons):  # Inconclusive no-time branch.
        # State the rule that blocked PASS/FAIL.
        reasons.append("no_time check is INCONCLUSIVE under section 4")  # No-time inconclusive reason.
    # Add a reporting reason when the exploratory time-only rule is INCONCLUSIVE without an execution failure.
    if time_only_check == INCONCLUSIVE and not any(reason.startswith("time_only:") for reason in reasons):  # Inconclusive time-only branch.
        # State the rule that blocked PASS/FAIL.
        reasons.append("time_only check is INCONCLUSIVE under section 4")  # Time-only inconclusive reason.
    # Add a reporting reason when the exploratory no-time check fails.
    if no_time_check == "FAIL":  # No-time failure branch.
        # Cite the frozen relative-drop limit.
        reasons.append("no_time relative drop exceeds 0.20")  # No-time failure reason.
    # Add a reporting reason when the exploratory time-only check fails.
    if time_only_check == "FAIL":  # Time-only failure branch.
        # Cite the frozen rate limit.
        reasons.append("time_only PR-AUC exceeds 2x validation fraud rate")  # Time-only failure reason.
    # Return every exploratory metric, raw value, status, and reason.
    return {"status": overall, "exploratory": True, "reason": "; ".join(reasons) if reasons else None, "reasons": reasons, "reference_pr_auc": reference_value, "no_time_pr_auc": no_time_pr, "time_only_pr_auc": time_only_pr, "relative_drop": relative_drop, "no_time_status": no_time_check, "time_only_status": time_only_check, "scored_rows": time_rows, "positives": time_positives, "rate": rate, "limit": limit, "folds": fold_count, "fits": {"no_time": no_time_result, "time_only": time_only_result}}  # Exploratory Model B result.
