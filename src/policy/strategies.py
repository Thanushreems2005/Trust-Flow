# Purpose: Implement the frozen S1-S4 threshold policies, metrics, tiers, and window selection as pure array functions.
# Inputs: In-memory step, score, label, window-label, and flag arrays only; no file, model, score artefact, or randomness.
# Outputs: Boolean flags, per-row thresholds, scalar metrics, tier labels, and window masks for the P3-P5 policy rounds.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_strategies -v
# Used by: the P3 validation tuner, the single P4 test run, and the P5 results document.

# Use numpy for every array operation so the functions stay pure and deterministic.
import numpy as np

# Keep the frozen history minimum in one place so S2 and S3 cannot drift apart.
DEFAULT_MIN_HISTORY = 500

# Keep the frozen S3 positive minimum in one place.
DEFAULT_MIN_POSITIVES = 20

# Keep the frozen S3 candidate count in one place.
DEFAULT_N_CANDIDATES = 1000

# Keep the frozen block width in one place for S3 and block counts.
DEFAULT_BLOCK_SIZE = 24

# Keep the frozen HOLD share in one place so the tier rule is auditable.
HOLD_FRACTION = 0.25


# Read an array as int64 steps and require one value per row.
def _steps_array(steps):
    # Convert the input without copying when it is already int64.
    values = np.asarray(steps, dtype=np.int64)
    # Require a one-dimensional step vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("steps must be one-dimensional")
    # Return the validated steps.
    return values


# Read an array as float64 scores and require one value per row.
def _scores_array(scores):
    # Convert the input to float64 so quantiles and comparisons are stable.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("scores must be one-dimensional")
    # Return the validated scores.
    return values


# Read an array as int64 binary labels and require one value per row.
def _labels_array(labels):
    # Convert the input to int64 so arithmetic stays exact.
    values = np.asarray(labels, dtype=np.int64)
    # Require a one-dimensional label vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("labels must be one-dimensional")
    # Refuse labels outside the frozen binary contract.
    if not bool(np.isin(values, (0, 1)).all()):
        # Report the invalid values instead of guessing their meaning.
        raise ValueError("labels must be binary 0/1")
    # Return the validated labels.
    return values


# Require every aligned input to have the same number of rows.
def _require_aligned(*arrays):
    # Read the first length as the reference.
    expected = len(arrays[0])
    # Compare every other length with the reference.
    for array in arrays[1:]:
        # Refuse any misaligned pair before indexing.
        if len(array) != expected:
            # Report the mismatch with the observed lengths.
            raise ValueError(f"array lengths differ: {[len(item) for item in arrays]}")


# Flag scores at or above one fixed threshold, which is the S1 rule.
def static_flags(scores, threshold):
    # Read scores as float64.
    values = _scores_array(scores)
    # Apply the at-or-above comparison that the frozen test files use.
    return values >= float(threshold)


# Build the frozen S3 candidate set from quantiles of the past labelled scores.
def quantile_candidates(past_scores, n_candidates=DEFAULT_N_CANDIDATES):
    # Read the pool as float64 scores.
    values = _scores_array(past_scores)
    # Require a non-empty pool so a quantile is defined.
    if values.size == 0:
        # Refuse an empty candidate pool rather than returning an empty set.
        raise ValueError("quantile_candidates requires at least one past score")
    # Require the frozen candidate count.
    if int(n_candidates) <= 0:
        # Refuse a non-positive candidate count.
        raise ValueError("n_candidates must be positive")
    # Build evenly spaced quantile levels from zero to one inclusive.
    levels = np.linspace(0.0, 1.0, int(n_candidates))
    # Return the empirical quantiles in ascending order.
    return np.quantile(values, levels)


# Compute causal S2 thresholds from past scores inside the trailing window.
def alert_budget_thresholds(
    steps,
    scores,
    budget,
    w,
    frozen_threshold,
    min_history=DEFAULT_MIN_HISTORY,
):
    # Read the step vector as int64.
    step_values = _steps_array(steps)
    # Read the score vector as float64.
    score_values = _scores_array(scores)
    # Require the steps and scores to align one-to-one.
    _require_aligned(step_values, score_values)
    # Require a budget in the open-closed interval (0, 1].
    if not 0.0 < float(budget) <= 1.0:
        # Refuse an impossible alert share.
        raise ValueError("budget must be in (0, 1]")
    # Require a positive trailing window.
    if int(w) <= 0:
        # Refuse a window that cannot hold past rows.
        raise ValueError("w must be positive")
    # Require a non-negative history minimum.
    if int(min_history) < 0:
        # Refuse a negative row minimum.
        raise ValueError("min_history must be non-negative")
    # Allocate one threshold per row.
    thresholds = np.empty(step_values.size, dtype=np.float64)
    # Walk each observed step so every row in the same step shares one causal threshold.
    for step in np.unique(step_values):
        # Select rows strictly earlier than this step and inside the trailing window.
        past = (step_values < step) & (step_values > step - int(w))
        # Select the rows that will receive this step's threshold.
        current = step_values == step
        # Use the frozen threshold while the past pool is below the frozen minimum.
        if int(past.sum()) < int(min_history):
            # Assign the frozen threshold to every row in this step.
            thresholds[current] = float(frozen_threshold)
            # Continue to the next step.
            continue
        # Read the past scores used by the quantile.
        pool = score_values[past]
        # Use the higher quantile so the alert share does not exceed the budget.
        thresholds[current] = float(np.quantile(pool, 1.0 - float(budget), method="higher"))
    # Return the per-row causal thresholds.
    return thresholds


# Compute precision at one threshold, returning NaN when nothing is flagged.
def precision_at_threshold(labels, scores, threshold):
    # Read labels as int64.
    label_values = _labels_array(labels)
    # Read scores as float64.
    score_values = _scores_array(scores)
    # Require the labels and scores to align one-to-one.
    _require_aligned(label_values, score_values)
    # Flag rows at or above the threshold.
    flagged = score_values >= float(threshold)
    # Count the flagged rows.
    flagged_count = int(flagged.sum())
    # Return NaN for the zero-alert case defined by the frozen spec.
    if flagged_count == 0:
        # Signal an undefined precision rather than a misleading zero.
        return float("nan")
    # Return TP / (TP + FP) over the flagged rows.
    return float(label_values[flagged].mean())


# Convert a precision into the primary gap, counting a NaN precision as zero.
def primary_gap(precision, target_precision):
    # Read the reported precision as a float.
    value = float(precision)
    # Substitute zero for the frozen zero-alert NaN rule.
    if not np.isfinite(value):
        # Use zero precision so the gap equals the target distance.
        value = 0.0
    # Return the absolute distance from the frozen target.
    return abs(value - float(target_precision))


# Count 24-step blocks that contain no alert.
def count_zero_alert_blocks(steps, alerts, block_size=DEFAULT_BLOCK_SIZE):
    # Read the step vector as int64.
    step_values = _steps_array(steps)
    # Read the alert vector as booleans.
    alert_values = np.asarray(alerts, dtype=bool)
    # Require the steps and alerts to align one-to-one.
    _require_aligned(step_values, alert_values)
    # Return zero when there is no block to inspect.
    if step_values.size == 0:
        # Avoid an empty reduction.
        return 0
    # Require a positive block width.
    if int(block_size) <= 0:
        # Refuse a block width that cannot group rows.
        raise ValueError("block_size must be positive")
    # Assign block ids from the first observed step.
    block_ids = (step_values - int(step_values.min())) // int(block_size)
    # Walk every observed block and count the ones with no alert.
    zero_blocks = 0
    # Check each block independently.
    for block_id in np.unique(block_ids):
        # Select the block rows.
        in_block = block_ids == block_id
        # Count the block when no row was flagged.
        if not bool(alert_values[in_block].any()):
            # Add one zero-alert block.
            zero_blocks += 1
    # Return the count.
    return int(zero_blocks)


# Pick the oracle threshold with the precision closest to target and a recall tie-break.
def oracle_threshold(scores, labels, target_precision):
    # Read scores as float64.
    score_values = _scores_array(scores)
    # Read labels as int64.
    label_values = _labels_array(labels)
    # Require the scores and labels to align one-to-one.
    _require_aligned(score_values, label_values)
    # Require at least one score so a threshold exists.
    if score_values.size == 0:
        # Refuse an empty oracle window.
        raise ValueError("oracle_threshold requires at least one row")
    # Require at least one positive so recall is defined.
    if int(label_values.sum()) == 0:
        # Refuse an oracle window with no positive.
        raise ValueError("oracle_threshold requires at least one positive label")
    # Use every distinct observed score as an oracle candidate.
    candidates = np.unique(score_values)
    # Track the best distance, recall, and threshold seen so far.
    best_distance = float("inf")
    # Track the best recall for the current distance.
    best_recall = -1.0
    # Track the chosen threshold.
    best_threshold = float(candidates[0])
    # Walk candidates from low to high so equal distance and recall keep the lower threshold.
    for candidate in candidates:
        # Flag rows at or above the candidate.
        flagged = score_values >= candidate
        # Count the flagged rows.
        flagged_count = int(flagged.sum())
        # Skip a candidate that flags nothing.
        if flagged_count == 0:
            # Continue to the next candidate.
            continue
        # Count the true positives.
        true_positives = int(label_values[flagged].sum())
        # Compute precision at this candidate.
        precision = true_positives / flagged_count
        # Compute recall at this candidate.
        recall = true_positives / int(label_values.sum())
        # Compute the distance from the target precision.
        distance = abs(precision - float(target_precision))
        # Prefer a smaller distance, then a higher recall.
        if distance < best_distance or (distance == best_distance and recall > best_recall):
            # Store the improved distance.
            best_distance = distance
            # Store the improved recall.
            best_recall = recall
            # Store the chosen threshold.
            best_threshold = float(candidate)
    # Return the oracle threshold.
    return best_threshold


# Choose one threshold from candidates by target precision with a max-F1 fallback.
def _select_threshold(labels, scores, candidates, target_precision):
    # Read labels as int64.
    label_values = _labels_array(labels)
    # Read scores as float64.
    score_values = _scores_array(scores)
    # Require the labels and scores to align one-to-one.
    _require_aligned(label_values, score_values)
    # Require at least one candidate.
    if len(candidates) == 0:
        # Refuse an empty candidate set.
        raise ValueError("at least one threshold candidate is required")
    # Count the pool positives once.
    positives = int(label_values.sum())
    # Track the best eligible candidate by recall.
    best_eligible = None
    # Track the best fallback candidate by F1.
    best_fallback = None
    # Walk every candidate in ascending order.
    for candidate in candidates:
        # Flag rows at or above the candidate.
        flagged = score_values >= float(candidate)
        # Count the flagged rows.
        flagged_count = int(flagged.sum())
        # Skip a candidate that flags nothing.
        if flagged_count == 0:
            # Continue to the next candidate.
            continue
        # Count the true positives.
        true_positives = int(label_values[flagged].sum())
        # Compute precision at this candidate.
        precision = true_positives / flagged_count
        # Compute recall, using zero when the pool has no positive.
        recall = true_positives / positives if positives else 0.0
        # Track the best candidate that reaches the target precision.
        if precision >= float(target_precision):
            # Prefer higher recall and keep the first candidate on a tie.
            if best_eligible is None or recall > best_eligible[1]:
                # Store the candidate and its recall.
                best_eligible = (float(candidate), recall)
        # Compute F1 for the fallback rule.
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        # Track the best fallback candidate.
        if best_fallback is None or f1 > best_fallback[1]:
            # Store the candidate and its F1.
            best_fallback = (float(candidate), f1)
    # Return the best eligible threshold when one exists.
    if best_eligible is not None:
        # Return the threshold with maximum recall at the target.
        return float(best_eligible[0])
    # Return the max-F1 fallback threshold when no candidate reaches the target.
    if best_fallback is not None:
        # Return the fallback threshold.
        return float(best_fallback[0])
    # Fall back to the highest candidate when nothing could be evaluated.
    return float(np.max(candidates))


# Compute S3 thresholds from labels that have arrived by each 24-step block start.
def delayed_recalibration_thresholds(
    steps,
    labels,
    scores,
    delay,
    target_precision,
    frozen_threshold,
    min_history=DEFAULT_MIN_HISTORY,
    min_positives=DEFAULT_MIN_POSITIVES,
    n_candidates=DEFAULT_N_CANDIDATES,
    block_size=DEFAULT_BLOCK_SIZE,
):
    # Read the step vector as int64.
    step_values = _steps_array(steps)
    # Read the label vector as int64.
    label_values = _labels_array(labels)
    # Read the score vector as float64.
    score_values = _scores_array(scores)
    # Require all three vectors to align one-to-one.
    _require_aligned(step_values, label_values, score_values)
    # Require a non-negative label delay.
    if int(delay) < 0:
        # Refuse a negative delay because it would leak future labels.
        raise ValueError("delay must be non-negative")
    # Require a positive block width.
    if int(block_size) <= 0:
        # Refuse a block width that cannot group rows.
        raise ValueError("block_size must be positive")
    # Require the frozen history minimum.
    if int(min_history) < 0 or int(min_positives) < 0:
        # Refuse negative minimums.
        raise ValueError("history minimums must be non-negative")
    # Allocate one threshold per row.
    thresholds = np.empty(step_values.size, dtype=np.float64)
    # Use the first observed step as the block origin, matching the frozen block rule.
    first_step = int(step_values.min())
    # Walk each 24-step block in ascending order.
    for block_start in np.arange(first_step, int(step_values.max()) + 1, int(block_size)):
        # Select the rows that belong to this block.
        in_block = ((step_values - first_step) // int(block_size)) == (
            (block_start - first_step) // int(block_size)
        )
        # Select labels that have arrived by the block start under the delay.
        arrived = step_values <= int(block_start) - int(delay)
        # Count the arrived labelled rows.
        pool_rows = int(arrived.sum())
        # Count the arrived positives.
        pool_positives = int(label_values[arrived].sum()) if pool_rows else 0
        # Use the frozen threshold below either frozen minimum.
        if pool_rows < int(min_history) or pool_positives < int(min_positives):
            # Assign the frozen threshold to the whole block.
            thresholds[in_block] = float(frozen_threshold)
            # Continue to the next block.
            continue
        # Build the frozen candidate set from the arrived labelled scores.
        candidates = quantile_candidates(
            score_values[arrived], n_candidates=int(n_candidates)
        )
        # Select one threshold for the whole block.
        thresholds[in_block] = _select_threshold(
            label_values[arrived],
            score_values[arrived],
            candidates,
            float(target_precision),
        )
    # Return the per-row block-held thresholds.
    return thresholds


# Assign HOLD, VERIFY, and ALLOW tiers from scores and policy alerts.
def assign_tiers(scores, alerts):
    # Read scores as float64.
    score_values = _scores_array(scores)
    # Read alerts as booleans.
    alert_values = np.asarray(alerts, dtype=bool)
    # Require the scores and alerts to align one-to-one.
    _require_aligned(score_values, alert_values)
    # Default every row to ALLOW so unflagged rows always appear in the output.
    tiers = np.full(score_values.size, "ALLOW", dtype=object)
    # Read the alert row indices.
    alert_rows = np.flatnonzero(alert_values)
    # Stop when there is no alert to split.
    if alert_rows.size == 0:
        # Return the all-ALLOW assignment.
        return tiers
    # Rank alerts by descending score, keeping original row order on ties.
    order = np.argsort(-score_values[alert_rows], kind="stable")
    # Read the ranked alert rows.
    ranked = alert_rows[order]
    # Round the top quarter up so a small alert set still yields one HOLD.
    hold_count = int(np.ceil(HOLD_FRACTION * alert_rows.size))
    # Assign HOLD to the top-ranked alerts.
    tiers[ranked[:hold_count]] = "HOLD"
    # Assign VERIFY to every other alert.
    tiers[ranked[hold_count:]] = "VERIFY"
    # Return the tier labels.
    return tiers


# Select rows by their stored window label, never by step alone.
def rows_in_window(window_labels, window_name):
    # Read the stored window labels as text.
    labels = np.asarray(window_labels, dtype=str)
    # Require a one-dimensional label vector.
    if labels.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("window_labels must be one-dimensional")
    # Return the exact window-label mask.
    return labels == str(window_name)
