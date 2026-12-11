# Purpose: Hold the F7 block-bootstrap, metric-at-threshold, and finite-ranking helpers.
# Inputs: In-memory labels, saved scores, frozen thresholds, and block ids; no model fitting happens here.
# Outputs: Block metadata, whole-block resample index streams, metric dictionaries, and percentile intervals.
# How to run: Imported by the F7 audit scripts and tests/test_f7_helpers.py.
# Used by: the F7 read-only confidence-interval and logistic-shuffle stages.
import numpy as np  # Use arrays, percentiles, and seeded resampling.
from sklearn.metrics import roc_auc_score  # Use ROC-AUC for finite validation controls.
METRIC_NAMES = ("pr_auc", "roc_auc", "precision", "recall")  # Freeze the four required bootstrap metrics.
def assign_blocks(steps, test_window_start, block_size):  # Assign whole-block ids from the frozen test window start.
    values = np.asarray(steps, dtype=np.int64)  # Read step values as compact integers.
    if block_size <= 0:  # Reject a non-positive block width.
        raise ValueError(f"block_size must be positive, got {block_size}")  # Report the invalid width.
    relative = values - int(test_window_start)  # Shift steps so the test start becomes zero.
    if bool(np.any(relative < 0)):  # Reject rows before the frozen test window.
        raise ValueError("steps contain values before the test window start")  # Report the invalid step.
    return (relative // int(block_size)).astype(np.int64)  # Return zero-based block ids.
def block_summary(block_ids, block_size, test_window_start, steps):  # Summarise block counts and the last partial block.
    ids = np.asarray(block_ids, dtype=np.int64)  # Read block ids as compact integers.
    values = np.asarray(steps, dtype=np.int64)  # Read steps for the step range.
    counts = np.bincount(ids) if ids.size else np.array([], dtype=np.int64)  # Count rows per block.
    blocks = int(counts.size)  # Read the number of blocks.
    last_rows = int(counts[-1]) if blocks else 0  # Read the last block row count.
    last_mask = ids == (blocks - 1) if blocks else np.zeros(ids.size, dtype=bool)  # Select rows in the last block.
    last_steps = values[last_mask]  # Read the steps in the last block.
    last_step_min = int(last_steps.min()) if last_steps.size else None  # Read the last block's first step.
    last_step_max = int(last_steps.max()) if last_steps.size else None  # Read the last block's last step.
    last_step_width = int(last_step_max - last_step_min + 1) if last_steps.size else 0  # Count the last block's step width.
    last_partial_steps = last_step_width if last_step_width < int(block_size) else 0  # Record a genuinely partial step tail only.
    last_partial_rows = last_rows if last_partial_steps else 0  # Record the rows in a partial tail only.
    return {  # Return the block metadata used by the report.
        "blocks": blocks,  # Store the block count.
        "block_size": int(block_size),  # Store the block width.
        "start_step": int(test_window_start),  # Store the frozen test start.
        "step_min": int(values.min()) if values.size else None,  # Store the observed first step.
        "step_max": int(values.max()) if values.size else None,  # Store the observed last step.
        "last_block_rows": last_rows,  # Store the last block row count.
        "last_block_step_min": last_step_min,  # Store the last block's first step.
        "last_block_step_max": last_step_max,  # Store the last block's last step.
        "last_block_step_width": last_step_width,  # Store the last block's step width.
        "last_partial_block_size": last_partial_steps,  # Store the partial tail width in steps, or zero when full.
        "last_partial_block_rows": last_partial_rows,  # Store the partial tail rows, or zero when full.
        "block_row_counts": [int(value) for value in counts],  # Store every block row count.
    }  # Finish the metadata dictionary.
def block_bootstrap_indices(block_ids, n_resamples, seed):  # Yield whole-block bootstrap row-index arrays.
    ids = np.asarray(block_ids, dtype=np.int64)  # Read block ids as compact integers.
    if n_resamples < 0:  # Reject a negative resample count.
        raise ValueError(f"n_resamples must be non-negative, got {n_resamples}")  # Report the invalid count.
    unique_blocks = np.unique(ids)  # Read the block ids in sorted order.
    row_groups = [np.flatnonzero(ids == block) for block in unique_blocks]  # Precompute each block's row indices.
    rng = np.random.default_rng(seed)  # Seed the resampler deterministically.
    block_count = len(row_groups)  # Read the number of whole blocks.
    if block_count == 0:  # Handle an empty input without asking numpy for an empty range.
        for _ in range(n_resamples):  # Yield the requested number of empty samples.
            yield np.empty(0, dtype=np.int64)  # Yield one empty index array.
        return  # Stop after the empty samples.
    for _ in range(n_resamples):  # Draw the requested number of bootstrap samples.
        selected = rng.integers(0, block_count, size=block_count)  # Sample whole blocks with replacement.
        yield np.concatenate([row_groups[int(index)] for index in selected])  # Concatenate every selected whole block.
def score_groups(scores):  # Group tied scores once so bootstrap resamples do not re-sort every time.
    values = np.asarray(scores, dtype=float)  # Read scores as floats.
    unique_scores, group_ids = np.unique(values, return_inverse=True)  # Return ascending unique scores and per-row group ids.
    return unique_scores.astype(float), group_ids.astype(np.int64)  # Return stable float scores and integer group ids.
def metric_at_threshold(labels, scores, threshold, group_scores=None, group_ids=None):  # Compute ranking and threshold metrics with explicit undefined cases.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    s = np.asarray(scores, dtype=float)  # Read scores as floats.
    if y.size != s.size:  # Reject misaligned arrays.
        raise ValueError("labels and scores must have the same length")  # Report the shape mismatch.
    if group_scores is None or group_ids is None:  # Build score groups only when the caller did not precompute them.
        group_scores, group_ids = score_groups(s)  # Group tied scores for an exact one-pass metric calculation.
    group_scores = np.asarray(group_scores, dtype=float)  # Read the ascending unique scores.
    group_ids = np.asarray(group_ids, dtype=np.int64)  # Read the per-row group ids.
    if group_ids.size != y.size:  # Require one group id per row.
        raise ValueError("group_ids must match the label and score length")  # Report the shape mismatch.
    group_count = int(group_scores.size)  # Read the number of score groups.
    counts = np.bincount(group_ids, minlength=group_count).astype(float)  # Count resampled rows per score group.
    positive_counts = np.bincount(group_ids, weights=y, minlength=group_count).astype(float)  # Count resampled positives per score group.
    rows = int(round(counts.sum()))  # Count all resampled rows.
    positives = int(round(positive_counts.sum()))  # Count all resampled positives.
    first_predicted = int(np.searchsorted(group_scores, float(threshold), side="left"))  # Find the first group at or above the threshold.
    predicted_positives = int(round(counts[first_predicted:].sum()))  # Count predicted positives.
    tp = int(round(positive_counts[first_predicted:].sum()))  # Count true positives.
    fp = predicted_positives - tp  # Count false positives.
    fn = positives - tp  # Count false negatives.
    tn = rows - positives - fp  # Count true negatives.
    has_both_classes = positives > 0 and rows - positives > 0  # Require both classes for ranking metrics.
    if has_both_classes:  # Compute PR-AUC and ROC-AUC exactly from score-group counts.
        descending_counts = counts[::-1]  # Walk score groups from highest to lowest.
        descending_positives = positive_counts[::-1]  # Walk positive counts in the same order.
        cumulative_predicted = np.cumsum(descending_counts)  # Accumulate predicted rows at each threshold.
        cumulative_tp = np.cumsum(descending_positives)  # Accumulate true positives at each threshold.
        curve_precision = np.divide(cumulative_tp, cumulative_predicted, out=np.zeros_like(cumulative_tp), where=cumulative_predicted > 0)  # Compute precision at every unique threshold.
        pr_auc = float(np.sum((descending_positives / positives) * curve_precision))  # Integrate precision over recall changes.
        descending_negatives = descending_counts - descending_positives  # Count negatives in each descending group.
        total_negatives = rows - positives  # Count all resampled negatives.
        negatives_above = np.cumsum(descending_negatives)  # Count negatives in the current and higher groups.
        negatives_below = total_negatives - negatives_above  # Count negatives in strictly lower groups.
        roc_numerator = np.sum(descending_positives * (negatives_below + 0.5 * descending_negatives))  # Add tied-rank positive-negative pairs.
        roc_auc = float(roc_numerator / (positives * total_negatives))  # Normalise by all positive-negative pairs.
    else:  # Leave ranking metrics undefined for a one-class resample.
        pr_auc = float("nan")  # Signal an undefined PR-AUC.
        roc_auc = float("nan")  # Signal an undefined ROC-AUC.
    precision = float(tp / predicted_positives) if predicted_positives > 0 else float("nan")  # Define precision only with predicted positives.
    recall = float(tp / positives) if positives > 0 else float("nan")  # Define recall only with actual positives.
    return {  # Return every required metric and the confusion counts.
        "pr_auc": pr_auc,  # Store PR-AUC.
        "roc_auc": roc_auc,  # Store ROC-AUC.
        "precision": precision,  # Store precision at the frozen threshold.
        "recall": recall,  # Store recall at the frozen threshold.
        "tp": tp,  # Store true positives.
        "fp": fp,  # Store false positives.
        "fn": fn,  # Store false negatives.
        "tn": tn,  # Store true negatives.
        "positives": positives,  # Store actual positives.
        "predicted_positives": predicted_positives,  # Store predicted positives.
    }  # Finish the metric dictionary.
def percentile_interval(values):  # Compute the 2.5% and 97.5% percentile interval.
    if not values:  # Return NaNs when no defined resample exists.
        return [float("nan"), float("nan")]  # Signal an undefined interval.
    low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])  # Compute the two percentiles.
    return [float(low), float(high)]  # Return plain floats for JSON.
def bootstrap_metric_ci(labels, scores, threshold, block_ids, n_resamples, seed):  # Compute point metrics and whole-block percentile intervals.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    s = np.asarray(scores, dtype=float)  # Read scores as floats.
    ids = np.asarray(block_ids, dtype=np.int64)  # Read block ids as integers.
    group_scores, group_ids = score_groups(s)  # Group tied scores once for every resample.
    point = metric_at_threshold(y, s, threshold, group_scores, group_ids)  # Compute the full-test point estimate.
    values = {name: [] for name in METRIC_NAMES}  # Prepare per-metric defined resample values.
    for index in block_bootstrap_indices(ids, n_resamples, seed):  # Walk every whole-block resample.
        metrics = metric_at_threshold(y[index], s[index], threshold, group_scores, group_ids[index])  # Compute the resample metrics without re-grouping.
        for name in METRIC_NAMES:  # Walk the four required metrics.
            value = metrics[name]  # Read this resample's metric.
            if np.isfinite(value):  # Keep only defined metric values.
                values[name].append(float(value))  # Store the defined value.
    intervals = {name: percentile_interval(values[name]) for name in METRIC_NAMES}  # Build every percentile interval.
    defined = {name: len(values[name]) for name in METRIC_NAMES}  # Count defined resamples per metric.
    return {  # Return the full bootstrap payload.
        "n_resamples": int(n_resamples),  # Store the requested resample count.
        "point": point,  # Store the full-test point estimate.
        "ci": intervals,  # Store the percentile intervals.
        "resamples_defined": defined,  # Store defined counts per metric.
    }  # Finish the bootstrap payload.
def finite_roc_auc(labels, scores):  # Compute ROC-AUC after dropping rows without a finite score.
    y = np.asarray(labels, dtype=int)  # Read labels as integers.
    s = np.asarray(scores, dtype=float)  # Read scores as floats.
    keep = np.isfinite(s)  # Mark rows with a finite score.
    kept_labels = y[keep]  # Read matching labels.
    if kept_labels.size == 0 or int(kept_labels.sum()) in (0, kept_labels.size):  # Require both classes.
        return float("nan")  # Signal an undefined ROC-AUC.
    return float(roc_auc_score(kept_labels, s[keep]))  # Return the finite ROC-AUC.
