# Purpose: Run the frozen S1-S4 threshold policies on an evaluation window, with a safe validation-only dry-run mode and a guarded single real mode.
# Inputs: The frozen parameter config, validation score files, and (real mode only) saved evaluation score files; Model B reads only its dev-selection aggregates.
# Outputs: artifacts/policy_study/dry_run_results.json for dry runs and artifacts/policy_study/policy_test_results.json plus TEST_RUN_DONE for the single real run.
# How to run: .venv\Scripts\python.exe -m src.policy.step03_run_test --dry-run
# Used by: the P4a dry-run check and the later single P4 evaluation run described in docs/policy-study-spec.md.

# Parse the --dry-run switch without ever invoking real mode by accident.
import argparse

# Hash the frozen config and record the current git HEAD.
import hashlib

# Read the frozen parameter config and write JSON results.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Run git to record the exact commit used for the result.
import subprocess

# Build UTC timestamps for the result provenance.
from datetime import datetime, timezone

# Load score arrays and build block summaries.
import numpy as np

# Reuse the immutable policy rules and metrics from the P2 strategy module.
from src.policy.strategies import (
    # Assign HOLD, VERIFY, and ALLOW tiers from scores and flags.
    assign_tiers,
    # Build causal S2 thresholds from trailing past scores.
    alert_budget_thresholds,
    # Count evaluation blocks with no alert.
    count_zero_alert_blocks,
    # Build delayed-label S3 thresholds at 24-step block starts.
    delayed_recalibration_thresholds,
    # Choose the S4 oracle threshold closest to target precision.
    oracle_threshold,
    # Convert precision into the primary gap and count zero-alert NaN as zero.
    primary_gap,
)

# Resolve the repository root as two levels above src/policy/step03_run_test.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep all derived policy artifacts inside the gitignored policy-study folder.
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "policy_study"

# Read the frozen parameter config committed by P3.
CONFIG_PATH = REPO_ROOT / "configs" / "policy_frozen_params.json"

# Write the single real-run result here; its presence blocks another real run.
POLICY_TEST_RESULTS_PATH = ARTIFACT_DIR / "policy_test_results.json"

# Write this lock only after a successful real run; its presence blocks another real run.
LOCK_PATH = ARTIFACT_DIR / "TEST_RUN_DONE"

# Write dry-run results here; this file never blocks a real run.
DRY_RUN_RESULTS_PATH = ARTIFACT_DIR / "dry_run_results.json"

# Locate the frozen Model A score directory without opening any score file.
MODEL_A_SCORE_DIR = REPO_ROOT / "models" / "model_a"

# Locate the frozen IEEE-CIS primary score directory without opening any score file.
IEEE_PRIMARY_SCORE_DIR = REPO_ROOT / "models" / "ieee_cis" / "primary"

# Locate the frozen Model B score directory without opening any score file.
MODEL_B_SCORE_DIR = REPO_ROOT / "models" / "model_b"

# Locate the Model B dev-selection aggregates read only in real mode.
MODEL_B_DEV_SELECTION_PATH = MODEL_B_SCORE_DIR / "dev_selection.json"

# Fix the frozen S2 candidate window sizes.
W_GRID = (24, 48, 168)

# Fix the frozen S3 candidate label delays.
D_GRID = (24, 72)

# Fix the frozen S2/S3 history minimum.
DEFAULT_MIN_HISTORY = 500

# Fix the frozen S3 positive minimum.
DEFAULT_MIN_POSITIVES = 20

# Fix the frozen primary 24-step block width.
BLOCK_SIZE = 24

# Fix the frozen 12-step sensitivity block width.
SENSITIVITY_BLOCK_SIZE = 12

# Fix the frozen bootstrap resample count.
BOOTSTRAP_RESAMPLES = 2000

# Fix the frozen bootstrap seed.
BOOTSTRAP_SEED = 2026

# Fix the dry-run history share of validation steps.
DRY_RUN_HISTORY_FRACTION = 0.7

# Fix the policy names used as result keys.
POLICY_NAMES = ("S1", "S2", "S3", "S4")

# Fix the tier names used in every policy table.
TIER_NAMES = ("HOLD", "VERIFY", "ALLOW")

# Declare the exact top-level result keys.
RESULT_TOP_LEVEL_KEYS = frozenset(
    {
        "mode",
        "generated_utc",
        "config_sha256",
        "git_head",
        "bootstrap_resamples",
        "bootstrap_seed",
        "block_size",
        "sensitivity_block_size",
        "bootstrap_note",
        "datasets",
        "notes",
    }
)

# Declare the exact dataset/estimator entry keys.
DATASET_ENTRY_KEYS = frozenset(
    {
        "frozen_threshold",
        "budget",
        "target_precision",
        "chosen_w",
        "chosen_d",
        "policies",
        "sensitivity",
    }
)

# Declare the exact policy entry keys.
POLICY_ENTRY_KEYS = frozenset(
    {
        "label",
        "precision",
        "recall",
        "alert_rate",
        "alert_rate_deviation",
        "primary_gap",
        "zero_alert_blocks",
        "precision_spread",
        "defined_precision_blocks",
        "tiers",
        "bootstrap",
    }
)

# Declare the exact sensitivity entry keys, which omit bootstrap intervals.
SENSITIVITY_ENTRY_KEYS = frozenset(
    {
        "label",
        "precision",
        "recall",
        "alert_rate",
        "alert_rate_deviation",
        "primary_gap",
        "zero_alert_blocks",
        "precision_spread",
        "defined_precision_blocks",
        "tiers",
    }
)

# Declare the exact tier entry keys.
TIER_ENTRY_KEYS = frozenset({"count", "precision"})

# Declare the exact bootstrap interval keys.
INTERVAL_KEYS = frozenset({"lower", "upper", "defined"})

# Declare the exact bootstrap block-size keys.
BOOTSTRAP_BLOCK_KEYS = frozenset({"block_24", "block_12"})

# Declare the metric names that receive bootstrap intervals.
BOOTSTRAP_METRIC_KEYS = (
    "primary_gap",
    "alert_rate_deviation",
    "recall",
    "precision_spread",
)

# Map dataset and estimator names to their saved evaluation score paths without opening them.
TEST_SCORE_PATHS = {
    "model_a": {
        "xgboost": MODEL_A_SCORE_DIR / "final_xgboost_test_scores.npz",
        "logistic": MODEL_A_SCORE_DIR / "final_logistic_test_scores.npz",
    },
    "ieee_cis_primary": {
        "xgboost": IEEE_PRIMARY_SCORE_DIR / "test_scores_xgboost.npz",
        "logistic": IEEE_PRIMARY_SCORE_DIR / "test_scores_logistic.npz",
    },
    "model_b": {
        "xgboost": MODEL_B_SCORE_DIR / "final_xgboost_test_scores.npz",
        "logistic": MODEL_B_SCORE_DIR / "final_logistic_test_scores.npz",
    },
}


# Open one score file through a patchable seam so dry-run safety can be asserted.
def open_score_file(path):
    # Open the path in binary mode for np.load.
    return open(path, "rb")


# Load one score file and sort its rows by step and event sequence.
def load_score_file(path):
    # Open the compressed score file read-only.
    with open_score_file(Path(path)) as handle:
        # Load the npz arrays without pickle support.
        with np.load(handle, allow_pickle=False) as data:
            # Read the stored hour step.
            steps = np.asarray(data["step"], dtype=np.int64)
            # Read the binary label.
            labels = np.asarray(data["label"], dtype=np.int64)
            # Read the score.
            scores = np.asarray(data["score"], dtype=np.float64)
            # Use the stored event key when present.
            if "event_sequence" in data.files:
                # Read the original row key.
                event_sequence = np.asarray(data["event_sequence"], dtype=np.int64)
            else:
                # Fall back to original row order when the key is absent.
                event_sequence = np.arange(steps.size, dtype=np.int64)
    # Require all arrays to align one-to-one.
    if not (steps.size == labels.size == scores.size == event_sequence.size):
        # Refuse a malformed score file.
        raise ValueError("score npz arrays must have equal lengths")
    # Require one-dimensional arrays.
    if not (steps.ndim == labels.ndim == scores.ndim == event_sequence.ndim == 1):
        # Refuse shaped arrays that cannot align with rows.
        raise ValueError("score npz arrays must be one-dimensional")
    # Sort by step and then original row key.
    order = np.lexsort((event_sequence, steps))
    # Return the sorted arrays as a small mapping.
    return {
        "event_sequence": event_sequence[order],
        "step": steps[order],
        "label": labels[order],
        "score": scores[order],
    }


# Build an empty score mapping for a dataset with no validation history.
def empty_score_arrays():
    # Return empty arrays with the same dtypes as loaded score files.
    return {
        "event_sequence": np.empty(0, dtype=np.int64),
        "step": np.empty(0, dtype=np.int64),
        "label": np.empty(0, dtype=np.int64),
        "score": np.empty(0, dtype=np.float64),
    }


# Concatenate validation and test arrays in time order while preserving file origin.
def combine_arrays(validation_arrays, test_arrays):
    # Read the validation row count.
    validation_count = int(validation_arrays["step"].size)
    # Read the test row count.
    test_count = int(test_arrays["step"].size)
    # Concatenate the original row keys.
    event_sequence = np.concatenate(
        [validation_arrays["event_sequence"], test_arrays["event_sequence"]]
    )
    # Concatenate the stored steps.
    steps = np.concatenate([validation_arrays["step"], test_arrays["step"]])
    # Concatenate the binary labels.
    labels = np.concatenate([validation_arrays["label"], test_arrays["label"]])
    # Concatenate the scores.
    scores = np.concatenate([validation_arrays["score"], test_arrays["score"]])
    # Label every row with its source file.
    origin = np.concatenate(
        [
            np.full(validation_count, "validation", dtype="<U10"),
            np.full(test_count, "test", dtype="<U10"),
        ]
    )
    # Give validation rows lower origin code so they sort before test rows at a shared step.
    origin_code = np.where(origin == "validation", 0, 1)
    # Sort by step, then origin, then original row key.
    order = np.lexsort((event_sequence, origin_code, steps))
    # Apply the time order to every aligned array.
    ordered_origin = origin[order]
    # Build the final combined mapping.
    return {
        "event_sequence": event_sequence[order],
        "step": steps[order],
        "label": labels[order],
        "score": scores[order],
        "origin": ordered_origin,
        "validation_mask": ordered_origin == "validation",
        "test_mask": ordered_origin == "test",
        "validation_count": validation_count,
    }


# Load two separate score files and combine them by file origin.
def combine_score_files(validation_path, test_path):
    # Load the validation rows from their own file.
    validation_arrays = load_score_file(validation_path)
    # Load the test rows from their own file.
    test_arrays = load_score_file(test_path)
    # Combine the two sources without losing origin.
    return combine_arrays(validation_arrays, test_arrays)


# Split one validation score file into the first 70% history and last 30% pseudo-test.
def split_validation_arrays(arrays, history_fraction=DRY_RUN_HISTORY_FRACTION):
    # Read the sorted unique validation steps.
    unique_steps = np.unique(arrays["step"])
    # Require at least two steps so both sides are non-empty.
    if unique_steps.size < 2:
        # Refuse a stream that cannot be split.
        raise ValueError("dry run needs at least two validation steps")
    # Compute the history step count from the frozen fraction.
    history_count = int(np.floor(unique_steps.size * float(history_fraction)))
    # Keep at least one history step and at least one pseudo-test step.
    history_count = min(max(history_count, 1), unique_steps.size - 1)
    # Select the history step values.
    history_steps = unique_steps[:history_count]
    # Select rows whose step belongs to the history share.
    history_mask = np.isin(arrays["step"], history_steps)
    # Select rows whose step belongs to the pseudo-test share.
    pseudo_mask = ~history_mask
    # Build the history mapping from the original arrays.
    history_arrays = {
        "event_sequence": arrays["event_sequence"][history_mask],
        "step": arrays["step"][history_mask],
        "label": arrays["label"][history_mask],
        "score": arrays["score"][history_mask],
    }
    # Build the pseudo-test mapping from the original arrays.
    pseudo_arrays = {
        "event_sequence": arrays["event_sequence"][pseudo_mask],
        "step": arrays["step"][pseudo_mask],
        "label": arrays["label"][pseudo_mask],
        "score": arrays["score"][pseudo_mask],
    }
    # Combine the two shares through the same origin-aware path as real mode.
    return combine_arrays(history_arrays, pseudo_arrays)


# Build S2 test-row thresholds from the combined validation and test history.
def build_s2_test_thresholds(
    combined, w, budget, frozen_threshold, min_history=DEFAULT_MIN_HISTORY
):
    # Compute causal thresholds over the combined time order.
    thresholds = alert_budget_thresholds(
        combined["step"],
        combined["score"],
        float(budget),
        int(w),
        float(frozen_threshold),
        min_history=int(min_history),
    )
    # Return only the test rows' thresholds.
    return thresholds[combined["test_mask"]]


# Build S3 test-row thresholds from all validation labels plus delayed test labels.
def build_s3_test_thresholds(
    combined,
    delay,
    target_precision,
    frozen_threshold,
    min_history=DEFAULT_MIN_HISTORY,
    min_positives=DEFAULT_MIN_POSITIVES,
    block_size=BLOCK_SIZE,
):
    # Read the test row indices in combined order.
    test_indices = np.flatnonzero(combined["test_mask"])
    # Return an empty array when there are no test rows.
    if test_indices.size == 0:
        # Avoid inventing thresholds without an evaluation row.
        return np.empty(0, dtype=np.float64)
    # Read the validation row indices in combined order.
    validation_indices = np.flatnonzero(combined["validation_mask"])
    # Read the first test step.
    first_test_step = int(combined["step"][test_indices].min())
    # Choose a block multiple large enough to make all validation labels available.
    block_multiple = max(1, int(np.ceil(int(delay) / int(block_size))))
    # Place validation rows before the first test block on an aligned block boundary.
    synthetic_start = first_test_step - int(block_size) * block_multiple
    # Build synthetic steps with validation history before all test blocks.
    synthetic_steps = np.concatenate(
        [
            np.full(validation_indices.size, synthetic_start, dtype=np.int64),
            combined["step"][test_indices],
        ]
    )
    # Build the matching label vector.
    synthetic_labels = np.concatenate(
        [combined["label"][validation_indices], combined["label"][test_indices]]
    )
    # Build the matching score vector.
    synthetic_scores = np.concatenate(
        [combined["score"][validation_indices], combined["score"][test_indices]]
    )
    # Compute delayed-label thresholds on the aligned synthetic stream.
    thresholds = delayed_recalibration_thresholds(
        synthetic_steps,
        synthetic_labels,
        synthetic_scores,
        int(delay),
        float(target_precision),
        float(frozen_threshold),
        min_history=int(min_history),
        min_positives=int(min_positives),
        block_size=int(block_size),
    )
    # Return only the thresholds aligned with test rows.
    return thresholds[validation_indices.size :]


# Build the full per-row flags for one policy on the combined stream.
def build_policy_flags(
    policy,
    combined,
    budget,
    target_precision,
    frozen_threshold,
    chosen_w,
    chosen_d,
):
    # Read the combined row count.
    row_count = int(combined["step"].size)
    # Read the test mask for policies that score only evaluation rows.
    test_mask = combined["test_mask"]
    # Start with no flags for every policy.
    flags = np.zeros(row_count, dtype=bool)
    # Apply the static frozen threshold.
    if policy == "S1":
        # Flag every row at or above the frozen threshold.
        flags = combined["score"] >= float(frozen_threshold)
    # Apply the causal S2 budget rule.
    elif policy == "S2":
        # Compute S2 thresholds over the combined stream.
        thresholds = alert_budget_thresholds(
            combined["step"],
            combined["score"],
            float(budget),
            int(chosen_w),
            float(frozen_threshold),
            min_history=DEFAULT_MIN_HISTORY,
        )
        # Flag rows at or above their own causal threshold.
        flags = combined["score"] >= thresholds
    # Apply the delayed-label S3 rule.
    elif policy == "S3":
        # Compute thresholds for test rows only.
        thresholds = build_s3_test_thresholds(
            combined,
            delay=int(chosen_d),
            target_precision=float(target_precision),
            frozen_threshold=float(frozen_threshold),
            min_history=DEFAULT_MIN_HISTORY,
            min_positives=DEFAULT_MIN_POSITIVES,
            block_size=BLOCK_SIZE,
        )
        # Flag test rows at or above their block threshold.
        flags[test_mask] = combined["score"][test_mask] >= thresholds
    # Apply the oracle bound on evaluation rows only.
    elif policy == "S4":
        # Choose the oracle threshold from the evaluation labels.
        threshold = oracle_threshold(
            combined["score"][test_mask],
            combined["label"][test_mask],
            float(target_precision),
        )
        # Flag test rows at or above the oracle threshold.
        flags[test_mask] = combined["score"][test_mask] >= float(threshold)
    else:
        # Refuse an unknown policy name.
        raise ValueError(f"unknown policy: {policy}")
    # Return the per-row flags.
    return flags


# Return the display label for one policy.
def _policy_label(policy):
    # Map each policy to its frozen display label.
    labels = {
        "S1": "S1 — static frozen threshold",
        "S2": "S2 — alert budget",
        "S3": "S3 — delayed recalibration",
        "S4": "ORACLE — NOT DEPLOYABLE",
    }
    # Return the requested label.
    return labels[policy]


# Compute precision from flags, returning None when nothing is flagged.
def _precision_from_flags(labels, flags):
    # Count the flagged rows.
    flagged_count = int(flags.sum())
    # Return None for the undefined zero-alert case.
    if flagged_count == 0:
        # Signal an undefined precision in JSON.
        return None
    # Return TP / (TP + FP).
    return float(labels[flags].mean())


# Compute recall from flags, returning None when there are no positives.
def _recall_from_flags(labels, flags):
    # Count the positive rows.
    positives = int(labels.sum())
    # Return None when recall is undefined.
    if positives == 0:
        # Signal an undefined recall in JSON.
        return None
    # Count true positives.
    true_positives = int((labels * flags).sum())
    # Return TP / (TP + FN).
    return float(true_positives) / float(positives)


# Convert a possibly non-finite float into a JSON-safe value.
def _json_float(value):
    # Return None for missing or non-finite values.
    if value is None or not np.isfinite(float(value)):
        # Signal an undefined value in JSON.
        return None
    # Return the finite float.
    return float(value)


# Build per-block counts for fixed flags.
def _block_counts(steps, labels, flags, block_size):
    # Return empty counts when there are no rows.
    if steps.size == 0:
        # Build empty arrays with the expected shapes.
        return {
            "rows": np.empty(0, dtype=np.float64),
            "positives": np.empty(0, dtype=np.float64),
            "flagged": np.empty(0, dtype=np.float64),
            "true_positives": np.empty(0, dtype=np.float64),
            "precision": np.empty(0, dtype=np.float64),
        }
    # Assign block ids from the first evaluation step.
    block_ids = (steps - steps.min()) // int(block_size)
    # Read the ordered unique block ids.
    unique_blocks = np.unique(block_ids)
    # Map every row to its unique block position.
    block_index = np.searchsorted(unique_blocks, block_ids)
    # Count rows per block.
    rows = np.bincount(block_index, minlength=unique_blocks.size).astype(np.float64)
    # Count positives per block.
    positives = np.bincount(
        block_index, weights=labels.astype(np.float64), minlength=unique_blocks.size
    )
    # Count flagged rows per block.
    flagged = np.bincount(
        block_index, weights=flags.astype(np.float64), minlength=unique_blocks.size
    )
    # Count true positives per block.
    true_positives = np.bincount(
        block_index,
        weights=(labels.astype(np.float64) * flags.astype(np.float64)),
        minlength=unique_blocks.size,
    )
    # Compute per-block precision, leaving zero-alert blocks undefined.
    precision = np.divide(
        true_positives,
        flagged,
        out=np.full(unique_blocks.size, np.nan),
        where=flagged > 0,
    )
    # Return the block summaries.
    return {
        "rows": rows,
        "positives": positives,
        "flagged": flagged,
        "true_positives": true_positives,
        "precision": precision,
    }


# Compute the observed precision spread and defined block count.
def _observed_precision_spread(steps, labels, flags, block_size):
    # Build the per-block counts.
    blocks = _block_counts(steps, labels, flags, block_size)
    # Keep only blocks with at least one alert.
    defined = blocks["precision"][np.isfinite(blocks["precision"])]
    # Return an undefined spread when no block has an alert.
    if defined.size == 0:
        # Report no defined block.
        return None, 0
    # Return the range and the number of defined blocks.
    return float(defined.max() - defined.min()), int(defined.size)


# Compute the required metrics for one set of fixed flags.
def policy_metrics(steps, labels, scores, flags, budget, target_precision, block_size=BLOCK_SIZE):
    # Read precision from the fixed flags.
    precision = _precision_from_flags(labels, flags)
    # Read recall from the fixed flags.
    recall = _recall_from_flags(labels, flags)
    # Compute the alert rate.
    alert_rate = float(flags.mean()) if flags.size else None
    # Compute the alert-rate deviation from the frozen budget.
    alert_rate_deviation = (
        abs(float(alert_rate) - float(budget)) if alert_rate is not None else None
    )
    # Compute the primary gap, counting zero alerts as precision zero.
    gap = primary_gap(
        np.nan if precision is None else float(precision), float(target_precision)
    )
    # Count zero-alert blocks at the primary block width.
    zero_blocks = int(count_zero_alert_blocks(steps, flags, block_size=int(block_size)))
    # Compute the precision spread and defined block count.
    spread, defined_blocks = _observed_precision_spread(
        steps, labels, flags, int(block_size)
    )
    # Assign the three triage tiers from scores and flags.
    tiers = assign_tiers(scores, flags)
    # Start the tier metrics mapping.
    tier_metrics = {}
    # Walk each tier in the frozen order.
    for tier in TIER_NAMES:
        # Select rows in this tier.
        tier_mask = tiers == tier
        # Count rows in this tier.
        count = int(tier_mask.sum())
        # Compute tier precision, leaving an empty tier undefined.
        tier_precision = (
            float(labels[tier_mask].mean()) if count else None
        )
        # Store the tier count and precision.
        tier_metrics[tier] = {
            "count": count,
            "precision": _json_float(tier_precision),
        }
    # Return the declared policy metric keys.
    return {
        "precision": _json_float(precision),
        "recall": _json_float(recall),
        "alert_rate": _json_float(alert_rate),
        "alert_rate_deviation": _json_float(alert_rate_deviation),
        "primary_gap": _json_float(gap),
        "zero_alert_blocks": zero_blocks,
        "precision_spread": _json_float(spread),
        "defined_precision_blocks": defined_blocks,
        "tiers": tier_metrics,
    }


# Convert bootstrap metric values into a percentile interval with an exclusion count.
def _percentile_interval(values):
    # Keep only finite replicate values.
    finite = values[np.isfinite(values)]
    # Return undefined bounds when every replicate was undefined.
    if finite.size == 0:
        # Report zero defined replicates.
        return {"lower": None, "upper": None, "defined": 0}
    # Compute the percentile 95 interval.
    lower, upper = np.percentile(finite, [2.5, 97.5])
    # Return the interval and the defined replicate count.
    return {"lower": float(lower), "upper": float(upper), "defined": int(finite.size)}


# Bootstrap fixed flags over whole blocks with the frozen seed and resample count.
def bootstrap_policy_metrics(
    steps,
    labels,
    scores,
    flags,
    budget,
    target_precision,
    resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
):
    # Keep the scores argument for a symmetric metric signature.
    _ = scores
    # Start the result mapping for both block widths.
    result = {}
    # Walk the primary and sensitivity block widths.
    for block_name, block_size in (
        ("block_24", BLOCK_SIZE),
        ("block_12", SENSITIVITY_BLOCK_SIZE),
    ):
        # Build per-block counts from the fixed flags.
        blocks = _block_counts(steps, labels, flags, int(block_size))
        # Read the block count.
        block_count = int(blocks["rows"].size)
        # Return undefined intervals when there is no block to resample.
        if block_count == 0:
            # Build undefined intervals for every metric.
            result[block_name] = {
                metric: {"lower": None, "upper": None, "defined": 0}
                for metric in BOOTSTRAP_METRIC_KEYS
            }
            # Continue to the next block width.
            continue
        # Seed the generator so the bootstrap is deterministic.
        rng = np.random.default_rng(int(seed))
        # Draw whole-block indices with replacement.
        draws = rng.integers(0, block_count, size=(int(resamples), block_count))
        # Sum rows over the sampled blocks.
        sampled_rows = blocks["rows"][draws].sum(axis=1)
        # Sum positives over the sampled blocks.
        sampled_positives = blocks["positives"][draws].sum(axis=1)
        # Sum flagged rows over the sampled blocks.
        sampled_flagged = blocks["flagged"][draws].sum(axis=1)
        # Sum true positives over the sampled blocks.
        sampled_true_positives = blocks["true_positives"][draws].sum(axis=1)
        # Compute replicate precision with undefined zero-alert replicates.
        replicate_precision = np.divide(
            sampled_true_positives,
            sampled_flagged,
            out=np.full(int(resamples), np.nan),
            where=sampled_flagged > 0,
        )
        # Compute replicate recall with undefined no-positive replicates.
        replicate_recall = np.divide(
            sampled_true_positives,
            sampled_positives,
            out=np.full(int(resamples), np.nan),
            where=sampled_positives > 0,
        )
        # Compute replicate alert rate.
        replicate_alert_rate = np.divide(
            sampled_flagged,
            sampled_rows,
            out=np.full(int(resamples), np.nan),
            where=sampled_rows > 0,
        )
        # Compute replicate alert-rate deviation.
        replicate_deviation = np.abs(replicate_alert_rate - float(budget))
        # Compute replicate primary gap, counting undefined precision as zero.
        replicate_gap = np.where(
            np.isfinite(replicate_precision),
            np.abs(replicate_precision - float(target_precision)),
            float(target_precision),
        )
        # Gather sampled block precision values.
        sampled_block_precision = blocks["precision"][draws]
        # Mark defined sampled blocks.
        defined_mask = np.isfinite(sampled_block_precision)
        # Mark replicates with at least one defined block.
        any_defined = defined_mask.any(axis=1)
        # Start replicate spread as undefined.
        replicate_spread = np.full(int(resamples), np.nan)
        # Compute max and min across defined sampled blocks.
        sampled_max = np.max(
            np.where(defined_mask, sampled_block_precision, -np.inf), axis=1
        )
        # Compute the minimum across defined sampled blocks.
        sampled_min = np.min(
            np.where(defined_mask, sampled_block_precision, np.inf), axis=1
        )
        # Store the spread for replicates with a defined block.
        replicate_spread[any_defined] = (
            sampled_max[any_defined] - sampled_min[any_defined]
        )
        # Build the interval mapping for this block width.
        result[block_name] = {
            "primary_gap": _percentile_interval(replicate_gap),
            "alert_rate_deviation": _percentile_interval(replicate_deviation),
            "recall": _percentile_interval(replicate_recall),
            "precision_spread": _percentile_interval(replicate_spread),
        }
    # Return both block-width bootstrap mappings.
    return result


# Evaluate S1-S4 and the sensitivity grid on one combined stream.
def evaluate_combined(combined, entry):
    # Read the test rows in time order.
    test_mask = combined["test_mask"]
    # Select evaluation steps.
    evaluation_steps = combined["step"][test_mask]
    # Select evaluation labels.
    evaluation_labels = combined["label"][test_mask]
    # Select evaluation scores.
    evaluation_scores = combined["score"][test_mask]
    # Read the frozen budget.
    budget = float(entry["budget"])
    # Read the frozen target precision.
    target_precision = float(entry["target_precision"])
    # Read the frozen threshold.
    frozen_threshold = float(entry["frozen_threshold"])
    # Read the chosen S2 window.
    chosen_w = int(entry["chosen_w"])
    # Read the chosen S3 delay.
    chosen_d = int(entry["chosen_d"])
    # Start the policy result mapping.
    policies = {}
    # Walk every policy in the frozen order.
    for policy in POLICY_NAMES:
        # Build full per-row flags for this policy.
        flags = build_policy_flags(
            policy,
            combined,
            budget,
            target_precision,
            frozen_threshold,
            chosen_w,
            chosen_d,
        )
        # Slice flags to evaluation rows.
        evaluation_flags = flags[test_mask]
        # Compute the declared policy metrics.
        metrics = policy_metrics(
            evaluation_steps,
            evaluation_labels,
            evaluation_scores,
            evaluation_flags,
            budget,
            target_precision,
            block_size=BLOCK_SIZE,
        )
        # Add the frozen policy label.
        metrics["label"] = _policy_label(policy)
        # Add deterministic bootstrap intervals over the fixed flags.
        metrics["bootstrap"] = bootstrap_policy_metrics(
            evaluation_steps,
            evaluation_labels,
            evaluation_scores,
            evaluation_flags,
            budget,
            target_precision,
        )
        # Store the policy result.
        policies[policy] = metrics
    # Start the sensitivity mapping.
    sensitivity = {"S2": {}, "S3": {}}
    # Evaluate every S2 window for the secondary table.
    for w in W_GRID:
        # Build S2 thresholds for this candidate window.
        thresholds = build_s2_test_thresholds(
            combined,
            w=int(w),
            budget=budget,
            frozen_threshold=frozen_threshold,
            min_history=DEFAULT_MIN_HISTORY,
        )
        # Apply the at-or-above decision to evaluation scores.
        flags = evaluation_scores >= thresholds
        # Compute the sensitivity metrics.
        metrics = policy_metrics(
            evaluation_steps,
            evaluation_labels,
            evaluation_scores,
            flags,
            budget,
            target_precision,
            block_size=BLOCK_SIZE,
        )
        # Label the row as not used for selection.
        metrics["label"] = f"S2 W={int(w)} — NOT used for selection"
        # Store the sensitivity row.
        sensitivity["S2"][str(int(w))] = metrics
    # Evaluate every S3 delay for the secondary table.
    for d in D_GRID:
        # Build S3 thresholds for this candidate delay.
        thresholds = build_s3_test_thresholds(
            combined,
            delay=int(d),
            target_precision=target_precision,
            frozen_threshold=frozen_threshold,
            min_history=DEFAULT_MIN_HISTORY,
            min_positives=DEFAULT_MIN_POSITIVES,
            block_size=BLOCK_SIZE,
        )
        # Apply the at-or-above decision to evaluation scores.
        flags = evaluation_scores >= thresholds
        # Compute the sensitivity metrics.
        metrics = policy_metrics(
            evaluation_steps,
            evaluation_labels,
            evaluation_scores,
            flags,
            budget,
            target_precision,
            block_size=BLOCK_SIZE,
        )
        # Label the row as not used for selection.
        metrics["label"] = f"S3 D={int(d)} — NOT used for selection"
        # Store the sensitivity row.
        sensitivity["S3"][str(int(d))] = metrics
    # Return the exact dataset/estimator entry keys.
    return {
        "frozen_threshold": frozen_threshold,
        "budget": budget,
        "target_precision": target_precision,
        "chosen_w": chosen_w,
        "chosen_d": chosen_d,
        "policies": policies,
        "sensitivity": sensitivity,
    }


# Refuse a new real run when either real-run artifact already exists.
def assert_real_run_allowed(artifact_dir=ARTIFACT_DIR):
    # Resolve the artifact directory.
    directory = Path(artifact_dir)
    # Check the result file first.
    if (directory / "policy_test_results.json").exists():
        # Explain the existing result.
        raise RuntimeError("real run refused: policy_test_results.json already exists")
    # Check the lock file second.
    if (directory / "TEST_RUN_DONE").exists():
        # Explain the existing lock.
        raise RuntimeError("real run refused: TEST_RUN_DONE already exists")


# Read the current git HEAD as a provenance string.
def git_head():
    # Run git in the repository root.
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()


# Hash one config file with SHA-256.
def config_sha256(config_path):
    # Read the config bytes and return the lowercase digest.
    return hashlib.sha256(Path(config_path).read_bytes()).hexdigest()


# Build the declared result payload with provenance and notes.
def build_result_payload(mode, datasets, config_path, notes):
    # Return exactly the declared top-level keys.
    return {
        "mode": str(mode),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_sha256(config_path),
        "git_head": git_head(),
        "bootstrap_resamples": int(BOOTSTRAP_RESAMPLES),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
        "block_size": int(BLOCK_SIZE),
        "sensitivity_block_size": int(SENSITIVITY_BLOCK_SIZE),
        "bootstrap_note": "Flags are fixed; thresholds are not recomputed inside the bootstrap.",
        "datasets": datasets,
        "notes": list(notes),
    }


# Write one JSON document with stable ordering and strict finite numbers.
def _write_json(path, payload):
    # Convert the output path to a Path.
    output_path = Path(path)
    # Create parent directories when needed.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Open the file with UTF-8 text encoding.
    with output_path.open("w", encoding="utf-8") as handle:
        # Write formatted JSON without non-standard NaN literals.
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        # End the file with one newline.
        handle.write("\n")


# Load the frozen config mapping from disk.
def load_config(config_path=CONFIG_PATH):
    # Open the frozen config read-only.
    with Path(config_path).open("r", encoding="utf-8") as handle:
        # Return the parsed mapping.
        return json.load(handle)


# Resolve the saved evaluation score path for one dataset and estimator.
def test_score_path(dataset, estimator):
    # Refuse an unknown dataset or estimator instead of guessing a path.
    if dataset not in TEST_SCORE_PATHS or estimator not in TEST_SCORE_PATHS[dataset]:
        # Report the unsupported combination.
        raise KeyError(f"unknown dataset/estimator score path: {dataset}/{estimator}")
    # Return the frozen path without opening it.
    return TEST_SCORE_PATHS[dataset][estimator]


# Build Model B operating points from dev-selection aggregates without reading Model B scores.
def model_b_operating_points(config):
    # Start with no Model B entries and no notes.
    entries = {}
    # Start with no notes.
    notes = []
    # Require the copy mapping from Model A choices.
    if "model_b_copy" not in config:
        # Explain the drop.
        notes.append("Model B dropped: no model_b_copy mapping in the frozen config.")
        # Return the empty mapping.
        return entries, notes
    # Require the dev-selection file that holds the in-train aggregates.
    if not MODEL_B_DEV_SELECTION_PATH.exists():
        # Explain the drop.
        notes.append("Model B dropped: models/model_b/dev_selection.json is absent.")
        # Return the empty mapping.
        return entries, notes
    # Read the dev-selection aggregates read-only.
    with MODEL_B_DEV_SELECTION_PATH.open("r", encoding="utf-8") as handle:
        # Parse the aggregates.
        dev_selection = json.load(handle)
    # Walk each estimator in the copy mapping.
    for estimator, mapping in config["model_b_copy"].items():
        # Skip a missing estimator and record the reason.
        if estimator not in dev_selection:
            # Explain the estimator drop.
            notes.append(f"Model B {estimator} dropped: dev-selection entry is absent.")
            # Continue to the next estimator.
            continue
        # Read the estimator aggregate block.
        source = dev_selection[estimator]
        # Read the in-train threshold.
        frozen_threshold = float(source["threshold"])
        # Read the validation metrics block.
        metrics = source["validation_metrics"]
        # Read the in-train target precision.
        target_precision = float(metrics["precision_at_threshold"])
        # Recover the in-train budget from the flagged and total counts.
        budget = float((int(metrics["tp"]) + int(metrics["fp"])) / int(metrics["rows"]))
        # Store the copied W/D and the Model B operating point.
        entries[estimator] = {
            "chosen_w": int(mapping["chosen_w"]),
            "chosen_d": int(mapping["chosen_d"]),
            "frozen_threshold": frozen_threshold,
            "budget": budget,
            "target_precision": target_precision,
        }
    # Explain that Model B remains exploratory.
    notes.append("Model B results are exploratory and use an empty history.")
    # Return the operating points and notes.
    return entries, notes


# Run the validation-only dry-run path and write its artifact.
def run_dry_run(
    artifact_dir=ARTIFACT_DIR,
    config_path=CONFIG_PATH,
    validation_dir=ARTIFACT_DIR,
    history_fraction=DRY_RUN_HISTORY_FRACTION,
):
    # Load the frozen config.
    config = load_config(config_path)
    # Start the dataset/estimator results mapping.
    datasets = {}
    # Start the notes list.
    notes = ["Dry run uses validation scores only; no evaluation score file is opened."]
    # Walk each dataset in the config.
    for dataset, estimators in config.items():
        # Skip the Model B copy mapping, which is not a dataset.
        if dataset == "model_b_copy":
            # Continue to the next config key.
            continue
        # Skip a non-mapping value defensively.
        if not isinstance(estimators, dict):
            # Continue to the next config key.
            continue
        # Start this dataset's estimator mapping.
        datasets[dataset] = {}
        # Walk each estimator in the dataset.
        for estimator, entry in estimators.items():
            # Resolve the validation score path for this dataset and estimator.
            validation_path = (
                Path(validation_dir)
                / f"validation_scores_{dataset}_{estimator}.npz"
            )
            # Load validation rows through the patchable opener.
            arrays = load_score_file(validation_path)
            # Split validation steps into 70% history and 30% pseudo-test.
            combined = split_validation_arrays(arrays, history_fraction)
            # Evaluate the same policy code path used by real mode.
            datasets[dataset][estimator] = evaluate_combined(combined, entry)
    # Note why Model B is absent from a validation-only dry run.
    if "model_b_copy" in config:
        # Record the dry-run exclusion.
        notes.append("Model B excluded from dry run: it has no validation history.")
    # Build the declared payload.
    payload = build_result_payload("dry_run", datasets, config_path, notes)
    # Write the dry-run artifact under the requested artifact directory.
    _write_json(Path(artifact_dir) / "dry_run_results.json", payload)
    # Return the payload for printing.
    return payload


# Run the single real evaluation path after all guards pass.
def run_real_study(
    artifact_dir=ARTIFACT_DIR,
    config_path=CONFIG_PATH,
    validation_dir=ARTIFACT_DIR,
):
    # Refuse a repeated real run before opening any score file.
    assert_real_run_allowed(artifact_dir)
    # Load the frozen config.
    config = load_config(config_path)
    # Start the dataset/estimator results mapping.
    datasets = {}
    # Start the notes list.
    notes = ["Real mode uses the frozen parameters and fixed flags; thresholds are not recomputed in the bootstrap."]
    # Walk each configured dataset except the Model B copy mapping.
    for dataset, estimators in config.items():
        # Skip the copy mapping.
        if dataset == "model_b_copy":
            # Continue to the next config key.
            continue
        # Skip a non-mapping value defensively.
        if not isinstance(estimators, dict):
            # Continue to the next config key.
            continue
        # Start this dataset's estimator mapping.
        datasets[dataset] = {}
        # Walk each estimator in the dataset.
        for estimator, entry in estimators.items():
            # Resolve the validation score path.
            validation_path = (
                Path(validation_dir)
                / f"validation_scores_{dataset}_{estimator}.npz"
            )
            # Resolve the saved evaluation score path without opening it yet.
            evaluation_path = test_score_path(dataset, estimator)
            # Combine the separate files by origin.
            combined = combine_score_files(validation_path, evaluation_path)
            # Evaluate the policies.
            datasets[dataset][estimator] = evaluate_combined(combined, entry)
    # Build Model B operating points from the in-train aggregates.
    model_b_entries, model_b_notes = model_b_operating_points(config)
    # Append the Model B notes.
    notes.extend(model_b_notes)
    # Add Model B results when its operating point exists.
    if model_b_entries:
        # Start the Model B dataset mapping.
        datasets["model_b"] = {}
        # Walk each Model B estimator.
        for estimator, entry in model_b_entries.items():
            # Resolve the saved Model B evaluation score path.
            evaluation_path = test_score_path("model_b", estimator)
            # Load evaluation rows with an empty history.
            evaluation_arrays = load_score_file(evaluation_path)
            # Combine the empty history with the evaluation rows.
            combined = combine_arrays(empty_score_arrays(), evaluation_arrays)
            # Evaluate the policies with the frozen-threshold fallbacks.
            datasets["model_b"][estimator] = evaluate_combined(combined, entry)
    # Build the declared payload.
    payload = build_result_payload("real", datasets, config_path, notes)
    # Resolve the result path.
    result_path = Path(artifact_dir) / "policy_test_results.json"
    # Write the real result.
    _write_json(result_path, payload)
    # Resolve the lock path.
    lock_path = Path(artifact_dir) / "TEST_RUN_DONE"
    # Create the lock only after the result is written.
    lock_path.write_text("real policy run completed\n", encoding="utf-8")
    # Return the payload for printing.
    return payload


# Dispatch the requested mode while keeping the real-mode guard first.
def run_study(
    mode,
    artifact_dir=ARTIFACT_DIR,
    config_path=CONFIG_PATH,
    validation_dir=ARTIFACT_DIR,
    history_fraction=DRY_RUN_HISTORY_FRACTION,
):
    # Run the guarded real mode.
    if mode == "real":
        # Refuse before reading the config or any score file.
        assert_real_run_allowed(artifact_dir)
        # Run the real study.
        return run_real_study(
            artifact_dir=artifact_dir,
            config_path=config_path,
            validation_dir=validation_dir,
        )
    # Run the validation-only dry run.
    if mode == "dry_run":
        # Run the dry study.
        return run_dry_run(
            artifact_dir=artifact_dir,
            config_path=config_path,
            validation_dir=validation_dir,
            history_fraction=history_fraction,
        )
    # Refuse an unknown mode.
    raise ValueError(f"unknown mode: {mode}")


# Print one compact policy table for the command record.
def _print_policy_table(payload):
    # Print a header row.
    print(
        "dataset/estimator policy precision recall alert_rate "
        "alert_dev primary_gap zero_blocks precision_spread"
    )
    # Walk each dataset and estimator in the payload.
    for dataset, estimators in payload["datasets"].items():
        # Walk each estimator.
        for estimator, entry in estimators.items():
            # Walk each policy.
            for policy, metrics in entry["policies"].items():
                # Print the policy row.
                print(
                    f"{dataset}/{estimator} {policy} {metrics['precision']} "
                    f"{metrics['recall']} {metrics['alert_rate']} "
                    f"{metrics['alert_rate_deviation']} {metrics['primary_gap']} "
                    f"{metrics['zero_alert_blocks']} {metrics['precision_spread']}"
                )


# Parse the mode switch and run the requested path.
def main(argv=None):
    # Build the command-line parser.
    parser = argparse.ArgumentParser(description="Run the frozen policy study.")
    # Add the safe dry-run switch.
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on validation history and pseudo-test only; never open evaluation scores.",
    )
    # Parse the arguments.
    args = parser.parse_args(argv)
    # Choose the requested mode.
    mode = "dry_run" if args.dry_run else "real"
    # Run the requested path.
    payload = run_study(mode)
    # Print the policy table.
    _print_policy_table(payload)


# Execute the runner when invoked as a module.
if __name__ == "__main__":
    # Run the command-line entry point.
    main()
