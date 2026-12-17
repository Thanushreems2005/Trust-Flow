# Purpose: Run the declared post-hoc paired block-bootstrap comparison of S2-S1 and S3-S1 on the saved evaluation flags.
# Inputs: docs/policy-results-raw.json, the frozen parameter config, and the same validation/test score files used by the single real run; Model B reads only its dev-selection aggregates.
# Outputs: artifacts/policy_study/paired_results.json with point differences and 95% percentile intervals at 24-step and 12-step blocks, labelled POST-HOC.
# How to run: .venv\Scripts\python.exe -m src.policy.step04_paired --paired
# Used by: the P5a paired analysis report; it never creates or touches TEST_RUN_DONE.

# Parse the required --paired switch.
import argparse

# Hash the frozen config and the committed raw results for provenance.
import hashlib

# Read the committed raw metrics and write the paired JSON.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Build UTC timestamps for the paired result provenance.
from datetime import datetime, timezone

# Build block sums and paired replicate differences.
import numpy as np

# Reuse the exact real-run loading, flag, metric, and provenance functions.
from src.policy.step03_run_test import (
    # Keep paired artifacts beside the real-run artifacts.
    ARTIFACT_DIR,
    # Keep the frozen 24-step primary block width.
    BLOCK_SIZE,
    # Keep the frozen bootstrap resample count.
    BOOTSTRAP_RESAMPLES,
    # Keep the frozen bootstrap seed.
    BOOTSTRAP_SEED,
    # Read the frozen parameter config.
    CONFIG_PATH,
    # Keep the frozen 12-step sensitivity block width.
    SENSITIVITY_BLOCK_SIZE,
    # Rebuild S1, S2, and S3 flags exactly as the real run did.
    build_policy_flags,
    # Join validation history and evaluation rows by file origin.
    combine_score_files,
    # Join an empty Model B history with its evaluation rows.
    combine_arrays,
    # Hash one config file for provenance.
    config_sha256,
    # Build the empty Model B history mapping.
    empty_score_arrays,
    # Read the current git HEAD for provenance.
    git_head,
    # Load the frozen config mapping.
    load_config,
    # Load one score file through the same opener as the real run.
    load_score_file,
    # Resolve Model B operating points from its read-only dev-selection aggregates.
    model_b_operating_points,
    # Recompute the declared policy metrics from fixed flags.
    policy_metrics,
    # Resolve the saved evaluation score path without opening it early.
    test_score_path,
    # Write JSON with stable ordering and strict finite numbers.
    _write_json,
)

# Resolve the repository root as two levels above src/policy/step04_paired.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the committed raw real-run metrics used as the verification reference.
RAW_RESULTS_PATH = REPO_ROOT / "docs" / "policy-results-raw.json"

# Write the paired metrics artifact here.
PAIRED_RESULTS_PATH = ARTIFACT_DIR / "paired_results.json"

# Fix the exact post-hoc label that every output must carry.
POST_HOC_LABEL = "POST-HOC, declared, on saved flags; not used for selection"

# Fix the two declared pairwise comparisons.
PAIR_NAMES = ("S2-S1", "S3-S1")

# Fix the metrics compared in every paired table.
PAIRED_METRIC_KEYS = ("primary_gap", "precision", "recall", "alert_rate")

# Fix the metrics that must match the committed raw results exactly.
VERIFIED_METRIC_KEYS = ("precision", "recall", "alert_rate")

# Fix the policies that are recomputed and verified.
VERIFIED_POLICIES = ("S1", "S2", "S3")


# Convert a possibly non-finite value into a JSON-safe float or None.
def _finite_or_none(value):
    # Return None for a missing value.
    if value is None:
        # Signal an undefined metric in JSON.
        return None
    # Return None for NaN or infinity.
    if not np.isfinite(float(value)):
        # Signal an undefined metric in JSON.
        return None
    # Return the finite float.
    return float(value)


# Build per-block sufficient statistics for both flag sets.
def _block_stats(steps, labels, flags_a, flags_b, block_size):
    # Assign block ids from the first evaluation step, matching the real-run bootstrap.
    block_ids = (steps - steps.min()) // int(block_size)
    # Read the observed block ids in ascending order.
    unique_blocks = np.unique(block_ids)
    # Map every row to its observed block position.
    block_index = np.searchsorted(unique_blocks, block_ids)
    # Count rows per block.
    rows = np.bincount(block_index, minlength=unique_blocks.size).astype(np.float64)
    # Count positive labels per block.
    positives = np.bincount(
        block_index,
        weights=labels.astype(np.float64),
        minlength=unique_blocks.size,
    )
    # Count A flags per block.
    flagged_a = np.bincount(
        block_index,
        weights=flags_a.astype(np.float64),
        minlength=unique_blocks.size,
    )
    # Count A true positives per block.
    true_a = np.bincount(
        block_index,
        weights=(labels.astype(np.float64) * flags_a.astype(np.float64)),
        minlength=unique_blocks.size,
    )
    # Count B flags per block.
    flagged_b = np.bincount(
        block_index,
        weights=flags_b.astype(np.float64),
        minlength=unique_blocks.size,
    )
    # Count B true positives per block.
    true_b = np.bincount(
        block_index,
        weights=(labels.astype(np.float64) * flags_b.astype(np.float64)),
        minlength=unique_blocks.size,
    )
    # Return the aligned block statistics.
    return {
        "rows": rows,
        "positives": positives,
        "flagged_a": flagged_a,
        "true_a": true_a,
        "flagged_b": flagged_b,
        "true_b": true_b,
    }


# Compute A-minus-B metric differences from aligned count arrays.
def _difference_arrays(
    rows, positives, flagged_a, true_a, flagged_b, true_b, target_precision
):
    # Read every count as float64 so division is stable.
    rows = np.asarray(rows, dtype=np.float64)
    # Read positives as float64.
    positives = np.asarray(positives, dtype=np.float64)
    # Read A flags as float64.
    flagged_a = np.asarray(flagged_a, dtype=np.float64)
    # Read A true positives as float64.
    true_a = np.asarray(true_a, dtype=np.float64)
    # Read B flags as float64.
    flagged_b = np.asarray(flagged_b, dtype=np.float64)
    # Read B true positives as float64.
    true_b = np.asarray(true_b, dtype=np.float64)
    # Compute A precision with an undefined zero-alert case.
    precision_a = np.divide(
        true_a,
        flagged_a,
        out=np.full(flagged_a.shape, np.nan, dtype=np.float64),
        where=flagged_a > 0,
    )
    # Compute B precision with an undefined zero-alert case.
    precision_b = np.divide(
        true_b,
        flagged_b,
        out=np.full(flagged_b.shape, np.nan, dtype=np.float64),
        where=flagged_b > 0,
    )
    # Compute A primary gap, counting undefined precision as zero precision.
    gap_a = np.where(
        np.isfinite(precision_a),
        np.abs(precision_a - float(target_precision)),
        abs(float(target_precision)),
    )
    # Compute B primary gap, counting undefined precision as zero precision.
    gap_b = np.where(
        np.isfinite(precision_b),
        np.abs(precision_b - float(target_precision)),
        abs(float(target_precision)),
    )
    # Compute A recall with an undefined no-positive case.
    recall_a = np.divide(
        true_a,
        positives,
        out=np.full(positives.shape, np.nan, dtype=np.float64),
        where=positives > 0,
    )
    # Compute B recall with an undefined no-positive case.
    recall_b = np.divide(
        true_b,
        positives,
        out=np.full(positives.shape, np.nan, dtype=np.float64),
        where=positives > 0,
    )
    # Compute A alert rate with an undefined empty case.
    rate_a = np.divide(
        flagged_a,
        rows,
        out=np.full(rows.shape, np.nan, dtype=np.float64),
        where=rows > 0,
    )
    # Compute B alert rate with an undefined empty case.
    rate_b = np.divide(
        flagged_b,
        rows,
        out=np.full(rows.shape, np.nan, dtype=np.float64),
        where=rows > 0,
    )
    # Return the four declared A-minus-B differences.
    return {
        "primary_gap": gap_a - gap_b,
        "precision": precision_a - precision_b,
        "recall": recall_a - recall_b,
        "alert_rate": rate_a - rate_b,
    }


# Build one metric entry with a point difference and a percentile interval.
def _metric_entry(point, replicates):
    # Keep only finite replicate differences.
    finite = replicates[np.isfinite(replicates)]
    # Return undefined bounds when every replicate was undefined.
    if finite.size == 0:
        # Report the point difference and zero defined replicates.
        return {
            "difference": _finite_or_none(point),
            "lower": None,
            "upper": None,
            "defined": 0,
        }
    # Compute the percentile 95 interval over the finite differences.
    lower, upper = np.percentile(finite, [2.5, 97.5])
    # Return the point difference and the interval.
    return {
        "difference": _finite_or_none(point),
        "lower": float(lower),
        "upper": float(upper),
        "defined": int(finite.size),
    }


# Compute paired block-bootstrap differences for one policy A minus policy B.
def paired_block_bootstrap(
    steps,
    labels,
    flags_a,
    flags_b,
    target_precision,
    resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
):
    # Read steps as int64.
    step_values = np.asarray(steps, dtype=np.int64)
    # Read labels as int64.
    label_values = np.asarray(labels, dtype=np.int64)
    # Read A flags as booleans.
    a_values = np.asarray(flags_a, dtype=bool)
    # Read B flags as booleans.
    b_values = np.asarray(flags_b, dtype=bool)
    # Require one-dimensional inputs.
    if not (
        step_values.ndim == label_values.ndim == a_values.ndim == b_values.ndim == 1
    ):
        # Refuse shaped inputs that cannot align with rows.
        raise ValueError("paired bootstrap inputs must be one-dimensional")
    # Require aligned row counts.
    if not (
        step_values.size == label_values.size == a_values.size == b_values.size
    ):
        # Refuse misaligned inputs before indexing.
        raise ValueError("paired bootstrap inputs must have equal lengths")
    # Start the result mapping for both block widths.
    result = {}
    # Walk the primary and sensitivity block widths.
    for block_name, block_size in (
        ("block_24", BLOCK_SIZE),
        ("block_12", SENSITIVITY_BLOCK_SIZE),
    ):
        # Build per-block statistics for both policies.
        stats = _block_stats(
            step_values, label_values, a_values, b_values, int(block_size)
        )
        # Read the observed block count.
        block_count = int(stats["rows"].size)
        # Compute the full-data point difference as one aggregated block.
        point = _difference_arrays(
            np.array([stats["rows"].sum()], dtype=np.float64),
            np.array([stats["positives"].sum()], dtype=np.float64),
            np.array([stats["flagged_a"].sum()], dtype=np.float64),
            np.array([stats["true_a"].sum()], dtype=np.float64),
            np.array([stats["flagged_b"].sum()], dtype=np.float64),
            np.array([stats["true_b"].sum()], dtype=np.float64),
            float(target_precision),
        )
        # Return undefined intervals when there is no block to resample.
        if block_count == 0:
            # Build undefined intervals for every metric.
            result[block_name] = {
                metric: _metric_entry(point[metric][0], np.empty(0))
                for metric in PAIRED_METRIC_KEYS
            }
            # Continue to the next block width.
            continue
        # Seed the generator so the paired bootstrap is deterministic.
        rng = np.random.default_rng(int(seed))
        # Draw whole-block indices once for both policies.
        draws = rng.integers(0, block_count, size=(int(resamples), block_count))
        # Sum the shared sampled rows.
        sampled_rows = stats["rows"][draws].sum(axis=1)
        # Sum the shared sampled positives.
        sampled_positives = stats["positives"][draws].sum(axis=1)
        # Sum A flags over the same sampled blocks.
        sampled_flagged_a = stats["flagged_a"][draws].sum(axis=1)
        # Sum A true positives over the same sampled blocks.
        sampled_true_a = stats["true_a"][draws].sum(axis=1)
        # Sum B flags over the same sampled blocks.
        sampled_flagged_b = stats["flagged_b"][draws].sum(axis=1)
        # Sum B true positives over the same sampled blocks.
        sampled_true_b = stats["true_b"][draws].sum(axis=1)
        # Compute replicate A-minus-B differences from the shared draws.
        replicates = _difference_arrays(
            sampled_rows,
            sampled_positives,
            sampled_flagged_a,
            sampled_true_a,
            sampled_flagged_b,
            sampled_true_b,
            float(target_precision),
        )
        # Build one interval entry per metric.
        result[block_name] = {
            metric: _metric_entry(point[metric][0], replicates[metric])
            for metric in PAIRED_METRIC_KEYS
        }
    # Return both block-width paired mappings.
    return result


# Refuse to run when the committed raw results are absent.
def _load_raw_results(raw_results_path):
    # Resolve the raw path.
    raw_path = Path(raw_results_path)
    # Check existence before reading the config or any score file.
    if not raw_path.exists():
        # Explain the missing verification reference.
        raise RuntimeError(
            f"paired analysis refused: {raw_path} is missing"
        )
    # Read the committed raw metrics.
    with raw_path.open("r", encoding="utf-8") as handle:
        # Return the parsed payload.
        return json.load(handle)


# Recompute S1-S3 flags and require exact agreement with the raw metrics.
def _recompute_and_verify(dataset, estimator, combined, entry, raw_entry, verified):
    # Select the evaluation rows exactly as the real run did.
    test_mask = combined["test_mask"]
    # Read evaluation steps in time order.
    steps = combined["step"][test_mask]
    # Read evaluation labels in time order.
    labels = combined["label"][test_mask]
    # Read evaluation scores in time order.
    scores = combined["score"][test_mask]
    # Read the frozen budget.
    budget = float(entry["budget"])
    # Read the frozen target precision.
    target_precision = float(entry["target_precision"])
    # Start the per-policy evaluation flags mapping.
    flags_by_policy = {}
    # Walk every verified policy.
    for policy in VERIFIED_POLICIES:
        # Rebuild the full per-row flags through the real-run function.
        flags = build_policy_flags(
            policy,
            combined,
            budget,
            target_precision,
            float(entry["frozen_threshold"]),
            int(entry["chosen_w"]),
            int(entry["chosen_d"]),
        )
        # Slice the flags to evaluation rows.
        evaluation_flags = flags[test_mask]
        # Recompute the declared metrics from the fixed flags.
        metrics = policy_metrics(
            steps,
            labels,
            scores,
            evaluation_flags,
            budget,
            target_precision,
            block_size=BLOCK_SIZE,
        )
        # Read the recorded metrics for this policy.
        recorded = raw_entry["policies"][policy]
        # Compare every required metric exactly.
        for metric in VERIFIED_METRIC_KEYS:
            # Read the recomputed value.
            recomputed_value = metrics[metric]
            # Read the recorded value.
            recorded_value = recorded[metric]
            # Stop on the first disagreement instead of reporting a partial analysis.
            if recomputed_value != recorded_value:
                # Report the exact disagreement.
                raise RuntimeError(
                    f"paired analysis stopped: {dataset}/{estimator} {policy} "
                    f"{metric} recomputed {recomputed_value!r} != recorded "
                    f"{recorded_value!r}"
                )
            # Record the verified metric for the artifact.
            verified.append(f"{dataset}/{estimator}/{policy}/{metric}")
        # Store the verified evaluation flags.
        flags_by_policy[policy] = evaluation_flags
    # Return the verified flags and the evaluation arrays.
    return flags_by_policy, steps, labels, target_precision


# Build the paired comparisons for one verified dataset/estimator block.
def _build_comparisons(flags_by_policy, steps, labels, target_precision):
    # Start the comparison mapping.
    comparisons = {}
    # Walk every declared pair.
    for pair_name in PAIR_NAMES:
        # Split the pair name into policy A and policy B.
        policy_a, policy_b = pair_name.split("-")
        # Build one labelled comparison entry.
        comparison = {
            "label": POST_HOC_LABEL,
            "policy_a": policy_a,
            "policy_b": policy_b,
        }
        # Add both block-width paired results.
        comparison.update(
            paired_block_bootstrap(
                steps,
                labels,
                flags_by_policy[policy_a],
                flags_by_policy[policy_b],
                target_precision,
            )
        )
        # Store the comparison.
        comparisons[pair_name] = comparison
    # Return the comparison mapping.
    return comparisons


# Run the declared post-hoc paired analysis against the committed raw metrics.
def run_paired(
    raw_results_path=RAW_RESULTS_PATH,
    artifact_dir=ARTIFACT_DIR,
    config_path=CONFIG_PATH,
    validation_dir=ARTIFACT_DIR,
):
    # Resolve the raw verification reference.
    raw_path = Path(raw_results_path)
    # Load the raw metrics first; a missing file refuses the run before any score read.
    raw = _load_raw_results(raw_path)
    # Load the frozen parameter config.
    config = load_config(config_path)
    # Start the dataset/estimator result mapping.
    datasets = {}
    # Start the verified metric list.
    verified = []
    # Start the notes list.
    notes = [
        "Recomputed S1/S2/S3 precision, recall, and alert rate matched docs/policy-results-raw.json exactly.",
        "Paired bootstrap resamples whole blocks once and applies the same draws to both policies.",
        "TEST_RUN_DONE was not created or modified by this analysis.",
    ]
    # Walk each configured dataset except the Model B copy mapping.
    for dataset, estimators in config.items():
        # Skip the copy mapping, which is not a dataset.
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
            # Resolve the validation score path used by the real run.
            validation_path = (
                Path(validation_dir)
                / f"validation_scores_{dataset}_{estimator}.npz"
            )
            # Resolve the saved evaluation score path.
            evaluation_path = test_score_path(dataset, estimator)
            # Combine the separate files by origin.
            combined = combine_score_files(validation_path, evaluation_path)
            # Require the recorded entry before comparing anything.
            raw_entry = raw["datasets"][dataset][estimator]
            # Recompute and verify the three deployable policies.
            flags_by_policy, steps, labels, target_precision = _recompute_and_verify(
                dataset, estimator, combined, entry, raw_entry, verified
            )
            # Store the labelled paired comparison entry.
            datasets[dataset][estimator] = {
                "label": POST_HOC_LABEL,
                "budget": float(entry["budget"]),
                "target_precision": target_precision,
                "frozen_threshold": float(entry["frozen_threshold"]),
                "chosen_w": int(entry["chosen_w"]),
                "chosen_d": int(entry["chosen_d"]),
                "comparisons": _build_comparisons(
                    flags_by_policy, steps, labels, target_precision
                ),
            }
    # Build Model B operating points from the in-train aggregates.
    model_b_entries, model_b_notes = model_b_operating_points(config)
    # Append the Model B notes.
    notes.extend(model_b_notes)
    # Add Model B comparisons when its operating point exists.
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
            # Require the recorded Model B entry before comparing anything.
            raw_entry = raw["datasets"]["model_b"][estimator]
            # Recompute and verify the three deployable policies.
            flags_by_policy, steps, labels, target_precision = _recompute_and_verify(
                dataset="model_b",
                estimator=estimator,
                combined=combined,
                entry=entry,
                raw_entry=raw_entry,
                verified=verified,
            )
            # Store the labelled paired comparison entry.
            datasets["model_b"][estimator] = {
                "label": POST_HOC_LABEL,
                "budget": float(entry["budget"]),
                "target_precision": target_precision,
                "frozen_threshold": float(entry["frozen_threshold"]),
                "chosen_w": int(entry["chosen_w"]),
                "chosen_d": int(entry["chosen_d"]),
                "comparisons": _build_comparisons(
                    flags_by_policy, steps, labels, target_precision
                ),
            }
    # Build the declared paired payload.
    payload = {
        "mode": "paired",
        "label": POST_HOC_LABEL,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_sha256(config_path),
        "git_head": git_head(),
        "raw_results_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "bootstrap_resamples": int(BOOTSTRAP_RESAMPLES),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
        "block_size": int(BLOCK_SIZE),
        "sensitivity_block_size": int(SENSITIVITY_BLOCK_SIZE),
        "verified_metric_count": len(verified),
        "verified_metrics": verified,
        "datasets": datasets,
        "notes": notes,
    }
    # Write the paired artifact under the requested artifact directory.
    _write_json(Path(artifact_dir) / "paired_results.json", payload)
    # Return the payload for printing.
    return payload


# Format one interval for the compact console table.
def _format_interval(entry):
    # Show the undefined case explicitly.
    if entry["lower"] is None or entry["upper"] is None:
        # Report that no replicate was defined.
        return f"n/a ({entry['defined']})"
    # Format the percentile bounds and defined replicate count.
    return f"[{entry['lower']:.6f}, {entry['upper']:.6f}] ({entry['defined']})"


# Print one compact paired table for every dataset/estimator block.
def _print_paired_tables(payload):
    # Print the required post-hoc label once.
    print(payload["label"])
    # Walk each dataset and estimator in the payload.
    for dataset, estimators in payload["datasets"].items():
        # Walk each estimator.
        for estimator, entry in estimators.items():
            # Print the block heading with its frozen operating point.
            print(
                f"\n### {dataset}/{estimator} "
                f"target={entry['target_precision']} budget={entry['budget']}"
            )
            # Print the table header.
            print(
                "| Pair | Metric | Difference | CI 24 | CI 12 |"
            )
            print("|---|---|---:|---|---|")
            # Walk each declared pair.
            for pair_name in PAIR_NAMES:
                # Read the comparison entry.
                comparison = entry["comparisons"][pair_name]
                # Walk each paired metric.
                for metric in PAIRED_METRIC_KEYS:
                    # Read the primary-block entry.
                    primary = comparison["block_24"][metric]
                    # Read the sensitivity-block entry.
                    sensitivity = comparison["block_12"][metric]
                    # Print the metric row.
                    print(
                        f"| {pair_name} | {metric} | "
                        f"{primary['difference']} | "
                        f"{_format_interval(primary)} | "
                        f"{_format_interval(sensitivity)} |"
                    )


# Parse the required switch and run the paired analysis.
def main(argv=None):
    # Build the command-line parser.
    parser = argparse.ArgumentParser(
        description="Run the declared post-hoc paired policy analysis."
    )
    # Require the explicit paired switch.
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Required switch that selects the post-hoc paired analysis.",
    )
    # Parse the arguments.
    args = parser.parse_args(argv)
    # Refuse to run without the declared mode switch.
    if not args.paired:
        # Report the required switch.
        parser.error("--paired is required")
    # Run the paired analysis.
    payload = run_paired()
    # Print the compact tables.
    _print_paired_tables(payload)


# Execute the paired runner when invoked as a module.
if __name__ == "__main__":
    # Run the command-line entry point.
    main()
