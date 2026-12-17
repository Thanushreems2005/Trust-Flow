# Purpose: Tune S2 window W and S3 delay D on validation scores and freeze the chosen parameters before any evaluation use.
# Inputs: The four validation score npz files under artifacts/policy_study/ and the frozen validation thresholds and recorded validation precision in models/model_a/final_results.json and models/ieee_cis/primary/dev_result.json (read only).
# Outputs: artifacts/policy_study/tuning_validation.json and configs/policy_frozen_params.json; both are derived from validation scores only.
# How to run: .venv\Scripts\python.exe -m src.policy.step02_tune_validation
# Used by: the frozen policy parameters consumed by P4 and documented in docs/policy-tuning-results.md.

# Read the frozen result JSON files that hold validation thresholds and recorded precision.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Load validation score arrays and perform numeric comparisons.
import numpy as np

# Reuse the immutable policy rules and metrics from the P2 strategy module.
from src.policy.strategies import (
    # Build causal S2 thresholds from trailing past scores.
    alert_budget_thresholds,
    # Count validation blocks with no alert.
    count_zero_alert_blocks,
    # Build delayed-label S3 thresholds at 24-step block starts.
    delayed_recalibration_thresholds,
    # Compute precision at the scalar frozen threshold.
    precision_at_threshold,
    # Convert precision into the primary gap and count zero-alert NaN as zero.
    primary_gap,
)

# Resolve the repository root as two levels above src/policy/step02_tune_validation.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Locate the validation score files written by P1a.
VALIDATION_DIR = REPO_ROOT / "artifacts" / "policy_study"

# Locate the frozen Model A validation results.
MODEL_A_RESULTS_PATH = REPO_ROOT / "models" / "model_a" / "final_results.json"

# Locate the frozen IEEE-CIS primary validation results.
IEEE_PRIMARY_RESULTS_PATH = REPO_ROOT / "models" / "ieee_cis" / "primary" / "dev_result.json"

# Write the full tuning grid and diagnostics to the gitignored policy-study artifact folder.
DEFAULT_TUNING_OUTPUT_PATH = VALIDATION_DIR / "tuning_validation.json"

# Write the small committed frozen parameter file under configs/.
DEFAULT_FROZEN_CONFIG_PATH = REPO_ROOT / "configs" / "policy_frozen_params.json"

# Fix the frozen S2 candidate window sizes.
W_GRID = (24, 48, 168)

# Fix the frozen S3 candidate label delays.
D_GRID = (24, 72)

# Fix the frozen history minimum used by both strategies.
DEFAULT_MIN_HISTORY = 500

# Fix the frozen S3 positive minimum.
DEFAULT_MIN_POSITIVES = 20

# Fix the frozen 24-step block width.
DEFAULT_BLOCK_SIZE = 24

# Fix the tolerated difference between computed and recorded validation metrics.
DEFAULT_TOLERANCE = 1e-4

# Fix the dataset-to-estimator scope for the tuner.
DATASET_ESTIMATORS = {
    # Tune both Model A estimators.
    "model_a": ("xgboost", "logistic"),
    # Tune both IEEE-CIS primary estimators.
    "ieee_cis_primary": ("xgboost", "logistic"),
}

# Map each dataset to the frozen result file that records its validation operating point.
DATASET_RESULTS_PATHS = {
    # Model A records its estimators under final_results.json.
    "model_a": MODEL_A_RESULTS_PATH,
    # IEEE-CIS primary records its estimators under the frozen block of dev_result.json.
    "ieee_cis_primary": IEEE_PRIMARY_RESULTS_PATH,
}

# Keep only the parameter fields allowed in the committed frozen configuration.
FROZEN_PARAMETER_FIELDS = (
    "chosen_w",
    "chosen_d",
    "frozen_threshold",
    "budget",
    "target_precision",
)


# Load one validation npz and sort rows by (step, event_sequence).
def load_validation_arrays(validation_path):
    # Open the compressed npz read-only without pickle support.
    with np.load(validation_path, allow_pickle=False) as data:
        # Read the join key used for deterministic ordering within a step.
        event_sequence = np.asarray(data["event_sequence"], dtype=np.int64)
        # Read the stored hour step.
        steps = np.asarray(data["step"], dtype=np.int64)
        # Read the binary validation labels.
        labels = np.asarray(data["label"], dtype=np.int64)
        # Read the validation scores.
        scores = np.asarray(data["score"], dtype=np.float64)
    # Require all arrays to align one-to-one before sorting.
    if not (steps.size == labels.size == scores.size == event_sequence.size):
        # Refuse a malformed validation file.
        raise ValueError("validation npz arrays must have equal lengths")
    # Require the rows to be one-dimensional.
    if not (
        steps.ndim == labels.ndim == scores.ndim == event_sequence.ndim == 1
    ):
        # Refuse shaped arrays that cannot align with rows.
        raise ValueError("validation npz arrays must be one-dimensional")
    # Sort by step first and event sequence second.
    order = np.lexsort((event_sequence, steps))
    # Return the sorted aligned arrays.
    return steps[order], labels[order], scores[order]


# Compute budget and target precision at the frozen threshold and verify recorded values.
def check_operating_point(
    labels,
    scores,
    frozen_threshold,
    recorded_precision,
    recorded_budget,
    tolerance=DEFAULT_TOLERANCE,
):
    # Read labels as int64.
    label_values = np.asarray(labels, dtype=np.int64)
    # Read scores as float64.
    score_values = np.asarray(scores, dtype=np.float64)
    # Require aligned one-dimensional arrays.
    if label_values.ndim != 1 or label_values.shape != score_values.shape:
        # Refuse misaligned operating-point inputs.
        raise ValueError("labels and scores must be aligned 1D arrays")
    # Require at least one validation row.
    if label_values.size == 0:
        # Refuse an empty operating-point pool.
        raise ValueError("operating point requires at least one validation row")
    # Flag validation rows at or above the frozen threshold.
    flagged = score_values >= float(frozen_threshold)
    # Compute the budget as the share of flagged validation rows.
    budget = float(flagged.sum()) / float(label_values.size)
    # Compute target precision using the frozen strategy metric.
    target_precision = float(
        precision_at_threshold(label_values, score_values, float(frozen_threshold))
    )
    # Require the computed precision to agree with the recorded precision.
    if not abs(target_precision - float(recorded_precision)) <= float(tolerance):
        # Report both values so a mismatched validation file is visible.
        raise ValueError(
            "validation target precision differs from recorded value: "
            f"computed={target_precision} recorded={recorded_precision}"
        )
    # Require the computed budget to agree with the recorded budget.
    if not abs(budget - float(recorded_budget)) <= float(tolerance):
        # Report both values so a mismatched validation file is visible.
        raise ValueError(
            "validation budget differs from recorded value: "
            f"computed={budget} recorded={recorded_budget}"
        )
    # Return the verified operating point.
    return {"budget": budget, "target_precision": target_precision}


# Compute precision from per-row flags, returning NaN when nothing is flagged.
def _precision_from_flags(labels, flags):
    # Count the flagged rows.
    flagged_count = int(flags.sum())
    # Return NaN for zero alerts to match the frozen metric rule.
    if flagged_count == 0:
        # Signal an undefined precision.
        return float("nan")
    # Return TP / (TP + FP) over flagged rows.
    return float(labels[flags].mean())


# Summarize one candidate grid point as primary gap and zero-alert block count.
def _grid_entry(steps, labels, scores, flags, target_precision, block_size):
    # Compute policy precision from its own per-row flags.
    precision = _precision_from_flags(labels, flags)
    # Compute the primary gap, counting a zero-alert NaN as precision zero.
    gap = float(primary_gap(precision, float(target_precision)))
    # Count 24-step blocks with no alert.
    zero_alert_blocks = int(
        count_zero_alert_blocks(steps, flags, block_size=int(block_size))
    )
    # Return only the required summary fields.
    return {"gap": gap, "zero_alert_blocks": zero_alert_blocks}


# Evaluate every S2 W candidate on the validation stream.
def evaluate_w_grid(
    steps,
    labels,
    scores,
    budget,
    target_precision,
    frozen_threshold,
    w_grid=W_GRID,
    min_history=DEFAULT_MIN_HISTORY,
    block_size=DEFAULT_BLOCK_SIZE,
):
    # Start an ordered mapping keyed by string window size for JSON output.
    results = {}
    # Walk each candidate W in ascending order.
    for w in w_grid:
        # Compute the causal per-row S2 thresholds for this W.
        thresholds = alert_budget_thresholds(
            steps,
            scores,
            float(budget),
            int(w),
            float(frozen_threshold),
            min_history=int(min_history),
        )
        # Apply the at-or-above alert decision per row.
        flags = scores >= thresholds
        # Summarize precision gap and zero-alert blocks for this W.
        results[str(int(w))] = _grid_entry(
            steps, labels, scores, flags, float(target_precision), int(block_size)
        )
    # Return the S2 grid mapping.
    return results


# Evaluate every S3 D candidate on the validation stream.
def evaluate_d_grid(
    steps,
    labels,
    scores,
    target_precision,
    frozen_threshold,
    d_grid=D_GRID,
    min_history=DEFAULT_MIN_HISTORY,
    min_positives=DEFAULT_MIN_POSITIVES,
    block_size=DEFAULT_BLOCK_SIZE,
):
    # Start an ordered mapping keyed by string delay for JSON output.
    results = {}
    # Walk each candidate D in ascending order.
    for d in d_grid:
        # Compute the delayed-label per-row S3 thresholds for this D.
        thresholds = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            int(d),
            float(target_precision),
            float(frozen_threshold),
            min_history=int(min_history),
            min_positives=int(min_positives),
            block_size=int(block_size),
        )
        # Apply the at-or-above alert decision per row.
        flags = scores >= thresholds
        # Summarize precision gap and zero-alert blocks for this D.
        results[str(int(d))] = _grid_entry(
            steps, labels, scores, flags, float(target_precision), int(block_size)
        )
    # Return the S3 grid mapping.
    return results


# Choose the parameter with the smallest gap and prefer the larger value on ties.
def select_parameter(grid):
    # Require at least one candidate to choose from.
    if not grid:
        # Refuse an empty grid mapping.
        raise ValueError("cannot choose from an empty parameter grid")
    # Track the best (gap, parameter) pair.
    best_gap = None
    # Track the best parameter value.
    best_parameter = None
    # Walk every candidate entry in the grid.
    for parameter_key, entry in grid.items():
        # Convert the string key back to the integer parameter value.
        parameter = int(parameter_key)
        # Read the primary gap for this candidate.
        gap = float(entry["gap"])
        # Prefer a smaller gap, and the larger parameter when gaps tie.
        if (
            best_gap is None
            or gap < best_gap
            or (gap == best_gap and parameter > best_parameter)
        ):
            # Store the improved gap.
            best_gap = gap
            # Store the improved parameter.
            best_parameter = parameter
    # Return the chosen parameter.
    return int(best_parameter)


# Tune both S2 and S3 on one validation score file and verify its operating point.
def tune_estimator(
    validation_path,
    frozen_threshold,
    recorded_precision,
    recorded_budget,
    w_grid=W_GRID,
    d_grid=D_GRID,
    min_history=DEFAULT_MIN_HISTORY,
    min_positives=DEFAULT_MIN_POSITIVES,
    block_size=DEFAULT_BLOCK_SIZE,
    tolerance=DEFAULT_TOLERANCE,
):
    # Load and sort the validation rows by step and event sequence.
    steps, labels, scores = load_validation_arrays(validation_path)
    # Verify and compute budget and target precision at the frozen threshold.
    operating_point = check_operating_point(
        labels,
        scores,
        float(frozen_threshold),
        float(recorded_precision),
        float(recorded_budget),
        tolerance=float(tolerance),
    )
    # Read the verified budget.
    budget = float(operating_point["budget"])
    # Read the verified target precision.
    target_precision = float(operating_point["target_precision"])
    # Evaluate every candidate W for S2.
    w_results = evaluate_w_grid(
        steps,
        labels,
        scores,
        budget,
        target_precision,
        float(frozen_threshold),
        w_grid=w_grid,
        min_history=int(min_history),
        block_size=int(block_size),
    )
    # Evaluate every candidate D for S3.
    d_results = evaluate_d_grid(
        steps,
        labels,
        scores,
        target_precision,
        float(frozen_threshold),
        d_grid=d_grid,
        min_history=int(min_history),
        min_positives=int(min_positives),
        block_size=int(block_size),
    )
    # Choose the S2 W with the smallest gap and larger-W tie-break.
    chosen_w = select_parameter(w_results)
    # Choose the S3 D with the smallest gap and larger-D tie-break.
    chosen_d = select_parameter(d_results)
    # Return the frozen parameter result for this dataset and estimator.
    return {
        "chosen_w": int(chosen_w),
        "chosen_d": int(chosen_d),
        "frozen_threshold": float(frozen_threshold),
        "budget": budget,
        "target_precision": target_precision,
        "grid": {"w": w_results, "d": d_results},
    }


# Read the frozen threshold, recorded precision, and recorded budget from one JSON result.
def read_recorded_metrics(results, dataset, estimator):
    # Select the dataset-specific estimator block.
    if dataset == "model_a":
        # Model A stores estimator entries under estimators.
        entry = results["estimators"][estimator]
    elif dataset == "ieee_cis_primary":
        # IEEE-CIS primary stores frozen estimator entries under frozen.
        entry = results["frozen"][estimator]
    else:
        # Refuse an unknown dataset key.
        raise KeyError(f"unknown dataset for tuning: {dataset}")
    # Read the frozen validation threshold recorded for this estimator.
    frozen_threshold = float(entry["threshold"])
    # Read the validation metrics block.
    metrics = entry["validation_metrics"]
    # Read the recorded precision at the frozen threshold.
    recorded_precision = float(metrics["precision_at_threshold"])
    # Recover the recorded budget from the recorded flagged and total counts.
    recorded_budget = float(
        (int(metrics["tp"]) + int(metrics["fp"])) / int(metrics["rows"])
    )
    # Return the three recorded operating values.
    return frozen_threshold, recorded_precision, recorded_budget


# Build the committed frozen config from tuning results, keeping only allowed fields.
def build_frozen_parameters(tuning_results):
    # Start the frozen config mapping.
    frozen = {}
    # Walk each dataset in the tuning results.
    for dataset, estimators in tuning_results.items():
        # Start this dataset's estimator mapping.
        frozen[dataset] = {}
        # Walk each estimator in the dataset.
        for estimator, result in estimators.items():
            # Copy only the five allowed parameter fields.
            frozen[dataset][estimator] = {
                field: result[field] for field in FROZEN_PARAMETER_FIELDS
            }
    # Record the Model B copy mapping when Model A choices exist.
    if "model_a" in tuning_results:
        # Start the copy mapping by estimator.
        frozen["model_b_copy"] = {}
        # Walk each tuned Model A estimator.
        for estimator, result in tuning_results["model_a"].items():
            # Record the source and copied W/D values for this estimator.
            frozen["model_b_copy"][estimator] = {
                "source_dataset": "model_a",
                "source_estimator": estimator,
                "chosen_w": result["chosen_w"],
                "chosen_d": result["chosen_d"],
            }
    # Return the small frozen parameter document.
    return frozen


# Write one JSON document with stable key ordering and a trailing newline.
def _write_json(path, payload):
    # Convert the output path to a Path object.
    output_path = Path(path)
    # Create parent directories when they do not exist yet.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Open the file with UTF-8 text encoding.
    with output_path.open("w", encoding="utf-8") as handle:
        # Write formatted JSON so the frozen record is reviewable.
        json.dump(payload, handle, indent=2, sort_keys=True)
        # End the file with one newline.
        handle.write("\n")


# Write the tuning artifact and the frozen parameter config.
def write_tuning_outputs(tuning_results, tuning_output_path, frozen_config_path):
    # Write the full grid and diagnostics to the gitignored artifact path.
    _write_json(tuning_output_path, tuning_results)
    # Build the small frozen config containing only allowed fields and copy mapping.
    frozen = build_frozen_parameters(tuning_results)
    # Write the committed frozen parameter document.
    _write_json(frozen_config_path, frozen)


# Load the frozen result JSON files and tune the four in-scope dataset/estimator pairs.
def run_validation_tuning():
    # Start the nested dataset/estimator results mapping.
    tuning_results = {}
    # Walk each in-scope dataset.
    for dataset, estimators in DATASET_ESTIMATORS.items():
        # Read the dataset's frozen result JSON.
        results_path = DATASET_RESULTS_PATHS[dataset]
        # Open the result JSON read-only.
        with Path(results_path).open("r", encoding="utf-8") as handle:
            # Parse the frozen validation thresholds and recorded metrics.
            results_json = json.load(handle)
        # Start the dataset's estimator mapping.
        tuning_results[dataset] = {}
        # Walk each in-scope estimator.
        for estimator in estimators:
            # Resolve the validation score file produced by P1a.
            validation_path = (
                VALIDATION_DIR / f"validation_scores_{dataset}_{estimator}.npz"
            )
            # Read the recorded threshold, precision, and budget.
            frozen_threshold, recorded_precision, recorded_budget = (
                read_recorded_metrics(results_json, dataset, estimator)
            )
            # Tune S2 and S3 on validation rows only.
            result = tune_estimator(
                validation_path,
                frozen_threshold,
                recorded_precision,
                recorded_budget,
            )
            # Store the tuned result for this dataset and estimator.
            tuning_results[dataset][estimator] = result
    # Write the artifact JSON and the committed frozen config.
    write_tuning_outputs(
        tuning_results, DEFAULT_TUNING_OUTPUT_PATH, DEFAULT_FROZEN_CONFIG_PATH
    )
    # Return the full tuning results for printed command output.
    return tuning_results


# Print the full grid and chosen values for the command record.
def _print_summary(tuning_results):
    # Walk each dataset and estimator result.
    for dataset, estimators in tuning_results.items():
        # Walk each tuned estimator.
        for estimator, result in estimators.items():
            # Print the dataset, estimator, and chosen parameters.
            print(
                f"{dataset}/{estimator}: chosen_w={result['chosen_w']} "
                f"chosen_d={result['chosen_d']} frozen={result['frozen_threshold']} "
                f"budget={result['budget']} target={result['target_precision']}"
            )
            # Walk each axis of the parameter grid.
            for axis in ("w", "d"):
                # Walk each candidate in order.
                for parameter, entry in result["grid"][axis].items():
                    # Print the parameter, gap, and zero-alert block count.
                    print(
                        f"  {axis.upper()}={parameter} gap={entry['gap']} "
                        f"zero_alert_blocks={entry['zero_alert_blocks']}"
                    )


# Run the command-line tuner and print the results.
def main():
    # Tune and write both output files.
    tuning_results = run_validation_tuning()
    # Print the full grid and chosen values.
    _print_summary(tuning_results)


# Execute the tuner when invoked as a module.
if __name__ == "__main__":
    # Run the validation tuning command.
    main()
