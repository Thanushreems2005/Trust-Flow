# Purpose: Define the failing-first contract for the P3 validation parameter tuner.
# Inputs: Toy npz score files, toy recorded metrics, and temporary output paths only; no real score, data, model, or test file is read.
# Outputs: Unittest pass/fail results for S2/S3 selection, tie-breaks, operating-point checks, source guard, and JSON schema.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_tuning -v
# Used by: the P3 implementation in src/policy/step02_tune_validation.py and the study rounds P4-P5.

# Read the generated JSON outputs in temporary directories.
import json

# Use temporary directories so tests never write inside artifacts/, configs/, data/, or models/.
import tempfile

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Resolve source and temporary paths without hard-coding a machine-specific location.
from pathlib import Path

# Build toy score arrays and toy validation streams without touching real score files.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.policy.step02_tune_validation import (
    # Check computed budget and target precision against recorded values.
    check_operating_point,
    # Tune S2 and S3 on one toy validation score file.
    tune_estimator,
    # Write the tuning artifact and frozen parameter config.
    write_tuning_outputs,
)


# Write a toy validation npz with the exact columns the tuner needs.
def _write_toy_npz(path, steps, scores, labels):
    # Use an ascending original row key so sorting by step is exercised.
    event_sequence = np.arange(len(steps), dtype=np.int64)
    # Save only the toy arrays into the temporary npz file.
    np.savez(
        path,
        event_sequence=event_sequence,
        step=np.asarray(steps, dtype=np.int64),
        label=np.asarray(labels, dtype=np.int64),
        score=np.asarray(scores, dtype=np.float64),
    )


# Compute the recorded operating point directly from toy arrays, independent of the module.
def _recorded_values(scores, labels, frozen_threshold):
    # Flag toy scores at or above the frozen threshold.
    flagged = scores >= frozen_threshold
    # Compute the budget as the share of flagged rows.
    budget = float(flagged.mean())
    # Compute precision over the flagged rows.
    target_precision = float(labels[flagged].mean())
    # Return both recorded quantities.
    return budget, target_precision


# Build the deterministic toy drift stream that makes all W and D gaps distinct.
def _drift_arrays():
    # Fix the generator seed so the expected choices are reproducible.
    rng = np.random.default_rng(0)
    # Put 20 rows in each of 200 steps so the 168-step window has enough span.
    steps = np.repeat(np.arange(1, 201, dtype=np.int64), 20)
    # Draw base scores uniformly.
    scores = rng.random(steps.size)
    # Shift scores upward from step 100 onward.
    scores = np.clip(scores + np.where(steps >= 100, 0.25, 0.0), 0.0, 1.0)
    # Make labels more likely for higher scores and after the shift.
    probabilities = np.clip(
        0.02 + 0.25 * scores + np.where(steps >= 100, 0.03, 0.0), 0.0, 1.0
    )
    # Draw binary labels from those probabilities.
    labels = (rng.random(steps.size) < probabilities).astype(np.int64)
    # Return the aligned toy arrays.
    return steps, scores, labels


# Build a one-step toy stream where every policy falls back to the frozen threshold.
def _tie_arrays():
    # Put every row in step 1 so no past history exists.
    steps = np.ones(20, dtype=np.int64)
    # Spread scores from 0.1 to 0.9 so some rows are flagged.
    scores = np.linspace(0.1, 0.9, 20)
    # Alternate labels so the frozen precision is 0.5 and positives are below 20.
    labels = (np.arange(20, dtype=np.int64) % 2).astype(np.int64)
    # Return the aligned toy arrays.
    return steps, scores, labels


# Cover parameter selection and ties.
class ParameterSelectionTests(unittest.TestCase):
    # Require S2 to choose the W with the smallest primary gap.
    def test_picks_w_with_smallest_primary_gap(self):
        # Create a temporary directory for the toy npz.
        with tempfile.TemporaryDirectory() as tmp:
            # Build the deterministic drift stream.
            steps, scores, labels = _drift_arrays()
            # Write the toy score file.
            path = Path(tmp) / "toy_validation.npz"
            # Save the toy arrays.
            _write_toy_npz(path, steps, scores, labels)
            # Compute the recorded operating point from the toy stream.
            budget, target_precision = _recorded_values(scores, labels, 0.5)
            # Tune S2 and S3 on the toy file.
            result = tune_estimator(
                path,
                frozen_threshold=0.5,
                recorded_precision=target_precision,
                recorded_budget=budget,
            )
            # Require the smallest-gap W from the deterministic toy stream.
            self.assertEqual(result["chosen_w"], 24)
            # Require the computed budget to be carried to the result.
            self.assertAlmostEqual(result["budget"], budget, places=12)
            # Require the computed target precision to be carried to the result.
            self.assertAlmostEqual(result["target_precision"], target_precision, places=12)

    # Require S3 to choose the D with the smallest primary gap.
    def test_picks_d_with_smallest_primary_gap(self):
        # Create a temporary directory for the toy npz.
        with tempfile.TemporaryDirectory() as tmp:
            # Build the deterministic drift stream.
            steps, scores, labels = _drift_arrays()
            # Write the toy score file.
            path = Path(tmp) / "toy_validation.npz"
            # Save the toy arrays.
            _write_toy_npz(path, steps, scores, labels)
            # Compute the recorded operating point from the toy stream.
            budget, target_precision = _recorded_values(scores, labels, 0.5)
            # Tune S2 and S3 on the toy file.
            result = tune_estimator(
                path,
                frozen_threshold=0.5,
                recorded_precision=target_precision,
                recorded_budget=budget,
            )
            # Require the smallest-gap D from the deterministic toy stream.
            self.assertEqual(result["chosen_d"], 24)

    # Require equal gaps to pick the larger W and the larger D.
    def test_ties_pick_larger_w_and_larger_d(self):
        # Create a temporary directory for the toy npz.
        with tempfile.TemporaryDirectory() as tmp:
            # Build the one-step toy stream where every grid point uses the frozen threshold.
            steps, scores, labels = _tie_arrays()
            # Write the toy score file.
            path = Path(tmp) / "toy_validation.npz"
            # Save the toy arrays.
            _write_toy_npz(path, steps, scores, labels)
            # Compute the recorded operating point from the toy stream.
            budget, target_precision = _recorded_values(scores, labels, 0.5)
            # Tune S2 and S3 on the toy file.
            result = tune_estimator(
                path,
                frozen_threshold=0.5,
                recorded_precision=target_precision,
                recorded_budget=budget,
            )
            # Require the larger W after an exact gap tie.
            self.assertEqual(result["chosen_w"], 168)
            # Require the larger D after an exact gap tie.
            self.assertEqual(result["chosen_d"], 72)
            # Require all S2 grid gaps to tie at zero.
            self.assertEqual(
                {entry["gap"] for entry in result["grid"]["w"].values()}, {0.0}
            )
            # Require all S3 grid gaps to tie at zero.
            self.assertEqual(
                {entry["gap"] for entry in result["grid"]["d"].values()}, {0.0}
            )


# Cover the recorded operating-point guard.
class OperatingPointTests(unittest.TestCase):
    # Require computed budget and precision to match recorded values within 1e-4.
    def test_computed_operating_point_must_match_recorded_values(self):
        # Build five rows with known frozen-threshold outcomes.
        labels = np.array([1, 0, 1, 0, 0], dtype=np.int64)
        # Flag the first two rows at the 0.75 frozen threshold.
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float64)
        # Require exactly matching recorded values to pass and return the computed point.
        point = check_operating_point(
            labels,
            scores,
            frozen_threshold=0.75,
            recorded_precision=0.5,
            recorded_budget=0.4,
            tolerance=1e-4,
        )
        # Require the computed budget to equal two of five rows.
        self.assertAlmostEqual(point["budget"], 0.4)
        # Require the computed precision to equal one of two flagged rows.
        self.assertAlmostEqual(point["target_precision"], 0.5)
        # Accept a recorded value inside the 1e-4 tolerance.
        within = check_operating_point(
            labels,
            scores,
            frozen_threshold=0.75,
            recorded_precision=0.50005,
            recorded_budget=0.40005,
            tolerance=1e-4,
        )
        # Require the returned point to stay the computed value.
        self.assertAlmostEqual(within["target_precision"], 0.5)
        # Reject a recorded precision outside tolerance.
        with self.assertRaises(ValueError):
            check_operating_point(
                labels,
                scores,
                frozen_threshold=0.75,
                recorded_precision=0.51,
                recorded_budget=0.4,
                tolerance=1e-4,
            )
        # Reject a recorded budget outside tolerance.
        with self.assertRaises(ValueError):
            check_operating_point(
                labels,
                scores,
                frozen_threshold=0.75,
                recorded_precision=0.5,
                recorded_budget=0.41,
                tolerance=1e-4,
            )


# Cover the source guard and output schema.
class OutputContractTests(unittest.TestCase):
    # Require the tuner source to avoid the forbidden score-file suffix text.
    def test_script_source_contains_forbidden_name(self):
        # Resolve the repository root as one level above this test file.
        repo_root = Path(__file__).resolve().parents[1]
        # Read the tuner source without importing any real score file.
        source = (repo_root / "src" / "policy" / "step02_tune_validation.py").read_text(
            encoding="utf-8"
        )
        # Require the forbidden substring to be absent.
        self.assertNotIn("test_scores", source)

    # Require output JSON keys and the frozen config contract.
    def test_output_json_has_dataset_estimator_keys_and_full_grid(self):
        # Create a temporary directory for inputs and outputs.
        with tempfile.TemporaryDirectory() as tmp:
            # Build the tiny tie stream to keep this schema test fast.
            steps, scores, labels = _tie_arrays()
            # Write the toy score file.
            input_path = Path(tmp) / "toy_validation.npz"
            # Save the toy arrays.
            _write_toy_npz(input_path, steps, scores, labels)
            # Compute the recorded operating point from the toy stream.
            budget, target_precision = _recorded_values(scores, labels, 0.5)
            # Tune one toy estimator.
            result = tune_estimator(
                input_path,
                frozen_threshold=0.5,
                recorded_precision=target_precision,
                recorded_budget=budget,
            )
            # Wrap the result in the dataset/estimator mapping used by real runs.
            results = {"model_a": {"xgboost": result}}
            # Set the tuning artifact path.
            tuning_path = Path(tmp) / "tuning_validation.json"
            # Set the frozen config path.
            config_path = Path(tmp) / "policy_frozen_params.json"
            # Write both temporary outputs.
            write_tuning_outputs(results, tuning_path, config_path)
            # Read back the tuning JSON.
            payload = json.loads(tuning_path.read_text(encoding="utf-8"))
            # Select the dataset/estimator entry.
            entry = payload["model_a"]["xgboost"]
            # Require every reported key for a dataset/estimator entry.
            for key in (
                "chosen_w",
                "chosen_d",
                "frozen_threshold",
                "budget",
                "target_precision",
                "grid",
            ):
                # Check the key is present.
                self.assertIn(key, entry)
            # Require all three W grid points keyed as strings.
            self.assertEqual(set(entry["grid"]["w"]), {"24", "48", "168"})
            # Require both D grid points keyed as strings.
            self.assertEqual(set(entry["grid"]["d"]), {"24", "72"})
            # Require every grid entry to carry a gap and zero-alert block count.
            for axis in ("w", "d"):
                # Walk each parameter entry on the axis.
                for grid_entry in entry["grid"][axis].values():
                    # Require the gap field.
                    self.assertIn("gap", grid_entry)
                    # Require the zero-alert block count field.
                    self.assertIn("zero_alert_blocks", grid_entry)
            # Read back the frozen config.
            config = json.loads(config_path.read_text(encoding="utf-8"))
            # Require the frozen config to keep only the five allowed parameter fields.
            self.assertEqual(
                set(config["model_a"]["xgboost"]),
                {
                    "chosen_w",
                    "chosen_d",
                    "frozen_threshold",
                    "budget",
                    "target_precision",
                },
            )
            # Require the Model B copy mapping to point at the Model A choice.
            self.assertEqual(
                config["model_b_copy"]["xgboost"]["source_dataset"], "model_a"
            )
            # Require the copied values to match the chosen Model A estimator.
            self.assertEqual(
                config["model_b_copy"]["xgboost"]["chosen_w"], result["chosen_w"]
            )
            # Require the copied D value to match too.
            self.assertEqual(
                config["model_b_copy"]["xgboost"]["chosen_d"], result["chosen_d"]
            )


# Guard the direct test entry point.
if __name__ == "__main__":
    # Run every test in this module.
    unittest.main()
