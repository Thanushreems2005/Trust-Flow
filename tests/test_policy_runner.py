# Purpose: Define the failing-first contract for the P4a policy test runner and its dry-run path.
# Inputs: Toy validation/test npz files, toy frozen configs, and temporary output directories only; no real evaluation score file is opened.
# Outputs: Unittest pass/fail results for file-origin slicing, causal history, real-run locks, dry-run safety, JSON schema, and bootstrap determinism.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_runner -v
# Used by: the P4a implementation in src/policy/step03_run_test.py and the later single real policy run.

# Hash the toy config file to verify the recorded digest.
import hashlib

# Read and validate the dry-run JSON output.
import json

# Read the current git HEAD for the provenance assertion.
import subprocess

# Use temporary directories so tests never write inside artifacts/, data/, or models/.
import tempfile

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Patch the score-file opener to prove dry-run never opens an evaluation score path.
from unittest import mock

# Resolve repository and temporary paths without hard-coding a machine-specific location.
from pathlib import Path

# Build toy score arrays without opening any real score file.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.policy.step03_run_test import (
    # Declared JSON key sets.
    DATASET_ENTRY_KEYS,
    INTERVAL_KEYS,
    POLICY_ENTRY_KEYS,
    RESULT_TOP_LEVEL_KEYS,
    SENSITIVITY_ENTRY_KEYS,
    TIER_ENTRY_KEYS,
    # Build S2 test-row thresholds from combined validation and test history.
    build_s2_test_thresholds,
    # Build S3 test-row thresholds from validation history and delayed labels.
    build_s3_test_thresholds,
    # Compute deterministic block-bootstrap intervals for fixed flags.
    bootstrap_policy_metrics,
    # Combine the separate validation and test score files.
    combine_score_files,
    # Run either the guarded real mode or the safe dry-run mode.
    run_study,
)


# Write a toy score npz with the columns the runner needs.
def _write_npz(path, steps, scores, labels):
    # Use an ascending original row key so ordering within a step is deterministic.
    event_sequence = np.arange(len(steps), dtype=np.int64)
    # Save only the toy arrays into the temporary npz file.
    np.savez(
        path,
        event_sequence=event_sequence,
        step=np.asarray(steps, dtype=np.int64),
        label=np.asarray(labels, dtype=np.int64),
        score=np.asarray(scores, dtype=np.float64),
    )


# Write a small frozen config with one toy dataset and estimator.
def _write_toy_config(path):
    # Build the five allowed parameter fields for one toy entry.
    config = {
        "model_a": {
            "xgboost": {
                "chosen_w": 24,
                "chosen_d": 24,
                "frozen_threshold": 0.5,
                "budget": 0.2,
                "target_precision": 0.5,
            }
        }
    }
    # Write the toy config as JSON.
    path.write_text(json.dumps(config), encoding="utf-8")


# Build a toy validation stream with enough steps for a 70/30 dry-run split.
def _toy_validation_arrays(seed=7, steps=20, rows_per_step=10):
    # Seed the generator so the dry-run test is reproducible.
    rng = np.random.default_rng(seed)
    # Repeat each step number for its rows.
    step_values = np.repeat(np.arange(1, steps + 1, dtype=np.int64), rows_per_step)
    # Draw toy scores uniformly.
    scores = rng.random(step_values.size)
    # Make higher scores positive so every policy sees labelled positives.
    labels = (scores >= 0.7).astype(np.int64)
    # Return the aligned toy arrays.
    return step_values, scores, labels


# Cover file-origin slicing and causal history.
class CombinationTests(unittest.TestCase):
    # Require validation and test rows to stay separated by file origin.
    def test_rows_are_concatenated_in_time_order_and_sliced_by_origin(self):
        # Create a temporary directory for the two toy files.
        with tempfile.TemporaryDirectory() as tmp:
            # Put a validation row at step 4000 to defeat step-only test slicing.
            validation_steps = np.array([1, 3736, 4000], dtype=np.int64)
            # Give the validation rows distinct scores.
            validation_scores = np.array([0.1, 0.2, 0.3], dtype=np.float64)
            # Give the validation rows binary labels.
            validation_labels = np.array([0, 1, 0], dtype=np.int64)
            # Put the test rows at a shared hour and a later hour.
            test_steps = np.array([3736, 4391], dtype=np.int64)
            # Give the test rows distinct scores.
            test_scores = np.array([0.4, 0.5], dtype=np.float64)
            # Give the test rows binary labels.
            test_labels = np.array([1, 0], dtype=np.int64)
            # Write the validation toy file.
            validation_path = Path(tmp) / "validation_scores_model_a_xgboost.npz"
            _write_npz(validation_path, validation_steps, validation_scores, validation_labels)
            # Write the test toy file.
            test_path = Path(tmp) / "final_xgboost_test_scores.npz"
            _write_npz(test_path, test_steps, test_scores, test_labels)
            # Combine the two files.
            combined = combine_score_files(validation_path, test_path)
            # Require the combined rows to be in nondecreasing time order.
            self.assertTrue(np.all(np.diff(combined["step"]) >= 0))
            # Require test rows to be selected by file origin, not by step.
            self.assertEqual(
                combined["test_mask"].tolist(), [False, False, True, False, True]
            )
            # Require the validation row at step 4000 to stay outside the test slice.
            self.assertNotIn(4000, combined["step"][combined["test_mask"]].tolist())

    # Require S2 and S3 at the first test rows to look back into validation history.
    def test_first_test_thresholds_use_validation_history_only(self):
        # Create a temporary directory for the toy files.
        with tempfile.TemporaryDirectory() as tmp:
            # Build 600 validation rows in one step so the 500-row minimum is met.
            validation_steps = np.ones(600, dtype=np.int64)
            # Spread validation scores across the full range.
            validation_scores = np.linspace(0.1, 0.9, 600)
            # Mark the top validation scores positive so S3 has 120 positives.
            validation_labels = (validation_scores >= 0.8).astype(np.int64)
            # Start test rows at step 25 so a 24-step S3 block aligns on step 1.
            test_steps = np.arange(25, 31, dtype=np.int64)
            # Give the test rows distinct scores.
            test_scores = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
            # Give the test rows binary labels.
            test_labels = np.array([0, 0, 0, 1, 0, 1], dtype=np.int64)
            # Write the validation toy file.
            validation_path = Path(tmp) / "validation_scores_model_a_xgboost.npz"
            _write_npz(validation_path, validation_steps, validation_scores, validation_labels)
            # Write the test toy file.
            test_path = Path(tmp) / "final_xgboost_test_scores.npz"
            _write_npz(test_path, test_steps, test_scores, test_labels)
            # Combine the two files.
            combined = combine_score_files(validation_path, test_path)
            # Compute S2 thresholds with a 24-step window.
            s2_thresholds = build_s2_test_thresholds(
                combined, w=24, budget=0.1, frozen_threshold=0.42, min_history=500
            )
            # Require the first test row to use the validation score pool, not the frozen value.
            self.assertAlmostEqual(
                float(s2_thresholds[0]),
                float(np.quantile(validation_scores, 0.9, method="higher")),
            )
            # Compute S3 thresholds with a 24-step delay.
            s3_thresholds = build_s3_test_thresholds(
                combined,
                delay=24,
                target_precision=0.5,
                frozen_threshold=0.42,
                min_history=500,
                min_positives=20,
                block_size=24,
            )
            # Require the first test row to use the validation label pool.
            self.assertNotAlmostEqual(float(s3_thresholds[0]), 0.42)
            # Copy the test labels for a future-only mutation.
            changed_test_labels = test_labels.copy()
            # Make every later test row positive.
            changed_test_labels[1:] = 1
            # Copy the test scores for a future-only mutation.
            changed_test_scores = test_scores.copy()
            # Move every later test score far above the validation range.
            changed_test_scores[1:] = 0.99
            # Write the mutated test toy file.
            changed_test_path = Path(tmp) / "changed_test_scores.npz"
            _write_npz(
                changed_test_path, test_steps, changed_test_scores, changed_test_labels
            )
            # Combine the unchanged validation file with the changed test file.
            changed_future = combine_score_files(validation_path, changed_test_path)
            # Recompute S3 thresholds.
            changed_future_thresholds = build_s3_test_thresholds(
                changed_future,
                delay=24,
                target_precision=0.5,
                frozen_threshold=0.42,
                min_history=500,
                min_positives=20,
                block_size=24,
            )
            # Require later test labels and scores not to move the first test threshold.
            self.assertAlmostEqual(
                float(changed_future_thresholds[0]), float(s3_thresholds[0])
            )
            # Change every validation label to positive.
            changed_validation_labels = np.ones(600, dtype=np.int64)
            # Write the mutated validation toy file.
            changed_validation_path = Path(tmp) / "changed_validation_scores.npz"
            _write_npz(
                changed_validation_path,
                validation_steps,
                validation_scores,
                changed_validation_labels,
            )
            # Combine the changed validation file with the original test file.
            changed_history = combine_score_files(changed_validation_path, test_path)
            # Recompute S3 thresholds.
            changed_history_thresholds = build_s3_test_thresholds(
                changed_history,
                delay=24,
                target_precision=0.5,
                frozen_threshold=0.42,
                min_history=500,
                min_positives=20,
                block_size=24,
            )
            # Require the first test threshold to move when validation labels change.
            self.assertNotAlmostEqual(
                float(changed_history_thresholds[0]), float(s3_thresholds[0])
            )


# Cover real-mode guards.
class RealModeGuardTests(unittest.TestCase):
    # Require either real-run artifact to block a new real run.
    def test_real_mode_refuses_when_result_or_lock_exists(self):
        # Check each forbidden artifact independently.
        for name in ("policy_test_results.json", "TEST_RUN_DONE"):
            # Use a fresh temporary artifact directory for each case.
            with tempfile.TemporaryDirectory() as tmp:
                # Create the forbidden artifact.
                (Path(tmp) / name).write_text("present", encoding="utf-8")
                # Require the real mode to refuse before any score file is opened.
                with self.assertRaises(RuntimeError):
                    run_study("real", artifact_dir=Path(tmp))


# Cover dry-run safety and output schema.
class DryRunTests(unittest.TestCase):
    # Require dry-run to open only validation files and never create the lock.
    def test_dry_run_never_opens_evaluation_score_files_or_creates_lock(self):
        # Create a temporary directory for the toy inputs.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the toy validation directory.
            validation_dir = Path(tmp) / "validation"
            # Create the toy validation directory.
            validation_dir.mkdir()
            # Build the toy validation arrays.
            steps, scores, labels = _toy_validation_arrays()
            # Write the toy validation score file.
            _write_npz(
                validation_dir / "validation_scores_model_a_xgboost.npz",
                steps,
                scores,
                labels,
            )
            # Write the toy frozen config.
            config_path = Path(tmp) / "policy_frozen_params.json"
            _write_toy_config(config_path)
            # Resolve the toy artifact directory.
            artifact_dir = Path(tmp) / "artifacts"
            # Record every opened score path.
            opened = []
            # Import the module so the opener can be patched by name.
            from src.policy import step03_run_test as runner
            # Patch the opener while preserving its real behavior.
            with mock.patch.object(
                runner,
                "open_score_file",
                side_effect=lambda path: opened.append(str(path)) or open(path, "rb"),
            ):
                # Run the dry-run path.
                run_study(
                    "dry_run",
                    artifact_dir=artifact_dir,
                    config_path=config_path,
                    validation_dir=validation_dir,
                )
            # Require at least one validation file to have been opened.
            self.assertTrue(opened)
            # Require every opened score path to be a validation path.
            self.assertTrue(all("test_scores" not in path for path in opened))
            # Require the dry-run artifact to exist.
            self.assertTrue((artifact_dir / "dry_run_results.json").exists())
            # Require the real-run lock to be absent.
            self.assertFalse((artifact_dir / "TEST_RUN_DONE").exists())

    # Require the declared JSON keys and provenance digests.
    def test_results_json_has_declared_keys_and_provenance(self):
        # Create a temporary directory for the toy inputs and outputs.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the toy validation directory.
            validation_dir = Path(tmp) / "validation"
            # Create the toy validation directory.
            validation_dir.mkdir()
            # Build the toy validation arrays.
            steps, scores, labels = _toy_validation_arrays()
            # Write the toy validation score file.
            _write_npz(
                validation_dir / "validation_scores_model_a_xgboost.npz",
                steps,
                scores,
                labels,
            )
            # Write the toy frozen config.
            config_path = Path(tmp) / "policy_frozen_params.json"
            _write_toy_config(config_path)
            # Resolve the toy artifact directory.
            artifact_dir = Path(tmp) / "artifacts"
            # Run the dry-run path.
            run_study(
                "dry_run",
                artifact_dir=artifact_dir,
                config_path=config_path,
                validation_dir=validation_dir,
            )
            # Read the dry-run JSON.
            payload = json.loads(
                (artifact_dir / "dry_run_results.json").read_text(encoding="utf-8")
            )
            # Require exactly the declared top-level keys.
            self.assertEqual(set(payload), set(RESULT_TOP_LEVEL_KEYS))
            # Require exactly the declared dataset/estimator keys.
            entry = payload["datasets"]["model_a"]["xgboost"]
            self.assertEqual(set(entry), set(DATASET_ENTRY_KEYS))
            # Walk every policy entry.
            for policy in ("S1", "S2", "S3", "S4"):
                # Require exactly the declared policy keys.
                self.assertEqual(set(entry["policies"][policy]), set(POLICY_ENTRY_KEYS))
                # Require exactly the declared tier keys.
                for tier in ("HOLD", "VERIFY", "ALLOW"):
                    self.assertEqual(
                        set(entry["policies"][policy]["tiers"][tier]),
                        set(TIER_ENTRY_KEYS),
                    )
                # Require exactly the declared bootstrap interval keys.
                for block in ("block_24", "block_12"):
                    for interval in entry["policies"][policy]["bootstrap"][block].values():
                        self.assertEqual(set(interval), set(INTERVAL_KEYS))
            # Require exactly the declared sensitivity keys.
            for axis in ("S2", "S3"):
                for sensitivity_entry in entry["sensitivity"][axis].values():
                    self.assertEqual(
                        set(sensitivity_entry), set(SENSITIVITY_ENTRY_KEYS)
                    )
            # Require no undeclared precision-at alias anywhere in the JSON.
            def collect_keys(value):
                # Start with no keys.
                keys = set()
                # Walk dictionaries recursively.
                if isinstance(value, dict):
                    # Add this dictionary's keys.
                    keys.update(value)
                    # Recurse into every value.
                    for child in value.values():
                        keys.update(collect_keys(child))
                # Walk lists recursively.
                elif isinstance(value, list):
                    # Recurse into every item.
                    for child in value:
                        keys.update(collect_keys(child))
                # Return the collected keys.
                return keys
            # Require no key to start with the forbidden prefix.
            self.assertFalse(
                any(key.startswith("precision_at") for key in collect_keys(payload))
            )
            # Require the config digest to match the toy config bytes.
            self.assertEqual(
                payload["config_sha256"],
                hashlib.sha256(config_path.read_bytes()).hexdigest(),
            )
            # Require the recorded git HEAD to match the repository HEAD.
            expected_head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
            ).strip()
            # Compare the recorded value.
            self.assertEqual(payload["git_head"], expected_head)


# Cover deterministic bootstrap behavior.
class BootstrapTests(unittest.TestCase):
    # Require the seed-2026 bootstrap to reproduce exactly.
    def test_block_bootstrap_is_deterministic_for_seed_2026(self):
        # Build ten toy steps with five rows each.
        steps = np.repeat(np.arange(1, 11, dtype=np.int64), 5)
        # Seed a toy label generator.
        rng = np.random.default_rng(19)
        # Draw binary labels.
        labels = (rng.random(steps.size) < 0.2).astype(np.int64)
        # Draw toy scores.
        scores = rng.random(steps.size)
        # Flag rows at or above 0.5.
        flags = scores >= 0.5
        # Compute the first bootstrap result.
        first = bootstrap_policy_metrics(
            steps, labels, scores, flags, budget=0.2, target_precision=0.5
        )
        # Compute the second bootstrap result with the same inputs.
        second = bootstrap_policy_metrics(
            steps, labels, scores, flags, budget=0.2, target_precision=0.5
        )
        # Require the two runs to agree exactly.
        self.assertEqual(first, second)


# Guard the direct test entry point.
if __name__ == "__main__":
    # Run every test in this module.
    unittest.main()
