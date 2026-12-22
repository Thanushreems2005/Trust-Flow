# Purpose: Define the failing-first contract for the A8a graph-layer ablation helper.
# Inputs: Tiny in-memory pandas frames, toy labels/scores, and fixed constants only; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for M4 removal, test-row guards, bootstrap determinism, rule branches, and no-write behaviour.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_graph_ablation -v
# Used by: the A8a implementation in src/ablation/graph_ablation.py and the graph-ablation round.

# Use the repository's unittest style so this file runs under the existing suite command.
import unittest

# Use temporary directories to prove the helper writes no model file.
import tempfile

# Change directories only inside the no-write test and restore it afterwards.
import os

# Use numpy for deterministic toy arrays and NaN injection.
import numpy as np

# Build toy feature matrices with pandas like the real loader.
import pandas as pd

# Import the helper under test; this import fails first, which is the intended red state.
from src.ablation.graph_ablation import (
    # Require the pre-registered 24-step block width.
    BLOCK_STEPS,
    # Require the pre-registered 2000 resamples.
    BOOTSTRAP_RESAMPLES,
    # Use the pre-registered bootstrap seed in the determinism tests.
    BOOTSTRAP_SEED,
    # Require exactly these six M4 names to be removed.
    GRAPH_FEATURES,
    # Use the exact not-supported rule string.
    GRAPH_NOT_SUPPORTED,
    # Use the exact supported rule string.
    GRAPH_SUPPORTED,
    # Use the exact inconclusive rule string.
    INCONCLUSIVE,
    # Guard every train and validation step against the test range.
    assert_no_test_rows,
    # Apply the pre-registered rule to a point estimate and interval.
    classify_graph_support,
    # Resample paired 24-step blocks for the PR-AUC difference.
    paired_block_bootstrap_ci,
    # Run the full end-to-end toy ablation.
    run_graph_ablation,
    # Remove exactly the declared graph features.
    select_ablated_features,
)

# Import the frozen logistic factory so the integration test uses the real estimator wrapper.
from src.models.model_utils import logistic_factory


# Build a toy frame with two non-graph features and all six M4 graph features.
def _toy_frame():
    # Seed a private generator so the fixture is identical on every run.
    rng = np.random.default_rng(7)
    # Build 240 rows across the Model A validation steps 501-620.
    row_count = 240
    # Repeat each step twice so every 24-step block has rows.
    steps = np.repeat(np.arange(501, 621), 2)
    # Draw one informative non-graph signal column.
    signal = rng.normal(size=row_count)
    # Draw one weak graph signal so the full model can differ from the ablated model.
    graph_signal = rng.normal(size=row_count)
    # Start the feature dictionary with the two non-graph columns.
    data = {"amount": signal, "log_amount": rng.normal(size=row_count)}
    # Add every M4 column; only the first one carries the weak graph signal.
    for index, name in enumerate(GRAPH_FEATURES):
        # Use the graph signal for the first M4 column and noise for the rest.
        data[name] = graph_signal if index == 0 else rng.normal(size=row_count)
    # Build the frame in a fixed column order.
    frame = pd.DataFrame(data)
    # Build binary labels from the signal plus a small graph contribution.
    labels = (signal + 0.2 * graph_signal > 0.0).astype(int)
    # Return the frame, labels, and steps together.
    return frame, labels, steps


# Build the train/validation slices used by the integration and guard tests.
def _toy_split():
    # Read the toy frame, labels, and steps.
    frame, labels, steps = _toy_frame()
    # Use the first half as train and the second half as validation.
    return (
        frame.iloc[:120],
        labels[:120],
        steps[:120],
        frame.iloc[120:],
        labels[120:],
        steps[120:],
    )


# Provide a toy estimator that always returns NaN scores for the NaN guard test.
class _NanScoreEstimator:
    # Keep fit as a no-op because the test only exercises score validation.
    def fit(self, x_values, y_values):
        # Return self so the factory contract is satisfied.
        return self

    # Return an all-NaN score matrix with two columns.
    def predict_proba(self, x_values):
        # Build one NaN row per input row.
        return np.full((len(x_values), 2), np.nan)


# Build a factory that returns the NaN-scoring estimator.
def _nan_score_factory(params, y_train):
    # Ignore params and labels because the estimator is deliberately broken.
    return _NanScoreEstimator()


# Cover the exact M4 removal contract.
class FeatureSelectionTests(unittest.TestCase):
    # Require exactly the six declared graph features to be removed.
    def test_exactly_m4_features_are_removed(self):
        # Build a feature list with the graph features mixed into non-graph columns.
        features = ["amount", *GRAPH_FEATURES, "log_amount"]
        # Remove the graph features.
        kept, removed = select_ablated_features(features)
        # Require the non-graph columns to survive in their original order.
        self.assertEqual(kept, ["amount", "log_amount"])
        # Require the removed list to be the six M4 names.
        self.assertEqual(removed, list(GRAPH_FEATURES))
        # Require exactly six removed features.
        self.assertEqual(len(removed), 6)

    # Require a missing graph feature to be rejected instead of silently ignored.
    def test_missing_graph_feature_is_rejected(self):
        # Drop one graph feature from the input list.
        features = [name for name in GRAPH_FEATURES if name != GRAPH_FEATURES[0]]
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the ablation.
            select_ablated_features(features)


# Cover the no-test-rows guard.
class TestRowGuardTests(unittest.TestCase):
    # Require any validation step inside the test range to raise.
    def test_test_rows_are_rejected(self):
        # Use steps that include one row inside the Model A test range.
        steps = np.array([501, 620, 700])
        # Require the guard to fail.
        with self.assertRaises(ValueError):
            # Check the steps against the test range.
            assert_no_test_rows(steps, (621, 743))

    # Require validation-only steps to pass.
    def test_validation_steps_outside_test_range_are_allowed(self):
        # Use steps wholly inside the validation window.
        steps = np.array([501, 560, 620])
        # The guard should return None without raising.
        self.assertIsNone(assert_no_test_rows(steps, (621, 743)))


# Cover the pre-registered rule branches.
class RuleTests(unittest.TestCase):
    # Require a large drop with a CI above zero to support the graph layer.
    def test_graph_supported_branch(self):
        # Relative drop is 0.20 and the CI excludes zero.
        self.assertEqual(
            classify_graph_support(0.50, 0.40, 0.02, 0.18),
            GRAPH_SUPPORTED,
        )

    # Require a small drop with a CI including zero to reject the graph layer.
    def test_graph_not_supported_branch(self):
        # Relative drop is 0.02 and the CI includes zero.
        self.assertEqual(
            classify_graph_support(0.50, 0.49, -0.01, 0.03),
            GRAPH_NOT_SUPPORTED,
        )

    # Require a small drop with a CI excluding zero to stay inconclusive.
    def test_inconclusive_branch(self):
        # Relative drop is 0.02, below the 0.05 threshold, even though the CI excludes zero.
        self.assertEqual(
            classify_graph_support(0.50, 0.49, 0.005, 0.02),
            INCONCLUSIVE,
        )

    # Require a large drop whose CI includes zero to be not supported, not supported.
    def test_large_drop_with_ci_including_zero_is_not_supported(self):
        # Relative drop is 0.20 but the CI includes zero.
        self.assertEqual(
            classify_graph_support(0.50, 0.40, -0.01, 0.20),
            GRAPH_NOT_SUPPORTED,
        )

    # Require the exact 0.05 relative-drop boundary to qualify when the CI excludes zero.
    def test_relative_drop_boundary_is_inclusive(self):
        # A drop from 0.50 to 0.475 is exactly 0.05.
        self.assertEqual(
            classify_graph_support(0.50, 0.475, 0.001, 0.10),
            GRAPH_SUPPORTED,
        )


# Cover the paired block bootstrap.
class BootstrapTests(unittest.TestCase):
    # Build deterministic toy labels and scores for the bootstrap tests.
    def _bootstrap_inputs(self):
        # Seed a private generator.
        rng = np.random.default_rng(11)
        # Build 240 labels with both classes forced.
        labels = rng.integers(0, 2, size=240)
        # Force the first rows to contain the negative class.
        labels[:10] = 0
        # Force the next rows to contain the positive class.
        labels[10:20] = 1
        # Draw continuous full-model scores.
        full_scores = rng.random(240)
        # Draw continuous ablated-model scores.
        ablated_scores = rng.random(240)
        # Build 240 steps across five 24-step blocks.
        steps = np.repeat(np.arange(501, 621), 2)
        # Return the arrays.
        return labels, full_scores, ablated_scores, steps

    # Require the pre-registered resample count, seed, and block width.
    def test_frozen_bootstrap_constants(self):
        # Require the exact pre-registered resample count.
        self.assertEqual(BOOTSTRAP_RESAMPLES, 2000)
        # Require the exact pre-registered seed.
        self.assertEqual(BOOTSTRAP_SEED, 2026)
        # Require the exact pre-registered block width.
        self.assertEqual(BLOCK_STEPS, 24)

    # Require the same seed to reproduce the same interval.
    def test_same_seed_is_deterministic(self):
        # Read the toy arrays.
        labels, full_scores, ablated_scores, steps = self._bootstrap_inputs()
        # Run the bootstrap once.
        first = paired_block_bootstrap_ci(
            labels, full_scores, ablated_scores, steps, n_resamples=200, seed=BOOTSTRAP_SEED
        )
        # Run it again with the same seed.
        second = paired_block_bootstrap_ci(
            labels, full_scores, ablated_scores, steps, n_resamples=200, seed=BOOTSTRAP_SEED
        )
        # Require identical output dictionaries.
        self.assertEqual(first, second)

    # Require a different seed to change the interval.
    def test_different_seed_changes_interval(self):
        # Read the toy arrays.
        labels, full_scores, ablated_scores, steps = self._bootstrap_inputs()
        # Run with the frozen seed.
        first = paired_block_bootstrap_ci(
            labels, full_scores, ablated_scores, steps, n_resamples=200, seed=BOOTSTRAP_SEED
        )
        # Run with a different seed.
        second = paired_block_bootstrap_ci(
            labels, full_scores, ablated_scores, steps, n_resamples=200, seed=BOOTSTRAP_SEED + 1
        )
        # Require at least one interval endpoint to move.
        self.assertTrue(
            not np.isclose(first["ci_low"], second["ci_low"])
            or not np.isclose(first["ci_high"], second["ci_high"])
        )

    # Require mismatched array lengths to be rejected.
    def test_length_mismatch_is_rejected(self):
        # Read the toy arrays.
        labels, full_scores, ablated_scores, steps = self._bootstrap_inputs()
        # Drop one step so the lengths differ.
        with self.assertRaises(ValueError):
            # Attempt the bootstrap.
            paired_block_bootstrap_ci(labels, full_scores, ablated_scores, steps[:-1])


# Cover the end-to-end helper.
class RunTests(unittest.TestCase):
    # Require full and ablated metrics plus a rule from the toy split.
    def test_run_returns_full_and_ablated_metrics(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Run the ablation with the frozen logistic factory and a toy C value.
        result = run_graph_ablation(
            ["amount", "log_amount", *GRAPH_FEATURES],
            logistic_factory,
            {"C": 1.0},
            x_train,
            y_train,
            train_steps,
            x_valid,
            y_valid,
            valid_steps,
            (621, 743), n_resamples=50,
        )
        # Require the ablated feature list to exclude every M4 column.
        self.assertEqual(result["features_ablated"], ["amount", "log_amount"])
        # Require the removed list to be the six M4 names.
        self.assertEqual(result["graph_features"], list(GRAPH_FEATURES))
        # Require both metric blocks to report the validation row count.
        self.assertEqual(result["full"]["rows"], 120)
        # Require both metric blocks to report the same positive count.
        self.assertEqual(result["full"]["positives"], result["ablated"]["positives"])
        # Require a finite full PR-AUC.
        self.assertTrue(np.isfinite(result["full"]["pr_auc"]))
        # Require a finite ablated PR-AUC.
        self.assertTrue(np.isfinite(result["ablated"]["pr_auc"]))
        # Require a finite full ROC-AUC.
        self.assertTrue(np.isfinite(result["full"]["roc_auc"]))
        # Require a finite ablated ROC-AUC.
        self.assertTrue(np.isfinite(result["ablated"]["roc_auc"]))
        # Require one of the three pre-registered rule strings.
        self.assertIn(result["rule"], (GRAPH_SUPPORTED, GRAPH_NOT_SUPPORTED, INCONCLUSIVE))

    # Require a NaN label to be rejected before fitting.
    def test_nan_labels_are_rejected(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Copy the training labels as floats so NaN can be injected.
        bad_labels = np.asarray(y_train, dtype=float).copy()
        # Set the first label to NaN.
        bad_labels[0] = np.nan
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the ablation.
            run_graph_ablation(
                ["amount", "log_amount", *GRAPH_FEATURES],
                logistic_factory,
                {"C": 1.0},
                x_train,
                bad_labels,
                train_steps,
                x_valid,
                y_valid,
                valid_steps,
                (621, 743), n_resamples=50,
            )

    # Require NaN scores to be rejected instead of silently scored.
    def test_nan_scores_are_rejected(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Require a clear failure from the broken factory.
        with self.assertRaises(ValueError):
            # Attempt the ablation.
            run_graph_ablation(
                ["amount", "log_amount", *GRAPH_FEATURES],
                _nan_score_factory,
                {"C": 1.0},
                x_train,
                y_train,
                train_steps,
                x_valid,
                y_valid,
                valid_steps,
                (621, 743), n_resamples=50,
            )

    # Require mismatched training lengths to be rejected.
    def test_length_mismatch_is_rejected(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Require a clear failure when the step array is short.
        with self.assertRaises(ValueError):
            # Attempt the ablation.
            run_graph_ablation(
                ["amount", "log_amount", *GRAPH_FEATURES],
                logistic_factory,
                {"C": 1.0},
                x_train,
                y_train,
                train_steps[:-1],
                x_valid,
                y_valid,
                valid_steps,
                (621, 743), n_resamples=50,
            )

    # Require test rows in the validation window to be rejected before fitting.
    def test_test_rows_are_rejected_before_fitting(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Copy the validation steps so the fixture is not mutated.
        bad_steps = np.asarray(valid_steps).copy()
        # Set the first validation step to a test step.
        bad_steps[0] = 700
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the ablation.
            run_graph_ablation(
                ["amount", "log_amount", *GRAPH_FEATURES],
                logistic_factory,
                {"C": 1.0},
                x_train,
                y_train,
                train_steps,
                x_valid,
                y_valid,
                bad_steps,
                (621, 743), n_resamples=50,
            )

    # Require the helper to write no model file.
    def test_no_model_file_is_written(self):
        # Read the toy split.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_split()
        # Remember the repository working directory.
        previous = os.getcwd()
        # Use a temporary directory as the working directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Move into the temporary directory.
            os.chdir(temporary)
            try:
                # Run the ablation with no file-writing side effects.
                run_graph_ablation(
                    ["amount", "log_amount", *GRAPH_FEATURES],
                    logistic_factory,
                    {"C": 1.0},
                    x_train,
                    y_train,
                    train_steps,
                    x_valid,
                    y_valid,
                    valid_steps,
                    (621, 743), n_resamples=50,
                )
                # Require the temporary directory to remain empty.
                self.assertEqual(os.listdir(temporary), [])
            finally:
                # Restore the repository working directory.
                os.chdir(previous)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
