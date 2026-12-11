# Purpose: Verify the F6 Isolation Forest helpers, raw entity loaders, time slices, and final-run guard.
# Inputs: Tiny temporary CSVs and hand-made numpy/pandas fixtures; no real dataset is read.
# Outputs: unittest pass/fail results for the new unsupervised and hardening helpers.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_isolation_forest -v
# Used by: the repository test suite and the F6 verification step.

# Use temporary directories so fixture CSVs never touch the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Use numpy for tiny arrays and NaN fixtures.
import numpy as np

# Use pandas for tiny fixture frames.
import pandas as pd

# Import the helpers under test.
from src.models.isolation_forest_utils import (
    anomaly_scores,
    equal_step_slices,
    load_model_a_entities,
    load_model_b_entities,
    lookalike_false_positive_rate,
    median_fill,
    time_slice_metrics,
)

# Import the final-run guard under test.
from src.models.model_utils import final_run_guard


# Provide a tiny scoreable object for the anomaly-score sign test.
class _ScoreStub:
    # Return fixed negative score_samples values.
    def score_samples(self, values):
        # Return one value per input row.
        return np.array([-1.0, -2.5])

    # Keep the stub shape explicit.
    def __len__(self):
        # Return the fixed row count.
        return 2


class IsolationForestHelperTests(unittest.TestCase):
    # Verify medians come from the fit window and fill both fit and evaluation frames.
    def test_median_fill_uses_fit_window_only(self):
        # Build a fit frame with missing values.
        fit = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10.0, 20.0, np.nan]})
        # Build an evaluation frame with values that would change the median if used.
        evaluation = pd.DataFrame({"a": [1000.0, np.nan], "b": [np.nan, 4000.0]})
        # Apply the fit-window fill.
        medians, filled_fit, filled_values = median_fill(fit, ["a", "b"], evaluation)
        # Confirm the recorded medians.
        self.assertEqual(medians, {"a": 2.0, "b": 15.0})
        # Confirm the fit frame is filled.
        self.assertFalse(filled_fit[["a", "b"]].isna().any().any())
        # Read the filled evaluation frame.
        filled_evaluation = filled_values[0]
        # Confirm evaluation missing values use fit medians.
        self.assertEqual(float(filled_evaluation.loc[1, "a"]), 2.0)
        # Confirm the second evaluation median fill.
        self.assertEqual(float(filled_evaluation.loc[0, "b"]), 15.0)
        # Confirm the caller frame was not mutated.
        self.assertTrue(bool(evaluation[["a", "b"]].isna().any().any()))

    # Verify anomaly scores are the negative of score_samples.
    def test_anomaly_scores_negate_score_samples(self):
        # Compute the anomaly score for the stub.
        scores = anomaly_scores(_ScoreStub(), np.zeros((2, 1)))
        # Confirm the required sign change.
        np.testing.assert_allclose(scores, np.array([1.0, 2.5]))

    # Verify three equal step slices cover every step exactly once.
    def test_equal_step_slices_cover_the_range(self):
        # Build a small integer step array.
        steps = np.arange(1, 10, dtype=np.int64)
        # Build three slices.
        slices = equal_step_slices(steps)
        # Confirm the required count.
        self.assertEqual(len(slices), 3)
        # Count how many times each row is selected.
        coverage = np.zeros(len(steps), dtype=int)
        # Accumulate every slice mask.
        for definition in slices:
            coverage += definition["mask"].astype(int)
        # Confirm every row belongs to one slice.
        np.testing.assert_array_equal(coverage, np.ones(len(steps), dtype=int))

    # Verify time-slice metrics return one row per slice.
    def test_time_slice_metrics_returns_three_rows(self):
        # Build a small frame with steps and labels.
        frame = pd.DataFrame(
            {
                "step": np.arange(1, 10, dtype=np.int64),
                "label": [0, 1, 0, 1, 0, 1, 0, 1, 0],
            }
        )
        # Build matching scores.
        scores = np.linspace(0.0, 1.0, len(frame))
        # Compute the slice metric rows.
        rows = time_slice_metrics(frame, scores, 0.5)
        # Confirm the required count.
        self.assertEqual(len(rows), 3)
        # Confirm every row carries metrics.
        for row in rows:
            self.assertIn("metrics", row)

    # Verify lookalike FPR uses only negative rows with the documented prefix.
    def test_lookalike_false_positive_rate(self):
        # Build a frame with a positive, a lookalike negative, and a background negative.
        frame = pd.DataFrame(
            {
                "label": [1, 0, 0],
                "ato_scenario": ["ato_mixed", "legitimate_lookalike", "background_activity"],
            }
        )
        # Score only the lookalike row above the threshold.
        scores = np.array([0.9, 0.8, 0.1])
        # Compute the lookalike details.
        result = lookalike_false_positive_rate(frame, scores, 0.5)
        # Confirm only the lookalike row was counted.
        self.assertEqual(result["rows"], 1)
        # Confirm the lookalike row was flagged.
        self.assertEqual(result["flagged"], 1)
        # Confirm the false-positive rate.
        self.assertEqual(result["fpr"], 1.0)


class RawEntityLoaderTests(unittest.TestCase):
    # Verify the Model A entity loader keeps raw order and the audit columns.
    def test_load_model_a_entities(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture path.
            path = Path(directory) / "paysim.csv"
            # Write a tiny raw PaySim fixture.
            pd.DataFrame(
                {
                    "step": [1, 2, 3],
                    "type": ["TRANSFER", "PAYMENT", "CASH_OUT"],
                    "isFraud": [0, 0, 1],
                    "nameDest": ["C1", "M1", "C2"],
                    "extra": ["x", "y", "z"],
                }
            ).to_csv(path, index=False)
            # Load the audit frame.
            frame = load_model_a_entities(path)
            # Confirm raw zero-based order.
            self.assertEqual(frame["event_sequence"].tolist(), [0, 1, 2])
            # Confirm the required columns.
            self.assertEqual(list(frame.columns), ["event_sequence", "step", "type", "isFraud", "nameDest"])

    # Verify the Model B entity loader keeps event keys and sender/window fields.
    def test_load_model_b_entities(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture path.
            path = Path(directory) / "synthetic.csv"
            # Write a tiny synthetic_ato fixture.
            pd.DataFrame(
                {
                    "event_sequence": [10, 11, 12],
                    "window": ["validation", "test", "test"],
                    "isATO": [0, 1, 0],
                    "nameOrig": ["C1", "C2", "C1"],
                    "extra": ["x", "y", "z"],
                }
            ).to_csv(path, index=False)
            # Load the audit frame.
            frame = load_model_b_entities(path)
            # Confirm the required columns.
            self.assertEqual(list(frame.columns), ["event_sequence", "window", "isATO", "nameOrig"])
            # Confirm the event keys.
            self.assertEqual(frame["event_sequence"].tolist(), [10, 11, 12])


class IsolationForestGuardTests(unittest.TestCase):
    # Verify the separate IF final-run log refuses a second run unless forced.
    def test_second_if_final_run_requires_force(self):
        # Create a temporary log location.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the temporary log path.
            log_path = Path(directory) / "if_final_runs.jsonl"
            # Record the first IF final run.
            final_run_guard(log_path, False, {"model": "if_test", "stage": "final"})
            # Refuse a second IF final run without force.
            with self.assertRaises(RuntimeError):
                # Attempt the second IF final run.
                final_run_guard(log_path, False, {"model": "if_test", "stage": "final"})
            # Allow a deliberate forced run.
            final_run_guard(log_path, True, {"model": "if_test", "stage": "final", "forced": True})
            # Read the append-only log lines.
            lines = log_path.read_text(encoding="utf-8").splitlines()
            # Confirm exactly two runs were recorded.
            self.assertEqual(len(lines), 2)


# Run the tests when invoked directly.
if __name__ == "__main__":
    # Start unittest.
    unittest.main()
