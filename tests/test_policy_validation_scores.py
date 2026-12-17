# Purpose: Define the failing-first contract for the P1a validation-score writer.
# Inputs: Small toy frames, toy scores, and temporary directories only; no real data, models, or brokers are read.
# Outputs: Unittest pass/fail results for window guards, row counts, finite scores, schemas, and score-file IO.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_validation_scores -v
# Used by: the P1a implementation in src/policy/step01_score_validation.py and the policy-study rounds P1b-P5.

# Use temporary directories so the tests never write inside data/, models/, or artifacts/.
import tempfile

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Resolve temporary paths without hard-coding a machine-specific location.
from pathlib import Path

# Build tiny score arrays without touching any saved score file.
import numpy as np

# Build tiny frames with the same columns as the frozen validation windows.
import pandas as pd

# Import the module under test; this import fails first, which is the intended red state.
from src.policy.step01_score_validation import (
    # Read the frozen dataset specifications used by the real run.
    DATASET_SPECS,
    # Build the checked array payload from a frame and its scores.
    build_validation_arrays,
    # Score a matrix with the positive-class column only.
    predict_positive_scores,
    # Write the checked payload to a compressed npz file.
    save_validation_scores,
    # Resolve the required output path for one dataset and estimator.
    validation_scores_path,
)


# Build a toy Model A validation frame whose steps all sit inside 501-620.
def _model_a_frame():
    # Return three rows with the exact Model A score-file columns.
    return pd.DataFrame(
        {
            # Use event keys that look like the frozen join keys.
            "event_sequence": [10, 11, 12],
            # Stay inside the frozen validation window.
            "step": [501, 560, 620],
            # Include both classes so the label check has a positive row.
            "label": [0, 1, 0],
        }
    )


# Build a toy IEEE-CIS validation frame with its extra transaction key.
def _ieee_frame():
    # Return three rows with the exact IEEE-CIS score-file columns.
    return pd.DataFrame(
        {
            # Use transaction ids that look like the frozen join keys.
            "TransactionID": [3001, 3002, 3003],
            # Use event keys that look like the frozen join keys.
            "event_sequence": [100, 101, 102],
            # Stay inside the frozen validation window, including its boundary hour.
            "step": [3081, 3500, 3736],
            # Include both classes so the label check has a positive row.
            "label": [0, 1, 0],
            # Record the guard window so the writer can refuse a test row.
            "window": ["validation", "validation", "validation"],
        }
    )


# Cover the frozen dataset specifications that the real run must obey.
class DatasetSpecTests(unittest.TestCase):
    # Require exactly the two datasets in P1a scope.
    def test_specs_cover_only_model_a_and_ieee_primary(self):
        # Compare the frozen dataset keys so Model B can never slip in.
        self.assertEqual(sorted(DATASET_SPECS), ["ieee_cis_primary", "model_a"])

    # Freeze the recorded row and positive counts from the existing results.
    def test_specs_match_recorded_counts(self):
        # Require the recorded Model A validation size.
        self.assertEqual(DATASET_SPECS["model_a"].expected_rows, 86155)
        # Require the recorded Model A positive count.
        self.assertEqual(DATASET_SPECS["model_a"].expected_positives, 1286)
        # Require the recorded IEEE-CIS validation size.
        self.assertEqual(DATASET_SPECS["ieee_cis_primary"].expected_rows, 75560)
        # Require the recorded IEEE-CIS positive count.
        self.assertEqual(DATASET_SPECS["ieee_cis_primary"].expected_positives, 2617)

    # Freeze the validation windows from the existing result files.
    def test_specs_match_recorded_windows(self):
        # Require the Model A validation steps.
        self.assertEqual(DATASET_SPECS["model_a"].validation_steps, (501, 620))
        # Require the Model A test steps so the guard has a boundary.
        self.assertEqual(DATASET_SPECS["model_a"].test_steps, (621, 743))
        # Require the IEEE-CIS validation steps.
        self.assertEqual(
            DATASET_SPECS["ieee_cis_primary"].validation_steps, (3081, 3736)
        )
        # Require the IEEE-CIS test steps so the guard has a boundary.
        self.assertEqual(
            DATASET_SPECS["ieee_cis_primary"].test_steps, (3736, 4391)
        )


# Cover the window and count guards before any score is written.
class ValidationWindowTests(unittest.TestCase):
    # Accept a toy frame whose steps all sit inside the Model A validation window.
    def test_accepts_rows_inside_the_validation_window(self):
        # Build the checked payload with a toy expected count.
        arrays = build_validation_arrays(
            _model_a_frame(), np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=3
        )
        # Require the exact Model A score columns.
        self.assertEqual(
            sorted(arrays), ["event_sequence", "label", "score", "step"]
        )
        # Require the step values to survive the check unchanged.
        self.assertEqual(arrays["step"].tolist(), [501, 560, 620])

    # Refuse a row from the Model A test window, which starts at step 621.
    def test_rejects_model_a_test_window_step(self):
        # Copy the toy frame so the shared fixture stays clean.
        frame = _model_a_frame()
        # Move the last row into the frozen test window.
        frame.loc[2, "step"] = 621
        # Require the guard to refuse the test step.
        with self.assertRaises(ValueError):
            # Build the payload from the contaminated frame.
            build_validation_arrays(
                frame, np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=3
            )

    # Refuse a step beyond the IEEE-CIS validation boundary while allowing the shared boundary hour.
    def test_rejects_ieee_step_beyond_boundary(self):
        # Copy the toy frame so the shared fixture stays clean.
        frame = _ieee_frame()
        # Move the last row past the frozen validation boundary.
        frame.loc[2, "step"] = 3737
        # Require the guard to refuse the later step.
        with self.assertRaises(ValueError):
            # Build the payload from the contaminated frame.
            build_validation_arrays(
                frame, np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
            )
        # Restore the shared boundary hour because validation and test can share it.
        frame.loc[2, "step"] = 3736
        # Require the boundary hour to remain acceptable for a validation row.
        arrays = build_validation_arrays(
            frame, np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
        )
        # Require the boundary step to survive the check.
        self.assertEqual(int(arrays["step"][-1]), 3736)

    # Refuse a frame whose row count does not match the recorded validation size.
    def test_rejects_row_count_mismatch(self):
        # Require the guard to refuse a wrong expected count.
        with self.assertRaises(ValueError):
            # Ask for one row more than the toy frame holds.
            build_validation_arrays(
                _model_a_frame(), np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=4
            )

    # Refuse a frame whose recorded positive count does not match.
    def test_rejects_positive_count_mismatch(self):
        # Require the guard to refuse a wrong positive count.
        with self.assertRaises(ValueError):
            # Claim two positives when the toy frame has one.
            build_validation_arrays(
                _model_a_frame(),
                np.array([0.1, 0.9, 0.2]),
                "model_a",
                expected_rows=3,
                expected_positives=2,
            )

    # Refuse an IEEE-CIS frame that lost its guard window column.
    def test_rejects_ieee_frame_marked_as_test(self):
        # Copy the toy frame so the shared fixture stays clean.
        frame = _ieee_frame()
        # Mark one row as test even though its step looks valid.
        frame.loc[1, "window"] = "test"
        # Require the guard to refuse the mislabelled row.
        with self.assertRaises(ValueError):
            # Build the payload from the mislabelled frame.
            build_validation_arrays(
                frame, np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
            )


# Cover the score and schema guards.
class ScoreArrayTests(unittest.TestCase):
    # Require the IEEE-CIS payload to carry its transaction key.
    def test_ieee_payload_includes_transaction_id(self):
        # Build the checked IEEE payload.
        arrays = build_validation_arrays(
            _ieee_frame(), np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
        )
        # Require the exact IEEE score columns.
        self.assertEqual(
            sorted(arrays),
            ["TransactionID", "event_sequence", "label", "score", "step"],
        )
        # Require the transaction ids to survive the check unchanged.
        self.assertEqual(arrays["TransactionID"].tolist(), [3001, 3002, 3003])

    # Refuse an IEEE-CIS frame without its transaction key.
    def test_rejects_ieee_frame_without_transaction_id(self):
        # Copy the toy frame and drop the required key.
        frame = _ieee_frame().drop(columns=["TransactionID"])
        # Require the guard to refuse the incomplete schema.
        with self.assertRaises(ValueError):
            # Build the payload from the incomplete frame.
            build_validation_arrays(
                frame, np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
            )

    # Refuse non-finite scores so later metrics cannot silently propagate NaN.
    def test_rejects_non_finite_scores(self):
        # Walk the two non-finite cases that must be refused.
        for bad_value in (np.nan, np.inf):
            # Build a score vector with one bad value.
            scores = np.array([0.1, bad_value, 0.2])
            # Require the guard to refuse the bad score.
            with self.assertRaises(ValueError):
                # Build the payload from the bad scores.
                build_validation_arrays(
                    _model_a_frame(), scores, "model_a", expected_rows=3
                )

    # Refuse a score vector that is not aligned with the frame.
    def test_rejects_score_length_mismatch(self):
        # Require the guard to refuse an unaligned vector.
        with self.assertRaises(ValueError):
            # Pass two scores for three rows.
            build_validation_arrays(
                _model_a_frame(), np.array([0.1, 0.2]), "model_a", expected_rows=3
            )

    # Refuse labels outside the binary contract.
    def test_rejects_non_binary_labels(self):
        # Copy the toy frame and plant a label value of two.
        frame = _model_a_frame()
        # Write the invalid label into one row.
        frame.loc[0, "label"] = 2
        # Require the guard to refuse the invalid label.
        with self.assertRaises(ValueError):
            # Build the payload from the invalid frame.
            build_validation_arrays(
                frame, np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=3
            )

    # Require the output dtypes that the saved test-score files already use.
    def test_payload_dtypes_match_saved_test_scores(self):
        # Build the checked Model A payload.
        arrays = build_validation_arrays(
            _model_a_frame(), np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=3
        )
        # Require int64 for the event key.
        self.assertEqual(arrays["event_sequence"].dtype, np.dtype(np.int64))
        # Require int64 for the time step.
        self.assertEqual(arrays["step"].dtype, np.dtype(np.int64))
        # Require int64 for the label.
        self.assertEqual(arrays["label"].dtype, np.dtype(np.int64))
        # Require float64 for the score.
        self.assertEqual(arrays["score"].dtype, np.dtype(np.float64))


# Cover scoring through the frozen estimator interface.
class PredictScoresTests(unittest.TestCase):
    # Use a toy estimator so no real model file is loaded.
    class _ToyModel:
        # Return a fixed two-column probability matrix.
        def predict_proba(self, matrix):
            # Produce two classes with distinguishable columns.
            return np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]], dtype=float)

    # Require the positive-class column, matching the saved test-score path.
    def test_uses_positive_class_column(self):
        # Score a toy matrix with the toy estimator.
        scores = predict_positive_scores(self._ToyModel(), np.zeros((3, 2)))
        # Require the second column exactly.
        self.assertEqual(scores.tolist(), [0.2, 0.7, 0.4])

    # Require float64 output so the npz file keeps the saved dtype contract.
    def test_returns_float64(self):
        # Score a toy matrix with the toy estimator.
        scores = predict_positive_scores(self._ToyModel(), np.zeros((3, 2)))
        # Require the saved-score dtype.
        self.assertEqual(scores.dtype, np.dtype(np.float64))

    # Refuse an estimator without a supervised probability interface.
    def test_rejects_missing_predict_proba(self):
        # Require the guard to refuse an unsupervised object.
        with self.assertRaises(ValueError):
            # Pass an object with no scoring method.
            predict_positive_scores(object(), np.zeros((3, 2)))


# Cover the score-file writer and path contract.
class ScoreFileTests(unittest.TestCase):
    # Require the exact output filename for one dataset and estimator.
    def test_validation_scores_path_names_dataset_and_estimator(self):
        # Resolve one output path under a temporary root.
        path = validation_scores_path(Path("artifacts") / "policy_study", "model_a", "xgboost")
        # Require the exact filename pattern.
        self.assertEqual(
            path.name, "validation_scores_model_a_xgboost.npz"
        )

    # Require a Model A round trip with the required columns.
    def test_model_a_round_trip(self):
        # Build the checked Model A payload.
        arrays = build_validation_arrays(
            _model_a_frame(), np.array([0.1, 0.9, 0.2]), "model_a", expected_rows=3
        )
        # Use a temporary directory so no repository artifact is created.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the temporary score file.
            path = Path(directory) / "validation_scores_model_a_xgboost.npz"
            # Write the checked payload.
            save_validation_scores(path, arrays)
            # Read the file back without pickle.
            with np.load(path, allow_pickle=False) as loaded:
                # Require exactly the four Model A arrays.
                self.assertEqual(
                    sorted(loaded.files),
                    ["event_sequence", "label", "score", "step"],
                )
                # Require the scores to round trip exactly.
                self.assertEqual(loaded["score"].tolist(), [0.1, 0.9, 0.2])
                # Require the steps to round trip exactly.
                self.assertEqual(loaded["step"].tolist(), [501, 560, 620])

    # Require an IEEE-CIS round trip with the metadata scalars used by the test files.
    def test_ieee_round_trip_includes_metadata(self):
        # Build the checked IEEE payload.
        arrays = build_validation_arrays(
            _ieee_frame(), np.array([0.1, 0.9, 0.2]), "ieee_cis_primary", expected_rows=3
        )
        # Use a temporary directory so no repository artifact is created.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the temporary score file.
            path = Path(directory) / "validation_scores_ieee_cis_primary_xgboost.npz"
            # Write the checked payload with its frozen metadata.
            save_validation_scores(
                path, arrays, config="primary", estimator="xgboost"
            )
            # Read the file back without pickle.
            with np.load(path, allow_pickle=False) as loaded:
                # Require the transaction key plus the scalar metadata.
                self.assertIn("TransactionID", loaded.files)
                # Require the exact configuration metadata value.
                self.assertEqual(str(loaded["config"]), "primary")
                # Require the exact estimator metadata value.
                self.assertEqual(str(loaded["estimator"]), "xgboost")


# Guard the direct test entry point.
if __name__ == "__main__":
    # Run every test in this module.
    unittest.main()
