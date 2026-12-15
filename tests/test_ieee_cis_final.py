# Purpose: Failing-first tests for the IEEE-CIS Round I3b final-stage helpers.
# Inputs: Small synthetic arrays and temporary directories only; no real IEEE-CIS data or frozen models are read.
# Outputs: Unittest pass/fail results for block ids, time slices, single-feature AUC, score files, and bootstrap checks.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ieee_cis_final -v
# Used by: The guarded final-stage implementation and its test suite.
import tempfile  # Use temporary directories for score-file round trips.
import unittest  # Use the repository's unittest style.
from pathlib import Path  # Resolve temporary paths.
import numpy as np  # Build small array fixtures.
import pandas as pd  # Build a small score-frame fixture.
from src.models.ieee_cis.final_stage import (  # Import the new final-stage helpers under test.
    assert_bootstrap_point_matches,  # Test the point-estimate equality assertion.
    bootstrap_scores,  # Test the whole-block bootstrap wrapper.
    final_runs_path,  # Test the per-configuration final log path.
    load_test_scores,  # Test the score-file loader.
    save_test_scores,  # Test the score-file writer.
    single_feature_auc,  # Test univariate AUC on finite rows.
    single_feature_scan,  # Test the train/validation feature scan.
    test_scores_path,  # Test the per-estimator score path.
    time_slice_ids,  # Test seven-day slice assignment.
    time_slice_metrics,  # Test per-slice metric output.
)  # Finish the helper import.
# Define a small block-bootstrap fixture.
def _bootstrap_fixture():  # Build labels, scores, steps, threshold, and block size.
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=int)  # Use both classes in every block.
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.4, 0.6], dtype=float)  # Use distinct finite scores.
    steps = np.array([100, 101, 102, 103, 124, 125, 126, 127], dtype=np.int64)  # Use two 24-step blocks.
    return labels, scores, steps, 0.5, 24  # Return the fixed fixture.
# Cover the test-fixture helpers.
class FinalPathTests(unittest.TestCase):  # Cover deterministic artifact paths.
    def test_final_runs_path_is_per_configuration(self):  # Check the guard log path.
        path = final_runs_path("models/ieee_cis", "primary")  # Build one path.
        self.assertEqual(path, Path("models/ieee_cis") / "primary" / "final_runs.jsonl")  # Assert the exact path.
    def test_test_scores_path_names_estimator(self):  # Check the per-estimator score path.
        path = test_scores_path("models/ieee_cis", "primary", "xgboost")  # Build one path.
        self.assertEqual(path, Path("models/ieee_cis") / "primary" / "test_scores_xgboost.npz")  # Assert the exact path.
# Cover seven-day slice assignment.
class TimeSliceTests(unittest.TestCase):  # Cover slice ids and per-slice metrics.
    def test_time_slice_ids_start_at_first_step(self):  # Check boundary behavior.
        steps = np.array([24, 25, 191, 192, 193], dtype=np.int64)  # Use 168-step boundaries.
        ids = time_slice_ids(steps, 24, 168)  # Assign seven-day slices.
        self.assertEqual(ids.tolist(), [0, 0, 0, 1, 1])  # Assert exact slice ids.
    def test_time_slice_metrics_report_both_classes_and_nan(self):  # Check metrics with one-class slices.
        steps = np.array([0, 1, 168, 169, 336, 337], dtype=np.int64)  # Build three slices.
        labels = np.array([0, 1, 0, 1, 1, 1], dtype=int)  # Make the first two slices mixed and the last one-class.
        scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7], dtype=float)  # Make the mixed slices perfectly ranked.
        rows = time_slice_metrics(steps, labels, scores, 0, 168)  # Compute slice evidence.
        self.assertEqual(len(rows), 3)  # Assert one row per non-empty slice.
        self.assertAlmostEqual(rows[0]["pr_auc"], 1.0)  # Assert the first mixed slice PR-AUC.
        self.assertAlmostEqual(rows[0]["roc_auc"], 1.0)  # Assert the first mixed slice ROC-AUC.
        self.assertTrue(np.isnan(rows[2]["pr_auc"]))  # Assert the one-class slice PR-AUC is NaN.
        self.assertTrue(np.isnan(rows[2]["roc_auc"]))  # Assert the one-class slice ROC-AUC is NaN.
# Cover univariate AUC behavior.
class SingleFeatureAucTests(unittest.TestCase):  # Cover finite-row AUC and flagging.
    def test_single_feature_auc_handles_direction_constant_and_nan(self):  # Check the three key cases.
        labels = np.array([0, 0, 1, 1], dtype=int)  # Build balanced labels.
        self.assertAlmostEqual(single_feature_auc(np.array([0.0, 1.0, 2.0, 3.0]), labels), 1.0)  # Assert perfect direction.
        self.assertAlmostEqual(single_feature_auc(np.array([3.0, 2.0, 1.0, 0.0]), labels), 0.0)  # Assert inverse direction.
        self.assertAlmostEqual(single_feature_auc(np.array([1.0, 1.0, 1.0, 1.0]), labels), 0.5)  # Assert constant chance.
        values = np.array([0.0, np.nan, 2.0, 3.0])  # Drop one NaN row.
        self.assertAlmostEqual(single_feature_auc(values, labels), 1.0)  # Assert finite rows still rank perfectly.
    def test_single_feature_scan_flags_extreme_auc(self):  # Check the train/validation scan rows and flags.
        frame = pd.DataFrame({"label": [0, 0, 1, 1], "perfect": [0.0, 1.0, 2.0, 3.0], "flat": [1.0, 1.0, 1.0, 1.0]})  # Build a tiny frame.
        rows = single_feature_scan(frame, ["perfect", "flat"], "train")  # Scan two features.
        by_name = {row["feature"]: row for row in rows}  # Index rows by feature.
        self.assertEqual(by_name["perfect"]["flag"], "high")  # Flag AUC at or above 0.90.
        self.assertEqual(by_name["flat"]["flag"], "none")  # Do not flag a constant feature.
# Cover score-file persistence.
class TestScoreFileTests(unittest.TestCase):  # Cover the npz round trip.
    def test_save_and_load_test_scores_round_trip(self):  # Check all arrays and metadata.
        frame = pd.DataFrame({"TransactionID": [1, 2], "event_sequence": [5, 6], "step": [10, 11], "label": [0, 1]})  # Build a tiny test frame.
        scores = np.array([0.25, 0.75], dtype=float)  # Build two scores.
        with tempfile.TemporaryDirectory() as directory:  # Use a temporary directory.
            path = Path(directory) / "test_scores_xgboost.npz"  # Resolve the score file.
            save_test_scores(path, frame, scores, "primary", "xgboost")  # Write the score file.
            loaded = load_test_scores(path)  # Read the score file back.
        self.assertEqual(loaded["TransactionID"].tolist(), [1, 2])  # Assert IDs round trip.
        self.assertEqual(loaded["label"].tolist(), [0, 1])  # Assert labels round trip.
        self.assertEqual(loaded["score"].tolist(), [0.25, 0.75])  # Assert scores round trip.
        self.assertEqual(str(loaded["config"]), "primary")  # Assert config metadata round trips.
        self.assertEqual(str(loaded["estimator"]), "xgboost")  # Assert estimator metadata round trips.
# Cover the bootstrap wrapper and point-equality assertion.
class BootstrapWrapperTests(unittest.TestCase):  # Cover whole-block bootstrap behavior.
    def test_bootstrap_point_matches_unresampled_metrics(self):  # Check the required equality guard.
        labels, scores, steps, threshold, block_size = _bootstrap_fixture()  # Read the fixture.
        payload = bootstrap_scores(labels, scores, threshold, steps, block_size, 20, 0)  # Run the wrapper.
        direct = payload["bootstrap"]["point"]  # Read the unresampled point metrics.
        assert_bootstrap_point_matches(payload["bootstrap"], direct)  # Assert the wrapper's point equals itself.
        self.assertEqual(payload["block_summary"]["blocks"], 2)  # Assert two whole blocks were reported.
        self.assertEqual(payload["block_size"], 24)  # Assert the requested block size was reported.
        self.assertEqual(payload["bootstrap"]["n_resamples"], 20)  # Assert the requested resample count was reported.
# Run the tests when invoked directly.
if __name__ == "__main__":  # Guard direct execution.
    unittest.main()  # Start unittest.
