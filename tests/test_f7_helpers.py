# Purpose: Test the F7 block assignment, bootstrap resampler, and metric-at-threshold helpers.
# Inputs: Small synthetic arrays only; no model artifacts or frozen data are read.
# Outputs: A passing unittest suite for the helper contracts and undefined-metric behavior.
# How to run: .venv\Scripts\python.exe -m unittest discover -s tests -p "test_f7_helpers.py" -v
# Used by: the F7 confidence-interval and logistic-shuffle implementation.
import unittest  # Use the standard unittest framework.
import numpy as np  # Use small synthetic arrays for helper tests.
from src.models.f7_utils import (  # Import the new F7 helper functions.
    assign_blocks,  # Test block-id assignment.
    block_bootstrap_indices,  # Test whole-block resampling.
    block_summary,  # Test block counts and the last partial block.
    metric_at_threshold,  # Test defined and undefined metric cases.
)  # Finish the helper import.
class BlockAssignmentTests(unittest.TestCase):  # Cover the block-id contract.
    def test_24_step_blocks(self):  # Check block ids for the 24-step rule.
        steps = np.array([621, 644, 645, 668, 669, 692, 693, 716, 717, 740, 741, 743])  # Use boundary steps.
        ids = assign_blocks(steps, 621, 24)  # Assign 24-step blocks from the test start.
        self.assertEqual(ids.tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])  # Assert exact block ids.
    def test_12_step_blocks(self):  # Check block ids for the sensitivity rule.
        steps = np.array([621, 632, 633, 644, 645, 656, 657, 668, 669, 680, 681, 692, 693, 704, 705, 716, 717, 728, 729, 740, 741, 742, 743])  # Use boundary steps.
        ids = assign_blocks(steps, 621, 12)  # Assign 12-step blocks from the test start.
        self.assertEqual(ids.tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10])  # Assert exact block ids.
    def test_block_summary_reports_last_partial(self):  # Check block counts and the partial tail.
        steps = np.array([621, 632, 633, 644, 645, 656, 657, 668, 669, 680, 681, 692, 693, 704, 705, 716, 717, 728, 729, 740, 741, 742, 743])  # Reuse the 12-step boundaries.
        ids = assign_blocks(steps, 621, 12)  # Assign the 12-step blocks.
        summary = block_summary(ids, 12, 621, steps)  # Summarise the blocks.
        self.assertEqual(summary["blocks"], 11)  # Assert the block count.
        self.assertEqual(summary["last_block_step_width"], 3)  # Assert the partial step width.
        self.assertEqual(summary["last_partial_block_size"], 3)  # Assert the partial tail size.
        self.assertEqual(summary["last_partial_block_rows"], 3)  # Assert the partial tail row count.
class BlockBootstrapTests(unittest.TestCase):  # Cover whole-block resampling.
    def test_resampler_keeps_whole_blocks_and_is_deterministic(self):  # Check structure and seeding.
        block_ids = np.array([0, 0, 1, 1, 1, 2])  # Use blocks with sizes 2, 3, and 1.
        first = list(block_bootstrap_indices(block_ids, 5, 0))  # Draw five seeded resamples.
        second = list(block_bootstrap_indices(block_ids, 5, 0))  # Repeat the same seeded draws.
        self.assertEqual(len(first), 5)  # Assert the requested resample count.
        for left, right in zip(first, second):  # Compare every resample pair.
            self.assertTrue(np.array_equal(left, right))  # Assert identical seeded indices.
        for sample in first:  # Check every resample.
            self.assertGreaterEqual(sample.size, 3)  # Assert at least one whole copy of each block.
            counts = np.bincount(block_ids[sample], minlength=3)  # Count rows from each block.
            self.assertEqual(int(counts[0]) % 2, 0)  # Assert whole copies of block 0.
            self.assertEqual(int(counts[1]) % 3, 0)  # Assert whole copies of block 1.
            self.assertEqual(int(counts[2]) % 1, 0)  # Assert whole copies of block 2.
class MetricAtThresholdTests(unittest.TestCase):  # Cover defined and undefined metric cases.
    def test_no_positives_is_undefined(self):  # Check a resample with no positives.
        metrics = metric_at_threshold(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)  # Compute undefined metrics.
        self.assertTrue(np.isnan(metrics["pr_auc"]))  # Assert undefined PR-AUC.
        self.assertTrue(np.isnan(metrics["roc_auc"]))  # Assert undefined ROC-AUC.
        self.assertTrue(np.isnan(metrics["precision"]))  # Assert undefined precision with no predicted positives.
        self.assertTrue(np.isnan(metrics["recall"]))  # Assert undefined recall with no positives.
    def test_no_predicted_positives_makes_precision_undefined(self):  # Check a resample below threshold.
        metrics = metric_at_threshold(np.array([0, 1]), np.array([0.1, 0.2]), 0.5)  # Predict no positives.
        self.assertTrue(np.isnan(metrics["precision"]))  # Assert undefined precision.
        self.assertEqual(metrics["recall"], 0.0)  # Assert defined zero recall.
        self.assertTrue(np.isfinite(metrics["pr_auc"]))  # Assert defined PR-AUC.
        self.assertTrue(np.isfinite(metrics["roc_auc"]))  # Assert defined ROC-AUC.
    def test_defined_metrics_at_threshold(self):  # Check a fully defined case.
        metrics = metric_at_threshold(np.array([0, 1]), np.array([0.1, 0.9]), 0.5)  # Score one positive above threshold.
        self.assertAlmostEqual(metrics["precision"], 1.0)  # Assert perfect precision.
        self.assertAlmostEqual(metrics["recall"], 1.0)  # Assert perfect recall.
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)  # Assert perfect PR-AUC.
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)  # Assert perfect ROC-AUC.
if __name__ == "__main__":  # Run the tests when this file is executed directly.
    unittest.main()  # Start unittest discovery.
