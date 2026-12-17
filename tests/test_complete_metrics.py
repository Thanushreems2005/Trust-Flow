# Purpose: Define the failing-first contract for complete binary classification metrics and do-nothing rows.
# Inputs: Toy confusion counts and toy label/score arrays only; no real score file or model file is opened.
# Outputs: Unittest pass/fail results for accuracy, precision, recall, specificity, F1, balanced accuracy, MCC, do-nothing rows, and count conservation.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_complete_metrics -v
# Used by: the P6 complete-metrics implementation in src/models/step_report_complete_metrics.py and the results report.

# Use math.isnan so NaN assertions do not depend on NaN equality.
import math

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Build toy label and score arrays without opening any saved score file.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.models.step_report_complete_metrics import (
    # Compute the full metric set from toy confusion counts.
    classification_metrics,
    # Derive toy confusion counts from labels and scores under the flag rule.
    confusion_counts,
    # Build the all-negative do-nothing row for a dataset.
    do_nothing_metrics,
    # Compute MCC separately so the zero-denominator rule can be tested directly.
    matthews_corrcoef,
)


# Cover the complete metric formulas on a fixed toy confusion matrix.
class CompleteMetricCountTests(unittest.TestCase):
    # Verify all seven requested metrics from TP=40, FP=10, FN=20, TN=30.
    def test_classification_metrics_from_counts(self):
        # Compute the metric dictionary for the fixed toy counts.
        metrics = classification_metrics(40, 10, 20, 30)
        # Confirm the rows total is the sum of all four confusion cells.
        self.assertEqual(metrics["rows"], 100)
        # Confirm accuracy is (TP + TN) / rows.
        self.assertAlmostEqual(metrics["accuracy"], 0.70, places=12)
        # Confirm precision is TP / (TP + FP).
        self.assertAlmostEqual(metrics["precision"], 0.80, places=12)
        # Confirm recall is TP / (TP + FN).
        self.assertAlmostEqual(metrics["recall"], 2.0 / 3.0, places=12)
        # Confirm specificity is TN / (TN + FP).
        self.assertAlmostEqual(metrics["specificity"], 0.75, places=12)
        # Confirm F1 is 2TP / (2TP + FP + FN).
        self.assertAlmostEqual(metrics["f1"], 80.0 / 110.0, places=12)
        # Confirm balanced accuracy is the mean of recall and specificity.
        self.assertAlmostEqual(metrics["balanced_accuracy"], 17.0 / 24.0, places=12)
        # Confirm MCC uses the four-cell numerator and geometric-mean denominator.
        expected_mcc = 1000.0 / math.sqrt(50 * 60 * 40 * 50)
        # Compare the computed MCC with the hand-derived value.
        self.assertAlmostEqual(metrics["mcc"], expected_mcc, places=12)

    # Verify the flag rule is score >= threshold and every row lands in one cell.
    def test_flag_rule_and_count_conservation(self):
        # Build six toy labels with three positives and three negatives.
        labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
        # Put two rows exactly on the threshold to prove the >= boundary is inclusive.
        scores = np.array([0.9, 0.5, 0.2, 0.8, 0.5, 0.1], dtype=np.float64)
        # Compute counts at the inclusive threshold.
        counts = confusion_counts(labels, scores, 0.5)
        # Confirm TP includes the positive row exactly at the threshold.
        self.assertEqual(counts["tp"], 2)
        # Confirm FP includes the negative row exactly at the threshold.
        self.assertEqual(counts["fp"], 2)
        # Confirm FN is the low-scoring positive row.
        self.assertEqual(counts["fn"], 1)
        # Confirm TN is the low-scoring negative row.
        self.assertEqual(counts["tn"], 1)
        # Confirm rows equals the label array length.
        self.assertEqual(counts["rows"], 6)
        # Confirm TP + FP + FN + TN equals the row count.
        self.assertEqual(
            counts["tp"] + counts["fp"] + counts["fn"] + counts["tn"],
            counts["rows"],
        )

    # Verify the do-nothing row has the required prevalence and zero-skill values.
    def test_do_nothing_row(self):
        # Build a toy dataset with 100 rows and 5 positives.
        metrics = do_nothing_metrics(rows=100, positives=5)
        # Confirm all-negative predictions produce no true positives or false positives.
        self.assertEqual((metrics["tp"], metrics["fp"]), (0, 0))
        # Confirm all positives become false negatives and all negatives true negatives.
        self.assertEqual((metrics["fn"], metrics["tn"]), (5, 95))
        # Confirm accuracy is 1 - prevalence.
        self.assertAlmostEqual(metrics["accuracy"], 0.95, places=12)
        # Confirm precision is undefined when no row is flagged.
        self.assertTrue(math.isnan(metrics["precision"]))
        # Confirm recall is zero when positive rows exist but none are flagged.
        self.assertEqual(metrics["recall"], 0.0)
        # Confirm specificity is one for all-negative predictions.
        self.assertEqual(metrics["specificity"], 1.0)
        # Confirm F1 is zero when no true positives are flagged.
        self.assertEqual(metrics["f1"], 0.0)
        # Confirm balanced accuracy is 0.5 for all-negative predictions.
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5, places=12)
        # Confirm the do-nothing row carries MCC 0 by the baseline convention.
        self.assertEqual(metrics["mcc"], 0.0)

    # Verify MCC returns NaN when the denominator is zero.
    def test_mcc_zero_denominator_is_nan(self):
        # Use an all-negative prediction matrix whose MCC denominator is zero.
        self.assertTrue(math.isnan(matthews_corrcoef(0, 0, 5, 95)))
        # Confirm the general metric function also propagates NaN for that matrix.
        self.assertTrue(math.isnan(classification_metrics(0, 0, 5, 95)["mcc"]))
        # Confirm its precision is also NaN because no row is flagged.
        self.assertTrue(math.isnan(classification_metrics(0, 0, 5, 95)["precision"]))
