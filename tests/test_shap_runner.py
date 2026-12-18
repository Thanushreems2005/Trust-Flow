# Purpose: Define the failing-first contract for the S3b real SHAP runner helpers and output guards.
# Inputs: Tiny in-memory arrays, toy aggregate dictionaries, and fixed constants only; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for reason-line formatting, score consistency, alert-count checks, and aggregate row-level key rejection.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_shap_runner -v
# Used by: the S3b implementation in src/models/step_run_shap.py and the SHAP results round.

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Use numpy for small deterministic toy score arrays.
import numpy as np

# Import the runner helpers under test; this import fails first, which is the intended red state.
from src.models.step_run_shap import (
    # Reject row-level keys from any aggregate output payload.
    assert_no_row_level_keys,
    # Require the alert count to match the recorded TP+FP count.
    check_alert_count,
    # Require recomputed test scores to match saved scores within 1e-6.
    check_score_consistency,
    # Format one plain-English reason line from definition, observed value, and typical value.
    format_reason_line,
)


# Cover the reason-line text contract.
class ReasonLineTests(unittest.TestCase):
    # Require the line to join the definition, observed value, and sample-median typical value.
    def test_reason_line_has_definition_observed_and_typical_value(self):
        # Format a concrete reason line from fixed toy values.
        line = format_reason_line("Transaction amount.", 12.5, 4.25)
        # Require the exact definition plus observed and median-typical wording.
        self.assertEqual(
            line,
            "Transaction amount. Observed value: 12.5; typical value (sample median): 4.25.",
        )
        # Require the original definition to appear verbatim.
        self.assertIn("Transaction amount.", line)
        # Require the observed value to appear in the line.
        self.assertIn("12.5", line)
        # Require the sample-median typical value to appear in the line.
        self.assertIn("4.25", line)

    # Require a whole-number observed value to stay readable.
    def test_reason_line_formats_integers_without_trailing_decimal(self):
        # Format a line with integer-valued observations.
        line = format_reason_line("Hour of day.", 7, 12)
        # Require the integer formatting contract.
        self.assertEqual(
            line,
            "Hour of day. Observed value: 7; typical value (sample median): 12.",
        )


# Cover the saved-score consistency contract.
class ScoreConsistencyTests(unittest.TestCase):
    # Require identical scores to pass and report zero maximum error.
    def test_identical_scores_pass(self):
        # Build two matching toy score arrays.
        first = np.array([0.1, 0.5, 0.9], dtype=float)
        # Copy the same values as the saved array.
        second = first.copy()
        # Run the consistency check against the frozen 1e-6 tolerance.
        max_error = check_score_consistency(first, second)
        # Require an exact zero maximum difference.
        self.assertEqual(max_error, 0.0)

    # Require a difference just above 1e-6 to raise.
    def test_difference_above_tolerance_raises(self):
        # Build the recomputed toy score array.
        recomputed = np.array([0.1, 0.5, 0.9], dtype=float)
        # Offset one saved score by more than 1e-6.
        saved = np.array([0.1, 0.5, 0.9 + 5e-6], dtype=float)
        # Require the consistency check to stop the run.
        with self.assertRaises(ValueError):
            # Trigger the tolerance failure.
            check_score_consistency(recomputed, saved)

    # Require a difference exactly at 1e-6 to pass because the limit is inclusive.
    def test_difference_at_tolerance_passes(self):
        # Build the recomputed toy score array.
        recomputed = np.array([0.0, 0.5], dtype=float)
        # Offset one saved score by exactly 1e-6 in binary floating point.
        saved = np.array([1e-6, 0.5], dtype=float)
        # Run the consistency check and keep the measured maximum.
        max_error = check_score_consistency(recomputed, saved)
        # Require the measured maximum to sit at the tolerance.
        self.assertLessEqual(max_error, 1e-6)


# Cover the alert-count consistency contract.
class AlertCountTests(unittest.TestCase):
    # Require matching counts to pass as integers.
    def test_matching_count_passes(self):
        # Check the known Model B logistic alert count as a toy example.
        result = check_alert_count(238, 238)
        # Require the check to return the matched count.
        self.assertEqual(result, 238)

    # Require any mismatch to raise with both counts visible.
    def test_mismatched_count_raises(self):
        # Require the alert-count check to stop the run on a one-alert mismatch.
        with self.assertRaises(ValueError):
            # Trigger the mismatch with toy counts.
            check_alert_count(239, 238)


# Cover the aggregate-output row-level key guard.
class AggregateOutputTests(unittest.TestCase):
    # Require a clean aggregate payload to pass the recursive key audit.
    def test_clean_aggregate_payload_passes(self):
        # Build a nested aggregate payload with only summary keys.
        payload = {
            "model_a": {
                "alert_count": 1095,
                "top15": [{"feature": "amount", "mean_abs_shap": 0.25}],
                "layer_share": {"m1_transaction": 0.5},
            }
        }
        # Require the guard to return None for a clean aggregate payload.
        self.assertIsNone(assert_no_row_level_keys(payload))

    # Require every forbidden row-level key to be rejected at any nesting depth.
    def test_row_level_keys_are_rejected(self):
        # List the row-level keys forbidden from committed aggregate outputs.
        forbidden_keys = (
            "event_sequence",
            "step",
            "label",
            "score",
            "TransactionID",
            "nameOrig",
            "nameDest",
        )
        # Check every forbidden key one at a time.
        for key in forbidden_keys:
            # Build a top-level payload containing the forbidden key.
            payload = {"model_a": {"alert_count": 1}, key: [1, 2, 3]}
            # Require the guard to reject this payload.
            with self.assertRaises(ValueError):
                # Trigger the row-level key audit.
                assert_no_row_level_keys(payload)
            # Build a nested-list payload containing the same forbidden key.
            nested = {"model_a": {"examples": [{"feature": "amount", key: 1}]}}
            # Require the guard to reject nested row-level keys too.
            with self.assertRaises(ValueError):
                # Trigger the recursive row-level key audit.
                assert_no_row_level_keys(nested)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
