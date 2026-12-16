# Purpose: Verify K5 broker-free percentile, stage timing, and fraud-metric guard helpers.
# Inputs: Fixed latency samples, named stage durations per event, and clean/violating report dictionaries.
# Outputs: unittest pass/fail results for percentile definitions, stage sums, and forbidden report keys.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_kafka_latency -v
# Used by: the K5 latency harness gate and the full repository test suite.

# Use unittest for the repository test style.
import unittest

# Try the K5 helpers so the red run reports the missing module clearly.
try:
    # Import the percentile, stage-timer, and fraud-metric guard helpers.
    from src.streaming.step03_measure_latency import (
        StageTimer,
        assert_no_fraud_metrics,
        summarize_latencies,
    )
# Capture an import failure for the explicit per-test assertion.
except Exception as helper_error:
    # Keep a placeholder so this module can be collected during the red run.
    StageTimer = None
    # Keep a placeholder for the percentile helper during the red run.
    summarize_latencies = None
    # Keep a placeholder for the fraud-metric guard during the red run.
    assert_no_fraud_metrics = None
    # Remember the original import failure message.
    HELPER_IMPORT_ERROR = helper_error
# Clear the error text when the helpers import successfully.
else:
    # No helper import error needs to be reported.
    HELPER_IMPORT_ERROR = None

# Hold the broker-free K5 helper tests.
class KafkaLatencyHelperTests(unittest.TestCase):
    # Fail clearly when the K5 helper module is still missing.
    def _require_helpers(self):
        # Require the percentile helper to be available.
        self.assertIsNotNone(
            summarize_latencies,
            f"K5 percentile helper import failed: {HELPER_IMPORT_ERROR}",
        )
        # Require the stage timer to be available.
        self.assertIsNotNone(
            StageTimer,
            f"K5 stage timer import failed: {HELPER_IMPORT_ERROR}",
        )
        # Require the fraud-metric guard to be available.
        self.assertIsNotNone(
            assert_no_fraud_metrics,
            f"K5 fraud-metric guard import failed: {HELPER_IMPORT_ERROR}",
        )

    # Check percentile definitions for a single sample.
    def test_percentiles_defined_for_one_sample(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Summarize one positive sample.
        summary = summarize_latencies([7.0])
        # Require one counted sample.
        self.assertEqual(summary["count"], 1)
        # Require p50 to equal the only sample.
        self.assertEqual(summary["p50"], 7.0)
        # Require p95 to equal the only sample.
        self.assertEqual(summary["p95"], 7.0)
        # Require p99 to equal the only sample.
        self.assertEqual(summary["p99"], 7.0)
        # Require max to equal the only sample.
        self.assertEqual(summary["max"], 7.0)

    # Check percentile definitions and interpolation for two samples.
    def test_percentiles_defined_for_two_samples(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Summarize two ordered samples.
        summary = summarize_latencies([10.0, 20.0])
        # Require two counted samples.
        self.assertEqual(summary["count"], 2)
        # Require the linear-interpolation median.
        self.assertEqual(summary["p50"], 15.0)
        # Require the linear-interpolation 95th percentile.
        self.assertEqual(summary["p95"], 19.5)
        # Require the linear-interpolation 99th percentile.
        self.assertEqual(summary["p99"], 19.9)
        # Require max to be the larger sample.
        self.assertEqual(summary["max"], 20.0)

    # Check that an empty sample list is rejected.
    def test_percentiles_reject_empty_input(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Require an empty sample list to raise a clear value error.
        with self.assertRaises(ValueError):
            # Call the percentile helper with no samples.
            summarize_latencies([])

    # Check that named stage durations sum per event and across events.
    def test_stage_timer_sums_named_stages_per_event(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Build a fresh stage timer.
        timer = StageTimer()
        # Record the first part of event zero's poll stage.
        timer.record(0, "poll", 0.1)
        # Record the second part of event zero's poll stage.
        timer.record(0, "poll", 0.2)
        # Record event zero's engine stage.
        timer.record(0, "engine", 0.4)
        # Record event one's poll stage.
        timer.record(1, "poll", 0.3)
        # Require repeated stages to sum for event zero.
        self.assertAlmostEqual(timer.event_totals()[0], 0.7)
        # Require event one's named stages to sum independently.
        self.assertAlmostEqual(timer.event_totals()[1], 0.3)
        # Require the poll stage total across both events.
        self.assertAlmostEqual(timer.stage_totals()["poll"], 0.6)
        # Require the engine stage total to remain separate.
        self.assertAlmostEqual(timer.stage_totals()["engine"], 0.4)

    # Check that a clean operational report passes the fraud-metric guard.
    def test_fraud_metric_guard_accepts_clean_report(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Build a report with operational keys only.
        report = {
            "event_count": 2,
            "elapsed_seconds": 1.5,
            "stages": {"poll": {"p50": 0.1, "p95": 0.2}},
        }
        # Require the clean report to pass without raising.
        assert_no_fraud_metrics(report)

    # Check that every forbidden fraud-metric key is rejected, including nested keys.
    def test_fraud_metric_guard_rejects_each_forbidden_key(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Walk every forbidden fraud metric name.
        for metric_name in ("precision", "recall", "auc", "accuracy", "f1"):
            # Use a subtest to name the rejected metric.
            with self.subTest(metric_name=metric_name):
                # Build a nested report containing one forbidden key.
                report = {"metrics": {metric_name: 1.0}}
                # Require the guard to reject the forbidden key.
                with self.assertRaises(ValueError):
                    # Validate the violating report.
                    assert_no_fraud_metrics(report)

    # Check that key matching is case-insensitive inside nested mappings.
    def test_fraud_metric_guard_rejects_case_insensitive_nested_key(self):
        # Require the K5 helpers before calling them.
        self._require_helpers()
        # Build a nested report with a capitalized forbidden key.
        report = {"metrics": {"AUC": 0.5}}
        # Require the guard to reject the capitalized key too.
        with self.assertRaises(ValueError):
            # Validate the violating report.
            assert_no_fraud_metrics(report)


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
