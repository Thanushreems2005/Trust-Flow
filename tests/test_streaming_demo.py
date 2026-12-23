# Purpose: Verify the K6 broker-free Model B demo summary, flag count, guard, and argument validation.
# Inputs: An in-memory FakeBroker, captured demo output, the frozen Model B threshold, and CLI arguments.
# Outputs: unittest pass/fail results for the K6 demo contract with no real Kafka broker.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_demo -v
# Used by: the K6 packaging gate and the full repository test suite.

# Capture printed demo output in memory.
import contextlib

# Force immediate garbage collection so any leaked CSV handle warning surfaces inside the test.
import gc

# Read demo output lines for JSON parsing.
import io

# Parse the final summary and flagged score lines.
import json

# Resolve the frozen Model B artifact directory.
from pathlib import Path

# Capture destructor-raised ResourceWarnings through the unraisable hook.
import sys

# Use unittest for the repository test style.
import unittest

# Turn ResourceWarning into an error for the regression test.
import warnings

# Import the in-memory broker used by the fake demo.
from src.streaming.fake_broker import FakeBroker

# Load the frozen Model B threshold through the allowed adapter loader.
from src.streaming.model_adapter import load_frozen_model

# Import the K5 guard that rejects forbidden fraud-metric report keys.
from src.streaming.step03_measure_latency import assert_no_fraud_metrics

# Try the K6 demo module so the red run reports its missing module clearly.
try:
    # Import the demo runner and CLI entry point.
    from src.streaming.step04_demo import main, run_demo
# Capture an import failure for the explicit per-test assertion.
except Exception as demo_error:
    # Keep a placeholder so this module can be collected during the red run.
    main = None
    # Keep a placeholder for the demo runner during the red run.
    run_demo = None
    # Remember the original import failure message.
    DEMO_IMPORT_ERROR = demo_error
# Clear the error text when the demo module imports successfully.
else:
    # No demo import error needs to be reported.
    DEMO_IMPORT_ERROR = None


# Hold the broker-free K6 demo tests.
class StreamingDemoTests(unittest.TestCase):
    # Fail clearly when the K6 demo module is still missing.
    def _require_demo(self):
        # Require the demo runner to be available.
        self.assertIsNotNone(
            run_demo,
            f"K6 demo runner import failed: {DEMO_IMPORT_ERROR}",
        )
        # Require the CLI entry point to be available.
        self.assertIsNotNone(
            main,
            f"K6 demo main import failed: {DEMO_IMPORT_ERROR}",
        )

    # Run a broker-free 200-event demo and return its output, summary, and broker.
    def _run_200(self):
        # Require the K6 demo helpers first.
        self._require_demo()
        # Build a fresh in-memory broker with the demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Capture all printed demo output.
        output = io.StringIO()
        # Run the 200-event Model B demo through the fake broker.
        summary = run_demo(
            event_limit=200,
            broker_name="fake",
            broker=broker,
            stream=output,
        )
        # Return the captured output, summary, and broker records.
        return output.getvalue(), summary, broker

    # Parse the final summary JSON line from captured demo output.
    def _parse_summary(self, text):
        # Find the summary line printed by the demo.
        summary_lines = [
            line[len("SUMMARY_JSON: ") :]
            for line in text.splitlines()
            if line.startswith("SUMMARY_JSON: ")
        ]
        # Require exactly one final summary line.
        self.assertEqual(len(summary_lines), 1)
        # Parse and return the summary dictionary.
        return json.loads(summary_lines[0])

    # Parse every flagged score JSON line from captured demo output.
    def _parse_flagged(self, text):
        # Find the flagged-score lines printed by the demo.
        flagged_lines = [
            line[len("FLAGGED_SCORE_JSON: ") :]
            for line in text.splitlines()
            if line.startswith("FLAGGED_SCORE_JSON: ")
        ]
        # Parse each flagged score payload.
        return [json.loads(line) for line in flagged_lines]

    # Check that 200 Model B events print the required final summary.
    def test_demo_prints_final_summary_with_required_fields(self):
        # Run the 200-event fake-broker demo.
        text, summary, _broker = self._run_200()
        # Parse the printed summary line.
        printed = self._parse_summary(text)
        # Require the printed and returned summaries to agree.
        self.assertEqual(printed, summary)
        # Require the required summary keys to be present.
        required = {"events", "scores", "flags", "late", "skipped", "elapsed_seconds"}
        # Reject a summary that omits any required field.
        self.assertTrue(required.issubset(printed.keys()))
        # Require all 200 raw events to be processed.
        self.assertEqual(printed["events"], 200)
        # Require all 200 Model B events to be scored.
        self.assertEqual(printed["scores"], 200)
        # Require no late events in the ordered fake replay.
        self.assertEqual(printed["late"], 0)
        # Require no skipped events in the ordered fake replay.
        self.assertEqual(printed["skipped"], 0)
        # Require a non-negative elapsed seconds value.
        self.assertGreaterEqual(printed["elapsed_seconds"], 0.0)

    # Check that the summary flag count equals the count of scores at or above threshold.
    def test_flags_count_equals_scores_at_or_above_threshold(self):
        # Run the 200-event fake-broker demo to collect output and broker records.
        text, summary, broker = self._run_200()
        # Load the frozen Model B adapter only to read its threshold.
        adapter = load_frozen_model("B", Path("models/model_b"))
        # Read every score payload from the broker records.
        score_values = [
            float(record["value"]["score"])
            for record in broker.records("scores")
        ]
        # Count scores meeting the exact inclusive threshold rule.
        expected_flags = sum(
            1 for score in score_values if score >= adapter.threshold
        )
        # Require the summary flag count to match the threshold rule.
        self.assertEqual(summary["flags"], expected_flags)
        # Parse the printed flagged-score payloads.
        flagged = self._parse_flagged(text)
        # Require exactly one printed flagged line per flagged score.
        self.assertEqual(len(flagged), expected_flags)
        # Require every printed flagged score to pass the threshold.
        for row in flagged:
            # Compare the printed score against the frozen threshold.
            self.assertGreaterEqual(float(row["score"]), adapter.threshold)
            # Require the printed flag decision to be true.
            self.assertIs(row["flag"], True)
        # Require every stored score flag to match score >= threshold.
        for record in broker.records("scores"):
            # Read the score and stored flag for one record.
            value = record["value"]
            # Compare the stored flag against the frozen threshold rule.
            self.assertEqual(value["flag"], float(value["score"]) >= adapter.threshold)

    # Check that the final summary passes the K5 forbidden-metric-key guard.
    def test_summary_passes_fraud_metric_guard(self):
        # Run the 200-event fake-broker demo.
        _text, summary, _broker = self._run_200()
        # Require the summary to contain no forbidden fraud metric key.
        assert_no_fraud_metrics(summary)

    # Check that a few-event fake demo closes the early-stopped CSV reader without ResourceWarning.
    def test_demo_closes_csv_generator_without_resource_warning(self):
        # Require the K6 demo helpers first.
        self._require_demo()
        # Build a fresh in-memory broker with the demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Capture demo output without printing to stdout.
        output = io.StringIO()
        # Track any warning error ignored by a file-handle destructor.
        unraisable = []
        # Save the default hook so it can be restored after the demo run.
        previous_hook = sys.unraisablehook
        # Capture destructor-raised ResourceWarning errors as unraisable events.
        def _record_unraisable(unraisable_args):
            # Store the exception raised while Python ignored destructor errors.
            unraisable.append(unraisable_args.exc_value)
        # Install the temporary unraisable hook for this demo run.
        sys.unraisablehook = _record_unraisable
        # Always restore the process hook even if the demo fails.
        try:
            # Turn any unclosed CSV handle warning into a test error.
            with warnings.catch_warnings():
                # Treat ResourceWarning as an error as required by the regression contract.
                warnings.simplefilter("error", ResourceWarning)
                # Run the demo on a few events so the bounded prefix stops the CSV generator early.
                summary = run_demo(
                    event_limit=3,
                    broker_name="fake",
                    broker=broker,
                    stream=output,
                )
                # Force immediate collection so any remaining unclosed handle warning surfaces here.
                gc.collect()
        # Restore the original unraisable hook after collection completes.
        finally:
            # Reset the process hook to its previous value.
            sys.unraisablehook = previous_hook
        # Re-raise the first ignored ResourceWarning error so the regression test fails RED.
        if unraisable:
            # Raise the captured warning error directly for a clear test failure.
            raise unraisable[0]
        # Require all three requested events to be processed.
        self.assertEqual(summary["events"], 3)

    # Check that zero and negative event counts are rejected.
    def test_non_positive_events_rejected(self):
        # Require the K6 demo helpers first.
        self._require_demo()
        # Walk both invalid non-positive event limits.
        for value in (0, -1):
            # Use a subtest to name the rejected argument value.
            with self.subTest(value=value):
                # Require direct demo calls to reject the invalid value.
                with self.assertRaises(ValueError):
                    # Call the demo runner with the invalid event count.
                    run_demo(
                        event_limit=value,
                        broker_name="fake",
                        stream=io.StringIO(),
                    )
                # Require CLI calls to reject the invalid value with argparse exit.
                with self.assertRaises(SystemExit) as raised:
                    # Suppress argparse stderr while exercising rejection.
                    with contextlib.redirect_stderr(io.StringIO()):
                        # Invoke the CLI with the invalid event count.
                        main(["--events", str(value), "--broker", "fake"])
                # Require a nonzero CLI rejection status.
                self.assertNotEqual(raised.exception.code, 0)


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
