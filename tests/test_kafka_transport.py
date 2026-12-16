# Purpose: Verify K4c float64 JSON transport and strict score-topic comparison rules without a broker.
# Inputs: Fixed score values, the KafkaBroker JSON codec, and the K4c score-row comparison helper.
# Outputs: unittest pass/fail results for exact float64 round trips and comparison rejection cases.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_kafka_transport -v
# Used by: the K4c transport gate and the full repository test suite.

# Use struct to compare IEEE-754 float64 bytes exactly.
import struct

# Use unittest for the repository test style.
import unittest

# Import the KafkaBroker JSON encode/decode methods used on the wire.
from src.streaming.kafka_broker import KafkaBroker

# Try the K4c comparison helper so the red run reports its missing module clearly.
try:
    # Import the comparison helper and its mismatch exception.
    from src.streaming.step02_verify_kafka_equivalence import (
        KafkaEquivalenceMismatch,
        compare_score_rows,
    )
# Capture an import failure for the explicit setUp assertion.
except Exception as helper_error:
    # Keep a placeholder so this module can be collected during the red run.
    KafkaEquivalenceMismatch = None
    # Keep a placeholder for the comparison helper during the red run.
    compare_score_rows = None
    # Remember the original import failure message.
    HELPER_IMPORT_ERROR = helper_error
# Clear the error text when the helper import succeeds.
else:
    # No helper import error needs to be reported.
    HELPER_IMPORT_ERROR = None

# Build the two-row fixture used by the comparison tests.
EXPECTED_ROWS = [
    {"event_sequence": 0, "score": 0.25, "flag": False},
    {"event_sequence": 1, "score": 0.9763670563697815, "flag": True},
]


# Copy the expected rows so each mutation test starts from clean dictionaries.
def _actual_rows():
    # Return fresh shallow copies of the expected rows.
    return [dict(row) for row in EXPECTED_ROWS]


# Hold the tiny broker-free K4c transport tests.
class KafkaTransportTests(unittest.TestCase):
    # Fail clearly in comparison tests when the K4c script module is still missing.
    def _require_helper(self):
        # Require the score-row comparison helper to be available.
        self.assertIsNotNone(
            compare_score_rows,
            f"K4c comparison helper import failed: {HELPER_IMPORT_ERROR}",
        )
        # Require the mismatch exception class to be available too.
        self.assertIsNotNone(
            KafkaEquivalenceMismatch,
            f"K4c mismatch class import failed: {HELPER_IMPORT_ERROR}",
        )

    # Check that both required float64 values survive the Kafka JSON codec exactly.
    def test_float64_score_survives_kafka_json_round_trip_exactly(self):
        # Walk both required score values.
        for score in (4.44e-16, 0.9763670563697815):
            # Build a minimal score payload through the KafkaBroker value encoder.
            encoded = KafkaBroker._encode_value(
                {"event_sequence": 1, "score": score, "flag": False}
            )
            # Decode the JSON bytes back through the KafkaBroker value decoder.
            decoded = KafkaBroker._decode_value(encoded)
            # Require exact numeric equality after the JSON round trip.
            self.assertEqual(decoded["score"], score)
            # Require exact IEEE-754 float64 bytes after the JSON round trip.
            self.assertEqual(
                struct.pack("!d", decoded["score"]),
                struct.pack("!d", score),
            )

    # Check that identical rows pass the score comparison helper.
    def test_identical_rows_pass(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build identical actual rows.
        actual = _actual_rows()
        # Compare identical rows and require no mismatch exception.
        summary = compare_score_rows(EXPECTED_ROWS, actual)
        # Require the summary to report both compared rows.
        self.assertEqual(summary["rows_compared"], 2)
        # Require zero maximum score difference on identical rows.
        self.assertEqual(summary["score_max_abs_diff"], 0.0)

    # Check that a score change over tolerance fails the comparison.
    def test_changed_score_fails(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build actual rows and change the first score beyond the tolerance.
        actual = _actual_rows()
        # Move the first score by more than 1e-9.
        actual[0]["score"] = 0.250000002
        # Require the comparison to reject the changed score.
        with self.assertRaises(KafkaEquivalenceMismatch):
            # Compare the changed rows.
            compare_score_rows(EXPECTED_ROWS, actual)

    # Check that a flag flip fails the comparison.
    def test_flag_flip_fails(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build actual rows and flip the first flag.
        actual = _actual_rows()
        # Flip the first decision flag.
        actual[0]["flag"] = True
        # Require the comparison to reject the flag flip.
        with self.assertRaises(KafkaEquivalenceMismatch):
            # Compare the flipped rows.
            compare_score_rows(EXPECTED_ROWS, actual)

    # Check that a missing sequence fails the comparison.
    def test_missing_sequence_fails(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build actual rows and drop the second sequence.
        actual = _actual_rows()
        # Remove the final row to simulate a missing sequence.
        actual = actual[:1]
        # Require the comparison to reject the missing sequence.
        with self.assertRaises(KafkaEquivalenceMismatch):
            # Compare the short actual list.
            compare_score_rows(EXPECTED_ROWS, actual)

    # Check that a duplicate sequence fails the comparison.
    def test_duplicate_sequence_fails(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build actual rows and replace the second sequence with the first.
        actual = _actual_rows()
        # Duplicate sequence zero in the second row.
        actual[1]["event_sequence"] = 0
        # Require the comparison to reject the duplicate sequence.
        with self.assertRaises(KafkaEquivalenceMismatch):
            # Compare the duplicated rows.
            compare_score_rows(EXPECTED_ROWS, actual)

    # Check that an extra field on a score row fails the comparison.
    def test_extra_field_fails(self):
        # Require the K4c comparison helper before calling it.
        self._require_helper()
        # Build actual rows and add an unexpected field to the first row.
        actual = _actual_rows()
        # Add a field outside the score comparison schema.
        actual[0]["extra"] = "unexpected"
        # Require the comparison to reject the extra field.
        with self.assertRaises(KafkaEquivalenceMismatch):
            # Compare the extra-field row.
            compare_score_rows(EXPECTED_ROWS, actual)


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
