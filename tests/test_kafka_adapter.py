# Purpose: Verify the shared Kafka broker contract against FakeBroker always and KafkaBroker when TRUSTFLOW_KAFKA=1.
# Inputs: In-memory broker always; localhost:9092 real broker only when the environment enables the real tests.
# Outputs: unittest pass/fail results for send/poll order, commits, seek, offset translation, label-free JSON, and topics.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_kafka_adapter -v
# Used by: the K4a broker adapter gate and the full repository test suite.

# Use os to read the opt-in environment flag and bootstrap address.
import os

# Use unittest and skipUnless for the offline/real split.
import unittest

# Use uuid to isolate consumer groups between tests and repeated runs.
import uuid

# Import the K2 fake broker as the always-on contract implementation.
from src.streaming.fake_broker import FakeBroker

# Import the forbidden label and balance key sets for the payload scan.
from src.feature_engineering.step01_state_engine import (
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
)

# Try the K4a adapter import so the red run reports a clear presence failure when it is missing.
try:
    # Import the real Kafka adapter under test.
    from src.streaming.kafka_broker import KafkaBroker
# Capture an import failure for the explicit module test below.
except Exception as import_error:
    # Keep a None placeholder so the module test can fail cleanly.
    KafkaBroker = None
    # Remember the original import error text for the failure message.
    KAFKA_IMPORT_ERROR = import_error
# Clear the error text when the import succeeds.
else:
    # No import error needs to be reported.
    KAFKA_IMPORT_ERROR = None

# Use the exact four topic names required by the K4a contract.
EVENTS_TOPIC = "paysim-events"

# Use the score topic required by the K4a contract.
SCORES_TOPIC = "scores"

# Use the late-event topic required by the K4a contract.
LATE_TOPIC = "late-events"

# Use one valid six-field event fixture with no labels or balances.
EVENT = {
    "step": 1,
    "event_sequence": 1,
    "nameOrig": "C100",
    "nameDest": "C200",
    "type": "TRANSFER",
    "amount": 12.5,
}

# Combine the forbidden key sets once for recursive JSON scans.
FORBIDDEN_KEYS = set(FORBIDDEN_EVENT_KEYS) | set(FORBIDDEN_BALANCE_KEYS)


# Build a tiny valid event with a caller-supplied sequence so tests do not mutate shared fixtures.
def _event(sequence):
    # Return exactly the six required event fields with a unique sequence.
    return {
        "step": 1,
        "event_sequence": int(sequence),
        "nameOrig": "C100",
        "nameDest": "C200",
        "type": "TRANSFER",
        "amount": 12.5,
    }


# Recursively collect every dictionary key from a JSON-like payload.
def _payload_keys(value):
    # Start with an empty key set for this payload.
    keys = set()
    # Scan mappings by key and value.
    if isinstance(value, dict):
        # Add the current keys first.
        keys.update(str(key) for key in value.keys())
        # Recurse into every nested value.
        for nested in value.values():
            # Merge nested keys into the result.
            keys.update(_payload_keys(nested))
    # Scan lists in element order.
    elif isinstance(value, list):
        # Recurse into every list element.
        for nested in value:
            # Merge nested keys into the result.
            keys.update(_payload_keys(nested))
    # Return all keys found in this payload.
    return keys


# Hold the shared broker contract; concrete subclasses supply a broker factory.
class BrokerContractTests:
    # Set the number added to our committed offset when stored raw (0 for Fake, 1 for Kafka).
    raw_commit_shift = 0

    # Supply the concrete broker under test in each subclass.
    def make_broker(self):
        # Force subclasses to implement the factory.
        raise NotImplementedError

    # Create a fresh broker before each contract test.
    def setUp(self):
        # Store the broker used by this test.
        self.broker = self.make_broker()

    # Close the broker when the adapter supports cleanup.
    def tearDown(self):
        # Use close when present so Kafka consumers and the producer release resources.
        close = getattr(self.broker, "close", None)
        # Call close before dropping the broker.
        if close is not None:
            # Release broker resources after the test.
            close()

    # Build a fresh unique consumer group id for one test.
    def _group(self, label):
        # Concatenate the label with a unique suffix.
        return f"{label}-{uuid.uuid4().hex}"

    # Poll one topic from the current position through a target offset.
    def _poll_through(self, topic, group, target_offset, max_polls=500):
        # Collect every record returned before and including the target.
        collected = []
        # Bound the loop so a missing target cannot hang the suite.
        for _ in range(max_polls):
            # Poll a small batch for this group.
            records = self.broker.poll(topic, group, max_messages=100)
            # Add any returned records to the collected list.
            collected.extend(records)
            # Stop once the exact target offset has been observed.
            if any(record["offset"] == target_offset for record in records):
                # Return all records seen through the target.
                return collected
            # Retry when the poll returned no records yet.
            if not records:
                # Continue to the next bounded poll attempt.
                continue
        # Fail clearly when the target offset was never observed.
        self.fail(f"offset {target_offset} was not observed on {topic}")

    # Return the raw committed value used by the broker storage layer.
    def _raw_committed(self, topic, group):
        # Use the explicit raw helper when the adapter exposes one.
        raw_method = getattr(self.broker, "raw_committed_offset", None)
        # Prefer the raw helper for Kafka's next-offset translation.
        if raw_method is not None:
            # Return the raw stored commit value.
            return raw_method(topic, group)
        # Fall back to committed() for the FakeBroker reference implementation.
        return self.broker.committed(topic, group)

    # Check that one-partition send/poll preserves order and keys.
    def test_send_poll_order_on_one_partition(self):
        # Build a fresh group for this order test.
        group = self._group("order")
        # Seek to the beginning so the poll view starts at a known point.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group)
        # Build three distinct event values.
        events = [_event(10), _event(11), _event(12)]
        # Send each event in order and record its assigned offset.
        offsets = [
            self.broker.send(EVENTS_TOPIC, event["nameOrig"], event)
            for event in events
        ]
        # Assert offsets are strictly increasing on the one partition.
        self.assertEqual(offsets, sorted(offsets))
        # Poll through the final offset.
        records = self._poll_through(EVENTS_TOPIC, group, offsets[-1])
        # Index records by offset for order assertions.
        by_offset = {record["offset"]: record for record in records}
        # Read back only the three records this test produced.
        produced = [by_offset[offset] for offset in offsets]
        # Assert all records stayed on partition zero.
        self.assertEqual([record["partition"] for record in produced], [0, 0, 0])
        # Assert the values arrived in send order.
        self.assertEqual([record["value"] for record in produced], events)
        # Assert the event key is the sender account id.
        self.assertEqual(
            [record["key"] for record in produced],
            [event["nameOrig"] for event in events],
        )

    # Check that separate consumer groups keep independent commits.
    def test_separate_group_commits(self):
        # Build two independent group ids.
        group_a = self._group("group-a")
        # Build the second independent group id.
        group_b = self._group("group-b")
        # Build a third group that never commits.
        group_c = self._group("group-c")
        # Send two events so the groups can commit different offsets.
        first = _event(20)
        # Build the second event.
        second = _event(21)
        # Seek group A to the beginning before reading.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group_a)
        # Seek group B to the beginning before reading.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group_b)
        # Send the first event and record its offset.
        first_offset = self.broker.send(EVENTS_TOPIC, first["nameOrig"], first)
        # Send the second event and record its offset.
        second_offset = self.broker.send(EVENTS_TOPIC, second["nameOrig"], second)
        # Read group A through the second offset.
        self._poll_through(EVENTS_TOPIC, group_a, second_offset)
        # Commit the second offset only for group A.
        self.broker.commit(EVENTS_TOPIC, group_a, second_offset)
        # Read group B through the first offset.
        self._poll_through(EVENTS_TOPIC, group_b, first_offset)
        # Commit the first offset only for group B.
        self.broker.commit(EVENTS_TOPIC, group_b, first_offset)
        # Assert group A kept its own later commit.
        self.assertEqual(self.broker.committed(EVENTS_TOPIC, group_a), second_offset)
        # Assert group B kept its own earlier commit.
        self.assertEqual(self.broker.committed(EVENTS_TOPIC, group_b), first_offset)
        # Assert the untouched group has no committed offset.
        self.assertIsNone(self.broker.committed(EVENTS_TOPIC, group_c))

    # Check that seek_to_beginning rewinds and re-reads the same record.
    def test_seek_to_beginning_then_reread(self):
        # Build one fresh group for the replay.
        group = self._group("seek")
        # Build one unique event value.
        event = _event(30)
        # Seek to the beginning before the first read.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group)
        # Send the event and record its offset.
        offset = self.broker.send(EVENTS_TOPIC, event["nameOrig"], event)
        # Read the event once.
        first_records = self._poll_through(EVENTS_TOPIC, group, offset)
        # Find the first copy of the target offset.
        first = next(record for record in first_records if record["offset"] == offset)
        # Commit the read offset before rewinding.
        self.broker.commit(EVENTS_TOPIC, group, offset)
        # Rewind the same group to the beginning.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group)
        # Read the target offset again.
        second_records = self._poll_through(EVENTS_TOPIC, group, offset)
        # Find the second copy of the target offset.
        second = next(record for record in second_records if record["offset"] == offset)
        # Assert the same offset and value were re-read after the seek.
        self.assertEqual(second["offset"], first["offset"])
        # Assert the JSON value survived both reads unchanged.
        self.assertEqual(second["value"], event)

    # Check our committed offset and the raw Kafka next-offset translation.
    def test_offset_translation(self):
        # Build one fresh group for the translation check.
        group = self._group("translation")
        # Build one unique event value.
        event = _event(40)
        # Seek to the beginning before reading.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group)
        # Send the event and record its assigned offset.
        offset = self.broker.send(EVENTS_TOPIC, event["nameOrig"], event)
        # Advance the group through the event.
        self._poll_through(EVENTS_TOPIC, group, offset)
        # Commit our last-processed offset through the broker interface.
        self.broker.commit(EVENTS_TOPIC, group, offset)
        # Assert committed() converts back to our last-processed offset.
        self.assertEqual(self.broker.committed(EVENTS_TOPIC, group), offset)
        # Assert Kafka stores offset + 1 while FakeBroker stores offset directly.
        self.assertEqual(
            self._raw_committed(EVENTS_TOPIC, group),
            offset + self.raw_commit_shift,
        )

    # Check that no sent event, score, or late-event JSON contains labels or balances.
    def test_no_label_or_balance_in_json_payload(self):
        # Build a fresh group for the label-free scan.
        group = self._group("labels")
        # Build a score payload with only allowed score fields.
        score_payload = {
            "event_sequence": 50,
            "model": "A",
            "score": 0.75,
            "flag": True,
            "event_timestamp": 123,
            "scored_at": "2026-12-15T00:00:00+00:00",
        }
        # Build a late-event payload with only allowed quarantine fields.
        late_payload = {
            "model": "A",
            "event_sequence": 51,
            "reason": "out-of-order input",
            "event": _event(51),
        }
        # Seek to the beginning before sending event data.
        self.broker.seek_to_beginning(EVENTS_TOPIC, group)
        # Seek to the beginning before sending score data.
        self.broker.seek_to_beginning(SCORES_TOPIC, group)
        # Seek to the beginning before sending late-event data.
        self.broker.seek_to_beginning(LATE_TOPIC, group)
        # Send the six-field event and record its offset.
        event_offset = self.broker.send(
            EVENTS_TOPIC,
            EVENT["nameOrig"],
            _event(50),
        )
        # Send the score payload and record its offset.
        score_offset = self.broker.send(SCORES_TOPIC, "A", score_payload)
        # Send the late-event payload and record its offset.
        late_offset = self.broker.send(LATE_TOPIC, "A", late_payload)
        # Read the event back from its topic.
        event_records = self._poll_through(EVENTS_TOPIC, group, event_offset)
        # Find the exact event record.
        event_record = next(
            record for record in event_records if record["offset"] == event_offset
        )
        # Read the score back from its topic.
        score_records = self._poll_through(SCORES_TOPIC, group, score_offset)
        # Find the exact score record.
        score_record = next(
            record for record in score_records if record["offset"] == score_offset
        )
        # Read the late record back from its topic.
        late_records = self._poll_through(LATE_TOPIC, group, late_offset)
        # Find the exact late-event record.
        late_record = next(
            record for record in late_records if record["offset"] == late_offset
        )
        # Assert the polled event has exactly the six allowed keys.
        self.assertEqual(set(event_record["value"].keys()), set(EVENT.keys()))
        # Scan the event JSON keys for forbidden label or balance fields.
        self.assertFalse(_payload_keys(event_record["value"]) & FORBIDDEN_KEYS)
        # Scan the score JSON keys for forbidden label or balance fields.
        self.assertFalse(_payload_keys(score_record["value"]) & FORBIDDEN_KEYS)
        # Scan the late-event JSON keys for forbidden label or balance fields.
        self.assertFalse(_payload_keys(late_record["value"]) & FORBIDDEN_KEYS)

    # Check that the scores and late-events topics can be reached by send and poll.
    def test_scores_and_late_events_topics_reachable(self):
        # Build fresh groups for the two output topics.
        score_group = self._group("scores")
        # Build a separate group for the late-event topic.
        late_group = self._group("late")
        # Build a score payload with unique sequence 60.
        score_payload = {"event_sequence": 60, "model": "B", "score": 0.25, "flag": False}
        # Build a late payload with unique sequence 61.
        late_payload = {"event_sequence": 61, "model": "B", "reason": "test"}
        # Seek the score group to the beginning.
        self.broker.seek_to_beginning(SCORES_TOPIC, score_group)
        # Seek the late group to the beginning.
        self.broker.seek_to_beginning(LATE_TOPIC, late_group)
        # Send the score payload and record its offset.
        score_offset = self.broker.send(SCORES_TOPIC, "B", score_payload)
        # Send the late payload and record its offset.
        late_offset = self.broker.send(LATE_TOPIC, "B", late_payload)
        # Read the score payload back.
        score_records = self._poll_through(SCORES_TOPIC, score_group, score_offset)
        # Find the exact score record.
        score_record = next(
            record for record in score_records if record["offset"] == score_offset
        )
        # Read the late payload back.
        late_records = self._poll_through(LATE_TOPIC, late_group, late_offset)
        # Find the exact late record.
        late_record = next(
            record for record in late_records if record["offset"] == late_offset
        )
        # Assert the score payload round-tripped through JSON.
        self.assertEqual(score_record["value"], score_payload)
        # Assert the late payload round-tripped through JSON.
        self.assertEqual(late_record["value"], late_payload)


# Run the shared contract against the always-available FakeBroker.
class FakeBrokerContractTests(BrokerContractTests, unittest.TestCase):
    # FakeBroker stores our committed offset directly.
    raw_commit_shift = 0

    # Build a fresh fake broker with every required topic.
    def make_broker(self):
        # Create all topics so scores and late-events are reachable too.
        return FakeBroker([EVENTS_TOPIC, "ato-events", SCORES_TOPIC, LATE_TOPIC])


# Run the shared contract against real Kafka only when explicitly enabled.
@unittest.skipUnless(
    os.environ.get("TRUSTFLOW_KAFKA") == "1",
    "set TRUSTFLOW_KAFKA=1 to run real Kafka contract tests",
)
class KafkaBrokerContractTests(BrokerContractTests, unittest.TestCase):
    # Kafka stores the next offset, which is our committed last-processed offset + 1.
    raw_commit_shift = 1

    # Build a fresh real broker pointing at the local compose broker.
    def make_broker(self):
        # Require the adapter module to have imported successfully.
        self.assertIsNotNone(KafkaBroker, f"KafkaBroker import failed: {KAFKA_IMPORT_ERROR}")
        # Read the optional bootstrap override or use the compose default.
        bootstrap = os.environ.get("TRUSTFLOW_KAFKA_BOOTSTRAP", "localhost:9092")
        # Return the real Kafka broker adapter.
        return KafkaBroker(bootstrap)


# Check that the K4a adapter module can be imported even when real tests are skipped.
class KafkaBrokerPresenceTests(unittest.TestCase):
    # Verify the kafka_broker module import succeeded.
    def test_kafka_broker_module_is_importable(self):
        # Assert the adapter class exists after the import attempt.
        self.assertIsNotNone(KafkaBroker, f"KafkaBroker import failed: {KAFKA_IMPORT_ERROR}")


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
