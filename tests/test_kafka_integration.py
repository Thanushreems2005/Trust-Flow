# Purpose: Verify the K4b real-Kafka integration contract with unique topics and groups per test.
# Inputs: Localhost:9092 KafkaBroker, generated six-field events, a stub score function, and real K2 StreamingScorer runs.
# Outputs: unittest pass/fail results for ordered scores, duplicates, late events, crash/restart, label-free messages, keys, and partitions.
# How to run: $env:TRUSTFLOW_KAFKA="1"; .venv\Scripts\python.exe -m unittest tests.test_kafka_integration -v
# Used by: the K4b real-Kafka integration gate and the full repository test suite.

# Use math to compare NaN feature values as equal during restart checks.
import math

# Use os to read the opt-in Kafka gate and bootstrap address.
import os

# Use unittest for the repository test style.
import unittest

# Use uuid to build unique topic suffixes and read groups per test.
import uuid

# Import the Model A emitted-type setting so the scorer matches K2.
from src.feature_engineering.config import MODEL_A_EMITTED_TYPES

# Import the label, audit, and balance key sets for the all-topic scan.
from src.feature_engineering.step01_state_engine import (
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
)

# Import the K4a real broker adapter under integration test.
from src.streaming.kafka_broker import KafkaBroker

# Import the K2 ordered producer for valid event publication.
from src.streaming.producer import OrderedProducer

# Import the K2 scorer shell that must work unchanged on the real broker.
from src.streaming.scorer import StreamingScorer

# Try the K4b helper module so the red run reports missing helpers clearly.
try:
    # Import every K4b helper used by the integration tests.
    from src.streaming.kafka_integration import (
        create_topics,
        delete_topics,
        integration_topic_names,
        read_last_scored_sequence,
        read_topic_records,
        topic_partition_counts,
    )
# Capture an import failure for the explicit setUp assertion.
except Exception as helper_error:
    # Keep placeholders so the test module can still be collected during the red run.
    create_topics = None
    # Placeholder for topic cleanup.
    delete_topics = None
    # Placeholder for deterministic topic names.
    integration_topic_names = None
    # Placeholder for the restart sequence reader.
    read_last_scored_sequence = None
    # Placeholder for reading all records from a topic.
    read_topic_records = None
    # Placeholder for partition metadata verification.
    topic_partition_counts = None
    # Remember the original import error text for assertions.
    HELPER_IMPORT_ERROR = helper_error
# Clear the error text when the helper import succeeds.
else:
    # No helper import error needs to be reported.
    HELPER_IMPORT_ERROR = None

# Combine the forbidden label, audit, and balance sets with the generic label key.
FORBIDDEN_KEYS = (
    set(FORBIDDEN_EVENT_KEYS) | set(FORBIDDEN_BALANCE_KEYS) | {"label"}
)


# Build a fresh valid six-field event so each test owns its values.
def _event(step, sequence, event_type="CASH_OUT", sender="S1", recipient="R1"):
    # Return exactly the six contract fields with no labels, balances, or audit keys.
    return {
        "step": step,
        "event_sequence": sequence,
        "nameOrig": sender,
        "nameDest": recipient,
        "type": event_type,
        "amount": 10.0,
    }


# Build a stub score callback that records features for later assertions.
def _recording_score(seen, score=0.75):
    # Define the injected callback.
    def score_fn(features):
        # Keep a copy so later engine changes cannot mutate this row.
        seen.append(dict(features))
        # Return a deterministic stub score.
        return score
    # Return the callback to the scorer.
    return score_fn


# Recursively collect every dictionary key from a JSON-like message value.
def _payload_keys(value):
    # Start with an empty key set for this payload.
    keys = set()
    # Scan dictionaries by key and nested value.
    if isinstance(value, dict):
        # Add all current key names.
        keys.update(str(key) for key in value.keys())
        # Recurse into every nested value.
        for nested in value.values():
            # Merge nested keys into the result.
            keys.update(_payload_keys(nested))
    # Scan lists element by element.
    elif isinstance(value, list):
        # Recurse into every list element.
        for nested in value:
            # Merge nested keys into the result.
            keys.update(_payload_keys(nested))
    # Return every key found in the payload.
    return keys


# Compare two feature-row lists while treating NaN as equal to NaN.
def _assert_feature_rows_equal(testcase, actual, expected, label):
    # Require the same number of feature rows.
    testcase.assertEqual(len(actual), len(expected), msg=f"{label}: row count")
    # Compare each feature row by position.
    for index, (actual_row, expected_row) in enumerate(zip(actual, expected)):
        # Require each row to contain the same feature names.
        testcase.assertEqual(
            set(actual_row),
            set(expected_row),
            msg=f"{label}: row {index} keys",
        )
        # Compare every feature value in the row.
        for name in actual_row:
            # Read the actual feature value.
            actual_value = actual_row[name]
            # Read the expected feature value.
            expected_value = expected_row[name]
            # Treat two NaN floats as equal because NaN != NaN in Python.
            if isinstance(expected_value, float) and math.isnan(expected_value):
                # Require the actual value to be a matching NaN float.
                testcase.assertTrue(
                    isinstance(actual_value, float) and math.isnan(actual_value),
                    msg=f"{label}: row {index} {name}: {actual_value!r} vs NaN",
                )
            # Compare ordinary or non-NaN float values directly.
            else:
                # Require exact equality for the remaining feature value.
                testcase.assertEqual(
                    actual_value,
                    expected_value,
                    msg=f"{label}: row {index} {name}",
                )


# Build one scorer bound to the supplied topics, broker, group, and restart marker.
def _make_scorer(
    broker,
    topics,
    score_fn,
    group,
    last_scored_sequence=-1,
):
    # Return the K2 scorer with Model A emitted types and the stub callback.
    return StreamingScorer(
        # Use the supplied broker, real or restarted as needed.
        broker=broker,
        # Read six-field events from the suffixed paysim topic.
        event_topic=topics["events"],
        # Tag every score with the Model A name used by K2.
        model_name="model_a",
        # Inject the stub score function.
        score_fn=score_fn,
        # Use the fixed stub threshold from the K2 tests.
        threshold=0.5,
        # Keep Model A emitted-type filtering.
        emitted_types=MODEL_A_EMITTED_TYPES,
        # Use the per-test consumer group.
        group=group,
        # Publish scores to the suffixed scores topic.
        score_topic=topics["scores"],
        # Publish quarantines to the suffixed late-events topic.
        late_topic=topics["late_events"],
        # Pass the restart score marker read from the scores topic.
        last_scored_sequence=last_scored_sequence,
    )


# Hold all real-Kafka integration tests gated by TRUSTFLOW_KAFKA=1.
@unittest.skipUnless(
    os.environ.get("TRUSTFLOW_KAFKA") == "1",
    "set TRUSTFLOW_KAFKA=1 to run real Kafka integration tests",
)
class KafkaIntegrationTests(unittest.TestCase):
    # Create unique topics, a unique group, and a fresh broker for each test.
    def setUp(self):
        # Initialize cleanup tracking before any assertion or broker creation.
        self._brokers = []
        # Track every topic set created by this test for deletion.
        self._topic_sets = []
        # Fail clearly when the K4b helper module is still missing during the red run.
        self.assertIsNotNone(
            integration_topic_names,
            f"Kafka integration helpers import failed: {HELPER_IMPORT_ERROR}",
        )
        # Read the optional bootstrap override or use the compose default.
        self.bootstrap = os.environ.get("TRUSTFLOW_KAFKA_BOOTSTRAP", "localhost:9092")
        # Build one unique suffix for all topics in this test.
        self.suffix = f"k4b-{uuid.uuid4().hex[:12]}"
        # Build one unique scorer group for this test.
        self.group = f"group-{self.suffix}"
        # Build the four suffixed topic names for this test.
        self.topics = integration_topic_names(self.suffix)
        # Register the main topic set for cleanup.
        self._topic_sets.append(self.topics)
        # Create the four requested topics with one partition each.
        create_topics(self.bootstrap, list(self.topics.values()))
        # Create the main broker bound to this test's local Kafka broker.
        self.broker = self._new_broker()

    # Close every broker and delete every test topic after the test.
    def tearDown(self):
        # Close all brokers before deleting topics to release consumers.
        for broker in getattr(self, "_brokers", []):
            # Close is idempotent in KafkaBroker.
            broker.close()
        # Delete only when the helper imported successfully.
        if delete_topics is not None:
            # Walk every topic set created by this test.
            for topics in getattr(self, "_topic_sets", []):
                # Delete the four topics from this set.
                delete_topics(self.bootstrap, list(topics.values()))

    # Create and track one KafkaBroker for this test.
    def _new_broker(self):
        # Build a broker pointing at the local compose broker.
        broker = KafkaBroker(self.bootstrap)
        # Track the broker so tearDown closes it.
        self._brokers.append(broker)
        # Return the tracked broker.
        return broker

    # Create and track one extra four-topic set for a control or restart run.
    def _extra_topics(self, role):
        # Derive a unique suffix with the role appended.
        role_suffix = f"{self.suffix}-{role}"
        # Build the four topic names for this role.
        topics = integration_topic_names(role_suffix)
        # Register this topic set for cleanup.
        self._topic_sets.append(topics)
        # Create the four topics with one partition each.
        create_topics(self.bootstrap, list(topics.values()))
        # Return the topic names and a fresh broker for this role.
        return topics, self._new_broker()

    # Read all records from one topic with a fresh consumer group.
    def _read_topic(self, broker, topic, label):
        # Build a unique read group so this read cannot reuse another consumer position.
        read_group = f"{self.group}-read-{label}-{uuid.uuid4().hex[:6]}"
        # Return every record on the topic from beginning to end.
        return read_topic_records(broker, topic, read_group)

    # Check that ordered events produce one score each, in order, in scores.
    def test_ordered_events_produce_one_score_each_in_order(self):
        # Create an ordered producer over the real broker.
        producer = OrderedProducer(self.broker)
        # Build three ordered six-field events.
        events = [_event(1, 0), _event(2, 1), _event(3, 2)]
        # Publish each event to the suffixed paysim topic.
        for event in events:
            # Let the K2 ordered producer key by nameOrig and assign offsets.
            producer.publish(self.topics["events"], event)
        # Build the scorer with a recording stub score function.
        scorer = _make_scorer(
            self.broker,
            self.topics,
            _recording_score([]),
            self.group,
        )
        # Run the scorer until the real input topic is exhausted.
        stats = scorer.run()
        # Require one score per ordered event.
        self.assertEqual(stats["scores"], 3)
        # Require no duplicate skips on the ordered input.
        self.assertEqual(stats["skips"], 0)
        # Read all score records back from the real scores topic.
        scores = self._read_topic(self.broker, self.topics["scores"], "scores")
        # Require score order to match event order.
        self.assertEqual(
            [record["value"]["event_sequence"] for record in scores],
            [0, 1, 2],
        )
        # Require every score to carry the model name.
        self.assertEqual(
            [record["value"]["model"] for record in scores],
            ["model_a", "model_a", "model_a"],
        )

    # Check that one duplicate event gives one score and one counted skip.
    def test_duplicate_event_gives_one_score_and_one_skip(self):
        # Build one valid event.
        event = _event(1, 0)
        # Send the event once through the real broker.
        self.broker.send(self.topics["events"], event["nameOrig"], event)
        # Send the same event again to exercise consumer idempotency.
        self.broker.send(self.topics["events"], event["nameOrig"], event)
        # Build the scorer with a recording stub.
        scorer = _make_scorer(
            self.broker,
            self.topics,
            _recording_score([]),
            self.group,
        )
        # Run the scorer over both deliveries.
        stats = scorer.run()
        # Require exactly one published score.
        self.assertEqual(stats["scores"], 1)
        # Require exactly one counted duplicate skip.
        self.assertEqual(stats["skips"], 1)
        # Require state to advance only for the unique event.
        self.assertEqual(stats["state_advances"], 1)
        # Read the score records back from Kafka.
        scores = self._read_topic(self.broker, self.topics["scores"], "scores")
        # Require one score for sequence zero.
        self.assertEqual(
            [record["value"]["event_sequence"] for record in scores],
            [0],
        )

    # Check that a regressed-step higher sequence is quarantined with no score or state change.
    def test_regressed_step_goes_to_late_events(self):
        # Build a recording score callback to inspect later features.
        seen = []
        # Send the first valid event at step ten.
        self.broker.send(self.topics["events"], "S1", _event(10, 0))
        # Send a higher sequence with a regressed step to trigger the engine guard.
        self.broker.send(self.topics["events"], "S1", _event(9, 1))
        # Send a later valid event so a state mutation would be observable.
        self.broker.send(self.topics["events"], "S1", _event(11, 2))
        # Build the scorer with the recording callback.
        scorer = _make_scorer(
            self.broker,
            self.topics,
            _recording_score(seen),
            self.group,
        )
        # Run the scorer over all three deliveries.
        stats = scorer.run()
        # Require exactly one quarantined event.
        self.assertEqual(stats["late"], 1)
        # Require state to advance only for the two valid events.
        self.assertEqual(stats["state_advances"], 2)
        # Read the score records back from Kafka.
        scores = self._read_topic(self.broker, self.topics["scores"], "scores")
        # Require no score for the regressed event sequence one.
        self.assertEqual(
            [record["value"]["event_sequence"] for record in scores],
            [0, 2],
        )
        # Read the quarantine records back from late-events.
        late_records = self._read_topic(
            self.broker,
            self.topics["late_events"],
            "late",
        )
        # Require exactly one late-event record.
        self.assertEqual(len(late_records), 1)
        # Require the late record to name the regressed sequence.
        self.assertEqual(late_records[0]["value"]["event_sequence"], 1)
        # Require the reason to name the out-of-order engine violation.
        self.assertIn("out-of-order", late_records[0]["value"]["reason"])
        # Require the later valid feature row to see only the first valid event.
        self.assertEqual(seen[-1]["sender_prior_count"], 1)

    # Check crash/restart replay prevents duplicate scores and rebuilds later features.
    def test_crash_restart_replay_has_no_duplicate_scores(self):
        # Build four ordered events for both the control and restart runs.
        events = [_event(1, 0), _event(2, 1), _event(3, 2), _event(4, 3)]
        # Create a separate control topic set and broker.
        control_topics, control_broker = self._extra_topics("control")
        # Create a separate restart topic set and broker.
        restart_topics, restart_broker = self._extra_topics("restart")
        # Publish all events to the uninterrupted control run.
        control_producer = OrderedProducer(control_broker)
        # Feed the control producer in order.
        for event in events:
            # Publish one control event keyed by nameOrig.
            control_producer.publish(control_topics["events"], event)
        # Collect control features for every event.
        control_seen = []
        # Build and run the uninterrupted control scorer.
        control_scorer = _make_scorer(
            control_broker,
            control_topics,
            _recording_score(control_seen),
            f"{self.group}-control",
        )
        # Run the control scorer to completion.
        control_scorer.run()
        # Publish all events to the restart run before the simulated crash.
        restart_producer = OrderedProducer(restart_broker)
        # Feed the restart producer in order.
        for event in events:
            # Publish one restart event keyed by nameOrig.
            restart_producer.publish(restart_topics["events"], event)
        # Use the same restart consumer group across the crash and restart.
        restart_group = f"{self.group}-restart"
        # Build the first scorer that will stop after two messages.
        first_scorer = _make_scorer(
            restart_broker,
            restart_topics,
            _recording_score([]),
            restart_group,
        )
        # Stop the first scorer mid-run after exactly two input messages.
        first_stats = first_scorer.run(max_messages=2)
        # Require the mid-run stop to have produced two scores for sequences zero and one.
        self.assertEqual(first_stats["scores"], 2)
        # Require the mid-run stop to have consumed two messages.
        self.assertEqual(first_stats["consumed"], 2)
        # Close the first broker to simulate a process crash.
        restart_broker.close()
        # Create a fresh broker for the restarted process.
        restarted_broker = self._new_broker()
        # Read the last scored sequence from the real scores topic.
        last_scored = read_last_scored_sequence(
            restarted_broker,
            restart_topics["scores"],
            f"{self.group}-read-last",
            model_name="model_a",
        )
        # Require the restart marker to equal the last score published before the crash.
        self.assertEqual(last_scored, 1)
        # Rewind the restart group to replay the input topic from the start.
        restarted_broker.seek_to_beginning(restart_topics["events"], restart_group)
        # Collect only post-restart features for comparison with the control run.
        restart_seen = []
        # Build the restarted scorer with the read last-scored sequence.
        restarted_scorer = _make_scorer(
            restarted_broker,
            restart_topics,
            _recording_score(restart_seen),
            restart_group,
            last_scored_sequence=last_scored,
        )
        # Replay every input event and score only the new sequences.
        restarted_scorer.run()
        # Read all scores back from the restart topic.
        scores = self._read_topic(
            restarted_broker,
            restart_topics["scores"],
            "restart-scores",
        )
        # Build every observed (model, event_sequence) pair.
        pairs = [
            (record["value"]["model"], record["value"]["event_sequence"])
            for record in scores
        ]
        # Require each pair to appear exactly once.
        self.assertEqual(len(pairs), len(set(pairs)))
        # Require exactly one score per event sequence zero through three.
        self.assertEqual(
            sorted(pairs),
            [("model_a", sequence) for sequence in range(4)],
        )
        # Require post-restart features for later events to equal the uninterrupted run.
        _assert_feature_rows_equal(
            self,
            restart_seen,
            control_seen[2:],
            "post-restart features",
        )

    # Check that no label, balance, or audit field appears in any of the four topics.
    def test_no_label_balance_or_audit_field_in_all_four_topics(self):
        # Send one valid event to the paysim input topic.
        self.broker.send(self.topics["events"], "S1", _event(10, 0))
        # Send one regressed-step event so late-events also receives a message.
        self.broker.send(self.topics["events"], "S1", _event(9, 1))
        # Send one valid event to the ato-events topic so all four topics are populated.
        self.broker.send(
            self.topics["ato_events"],
            "A1",
            _event(12, 5, event_type="TRANSFER", sender="A1", recipient="A2"),
        )
        # Build and run the scorer for the input topic.
        scorer = _make_scorer(
            self.broker,
            self.topics,
            _recording_score([]),
            self.group,
        )
        # Run the scorer so scores and late-events messages are published.
        scorer.run()
        # Read back every message from all four topics.
        all_topics = {
            "events": self.topics["events"],
            "ato_events": self.topics["ato_events"],
            "scores": self.topics["scores"],
            "late_events": self.topics["late_events"],
        }
        # Track the total records scanned to ensure every topic was read.
        scanned = 0
        # Walk every demo topic.
        for label, topic in all_topics.items():
            # Read every record from this topic with a fresh group.
            records = self._read_topic(self.broker, topic, f"label-{label}")
            # Require this topic to contain at least one message.
            self.assertGreater(len(records), 0, msg=label)
            # Walk every record value from this topic.
            for record in records:
                # Scan every nested dictionary key in the message value.
                keys = _payload_keys(record["value"])
                # Reject any label, audit, or balance key.
                self.assertFalse(keys & FORBIDDEN_KEYS, msg=f"{label} {keys}")
                # Reject the metadata alias event_id from message payloads.
                self.assertNotIn("event_id", keys, msg=label)
                # Count this scanned record.
                scanned += 1
        # Require all four topics to have contributed scanned messages.
        self.assertGreaterEqual(scanned, 4)

    # Check that events are keyed by nameOrig and all four topics have one partition.
    def test_events_keyed_by_name_orig_and_topics_have_one_partition(self):
        # Create an ordered producer over the real broker.
        producer = OrderedProducer(self.broker)
        # Build two events with distinct sender account ids.
        first = _event(1, 0, sender="C_ALICE", recipient="C_BOB")
        # Build the second event with another distinct sender.
        second = _event(2, 1, sender="C_CAROL", recipient="C_DAVE")
        # Publish both valid events through the ordered producer.
        producer.publish(self.topics["events"], first)
        # Publish the second valid event.
        producer.publish(self.topics["events"], second)
        # Read all input events back from Kafka.
        events = self._read_topic(self.broker, self.topics["events"], "keys")
        # Require keys to equal the sender nameOrig values in order.
        self.assertEqual([record["key"] for record in events], ["C_ALICE", "C_CAROL"])
        # Require values to retain the same sender ids.
        self.assertEqual(
            [record["value"]["nameOrig"] for record in events],
            ["C_ALICE", "C_CAROL"],
        )
        # Require every input record to remain on partition zero.
        self.assertEqual([record["partition"] for record in events], [0, 0])
        # Read partition metadata for all four suffixed topics.
        counts = topic_partition_counts(
            self.bootstrap,
            list(self.topics.values()),
        )
        # Require metadata for every requested topic.
        self.assertEqual(set(counts), set(self.topics.values()))
        # Require every topic to have exactly one partition.
        self.assertEqual(set(counts.values()), {1})


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
