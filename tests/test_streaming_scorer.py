# Purpose: Verify the K2 streaming scorer shell for D4, D5, D6, restart, and label-free messages.
# Inputs: Tiny hand-made events, an injected stub score function, and an in-memory broker; no real model is loaded.
# Outputs: unittest pass/fail results for type filtering, duplicate handling, commit order, restart, and late events.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_scorer -v
# Used by: the K2 streaming contract gate and the full repository test suite.

# Use unittest to match the repository test style.
import unittest

# Import the Model A emitted-type setting instead of copying the tuple.
from src.feature_engineering.config import MODEL_A_EMITTED_TYPES

# Import the engine's forbidden sets so the label-free scan reuses them directly.
from src.feature_engineering.step01_state_engine import (
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
)

# Import the fake broker and ordered producer under test.
from src.streaming.fake_broker import FakeBroker

# Import the ordered producer for normal event publication.
from src.streaming.producer import OrderedProducer

# Import the scorer shell under test.
from src.streaming.scorer import StreamingScorer


# Build a fresh valid event so one test cannot mutate another test's fixture.
def _event(step, sequence, event_type="CASH_OUT", sender="S1", recipient="R1"):
    # Return exactly the six contract fields with simple values.
    return {
        "step": step,
        "event_sequence": sequence,
        "nameOrig": sender,
        "nameDest": recipient,
        "type": event_type,
        "amount": 10.0,
    }


# Build a score callback that records the features it sees for later assertions.
def _recording_score(seen, score=0.75):
    # Define the callback the scorer will inject.
    def score_fn(features):
        # Keep a copy so later feature changes cannot alter the assertion.
        seen.append(dict(features))
        # Return a deterministic stub score above the test threshold.
        return score
    # Return the callback to the scorer constructor.
    return score_fn


# Fail only on score-topic publication so the offset-commit test is targeted.
class _ScoreFailBroker(FakeBroker):
    # Override send to fail for scores and delegate for every other topic.
    def send(self, topic, key, value, partition=0):
        # Raise before the scorer can commit the input offset.
        if topic == "scores":
            # Use a clear failure message for the test.
            raise RuntimeError("score publish failed")
        # Delegate event and late-event sends to the real fake broker.
        return super().send(topic, key, value, partition)


# Hold the scorer shell tests.
class StreamingScorerTests(unittest.TestCase):
    # Check that Model A processes non-emitted types without scoring them.
    def test_D4_all_types_processed_only_emitted_scored(self):
        # Create a broker for Model A.
        broker_a = FakeBroker(["events", "scores", "late-events"])
        # Create an ordered producer for Model A.
        producer_a = OrderedProducer(broker_a)
        # Publish a non-emitted CASH_IN event first so it must advance state only.
        producer_a.publish("events", _event(1, 0, event_type="CASH_IN"))
        # Publish an emitted CASH_OUT event second so it must be scored.
        producer_a.publish("events", _event(2, 1, event_type="CASH_OUT"))
        # Collect the Model A score-callback features.
        seen_a = []
        # Build the Model A scorer with the imported emitted-type tuple.
        scorer_a = StreamingScorer(
            broker=broker_a,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(seen_a),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-a",
        )
        # Run the Model A scorer over the two events.
        scorer_a.run()
        # Read the Model A score records.
        scores_a = broker_a.records("scores")
        # Require exactly one Model A score, for the emitted event.
        self.assertEqual([record["value"]["event_sequence"] for record in scores_a], [1])
        # Require the callback to have seen only the emitted row.
        self.assertEqual(len(seen_a), 1)
        # Require the non-emitted CASH_IN to have advanced sender state.
        self.assertEqual(seen_a[0]["sender_prior_count"], 1)
        # Create a separate broker for Model B.
        broker_b = FakeBroker(["events", "scores", "late-events"])
        # Create an ordered producer for Model B.
        producer_b = OrderedProducer(broker_b)
        # Publish the same two events for Model B.
        producer_b.publish("events", _event(1, 0, event_type="CASH_IN"))
        # Publish the second event for Model B.
        producer_b.publish("events", _event(2, 1, event_type="CASH_OUT"))
        # Collect the Model B score-callback features.
        seen_b = []
        # Build the Model B scorer with no emission filter.
        scorer_b = StreamingScorer(
            broker=broker_b,
            event_topic="events",
            model_name="model_b",
            score_fn=_recording_score(seen_b),
            threshold=0.5,
            emitted_types=None,
            group="group-b",
        )
        # Run the Model B scorer over the two events.
        scorer_b.run()
        # Read the Model B score records.
        scores_b = broker_b.records("scores")
        # Require Model B to score both transaction types.
        self.assertEqual([record["value"]["event_sequence"] for record in scores_b], [0, 1])
        # Require the second Model B feature row to include the first event in state.
        self.assertEqual(seen_b[1]["sender_prior_count"], 1)

    # Check that a duplicate sequence gives one score, one state advance, and one skip.
    def test_D5_duplicate_is_idempotent(self):
        # Create a broker with the three demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Send the first event directly so the producer does not reject the duplicate.
        broker.send("events", "S1", _event(1, 0))
        # Send the same event a second time to exercise consumer idempotency.
        broker.send("events", "S1", _event(1, 0))
        # Send a later event so state advancement is observable.
        broker.send("events", "S1", _event(2, 1))
        # Collect the scored features.
        seen = []
        # Build the scorer with a fixed group.
        scorer = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(seen),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-duplicate",
        )
        # Run the scorer over all three deliveries.
        scorer.run()
        # Read the score records.
        scores = broker.records("scores")
        # Require one score per unique event_sequence.
        self.assertEqual([record["value"]["event_sequence"] for record in scores], [0, 1])
        # Require the duplicate to be counted once.
        self.assertEqual(scorer.skip_count, 1)
        # Require the engine to advance state only for the two unique events.
        self.assertEqual(scorer.state_advance_count, 2)
        # Require the later feature row to see one prior event, not two.
        self.assertEqual(seen[-1]["sender_prior_count"], 1)

    # Check that a score publish failure stops the run and leaves the offset uncommitted.
    def test_D5_offset_commit_after_publish(self):
        # Create a broker that fails on the score topic.
        broker = _ScoreFailBroker(["events", "scores", "late-events"])
        # Send one event so there is something to score.
        broker.send("events", "S1", _event(1, 0))
        # Collect the scored features.
        seen = []
        # Build the scorer with the failing broker.
        scorer = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(seen),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-failure",
        )
        # Require the score publish failure to stop the run.
        with self.assertRaises(RuntimeError):
            # Run the scorer and let the score publish fail.
            scorer.run()
        # Require the input offset to remain uncommitted.
        self.assertIsNone(broker.committed("events", "group-failure"))
        # Require state to have advanced before the score publish attempt.
        self.assertEqual(scorer.state_advance_count, 1)
        # Require no score record to have been published.
        self.assertEqual(broker.count("scores"), 0)

    # Check that a restart rebuilds state and does not republish old scores.
    def test_restart_replay_does_not_double_score(self):
        # Create a broker with the three demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Create an ordered producer.
        producer = OrderedProducer(broker)
        # Publish the first event.
        producer.publish("events", _event(1, 0))
        # Publish the second event.
        producer.publish("events", _event(2, 1))
        # Collect the first-run features.
        first_seen = []
        # Build the first scorer.
        first = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(first_seen),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-restart",
        )
        # Run the first scorer to produce two scores.
        first.run()
        # Require the first run to publish two scores.
        self.assertEqual(broker.count("scores"), 2)
        # Read the last published sequence for the restart marker.
        last_scored = max(record["value"]["event_sequence"] for record in broker.records("scores"))
        # Rewind the group to the start for the restart replay.
        broker.seek_to_beginning("events", "group-restart")
        # Collect the replay features.
        replay_seen = []
        # Build the restarted scorer with the last scored sequence.
        restarted = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(replay_seen),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-restart",
            last_scored_sequence=last_scored,
        )
        # Replay both old events to rebuild state.
        restarted.run()
        # Require no duplicate score records after the replay.
        self.assertEqual(broker.count("scores"), 2)
        # Require the replay to rebuild state for both old events.
        self.assertEqual(restarted.state_advance_count, 2)
        # Publish a new event after the restart.
        producer.publish("events", _event(3, 2))
        # Run the restarted scorer for the new event.
        restarted.run()
        # Read all score records after the new event.
        scores = broker.records("scores")
        # Require exactly one score per model and event_sequence.
        self.assertEqual([record["value"]["event_sequence"] for record in scores], [0, 1, 2])
        # Require the new feature row to see both replayed events exactly once.
        self.assertEqual(replay_seen[-1]["sender_prior_count"], 2)

    # Check that a higher-sequence step regression is quarantined without state or score.
    def test_D6_late_event_is_quarantined(self):
        # Create a broker with the three demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Send a valid first event at step 10.
        broker.send("events", "S1", _event(10, 0))
        # Send a higher sequence with a regressed step to trigger the engine guard.
        broker.send("events", "S1", _event(9, 1))
        # Send a later valid event so state mutation is observable.
        broker.send("events", "S1", _event(11, 2))
        # Collect the scored features.
        seen = []
        # Build the scorer.
        scorer = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score(seen),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-late",
        )
        # Run the scorer over all three deliveries.
        scorer.run()
        # Require one quarantined event.
        self.assertEqual(scorer.late_count, 1)
        # Read the late-event records.
        late_records = broker.records("late-events")
        # Require exactly one late-event record.
        self.assertEqual(len(late_records), 1)
        # Require the reason to name the order violation.
        self.assertIn("out-of-order", late_records[0]["value"]["reason"])
        # Read the score records.
        scores = broker.records("scores")
        # Require no score for the late event.
        self.assertEqual([record["value"]["event_sequence"] for record in scores], [0, 2])
        # Require state to advance only for the two valid events.
        self.assertEqual(scorer.state_advance_count, 2)
        # Require the later feature row to see only the first valid event.
        self.assertEqual(seen[-1]["sender_prior_count"], 1)

    # Check that no produced or consumed message contains a label or balance field.
    def test_no_label_or_balance_in_event(self):
        # Create a broker with the three demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Create an ordered producer.
        producer = OrderedProducer(broker)
        # Publish two valid events.
        producer.publish("events", _event(1, 0))
        # Publish the second valid event.
        producer.publish("events", _event(2, 1))
        # Build the scorer with a recording callback.
        scorer = StreamingScorer(
            broker=broker,
            event_topic="events",
            model_name="model_a",
            score_fn=_recording_score([]),
            threshold=0.5,
            emitted_types=MODEL_A_EMITTED_TYPES,
            group="group-label-free",
        )
        # Run the scorer so score records exist.
        scorer.run()
        # Combine the imported forbidden sets for the scan.
        forbidden = FORBIDDEN_EVENT_KEYS | FORBIDDEN_BALANCE_KEYS
        # Walk every topic that the demo can produce or consume.
        for topic in ("events", "scores", "late-events"):
            # Walk every stored record in the topic.
            for record in broker.records(topic):
                # Require no forbidden key in the message value.
                self.assertFalse(set(record["value"]) & forbidden, msg=f"{topic} {record['offset']}")
                # Require event_id to remain metadata rather than a message field.
                self.assertNotIn("event_id", record["value"], msg=topic)


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
