# Purpose: Provide the K2 scorer shell around the public StateEngine.process_event path.
# Inputs: A fake broker, injected score function, model name, emitted-types setting, and frozen threshold argument.
# Outputs: Score records, late-event records, skip counts, state-advance counts, and committed offsets after publish.
# How to run: Imported by tests/test_streaming_scorer.py and later K3-K6 streaming rounds.
# Used by: the K2 streaming scorer gate and the later step-coverage and Kafka rounds.

# Use UTC timestamps for the score emission time.
from datetime import datetime, timezone

# Import the public engine so the scorer never calls private record methods.
from src.feature_engineering.step01_state_engine import StateEngine

# Import the contract validator so every consumed message is six fields only.
from src.streaming.event_contract import validate_event


# Implement the single-consumer scorer shell with in-memory engine state.
class StreamingScorer:
    # Capture the broker, model identity, scoring callback, threshold, and topic settings.
    def __init__(
        self,
        broker,
        event_topic,
        model_name,
        score_fn,
        threshold,
        emitted_types=None,
        group=None,
        score_topic="scores",
        late_topic="late-events",
        last_scored_sequence=-1,
    ):
        # Store the broker used for input polling and output publishing.
        self.broker = broker
        # Store the input topic for this model.
        self.event_topic = event_topic
        # Store the model name placed in every score record.
        self.model_name = model_name
        # Store the injected score function; K2 uses a stub and later rounds use a frozen model.
        self.score_fn = score_fn
        # Store the frozen decision threshold as a float argument.
        self.threshold = float(threshold)
        # Store the emitted-type filter, or None when every type is scored.
        self._emitted_types = frozenset(emitted_types) if emitted_types is not None else None
        # Store the consumer group, defaulting to a deterministic model-and-topic name.
        self.group = group or f"{model_name}:{event_topic}"
        # Store the score topic used for successful scores.
        self.score_topic = score_topic
        # Store the quarantine topic used for engine order failures.
        self.late_topic = late_topic
        # Store the last published sequence for restart score suppression.
        self.last_scored_sequence = int(last_scored_sequence)
        # Create the single engine that owns sender and recipient state.
        self.engine = StateEngine()
        # Track the last accepted event sequence inside this run.
        self.last_processed = -1
        # Count duplicate or replay skips.
        self.skip_count = 0
        # Count engine order failures sent to late-events.
        self.late_count = 0
        # Count events that advanced engine state.
        self.state_advance_count = 0
        # Count published score records.
        self.score_count = 0
        # Count consumed input records.
        self.consumed_count = 0

    # Consume records until the topic is empty or the optional message cap is reached.
    def run(self, max_messages=None):
        # Track the number of records consumed by this run.
        consumed = 0
        # Keep polling while the caller has not set a cap or the cap is not reached.
        while max_messages is None or consumed < max_messages:
            # Poll one record for this consumer group.
            records = self.broker.poll(self.event_topic, self.group, max_messages=1)
            # Stop when the topic has no more records.
            if not records:
                # Leave the loop when the input is exhausted.
                break
            # Process every returned record in order.
            for record in records:
                # Process one consumed record through the scorer.
                self._consume(record)
                # Count the record in this run.
                consumed += 1
                # Count the record across the scorer lifetime.
                self.consumed_count += 1
        # Return the current counters for tests and later harnesses.
        return self.stats()

    # Process one broker record with the duplicate, late, filter, and publish rules.
    def _consume(self, record):
        # Validate the message value before the engine sees it.
        event = validate_event(record["value"])
        # Read the sequence used by every downstream rule.
        sequence = event["event_sequence"]
        # Treat any sequence at or below the last processed sequence as a duplicate or replay.
        if sequence <= self.last_processed:
            # Count the skip without advancing state.
            self.skip_count += 1
            # Commit the duplicate offset so the consumer can move past it.
            self.broker.commit(self.event_topic, self.group, record["offset"])
            # Stop processing this duplicate record.
            return
        # Try the public engine path because order errors are quarantined rather than retried.
        try:
            # Compute features through the public engine; state advances here.
            features = self.engine.process_event(event)
        # Catch the engine order error and send the event to quarantine.
        except ValueError as error:
            # Build a label-free late-event payload with provenance and the original event.
            late_payload = {
                "model": self.model_name,
                "event_sequence": sequence,
                "reason": str(error),
                "event": dict(event),
            }
            # Publish the late event before committing its input offset.
            self.broker.send(self.late_topic, sequence, late_payload)
            # Count the quarantined event.
            self.late_count += 1
            # Commit the quarantined offset so the run can continue.
            self.broker.commit(self.event_topic, self.group, record["offset"])
            # Stop without changing state or publishing a score.
            return
        # Remember the accepted sequence after the engine succeeds.
        self.last_processed = sequence
        # Count the state advance caused by the public engine call.
        self.state_advance_count += 1
        # Skip scoring for a non-emitted type while keeping the state advance.
        if self._emitted_types is not None and event["type"] not in self._emitted_types:
            # Commit the non-emitted event after its state advance.
            self.broker.commit(self.event_topic, self.group, record["offset"])
            # Stop without calling the score function.
            return
        # Suppress a score already published before a restart replay.
        if sequence <= self.last_scored_sequence:
            # Commit the replayed event after rebuilding its state contribution.
            self.broker.commit(self.event_topic, self.group, record["offset"])
            # Stop without calling the score function again.
            return
        # Score the prior-state features with the injected callback.
        score_value = float(self.score_fn(features))
        # Build the score record with the frozen threshold decision.
        score_payload = {
            "event_sequence": sequence,
            "model": self.model_name,
            "score": score_value,
            "flag": bool(score_value >= self.threshold),
            "event_timestamp": record.get("timestamp_ns"),
            "scored_at": datetime.now(timezone.utc).isoformat(),
        }
        # Publish the score before committing the input offset.
        self.broker.send(self.score_topic, self.model_name, score_payload)
        # Count the published score.
        self.score_count += 1
        # Remember the highest published sequence for a future restart.
        self.last_scored_sequence = sequence
        # Commit only after the score publish succeeded.
        self.broker.commit(self.event_topic, self.group, record["offset"])

    # Return a snapshot of the scorer counters.
    def stats(self):
        # Build one plain dict so callers cannot mutate scorer internals.
        return {
            "consumed": self.consumed_count,
            "state_advances": self.state_advance_count,
            "scores": self.score_count,
            "skips": self.skip_count,
            "late": self.late_count,
            "last_processed": self.last_processed,
            "last_scored_sequence": self.last_scored_sequence,
        }
