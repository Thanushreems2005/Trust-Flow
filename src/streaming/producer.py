# Purpose: Publish events to the K2 broker only while (step, event_sequence) is non-decreasing and unique.
# Inputs: A fake broker and six-field event dictionaries from a CSV reader or test fixture.
# Outputs: Monotonic offsets for accepted events; ProducerOrderError for repeated or backwards keys.
# How to run: Imported by the K2 tests and the later K3 replay.
# Used by: tests/test_streaming_broker.py, tests/test_streaming_scorer.py, and the streaming shell.

# Import the contract validator so the producer publishes only six-field events.
from src.streaming.event_contract import validate_event


# Use a dedicated error type so callers can distinguish producer order rejection.
class ProducerOrderError(ValueError):
    # Keep the standard exception behavior with a producer-specific name.
    pass


# Enforce the ordered-producer rule per topic.
class OrderedProducer:
    # Keep one broker reference and per-topic ordering state.
    def __init__(self, broker):
        # Store the broker used for accepted messages.
        self.broker = broker
        # Track the last accepted key per topic.
        self._last_key = {}
        # Track every accepted event_sequence per topic.
        self._seen = {}

    # Validate and publish one event, or reject it before the broker sees it.
    def publish(self, topic, event):
        # Validate the event and get a fresh six-field dict.
        validated = validate_event(event)
        # Read the sequence used for the duplicate guard.
        sequence = validated["event_sequence"]
        # Build the order key used by the decreasing guard.
        key = (validated["step"], sequence)
        # Create the per-topic seen set on first use.
        seen = self._seen.setdefault(topic, set())
        # Reject a repeated sequence even when the step is different.
        if sequence in seen:
            # Raise before the broker send so no duplicate is stored.
            raise ProducerOrderError(f"repeated event_sequence on {topic}: {sequence}")
        # Read the last accepted key for this topic.
        last = self._last_key.get(topic)
        # Reject a key that moves backward in (step, event_sequence) order.
        if last is not None and key < last:
            # Raise before the broker send so no backwards event is stored.
            raise ProducerOrderError(f"decreasing order key on {topic}: {key} after {last}")
        # Publish the validated event with the sender account as the key.
        offset = self.broker.send(topic, validated["nameOrig"], validated)
        # Record the accepted sequence only after a successful send.
        seen.add(sequence)
        # Record the accepted key only after a successful send.
        self._last_key[topic] = key
        # Return the broker-assigned offset.
        return offset

    # Return the last accepted key for one topic, or None before the first publish.
    def last_key(self, topic):
        # Read the per-topic order state without mutating it.
        return self._last_key.get(topic)
