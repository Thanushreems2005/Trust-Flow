# Purpose: Provide the K2 in-memory broker interface without importing any Kafka client.
# Inputs: Topic names and in-memory message dictionaries from the producer and scorer.
# Outputs: One-partition topics, monotonic offsets, per-group polls, commits, and a beginning seek; committed = offset of the last processed record, not the next offset to read, and a lower commit is accepted after an explicit seek.
# How to run: Imported by the K2 tests and the later K3 fake-broker replay.
# Used by: tests/test_streaming_broker.py, tests/test_streaming_scorer.py, and the streaming shell.

# Use time to stamp each stored record with a message timestamp.
import time


# Keep the fake broker explicit and small so the K2 shell can be audited line by line.
class FakeBroker:
    # Create the requested one-partition topics and empty group state.
    def __init__(self, topics=()):
        # Store one append-only log per topic.
        self._logs = {}
        # Store each consumer group's next read position.
        self._positions = {}
        # Store each consumer group's committed offset.
        self._committed = {}
        # Register every requested topic with the mandatory single partition.
        for topic in topics:
            # Create the topic through the same guard used by later sends.
            self.create_topic(topic)

    # Create one topic and reject any partition count other than one.
    def create_topic(self, topic, partitions=1):
        # Reject a partition count that would break the demo ordering contract.
        if partitions != 1:
            # Raise a clear error instead of creating a misleading topic.
            raise ValueError("FakeBroker supports exactly one partition per topic")
        # Keep an existing topic unchanged so topic creation is idempotent.
        if topic not in self._logs:
            # Start the topic with an empty append-only log.
            self._logs[topic] = []

    # Return the fixed partition count for one existing topic.
    def partitions(self, topic):
        # Reject an unknown topic instead of inventing metadata.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Return the single partition count.
        return 1

    # Return the known topic names in insertion order.
    def topics(self):
        # Materialize the keys so callers cannot mutate the internal dictionary.
        return tuple(self._logs)

    # Append one message and return its monotonic offset.
    def send(self, topic, key, value, partition=0):
        # Reject any partition other than the single supported partition.
        if partition != 0:
            # Raise a clear error instead of silently rerouting the message.
            raise ValueError("FakeBroker only accepts partition 0")
        # Ensure the topic exists before appending.
        if topic not in self._logs:
            # Create the topic with the mandatory single partition.
            self.create_topic(topic)
        # Read the topic log once.
        log = self._logs[topic]
        # Use the append position as the offset so offsets are monotonic.
        offset = len(log)
        # Build the stored record with fake Kafka-like metadata.
        record = {
            "topic": topic,
            "partition": 0,
            "offset": offset,
            "key": key,
            "value": dict(value),
            "timestamp_ns": time.time_ns(),
        }
        # Append the record to the topic log.
        log.append(record)
        # Return the assigned offset to the caller.
        return offset

    # Read up to max_messages from the group's current position.
    def poll(self, topic, group, max_messages=1):
        # Reject an unknown topic instead of returning a misleading empty list.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Reject a non-positive batch size.
        if max_messages < 1:
            # Raise a clear error for an unusable poll.
            raise ValueError("max_messages must be at least 1")
        # Build the per-group position key.
        position_key = (group, topic)
        # Read the current position, defaulting to the beginning.
        position = self._positions.get(position_key, 0)
        # Slice the log from the current position.
        selected = self._logs[topic][position : position + max_messages]
        # Advance the group position by the number of returned records.
        self._positions[position_key] = position + len(selected)
        # Return the selected records in order.
        return selected

    # Commit one consumed offset for one group and topic.
    def commit(self, topic, group, offset):
        # Reject an unknown topic instead of recording a meaningless commit.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Build the per-group commit key.
        commit_key = (group, topic)
        # Record the new committed offset for this group and topic.
        # A restart replay may commit older offsets after an explicit seek, so commits can move backward.
        self._committed[commit_key] = offset

    # Return the committed offset for one group and topic, or None when absent.
    def committed(self, topic, group):
        # Return the stored value without inventing a default offset.
        return self._committed.get((group, topic))

    # Rewind one consumer group to offset zero for a restart replay.
    def seek_to_beginning(self, topic, group):
        # Reject an unknown topic instead of creating a phantom position.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Reset the group's read position to the beginning.
        self._positions[(group, topic)] = 0

    # Return the stored records for one topic in append order.
    def records(self, topic):
        # Reject an unknown topic instead of returning a misleading empty tuple.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Materialize the records so callers cannot mutate the log list.
        return tuple(self._logs[topic])

    # Return the number of stored records for one topic.
    def count(self, topic):
        # Reject an unknown topic instead of returning a misleading zero.
        if topic not in self._logs:
            # Raise a clear unknown-topic error.
            raise KeyError(topic)
        # Return the append-log length.
        return len(self._logs[topic])
