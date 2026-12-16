# Purpose: Implement the K4a real Kafka broker adapter with the same broker surface as FakeBroker.
# Inputs: Topic names, consumer groups, string keys, JSON-serializable value dictionaries, and offsets.
# Outputs: One-partition JSON records, manual per-group commits, committed-offset translation, polls, and beginning seeks.
# How to run: Imported by tests/test_kafka_adapter.py when TRUSTFLOW_KAFKA=1.
# Used by: the K4a contract gate and later real-broker streaming runs.

# Use json to serialize UTF-8 key/value payloads without adding any fields.
import json

# Use kafka-python's verified producer, consumer, and offset structs.
from kafka import KafkaConsumer, KafkaProducer

# Use TopicPartition for partition-zero addressing and OffsetAndMetadata for Kafka commits.
from kafka.structs import OffsetAndMetadata, TopicPartition


# Create a real producer that keeps one in-flight request per connection for order.
def create_ordered_producer(
    bootstrap_servers="localhost:9092",
    acks="all",
):
    # Build a producer with explicit all-acks and ordered in-flight limits.
    return KafkaProducer(
        # Connect to the configured local broker.
        bootstrap_servers=bootstrap_servers,
        # Require every in-sync replica to acknowledge writes.
        acks=acks,
        # Prevent retry reordering by keeping only one request in flight.
        max_in_flight_requests_per_connection=1,
    )


# Adapt the one-partition K2 broker interface to a real single-node Kafka broker.
class KafkaBroker:
    # Create a producer with all-acks and manual-commit consumer support.
    def __init__(self, bootstrap_servers="localhost:9092", acks="all"):
        # Store the bootstrap address used by consumers created later.
        self._bootstrap_servers = bootstrap_servers
        # Store the required producer acknowledgement mode.
        self._acks = acks
        # Cache one manual-commit consumer per (group, topic) pair.
        self._consumers = {}
        # Track close so cleanup is idempotent.
        self._closed = False
        # Build the producer with manual UTF-8 key and JSON value encoding.
        self._producer = KafkaProducer(
            # Connect to the configured local broker.
            bootstrap_servers=bootstrap_servers,
            # Require every in-sync replica to acknowledge writes.
            acks=acks,
        )

    # Encode a key as UTF-8 bytes while allowing a missing key.
    @staticmethod
    def _encode_key(key):
        # Preserve None so Kafka records have no key when the caller omits one.
        if key is None:
            # Return None for a keyless record.
            return None
        # Convert the key to text and encode it as UTF-8.
        return str(key).encode("utf-8")

    # Encode one value dictionary as compact UTF-8 JSON bytes.
    @staticmethod
    def _encode_value(value):
        # Require a mapping so the broker never stores a non-dictionary payload.
        if not isinstance(value, dict):
            # Reject non-dictionary values with a clear error.
            raise TypeError("KafkaBroker values must be dictionaries")
        # Serialize the exact dictionary without adding or removing any field.
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )

    # Decode one UTF-8 key while allowing a keyless record.
    @staticmethod
    def _decode_key(data):
        # Preserve None for a keyless record.
        if data is None:
            # Return None when the Kafka record has no key.
            return None
        # Decode the key bytes back to text.
        return data.decode("utf-8")

    # Decode one UTF-8 JSON value back to a dictionary.
    @staticmethod
    def _decode_value(data):
        # Preserve None if somehow a tombstone is consumed.
        if data is None:
            # Return None for a keyless tombstone value.
            return None
        # Decode UTF-8 bytes and parse the JSON object.
        return json.loads(data.decode("utf-8"))

    # Create or reuse the manual-commit consumer for one topic and group.
    def _consumer_for(self, topic, group):
        # Build the cache key from group and topic.
        cache_key = (group, topic)
        # Build the partition-zero handle for this topic.
        partition = TopicPartition(topic, 0)
        # Reuse the existing consumer when this group/topic pair was already opened.
        if cache_key in self._consumers:
            # Return the cached consumer and partition handle.
            return self._consumers[cache_key], partition
        # Create a consumer with automatic commits disabled.
        consumer = KafkaConsumer(
            # Connect to the same local broker as the producer.
            bootstrap_servers=self._bootstrap_servers,
            # Give the consumer its independent group id.
            group_id=group,
            # Disable auto commit so every offset commit is an explicit call.
            enable_auto_commit=False,
            # Start from the earliest offset when a group has no committed offset.
            auto_offset_reset="earliest",
        )
        # Assign only partition zero because every demo topic has one partition.
        consumer.assign([partition])
        # Read any existing committed offset for this group and partition.
        raw_committed = consumer.committed(partition)
        # Resume from the committed next offset when one exists.
        if raw_committed is None:
            # Start a new group at the beginning of the partition.
            consumer.seek_to_beginning(partition)
        # Resume from the stored next offset for a group that has committed before.
        else:
            # Seek to the next Kafka offset stored by a previous commit.
            consumer.seek(partition, raw_committed)
        # Cache the consumer for later polls and commits.
        self._consumers[cache_key] = consumer
        # Return the new consumer and partition handle.
        return consumer, partition

    # Convert a kafka-python ConsumerRecord into the K2 record dictionary shape.
    @staticmethod
    def _record(record):
        # Return the same metadata keys used by FakeBroker.
        return {
            "topic": record.topic,
            "partition": int(record.partition),
            "offset": int(record.offset),
            "key": KafkaBroker._decode_key(record.key),
            "value": KafkaBroker._decode_value(record.value),
            "timestamp_ns": int(record.timestamp) * 1_000_000,
        }

    # Append one JSON message to partition zero and return its Kafka offset.
    def send(self, topic, key, value, partition=0):
        # Reject any partition other than the single supported partition.
        if partition != 0:
            # Raise a clear error instead of silently rerouting the message.
            raise ValueError("KafkaBroker only accepts partition 0")
        # Send one record synchronously so the returned offset is committed by the broker.
        future = self._producer.send(
            # Publish to the requested topic.
            topic,
            # Encode the caller-provided key as UTF-8 bytes.
            key=self._encode_key(key),
            # Encode the dictionary as UTF-8 JSON bytes.
            value=self._encode_value(value),
            # Force the one allowed partition.
            partition=0,
        )
        # Wait for the broker acknowledgement and read the assigned offset.
        metadata = future.get(timeout=30)
        # Return the broker-assigned offset.
        return int(metadata.offset)

    # Read up to max_messages from the group's current position in partition zero.
    def poll(self, topic, group, max_messages=1):
        # Reject a non-positive batch size like FakeBroker does.
        if max_messages < 1:
            # Raise a clear error for an unusable poll.
            raise ValueError("max_messages must be at least 1")
        # Open or reuse the manual-commit consumer for this group and topic.
        consumer, partition = self._consumer_for(topic, group)
        # Poll the broker with a bounded wait for new records.
        batch = consumer.poll(timeout_ms=500, max_records=max_messages)
        # Collect partition-zero records from the returned partition map.
        records = []
        # Read records from every returned partition entry.
        for returned_partition, returned_records in batch.items():
            # Keep only the assigned partition for this topic.
            if returned_partition == partition:
                # Append each consumer record for conversion.
                records.extend(returned_records)
        # Sort by offset so the returned order is deterministic.
        records.sort(key=lambda record: record.offset)
        # Return at most max_messages records in the K2 dictionary shape.
        return [self._record(record) for record in records[:max_messages]]

    # Commit our last-processed offset by storing Kafka's next offset.
    def commit(self, topic, group, offset):
        # Open or reuse the manual-commit consumer for this group and topic.
        consumer, partition = self._consumer_for(topic, group)
        # Convert our last-processed offset to Kafka's next offset and commit synchronously.
        consumer.commit(
            offsets={
                partition: OffsetAndMetadata(offset=int(offset) + 1, metadata="")
            }
        )

    # Return our last-processed committed offset, or None when absent.
    def committed(self, topic, group):
        # Read the raw Kafka next offset for this group and partition.
        raw = self.raw_committed_offset(topic, group)
        # Preserve the absence of a commit as None.
        if raw is None:
            # Return None when this group has never committed.
            return None
        # Convert Kafka's next offset back to our last-processed offset.
        return int(raw) - 1

    # Return the raw Kafka committed next offset, or None when absent.
    def raw_committed_offset(self, topic, group):
        # Open or reuse the manual-commit consumer for this group and topic.
        consumer, partition = self._consumer_for(topic, group)
        # Read the committed offset from the Kafka group coordinator.
        raw = consumer.committed(partition)
        # Preserve an absent commit as None.
        if raw is None:
            # Return None when there is no stored offset.
            return None
        # Return the raw next offset stored in Kafka.
        return int(raw)

    # Rewind one consumer group to the beginning for replay tests.
    def seek_to_beginning(self, topic, group):
        # Open or reuse the manual-commit consumer for this group and topic.
        consumer, partition = self._consumer_for(topic, group)
        # Reset the group's fetch position to the earliest offset.
        consumer.seek_to_beginning(partition)

    # Release all cached consumers and the producer.
    def close(self):
        # Make repeated close calls harmless.
        if self._closed:
            # Return immediately when cleanup already ran.
            return
        # Close every cached consumer first.
        for consumer in self._consumers.values():
            # Release the consumer's network and coordinator resources.
            consumer.close()
        # Clear the consumer cache after closing its entries.
        self._consumers.clear()
        # Close the producer after all sends have completed.
        self._producer.close(timeout=10)
        # Mark the adapter as closed.
        self._closed = True
