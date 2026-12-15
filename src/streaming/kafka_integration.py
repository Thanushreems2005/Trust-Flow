# Purpose: Provide K4b helpers for unique integration topics, cleanup, record scans, and restart markers.
# Inputs: Bootstrap address, suffix strings, KafkaBroker instances, topic names, and model filters.
# Outputs: One-partition topic lifecycle helpers, partition counts, all-topic record reads, and last scored sequences.
# How to run: Imported by tests/test_kafka_integration.py when TRUSTFLOW_KAFKA=1.
# Used by: the K4b real-Kafka integration tests and later Kafka harness rounds.

# Use time to wait briefly for asynchronous topic metadata propagation.
import time

# Use uuid to name consumer groups when callers do not supply one.
import uuid

# Use kafka-python admin classes for explicit topic creation, metadata, and deletion.
from kafka.admin import KafkaAdminClient, NewTopic


# Build the four suffixed demo topic names for one integration test environment.
def integration_topic_names(suffix):
    # Return a mapping with stable keys and unique suffixed topic names.
    return {
        "events": f"paysim-events-{suffix}",
        "ato_events": f"ato-events-{suffix}",
        "scores": f"scores-{suffix}",
        "late_events": f"late-events-{suffix}",
    }


# Build one admin client with a clear client id for integration setup.
def _admin_client(bootstrap_servers):
    # Return a connected admin client for the local broker.
    return KafkaAdminClient(
        bootstrap_servers=bootstrap_servers,
        client_id="trustflow-kafka-integration",
    )


# Index topic metadata descriptions by topic name.
def _descriptions_by_name(descriptions):
    # Use the kafka-python topic name field and fall back to name for compatibility.
    return {
        description.get("topic", description.get("name")): description
        for description in descriptions
    }


# Wait briefly for created topic metadata to show the requested partitions.
def _wait_for_topics(admin, topics, num_partitions, timeout_seconds=10):
    # Set a bounded deadline so missing metadata cannot hang the test.
    deadline = time.monotonic() + timeout_seconds
    # Poll metadata until every topic reports the requested partition count.
    while True:
        # Read metadata for every requested topic.
        by_name = _descriptions_by_name(admin.describe_topics(topics))
        # Collect topics that are absent or still have the wrong partition count.
        invalid = {}
        # Check every requested topic.
        for topic in topics:
            # Read the observed partition count, defaulting to zero when absent.
            observed = len(by_name.get(topic, {}).get("partitions", []))
            # Record any topic that is not ready with the requested count.
            if observed != num_partitions:
                # Store the observed count for the timeout error message.
                invalid[topic] = observed
        # Stop once every topic has the exact requested partition count.
        if not invalid:
            # Return the ready metadata map.
            return by_name
        # Fail clearly when metadata never becomes ready before the deadline.
        if time.monotonic() >= deadline:
            # Raise a clear error with each topic's observed partition count.
            raise RuntimeError(
                f"topics did not reach {num_partitions} partitions: {invalid}"
            )
        # Sleep briefly before retrying asynchronous metadata propagation.
        time.sleep(0.1)


# Create the requested topics with one partition and verify their metadata.
def create_topics(bootstrap_servers, topics, num_partitions=1, replication_factor=1):
    # Convert the topic iterable once so it can be reused for verification.
    topic_list = list(topics)
    # Connect the admin client to the local broker.
    admin = _admin_client(bootstrap_servers)
    # Always close the admin client after the requests finish.
    try:
        # Read the existing topic names from the broker.
        existing = set(admin.list_topics())
        # Build creation requests only for topics that do not already exist.
        missing = [
            NewTopic(
                name=topic,
                num_partitions=num_partitions,
                replication_factor=replication_factor,
            )
            for topic in topic_list
            if topic not in existing
        ]
        # Create the missing topics when there are any.
        if missing:
            # Ask the broker to create every missing topic explicitly.
            admin.create_topics(new_topics=missing, validate_only=False)
        # Wait until every requested topic reports the requested partition count.
        _wait_for_topics(admin, topic_list, num_partitions)
    # Close the admin client even when setup raises.
    finally:
        # Release the admin client connection.
        admin.close()


# Delete the requested topics when they exist.
def delete_topics(bootstrap_servers, topics):
    # Convert the topic iterable once for filtering and deletion.
    topic_list = list(topics)
    # Connect the admin client to the local broker.
    admin = _admin_client(bootstrap_servers)
    # Always close the admin client after the requests finish.
    try:
        # Read the existing topic names before deleting.
        existing = set(admin.list_topics())
        # Keep only requested topics that are still present.
        present = [topic for topic in topic_list if topic in existing]
        # Delete the topics when at least one is present.
        if present:
            # Ask the broker to delete the test topics and wait for the response.
            admin.delete_topics(present, timeout_ms=10000)
    # Close the admin client even when deletion raises.
    finally:
        # Release the admin client connection.
        admin.close()


# Return the partition count for each requested topic.
def topic_partition_counts(bootstrap_servers, topics):
    # Convert the topic iterable once for metadata lookup.
    topic_list = list(topics)
    # Connect the admin client to the local broker.
    admin = _admin_client(bootstrap_servers)
    # Always close the admin client after the metadata request.
    try:
        # Read metadata for every requested topic.
        by_name = _descriptions_by_name(admin.describe_topics(topic_list))
        # Build the returned topic-to-partition-count mapping.
        counts = {}
        # Walk each requested topic in input order.
        for topic in topic_list:
            # Reject missing metadata instead of returning a misleading count.
            if topic not in by_name:
                # Raise a clear error naming the missing topic.
                raise RuntimeError(f"topic {topic} was not found")
            # Store the observed partition count.
            counts[topic] = len(by_name[topic].get("partitions", []))
        # Return the partition counts.
        return counts
    # Close the admin client even when metadata lookup raises.
    finally:
        # Release the admin client connection.
        admin.close()


# Read every record from one topic starting at the beginning.
def read_topic_records(broker, topic, group=None):
    # Build a unique consumer group when the caller omits one.
    read_group = group or f"read-{uuid.uuid4().hex}"
    # Rewind the read group to offset zero before polling.
    broker.seek_to_beginning(topic, read_group)
    # Collect records in offset order until the topic is exhausted.
    records = []
    # Keep polling until an empty batch marks the end of the topic.
    while True:
        # Poll a bounded batch for this read group.
        batch = broker.poll(topic, read_group, max_messages=100)
        # Stop when the broker has no more records at the current position.
        if not batch:
            # Exit the read loop at the end of the topic.
            break
        # Append the returned records in order.
        records.extend(batch)
    # Return every record observed on the topic.
    return records


# Read the scores topic and return the highest scored sequence for one model.
def read_last_scored_sequence(broker, scores_topic, group=None, model_name=None):
    # Read every score record from the beginning with a unique read group.
    records = read_topic_records(broker, scores_topic, group)
    # Collect sequences that match the optional model filter.
    sequences = [
        int(record["value"]["event_sequence"])
        for record in records
        if model_name is None or record["value"].get("model") == model_name
    ]
    # Return -1 when no score exists, otherwise the highest scored sequence.
    return max(sequences, default=-1)
