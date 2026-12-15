# Purpose: Create and verify the four one-partition K4a Kafka topics explicitly.
# Inputs: Bootstrap server address, defaulting to localhost:9092.
# Outputs: paysim-events, ato-events, scores, and late-events each with one partition.
# How to run: .venv\Scripts\python.exe docker\create_topics.py
# Used by: the K4a real Kafka contract gate before tests/test_kafka_adapter.py runs.

# Use argparse to accept an optional bootstrap override without changing defaults.
import argparse

# Use the kafka-python admin client verified in the K4a environment.
from kafka.admin import KafkaAdminClient, NewTopic

# Keep the exact topic names required by the K4a contract in one tuple.
TOPICS = ("paysim-events", "ato-events", "scores", "late-events")


# Create any missing topics and verify every required topic has one partition.
def ensure_topics(bootstrap_servers):
    # Connect an admin client to the local single-node KRaft broker.
    admin = KafkaAdminClient(
        bootstrap_servers=bootstrap_servers,
        client_id="trustflow-create-topics",
    )
    # Always close the admin client after the requests finish.
    try:
        # Read the existing topic names from the broker.
        existing = set(admin.list_topics())
        # Build creation requests only for topics that do not already exist.
        missing = [
            NewTopic(name=topic, num_partitions=1, replication_factor=1)
            for topic in TOPICS
            if topic not in existing
        ]
        # Create the missing topics with explicit one-partition metadata.
        if missing:
            # Ask the broker to create every missing topic.
            admin.create_topics(new_topics=missing, validate_only=False)
        # Read metadata for all required topics after creation.
        descriptions = admin.describe_topics(list(TOPICS))
        # Index descriptions by the topic name field returned by kafka-python.
        by_name = {
            description.get("topic", description.get("name")): description
            for description in descriptions
        }
        # Verify each required topic exists with exactly one partition.
        for topic in TOPICS:
            # Reject a missing topic instead of letting tests fail later.
            if topic not in by_name:
                # Raise a clear error naming the missing topic.
                raise RuntimeError(f"topic {topic} was not created")
            # Read the partition metadata for this topic.
            partitions = by_name[topic].get("partitions", [])
            # Require the demo's one-partition ordering contract.
            if len(partitions) != 1:
                # Raise a clear error with the observed partition count.
                raise RuntimeError(
                    f"topic {topic} has {len(partitions)} partitions instead of 1"
                )
            # Print one concise confirmation line per verified topic.
            print(f"{topic}: 1 partition")
    # Close the admin client even when creation or verification raises.
    finally:
        # Release the admin client connection.
        admin.close()


# Run the topic setup when this file is invoked directly.
def main():
    # Build a parser with the optional Kafka bootstrap address.
    parser = argparse.ArgumentParser(description="Create TrustFlow K4 Kafka topics.")
    # Default to the compose broker address on the local machine.
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    # Parse command-line arguments.
    args = parser.parse_args()
    # Create and verify all required one-partition topics.
    ensure_topics(args.bootstrap_servers)


# Guard direct script execution.
if __name__ == "__main__":
    # Run the topic creation entry point.
    main()
