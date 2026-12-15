# Purpose: Verify the K2 fake broker, ordered producer, and the no-Kafka-import rule.
# Inputs: Tiny hand-made event dictionaries and one in-memory broker; no real data or Kafka client is used.
# Outputs: unittest pass/fail results for partitions, offsets, consumer groups, seek, and producer guards.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_broker -v
# Used by: the K2 streaming contract gate and the full repository test suite.

# Use ast to inspect module imports without importing a Kafka client.
import ast

# Use unittest to match the repository test style.
import unittest

# Use pathlib to locate the streaming package relative to this test file.
from pathlib import Path

# Import the fake broker and ordered producer under test.
from src.streaming.fake_broker import FakeBroker

# Import the producer guard exception and class under test.
from src.streaming.producer import OrderedProducer, ProducerOrderError


# Build a fresh valid event so one test cannot mutate another test's fixture.
def _event(step, sequence):
    # Return exactly the six contract fields with simple values.
    return {
        "step": step,
        "event_sequence": sequence,
        "nameOrig": "S1",
        "nameDest": "R1",
        "type": "CASH_OUT",
        "amount": 10.0,
    }


# Hold the broker and producer tests.
class StreamingBrokerTests(unittest.TestCase):
    # Check one partition, monotonic offsets, separate group commits, and seek.
    def test_D7_fake_broker_interface(self):
        # Create a broker with the three demo topics.
        broker = FakeBroker(["events", "scores", "late-events"])
        # Require exactly one partition for the event topic.
        self.assertEqual(broker.partitions("events"), 1)
        # Send the first event and capture its offset.
        first_offset = broker.send("events", "S1", _event(1, 0))
        # Send the second event and capture its offset.
        second_offset = broker.send("events", "S1", _event(1, 1))
        # Require the offsets to start at zero and increase by one.
        self.assertEqual([first_offset, second_offset], [0, 1])
        # Poll both events for consumer group A.
        group_a = broker.poll("events", "group-a", max_messages=2)
        # Require group A to see both offsets in order.
        self.assertEqual([record["offset"] for record in group_a], [0, 1])
        # Commit group A after the second record.
        broker.commit("events", "group-a", group_a[-1]["offset"])
        # Require group A to hold its own committed offset.
        self.assertEqual(broker.committed("events", "group-a"), 1)
        # Poll the first event for consumer group B.
        group_b = broker.poll("events", "group-b", max_messages=1)
        # Require group B to start at offset zero independently.
        self.assertEqual([record["offset"] for record in group_b], [0])
        # Commit group B at offset zero.
        broker.commit("events", "group-b", 0)
        # Require group B to hold a different committed offset.
        self.assertEqual(broker.committed("events", "group-b"), 0)
        # Rewind group A to the beginning.
        broker.seek_to_beginning("events", "group-a")
        # Poll group A again after the rewind.
        replayed = broker.poll("events", "group-a", max_messages=1)
        # Require the rewind to replay offset zero.
        self.assertEqual([record["offset"] for record in replayed], [0])
        # Require the broker record log to remain four records long.
        self.assertEqual(broker.count("events"), 2)

    # Check that the ordered producer rejects repeated sequences and backwards keys.
    def test_ordered_producer_rejects_decreasing_and_repeated_keys(self):
        # Create a broker with one event topic.
        broker = FakeBroker(["events"])
        # Create the ordered producer under test.
        producer = OrderedProducer(broker)
        # Publish the first valid event.
        producer.publish("events", _event(1, 0))
        # Publish the second valid event.
        producer.publish("events", _event(1, 1))
        # Require a repeated event_sequence to be refused.
        with self.assertRaises(ProducerOrderError):
            # Attempt to publish the same sequence again.
            producer.publish("events", _event(2, 1))
        # Require a backwards step with a higher sequence to be refused.
        with self.assertRaises(ProducerOrderError):
            # Attempt to publish a lower step after step one.
            producer.publish("events", _event(0, 2))
        # Require the rejected events never reached the broker.
        self.assertEqual(broker.count("events"), 2)
        # Require the last accepted key to remain the second valid event.
        self.assertEqual(producer.last_key("events"), (1, 1))

    # Check that no non-adapter streaming module imports a Kafka client.
    def test_no_kafka_client_import_outside_adapter(self):
        # Locate the streaming package from this test file.
        package = Path(__file__).resolve().parents[1] / "src" / "streaming"
        # Walk every Python source file in the package.
        for path in package.glob("*.py"):
            # Skip the K4 adapter and integration helper modules allowed to import kafka.
            if path.name in {"kafka_broker.py", "kafka_integration.py"}:
                # Continue to the next streaming module.
                continue
            # Parse the source into an AST.
            tree = ast.parse(path.read_text(encoding="utf-8"))
            # Walk every AST node looking for imports.
            for node in ast.walk(tree):
                # Check regular import statements.
                if isinstance(node, ast.Import):
                    # Walk each imported alias.
                    for alias in node.names:
                        # Read the top-level module name.
                        root = alias.name.split(".")[0]
                        # Require the module not to be a Kafka client.
                        self.assertNotIn(root, {"kafka", "confluent_kafka"}, msg=str(path))
                # Check from-import statements.
                if isinstance(node, ast.ImportFrom):
                    # Read the top-level module name from the import source.
                    root = (node.module or "").split(".")[0]
                    # Require the module not to be a Kafka client.
                    self.assertNotIn(root, {"kafka", "confluent_kafka"}, msg=str(path))


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
