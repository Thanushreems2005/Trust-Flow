# Purpose: Run the K6 Model B streaming demo against a fake or real Kafka broker with flags and a summary.
# Inputs: A positive event limit, a fake or kafka broker mode, Model B frozen artifacts, and the synthetic_ato raw stream.
# Outputs: Progress lines, flagged score lines, a final summary line, and cleanup of unique demo Kafka topics.
# How to run: .venv\Scripts\python.exe -m src.streaming.step04_demo --events 2000 --broker fake
# Used by: the K6 packaging gate, tests/test_streaming_demo.py, and docs/kafka-demo-readme.md.

# Parse CLI arguments without touching any files at import time.
import argparse

# Bound raw stream production to the requested event limit.
import itertools

# Serialize progress, flagged score, and final summary lines.
import json

# Select the default standard output stream.
import sys

# Measure demo elapsed seconds for the final summary.
import time

# Generate unique topic and consumer-group names for Kafka demo runs.
import uuid

# Import the K2 CSV reader for the Model B synthetic raw event stream.
from src.streaming.csv_events import iter_csv_events

# Import the contract validator so only six-field events are published.
from src.streaming.event_contract import validate_event

# Import the in-memory K2 broker for the default fake mode.
from src.streaming.fake_broker import FakeBroker

# Import the real Kafka broker for the kafka mode.
from src.streaming.kafka_broker import KafkaBroker

# Import Kafka topic lifecycle and score record reader helpers.
from src.streaming.kafka_integration import (
    create_topics,
    delete_topics,
    read_topic_records,
)

# Import the frozen model loader for Model B scoring.
from src.streaming.model_adapter import load_frozen_model

# Import the K2 scorer shell used by the demo.
from src.streaming.scorer import StreamingScorer

# Import the K3 fixed model specification list.
from src.streaming.step01_verify_equivalence import MODEL_SPECS

# Import the K5 forbidden-metric report guard.
from src.streaming.step03_measure_latency import assert_no_fraud_metrics

# Connect to the local single-node Kafka broker in kafka mode.
BOOTSTRAP_SERVERS = "localhost:9092"

# Default to the K6 required 2,000-event demo run.
DEFAULT_EVENTS = 2000

# Print a progress line at every multiple of 500 produced events.
PROGRESS_EVERY = 500

# Keep fake broker topic names stable for the broker-free demo tests.
FAKE_TOPICS = {
    "events": "events",
    "scores": "scores",
    "late_events": "late-events",
}


# Build unique demo topic names for one real-Kafka demo run.
def _demo_topic_names(run_id):
    # Return the three unique one-partition demo topic names.
    return {
        "events": f"demo-events-{run_id}",
        "scores": f"demo-scores-{run_id}",
        "late_events": f"demo-late-events-{run_id}",
    }


# Validate the requested demo event limit before opening any broker.
def _validate_event_limit(event_limit):
    # Reject booleans and non-integer values instead of coercing them silently.
    if isinstance(event_limit, bool) or not isinstance(event_limit, int):
        # Raise a clear value error for a non-integer event limit.
        raise ValueError("event_limit must be a positive integer")
    # Require at least one event for a meaningful demo summary.
    if event_limit < 1:
        # Raise a clear value error for zero or negative limits.
        raise ValueError("event_limit must be at least 1")
    # Return the validated positive event limit.
    return event_limit


# Validate the requested broker mode.
def _validate_broker_name(broker_name):
    # Accept only the two documented demo broker modes.
    if broker_name not in ("fake", "kafka"):
        # Raise a clear value error naming the supported modes.
        raise ValueError("broker_name must be 'fake' or 'kafka'")
    # Return the validated broker mode.
    return broker_name


# Build the Model B score spec and frozen adapter through the allowed loader.
def _load_model_b():
    # Find the Model B specification from the fixed K3 order.
    spec = next(item for item in MODEL_SPECS if item["name"] == "B")
    # Load the frozen Model B adapter directly by joblib.
    adapter = load_frozen_model("B", spec["artifact_dir"])
    # Return the raw dataset spec and the frozen scoring adapter.
    return spec, adapter


# Produce up to event_limit raw Model B events and print progress every 500 events.
def _produce_events(broker, topic, spec, event_limit, stream):
    # Read the Model B synthetic raw stream in file order.
    events = iter_csv_events(spec["raw_path"], spec["dataset"])
    # Count events accepted by the broker.
    produced = 0
    # Close the CSV generator when the bounded prefix stops early.
    try:
        # Walk only the bounded prefix requested by the demo.
        for event in itertools.islice(events, event_limit):
            # Validate the six-field event before publishing it.
            validate_event(event)
            # Publish the event with its nameOrig key on partition zero.
            broker.send(topic, event["nameOrig"], event)
            # Count the published event.
            produced += 1
            # Print a progress line at each 500-event multiple.
            if produced % PROGRESS_EVERY == 0:
                # Build the progress payload with the produced event count.
                progress = {"events": produced}
                # Print the progress payload on its own labeled line.
                print(
                    "PROGRESS_JSON: " + json.dumps(progress, sort_keys=True),
                    file=stream,
                    flush=True,
                )
    # Release the CSV reader even when islice stops before the file end.
    finally:
        # Close the CSV generator and its underlying file handle.
        events.close()
    # Return the number of events published to the input topic.
    return produced


# Run the demo and return its final summary dictionary.
def run_demo(
    event_limit=DEFAULT_EVENTS,
    broker_name="fake",
    broker=None,
    stream=None,
    bootstrap_servers=BOOTSTRAP_SERVERS,
):
    # Validate the event limit before creating topics or brokers.
    event_limit = _validate_event_limit(event_limit)
    # Validate the broker mode before opening any client.
    broker_name = _validate_broker_name(broker_name)
    # Use standard output when the caller does not pass a stream.
    if stream is None:
        # Set the default output stream.
        stream = sys.stdout
    # Load the Model B raw specification and frozen adapter.
    spec, adapter = _load_model_b()
    # Build a unique run token for groups, topics, and score reads.
    run_id = uuid.uuid4().hex[:8]
    # Track whether this function owns the broker for cleanup.
    owns_broker = broker is None
    # Track whether real Kafka demo topics must be deleted.
    topics_created = False
    # Select fake topic names or unique Kafka topic names.
    if broker_name == "fake":
        # Use the stable fake broker topics.
        topics = dict(FAKE_TOPICS)
    else:
        # Build unique real-Kafka demo topic names.
        topics = _demo_topic_names(run_id)
    # Always clean up the broker and any Kafka topics.
    try:
        # Build or reuse the fake broker for fake mode.
        if broker_name == "fake":
            # Create the in-memory fake broker only when none was supplied.
            if broker is None:
                # Register all three fake demo topics.
                broker = FakeBroker(list(topics.values()))
        else:
            # Create the real Kafka broker only when none was supplied.
            if broker is None:
                # Connect to the configured local Kafka broker.
                broker = KafkaBroker(bootstrap_servers)
            # Mark Kafka topic cleanup ownership before creating topics.
            topics_created = True
            # Create the three unique one-partition demo topics.
            create_topics(bootstrap_servers, list(topics.values()))
        # Build unique consumer groups for this demo run.
        event_group = f"k6-demo-events-{run_id}"
        # Build a unique score reader group for flagged output.
        score_read_group = f"k6-demo-scores-{run_id}"
        # Build the K2 scorer with the real frozen Model B scoring callback.
        scorer = StreamingScorer(
            broker,
            topics["events"],
            "B",
            adapter.score_row,
            adapter.threshold,
            group=event_group,
            score_topic=topics["scores"],
            late_topic=topics["late_events"],
        )
        # Start the demo elapsed timer before producing events.
        started = time.perf_counter()
        # Publish the bounded Model B event prefix and print progress lines.
        _produce_events(
            broker,
            topics["events"],
            spec,
            event_limit,
            stream,
        )
        # Process every produced event through the streaming scorer.
        stats = scorer.run()
        # Read every score record published by this demo run.
        score_records = read_topic_records(
            broker,
            topics["scores"],
            group=score_read_group,
        )
        # Count flagged scores while printing each flagged score line.
        flag_count = 0
        # Walk score records in topic order.
        for record in score_records:
            # Read the score payload for flag and sequence checks.
            payload = record["value"]
            # Print only scores whose frozen threshold decision is flagged.
            if payload["flag"]:
                # Count this flagged score for the final summary.
                flag_count += 1
                # Print the flagged score payload on its own labeled line.
                print(
                    "FLAGGED_SCORE_JSON: " + json.dumps(payload, sort_keys=True),
                    file=stream,
                    flush=True,
                )
        # Stop the elapsed timer after scoring and flagged output.
        elapsed_seconds = time.perf_counter() - started
        # Build the operational final summary with only required keys.
        summary = {
            "events": int(stats["consumed"]),
            "scores": int(stats["scores"]),
            "flags": int(flag_count),
            "late": int(stats["late"]),
            "skipped": int(stats["skips"]),
            "elapsed_seconds": float(elapsed_seconds),
        }
        # Reject any accidental forbidden fraud-metric key.
        assert_no_fraud_metrics(summary)
        # Print the final summary on its own labeled line.
        print(
            "SUMMARY_JSON: " + json.dumps(summary, sort_keys=True),
            file=stream,
            flush=True,
        )
        # Return the summary dictionary to tests and CLI callers.
        return summary
    # Always release the broker and delete unique Kafka demo topics.
    finally:
        # Close a Kafka broker created by this function.
        if broker is not None and owns_broker and hasattr(broker, "close"):
            # Release producer and consumer resources.
            broker.close()
        # Delete Kafka demo topics after the run or on failure.
        if broker_name == "kafka" and topics_created:
            # Delete every unique demo topic best-effort.
            try:
                # Remove the three demo topics from the local broker.
                delete_topics(bootstrap_servers, list(topics.values()))
            # Ignore deletion errors after an earlier failure.
            except Exception:
                # Keep the original result or exception.
                pass


# Parse positive event arguments with an argparse-friendly integer parser.
def _positive_event_count(text):
    # Convert the CLI text to an integer with a clear parser error on failure.
    try:
        # Parse the supplied text as a base-ten integer.
        value = int(text)
    # Catch non-integer CLI input.
    except ValueError as error:
        # Raise an argparse error for invalid integer input.
        raise argparse.ArgumentTypeError(str(error))
    # Reject zero and negative event counts.
    if value < 1:
        # Raise an argparse error naming the positive requirement.
        raise argparse.ArgumentTypeError("--events must be at least 1")
    # Return the validated positive integer.
    return value


# Parse CLI arguments and run the demo.
def main(argv=None):
    # Create the K6 demo argument parser.
    parser = argparse.ArgumentParser(description="Run the K6 streaming demo")
    # Add the bounded event count option with the default 2,000.
    parser.add_argument(
        "--events",
        type=_positive_event_count,
        default=DEFAULT_EVENTS,
    )
    # Add the broker mode option with the fake default.
    parser.add_argument(
        "--broker",
        choices=("fake", "kafka"),
        default="fake",
    )
    # Parse the provided or process CLI arguments.
    args = parser.parse_args(argv)
    # Run the demo with the parsed options.
    run_demo(event_limit=args.events, broker_name=args.broker)
    # Return zero after a successful demo.
    return 0


# Only execute the CLI when this file is run as a script, not when imported by tests.
if __name__ == "__main__":
    # Run the K6 demo and exit with its status.
    raise SystemExit(main())
