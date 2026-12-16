# Purpose: Measure K5 synchronous real-Kafka stage latency and Model B restart rebuild cost.
# Inputs: Frozen Model B artifacts, the synthetic_ato raw stream, local Kafka topics, and process memory counters.
# Outputs: Stage percentiles, stage shares, rebuild/suppression counts, memory deltas, and JSON result lines.
# How to run: .venv\Scripts\python.exe -m src.streaming.step03_measure_latency
# Used by: the K5 latency/restart gate and docs/kafka-latency-results.md.

# Use argparse for optional operational tuning without changing the measured design.
import argparse

# Use Counter to detect duplicate score sequences.
from collections import Counter

# Use ctypes for the Windows process working-set counter.
import ctypes

# Use the C Windows types required by the process memory struct.
from ctypes import wintypes

# Use UTC timestamps for the score payload.
from datetime import datetime, timezone

# Use gc to settle Python allocations before memory readings.
import gc

# Use islice to take the first 5,000 Model B events.
import itertools

# Serialize operational results for the final output.
import json

# Validate finite latency and memory measurements.
import math

# Use os.name to select the process memory implementation.
import os

# Measure elapsed times for stages and the rebuild.
import time

# Name unique K5 topics, groups, and read groups.
import uuid

# Import the public engine for the measured engine stage.
from src.feature_engineering.step01_state_engine import StateEngine

# Import the K2 CSV reader for the bounded Model B raw stream.
from src.streaming.csv_events import iter_csv_events

# Import the six-field validator so no label or balance field is published.
from src.streaming.event_contract import validate_event

# Import the K4a synchronous broker for the measured design.
from src.streaming.kafka_broker import KafkaBroker

# Import K4b topic lifecycle, score scan, and last-marker helpers.
from src.streaming.kafka_integration import (
    create_topics,
    delete_topics,
    read_last_scored_sequence,
    read_topic_records,
)

# Import the direct frozen-model loader without label-joining loaders.
from src.streaming.model_adapter import load_frozen_model

# Import the K2 scorer for the restart rebuild path.
from src.streaming.scorer import StreamingScorer

# Import K3's fixed Model B specification.
from src.streaming.step01_verify_equivalence import MODEL_SPECS

# Connect to the local single-node KRaft broker.
BOOTSTRAP_SERVERS = "localhost:9092"

# Measure the first 5,000 Model B raw events for per-event stage latency.
LATENCY_EVENTS = 5000

# Require the documented Model B step 1-200 event count for the restart replay.
MODEL_B_EXPECTED_EVENTS = 88701

# Cover Model B steps 1 through 200 for the rebuild.
MODEL_B_MAX_STEP = 200

# Use the same six-field score schema as the K1/K2 scorer.
SCORE_FIELDS = frozenset(
    {
        "event_sequence",
        "model",
        "score",
        "flag",
        "event_timestamp",
        "scored_at",
    }
)

# Name every measured stage in one stable order.
STAGE_NAMES = (
    "produce_ack",
    "poll",
    "engine.process_event",
    "model_score",
    "score_publish",
    "offset_commit",
)

# Include the end-to-end stage separately from the additive stages.
END_TO_END_STAGE = "end_to_end"

# Guard reports against any fraud metric or model-quality key.
FRAUD_METRIC_KEYS = frozenset({"precision", "recall", "auc", "accuracy", "f1"})

# Print a restart progress line after this many replay events.
REBUILD_PROGRESS_EVERY = 10000


# Use a clear assertion error for K5 measurement or duplicate-score failures.
class LatencyMismatch(AssertionError):
    # Keep normal assertion behavior with a K5-specific name.
    pass


# Return the requested percentiles and maximum for non-empty numeric samples.
def summarize_latencies(samples):
    # Materialize samples so one generator can be summarized repeatedly.
    values = [float(value) for value in samples]
    # Reject an empty sample list before computing any percentile.
    if not values:
        # Raise a clear value error for an undefined summary.
        raise ValueError("latency samples must not be empty")
    # Reject invalid numeric samples instead of hiding them in percentiles.
    for value in values:
        # Require a finite non-negative duration in seconds.
        if not math.isfinite(value) or value < 0:
            # Raise a clear value error naming the invalid sample.
            raise ValueError(f"latency samples must be finite and non-negative: {value}")
    # Sort samples once for deterministic percentile interpolation.
    ordered = sorted(values)
    # Define linear interpolation on the sorted sample positions.
    def percentile(fraction):
        # Return the only sample when the list has one value.
        if len(ordered) == 1:
            # Return the single observed value.
            return float(ordered[0])
        # Compute the fractional zero-based index.
        position = (len(ordered) - 1) * float(fraction)
        # Find the lower sample index.
        lower = int(math.floor(position))
        # Find the upper sample index.
        upper = int(math.ceil(position))
        # Return the exact lower sample when no interpolation is needed.
        if lower == upper:
            # Return the lower value.
            return float(ordered[lower])
        # Read the fractional distance between the two sample positions.
        weight = position - lower
        # Interpolate linearly between the lower and upper values.
        return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)
    # Return the fixed percentile contract used by the report.
    return {
        "count": len(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": float(ordered[-1]),
    }


# Keep an alias for callers that describe the helper as a percentile summary.
percentile_summary = summarize_latencies


# Accumulate named stage durations per event and sum repeated stages.
class StageTimer:
    # Start with no recorded event-stage durations.
    def __init__(self):
        # Store one stage-to-seconds mapping per event sequence.
        self._event_stages = {}

    # Add one stage duration to one event.
    def record(self, event_sequence, stage, elapsed_seconds):
        # Normalize the event sequence to a plain integer key.
        sequence = int(event_sequence)
        # Normalize the stage name to a non-empty string.
        stage_name = str(stage).strip()
        # Normalize the duration to a float.
        duration = float(elapsed_seconds)
        # Reject an empty stage name.
        if not stage_name:
            # Raise a clear value error for an unnamed stage.
            raise ValueError("stage name must not be empty")
        # Reject non-finite or negative durations.
        if not math.isfinite(duration) or duration < 0:
            # Raise a clear value error naming the invalid duration.
            raise ValueError(
                f"stage duration must be finite and non-negative: {duration}"
            )
        # Build the per-event stage mapping when this is the first stage.
        stages = self._event_stages.setdefault(sequence, {})
        # Sum repeated stage records for the same event.
        stages[stage_name] = stages.get(stage_name, 0.0) + duration

    # Return a copy of the stage durations for every event.
    def event_stage_totals(self):
        # Copy each inner mapping so callers cannot mutate timer state.
        return {
            sequence: dict(stages)
            for sequence, stages in self._event_stages.items()
        }

    # Return the summed stage durations per event.
    def event_totals(self):
        # Sum every recorded stage for each event.
        return {
            sequence: float(sum(stages.values()))
            for sequence, stages in self._event_stages.items()
        }

    # Return the summed duration for every stage across events.
    def stage_totals(self):
        # Build the stage total mapping.
        totals = {}
        # Walk every event's stage mapping.
        for stages in self._event_stages.values():
            # Walk every named stage duration.
            for stage_name, duration in stages.items():
                # Sum each named stage across all events.
                totals[stage_name] = totals.get(stage_name, 0.0) + float(duration)
        # Return the stage totals.
        return totals


# Reject a report with any fraud metric or model-quality key at any depth.
def assert_no_fraud_metrics(report):
    # Walk dictionaries and nested containers from the report root.
    def walk(value, path):
        # Check dictionary keys at this level.
        if isinstance(value, dict):
            # Walk every key and its nested value.
            for key, child in value.items():
                # Normalize the key for case-insensitive matching.
                normalized = str(key).strip().lower()
                # Reject a forbidden fraud metric key.
                if normalized in FRAUD_METRIC_KEYS:
                    # Report the offending key path.
                    raise ValueError(
                        f"fraud metric key is forbidden: {path + (str(key),)}"
                    )
                # Continue scanning the child value.
                walk(child, path + (str(key),))
        # Check every item in a list or tuple.
        elif isinstance(value, (list, tuple)):
            # Walk list items with their index in the path.
            for index, child in enumerate(value):
                # Continue scanning the child value.
                walk(child, path + (str(index),))
    # Start the recursive scan at the report root.
    walk(report, ())


# Keep an alias for callers that describe the guard as a key check.
assert_no_fraud_metric_keys = assert_no_fraud_metrics


# Define the Windows process memory counters structure.
class _ProcessMemoryCounters(ctypes.Structure):
    # Match the Windows PROCESS_MEMORY_COUNTERS field order and sizes.
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


# Return the current process working-set bytes on Windows.
def _windows_process_memory_bytes():
    # Load psapi for GetProcessMemoryInfo.
    psapi = ctypes.WinDLL("psapi")
    # Load kernel32 for GetCurrentProcess.
    kernel32 = ctypes.WinDLL("kernel32")
    # Declare the current-process handle return type.
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    # Declare the memory-info argument types.
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    # Declare the memory-info return type.
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    # Build one empty counters structure.
    counters = _ProcessMemoryCounters()
    # Set the structure size required by Windows.
    counters.cb = ctypes.sizeof(counters)
    # Read the current process working set.
    success = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    # Reject a failed Windows API call.
    if not success:
        # Raise a clear error for the failed memory read.
        raise OSError("GetProcessMemoryInfo failed")
    # Return the observed working-set bytes.
    return int(counters.WorkingSetSize)


# Return a cross-platform best-effort process memory reading.
def process_memory_bytes():
    # Use the Windows API on Windows.
    if os.name == "nt":
        # Return the Windows working-set value.
        return _windows_process_memory_bytes()
    # Try the Unix resource API outside Windows.
    try:
        # Import resource only when it is available.
        import resource
        # Return the Unix maximum resident set size in bytes when available.
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Keep the script usable when no process memory API is available.
    except Exception:
        # Return zero when the platform cannot report process memory.
        return 0


# Build unique one-partition K5 topic names for one run.
def _topic_names(run_id):
    # Return the three unique topic names with the required k5 token.
    return {
        "events": f"ato-events-{run_id}",
        "scores": f"scores-{run_id}",
        "late_events": f"late-events-{run_id}",
    }


# Yield Model B raw events from step 1 through step 200 in file order.
def _iter_model_b_events(spec):
    # Walk the synthetic_ato raw stream in file order.
    for event in iter_csv_events(spec["raw_path"], spec["dataset"]):
        # Stop at the first event beyond step 200.
        if int(event["step"]) > MODEL_B_MAX_STEP:
            # Leave because steps are non-decreasing.
            break
        # Yield one six-field Model B event.
        yield event


# Validate one score payload against the exact K1 score schema.
def _validate_score_payload(value):
    # Require a dictionary payload.
    if not isinstance(value, dict):
        # Raise a clear error for a non-dictionary score value.
        raise LatencyMismatch(f"score payload is not a dictionary: {type(value).__name__}")
    # Read the payload key set once.
    keys = set(value.keys())
    # Require the exact six score fields.
    if keys != SCORE_FIELDS:
        # Raise a clear error with missing and extra fields.
        raise LatencyMismatch(
            "score payload schema mismatch: "
            f"missing={sorted(SCORE_FIELDS - keys)} extra={sorted(keys - SCORE_FIELDS)}"
        )
    # Require the expected model name.
    if value["model"] != "B":
        # Raise a clear error naming the unexpected model.
        raise LatencyMismatch(f"score payload model mismatch: {value['model']!r}")


# Poll one score record and require the expected event sequence.
def _poll_visible_score(broker, scores_topic, read_group, expected_sequence, deadline_seconds=30):
    # Set a bounded visibility deadline so a missing score cannot hang forever.
    deadline = time.perf_counter() + float(deadline_seconds)
    # Poll until one score record is returned or the deadline expires.
    while True:
        # Poll one score record for the dedicated reader group.
        records = broker.poll(scores_topic, read_group, max_messages=1)
        # Return immediately when a record is visible.
        if records:
            # Keep the first returned score record.
            record = records[0]
            # Validate the exact score payload schema.
            _validate_score_payload(record["value"])
            # Read the observed score sequence.
            observed_sequence = int(record["value"]["event_sequence"])
            # Require the observed score to match the current event.
            if observed_sequence != int(expected_sequence):
                # Raise a clear error for an out-of-order or stale score.
                raise LatencyMismatch(
                    "visible score sequence mismatch: "
                    f"observed={observed_sequence} expected={expected_sequence}"
                )
            # Return the visible score record.
            return record
        # Stop when the visibility deadline has passed without a score.
        if time.perf_counter() >= deadline:
            # Raise a clear error for an invisible score.
            raise LatencyMismatch(
                f"score was not visible for event_sequence={expected_sequence}"
            )


# Build the score payload with the same fields and flag rule as the K2 scorer.
def _score_payload(event_sequence, score_value, threshold, event_timestamp):
    # Return the exact six-field score record shape.
    return {
        "event_sequence": int(event_sequence),
        "model": "B",
        "score": float(score_value),
        "flag": bool(float(score_value) >= float(threshold)),
        "event_timestamp": event_timestamp,
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }


# Summarize the recorded stage samples and their shares of end-to-end time.
def _summarize_stage_timer(timer):
    # Read one copy of every event's stage durations.
    per_event = timer.event_stage_totals()
    # Require at least one measured event.
    if not per_event:
        # Raise a clear error for an empty measurement.
        raise LatencyMismatch("no per-event latency samples were recorded")
    # Build one sample list per additive stage.
    samples = {stage_name: [] for stage_name in STAGE_NAMES}
    # Build one end-to-end sample list.
    end_to_end_samples = []
    # Walk every event in sequence order.
    for sequence in sorted(per_event):
        # Read this event's stage mapping.
        stages = per_event[sequence]
        # Require every additive stage to be present once.
        for stage_name in STAGE_NAMES:
            # Reject a missing stage instead of silently treating it as zero.
            if stage_name not in stages:
                # Raise a clear error naming the missing stage and event.
                raise LatencyMismatch(
                    f"missing stage {stage_name!r} for event_sequence={sequence}"
                )
            # Append this event's stage sample.
            samples[stage_name].append(stages[stage_name])
        # Require the end-to-end stage for this event.
        if END_TO_END_STAGE not in stages:
            # Raise a clear error naming the missing end-to-end sample.
            raise LatencyMismatch(
                f"missing {END_TO_END_STAGE} for event_sequence={sequence}"
            )
        # Append the end-to-end sample.
        end_to_end_samples.append(stages[END_TO_END_STAGE])
    # Summarize the end-to-end latency distribution.
    end_to_end_summary = summarize_latencies(end_to_end_samples)
    # Sum all end-to-end samples for stage-share denominators.
    end_to_end_total = float(sum(end_to_end_samples))
    # Build summaries and shares for every additive stage.
    stage_summaries = {}
    # Build the stage share mapping.
    stage_shares = {}
    # Build the stage duration sum mapping.
    stage_sums = {}
    # Walk every additive stage name in stable order.
    for stage_name in STAGE_NAMES:
        # Summarize one stage's per-event samples.
        stage_summaries[stage_name] = summarize_latencies(samples[stage_name])
        # Sum this stage's durations across events.
        stage_total = float(sum(samples[stage_name]))
        # Store the stage's total duration.
        stage_sums[stage_name] = stage_total
        # Compute the stage's share of total end-to-end time with a zero guard.
        stage_shares[stage_name] = (
            stage_total / end_to_end_total if end_to_end_total > 0 else 0.0
        )
    # Return the complete report section for the measured events.
    return {
        "events": len(per_event),
        "stages": stage_summaries,
        "stage_sum_seconds": stage_sums,
        "share_of_end_to_end": stage_shares,
        "end_to_end": end_to_end_summary,
        "end_to_end_sum_seconds": end_to_end_total,
    }


# Measure the first 5,000 events through the synchronous K4a broker design.
def _measure_first_events(broker, adapter, events, topics, run_id):
    # Create one fresh public engine for the measured event sequence.
    engine = StateEngine()
    # Create the stage timer for these per-event samples.
    timer = StageTimer()
    # Build a unique event consumer group.
    event_group = f"k5-latency-events-{run_id}"
    # Build a unique score reader group for visibility timing.
    score_read_group = f"k5-latency-scores-{run_id}"
    # Track the measured event sequences in order.
    measured_sequences = []
    # Walk the first 5,000 events in raw order.
    for event in events:
        # Validate the six-field event before publishing it.
        validate_event(event)
        # Read the event sequence used by timing and score checks.
        sequence = int(event["event_sequence"])
        # Start the end-to-end timer before the event send.
        end_to_end_start = time.perf_counter()
        # Time the synchronous event publish and broker acknowledgement.
        produce_start = time.perf_counter()
        # Publish the six-field event with its nameOrig key on partition zero.
        broker.send(topics["events"], event["nameOrig"], event)
        # Stop the event-publish stage timer.
        produce_end = time.perf_counter()
        # Record the produce-ack stage duration.
        timer.record(sequence, "produce_ack", produce_end - produce_start)
        # Time the synchronous event poll.
        poll_start = time.perf_counter()
        # Poll exactly one event record for this run.
        records = broker.poll(topics["events"], event_group, max_messages=1)
        # Stop the poll stage timer.
        poll_end = time.perf_counter()
        # Require the just-published event to be available.
        if not records:
            # Raise a clear error for an empty event poll.
            raise LatencyMismatch(f"event was not visible for event_sequence={sequence}")
        # Keep the one polled record.
        record = records[0]
        # Record the poll stage duration.
        timer.record(sequence, "poll", poll_end - poll_start)
        # Time the public engine state advance and feature computation.
        engine_start = time.perf_counter()
        # Process the consumed event through the public engine path.
        features = engine.process_event(record["value"])
        # Stop the engine stage timer.
        engine_end = time.perf_counter()
        # Record the engine stage duration.
        timer.record(sequence, "engine.process_event", engine_end - engine_start)
        # Time the real frozen Model B row score.
        score_start = time.perf_counter()
        # Score the features with the real frozen Model B adapter.
        score_value = adapter.score_row(features)
        # Stop the model score stage timer.
        score_end = time.perf_counter()
        # Record the model score stage duration.
        timer.record(sequence, "model_score", score_end - score_start)
        # Build the exact six-field score payload.
        payload = _score_payload(
            sequence,
            score_value,
            adapter.threshold,
            record.get("timestamp_ns"),
        )
        # Validate the generated score payload before publishing.
        _validate_score_payload(payload)
        # Time the synchronous score publish and acknowledgement.
        publish_start = time.perf_counter()
        # Publish the score with the model key on partition zero.
        broker.send(topics["scores"], "B", payload)
        # Stop the score publish stage timer.
        publish_end = time.perf_counter()
        # Record the score publish stage duration.
        timer.record(sequence, "score_publish", publish_end - publish_start)
        # Time the synchronous input offset commit.
        commit_start = time.perf_counter()
        # Commit the input offset only after the score publish is acknowledged.
        broker.commit(topics["events"], event_group, record["offset"])
        # Stop the offset commit stage timer.
        commit_end = time.perf_counter()
        # Record the offset commit stage duration.
        timer.record(sequence, "offset_commit", commit_end - commit_start)
        # Poll the independent score reader until this score is visible.
        _poll_visible_score(
            broker,
            topics["scores"],
            score_read_group,
            sequence,
        )
        # Stop the end-to-end send-to-score-visible timer.
        end_to_end_end = time.perf_counter()
        # Record the end-to-end visible latency.
        timer.record(sequence, END_TO_END_STAGE, end_to_end_end - end_to_end_start)
        # Remember this measured event sequence.
        measured_sequences.append(sequence)
    # Require exactly the requested number of measured events.
    if len(measured_sequences) != LATENCY_EVENTS:
        # Raise a clear error with the observed count.
        raise LatencyMismatch(
            f"measured event count mismatch: observed={len(measured_sequences)} "
            f"expected={LATENCY_EVENTS}"
        )
    # Return the stage report and measured sequences.
    return {
        "stage_timings": _summarize_stage_timer(timer),
        "event_sequences": measured_sequences,
    }


# Validate all score records after the restart rebuild has no duplicates or missing keys.
def _validate_final_scores(broker, scores_topic, expected_sequences):
    # Read every score record from the beginning with a unique read group.
    records = read_topic_records(
        broker,
        scores_topic,
        group=f"k5-final-read-{uuid.uuid4().hex}",
    )
    # Build the expected sequence set once.
    expected_set = {int(sequence) for sequence in expected_sequences}
    # Require the expected sequence set to match its unique event count.
    if len(expected_set) != len(expected_sequences):
        # Raise a clear error for duplicate expected sequences.
        raise LatencyMismatch("expected event sequences are not unique")
    # Extract observed score sequences and validate every payload.
    observed_sequences = []
    # Walk every score record in topic order.
    for record in records:
        # Validate the exact score payload schema.
        _validate_score_payload(record["value"])
        # Append the observed event sequence.
        observed_sequences.append(int(record["value"]["event_sequence"]))
    # Count observed occurrences to detect duplicate scores.
    counts = Counter(observed_sequences)
    # Collect duplicate sequences with more than one score.
    duplicate_sequences = [
        sequence for sequence, count in counts.items() if count > 1
    ]
    # Stop on any duplicate score.
    if duplicate_sequences:
        # Raise a clear error with the first duplicate sequences.
        raise LatencyMismatch(
            f"duplicate score sequences: {sorted(duplicate_sequences)[:10]}"
        )
    # Find observed sequences that were not expected.
    unexpected_sequences = sorted(set(observed_sequences) - expected_set)
    # Stop on any unexpected score sequence.
    if unexpected_sequences:
        # Raise a clear error with the first unexpected sequences.
        raise LatencyMismatch(
            f"unexpected score sequences: {unexpected_sequences[:10]}"
        )
    # Find expected sequences that did not receive a score.
    missing_sequences = sorted(expected_set - set(observed_sequences))
    # Stop on any missing score sequence.
    if missing_sequences:
        # Raise a clear error with the first missing sequences.
        raise LatencyMismatch(
            f"missing score sequences: {missing_sequences[:10]}"
        )
    # Require the exact expected score count.
    if len(observed_sequences) != len(expected_sequences):
        # Raise a clear error with both counts.
        raise LatencyMismatch(
            "score count mismatch: "
            f"observed={len(observed_sequences)} expected={len(expected_sequences)}"
        )
    # Return the validated score count and sequences.
    return {
        "score_count": len(observed_sequences),
        "last_scored_sequence": max(observed_sequences, default=-1),
    }


# Run the K5 latency, restart, memory, and cleanup checks.
def _run_k5(args):
    # Find the Model B specification from the fixed K3 order.
    spec = next(item for item in MODEL_SPECS if item["name"] == "B")
    # Load the frozen Model B adapter without label-joining loaders.
    adapter = load_frozen_model(spec["name"], spec["artifact_dir"])
    # Build a unique run token containing the required k5 marker.
    run_id = f"k5-{uuid.uuid4().hex[:8]}"
    # Build the three unique topic names.
    topics = _topic_names(run_id)
    # Create one synchronous K4a broker for production, polling, and commits.
    broker = KafkaBroker(BOOTSTRAP_SERVERS)
    # Track topic ownership for cleanup.
    topics_created = False
    # Always close the broker and delete k5 topics.
    try:
        # Mark cleanup ownership before creation so partial failures clean up.
        topics_created = True
        # Create the one-partition topics and wait for metadata.
        create_topics(BOOTSTRAP_SERVERS, list(topics.values()))
        # Build the bounded Model B event stream.
        event_stream = _iter_model_b_events(spec)
        # Take the first 5,000 raw events for the latency measurement.
        first_events = list(itertools.islice(event_stream, LATENCY_EVENTS))
        # Require the full measurement sample to exist.
        if len(first_events) != LATENCY_EVENTS:
            # Raise a clear error with the observed sample count.
            raise LatencyMismatch(
                f"latency sample mismatch: observed={len(first_events)} "
                f"expected={LATENCY_EVENTS}"
            )
        # Measure the synchronous stages and score visibility for the sample.
        latency_result = _measure_first_events(
            broker,
            adapter,
            first_events,
            topics,
            run_id,
        )
        # Read the last-scored marker from the real scores topic.
        last_scored_marker = read_last_scored_sequence(
            broker,
            topics["scores"],
            group=f"k5-marker-{run_id}",
            model_name="B",
        )
        # Track all expected event sequences for duplicate and missing checks.
        expected_sequences = [
            int(event["event_sequence"]) for event in first_events
        ]
        # Produce the remaining Model B events with the same synchronous broker.
        for event in event_stream:
            # Validate the six-field event before publishing it.
            validate_event(event)
            # Publish the six-field event with its nameOrigin key on partition zero.
            broker.send(topics["events"], event["nameOrig"], event)
            # Remember the produced event sequence.
            expected_sequences.append(int(event["event_sequence"]))
            # Print a production progress line at the configured interval.
            if len(expected_sequences) % REBUILD_PROGRESS_EVERY == 0:
                # Report the produced event count.
                print(
                    f"[K5] produced_events={len(expected_sequences):,}",
                    flush=True,
                )
        # Require the documented Model B event count.
        if len(expected_sequences) != MODEL_B_EXPECTED_EVENTS:
            # Raise a clear error with the observed and expected counts.
            raise LatencyMismatch(
                f"Model B event count mismatch: observed={len(expected_sequences)} "
                f"expected={MODEL_B_EXPECTED_EVENTS}"
            )
        # Require the last marker to equal the last measured score sample.
        if last_scored_marker != latency_result["event_sequences"][-1]:
            # Raise a clear error with both marker values.
            raise LatencyMismatch(
                "last-scored marker mismatch: "
                f"observed={last_scored_marker} "
                f"expected={latency_result['event_sequences'][-1]}"
            )
        # Settle temporary allocations before the rebuild memory reading.
        gc.collect()
        # Record process memory before the restart rebuild.
        memory_before = process_memory_bytes()
        # Start the restart rebuild timer.
        rebuild_start = time.perf_counter()
        # Create a fresh scorer with a fresh engine and the topic marker.
        scorer = StreamingScorer(
            broker,
            topics["events"],
            "B",
            adapter.score_row,
            adapter.threshold,
            group=f"k5-rebuild-{run_id}",
            score_topic=topics["scores"],
            late_topic=topics["late_events"],
            last_scored_sequence=last_scored_marker,
        )
        # Replay every Model B event through the fresh scorer.
        stats = scorer.run()
        # Stop the restart rebuild timer.
        rebuild_elapsed = time.perf_counter() - rebuild_start
        # Record process memory after the restart rebuild.
        memory_after = process_memory_bytes()
        # Compute the number of events suppressed by the score marker.
        suppressed_scores = sum(
            1 for sequence in expected_sequences if sequence <= last_scored_marker
        )
        # Require every event to be consumed by the rebuild.
        if stats["consumed"] != MODEL_B_EXPECTED_EVENTS:
            # Raise a clear error with both consumed counts.
            raise LatencyMismatch(
                "rebuild consumed count mismatch: "
                f"observed={stats['consumed']} expected={MODEL_B_EXPECTED_EVENTS}"
            )
        # Require no skips or late events in this ordered restart replay.
        if stats["skips"] != 0 or stats["late"] != 0:
            # Raise a clear error with both counters.
            raise LatencyMismatch(
                f"rebuild skip/late mismatch: skips={stats['skips']} late={stats['late']}"
            )
        # Require the new score count to equal all non-suppressed events.
        expected_new_scores = MODEL_B_EXPECTED_EVENTS - suppressed_scores
        # Compare the observed new score count with the expected count.
        if stats["scores"] != expected_new_scores:
            # Raise a clear error with both score counts.
            raise LatencyMismatch(
                "rebuild score count mismatch: "
                f"observed={stats['scores']} expected={expected_new_scores}"
            )
        # Validate the complete scores topic has no duplicates or missing sequences.
        final_scores = _validate_final_scores(
            broker,
            topics["scores"],
            expected_sequences,
        )
        # Compute the memory delta and absolute memory readings in bytes.
        memory_delta = memory_after - memory_before
        # Build the operational restart report.
        restart_report = {
            "events_replayed": MODEL_B_EXPECTED_EVENTS,
            "last_scored_marker": last_scored_marker,
            "suppressed_scores": suppressed_scores,
            "published_scores_during_rebuild": stats["scores"],
            "rebuild_seconds": rebuild_elapsed,
            "memory_before_bytes": memory_before,
            "memory_after_bytes": memory_after,
            "memory_delta_bytes": memory_delta,
            "final_score_count": final_scores["score_count"],
            "final_last_scored_sequence": final_scores["last_scored_sequence"],
        }
        # Build the complete report without any fraud metric keys.
        report = {
            "run_id": run_id,
            "topics": dict(topics),
            "latency": latency_result["stage_timings"],
            "restart": restart_report,
        }
        # Reject any accidental fraud metric key before returning the report.
        assert_no_fraud_metrics(report)
        # Print the report as one machine-readable line.
        print("K5_RESULT_JSON: " + json.dumps(report, sort_keys=True), flush=True)
        # Return the report to main.
        return report
    # Always clean up topics and the broker.
    finally:
        # Close the synchronous broker and its consumers.
        broker.close()
        # Delete every k5 topic when creation was attempted.
        if topics_created:
            # Best-effort cleanup deletes all run topics.
            try:
                # Delete the three unique k5 topics.
                delete_topics(BOOTSTRAP_SERVERS, list(topics.values()))
            # Ignore secondary cleanup errors after the original failure.
            except Exception:
                # Ignore cleanup errors.
                pass


# Parse CLI arguments and run the K5 measurement.
def main(argv=None):
    # Allow the optional bootstrap address to update the module default.
    global BOOTSTRAP_SERVERS
    # Create the CLI parser for the K5 script.
    parser = argparse.ArgumentParser(description="Measure K5 real-Kafka latency and restart")
    # Let callers tune the optional bootstrap address for the local broker.
    parser.add_argument("--bootstrap-servers", default=BOOTSTRAP_SERVERS)
    # Parse the provided or process CLI arguments.
    args = parser.parse_args(argv)
    # Store the selected bootstrap address for the run.
    BOOTSTRAP_SERVERS = args.bootstrap_servers
    # Run the K5 measurement and return success.
    _run_k5(args)
    # Return zero after successful measurement and cleanup.
    return 0


# Only execute the CLI when this file is run as a script, not when imported by tests.
if __name__ == "__main__":
    # Run the K5 measurement and exit with its status.
    raise SystemExit(main())
