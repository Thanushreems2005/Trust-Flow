# Purpose: Verify K4c real-Kafka score equivalence against frozen batch-scored feature tables.
# Inputs: Frozen model artifacts, frozen feature tables, raw event CSVs, and local Kafka topics.
# Outputs: Strict score-row comparison summaries, progress lines, topic cleanup, and JSON result summaries.
# How to run: .venv\Scripts\python.exe -m src.streaming.step02_verify_kafka_equivalence
# Used by: the K4c real-broker transport check and docs/kafka-real-broker-results.md.

# Parse CLI options without touching any files at import time.
import argparse

# Count repeated event sequences for missing and duplicate detection.
from collections import Counter

# Bound each produced event chunk with islice.
import itertools

# Serialize result summaries for the final report.
import json

# Check finite score differences without adding a dataframe dependency here.
import math

# Measure elapsed time and produce timing summaries.
import time

# Name unique topics, consumer groups, and read groups.
import uuid

# Import the fixed Model A emitted-type tuple.
from src.feature_engineering.config import MODEL_A_EMITTED_TYPES

# Import the K2 CSV reader for raw event iteration.
from src.streaming.csv_events import iter_csv_events

# Import the K4a broker, ordered producer factory, and score topic reader dependencies.
from src.streaming.kafka_broker import KafkaBroker, create_ordered_producer

# Import K4b topic lifecycle and record-reading helpers.
from src.streaming.kafka_integration import (
    create_topics,
    delete_topics,
    read_topic_records,
)

# Import the frozen model loader without calling label-joining loaders.
from src.streaming.model_adapter import load_frozen_model

# Import the K2 scorer shell with the same public engine path as earlier rounds.
from src.streaming.scorer import StreamingScorer

# Import K3's frozen model specs, aligned reader, and batch flag rule.
from src.streaming.step01_verify_equivalence import (
    FrozenFeatureReader,
    MODEL_SPECS,
    batch_flag,
)

# Connect to the local single-node KRaft broker.
BOOTSTRAP_SERVERS = "localhost:9092"

# Fix the K4c score comparison tolerance at 1e-9.
SCORE_TOLERANCE = 1e-9

# Read frozen feature tables in bounded aligned chunks.
FEATURE_CHUNK_SIZE = 50000

# Publish and consume raw events in bounded chunks.
PRODUCE_CHUNK_SIZE = 50000

# Print progress after every 50,000 raw events.
PROGRESS_EVERY = 50000

# Stop and report if the projected total run time exceeds 60 minutes.
PROJECTION_LIMIT_SECONDS = 60 * 60

# Cover exactly Model B steps 1 through 200.
MODEL_B_MAX_STEP = 200

# Require the documented 88,701 Model B raw events for steps 1 through 200.
MODEL_B_EXPECTED_EVENTS = 88701

# Cover the first 300,000 raw PaySim events for the Model A transport check.
MODEL_A_MAX_RAW_EVENTS = 300000

# Allow the test harness to tune async score-producer batch commits.
COMMIT_BATCH_SIZE = 1000

# Bound producer flush waiting so a failed broker cannot hang forever.
PRODUCER_FLUSH_TIMEOUT_SECONDS = 60

# Require the exact six-field score topic payload schema from the K1 spec.
SCORE_TOPIC_FIELDS = frozenset(
    {
        "event_sequence",
        "model",
        "score",
        "flag",
        "event_timestamp",
        "scored_at",
    }
)

# Compare only the three score fields that define equivalence.
SCORE_ROW_FIELDS = frozenset({"event_sequence", "score", "flag"})


# Use a clear assertion error for every score-schema or equivalence failure.
class KafkaEquivalenceMismatch(AssertionError):
    # Keep normal assertion behavior while naming the K4c failure class.
    pass


# Stop the run when the measured projection exceeds the 60-minute limit.
class ProjectionStop(RuntimeError):
    # Keep normal runtime error behavior while naming the STOP condition.
    pass


# Compare ordered score rows strictly and raise on schema, sequence, score, or flag mismatches.
def compare_score_rows(expected_rows, actual_rows, tolerance=SCORE_TOLERANCE):
    # Materialize both row collections so generators are consumed once.
    expected = list(expected_rows)
    # Materialize actual rows in the same way.
    actual = list(actual_rows)
    # Collect the first schema issues for a concise STOP report.
    schema_details = []
    # Validate every row's exact three-field schema on both sides.
    for side, rows in (("expected", expected), ("actual", actual)):
        # Walk rows in input order.
        for index, row in enumerate(rows):
            # Reject non-dictionary rows before reading keys.
            if not isinstance(row, dict):
                # Record only the first ten schema issues.
                if len(schema_details) < 10:
                    # Store a readable row-type issue.
                    schema_details.append(
                        {
                            "side": side,
                            "row": index,
                            "kind": "row_type",
                            "value": type(row).__name__,
                        }
                    )
                # Continue checking the remaining rows.
                continue
            # Read the actual key set once.
            keys = set(row.keys())
            # Find fields missing from the required score schema.
            missing = sorted(SCORE_ROW_FIELDS - keys)
            # Find fields outside the required score schema.
            extra = sorted(keys - SCORE_ROW_FIELDS)
            # Reject any missing or extra field instead of ignoring it.
            if missing or extra:
                # Record only the first ten schema issues.
                if len(schema_details) < 10:
                    # Store the missing and extra field names.
                    schema_details.append(
                        {
                            "side": side,
                            "row": index,
                            "kind": "schema",
                            "missing": missing,
                            "extra": extra,
                        }
                    )
    # Stop immediately when either side violated the row schema.
    if schema_details:
        # Include the first schema issues in the failure message.
        raise KafkaEquivalenceMismatch(
            f"score row schema mismatch: {schema_details}"
        )
    # Extract expected sequences in row order.
    expected_sequences = [int(row["event_sequence"]) for row in expected]
    # Extract actual sequences in row order.
    actual_sequences = [int(row["event_sequence"]) for row in actual]
    # Count expected occurrences to detect duplicates and missing keys.
    expected_counts = Counter(expected_sequences)
    # Count actual occurrences with the same rule.
    actual_counts = Counter(actual_sequences)
    # Build the sorted union so diagnostic order is deterministic.
    all_sequences = sorted(set(expected_counts) | set(actual_counts))
    # Collect sequences that appear fewer times than expected.
    missing_sequences = [
        sequence
        for sequence in all_sequences
        if actual_counts[sequence] < expected_counts[sequence]
    ]
    # Collect sequences that appear more times than expected.
    duplicate_sequences = [
        sequence
        for sequence in all_sequences
        if expected_counts[sequence] > 0
        and actual_counts[sequence] > expected_counts[sequence]
    ]
    # Collect sequences that are entirely absent from the expected rows.
    unexpected_sequences = [
        sequence
        for sequence in all_sequences
        if expected_counts[sequence] == 0 and actual_counts[sequence] > 0
    ]
    # Collect sequence-count mismatches for the first ten STOP details.
    sequence_details = []
    # Report each missing sequence with both counts.
    for sequence in missing_sequences:
        # Keep details bounded to the first ten entries.
        if len(sequence_details) >= 10:
            # Stop adding details.
            break
        # Add one missing-sequence detail.
        sequence_details.append(
            {
                "kind": "missing_sequence",
                "event_sequence": sequence,
                "expected_count": expected_counts[sequence],
                "actual_count": actual_counts[sequence],
            }
        )
    # Report each duplicate sequence with both counts after missing details.
    for sequence in duplicate_sequences:
        # Keep details bounded to the first ten entries.
        if len(sequence_details) >= 10:
            # Stop adding details.
            break
        # Add one duplicate-sequence detail.
        sequence_details.append(
            {
                "kind": "duplicate_sequence",
                "event_sequence": sequence,
                "expected_count": expected_counts[sequence],
                "actual_count": actual_counts[sequence],
            }
        )
    # Report each unexpected sequence with both counts.
    for sequence in unexpected_sequences:
        # Keep details bounded to the first ten entries.
        if len(sequence_details) >= 10:
            # Stop adding details.
            break
        # Add one unexpected-sequence detail.
        sequence_details.append(
            {
                "kind": "unexpected_sequence",
                "event_sequence": sequence,
                "expected_count": expected_counts[sequence],
                "actual_count": actual_counts[sequence],
            }
        )
    # Stop on any missing, duplicate, or unexpected sequence.
    if missing_sequences or duplicate_sequences or unexpected_sequences:
        # Include counts and the first ten details in the failure message.
        raise KafkaEquivalenceMismatch(
            "score sequence mismatch: "
            f"missing={len(missing_sequences)} "
            f"duplicate={len(duplicate_sequences)} "
            f"unexpected={len(unexpected_sequences)} "
            f"details={sequence_details}"
        )
    # Check exact sequence order even when the multisets match.
    order_details = []
    # Walk aligned sequences and collect the first ten order differences.
    for index, (expected_sequence, actual_sequence) in enumerate(
        zip(expected_sequences, actual_sequences)
    ):
        # Compare one aligned position.
        if expected_sequence != actual_sequence:
            # Keep details bounded to the first ten entries.
            if len(order_details) < 10:
                # Store the mismatching aligned sequence pair.
                order_details.append(
                    {
                        "row": index,
                        "expected_sequence": expected_sequence,
                        "actual_sequence": actual_sequence,
                    }
                )
    # Reject any out-of-order pair.
    if order_details:
        # Include the first ten order differences in the failure message.
        raise KafkaEquivalenceMismatch(
            f"score sequence order mismatch: {order_details}"
        )
    # Track the largest finite absolute score difference.
    max_abs_diff = 0.0
    # Count score tolerance or non-finite failures.
    score_mismatches = 0
    # Count flag decision differences.
    flag_mismatches = 0
    # Collect the first ten comparison failures for a concise STOP report.
    value_details = []
    # Compare aligned scores and flags after structure and order checks pass.
    for index, (expected_row, actual_row) in enumerate(zip(expected, actual)):
        # Normalize both scores to Python floats.
        expected_score = float(expected_row["score"])
        # Normalize the actual score in the same way.
        actual_score = float(actual_row["score"])
        # Compute a finite absolute difference or an infinity for invalid inputs.
        if math.isfinite(expected_score) and math.isfinite(actual_score):
            # Use ordinary absolute subtraction for finite scores.
            abs_diff = abs(expected_score - actual_score)
        # Treat any non-finite score as an automatic mismatch.
        else:
            # Use infinity so the tolerance check cannot pass.
            abs_diff = math.inf
        # Update the largest finite difference only.
        if math.isfinite(abs_diff) and abs_diff > max_abs_diff:
            # Keep the new largest difference.
            max_abs_diff = abs_diff
        # Reject differences above tolerance and any non-finite difference.
        if not math.isfinite(abs_diff) or abs_diff > float(tolerance):
            # Count the score mismatch.
            score_mismatches += 1
            # Record the first ten score mismatch details.
            if len(value_details) < 10:
                # Store the expected, actual, and absolute differences.
                value_details.append(
                    {
                        "kind": "score",
                        "row": index,
                        "event_sequence": expected_sequences[index],
                        "expected_score": expected_score,
                        "actual_score": actual_score,
                        "abs_diff": abs_diff,
                    }
                )
        # Compare flags as Python booleans.
        expected_flag = bool(expected_row["flag"])
        # Normalize the actual flag in the same way.
        actual_flag = bool(actual_row["flag"])
        # Reject any flag flip.
        if expected_flag != actual_flag:
            # Count the flag mismatch.
            flag_mismatches += 1
            # Record the first ten flag mismatch details.
            if len(value_details) < 10:
                # Store both flags and the sequence.
                value_details.append(
                    {
                        "kind": "flag",
                        "row": index,
                        "event_sequence": expected_sequences[index],
                        "expected_flag": expected_flag,
                        "actual_flag": actual_flag,
                    }
                )
    # Stop on any score or flag mismatch without relaxing tolerance.
    if score_mismatches or flag_mismatches:
        # Include counts and the first ten mismatch details.
        raise KafkaEquivalenceMismatch(
            "score value mismatch: "
            f"score_mismatches={score_mismatches} "
            f"flag_mismatches={flag_mismatches} "
            f"tolerance={float(tolerance)} "
            f"details={value_details}"
        )
    # Return the zero-mismatch summary used by callers and the results document.
    return {
        "rows_compared": len(expected),
        "score_max_abs_diff": max_abs_diff,
        "score_mismatches": 0,
        "flag_mismatches": 0,
        "missing_sequences": 0,
        "duplicate_sequences": 0,
        "unexpected_sequences": 0,
    }


# Buffer emitted features and batch-score the matching frozen-table rows.
class ExpectedBatchScorer:
    # Store the frozen adapter and open one aligned frozen feature reader.
    def __init__(self, adapter, feature_dir, chunk_size=FEATURE_CHUNK_SIZE):
        # Keep the frozen model adapter for batch scoring.
        self.adapter = adapter
        # Keep the exact recorded feature names in a stable list.
        self.feature_names = list(adapter.feature_names)
        # Open the K3 aligned reader over the four frozen layer tables.
        self.reader = FrozenFeatureReader(
            feature_dir,
            self.feature_names,
            chunk_size,
        )
        # Store the positive comparison chunk size.
        self.chunk_size = int(chunk_size)
        # Buffer only the next chunk's emitted stream features.
        self._buffer = []
        # Store expected score rows in frozen-table order.
        self.rows = []

    # Record one emitted feature mapping and flush at the configured chunk size.
    def record(self, features):
        # Keep only the recorded feature columns to bound memory.
        self._buffer.append({name: features[name] for name in self.feature_names})
        # Flush when the buffer reaches the comparison chunk size.
        if len(self._buffer) >= self.chunk_size:
            # Score the matching frozen chunk and append expected rows.
            self.flush()

    # Batch-score the buffered frozen rows and append their expected values.
    def flush(self):
        # Do nothing when there are no buffered stream rows.
        if not self._buffer:
            # Return to the caller.
            return
        # Read the same number of aligned frozen feature rows.
        batch_frame = self.reader.read(len(self._buffer))
        # Score the frozen rows through the same frozen model adapter.
        batch_scores = self.adapter.score_rows(batch_frame)
        # Reject a model output length mismatch before zipping values.
        if len(batch_scores) != len(self._buffer):
            # Report both counts.
            raise KafkaEquivalenceMismatch(
                "batch score count mismatch: "
                f"rows={len(self._buffer)} scores={len(batch_scores)}"
            )
        # Extract frozen event sequences in table order.
        sequences = [int(value) for value in batch_frame["event_sequence"].tolist()]
        # Build one expected comparison row per frozen row.
        for sequence, score in zip(sequences, batch_scores):
            # Append the exact three-field comparison row with the frozen flag rule.
            self.rows.append(
                {
                    "event_sequence": sequence,
                    "score": float(score),
                    "flag": batch_flag(score, self.adapter.threshold),
                }
            )
        # Clear the buffer after a successful batch score.
        self._buffer.clear()

    # Flush the final partial chunk and reject extra frozen rows in the processed range.
    def finish(self, max_processed_sequence):
        # Score any remaining buffered frozen rows.
        self.flush()
        # Peek the next unread frozen sequence without consuming it.
        next_sequence = self.reader.peek_event_sequence()
        # Reject an unexpected frozen row inside the processed raw-event range.
        if next_sequence is not None and next_sequence <= int(max_processed_sequence):
            # Raise a clear mismatch with both sequence bounds.
            raise KafkaEquivalenceMismatch(
                "frozen feature tables contain an extra row within processed range: "
                f"event_sequence={next_sequence} "
                f"max_processed_sequence={max_processed_sequence}"
            )
        # Return expected rows in frozen-table order.
        return self.rows


# Validate raw score topic records and normalize them to strict comparison rows.
def _normalize_actual_score_rows(records, model_name):
    # Collect schema issues for the first ten invalid records.
    details = []
    # Build normalized comparison rows only after validating each record.
    normalized = []
    # Walk each score topic record in offset order.
    for index, record in enumerate(records):
        # Require a broker-record mapping with a value field.
        if not isinstance(record, dict) or "value" not in record:
            # Keep details bounded to the first ten entries.
            if len(details) < 10:
                # Record the malformed broker record index.
                details.append(
                    {
                        "row": index,
                        "kind": "record",
                        "value": type(record).__name__,
                    }
                )
            # Continue checking other records.
            continue
        # Read the decoded JSON score payload.
        value = record["value"]
        # Require the payload to be a dictionary.
        if not isinstance(value, dict):
            # Keep details bounded to the first ten entries.
            if len(details) < 10:
                # Record the malformed payload type.
                details.append(
                    {
                        "row": index,
                        "kind": "payload_type",
                        "value": type(value).__name__,
                    }
                )
            # Continue checking other records.
            continue
        # Read the actual payload fields once.
        keys = set(value.keys())
        # Find expected score topic fields that are absent.
        missing = sorted(SCORE_TOPIC_FIELDS - keys)
        # Find any extra field, including a label or audit field.
        extra = sorted(keys - SCORE_TOPIC_FIELDS)
        # Reject missing or extra fields before reading values.
        if missing or extra:
            # Keep details bounded to the first ten entries.
            if len(details) < 10:
                # Store the missing and extra field names.
                details.append(
                    {
                        "row": index,
                        "kind": "schema",
                        "missing": missing,
                        "extra": extra,
                    }
                )
            # Continue checking other records.
            continue
        # Require the score payload to name the expected model.
        if value["model"] != model_name:
            # Keep details bounded to the first ten entries.
            if len(details) < 10:
                # Store the expected and observed model names.
                details.append(
                    {
                        "row": index,
                        "kind": "model",
                        "expected_model": model_name,
                        "actual_model": value["model"],
                    }
                )
            # Continue checking other records.
            continue
        # Append the normalized three-field comparison row.
        normalized.append(
            {
                "event_sequence": int(value["event_sequence"]),
                "score": float(value["score"]),
                "flag": bool(value["flag"]),
            }
        )
    # Stop on any invalid raw score record.
    if details:
        # Report the first ten schema or model issues.
        raise KafkaEquivalenceMismatch(
            f"score topic payload mismatch: {details}"
        )
    # Return normalized rows in score topic order.
    return normalized


# Adapt KafkaBroker for the run with async score publication and batched manual commits.
class BatchedKafkaBroker(KafkaBroker):
    # Create the inherited all-acks producer and manual-commit consumers.
    def __init__(self, bootstrap_servers=BOOTSTRAP_SERVERS, batch_size=COMMIT_BATCH_SIZE):
        # Initialize the K4a broker without changing its contract defaults.
        super().__init__(bootstrap_servers=bootstrap_servers, acks="all")
        # Store the maximum number of pending offsets before one manual commit batch.
        self._batch_size = max(1, int(batch_size))
        # Buffer pending (topic, group, offset) tuples for the next commit batch.
        self._pending_commits = []
        # Record asynchronous score or late-event publication failures.
        self._send_errors = []

    # Record one asynchronous producer failure for the next flush check.
    def _record_send_error(self, error):
        # Append the error so finish can raise it before committing offsets.
        self._send_errors.append(error)

    # Publish one score or late-event record asynchronously with acks=all.
    def send(self, topic, key, value, partition=0):
        # Reject any partition other than the one supported Kafka partition.
        if partition != 0:
            # Raise a clear error instead of silently rerouting the message.
            raise ValueError("KafkaBroker only accepts partition 0")
        # Enqueue the exact JSON record with the K4a key and value codecs.
        future = self._producer.send(
            # Publish to the requested output topic.
            topic,
            # Encode the caller key as UTF-8 bytes.
            key=self._encode_key(key),
            # Encode the exact dictionary as UTF-8 JSON bytes.
            value=self._encode_value(value),
            # Force the single supported partition.
            partition=0,
        )
        # Capture any asynchronous delivery failure.
        future.add_errback(self._record_send_error)
        # Return no placeholder offset because the scorer ignores send return values.
        return None

    # Buffer commits and flush them after the producer has acknowledged all scores.
    def commit(self, topic, group, offset):
        # Add this processed input offset to the pending batch.
        self._pending_commits.append((topic, group, int(offset)))
        # Flush once the batch reaches the configured event count.
        if len(self._pending_commits) >= self._batch_size:
            # Flush score sends and commit the latest offset per input group.
            self.flush_pending()

    # Flush pending score sends before committing their latest input offsets.
    def flush_pending(self):
        # Do nothing when there are no pending offsets.
        if not self._pending_commits:
            # Check send errors even when there are no commits left.
            self._raise_send_errors()
            # Return to the caller.
            return
        # Wait for every asynchronous score send to be broker-acknowledged.
        self._producer.flush(timeout=PRODUCER_FLUSH_TIMEOUT_SECONDS)
        # Raise any captured asynchronous send failure before committing.
        self._raise_send_errors()
        # Track the highest pending offset per topic and group.
        latest_offsets = {}
        # Walk pending commits in processing order.
        for topic, group, offset in self._pending_commits:
            # Build the commit identity for this input topic and group.
            key = (topic, group)
            # Store the latest processed offset for this group and topic.
            if key not in latest_offsets or offset > latest_offsets[key]:
                # Keep the highest processed offset in this batch.
                latest_offsets[key] = offset
        # Commit the latest offset for each topic and group using K4a offset translation.
        for (topic, group), offset in latest_offsets.items():
            # Commit the next-offset value after the score has been acknowledged.
            KafkaBroker.commit(self, topic, group, offset)
        # Clear pending commits after all succeeds.
        self._pending_commits.clear()

    # Raise the first captured send error when asynchronous publication failed.
    def _raise_send_errors(self):
        # Stop only when at least one asynchronous send failed.
        if self._send_errors:
            # Raise a clear error with the first three failures.
            raise RuntimeError(
                f"Kafka score publication failed: {self._send_errors[:3]}"
            )

    # Flush the final commit batch when the scorer polls an empty input topic.
    def poll(self, topic, group, max_messages=1):
        # Read records through the K4a implementation.
        records = super().poll(topic, group, max_messages=max_messages)
        # Flush pending commits when the input topic is empty.
        if not records:
            # Commit only offsets whose score sends were acknowledged.
            self.flush_pending()
        # Return the K4a-shaped records.
        return records


# Build unique suffixed topic names for one model run.
def _model_topic_names(model_name, run_suffix):
    # Choose the event-topic prefix matching the model's dataset.
    event_prefix = "ato-events" if model_name == "B" else "paysim-events"
    # Return the three unique topic names with the required k4c suffix.
    return {
        "events": f"{event_prefix}-{run_suffix}",
        "scores": f"scores-{run_suffix}",
        "late_events": f"late-events-{run_suffix}",
    }


# Yield the bounded raw event stream for one model.
def _iter_model_events(spec):
    # Bound Model B to step 1 through step 200.
    if spec["name"] == "B":
        # Walk the synthetic_ato raw stream in file order.
        for event in iter_csv_events(spec["raw_path"], spec["dataset"]):
            # Stop at the first event beyond step 200.
            if int(event["step"]) > MODEL_B_MAX_STEP:
                # Leave because steps are non-decreasing.
                break
            # Yield one Model B event within the covered range.
            yield event
        # Return after the bounded Model B iterator is exhausted.
        return
    # Bound Model A to the first 300,000 raw events.
    for index, event in enumerate(iter_csv_events(spec["raw_path"], spec["dataset"])):
        # Stop before yielding event 300,001 and later.
        if index >= MODEL_A_MAX_RAW_EVENTS:
            # Leave because the prefix has been fully yielded.
            break
        # Yield one raw PaySim event in file order.
        yield event


# Publish one raw event chunk asynchronously and require every acknowledgement.
def _publish_event_chunk(producer, event_topic, events):
    # Collect asynchronous producer failures for this chunk.
    errors = []
    # Define one error callback that records a delivery failure.
    def record_error(error):
        # Store the first delivery error for the chunk.
        errors.append(error)
    # Enqueue every validated event in exact file order.
    for event in events:
        # Send the six-field event with the nameOrig key on partition zero.
        future = producer.send(
            # Publish to the model's unique events topic.
            event_topic,
            # Encode the sender key as UTF-8 bytes.
            key=KafkaBroker._encode_key(event["nameOrig"]),
            # Encode the exact six-field event as UTF-8 JSON bytes.
            value=KafkaBroker._encode_value(event),
            # Force the single supported partition.
            partition=0,
        )
        # Capture any asynchronous delivery failure.
        future.add_errback(record_error)
    # Wait for every event in this chunk to be broker-acknowledged.
    producer.flush(timeout=PRODUCER_FLUSH_TIMEOUT_SECONDS)
    # Stop immediately when event publication failed.
    if errors:
        # Raise a clear error with the first three failures.
        raise RuntimeError(f"Kafka event publication failed: {errors[:3]}")


# Compute the projected total run time from measured progress.
def _projected_total_seconds(
    completed_seconds,
    model_elapsed_seconds,
    events_processed,
    expected_total,
):
    # Avoid division by zero before any event was processed.
    if events_processed <= 0:
        # Return the already completed elapsed time.
        return completed_seconds
    # Project the current model's full duration from the observed rate.
    projected_model = model_elapsed_seconds * (
        float(expected_total) / float(events_processed)
    )
    # Add time spent in earlier models to get the total projection.
    return completed_seconds + projected_model


# Stop the run when a projected total exceeds the 60-minute limit.
def _require_projection_under_limit(
    model_name,
    completed_seconds,
    model_elapsed_seconds,
    events_processed,
    expected_total,
):
    # Compute the projected total run time in seconds.
    projected_total = _projected_total_seconds(
        completed_seconds,
        model_elapsed_seconds,
        events_processed,
        expected_total,
    )
    # Enforce the hard 60-minute limit.
    if projected_total > PROJECTION_LIMIT_SECONDS:
        # Print the STOP line before raising so the run is visibly halted.
        print(
            f"[{model_name}] STOP projected_total={projected_total:.2f}s "
            f"limit={PROJECTION_LIMIT_SECONDS}s events={events_processed:,}/"
            f"{expected_total:,}",
            flush=True,
        )
        # Raise the STOP error so finally blocks still clean up k4c topics.
        raise ProjectionStop(
            f"projected total {projected_total:.2f}s exceeds "
            f"{PROJECTION_LIMIT_SECONDS}s at {events_processed:,}/{expected_total:,} "
            f"events"
        )
    # Return the acceptable projected total for progress output.
    return projected_total


# Print one progress line with elapsed time, throughput, and projection.
def _print_progress(
    model_name,
    events_processed,
    expected_total,
    model_elapsed_seconds,
    projected_total,
):
    # Compute informational raw-event throughput with a zero guard.
    rate = (
        events_processed / model_elapsed_seconds
        if model_elapsed_seconds > 0
        else 0.0
    )
    # Print one progress line with elapsed time and the projection.
    print(
        f"[{model_name}] progress events={events_processed:,}/{expected_total:,} "
        f"elapsed={model_elapsed_seconds:.2f}s rate={rate:.1f} events/s "
        f"projected_total={projected_total:.2f}s",
        flush=True,
    )


# Run one model's real-Kafka replay, comparison, cleanup, and result summary.
def _run_model(spec, args, script_start):
    # Start this model's timer before loading artifacts and creating topics.
    model_start = time.perf_counter()
    # Measure time already spent in earlier models for total projections.
    completed_seconds = model_start - script_start
    # Load the frozen estimator without label-joining loaders.
    adapter = load_frozen_model(spec["name"], spec["artifact_dir"])
    # Build the expected frozen-table batch scorer for this model.
    expected_scorer = ExpectedBatchScorer(
        adapter,
        spec["feature_dir"],
        args.feature_chunk_size,
    )
    # Build a unique run suffix that includes the required k4c token.
    run_id = f"k4c-{uuid.uuid4().hex[:8]}-{spec['name'].lower()}"
    # Build unique topic names for this model run.
    topics = _model_topic_names(spec["name"], run_id)
    # Track whether cleanup must delete the created topics.
    topics_created = False
    # Build an asynchronous event producer with all-acks and ordered retries.
    event_producer = None
    # Keep one run broker for the scorer's consumers and asynchronous score sends.
    run_broker = None
    # Keep one standard broker for reading the finished score topic.
    reader_broker = None
    # Always release clients and delete k4c topics even when a STOP occurs.
    try:
        # Mark cleanup ownership before creating topics so partial failures also clean up.
        topics_created = True
        # Create the three one-partition topics and wait for metadata.
        create_topics(BOOTSTRAP_SERVERS, list(topics.values()))
        # Build the batched-commit broker used by the real scorer.
        run_broker = BatchedKafkaBroker(
            BOOTSTRAP_SERVERS,
            batch_size=args.commit_batch_size,
        )
        # Build the event producer with all-acks and one in-flight request per connection.
        event_producer = create_ordered_producer(
            BOOTSTRAP_SERVERS,
            acks="all",
        )
        # Use the imported Model A emitted tuple; Model B scores every row.
        emitted_types = MODEL_A_EMITTED_TYPES if spec["name"] == "A" else None
        # Score stream features with the real frozen row scorer and buffer expected rows.
        def score_fn(features):
            # Compute the real stream score through the frozen model adapter.
            stream_score = adapter.score_row(features)
            # Buffer the emitted features for the matching frozen-table batch score.
            expected_scorer.record(features)
            # Return the real stream score to the K2 scorer shell.
            return stream_score
        # Build the persistent scorer over the model's unique topics.
        scorer = StreamingScorer(
            run_broker,
            topics["events"],
            spec["name"],
            score_fn,
            adapter.threshold,
            emitted_types=emitted_types,
            group=f"k4c-scorer-{run_id}",
            score_topic=topics["scores"],
            late_topic=topics["late_events"],
        )
        # Determine the required raw event count for projection and completion checks.
        expected_total = (
            MODEL_B_EXPECTED_EVENTS if spec["name"] == "B" else MODEL_A_MAX_RAW_EVENTS
        )
        # Build the bounded raw event iterator for this model.
        event_stream = _iter_model_events(spec)
        # Count produced raw events across chunks.
        events_produced = 0
        # Track the latest raw event sequence for the frozen-table finish check.
        last_event_sequence = -1
        # Track the latest raw event step to record steps covered.
        last_step = -1
        # Start progress thresholds at one interval.
        next_progress = args.progress_every
        # Process bounded raw chunks so progress and projection checks are frequent.
        while True:
            # Take the next bounded raw event chunk.
            chunk = list(itertools.islice(event_stream, args.produce_chunk_size))
            # Stop when the bounded raw stream is exhausted.
            if not chunk:
                # Leave the chunk loop.
                break
            # Update raw-event counters and publish this chunk asynchronously.
            for event in chunk:
                # Count the produced raw event.
                events_produced += 1
                # Remember the latest raw event sequence for the coverage check.
                last_event_sequence = int(event["event_sequence"])
                # Remember the latest raw event step for reporting.
                last_step = int(event["step"])
            # Publish and flush this chunk before consuming it through the scorer.
            _publish_event_chunk(
                event_producer,
                topics["events"],
                chunk,
            )
            # Consume every available event chunk through the persistent scorer.
            scorer.run()
            # Print progress for every crossed 50,000-event threshold.
            while next_progress <= expected_total and events_produced >= next_progress:
                # Measure elapsed time since this model's start.
                model_elapsed = time.perf_counter() - model_start
                # Enforce the 60-minute projection limit before continuing.
                projected_total = _require_projection_under_limit(
                    spec["name"],
                    completed_seconds,
                    model_elapsed,
                    events_produced,
                    expected_total,
                )
                # Print one progress line with elapsed and projected total times.
                _print_progress(
                    spec["name"],
                    events_produced,
                    expected_total,
                    model_elapsed,
                    projected_total,
                )
                # Advance to the next progress threshold.
                next_progress += args.progress_every
        # Require the exact documented raw-event size for the model scope.
        if events_produced != int(expected_total):
            # Report the produced count and expected count.
            raise KafkaEquivalenceMismatch(
                "raw event count mismatch: "
                f"produced={events_produced} expected={expected_total}"
            )
        # Require Model B to reach step 200 as specified.
        if spec["name"] == "B" and last_step != MODEL_B_MAX_STEP:
            # Report the last observed step.
            raise KafkaEquivalenceMismatch(
                f"Model B last step mismatch: observed={last_step} expected={MODEL_B_MAX_STEP}"
            )
        # Enforce the projection limit at final completion too.
        final_elapsed = time.perf_counter() - model_start
        final_projected_total = _require_projection_under_limit(
            spec["name"],
            completed_seconds,
            final_elapsed,
            events_produced,
            expected_total,
        )
        # Finish the expected frozen-table batch rows and check for extra rows.
        expected_rows = expected_scorer.finish(last_event_sequence)
        # Read the scorer's cumulative counters before closing the run broker.
        stats = scorer.stats()
        # Require every produced raw event to be consumed by the scorer.
        if stats["consumed"] != events_produced:
            # Report consumed versus produced counts.
            raise KafkaEquivalenceMismatch(
                "consumed event count mismatch: "
                f"consumed={stats['consumed']} produced={events_produced}"
            )
        # Require the published score count to equal the expected emitted rows.
        if stats["scores"] != len(expected_rows):
            # Report scored versus expected counts.
            raise KafkaEquivalenceMismatch(
                "scored event count mismatch: "
                f"scored={stats['scores']} expected={len(expected_rows)}"
            )
        # Flush any pending final commit batch before closing clients.
        run_broker.flush_pending()
        # Close the score producer cleanly after all sends are acknowledged.
        event_producer.close(timeout=10)
        # Clear the closed producer handle before the finally block.
        event_producer = None
        # Close consumers and the score producer before reading the score topic.
        run_broker.close()
        # Clear the closed run broker handle before the finally block.
        run_broker = None
        # Open a fresh K4a broker to read every published score record.
        reader_broker = KafkaBroker(BOOTSTRAP_SERVERS)
        # Read the complete score topic in offset order.
        score_records = read_topic_records(
            reader_broker,
            topics["scores"],
            group=f"k4c-read-{run_id}-{uuid.uuid4().hex[:8]}",
        )
        # Close the read broker after all records are in memory.
        reader_broker.close()
        # Clear the closed reader handle before the finally block.
        reader_broker = None
        # Validate every raw score payload and normalize to three comparison fields.
        actual_rows = _normalize_actual_score_rows(score_records, spec["name"])
        # Compare expected frozen batch scores against real-Kafka scores strictly.
        comparison = compare_score_rows(
            expected_rows,
            actual_rows,
            tolerance=SCORE_TOLERANCE,
        )
        # Record final elapsed seconds after score reading and comparison.
        model_elapsed = time.perf_counter() - model_start
        # Print one completion line with the final counts and timestamps.
        print(
            f"[{spec['name']}] complete events={events_produced:,} "
            f"scored={stats['scores']:,} elapsed={model_elapsed:.2f}s "
            f"projected_total={final_projected_total:.2f}s",
            flush=True,
        )
        # Build one machine-readable model result summary for the results document.
        return {
            "model": spec["name"],
            "dataset": spec["dataset"],
            "topics": dict(topics),
            "events_produced": events_produced,
            "events_consumed": stats["consumed"],
            "events_scored": stats["scores"],
            "state_advances": stats["state_advances"],
            "skips": stats["skips"],
            "late_events": stats["late"],
            "last_step": last_step,
            "steps_covered": f"1-{last_step}",
            "rows_compared": comparison["rows_compared"],
            "score_max_abs_diff": comparison["score_max_abs_diff"],
            "score_mismatches": comparison["score_mismatches"],
            "flag_mismatches": comparison["flag_mismatches"],
            "missing_sequences": comparison["missing_sequences"],
            "duplicate_sequences": comparison["duplicate_sequences"],
            "elapsed_seconds": model_elapsed,
            "events_per_second": (
                events_produced / model_elapsed if model_elapsed > 0 else 0.0
            ),
            "threshold": adapter.threshold,
        }
    # Always close open clients and delete the model's k4c topics.
    finally:
        # Close the event producer when it is still open.
        if event_producer is not None:
            # Release producer resources without masking an earlier exception.
            try:
                # Close the producer with a bounded timeout.
                event_producer.close(timeout=10)
            # Ignore close errors so the original failure and cleanup still proceed.
            except Exception:
                # Ignore secondary close errors.
                pass
        # Close the run broker when it is still open.
        if run_broker is not None:
            # Release scorer consumers and producer without masking an earlier exception.
            try:
                # Close all cached run-broker clients.
                run_broker.close()
            # Ignore secondary close errors.
            except Exception:
                # Ignore secondary close errors.
                pass
        # Close the reader broker when it is still open.
        if reader_broker is not None:
            # Release read consumer resources without masking an earlier exception.
            try:
                # Close the read broker.
                reader_broker.close()
            # Ignore secondary close errors.
            except Exception:
                # Ignore secondary close errors.
                pass
        # Delete every topic created for this model run.
        if topics_created:
            # Best-effort cleanup deletes the k4c topics even after a STOP.
            try:
                # Delete all unique topics for this model.
                delete_topics(BOOTSTRAP_SERVERS, list(topics.values()))
            # Ignore deletion errors when the broker or topics are already gone.
            except Exception:
                # Ignore secondary cleanup errors.
                pass


# Parse CLI arguments, run Model B then Model A, and print JSON result summaries.
def main(argv=None):
    # Allow the CLI bootstrap override to update the module default.
    global BOOTSTRAP_SERVERS
    # Create the CLI parser for the K4c equivalence script.
    parser = argparse.ArgumentParser(
        description="Verify K4c streaming score equivalence on real Kafka"
    )
    # Let callers tune the K4a-style broker bootstrap address.
    parser.add_argument("--bootstrap-servers", default=BOOTSTRAP_SERVERS)
    # Let callers tune the frozen table and feature buffer chunk size.
    parser.add_argument("--feature-chunk-size", type=int, default=FEATURE_CHUNK_SIZE)
    # Let callers tune the bounded raw event production chunk size.
    parser.add_argument("--produce-chunk-size", type=int, default=PRODUCE_CHUNK_SIZE)
    # Let callers tune the 50,000-event progress interval.
    parser.add_argument("--progress-every", type=int, default=PROGRESS_EVERY)
    # Let callers tune the manual commit batch size for the run broker.
    parser.add_argument("--commit-batch-size", type=int, default=COMMIT_BATCH_SIZE)
    # Parse the provided or process CLI arguments.
    args = parser.parse_args(argv)
    # Require positive tuning values before touching Kafka or data.
    if (
        args.feature_chunk_size <= 0
        or args.produce_chunk_size <= 0
        or args.progress_every <= 0
        or args.commit_batch_size <= 0
    ):
        # Reject unusable zero or negative tuning values.
        raise ValueError("chunk, progress, and batch sizes must be positive integers")
    # Keep the K4c tolerance fixed at 1e-9 and never expose a relaxing flag.
    args.tolerance = SCORE_TOLERANCE
    # Store the chosen bootstrap address for run helpers.
    BOOTSTRAP_SERVERS = args.bootstrap_servers
    # Measure total time from the first model start for projections.
    script_start = time.perf_counter()
    # Collect one result summary per model in required order.
    results = []
    # Run every model in fixed K3 order: Model B first, then Model A.
    try:
        # Walk the frozen model specification order.
        for spec in MODEL_SPECS:
            # Run one model's real-Kafka replay and comparison.
            result = _run_model(spec, args, script_start)
            # Store the summary for the final combined output.
            results.append(result)
            # Print one machine-readable result line per model.
            print(
                "RESULT_JSON: " + json.dumps(result, sort_keys=True),
                flush=True,
            )
    # Stop cleanly when the projection exceeds the 60-minute limit.
    except ProjectionStop as error:
        # Print a clear STOP report for the caller.
        print(f"PROJECTION_STOP: {error}", flush=True)
        # Return a nonzero status after cleanup has already run.
        return 2
    # Print the combined machine-readable result line.
    print("ALL_RESULT_JSON: " + json.dumps(results, sort_keys=True), flush=True)
    # Return zero from a successful K4c run.
    return 0


# Only execute the CLI when this file is run as a script, not when imported by tests.
if __name__ == "__main__":
    # Run the K4c equivalence check and exit with its status.
    raise SystemExit(main())
