# Purpose: Verify K3 streaming features, scores, and flags equal frozen batch tables on the K2 fake broker.
# Inputs: Frozen model artifacts, frozen feature tables, raw event CSVs, and CLI options such as --max-step.
# Outputs: Progress lines, equality checks, per-feature and score max differences, and JSON result summaries.
# How to run: .venv\Scripts\python.exe -m src.streaming.step01_verify_equivalence --max-step 200
# Used by: the K3 streaming equivalence gate and docs/kafka-equivalence-results.md.

# Parse CLI options without touching any files at import time.
import argparse

# Use islice to bound each produced broker chunk.
import itertools

# Serialize result summaries for the final report.
import json

# Measure elapsed time and informational throughput.
import time

# Resolve feature table and artifact paths.
from pathlib import Path

# Use numpy for chunk matrix comparisons and score checks.
import numpy as np

# Use pandas for ordered feature frames and feature-table chunks.
import pandas as pd

# Import the fixed layer names and the Model A emitted-type tuple.
from src.feature_engineering.config import LAYER_NAMES, MODEL_A_EMITTED_TYPES

# Import the engine's ordered layer columns for label-free table reads.
from src.feature_engineering.step01_state_engine import LAYER_FEATURE_COLUMNS

# Import the K2 CSV reader for step-bounded event production.
from src.streaming.csv_events import iter_csv_events

# Import the K2 fake broker for the bounded broker chunks.
from src.streaming.fake_broker import FakeBroker

# Import the frozen model loader and adapter.
from src.streaming.model_adapter import load_frozen_model

# Import the K2 ordered producer.
from src.streaming.producer import OrderedProducer

# Import the K2 scorer shell.
from src.streaming.scorer import StreamingScorer

# Set the comparison tolerance fixed by the K3 specification.
TOLERANCE = 1e-9

# Default chunk size for reading frozen tables and buffering stream features.
FEATURE_CHUNK_SIZE = 50000

# Default number of raw events published to a bounded broker chunk at once.
PRODUCE_CHUNK_SIZE = 50000

# Default interval for printing progress lines.
PROGRESS_EVERY = 100000

# Default number of emitted events for the real-score per-event path.
PER_EVENT_LIMIT = 20000

# Keep Model B first and Model A second in the required dataset order.
MODEL_SPECS = (
    {
        "name": "B",
        "dataset": "synthetic_ato",
        "raw_path": Path("data/synthetic_ato/synthetic_ato_transactions.csv"),
        "artifact_dir": Path("models/model_b"),
        "feature_dir": Path("data/features/model_b"),
    },
    {
        "name": "A",
        "dataset": "paysim",
        "raw_path": Path("data/raw/PS_20174392719_1491204439457_log.csv"),
        "artifact_dir": Path("models/model_a"),
        "feature_dir": Path("data/features/model_a"),
    },
)


# Use a dedicated error for any feature, score, flag, or row-count mismatch.
class EquivalenceMismatch(AssertionError):
    # Keep normal assertion behavior with a clear K3-specific name.
    pass


# Apply the exact batch rule from src/models/model_utils.py:163.
def batch_flag(score, threshold):
    # Return a Python bool using the inclusive score >= threshold comparison.
    return bool(float(score) >= float(threshold))


# Compare one batch feature matrix with one stream feature matrix.
def compare_feature_chunk(
    expected,
    actual,
    feature_names,
    tolerance=TOLERANCE,
    row_offset=0,
):
    # Normalize the expected matrix to a two-dimensional float array.
    expected_array = np.asarray(expected, dtype=float)
    # Normalize the actual matrix to a two-dimensional float array.
    actual_array = np.asarray(actual, dtype=float)
    # Keep feature names as a list so column indexing is deterministic.
    names = list(feature_names)
    # Reject non-matrix inputs instead of comparing flattened values.
    if expected_array.ndim != 2 or actual_array.ndim != 2:
        # Report the matrix-shape requirement.
        raise EquivalenceMismatch("feature chunks must be two-dimensional matrices")
    # Reject a row-count difference before comparing values.
    if expected_array.shape[0] != actual_array.shape[0]:
        # Report both row counts.
        raise EquivalenceMismatch(
            "feature row count mismatch: "
            f"batch={expected_array.shape[0]} stream={actual_array.shape[0]}"
        )
    # Reject a column-count difference or a mismatched feature-name list.
    if expected_array.shape[1] != len(names) or actual_array.shape[1] != len(names):
        # Report the column-count mismatch.
        raise EquivalenceMismatch(
            "feature column count mismatch: "
            f"batch={expected_array.shape[1]} stream={actual_array.shape[1]} "
            f"names={len(names)}"
        )
    # Read the number of rows for empty-chunk handling.
    rows = int(expected_array.shape[0])
    # Find NaN positions in the batch matrix.
    expected_nan = np.isnan(expected_array)
    # Find NaN positions in the stream matrix.
    actual_nan = np.isnan(actual_array)
    # Find any row and column where exactly one side is NaN.
    nan_mismatches = np.argwhere(expected_nan != actual_nan)
    # Reject any NaN-position difference with the first ten locations.
    if nan_mismatches.size:
        # Build readable details for the first ten mismatches.
        details = [
            {
                "row": int(row + row_offset),
                "feature": names[int(column)],
                "batch": float(expected_array[row, column]),
                "stream": float(actual_array[row, column]),
            }
            for row, column in nan_mismatches[:10]
        ]
        # Raise the mismatch with details.
        raise EquivalenceMismatch(f"NaN position mismatch: {details}")
    # Start absolute differences at zero so matching NaN positions stay zero.
    abs_diff = np.zeros_like(expected_array, dtype=float)
    # Identify positions where both sides are finite rather than NaN.
    finite_pairs = ~(expected_nan & actual_nan)
    # Compute absolute differences only for non-matching-NaN positions.
    if rows and np.any(finite_pairs):
        # Fill the finite comparison differences.
        abs_diff[finite_pairs] = np.abs(
            expected_array[finite_pairs] - actual_array[finite_pairs]
        )
    # Find values that exceed the K3 tolerance.
    exceeds = abs_diff > float(tolerance)
    # Reject any tolerance exceedance with the first ten rows.
    if np.any(exceeds):
        # Locate mismatching rows and columns in row-major order.
        locations = np.argwhere(exceeds)
        # Build details for the first ten mismatches.
        details = [
            {
                "row": int(row + row_offset),
                "feature": names[int(column)],
                "batch": float(expected_array[row, column]),
                "stream": float(actual_array[row, column]),
                "abs_diff": float(abs_diff[row, column]),
            }
            for row, column in locations[:10]
        ]
        # Raise the mismatch with details.
        raise EquivalenceMismatch(f"feature tolerance mismatch: {details}")
    # Compute the maximum absolute difference per feature.
    if rows:
        # Take the maximum over rows for each feature column.
        maxima = abs_diff.max(axis=0)
    else:
        # Use zeros for an empty chunk.
        maxima = np.zeros(len(names), dtype=float)
    # Return row count and per-feature maxima for accumulation.
    return {
        "rows": rows,
        "max_abs_diff": {
            name: float(maxima[index]) for index, name in enumerate(names)
        },
    }


# Compare one batch score vector with one stream score vector.
def _compare_score_chunk(expected, actual, tolerance=TOLERANCE, row_offset=0):
    # Normalize both score arrays to one-dimensional float arrays.
    expected_array = np.asarray(expected, dtype=float)
    # Normalize the stream score array.
    actual_array = np.asarray(actual, dtype=float)
    # Reject non-vector score inputs.
    if expected_array.ndim != 1 or actual_array.ndim != 1:
        # Report the vector-shape requirement.
        raise EquivalenceMismatch("score chunks must be one-dimensional vectors")
    # Reject a score row-count difference.
    if expected_array.shape[0] != actual_array.shape[0]:
        # Report both score counts.
        raise EquivalenceMismatch(
            "score row count mismatch: "
            f"batch={expected_array.shape[0]} stream={actual_array.shape[0]}"
        )
    # Compute absolute score differences.
    abs_diff = np.abs(expected_array - actual_array)
    # Find any non-finite difference, which would hide an invalid score.
    bad_nonfinite = ~np.isfinite(abs_diff)
    # Find any difference above tolerance.
    exceeds = abs_diff > float(tolerance)
    # Combine both failure conditions.
    bad = bad_nonfinite | exceeds
    # Reject any bad score position with the first ten rows.
    if np.any(bad):
        # Build details for the first ten bad positions.
        details = [
            {
                "row": int(index + row_offset),
                "batch": float(expected_array[index]),
                "stream": float(actual_array[index]),
                "abs_diff": float(abs_diff[index]),
            }
            for index in np.flatnonzero(bad)[:10]
        ]
        # Raise the score mismatch with details.
        raise EquivalenceMismatch(f"score tolerance mismatch: {details}")
    # Return the maximum score difference and row count.
    maximum = float(abs_diff.max()) if abs_diff.size else 0.0
    # Return a small summary for accumulation.
    return {"rows": int(abs_diff.size), "max_abs_diff": maximum}


# Read a frozen feature table in chunks using only the key and requested feature columns.
def iter_feature_table_chunks(table_path, feature_columns, chunk_size):
    # Build the exact label-free column list used for every read.
    usecols = ["event_sequence"] + list(feature_columns)
    # Reject a non-positive chunk size before pandas opens the file.
    if int(chunk_size) <= 0:
        # Explain the chunk-size requirement.
        raise ValueError("chunk_size must be a positive integer")
    # Open the table with explicit usecols and bounded chunks.
    for chunk in pd.read_csv(table_path, usecols=usecols, chunksize=int(chunk_size)):
        # Yield one label-free feature chunk.
        yield chunk


# Read aligned rows from all four frozen layer tables on demand.
class FrozenFeatureReader:
    # Open one bounded chunk iterator per layer and remember the model feature order.
    def __init__(self, feature_dir, feature_names, chunk_size):
        # Store the ordered model features as a tuple.
        self.feature_names = tuple(str(name) for name in feature_names)
        # Store the requested chunk size.
        self.chunk_size = int(chunk_size)
        # Track which features appear in at least one layer.
        assigned = set()
        # Store one reader per layer with its selected feature columns.
        self._readers = []
        # Resolve the feature directory once.
        directory = Path(feature_dir)
        # Build a reader for every layer in fixed layer order.
        for layer in LAYER_NAMES:
            # Keep only model features that belong to this layer.
            layer_features = [
                name for name in LAYER_FEATURE_COLUMNS[layer] if name in self.feature_names
            ]
            # Record the selected layer features for coverage checking.
            assigned.update(layer_features)
            # Build the layer CSV path.
            table_path = directory / f"{layer}.csv"
            # Create a lazy label-free chunk iterator for this layer.
            reader = iter_feature_table_chunks(
                table_path,
                layer_features,
                self.chunk_size,
            )
            # Store the layer feature list and reader together.
            self._readers.append((layer, layer_features, reader))
        # Reject any model feature that is absent from all four layer specs.
        missing = [name for name in self.feature_names if name not in assigned]
        # Report missing features before reading data.
        if missing:
            # Raise a clear feature-spec error.
            raise EquivalenceMismatch(f"features not found in layer specs: {missing}")
        # Hold leftover merged rows for exact-size reads.
        self._pending = None

    # Pull one merged chunk from all four layer readers.
    def _next_merged_chunk(self):
        # Read one chunk from each layer so row counts can be checked together.
        chunks = []
        # Walk every layer reader in fixed order.
        for layer, layer_features, reader in self._readers:
            # Try to read the next chunk from this layer.
            try:
                # Read one layer chunk.
                chunk = next(reader)
            # Treat exhaustion as None so all layers are checked together.
            except StopIteration:
                # Mark this layer exhausted.
                chunk = None
            # Store the chunk and its metadata for validation.
            chunks.append((layer, layer_features, chunk))
        # Return None only when every layer is exhausted simultaneously.
        if all(chunk is None for _, _, chunk in chunks):
            # Signal end of the frozen feature stream.
            return None
        # Reject any layer that ended earlier than another.
        if any(chunk is None for _, _, chunk in chunks):
            # Name the row-count mismatch.
            raise EquivalenceMismatch("frozen layer tables have different row counts")
        # Read the first layer length for lockstep checks.
        first_chunk = chunks[0][2]
        # Store the reference length.
        row_count = len(first_chunk)
        # Reject a chunk-size mismatch across layers.
        if any(len(chunk) != row_count for _, _, chunk in chunks):
            # Report the mismatching layer lengths.
            raise EquivalenceMismatch("frozen layer chunks have different row counts")
        # Read the reference event_sequence array.
        reference_sequence = first_chunk["event_sequence"].to_numpy()
        # Verify every layer has the same event_sequence order.
        for layer, _, chunk in chunks[1:]:
            # Compare this layer's sequence array with the reference.
            if not np.array_equal(reference_sequence, chunk["event_sequence"].to_numpy()):
                # Report the layer whose key order differs.
                raise EquivalenceMismatch(f"event_sequence order mismatch in {layer}")
        # Collect selected feature frames for all layers.
        parts = []
        # Walk each validated layer chunk.
        for layer, layer_features, chunk in chunks:
            # Skip layers with no selected model features.
            if not layer_features:
                # Continue to the next layer.
                continue
            # Select this layer's feature columns and reset the index for horizontal concat.
            parts.append(chunk[list(layer_features)].reset_index(drop=True))
        # Reject an empty feature selection.
        if not parts:
            # Report the missing feature columns.
            raise EquivalenceMismatch("no layer feature columns were selected")
        # Join the layer frames horizontally because their row order is identical.
        data = pd.concat(parts, axis=1)
        # Reorder columns to the exact recorded model feature order.
        merged = data.loc[:, list(self.feature_names)].copy()
        # Insert event_sequence as the first column for key verification.
        merged.insert(0, "event_sequence", reference_sequence)
        # Return the merged label-free chunk.
        return merged

    # Ensure the pending buffer has at least one row or report exhaustion.
    def _ensure_pending(self):
        # Fetch another merged chunk when no pending rows remain.
        if self._pending is None or self._pending.empty:
            # Pull the next merged chunk.
            self._pending = self._next_merged_chunk()
        # Return whether pending rows are available.
        return self._pending is not None and not self._pending.empty

    # Read exactly n rows from the frozen layer stream or fail on truncation.
    def read(self, n):
        # Reject a non-positive read size.
        if int(n) <= 0:
            # Explain the positive-row requirement.
            raise ValueError("read size must be a positive integer")
        # Track how many rows remain to collect.
        remaining = int(n)
        # Collect frames while filling the exact request.
        frames = []
        # Keep pulling from the pending buffer and next chunks until filled.
        while remaining > 0:
            # Ensure pending rows exist before slicing.
            if not self._ensure_pending():
                # Report an early end to the frozen feature stream.
                raise EquivalenceMismatch(
                    f"frozen feature tables ended while reading {n} rows"
                )
            # Take no more than the remaining requested rows.
            take = min(remaining, len(self._pending))
            # Copy the first take rows into the result.
            frames.append(self._pending.iloc[:take].copy())
            # Drop consumed rows from the pending buffer.
            self._pending = self._pending.iloc[take:].reset_index(drop=True)
            # Decrease the remaining row count.
            remaining -= take
        # Concatenate the requested pieces with a clean zero-based index.
        return pd.concat(frames, ignore_index=True)

    # Return the next unread event_sequence without consuming it, or None at end.
    def peek_event_sequence(self):
        # Ensure pending rows exist before peeking.
        if not self._ensure_pending():
            # Signal that no unread rows remain.
            return None
        # Return the first unread event_sequence as a plain integer.
        return int(self._pending.iloc[0]["event_sequence"])


# Buffer stream features in chunks and compare features, scores, and flags to frozen rows.
class StreamFeatureComparator:
    # Store the adapter, batch reader, chunk size, and tolerance.
    def __init__(self, adapter, batch_reader, chunk_size, tolerance=TOLERANCE):
        # Store the frozen model adapter.
        self.adapter = adapter
        # Store the aligned frozen feature reader.
        self.batch_reader = batch_reader
        # Keep the exact recorded feature order.
        self.feature_names = list(adapter.feature_names)
        # Store the comparison chunk size.
        self.chunk_size = int(chunk_size)
        # Store the tolerance.
        self.tolerance = float(tolerance)
        # Buffer only the features needed for the next comparison.
        self._buffer = []
        # Count all compared emitted rows.
        self.rows_compared = 0
        # Track the maximum feature difference per feature name.
        self.max_abs_diff = {name: 0.0 for name in self.feature_names}
        # Track the maximum score difference across chunks.
        self.score_max_abs_diff = 0.0
        # Track flag mismatches, which must remain zero.
        self.flag_mismatches = 0
        # Track NaN mismatches, which must remain zero because mismatches raise.
        self.nan_mismatches = 0

    # Record one emitted feature mapping and flush when a full chunk is buffered.
    def record(self, features):
        # Keep only the recorded feature columns to bound memory.
        self._buffer.append({name: features[name] for name in self.feature_names})
        # Flush exactly when the buffer reaches the configured chunk size.
        if len(self._buffer) >= self.chunk_size:
            # Compare and clear this full chunk.
            self.flush()
        # Return a placeholder score because the main path compares scores separately.
        return 0.0

    # Compare and clear the buffered stream feature chunk.
    def flush(self):
        # Do nothing when there are no buffered rows.
        if not self._buffer:
            # Return to the caller.
            return
        # Read the same number of frozen batch rows.
        batch_frame = self.batch_reader.read(len(self._buffer))
        # Build the batch feature matrix in recorded order.
        expected = batch_frame[list(self.feature_names)].to_numpy(dtype=float)
        # Build the stream feature matrix in recorded order.
        actual = np.asarray(
            [[row[name] for name in self.feature_names] for row in self._buffer],
            dtype=float,
        )
        # Compare features with the frozen tolerance and current row offset.
        feature_result = compare_feature_chunk(
            expected,
            actual,
            self.feature_names,
            tolerance=self.tolerance,
            row_offset=self.rows_compared,
        )
        # Update per-feature maxima from this chunk.
        for name, value in feature_result["max_abs_diff"].items():
            # Keep the largest difference seen so far.
            if value > self.max_abs_diff[name]:
                # Store the new maximum.
                self.max_abs_diff[name] = value
        # Score the batch chunk with the frozen model adapter.
        batch_scores = self.adapter.score_rows(batch_frame)
        # Score the stream chunk with the same frozen model adapter.
        stream_scores = self.adapter.score_rows(self._buffer)
        # Compare scores using the K3 tolerance and row offset.
        score_result = _compare_score_chunk(
            batch_scores,
            stream_scores,
            tolerance=self.tolerance,
            row_offset=self.rows_compared,
        )
        # Keep the largest score difference seen so far.
        if score_result["max_abs_diff"] > self.score_max_abs_diff:
            # Store the new score maximum.
            self.score_max_abs_diff = score_result["max_abs_diff"]
        # Compute batch flags with the batch rule.
        batch_flags = np.asarray(
            [batch_flag(score, self.adapter.threshold) for score in batch_scores],
            dtype=bool,
        )
        # Compute stream flags with the same batch rule so boundary behavior is checked.
        stream_flags = np.asarray(
            [batch_flag(score, self.adapter.threshold) for score in stream_scores],
            dtype=bool,
        )
        # Find any flag difference across the chunk.
        flag_positions = np.flatnonzero(batch_flags != stream_flags)
        # Reject any flag mismatch with the first ten rows.
        if flag_positions.size:
            # Count the mismatches for diagnostics.
            self.flag_mismatches += int(flag_positions.size)
            # Build details for the first ten mismatches.
            details = [
                {
                    "row": int(index + self.rows_compared),
                    "batch_score": float(batch_scores[index]),
                    "stream_score": float(stream_scores[index]),
                    "batch_flag": bool(batch_flags[index]),
                    "stream_flag": bool(stream_flags[index]),
                }
                for index in flag_positions[:10]
            ]
            # Raise the flag mismatch with details.
            raise EquivalenceMismatch(f"flag mismatch: {details}")
        # Add the compared chunk rows to the total.
        self.rows_compared += len(self._buffer)
        # Clear the buffer after a successful chunk comparison.
        self._buffer.clear()

    # Flush the final partial chunk and reject extra frozen rows within the processed range.
    def finish(self, max_processed_sequence):
        # Compare any remaining buffered rows.
        self.flush()
        # Read the next unread frozen sequence without consuming it.
        next_sequence = self.batch_reader.peek_event_sequence()
        # Reject an extra frozen row that belongs to the already processed range.
        if next_sequence is not None and next_sequence <= int(max_processed_sequence):
            # Report the unexpected frozen row key.
            raise EquivalenceMismatch(
                "frozen feature tables contain an extra row within processed range: "
                f"event_sequence={next_sequence} max_processed_sequence={max_processed_sequence}"
            )
        # Return the accumulated feature and score comparison summary.
        return {
            "rows_compared": self.rows_compared,
            "max_abs_diff": dict(self.max_abs_diff),
            "score_max_abs_diff": self.score_max_abs_diff,
            "flag_mismatches": self.flag_mismatches,
            "nan_mismatches": self.nan_mismatches,
        }


# Yield raw events only until the configured maximum step is passed.
def _limited_events(raw_path, dataset, max_step):
    # Iterate the K2 reader over the complete file order.
    for event in iter_csv_events(raw_path, dataset):
        # Stop at the first event after the requested maximum step.
        if int(event["step"]) > int(max_step):
            # Leave the generator because input order is non-decreasing by step.
            break
        # Yield this event within the covered range.
        yield event


# Run one model's main feature/score pass and the real-score per-event path.
def _run_model(spec, args):
    # Start the main-pass timer before loading artifacts and reading data.
    main_start = time.perf_counter()
    # Load the frozen estimator, recorded feature order, and mirrored threshold.
    adapter = load_frozen_model(spec["name"], spec["artifact_dir"])
    # Keep the ordered feature names for diagnostics.
    feature_names = list(adapter.feature_names)
    # Build a fresh aligned frozen feature reader for the main pass.
    batch_reader = FrozenFeatureReader(
        spec["feature_dir"],
        feature_names,
        args.feature_chunk_size,
    )
    # Build the chunk comparator with the frozen adapter and reader.
    comparator = StreamFeatureComparator(
        adapter,
        batch_reader,
        args.feature_chunk_size,
        tolerance=args.tolerance,
    )
    # Use the imported Model A emitted tuple; Model B scores every row.
    emitted_types = MODEL_A_EMITTED_TYPES if spec["name"] == "A" else None
    # Build an initial empty broker that will be replaced per produced chunk.
    initial_broker = FakeBroker(["events", "scores"])
    # Create the one persistent scorer so engine state survives across broker chunks.
    scorer = StreamingScorer(
        initial_broker,
        "events",
        spec["name"],
        comparator.record,
        adapter.threshold,
        emitted_types=emitted_types,
    )
    # Build the step-bounded raw event iterator.
    event_stream = _limited_events(spec["raw_path"], spec["dataset"], args.max_step)
    # Count processed raw events for progress and reporting.
    events_processed = 0
    # Remember the last processed raw event sequence for coverage checks.
    last_processed_sequence = -1
    # Track the next progress threshold.
    next_progress = args.progress_every
    # Process bounded raw chunks so broker logs do not grow with the whole replay.
    while True:
        # Take the next bounded raw event chunk.
        event_chunk = list(itertools.islice(event_stream, args.produce_chunk_size))
        # Stop when the bounded reader has no more events.
        if not event_chunk:
            # Leave the chunk loop.
            break
        # Create a fresh bounded broker for this chunk.
        broker = FakeBroker(["events", "scores"])
        # Create a fresh ordered producer for this chunk.
        producer = OrderedProducer(broker)
        # Switch the persistent scorer to the fresh broker while preserving engine state.
        scorer.broker = broker
        # Publish every raw event in this chunk in order.
        for event in event_chunk:
            # Publish the validated event to the chunk broker.
            producer.publish("events", event)
            # Count the processed raw event.
            events_processed += 1
            # Remember the latest raw event sequence for the coverage check.
            last_processed_sequence = event["event_sequence"]
        # Consume the bounded chunk through the persistent scorer.
        scorer.run()
        # Print progress for every crossed interval using processed events.
        while events_processed >= next_progress:
            # Measure elapsed time since the main pass started.
            elapsed = time.perf_counter() - main_start
            # Compute informational throughput with a zero guard.
            rate = events_processed / elapsed if elapsed > 0 else 0.0
            # Print one progress line with elapsed time.
            print(
                f"[{spec['name']}] progress events={events_processed:,} "
                f"elapsed={elapsed:.2f}s rate={rate:.1f} events/s",
                flush=True,
            )
            # Advance the next progress threshold.
            next_progress += args.progress_every
    # Flush the final partial chunk and verify no frozen rows were skipped.
    main_stats = comparator.finish(last_processed_sequence)
    # Record total main-pass elapsed seconds.
    main_elapsed = time.perf_counter() - main_start
    # Start the real-score per-event path timer.
    per_start = time.perf_counter()
    # Build a fresh frozen reader for the first 20,000 emitted events.
    per_reader = FrozenFeatureReader(
        spec["feature_dir"],
        feature_names,
        args.feature_chunk_size,
    )
    # Build one fresh broker for the small per-event path.
    per_broker = FakeBroker(["events", "scores"])
    # Build an ordered producer for the per-event path.
    per_producer = OrderedProducer(per_broker)
    # Build a fresh scorer with the real frozen adapter row scorer.
    per_scorer = StreamingScorer(
        per_broker,
        "events",
        spec["name"],
        adapter.score_row,
        adapter.threshold,
        emitted_types=emitted_types,
    )
    # Build a fresh step-bounded raw event iterator for the per-event path.
    per_event_stream = _limited_events(spec["raw_path"], spec["dataset"], args.max_step)
    # Count raw events processed by the per-event path.
    per_processed = 0
    # Use a small fine-grained chunk so the per-event path stops near 20,000 emitted scores.
    per_chunk_size = min(args.produce_chunk_size, 1000)
    # Feed small chunks until enough emitted scores exist.
    while per_scorer.score_count < args.per_event_limit:
        # Take the next bounded raw chunk.
        per_chunk = list(itertools.islice(per_event_stream, per_chunk_size))
        # Stop when the raw stream ends before the requested emitted count.
        if not per_chunk:
            # Leave the feeding loop.
            break
        # Publish every raw event in the chunk.
        for event in per_chunk:
            # Publish the validated event to the per-event broker.
            per_producer.publish("events", event)
            # Count the raw event processed by this path.
            per_processed += 1
        # Consume the chunk through the real-score scorer.
        per_scorer.run()
    # Read the published score records in event order.
    score_records = list(per_broker.records("scores"))
    # Require at least the requested number of emitted score records.
    if len(score_records) < args.per_event_limit:
        # Report the shortfall.
        raise EquivalenceMismatch(
            f"per-event path produced {len(score_records)} scores, "
            f"expected {args.per_event_limit}"
        )
    # Keep exactly the first 20,000 emitted score records.
    score_records = score_records[: args.per_event_limit]
    # Read the matching first 20,000 frozen feature rows.
    per_batch_frame = per_reader.read(args.per_event_limit)
    # Extract stream score event sequences in published order.
    stream_sequences = np.asarray(
        [int(record["value"]["event_sequence"]) for record in score_records],
        dtype=np.int64,
    )
    # Extract frozen feature event sequences in table order.
    batch_sequences = per_batch_frame["event_sequence"].to_numpy(dtype=np.int64)
    # Reject any event_sequence alignment difference before scoring.
    if not np.array_equal(stream_sequences, batch_sequences):
        # Find the first differing row.
        mismatch_rows = np.flatnonzero(stream_sequences != batch_sequences)[:10]
        # Build details for the first ten mismatches.
        details = [
            {
                "row": int(index),
                "stream_sequence": int(stream_sequences[index]),
                "batch_sequence": int(batch_sequences[index]),
            }
            for index in mismatch_rows
        ]
        # Raise the alignment mismatch with details.
        raise EquivalenceMismatch(f"per-event sequence mismatch: {details}")
    # Score the frozen batch rows with the same frozen adapter.
    per_batch_scores = adapter.score_rows(per_batch_frame)
    # Extract the stream scores published by the real score_fn.
    per_stream_scores = np.asarray(
        [float(record["value"]["score"]) for record in score_records],
        dtype=float,
    )
    # Compare stream scores with batch scores under the K3 tolerance.
    per_score_result = _compare_score_chunk(
        per_batch_scores,
        per_stream_scores,
        tolerance=args.tolerance,
        row_offset=0,
    )
    # Extract stream flags published by the K2 scorer.
    per_stream_flags = np.asarray(
        [bool(record["value"]["flag"]) for record in score_records],
        dtype=bool,
    )
    # Compute batch flags with the exact batch rule.
    per_batch_flags = np.asarray(
        [batch_flag(score, adapter.threshold) for score in per_batch_scores],
        dtype=bool,
    )
    # Find any flag mismatch in the per-event path.
    per_flag_positions = np.flatnonzero(per_batch_flags != per_stream_flags)
    # Reject any per-event flag mismatch with the first ten rows.
    if per_flag_positions.size:
        # Build details for the first ten mismatches.
        details = [
            {
                "row": int(index),
                "event_sequence": int(stream_sequences[index]),
                "batch_score": float(per_batch_scores[index]),
                "stream_score": float(per_stream_scores[index]),
                "batch_flag": bool(per_batch_flags[index]),
                "stream_flag": bool(per_stream_flags[index]),
            }
            for index in per_flag_positions[:10]
        ]
        # Raise the flag mismatch with details.
        raise EquivalenceMismatch(f"per-event flag mismatch: {details}")
    # Record per-event elapsed seconds.
    per_elapsed = time.perf_counter() - per_start
    # Compute informational emitted-event throughput with a zero guard.
    per_rate = (
        args.per_event_limit / per_elapsed if per_elapsed > 0 else 0.0
    )
    # Build the per-event summary payload.
    per_summary = {
        "events_processed": per_processed,
        "emitted_events": args.per_event_limit,
        "elapsed_seconds": per_elapsed,
        "emitted_events_per_second": per_rate,
        "max_abs_score_diff": per_score_result["max_abs_diff"],
        "flag_mismatches": int(per_flag_positions.size),
    }
    # Build the combined model result payload.
    return {
        "model": spec["name"],
        "dataset": spec["dataset"],
        "max_step": int(args.max_step),
        "threshold": adapter.threshold,
        "events_processed": events_processed,
        "rows_compared": main_stats["rows_compared"],
        "feature_max_abs_diff": main_stats["max_abs_diff"],
        "nan_mismatches": main_stats["nan_mismatches"],
        "score_max_abs_diff": main_stats["score_max_abs_diff"],
        "flag_mismatches": main_stats["flag_mismatches"],
        "main_elapsed_seconds": main_elapsed,
        "main_events_per_second": (
            events_processed / main_elapsed if main_elapsed > 0 else 0.0
        ),
        "per_event": per_summary,
    }


# Parse CLI arguments, run Model B then Model A, and print JSON summaries.
def main(argv=None):
    # Create the CLI parser for the K3 equivalence script.
    parser = argparse.ArgumentParser(description="Verify K3 streaming equivalence on the fake broker")
    # Let callers bound the replay step range; the default is the full gate of 200.
    parser.add_argument("--max-step", type=int, default=200)
    # Let callers tune the frozen table and stream buffer chunk size.
    parser.add_argument("--feature-chunk-size", type=int, default=FEATURE_CHUNK_SIZE)
    # Let callers tune the bounded broker chunk size.
    parser.add_argument("--produce-chunk-size", type=int, default=PRODUCE_CHUNK_SIZE)
    # Let callers tune progress interval; the default prints every 100,000 events.
    parser.add_argument("--progress-every", type=int, default=PROGRESS_EVERY)
    # Let callers tune the per-event emitted-event limit; the default is 20,000.
    parser.add_argument("--per-event-limit", type=int, default=PER_EVENT_LIMIT)
    # Parse the provided or process CLI arguments.
    args = parser.parse_args(argv)
    # Keep the K3 tolerance fixed at 1e-9 and never expose a relaxing CLI flag.
    args.tolerance = TOLERANCE
    # Enforce the K3 minimum coverage floor of step 170 when a lower bound is requested.
    if args.max_step < 170:
        # Reject any coverage below the required floor.
        raise ValueError("--max-step must be at least 170 for a valid K3 coverage replay")
    # Run every model in required order: Model B first, then Model A.
    results = []
    # Walk the fixed model specification order.
    for spec in MODEL_SPECS:
        # Run one model's equivalence checks and collect its summary.
        result = _run_model(spec, args)
        # Store the model summary for the final output.
        results.append(result)
        # Print one machine-readable result line per model.
        print("RESULT_JSON: " + json.dumps(result, sort_keys=True), flush=True)
    # Print the combined machine-readable result line.
    print("ALL_RESULT_JSON: " + json.dumps(results, sort_keys=True), flush=True)
    # Return zero from a successful script run.
    return 0


# Only execute the CLI when this file is run as a script, not when imported by tests.
if __name__ == "__main__":
    # Run the equivalence gate and exit with its status.
    raise SystemExit(main())
