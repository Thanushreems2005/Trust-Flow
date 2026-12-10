# Purpose: Read a transaction CSV in chunks, run the shared state engine, and write one CSV per feature layer plus a manifest.
# Inputs: --input CSV path, --model A or B, --output-dir directory, and --chunk-rows chunk size.
# Outputs: m1_transaction.csv, m2_velocity.csv, m3_behaviour.csv, m4_graph.csv, and manifest.csv under the output directory.
# How to run: python -m src.feature_engineering.step02_build_feature_tables --input data/synthetic_ato/synthetic_ato_transactions.csv --model B --output-dir data/features/model_b --chunk-rows 100000
# Used by: the F2/F3 feature builds and tests/test_features_engine.py.

# Parse command-line options without touching any file.
import argparse

# Use JSON for the optional start/end status file on long offline runs.
import json

# Read the process id and command line for the status file.
import os

# Validate PaySim-style account identifiers before integer encoding them.
import re

# Report platform-specific process memory when psutil is unavailable.
import sys

# Measure elapsed time for progress lines and the final runtime.
import time

# Record wall-clock timestamps in the status file.
from datetime import datetime, timezone

# Resolve output paths with pathlib.
from pathlib import Path

# Use numpy for the exact occurrence counts in the offline pruning pre-pass.
import numpy as np

# Read and write CSV chunks with pandas, matching the rest of the data layer.
import pandas as pd

# Import the fixed layer names and manifest columns from the shared config.
from src.feature_engineering.config import LAYER_NAMES, MANIFEST_COLUMNS, MODEL_A_EMITTED_TYPES

# Import the engine, its ordered feature metadata, and the derived layer columns.
from src.feature_engineering.step01_state_engine import (
    FEATURE_SPECS,
    LAYER_FEATURE_COLUMNS,
    StateEngine,
)

# Accept exactly the account prefixes that appear in PaySim and synthetic_ato.
ACCOUNT_ID_PATTERN = re.compile(r"^(?P<prefix>[CM])(?P<digits>[0-9]+)$")

# Map the letter prefix to a separate integer flag before combining it with the numeric id.
ACCOUNT_PREFIX_FLAGS = {"C": 0, "M": 1}

# Keep the combined integer id inside int64 so numpy unique stays exact and fast.
MAX_ACCOUNT_NUMERIC = (np.iinfo(np.int64).max - 1) // 2

# Build the intended dtype for every feature so written tables match the manifest.
LAYER_DTYPES = {
    layer: {
        spec[0]: spec[4] for spec in FEATURE_SPECS if spec[1] == layer
    }
    for layer in LAYER_NAMES
}


# Integer-encode a whole column of account ids while keeping the letter prefix as a flag.
def _encode_id_block(values):
    # Read the ids as a string column so the prefix and digits can be split.
    text = values.astype("string")
    # Assert every id matches the expected letter-plus-digits pattern.
    valid = text.str.match(r"^[CM][0-9]+$")
    # Fail clearly when an unexpected id shape reaches the encoder.
    if not bool(valid.all()):
        # Show a few offending ids to make the error actionable.
        invalid = text[~valid].head(5).tolist()
        # Raise instead of silently encoding a different id scheme.
        raise ValueError(
            "account IDs must match ^[CM][0-9]+$; "
            f"found invalid values {invalid}"
        )
    # Convert the digit part to an exact int64 array.
    numeric = text.str.slice(1).astype("int64").to_numpy()
    # Keep the C/M letter prefix as a separate 0/1 flag.
    prefix_flag = (text.str.slice(0, 1) == "M").to_numpy().astype(np.int64)
    # Reject ids that would overflow the combined int64 key.
    if numeric.size and int(numeric.max()) > MAX_ACCOUNT_NUMERIC:
        # Explain the integer range requirement.
        raise ValueError("account numeric IDs are too large to encode in int64")
    # Combine the numeric id and the prefix flag into one exact integer key.
    return numeric * 2 + prefix_flag


# Integer-encode one account id using the same rule as the vectorised pre-pass.
def _encode_account_id(value):
    # Convert the value to text before matching the expected pattern.
    text = str(value)
    # Match the expected letter-plus-digits pattern.
    match = ACCOUNT_ID_PATTERN.match(text)
    # Reject an unexpected id shape instead of guessing an encoding.
    if match is None:
        # Name the offending value in the error.
        raise ValueError(
            f"account ID {text!r} does not match ^[CM][0-9]+$"
        )
    # Read the numeric part exactly as an integer.
    numeric = int(match.group("digits"))
    # Read the letter prefix as a separate flag.
    prefix_flag = ACCOUNT_PREFIX_FLAGS[match.group("prefix")]
    # Combine the numeric id and the prefix flag into one exact integer key.
    return numeric * 2 + prefix_flag


# Count every account occurrence in each role before the offline engine run.
def _count_role_occurrences(input_path, chunk_rows):
    # Collect encoded sender ids chunk by chunk to keep the string columns bounded.
    sender_parts = []
    # Collect encoded recipient ids chunk by chunk too.
    recipient_parts = []
    # Read only the two id columns, as required by the pruning pre-pass.
    reader = pd.read_csv(
        input_path,
        usecols=["nameOrig", "nameDest"],
        chunksize=int(chunk_rows),
    )
    # Process each id chunk.
    for chunk in reader:
        # Encode the sender ids for this chunk.
        sender_parts.append(_encode_id_block(chunk["nameOrig"]))
        # Encode the recipient ids for this chunk.
        recipient_parts.append(_encode_id_block(chunk["nameDest"]))
    # Concatenate the encoded sender ids into one int64 array.
    sender_ids = (
        np.concatenate(sender_parts)
        if sender_parts
        else np.empty(0, dtype=np.int64)
    )
    # Concatenate the encoded recipient ids into one int64 array.
    recipient_ids = (
        np.concatenate(recipient_parts)
        if recipient_parts
        else np.empty(0, dtype=np.int64)
    )
    # Count exact sender occurrences with numpy unique.
    unique_senders, sender_counts = np.unique(sender_ids, return_counts=True)
    # Count exact recipient occurrences with numpy unique.
    unique_recipients, recipient_counts = np.unique(
        recipient_ids, return_counts=True
    )
    # Keep only senders that occur at least twice in the sender role.
    repeated_senders = sender_counts >= 2
    # Keep only recipients that occur at least twice in the recipient role.
    repeated_recipients = recipient_counts >= 2
    # Build the sender keep set for the engine.
    keep_senders = set(unique_senders[repeated_senders].tolist())
    # Build the recipient keep set for the engine.
    keep_recipients = set(unique_recipients[repeated_recipients].tolist())
    # Build the remaining sender counters used to free state after the last use.
    sender_remaining = {
        int(account_id): int(count)
        for account_id, count in zip(
            unique_senders[repeated_senders],
            sender_counts[repeated_senders],
        )
    }
    # Build the remaining recipient counters used to free state after the last use.
    recipient_remaining = {
        int(account_id): int(count)
        for account_id, count in zip(
            unique_recipients[repeated_recipients],
            recipient_counts[repeated_recipients],
        )
    }
    # Summarise the pre-pass for progress output and the status file.
    stats = {
        "raw_rows": int(sender_ids.size),
        "unique_senders": int(unique_senders.size),
        "repeat_senders": int(keep_senders.__len__()),
        "unique_recipients": int(unique_recipients.size),
        "repeat_recipients": int(keep_recipients.__len__()),
    }
    # Return the pruning arguments and the summary statistics.
    return (
        keep_senders,
        keep_recipients,
        sender_remaining,
        recipient_remaining,
        stats,
    )


# Read current process memory in MB, using psutil, resource, or the Windows API.
def _process_memory_mb():
    # Prefer psutil when it is installed.
    try:
        # Import lazily so the dependency stays optional.
        import psutil

        # Return resident set size in megabytes.
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        # Fall through to the standard-library and platform options.
        pass
    # Use resource on platforms that provide it, such as Linux.
    try:
        # Import lazily because Windows does not ship this module.
        import resource

        # Read the process peak resident size.
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Convert macOS bytes or Linux kilobytes to megabytes.
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        # Return the converted value.
        return float(usage) / divisor
    except Exception:
        # Fall through to the Windows API fallback.
        pass
    # Use the Windows process-memory API when no portable option exists.
    try:
        # Import ctypes only on the fallback path.
        import ctypes
        from ctypes import wintypes

        # Describe the fields returned by GetProcessMemoryInfo.
        class _ProcessMemoryCounters(ctypes.Structure):
            # Match the Windows PROCESS_MEMORY_COUNTERS layout.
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

        # Load the process-status library with explicit ctypes signatures.
        psapi = ctypes.WinDLL("psapi.dll")
        # Declare the memory query return type and argument types.
        get_memory_info = psapi.GetProcessMemoryInfo
        # Pass a handle, a pointer to the counters, and the structure size.
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        # The Windows API returns a nonzero BOOL on success.
        get_memory_info.restype = wintypes.BOOL
        # Load the kernel library so the current-process handle is not truncated.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Declare the current-process handle type.
        get_current_process = kernel32.GetCurrentProcess
        # A HANDLE must be returned as a full pointer-sized value.
        get_current_process.restype = wintypes.HANDLE
        # Allocate the result structure and set its size field.
        counters = _ProcessMemoryCounters()
        # Pass the structure size as required by the API.
        counters.cb = ctypes.sizeof(counters)
        # Query the current process working set.
        succeeded = get_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        )
        # Fail the fallback when the Windows call did not succeed.
        if not succeeded:
            # Raise into the outer handler so the caller receives NaN.
            raise OSError("GetProcessMemoryInfo failed")
        # Return working-set memory in megabytes.
        return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        # Return NaN when no memory source is available.
        return float("nan")


# Write the optional start/end status file for a long offline run.
def _write_status(status_json, payload):
    # Do nothing when the caller did not request a status file.
    if not status_json:
        # Leave the filesystem untouched.
        return
    # Resolve the status path.
    status_path = Path(status_json)
    # Create the parent directory when needed.
    status_path.parent.mkdir(parents=True, exist_ok=True)
    # Write the status as readable JSON.
    with status_path.open("w", encoding="utf-8") as handle:
        # Serialise the payload deterministically.
        json.dump(payload, handle, indent=2, sort_keys=True)
        # End the file with a newline.
        handle.write("\n")


# Write layer rows incrementally so a large input never needs one giant DataFrame.
class _LayerWriter:
    # Remember the target path, columns, and whether the header is already written.
    def __init__(self, path, columns, dtypes) -> None:
        # Store the CSV path for this layer.
        self.path = path
        # Store the ordered feature columns for this layer.
        self.columns = columns
        # Store the intended dtype for each feature column.
        self.dtypes = dtypes
        # Track whether the header has been written.
        self._header_written = False
        # Count how many data rows this layer received.
        self.row_count = 0

    # Append one chunk of rows for this layer.
    def write(self, rows) -> None:
        # Do nothing when this chunk produced no rows for the layer.
        if not rows:
            # Return early so an empty chunk does not create a stray file.
            return
        # Build a frame with the key column followed by the layer feature columns.
        frame = pd.DataFrame(rows, columns=["event_sequence"] + self.columns)
        # Cast every feature column to its declared dtype from the manifest.
        for column_name, dtype_name in self.dtypes.items():
            # Apply the declared dtype to this feature column.
            frame[column_name] = frame[column_name].astype(dtype_name)
        # Write the frame, using append mode after the first chunk.
        frame.to_csv(
            self.path,
            mode="a" if self._header_written else "w",
            header=not self._header_written,
            index=False,
        )
        # Remember that later chunks must append without repeating the header.
        self._header_written = True
        # Count the data rows written for this layer.
        self.row_count += len(rows)

    # Ensure a layer file exists even when no row was emitted.
    def finalize(self) -> None:
        # Write a header-only file when the whole input produced no rows for this layer.
        if not self._header_written:
            # Build an empty frame with the same key and feature columns.
            frame = pd.DataFrame(columns=["event_sequence"] + self.columns)
            # Write the empty frame with its header.
            frame.to_csv(self.path, mode="w", header=True, index=False)
            # Remember that the header now exists.
            self._header_written = True


# Build the event dict expected by the engine from one CSV row.
def _event_from_row(row, event_sequence: int, encode_ids: bool = False):
    # Encode the sender id only for the pruning path, which passes integer keep sets.
    name_orig = _encode_account_id(row.nameOrig) if encode_ids else str(row.nameOrig)
    # Encode the recipient id only for the pruning path, which passes integer keep sets.
    name_dest = _encode_account_id(row.nameDest) if encode_ids else str(row.nameDest)
    # Return only the six allowed engine fields so labels and balances never enter the engine.
    return {
        "step": int(row.step),
        "event_sequence": int(event_sequence),
        "nameOrig": name_orig,
        "nameDest": name_dest,
        "type": str(row.type),
        "amount": float(row.amount),
    }


# Run the engine over a CSV and write the four layer tables plus the manifest.
def build_feature_tables(
    input_path,
    model: str,
    output_dir,
    chunk_rows: int = 100000,
    prune_state: bool = False,
    progress_every=None,
    status_json=None,
):
    # Normalise the model label so lower-case CLI input works too.
    model_name = str(model).upper()
    # Reject any model other than the two named in the feature spec.
    if model_name not in {"A", "B"}:
        # Name the supported models in the error.
        raise ValueError(f"model must be 'A' or 'B', got {model!r}")
    # Reject a non-positive chunk size before reading.
    if int(chunk_rows) <= 0:
        # Explain the chunk-size requirement.
        raise ValueError("chunk_rows must be a positive integer")
    # Normalise the optional progress interval.
    progress_every = int(progress_every) if progress_every else None
    # Resolve the input path once.
    input_path = Path(input_path)
    # Create the output directory if it does not exist yet.
    output_path = Path(output_dir)
    # Make the directory tree for all output files.
    output_path.mkdir(parents=True, exist_ok=True)
    # Start the runtime clock before the pre-pass and the main read.
    start_time = time.perf_counter()
    # Record the start timestamp for the status file.
    started_at = datetime.now(timezone.utc).isoformat()
    # Build the status payload shared by the start and end writes.
    status_payload = {
        "status": "running",
        "started_at": started_at,
        "command": " ".join(sys.argv),
        "input": str(input_path),
        "model": model_name,
        "output_dir": str(output_path),
        "chunk_rows": int(chunk_rows),
        "prune_state": bool(prune_state),
        "prune_state_effective": bool(prune_state),
        "progress_every": progress_every,
        "pid": os.getpid(),
    }
    # Write the start status before doing any long work.
    _write_status(status_json, status_payload)
    # Prepare the optional pruning arguments for the engine.
    keep_senders = None
    # Prepare the optional recipient pruning set.
    keep_recipients = None
    # Prepare the optional sender remaining counters.
    sender_remaining = None
    # Prepare the optional recipient remaining counters.
    recipient_remaining = None
    # Keep the pre-pass summary for the final status.
    prepass_stats = None
    # Run the look-ahead pre-pass only when exact offline pruning was requested.
    if prune_state:
        # Count every sender and recipient occurrence using only the id columns.
        (
            keep_senders,
            keep_recipients,
            sender_remaining,
            recipient_remaining,
            prepass_stats,
        ) = _count_role_occurrences(input_path, chunk_rows)
        # Report the pre-pass result so long runs show why state can be pruned.
        print(
            "prune pre-pass: "
            f"rows={prepass_stats['raw_rows']:,} "
            f"senders_repeat={prepass_stats['repeat_senders']:,}"
            f"/{prepass_stats['unique_senders']:,} "
            f"recipients_repeat={prepass_stats['repeat_recipients']:,}"
            f"/{prepass_stats['unique_recipients']:,}",
            flush=True,
        )
        # Store the pre-pass summary in the status payload.
        status_payload["prepass"] = prepass_stats
    # Choose the columns to read, adding event_sequence only for Model B.
    read_columns = ["step", "type", "amount", "nameOrig", "nameDest"]
    # Model B already supplies event_sequence in the file.
    if model_name == "B":
        # Ask pandas to read the provided event order column.
        read_columns.append("event_sequence")
    # Create one incremental writer per layer.
    writers = {
        layer: _LayerWriter(
            output_path / f"{layer}.csv",
            LAYER_FEATURE_COLUMNS[layer],
            LAYER_DTYPES[layer],
        )
        for layer in LAYER_NAMES
    }
    # Feed rows through one engine so state persists across every chunk.
    engine = StateEngine(
        keep_senders=keep_senders,
        keep_recipients=keep_recipients,
        sender_remaining=sender_remaining,
        recipient_remaining=recipient_remaining,
    )
    # Track the raw row offset across chunks for Model A event_sequence values.
    row_offset = 0
    # Count the emitted rows for the final status and the emission check.
    emitted_rows = 0
    # Count emitted rows by transaction type.
    emitted_type_counts = {}
    # Track the peak sampled process memory in megabytes.
    peak_memory_mb = 0.0
    # Track the next progress threshold.
    next_progress = progress_every
    # Read the input in bounded chunks.
    reader = pd.read_csv(input_path, usecols=read_columns, chunksize=int(chunk_rows))
    # Process each chunk in file order.
    for chunk in reader:
        # Count the rows in this chunk before iterating.
        chunk_row_count = len(chunk)
        # Read Model B event_sequence values once so iteration stays simple.
        if model_name == "B":
            # Copy the provided event order values for this chunk.
            sequence_values = chunk["event_sequence"].to_numpy()
        else:
            # Model A has no event_sequence column, so use None as a marker.
            sequence_values = None
        # Start empty row buffers for every layer.
        layer_rows = {layer: [] for layer in LAYER_NAMES}
        # Iterate the selected columns row by row because the engine is event-based.
        for index, row in enumerate(chunk.itertuples(index=False)):
            # Derive Model A event_sequence from the 0-based raw row number.
            if model_name == "A":
                # Offset by all rows read before this chunk.
                event_sequence = row_offset + index
            else:
                # Use the event_sequence supplied by synthetic_ato.
                event_sequence = int(sequence_values[index])
            # Build the six-field event and run the engine before any emission filter.
            features = engine.process_event(
                _event_from_row(row, event_sequence, encode_ids=bool(prune_state))
            )
            # Model A keeps state for every row but emits only TRANSFER and CASH_OUT.
            if model_name == "A" and str(row.type) not in MODEL_A_EMITTED_TYPES:
                # Skip emission while keeping the state update done by process_event.
                continue
            # Count this emitted row and its type for the status file.
            emitted_rows += 1
            # Read the transaction type once for the type counter.
            emitted_type = str(row.type)
            # Increment the emitted count for this type.
            emitted_type_counts[emitted_type] = (
                emitted_type_counts.get(emitted_type, 0) + 1
            )
            # Add this event to its row in every layer.
            for layer in LAYER_NAMES:
                # Build the row as the key followed by the layer columns in order.
                layer_rows[layer].append(
                    [event_sequence]
                    + [
                        features[column_name]
                        for column_name in LAYER_FEATURE_COLUMNS[layer]
                    ]
                )
        # Write this chunk's rows for every layer.
        for layer in LAYER_NAMES:
            # Append the buffered layer rows to the layer CSV.
            writers[layer].write(layer_rows[layer])
        # Advance the raw row offset for the next chunk.
        row_offset += chunk_row_count
        # Sample process memory once per chunk so the peak is tracked cheaply.
        memory_mb = _process_memory_mb()
        # Update the peak when the sampler returned a finite value.
        if np.isfinite(memory_mb):
            # Keep the largest sampled value.
            peak_memory_mb = max(peak_memory_mb, memory_mb)
        # Print the requested progress lines as row thresholds are crossed.
        while next_progress is not None and row_offset >= next_progress:
            # Compute the elapsed seconds so far.
            elapsed = time.perf_counter() - start_time
            # Print one actionable progress line with elapsed time and memory.
            print(
                f"progress: rows={next_progress:,} "
                f"elapsed={elapsed:,.2f}s "
                f"memory={memory_mb:,.1f}MB "
                f"emitted={emitted_rows:,}",
                flush=True,
            )
            # Advance to the next threshold.
            next_progress += progress_every
    # Verify the pre-pass row count matches the main read when pruning was used.
    if prune_state:
        # Require the two passes to agree so the counters are exact.
        if row_offset != prepass_stats["raw_rows"]:
            # Fail loudly instead of freeing state at the wrong occurrence.
            raise RuntimeError(
                "pre-pass row count does not match the main read: "
                f"{prepass_stats['raw_rows']} vs {row_offset}"
            )
    # Make sure every layer file exists even when no row was emitted.
    for writer in writers.values():
        # Write a header-only file if needed.
        writer.finalize()
    # Write the manifest with one row per feature column.
    manifest_frame = pd.DataFrame(FEATURE_SPECS, columns=list(MANIFEST_COLUMNS))
    # Store the manifest beside the layer tables.
    manifest_path = output_path / "manifest.csv"
    # Write the manifest without an index.
    manifest_frame.to_csv(manifest_path, index=False)
    # Compute the final runtime.
    elapsed_seconds = time.perf_counter() - start_time
    # Sample memory once more so a late peak is included.
    final_memory_mb = _process_memory_mb()
    # Update the peak when the final sample is finite.
    if np.isfinite(final_memory_mb):
        # Keep the largest sampled value.
        peak_memory_mb = max(peak_memory_mb, final_memory_mb)
    # Mark the run complete and record its final measurements.
    status_payload.update(
        {
            "status": "completed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_seconds,
            "rows_read": int(row_offset),
            "emitted_rows": int(emitted_rows),
            "emitted_type_counts": dict(sorted(emitted_type_counts.items())),
            "layer_rows": {
                layer: int(writer.row_count) for layer, writer in writers.items()
            },
            "peak_memory_mb": float(peak_memory_mb),
        }
    )
    # Write the end status after every output file is complete.
    _write_status(status_json, status_payload)
    # Return the output paths so callers and tests can read them.
    return {
        **{layer: output_path / f"{layer}.csv" for layer in LAYER_NAMES},
        "manifest": manifest_path,
    }


# Parse the command-line interface for the chunked feature builder.
def _parse_args(argv=None):
    # Create the argument parser with the module purpose.
    parser = argparse.ArgumentParser(
        description="Build M1-M4 feature tables with the stateful feature engine."
    )
    # Require the input transaction CSV.
    parser.add_argument("--input", required=True, help="Input transaction CSV path.")
    # Require the model label so emission rules are explicit.
    parser.add_argument(
        "--model",
        required=True,
        type=str.upper,
        choices=["A", "B"],
        help="A keeps all state and emits TRANSFER/CASH_OUT; B emits all rows.",
    )
    # Require the output directory for the layer tables and manifest.
    parser.add_argument(
        "--output-dir", required=True, help="Directory for layer CSVs and manifest.csv."
    )
    # Bound the chunk size so memory stays controlled on large inputs.
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=100000,
        help="Rows per read chunk (default 100000).",
    )
    # Enable the exact offline look-ahead pruning path.
    parser.add_argument(
        "--prune-state",
        action="store_true",
        help=(
            "Offline only: count occurrences first and keep state only for "
            "accounts seen again in the same role."
        ),
    )
    # Print progress lines at this row interval; zero disables them.
    parser.add_argument(
        "--progress-every",
        type=int,
        default=250000,
        help="Print a progress line every N rows (default 250000; 0 disables).",
    )
    # Write a start/end JSON status file for long runs.
    parser.add_argument(
        "--status-json",
        default=None,
        help="Optional path for a start/end run status JSON file.",
    )
    # Return the parsed options.
    return parser.parse_args(argv)


# Provide the console entry point.
def main(argv=None) -> None:
    # Parse the command-line options.
    args = _parse_args(argv)
    # Run the chunked feature build.
    build_feature_tables(
        input_path=args.input,
        model=args.model,
        output_dir=args.output_dir,
        chunk_rows=args.chunk_rows,
        prune_state=args.prune_state,
        progress_every=args.progress_every,
        status_json=args.status_json,
    )


# Run the CLI only when this module is executed directly.
if __name__ == "__main__":
    # Start the command-line workflow.
    main()
