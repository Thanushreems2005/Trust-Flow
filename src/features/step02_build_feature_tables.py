# Purpose: Read a transaction CSV in chunks, run the shared state engine, and write one CSV per feature layer plus a manifest.
# Inputs: --input CSV path, --model A or B, --output-dir directory, and --chunk-rows chunk size.
# Outputs: m1_transaction.csv, m2_velocity.csv, m3_behaviour.csv, m4_graph.csv, and manifest.csv under the output directory.
# How to run: python -m src.features.step02_build_feature_tables --input data/synthetic_ato/synthetic_ato_transactions.csv --model B --output-dir data/features/B --chunk-rows 100000
# Used by: the F2/F3 feature builds and tests/test_features_engine.py.

# Parse command-line options without touching any file.
import argparse

# Resolve output paths with pathlib.
from pathlib import Path

# Read and write CSV chunks with pandas, matching the rest of the data layer.
import pandas as pd

# Import the fixed layer names and manifest columns from the shared config.
from src.features.config import LAYER_NAMES, MANIFEST_COLUMNS, MODEL_A_EMITTED_TYPES

# Import the engine, its ordered feature metadata, and the derived layer columns.
from src.features.step01_state_engine import (
    FEATURE_SPECS,
    LAYER_FEATURE_COLUMNS,
    StateEngine,
)

# Build the intended dtype for every feature so written tables match the manifest.
LAYER_DTYPES = {
    layer: {
        spec[0]: spec[4] for spec in FEATURE_SPECS if spec[1] == layer
    }
    for layer in LAYER_NAMES
}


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
def _event_from_row(row, event_sequence: int):
    # Return only the six allowed engine fields so labels and balances never enter the engine.
    return {
        "step": int(row.step),
        "event_sequence": int(event_sequence),
        "nameOrig": str(row.nameOrig),
        "nameDest": str(row.nameDest),
        "type": str(row.type),
        "amount": float(row.amount),
    }


# Run the engine over a CSV and write the four layer tables plus the manifest.
def build_feature_tables(input_path, model: str, output_dir, chunk_rows: int = 100000):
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
    # Resolve the input path once.
    input_path = Path(input_path)
    # Create the output directory if it does not exist yet.
    output_path = Path(output_dir)
    # Make the directory tree for all output files.
    output_path.mkdir(parents=True, exist_ok=True)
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
    engine = StateEngine()
    # Track the raw row offset across chunks for Model A event_sequence values.
    row_offset = 0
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
            features = engine.process_event(_event_from_row(row, event_sequence))
            # Model A keeps state for every row but emits only TRANSFER and CASH_OUT.
            if model_name == "A" and str(row.type) not in MODEL_A_EMITTED_TYPES:
                # Skip emission while keeping the state update done by process_event.
                continue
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
    )


# Run the CLI only when this module is executed directly.
if __name__ == "__main__":
    # Start the command-line workflow.
    main()
