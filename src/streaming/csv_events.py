# Purpose: Read raw event CSVs into the K2 six-field contract using explicit usecols only.
# Inputs: A PaySim or synthetic_ato CSV path; only step, account ids, type, amount, and the supplied sequence are selected.
# Outputs: Validated six-field event dictionaries with a 0-based derived PaySim event_sequence.
# How to run: Imported by the K2 tests and later streaming rounds; no real CSV is opened by this module alone.
# Used by: tests/test_streaming_csv.py and the later K3 step-coverage replay.

# Use pandas for chunked CSV reads with an explicit usecols list.
import pandas as pd

# Import the contract validator so every yielded row is exactly six fields.
from src.streaming.event_contract import validate_event

# Select only the five PaySim source columns; event_sequence is derived as the row index.
PAYSIM_COLUMNS = ("step", "nameOrig", "nameDest", "type", "amount")

# Select only the six synthetic source columns; event_sequence is supplied by that CSV.
SYNTHETIC_COLUMNS = ("step", "event_sequence", "nameOrig", "nameDest", "type", "amount")


# Resolve the explicit usecols tuple for one supported dataset name.
def _columns_for(dataset):
    # Use the PaySim source columns for the raw PaySim dataset.
    if dataset == "paysim":
        # Return the five PaySim columns without event_sequence.
        return PAYSIM_COLUMNS
    # Use the synthetic source columns for the synthetic_ato dataset.
    if dataset == "synthetic_ato":
        # Return the six synthetic columns including the supplied sequence.
        return SYNTHETIC_COLUMNS
    # Reject unknown dataset names instead of guessing a schema.
    raise ValueError(f"unsupported dataset: {dataset!r}")


# Yield validated events from a CSV in chunks while reading only the selected columns.
def iter_csv_events(path, dataset, chunksize=100000):
    # Resolve the explicit usecols for this dataset.
    columns = _columns_for(dataset)
    # Track the global row offset so PaySim sequences stay 0-based across chunks.
    row_offset = 0
    # Keep the chunk reader in a closing context so early generator close releases the CSV file.
    with pd.read_csv(path, usecols=list(columns), chunksize=chunksize) as reader:
        # Read one chunk at a time with the explicit usecols list.
        for chunk in reader:
            # Convert the chunk to row dictionaries once.
            rows = chunk.to_dict("records")
            # Walk each row in chunk order.
            for index, row in enumerate(rows):
                # Build the common six-field event with explicit Python scalar casts.
                event = {
                    "step": int(row["step"]),
                    "event_sequence": (row_offset + index) if dataset == "paysim" else int(row["event_sequence"]),
                    "nameOrig": str(row["nameOrig"]),
                    "nameDest": str(row["nameDest"]),
                    "type": str(row["type"]),
                    "amount": float(row["amount"]),
                }
                # Yield only after the contract accepts the event.
                yield validate_event(event)
            # Advance the global row offset by the chunk length.
            row_offset += len(rows)
