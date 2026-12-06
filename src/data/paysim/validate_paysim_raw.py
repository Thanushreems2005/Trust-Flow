# Purpose: Inspect and verify the original PaySim CSV without writing files.
# Inputs: Optional CSV path and optional chunk size.
# Outputs: Printed reports or dictionaries containing schema and audit results.
# How to run: python -m src.data.paysim.validate_paysim_raw
# Used by: developers checking the raw dataset and tests/test_paysim_data_analysis.py.

"""Dataset inspection and integrity checks for the original PaySim CSV."""

# Import path handling for the direct-script import fallback.
from pathlib import Path
# Import sys so direct execution can add the repository root to the import path.
import sys
# Import typing helpers for readable return contracts.
from typing import Any

# Import pandas because the checks read CSV data as DataFrames.
import pandas as pd

# Use a relative import when this file is imported as part of the package.
if __package__:
    # Import the shared path and chunk helpers from the package.
    from .paysim_io import dataset_path, iter_dataset_chunks
# Fall back to an absolute import when the file is run directly.
else:
    # Add the repository root so the src package can be imported.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    # Import the shared helpers using the full package path.
    from src.data.paysim.paysim_io import dataset_path, iter_dataset_chunks


# Define a helper that reads a small preview of the dataset.
def inspect_dataset(path: str | Path | None = None, sample_rows: int = 5) -> dict[str, Any]:
    """Return schema, a small preview, and pandas dtypes without loading all rows."""
    # Resolve the source file before reading it.
    source = dataset_path(path)
    # Fail clearly when the dataset is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"PaySim dataset not found: {source}")
    # Read only a few rows because this inspection should stay cheap.
    sample = pd.read_csv(source, nrows=sample_rows)
    # Return the schema information needed for a quick visual check.
    return {
        # Keep the column names in their original order.
        "columns": sample.columns.tolist(),
        # Keep a small preview for printing.
        "sample": sample,
        # Keep pandas types so date-like or numeric fields are visible.
        "dtypes": sample.dtypes,
    }


# Define a helper that checks basic file facts and counts every record.
def verify_dataset(path: str | Path | None = None) -> dict[str, Any]:
    """Check file existence and report its byte size, header, and record count."""
    # Resolve the source file before checking it.
    source = dataset_path(path)
    # Fail clearly when the dataset is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    # Read only the header because the full row count is computed in chunks.
    header = pd.read_csv(source, nrows=0).columns.tolist()
    # Start the record counter at zero.
    total_records = 0
    # Stream the file so the full dataset is never held in memory.
    for chunk in iter_dataset_chunks(path=source, columns=header):
        # Add the number of rows in this batch to the running total.
        total_records += len(chunk)

    # Return the basic facts needed to confirm the raw file is usable.
    return {
        # Keep the resolved path for the report.
        "path": source,
        # Report the file size in bytes.
        "file_size_bytes": source.stat().st_size,
        # Report how many columns the file contains.
        "column_count": len(header),
        # Keep the header names for comparison with expected PaySim columns.
        "header": header,
        # Report the total number of data rows.
        "total_records": total_records,
    }


# Define the full audit that counts rows, nulls, labels, and step bounds.
def audit_dataset(
    # Accept an optional CSV path for tests or alternate files.
    path: str | Path | None = None,
    # Make the batch size keyword-only.
    *,
    # Use a large default batch size for predictable memory use.
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Count rows, nulls, transaction/fraud labels, and minimum/maximum step.

    Fraud labels retain PaySim's meaning: ``isFraud`` is the dataset's
    transaction-level label, while ``isFlaggedFraud`` is the simulator's
    separate flag. Neither is treated as a verified account-takeover label.
    """
    # Start the row counter at zero.
    total_rows = 0
    # Keep a running null count; it starts empty because no batch has been read.
    missing: pd.Series | None = None
    # Keep running transaction-type counts.
    transaction_types: pd.Series | None = None
    # Keep running `isFraud` counts.
    fraud_counts: pd.Series | None = None
    # Keep running `isFlaggedFraud` counts.
    flagged_counts: pd.Series | None = None
    # Track the smallest step seen so far.
    minimum_step: int | float | None = None
    # Track the largest step seen so far.
    maximum_step: int | float | None = None

    # Stream every column in batches so the audit stays memory-bounded.
    for chunk in iter_dataset_chunks(
        # Pass the requested path through to the shared reader.
        path=path,
        # Read all columns because the audit checks each expected field.
        columns=None,
        # Use the requested batch size.
        chunksize=chunksize,
    ):
        # Add the rows in this batch to the running total.
        total_rows += len(chunk)
        # Count nulls in this batch.
        current_missing = chunk.isna().sum()
        # Merge this batch's null counts into the running totals.
        missing = current_missing if missing is None else missing.add(
            # Add matching null counts and treat missing labels as zero.
            current_missing, fill_value=0
        )

        # Loop over the three categorical columns that need running totals.
        for column, current in (
            # Count each transaction type in this batch.
            ("type", chunk["type"].value_counts()),
            # Count each fraud label value in this batch.
            ("isFraud", chunk["isFraud"].value_counts()),
            # Count each flagged-fraud value in this batch.
            ("isFlaggedFraud", chunk["isFlaggedFraud"].value_counts()),
        ):
            # Store transaction-type totals in their own variable.
            if column == "type":
                # Start the totals or add this batch to the existing totals.
                transaction_types = current if transaction_types is None else (
                    # Add matching labels and treat missing labels as zero.
                    transaction_types.add(current, fill_value=0)
                )
            # Store fraud-label totals in their own variable.
            elif column == "isFraud":
                # Start the totals or add this batch to the existing totals.
                fraud_counts = current if fraud_counts is None else (
                    # Add matching labels and treat missing labels as zero.
                    fraud_counts.add(current, fill_value=0)
                )
            # Store flagged-fraud totals in their own variable.
            else:
                # Start the totals or add this batch to the existing totals.
                flagged_counts = current if flagged_counts is None else (
                    # Add matching labels and treat missing labels as zero.
                    flagged_counts.add(current, fill_value=0)
                )

        # Find the smallest step in this batch.
        chunk_min = chunk["step"].min()
        # Find the largest step in this batch.
        chunk_max = chunk["step"].max()
        # Keep the smallest step seen across all batches.
        minimum_step = chunk_min if minimum_step is None else min(minimum_step, chunk_min)
        # Keep the largest step seen across all batches.
        maximum_step = chunk_max if maximum_step is None else max(maximum_step, chunk_max)

    # Return the audit results in a single dictionary.
    return {
        # Report the total number of data rows.
        "total_rows": total_rows,
        # Report null counts by column.
        "missing_values": missing,
        # Report counts by transaction type.
        "transaction_types": transaction_types,
        # Report counts by `isFraud`.
        "fraud_counts": fraud_counts,
        # Report counts by `isFlaggedFraud`.
        "flagged_counts": flagged_counts,
        # Report the smallest simulation step.
        "minimum_step": minimum_step,
        # Report the largest simulation step.
        "maximum_step": maximum_step,
    }


# Define the entry point that prints the verification and audit reports.
def run_all() -> None:
    """Print dataset verification and audit reports."""
    # Use the standard dataset path for the report.
    source = dataset_path()
    # Fail clearly when the dataset is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"PaySim dataset not found: {source}")
    # Read only the header so the column count can be printed.
    header = pd.read_csv(source, nrows=0).columns.tolist()
    # Run the full audit once and reuse its results.
    audit = audit_dataset()
    # Print a clear section title for verification output.
    print("===== DATASET VERIFICATION =====")
    # Print the file size in megabytes for a quick sanity check.
    print(f"File size (MB): {source.stat().st_size / (1024 * 1024):.2f}")
    # Print the number of columns.
    print("Column count:", len(header))
    # Print the total number of transaction records.
    print("Actual transaction records:", audit["total_rows"])
    # Print the full header list.
    print("Header:", header)
    # Print a clear section title for the audit output.
    print("\n===== PAYSIM DATASET AUDIT =====")
    # Print each audit result with a readable label.
    for name, value in audit.items():
        # Turn snake_case names into a title and show the value below it.
        print(f"{name.replace('_', ' ').title()}:\n{value}")

    # Read a small sample for the preview section.
    inspected = inspect_dataset()
    # Print a title before the sample rows.
    print("\n--- FIRST 5 RECORDS ---")
    # Print the sample rows.
    print(inspected["sample"])
    # Print a title before the data-type output.
    print("\n--- DATA TYPES ---")
    # Print the pandas data types from the sample.
    print(inspected["dtypes"])
    # Print a title before pandas' detailed sample summary.
    print("\n--- DATASET INFORMATION (sample) ---")
    # Ask pandas to print column and memory details for the sample.
    inspected["sample"].info()


# Run the report when this file is executed directly.
if __name__ == "__main__":
    # Start the printed verification and audit report.
    run_all()
