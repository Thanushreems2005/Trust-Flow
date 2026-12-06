# Purpose: Provide one shared way to find and read the raw PaySim CSV.
# Inputs: Optional column names, optional CSV path, and chunk size.
# Outputs: Paths, in-memory DataFrames, or chunk iterators; no files are written.
# How to run: Import this module from the PaySim analysis modules.
# Used by: src/data/paysim modules and tests/test_paysim_data_analysis.py.

"""Shared, column-selective access to the PaySim CSV dataset."""

# Import path handling for stable file locations.
from pathlib import Path
# Import typing helpers so function contracts are clear.
from typing import Iterator, Sequence

# Import pandas because the project reads CSV data as DataFrames.
import pandas as pd


# Keep the raw dataset name in one place so every caller uses the same file.
DATASET_NAME = "PS_20174392719_1491204439457_log.csv"


# Define a helper that locates the repository root from this file.
def project_root() -> Path:
    """Return the repository root, independent of the current working directory."""
    # Walk up three levels because this file sits under src/data/paysim.
    return Path(__file__).resolve().parents[3]


# Define a helper that resolves the dataset path.
def dataset_path(path: str | Path | None = None) -> Path:
    """Resolve an explicit path or the project's standard raw PaySim path."""
    # Prefer a caller-supplied path so tests and experiments can use other files.
    if path is not None:
        # Expand user shortcuts and resolve the path to an absolute location.
        return Path(path).expanduser().resolve()
    # Fall back to the project's standard raw dataset location.
    return project_root() / "data" / "raw" / DATASET_NAME


# Define a generator for reading large CSV files in bounded batches.
def iter_dataset_chunks(
    # Accept optional columns so callers avoid loading unneeded fields.
    columns: Sequence[str] | None = None,
    # Make the remaining options keyword-only to keep calls readable.
    *,
    # Accept an optional path for tests or alternate datasets.
    path: str | Path | None = None,
    # Use a large default batch size that keeps memory use predictable.
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Yield selected CSV columns in bounded-size batches.

    Selecting columns and using batches avoids reading unused fields or the
    entire 6-million-row dataset into memory. PaySim account identifiers stay
    strings so their original IDs are preserved.
    """
    # Reject invalid batch sizes early so pandas cannot fail in a confusing way.
    if chunksize <= 0:
        # Raise a clear error for a non-positive chunk size.
        raise ValueError("chunksize must be a positive integer")

    # Resolve the source file once for all later checks.
    source = dataset_path(path)
    # Fail clearly when the raw dataset is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    # Keep account IDs as strings so leading letters and zeros are not changed.
    dtype = {
        # Map each account column to the string type.
        column: str
        # Only include account columns that are being read.
        for column in ("nameOrig", "nameDest")
        # Skip a column when the caller selected other columns.
        if columns is None or column in columns
    }

    # Let pandas stream the file and yield one DataFrame per batch.
    yield from pd.read_csv(
        # Read from the resolved dataset path.
        source,
        # Read only requested columns when the caller provided a list.
        usecols=list(columns) if columns is not None else None,
        # Yield batches of the requested size.
        chunksize=chunksize,
        # Apply the string mapping only when at least one account column is read.
        dtype=dtype or None,
    )


# Define a convenience loader for analyses that can fit in memory.
def load_dataset(
    # Accept optional columns to reduce memory use.
    columns: Sequence[str] | None = None,
    # Make the path keyword-only so the call is explicit.
    *,
    # Accept an optional path for tests or alternate datasets.
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Load selected columns once as a DataFrame for an individual analysis.

    Use :func:`iter_dataset_chunks` for analyses that need a bounded-memory
    scan. This convenience function is useful for interactive, single-analysis
    work and keeps the original dataset untouched.
    """
    # Resolve the source file once before loading it.
    source = dataset_path(path)
    # Fail clearly when the raw dataset is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    # Keep account IDs as strings so their original values are preserved.
    dtype = {
        # Map each account column to the string type.
        column: str
        # Only include account columns that are being read.
        for column in ("nameOrig", "nameDest")
        # Skip a column when the caller selected other columns.
        if columns is None or column in columns
    }
    # Load the selected columns into one DataFrame and leave the source untouched.
    return pd.read_csv(
        # Read from the resolved dataset path.
        source,
        # Read only requested columns when the caller provided a list.
        usecols=list(columns) if columns is not None else None,
        # Apply the string mapping only when at least one account column is read.
        dtype=dtype or None,
    )
