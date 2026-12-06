"""Shared, column-selective access to the PaySim CSV dataset."""

from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd


DATASET_NAME = "PS_20174392719_1491204439457_log.csv"


def project_root() -> Path:
    """Return the repository root, independent of the current working directory."""
    return Path(__file__).resolve().parents[3]


def dataset_path(path: str | Path | None = None) -> Path:
    """Resolve an explicit path or the project's standard raw PaySim path."""
    if path is not None:
        return Path(path).expanduser().resolve()
    return project_root() / "data" / "raw" / DATASET_NAME


def iter_dataset_chunks(
    columns: Sequence[str] | None = None,
    *,
    path: str | Path | None = None,
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Yield selected CSV columns in bounded-size batches.

    Selecting columns and using batches avoids reading unused fields or the
    entire 6-million-row dataset into memory. PaySim account identifiers stay
    strings so their original IDs are preserved.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")

    source = dataset_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    dtype = {
        column: str
        for column in ("nameOrig", "nameDest")
        if columns is None or column in columns
    }

    yield from pd.read_csv(
        source,
        usecols=list(columns) if columns is not None else None,
        chunksize=chunksize,
        dtype=dtype or None,
    )


def load_dataset(
    columns: Sequence[str] | None = None,
    *,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Load selected columns once as a DataFrame for an individual analysis.

    Use :func:`iter_dataset_chunks` for analyses that need a bounded-memory
    scan. This convenience function is useful for interactive, single-analysis
    work and keeps the original dataset untouched.
    """
    source = dataset_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    dtype = {
        column: str
        for column in ("nameOrig", "nameDest")
        if columns is None or column in columns
    }
    return pd.read_csv(
        source,
        usecols=list(columns) if columns is not None else None,
        dtype=dtype or None,
    )
