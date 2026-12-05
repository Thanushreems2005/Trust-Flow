"""Dataset inspection and integrity checks for the original PaySim CSV."""

from pathlib import Path
import sys
from typing import Any

import pandas as pd

if __package__:
    from .paysim_io import dataset_path, iter_dataset_chunks
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.data.consolidated.paysim_io import dataset_path, iter_dataset_chunks


def inspect_dataset(path: str | Path | None = None, sample_rows: int = 5) -> dict[str, Any]:
    """Return schema, a small preview, and pandas dtypes without loading all rows."""
    source = dataset_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"PaySim dataset not found: {source}")
    sample = pd.read_csv(source, nrows=sample_rows)
    return {
        "columns": sample.columns.tolist(),
        "sample": sample,
        "dtypes": sample.dtypes,
    }


def verify_dataset(path: str | Path | None = None) -> dict[str, Any]:
    """Check file existence and report its byte size, header, and record count."""
    source = dataset_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"PaySim dataset not found: {source}")

    header = pd.read_csv(source, nrows=0).columns.tolist()
    total_records = 0
    for chunk in iter_dataset_chunks(path=source, columns=header):
        total_records += len(chunk)

    return {
        "path": source,
        "file_size_bytes": source.stat().st_size,
        "column_count": len(header),
        "header": header,
        "total_records": total_records,
    }


def audit_dataset(
    path: str | Path | None = None,
    *,
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Count rows, nulls, transaction/fraud labels, and minimum/maximum step.

    Fraud labels retain PaySim's meaning: ``isFraud`` is the dataset's
    transaction-level label, while ``isFlaggedFraud`` is the simulator's
    separate flag. Neither is treated as a verified account-takeover label.
    """
    total_rows = 0
    missing: pd.Series | None = None
    transaction_types: pd.Series | None = None
    fraud_counts: pd.Series | None = None
    flagged_counts: pd.Series | None = None
    minimum_step: int | float | None = None
    maximum_step: int | float | None = None

    for chunk in iter_dataset_chunks(
        path=path,
        columns=None,
        chunksize=chunksize,
    ):
        total_rows += len(chunk)
        current_missing = chunk.isna().sum()
        missing = current_missing if missing is None else missing.add(
            current_missing, fill_value=0
        )

        for column, current in (
            ("type", chunk["type"].value_counts()),
            ("isFraud", chunk["isFraud"].value_counts()),
            ("isFlaggedFraud", chunk["isFlaggedFraud"].value_counts()),
        ):
            if column == "type":
                transaction_types = current if transaction_types is None else (
                    transaction_types.add(current, fill_value=0)
                )
            elif column == "isFraud":
                fraud_counts = current if fraud_counts is None else (
                    fraud_counts.add(current, fill_value=0)
                )
            else:
                flagged_counts = current if flagged_counts is None else (
                    flagged_counts.add(current, fill_value=0)
                )

        chunk_min = chunk["step"].min()
        chunk_max = chunk["step"].max()
        minimum_step = chunk_min if minimum_step is None else min(minimum_step, chunk_min)
        maximum_step = chunk_max if maximum_step is None else max(maximum_step, chunk_max)

    return {
        "total_rows": total_rows,
        "missing_values": missing,
        "transaction_types": transaction_types,
        "fraud_counts": fraud_counts,
        "flagged_counts": flagged_counts,
        "minimum_step": minimum_step,
        "maximum_step": maximum_step,
    }


def run_all() -> None:
    """Print dataset verification and audit reports."""
    source = dataset_path()
    if not source.is_file():
        raise FileNotFoundError(f"PaySim dataset not found: {source}")
    header = pd.read_csv(source, nrows=0).columns.tolist()
    audit = audit_dataset()
    print("===== DATASET VERIFICATION =====")
    print(f"File size (MB): {source.stat().st_size / (1024 * 1024):.2f}")
    print("Column count:", len(header))
    print("Actual transaction records:", audit["total_rows"])
    print("Header:", header)
    print("\n===== PAYSIM DATASET AUDIT =====")
    for name, value in audit.items():
        print(f"{name.replace('_', ' ').title()}:\n{value}")

    inspected = inspect_dataset()
    print("\n--- FIRST 5 RECORDS ---")
    print(inspected["sample"])
    print("\n--- DATA TYPES ---")
    print(inspected["dtypes"])
    print("\n--- DATASET INFORMATION (sample) ---")
    inspected["sample"].info()


if __name__ == "__main__":
    run_all()
