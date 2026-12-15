# Purpose: Audit the IEEE-CIS training files and write docs/ieee-cis-audit.md.
# Inputs: data/external/ieee_cis/train_transaction.csv and train_identity.csv.
# Outputs: A Markdown audit report plus in-memory audit dictionaries.
# How to run: python -m src.data.ieee_cis.audit_ieee_cis
# Used by: the Round I1 data audit and later IEEE-CIS validation work.

# Import hashlib so file hashes stream without loading whole files.
import hashlib

# Import sys so direct execution can add the repository root to the import path.
import sys

# Resolve default input and output paths with pathlib.
from pathlib import Path

# Import typing helpers for readable return contracts.
from typing import Any

# Import pandas because the audit reads and groups CSV data.
import pandas as pd

# Use a relative import when this file is imported as part of the package.
if __package__:
    # Import nothing extra when the package context already works.
    pass
# Fall back to an absolute path setup when the file is run directly.
else:
    # Add the repository root so the src package can be imported.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# Freeze the default transaction file path.
TRANSACTION_FILE = Path("data/external/ieee_cis/train_transaction.csv")

# Freeze the default identity file path.
IDENTITY_FILE = Path("data/external/ieee_cis/train_identity.csv")

# Freeze the default Markdown report path.
REPORT_FILE = Path("docs/ieee-cis-audit.md")

# Use the required seventy percent training share of the time span.
TRAIN_SHARE = 0.70

# Use the required fifteen percent validation share of the time span.
VALIDATION_SHARE = 0.15

# Require five strictly earlier same-key rows for history coverage.
MIN_PRIOR = 5

# Treat a key with fewer unique values as too coarse to be useful.
MIN_UNIQUE_KEYS = 100

# Treat a key whose largest group exceeds this share as trivially huge.
MAX_GROUP_SHARE = 0.05

# Define one week in seconds because TransactionDT is in seconds.
WEEK_SECONDS = 7 * 24 * 60 * 60

# Define one day in seconds for readable day conversions.
DAY_SECONDS = 24 * 60 * 60

# List the transaction column groups required by the audit brief.
TRANSACTION_GROUPS = {
    # Group the transaction amount on its own.
    "TransactionAmt": ["TransactionAmt"],
    # Group the product code on its own.
    "ProductCD": ["ProductCD"],
    # Group the six card columns together.
    "card1-6": ["card1", "card2", "card3", "card4", "card5", "card6"],
    # Group the two address columns together.
    "addr1-2": ["addr1", "addr2"],
    # Group the two distance columns together.
    "dist": ["dist1", "dist2"],
    # Group the purchaser and recipient email domains together.
    "P_/R_emaildomain": ["P_emaildomain", "R_emaildomain"],
    # Build the C counter group from C1 through C14.
    "C1-C14": [f"C{index}" for index in range(1, 15)],
    # Build the D timedelta group from D1 through D15.
    "D1-D15": [f"D{index}" for index in range(1, 16)],
    # Build the M match group from M1 through M9.
    "M1-M9": [f"M{index}" for index in range(1, 10)],
    # Build the V Vesta group from V1 through V339.
    "V1-V339": [f"V{index}" for index in range(1, 340)],
}


# Hash a file in fixed-size blocks so memory use stays bounded.
def sha256_file(path: str | Path, chunk_size: int = 1_048_576) -> str:
    """Return the SHA-256 hex digest for one file."""
    # Create the running digest object.
    digest = hashlib.sha256()
    # Open the file in binary mode so bytes are hashed exactly.
    with Path(path).open("rb") as handle:
        # Read blocks until the reader returns an empty block.
        for block in iter(lambda: handle.read(chunk_size), b""):
            # Add each block to the running digest.
            digest.update(block)
    # Return the final hexadecimal digest.
    return digest.hexdigest()


# Scan a CSV once for row count, header, and per-column missing counts.
def scan_table(path: str | Path, chunksize: int = 25_000) -> dict[str, Any]:
    """Return row count, header, and missing counts for one CSV file."""
    # Resolve the input path once.
    source = Path(path)
    # Fail clearly when the file is missing.
    if not source.is_file():
        # Report the exact path that could not be found.
        raise FileNotFoundError(f"IEEE-CIS file not found: {source}")
    # Read only the header first so column names are known.
    header = pd.read_csv(source, nrows=0).columns.tolist()
    # Start the row counter at zero.
    rows = 0
    # Keep the running missing-count series empty until the first chunk.
    missing: pd.Series | None = None
    # Stream the file in bounded chunks.
    for chunk in pd.read_csv(source, chunksize=chunksize, low_memory=False):
        # Add this chunk's rows to the running total.
        rows += len(chunk)
        # Count missing cells in this chunk.
        current = chunk.isna().sum()
        # Start the running counts or add this chunk's counts.
        missing = current if missing is None else missing.add(current, fill_value=0)
    # Convert the running counts to integers for exact reporting.
    counts = missing.astype("int64") if missing is not None else pd.Series(dtype="int64")
    # Return the facts needed by the report.
    return {"rows": rows, "columns": len(header), "header": header, "missing": counts}


# Compute the share of transactions that have an identity row.
def identity_join_coverage(transaction_ids, identity_ids) -> dict[str, Any]:
    """Return matched count, total count, and matched share."""
    # Convert the transaction identifiers to a pandas index.
    transactions = pd.Index(pd.Series(transaction_ids).dropna())
    # Convert the identity identifiers to a pandas index.
    identities = pd.Index(pd.Series(identity_ids).dropna())
    # Mark each transaction that appears in the identity table.
    matched_mask = transactions.isin(identities)
    # Count the matched transactions.
    matched = int(matched_mask.sum())
    # Record the transaction denominator.
    total = int(len(transactions))
    # Avoid division by zero for an empty transaction file.
    share = matched / total if total else float("nan")
    # Return the coverage facts.
    return {"matched": matched, "total": total, "share": share}


# Summarise fraud labels and the do-nothing baseline.
def fraud_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Return total rows, fraud count, fraud rate, and do-nothing accuracy."""
    # Count all rows in the frame.
    total = int(len(frame))
    # Treat a missing label as non-fraud because the training file is fully labelled.
    labels = frame["isFraud"].fillna(0).astype(int)
    # Count the positive labels.
    fraud_count = int(labels.sum())
    # Compute the overall fraud rate.
    fraud_rate = fraud_count / total if total else float("nan")
    # Do-nothing predicts non-fraud for every row.
    do_nothing_accuracy = 1.0 - fraud_rate if total else float("nan")
    # Return the fraud facts.
    return {
        "total": total,
        "fraud_count": fraud_count,
        "fraud_rate": fraud_rate,
        "do_nothing_accuracy": do_nothing_accuracy,
    }


# Count repeated transaction identifiers after the first occurrence.
def duplicate_transaction_id_count(frame: pd.DataFrame) -> int:
    """Return the number of duplicated TransactionID values after the first."""
    # Count every repeated identifier once.
    return int(frame["TransactionID"].duplicated().sum())


# Report the timestamp range in seconds and days.
def time_span_days(frame: pd.DataFrame) -> dict[str, float]:
    """Return minimum, maximum, and span in days for TransactionDT."""
    # Find the smallest timestamp in seconds.
    minimum = float(frame["TransactionDT"].min())
    # Find the largest timestamp in seconds.
    maximum = float(frame["TransactionDT"].max())
    # Convert the minimum to days.
    min_day = minimum / DAY_SECONDS
    # Convert the maximum to days.
    max_day = maximum / DAY_SECONDS
    # Compute the observed time span in days.
    span_days = (maximum - minimum) / DAY_SECONDS
    # Return the time facts.
    return {
        "min": minimum,
        "max": maximum,
        "min_day": min_day,
        "max_day": max_day,
        "span_days": span_days,
    }


# Group fraud labels by one categorical column.
def fraud_by_category(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return rows, fraud count, and fraud rate for each category value."""
    # Select only the columns needed for the grouping.
    work = frame[[column, "isFraud"]].copy()
    # Treat a missing label as non-fraud.
    work["isFraud"] = work["isFraud"].fillna(0).astype(int)
    # Group by the requested column and keep missing categories visible.
    grouped = (
        work.groupby(column, dropna=False)
        .agg(rows=("isFraud", "size"), fraud_count=("isFraud", "sum"))
        .reset_index()
    )
    # Compute the fraud rate for each category.
    grouped["fraud_rate"] = grouped["fraud_count"] / grouped["rows"]
    # Sort by row count so the largest categories appear first.
    grouped = grouped.sort_values(
        ["rows", column], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    # Return the grouped facts.
    return grouped


# Group fraud labels into seven-day buckets anchored at the minimum timestamp.
def fraud_by_week(
    frame: pd.DataFrame, week_seconds: int = WEEK_SECONDS
) -> pd.DataFrame:
    """Return weekly rows, fraud count, fraud rate, and week bounds in days."""
    # Select only the timestamp and label columns.
    work = frame[["TransactionDT", "isFraud"]].copy()
    # Anchor week zero at the minimum observed timestamp.
    start = int(work["TransactionDT"].min())
    # Assign each row to a seven-day bucket from the anchor.
    work["week"] = ((work["TransactionDT"] - start) // week_seconds).astype(int)
    # Treat a missing label as non-fraud.
    work["isFraud"] = work["isFraud"].fillna(0).astype(int)
    # Group by week and count rows and frauds.
    grouped = (
        work.groupby("week", dropna=False)
        .agg(rows=("isFraud", "size"), fraud_count=("isFraud", "sum"))
        .reset_index()
    )
    # Compute the weekly fraud rate.
    grouped["fraud_rate"] = grouped["fraud_count"] / grouped["rows"]
    # Record the inclusive week start in days from the unknown origin.
    grouped["week_start_day"] = (start + grouped["week"] * week_seconds) / DAY_SECONDS
    # Record the exclusive week end in days from the unknown origin.
    grouped["week_end_day"] = (
        start + (grouped["week"] + 1) * week_seconds
    ) / DAY_SECONDS
    # Sort weeks in increasing order.
    grouped = grouped.sort_values("week", kind="mergesort").reset_index(drop=True)
    # Return the weekly facts.
    return grouped


# Compute the exact time-based cut points for the frozen split.
def time_split_bounds(
    frame: pd.DataFrame,
    train_share: float = TRAIN_SHARE,
    validation_share: float = VALIDATION_SHARE,
) -> dict[str, float]:
    """Return the minimum, maximum, and two TransactionDT cut points."""
    # Find the minimum timestamp in whole seconds.
    minimum = int(frame["TransactionDT"].min())
    # Find the maximum timestamp in whole seconds.
    maximum = int(frame["TransactionDT"].max())
    # Compute the observed span in whole seconds.
    span = maximum - minimum
    # Place the first cut after the training share of the span.
    cut1 = int(round(minimum + train_share * span))
    # Place the second cut after training plus validation shares of the span.
    cut2 = int(round(minimum + (train_share + validation_share) * span))
    # Return the exact cut points and day conversions.
    return {
        "min": minimum,
        "max": maximum,
        "span": span,
        "cut1": cut1,
        "cut2": cut2,
        "cut1_day": cut1 / DAY_SECONDS,
        "cut2_day": cut2 / DAY_SECONDS,
    }


# Assign each row to train, validation, or test by timestamp.
def assign_time_windows(
    frame: pd.DataFrame, cut1: int, cut2: int
) -> pd.Series:
    """Return window labels using inclusive TransactionDT cut points."""
    # Read the timestamp column once.
    timestamps = frame["TransactionDT"]
    # Default every row to the test window.
    labels = pd.Series("test", index=frame.index, dtype="object")
    # Move rows at or before the second cut into validation.
    labels.loc[timestamps <= cut2] = "validation"
    # Move rows at or before the first cut into training.
    labels.loc[timestamps <= cut1] = "train"
    # Return the ordered window labels.
    return labels


# Summarise rows, fraud, and the do-nothing baseline per time window.
def split_window_summary(
    frame: pd.DataFrame, cut1: int, cut2: int
) -> pd.DataFrame:
    """Return one summary row for train, validation, and test."""
    # Assign the frozen window labels.
    labels = assign_time_windows(frame, cut1, cut2)
    # Select only the label column for window summaries.
    work = frame[["isFraud"]].copy()
    # Attach the window labels to the labels frame.
    work["window"] = labels
    # Treat a missing label as non-fraud.
    work["isFraud"] = work["isFraud"].fillna(0).astype(int)
    # Collect one record per required window.
    records: list[dict[str, Any]] = []
    # Iterate windows in the required display order.
    for window in ("train", "validation", "test"):
        # Select the rows in this window.
        subset = work.loc[work["window"] == window, "isFraud"]
        # Count the window rows.
        rows = int(len(subset))
        # Count the window frauds.
        fraud_count = int(subset.sum())
        # Compute the window fraud rate.
        fraud_rate = fraud_count / rows if rows else float("nan")
        # Compute the do-nothing accuracy in this window.
        do_nothing_accuracy = 1.0 - fraud_rate if rows else float("nan")
        # Append the window facts.
        records.append(
            {
                "window": window,
                "rows": rows,
                "fraud_count": fraud_count,
                "fraud_rate": fraud_rate,
                "do_nothing_accuracy": do_nothing_accuracy,
            }
        )
    # Return the per-window table.
    return pd.DataFrame(records)


# Aggregate missing counts by the requested column groups.
def missingness_by_group(
    counts: pd.Series, total_rows: int, groups: dict[str, list[str]]
) -> pd.DataFrame:
    """Return missing cells and missing share for each column group."""
    # Collect one record per requested group.
    records: list[dict[str, Any]] = []
    # Iterate groups in the provided order.
    for group, columns in groups.items():
        # Keep only columns that exist in the scanned table.
        present = [column for column in columns if column in counts.index]
        # Sum the missing cells across present columns.
        missing_cells = int(sum(int(counts[column]) for column in present))
        # Compute the total cells across present columns.
        total_cells = int(total_rows * len(present))
        # Compute the missing share and avoid division by zero.
        missing_share = missing_cells / total_cells if total_cells else float("nan")
        # Append the group facts.
        records.append(
            {
                "group": group,
                "column_count": len(present),
                "missing_cells": missing_cells,
                "total_cells": total_cells,
                "missing_share": missing_share,
            }
        )
    # Return the group-level missingness table.
    return pd.DataFrame(records)


# Measure history coverage for one candidate proxy key.
def entity_coverage(
    frame: pd.DataFrame,
    key_columns: list[str],
    train_end: int,
    test_start: int,
    min_prior: int = MIN_PRIOR,
) -> dict[str, Any]:
    """Return key counts, history coverage, and test-key overlap for one key."""
    # Select only the columns needed for entity coverage.
    work = frame[["TransactionID", "TransactionDT", *key_columns]].copy()
    # Sort by the frozen event order of timestamp then transaction id.
    work = work.sort_values(
        ["TransactionDT", "TransactionID"], kind="mergesort"
    )
    # Drop rows whose key is incomplete, because they cannot be grouped.
    keyed = work.dropna(subset=key_columns).copy()
    # Count all provider rows for context.
    total_rows = int(len(work))
    # Count rows with a usable key.
    rows_with_key = int(len(keyed))
    # Return an explicit empty result when no row has a key.
    if rows_with_key == 0:
        # Return coverage fields filled with zeros and NaNs.
        return {
            "total_rows": total_rows,
            "rows_with_key": 0,
            "unique_keys": 0,
            "mean_tx_per_key": float("nan"),
            "median_tx_per_key": float("nan"),
            "max_group_size": 0,
            "max_group_share": float("nan"),
            "share_rows_with_min_prior": float("nan"),
            "test_unique_keys": 0,
            "test_keys_seen_in_train": 0,
            "share_test_keys_seen_in_train": float("nan"),
            "min_prior": min_prior,
        }
    # Count transactions per proxy key.
    sizes = keyed.groupby(key_columns, dropna=True).size()
    # Count unique keys.
    unique_keys = int(sizes.size)
    # Compute the mean transactions per key.
    mean_tx_per_key = float(sizes.mean())
    # Compute the median transactions per key.
    median_tx_per_key = float(sizes.median())
    # Find the largest group size.
    max_group_size = int(sizes.max())
    # Express the largest group as a share of keyed rows.
    max_group_share = max_group_size / rows_with_key
    # Count strictly earlier rows with the same key in event order.
    earlier = keyed.groupby(key_columns, dropna=True).cumcount()
    # Compute the share of keyed rows with enough earlier history.
    share_rows_with_min_prior = float((earlier >= min_prior).mean())
    # Build the unique train-window keys.
    train_keys = keyed.loc[
        keyed["TransactionDT"] <= train_end, key_columns
    ].drop_duplicates()
    # Build the unique test-window keys.
    test_keys = keyed.loc[
        keyed["TransactionDT"] > test_start, key_columns
    ].drop_duplicates()
    # Convert train keys to a tuple set for intersection.
    train_set = set(map(tuple, train_keys.itertuples(index=False, name=None)))
    # Convert test keys to a tuple set for intersection.
    test_set = set(map(tuple, test_keys.itertuples(index=False, name=None)))
    # Count test keys that also appeared in train.
    test_keys_seen_in_train = int(len(test_set & train_set))
    # Count unique test keys.
    test_unique_keys = int(len(test_set))
    # Compute the share of test keys seen in train.
    share_test_keys_seen_in_train = (
        test_keys_seen_in_train / test_unique_keys if test_unique_keys else float("nan")
    )
    # Return the coverage facts for this candidate.
    return {
        "total_rows": total_rows,
        "rows_with_key": rows_with_key,
        "unique_keys": unique_keys,
        "mean_tx_per_key": mean_tx_per_key,
        "median_tx_per_key": median_tx_per_key,
        "max_group_size": max_group_size,
        "max_group_share": max_group_share,
        "share_rows_with_min_prior": share_rows_with_min_prior,
        "test_unique_keys": test_unique_keys,
        "test_keys_seen_in_train": test_keys_seen_in_train,
        "share_test_keys_seen_in_train": share_test_keys_seen_in_train,
        "min_prior": min_prior,
    }


# Pick the best-coverage candidate after rejecting trivially huge groups.
def select_entity_key(stats: list[dict[str, Any]]) -> str:
    """Return the candidate name with the best usable history coverage."""
    # Keep candidates that are not too coarse and not too concentrated.
    usable = [
        item
        for item in stats
        if item["unique_keys"] >= MIN_UNIQUE_KEYS
        and item["max_group_share"] <= MAX_GROUP_SHARE
    ]
    # Fall back to all candidates if every candidate fails the guard.
    pool = usable if usable else stats
    # Rank first by prior-history coverage and then by test-key overlap.
    best = max(
        pool,
        key=lambda item: (
            item["share_rows_with_min_prior"],
            item["share_test_keys_seen_in_train"],
        ),
    )
    # Return the chosen candidate name.
    return str(best["candidate"])


# Format a share as a human-readable percentage.
def format_share(value: float) -> str:
    """Return a percentage string with two decimals."""
    # Render NaN explicitly so missing values are never hidden.
    if pd.isna(value):
        # Return an explicit placeholder.
        return "n/a"
    # Format the share as a percentage.
    return f"{value * 100:.2f}%"


# Format a number with thousands separators.
def format_int(value: int) -> str:
    """Return an integer string with thousands separators."""
    # Format the integer for Markdown tables.
    return f"{int(value):,}"


# Build a Markdown table from a header and row values.
def markdown_table(header: list[str], rows: list[list[Any]]) -> str:
    """Return a Markdown table with a header separator row."""
    # Start with the header line.
    lines = ["| " + " | ".join(header) + " |"]
    # Add the Markdown separator line.
    lines.append("|" + "|".join("---" for _ in header) + "|")
    # Add one line per data row.
    for row in rows:
        # Convert cells to strings and escape pipe characters.
        cells = [str(cell).replace("|", "\\|") for cell in row]
        # Append the formatted row.
        lines.append("| " + " | ".join(cells) + " |")
    # Join the table lines with newlines.
    return "\n".join(lines)


# Render the full audit report as Markdown text.
def render_report(
    transaction_path: Path,
    identity_path: Path,
    transaction_scan: dict[str, Any],
    identity_scan: dict[str, Any],
    transaction_hash: str,
    identity_hash: str,
    coverage: dict[str, Any],
    fraud: dict[str, Any],
    duplicates: int,
    span: dict[str, float],
    transaction_missingness: pd.DataFrame,
    identity_missingness: pd.DataFrame,
    product_fraud: pd.DataFrame,
    weekly_fraud: pd.DataFrame,
    bounds: dict[str, float],
    windows: pd.DataFrame,
    entity_stats: list[dict[str, Any]],
    chosen_key: str,
) -> str:
    """Return the complete Markdown audit report."""
    # Start the report with its title and scope.
    lines = [
        "# IEEE-CIS Data Audit (Round I1)",
        "",
        "**Purpose.** Audit the IEEE-CIS training files before any IEEE-CIS modelling.",
        "",
        "**Inputs.** `data/external/ieee_cis/train_transaction.csv` and `data/external/ieee_cis/train_identity.csv` (training files only).",
        "",
        "**Outputs.** This Markdown report plus in-memory audit dictionaries returned by `run_audit`.",
        "",
        "**How to run.** `python -m src.data.ieee_cis.audit_ieee_cis`",
        "",
        "**Used by.** The Round I1 data audit, `docs/ieee-cis-validation-spec.md`, and later IEEE-CIS validation work.",
        "",
        "Frozen input audit for the IEEE-CIS Fraud Detection training files. No model was trained in this round. The competition test files have no labels and were not used.",
        "",
        "## 1. Files and hashes",
        "",
    ]
    # Build the file facts table.
    file_rows = []
    # Add the transaction file facts.
    file_rows.append(
        [
            transaction_path.as_posix(),
            f"`{transaction_hash}`",
            format_int(transaction_scan["rows"]),
            format_int(transaction_scan["columns"]),
            format_int(transaction_path.stat().st_size),
        ]
    )
    # Add the identity file facts.
    file_rows.append(
        [
            identity_path.as_posix(),
            f"`{identity_hash}`",
            format_int(identity_scan["rows"]),
            format_int(identity_scan["columns"]),
            format_int(identity_path.stat().st_size),
        ]
    )
    # Append the file table.
    lines.append(
        markdown_table(
            ["File", "SHA-256", "Rows", "Columns", "Bytes"], file_rows
        )
    )
    # Add the gitignore confirmation.
    lines.extend(
        [
            "",
            "`data/` is ignored by `.gitignore` (line 49, `/data/`), and `git check-ignore` confirms both CSVs are ignored, so the raw files are never committed.",
            "",
            "## 2. Identity join coverage",
            "",
            f"- Transactions with an identity row: {format_int(coverage['matched'])} of {format_int(coverage['total'])} ({format_share(coverage['share'])}).",
            "",
            "## 3. Fraud and time facts",
            "",
            f"- Overall fraud rate: {format_int(fraud['fraud_count'])} of {format_int(fraud['total'])} rows ({format_share(fraud['fraud_rate'])}).",
            f"- Do-nothing accuracy overall: {format_share(fraud['do_nothing_accuracy'])}.",
            f"- Duplicated TransactionID values after the first occurrence: {format_int(duplicates)}.",
            f"- TransactionDT minimum: {span['min']:.0f} seconds ({span['min_day']:.4f} days from the unknown origin).",
            f"- TransactionDT maximum: {span['max']:.0f} seconds ({span['max_day']:.4f} days from the unknown origin).",
            f"- Observed time span: {span['span_days']:.4f} days.",
            "",
            "TransactionDT has no documented calendar origin in the training files. All day values are therefore offsets from the minimum, an assumption.",
            "",
            "## 4. Missingness by column group",
            "",
            "### Transaction file",
            "",
        ]
    )
    # Build the transaction missingness rows.
    transaction_rows = [
        [
            record["group"],
            format_int(record["column_count"]),
            format_int(record["missing_cells"]),
            format_int(record["total_cells"]),
            format_share(record["missing_share"]),
        ]
        for record in transaction_missingness.to_dict("records")
    ]
    # Append the transaction missingness table.
    lines.append(
        markdown_table(
            ["Group", "Columns", "Missing cells", "Total cells", "Missing share"],
            transaction_rows,
        )
    )
    # Start the identity missingness subsection.
    lines.extend(["", "### Identity file", ""])
    # Build the identity missingness rows.
    identity_rows = [
        [
            record["group"],
            format_int(record["column_count"]),
            format_int(record["missing_cells"]),
            format_int(record["total_cells"]),
            format_share(record["missing_share"]),
        ]
        for record in identity_missingness.to_dict("records")
    ]
    # Append the identity missingness table.
    lines.append(
        markdown_table(
            ["Group", "Columns", "Missing cells", "Total cells", "Missing share"],
            identity_rows,
        )
    )
    # Start the product-code fraud section.
    lines.extend(["", "## 5. Fraud rate by ProductCD", ""])
    # Build the product fraud rows.
    product_rows = [
        [
            record["ProductCD"],
            format_int(record["rows"]),
            format_int(record["fraud_count"]),
            format_share(record["fraud_rate"]),
        ]
        for record in product_fraud.to_dict("records")
    ]
    # Append the product fraud table.
    lines.append(
        markdown_table(["ProductCD", "Rows", "Fraud count", "Fraud rate"], product_rows)
    )
    # Start the weekly drift section.
    lines.extend(["", "## 6. Fraud rate by week of TransactionDT", ""])
    lines.append(
        "Weeks are seven-day blocks anchored at the minimum TransactionDT, which is an assumption because the origin is undocumented."
    )
    # Add a spacer before the weekly table.
    lines.append("")
    # Build the weekly fraud rows.
    weekly_rows = [
        [
            format_int(record["week"]),
            f"{record['week_start_day']:.2f}",
            f"{record['week_end_day']:.2f}",
            format_int(record["rows"]),
            format_int(record["fraud_count"]),
            format_share(record["fraud_rate"]),
        ]
        for record in weekly_fraud.to_dict("records")
    ]
    # Append the weekly fraud table.
    lines.append(
        markdown_table(
            [
                "Week",
                "Start day",
                "End day",
                "Rows",
                "Fraud count",
                "Fraud rate",
            ],
            weekly_rows,
        )
    )
    # Start the frozen time split section.
    lines.extend(
        [
            "",
            "## 7. Time split proposal",
            "",
            "The split uses the observed TransactionDT span, not random rows.",
            "",
            f"- Exact TransactionDT cut point 1 (end of train): {format_int(bounds['cut1'])} ({bounds['cut1_day']:.4f} days).",
            f"- Exact TransactionDT cut point 2 (end of validation): {format_int(bounds['cut2'])} ({bounds['cut2_day']:.4f} days).",
            f"- Train window: {format_int(bounds['min'])} <= TransactionDT <= {format_int(bounds['cut1'])}.",
            f"- Validation window: {format_int(bounds['cut1'])} < TransactionDT <= {format_int(bounds['cut2'])}.",
            f"- Test window: TransactionDT > {format_int(bounds['cut2'])}.",
            "",
        ]
    )
    # Build the per-window summary rows.
    window_rows = [
        [
            record["window"],
            format_int(record["rows"]),
            format_int(record["fraud_count"]),
            format_share(record["fraud_rate"]),
            format_share(record["do_nothing_accuracy"]),
        ]
        for record in windows.to_dict("records")
    ]
    # Append the window summary table.
    lines.append(
        markdown_table(
            ["Window", "Rows", "Fraud count", "Fraud rate", "Do-nothing accuracy"],
            window_rows,
        )
    )
    # Add the test-window guard note.
    lines.extend(
        [
            "",
            "The test window is touched once, later, behind a guard equivalent to the existing PaySim/ATO final-run guard. This round only defines the cut points and never scores the test window.",
            "",
            "## 8. Entity proxy coverage (history coverage only)",
            "",
            "Candidates were compared only by history coverage. Labels and fraud performance were not used.",
            "",
        ]
    )
    # Build the entity coverage rows.
    entity_rows = [
        [
            item["candidate"],
            "|".join(item["columns"]),
            format_int(item["unique_keys"]),
            f"{item['mean_tx_per_key']:.2f}",
            f"{item['median_tx_per_key']:.1f}",
            format_share(item["max_group_share"]),
            format_share(item["share_rows_with_min_prior"]),
            format_int(item["test_unique_keys"]),
            format_share(item["share_test_keys_seen_in_train"]),
        ]
        for item in entity_stats
    ]
    # Append the entity coverage table.
    lines.append(
        markdown_table(
            [
                "Candidate",
                "Key columns",
                "Unique keys",
                "Mean tx/key",
                "Median tx/key",
                "Max group share",
                "Rows with >=5 earlier",
                "Test keys",
                "Test keys seen in train",
            ],
            entity_rows,
        )
    )
    # Explain the selection guard and the chosen key.
    lines.extend(
        [
            "",
            f"Selection guard: reject a candidate with fewer than {format_int(MIN_UNIQUE_KEYS)} unique keys or a largest group above {format_share(MAX_GROUP_SHARE)} of keyed rows. These thresholds are an assumption because the brief gives no numeric cutoff.",
            "",
            f"Chosen proxy: **{chosen_key}**. This key is a PROXY for a customer, not ground truth. IEEE-CIS contains no user identifier.",
            "",
            "## 9. Notes and assumptions",
            "",
            "- TransactionDT is treated as seconds from an unspecified origin; day values are offsets from the minimum. assumption.",
            "- Week buckets are seven-day blocks anchored at the minimum TransactionDT. assumption.",
            "- Rows with a missing card or address component are excluded from that candidate's key coverage, because an incomplete key cannot be grouped. The `rows with >=5 earlier` share is calculated over rows that have a complete key.",
            "- Mean and median transactions per key use complete-key rows only.",
            "- Identity coverage uses TransactionID from both training files.",
            "- The maximum-group guard and minimum unique-key threshold are assumptions.",
            "- No feature code, model training, resampling, or test-window scoring was performed in this round.",
        ]
    )
    # Return the assembled report text.
    return "\n".join(lines) + "\n"


# Run the full audit and write the Markdown report.
def run_audit(
    transaction_path: str | Path = TRANSACTION_FILE,
    identity_path: str | Path = IDENTITY_FILE,
    report_path: str | Path = REPORT_FILE,
) -> dict[str, Any]:
    """Audit the two training files and return the collected facts."""
    # Resolve the transaction path.
    transaction_source = Path(transaction_path)
    # Resolve the identity path.
    identity_source = Path(identity_path)
    # Stop clearly when the transaction file is missing.
    if not transaction_source.is_file():
        # Report the exact missing path and request a stop.
        raise FileNotFoundError(
            f"STOP: missing IEEE-CIS transaction file: {transaction_source}"
        )
    # Stop clearly when the identity file is missing.
    if not identity_source.is_file():
        # Report the exact missing path and request a stop.
        raise FileNotFoundError(
            f"STOP: missing IEEE-CIS identity file: {identity_source}"
        )
    # Hash the transaction file.
    transaction_hash = sha256_file(transaction_source)
    # Hash the identity file.
    identity_hash = sha256_file(identity_source)
    # Scan the transaction file for rows, header, and missing counts.
    transaction_scan = scan_table(transaction_source)
    # Scan the identity file for rows, header, and missing counts.
    identity_scan = scan_table(identity_source)
    # Read only the transaction identifiers for identity coverage.
    transaction_ids = pd.read_csv(transaction_source, usecols=["TransactionID"])[
        "TransactionID"
    ]
    # Read only the identity identifiers for identity coverage.
    identity_ids = pd.read_csv(identity_source, usecols=["TransactionID"])[
        "TransactionID"
    ]
    # Compute identity join coverage.
    coverage = identity_join_coverage(transaction_ids, identity_ids)
    # Read the columns needed for fraud, time, and product summaries.
    light = pd.read_csv(
        transaction_source,
        usecols=["TransactionID", "isFraud", "TransactionDT", "ProductCD"],
    )
    # Compute the overall fraud summary.
    fraud = fraud_summary(light)
    # Count duplicated transaction identifiers.
    duplicates = duplicate_transaction_id_count(light)
    # Compute the timestamp span.
    span = time_span_days(light)
    # Compute the transaction missingness groups.
    transaction_missingness = missingness_by_group(
        transaction_scan["missing"],
        transaction_scan["rows"],
        TRANSACTION_GROUPS,
    )
    # Build the identity group from every identity column except the join key.
    identity_columns = [
        column for column in identity_scan["header"] if column != "TransactionID"
    ]
    # Compute the identity missingness group.
    identity_missingness = missingness_by_group(
        identity_scan["missing"],
        identity_scan["rows"],
        {"identity columns": identity_columns},
    )
    # Compute fraud by product code.
    product_fraud = fraud_by_category(light, "ProductCD")
    # Compute fraud by week.
    weekly_fraud = fraud_by_week(light)
    # Compute the exact time split cut points.
    bounds = time_split_bounds(light)
    # Compute the per-window split summary.
    windows = split_window_summary(light, int(bounds["cut1"]), int(bounds["cut2"]))
    # Read only the columns needed for the three linear proxy keys.
    entity_frame = pd.read_csv(
        transaction_source,
        usecols=[
            "TransactionID",
            "TransactionDT",
            "card1",
            "card2",
            "card3",
            "card4",
            "card5",
            "card6",
            "addr1",
        ],
    )
    # Define candidate A as the six card columns.
    candidate_a = ["card1", "card2", "card3", "card4", "card5", "card6"]
    # Define candidate B as A plus address one.
    candidate_b = candidate_a + ["addr1"]
    # Define candidate C as card one alone.
    candidate_c = ["card1"]
    # Collect coverage statistics for all three candidates.
    entity_stats: list[dict[str, Any]] = []
    # Iterate candidates in the required A, B, C order.
    for name, columns in (
        ("A", candidate_a),
        ("B", candidate_b),
        ("C", candidate_c),
    ):
        # Compute coverage for this candidate.
        stats = entity_coverage(
            entity_frame,
            columns,
            train_end=int(bounds["cut1"]),
            test_start=int(bounds["cut2"]),
            min_prior=MIN_PRIOR,
        )
        # Record the candidate name for selection and reporting.
        stats["candidate"] = name
        # Record the key columns for reporting.
        stats["columns"] = columns
        # Append the candidate statistics.
        entity_stats.append(stats)
    # Select the best usable proxy key.
    chosen_key = select_entity_key(entity_stats)
    # Render the Markdown report.
    report_text = render_report(
        transaction_source,
        identity_source,
        transaction_scan,
        identity_scan,
        transaction_hash,
        identity_hash,
        coverage,
        fraud,
        duplicates,
        span,
        transaction_missingness,
        identity_missingness,
        product_fraud,
        weekly_fraud,
        bounds,
        windows,
        entity_stats,
        chosen_key,
    )
    # Resolve the report path and create its parent directory if needed.
    report_target = Path(report_path)
    # Ensure the docs directory exists.
    report_target.parent.mkdir(parents=True, exist_ok=True)
    # Write the report as UTF-8 text.
    report_target.write_text(report_text, encoding="utf-8")
    # Return the collected facts for the console summary.
    return {
        "transaction_hash": transaction_hash,
        "identity_hash": identity_hash,
        "transaction_rows": transaction_scan["rows"],
        "transaction_columns": transaction_scan["columns"],
        "identity_rows": identity_scan["rows"],
        "identity_columns": identity_scan["columns"],
        "coverage": coverage,
        "fraud": fraud,
        "duplicates": duplicates,
        "span": span,
        "bounds": bounds,
        "windows": windows,
        "entity_stats": entity_stats,
        "chosen_key": chosen_key,
        "report_path": report_target,
    }


# Print a short console summary after the report is written.
def main() -> None:
    """Run the audit and print the headline facts."""
    # Run the full audit and capture its result.
    result = run_audit()
    # Print the transaction file hash and shape.
    print(
        "transaction:",
        result["transaction_rows"],
        "rows,",
        result["transaction_columns"],
        "columns, sha256",
        result["transaction_hash"],
    )
    # Print the identity file hash and shape.
    print(
        "identity:",
        result["identity_rows"],
        "rows,",
        result["identity_columns"],
        "columns, sha256",
        result["identity_hash"],
    )
    # Print identity join coverage.
    print(
        "identity coverage:",
        result["coverage"]["matched"],
        "/",
        result["coverage"]["total"],
        "=",
        format_share(result["coverage"]["share"]),
    )
    # Print the overall fraud rate.
    print(
        "fraud rate:",
        format_share(result["fraud"]["fraud_rate"]),
        "do-nothing:",
        format_share(result["fraud"]["do_nothing_accuracy"]),
    )
    # Print the exact split cut points.
    print(
        "cut points:",
        result["bounds"]["cut1"],
        "and",
        result["bounds"]["cut2"],
    )
    # Print the per-window summary.
    print(result["windows"].to_string(index=False))
    # Print the entity coverage table.
    entity_table = pd.DataFrame(
        [
            {
                "candidate": item["candidate"],
                "unique_keys": item["unique_keys"],
                "mean_tx_per_key": item["mean_tx_per_key"],
                "median_tx_per_key": item["median_tx_per_key"],
                "max_group_share": item["max_group_share"],
                "share_rows_with_min_prior": item["share_rows_with_min_prior"],
                "share_test_keys_seen_in_train": item[
                    "share_test_keys_seen_in_train"
                ],
            }
            for item in result["entity_stats"]
        ]
    )
    # Print the entity coverage summary.
    print(entity_table.to_string(index=False))
    # Print the chosen proxy key.
    print("chosen proxy:", result["chosen_key"])
    # Print the written report path.
    print("report:", result["report_path"])


# Run the audit when this file is executed directly.
if __name__ == "__main__":
    # Start the audit and console summary.
    main()
