# Purpose: Build the frozen IEEE-CIS primary, sensitivity, and vendor feature tables with manifests and reports.
# Inputs: The audited train_transaction.csv and an output root; no labels are read during feature construction.
# Outputs: m1-m4 layer CSVs, vendor.csv, manifest.csv, and feature_report.txt under the output root.
# How to run: python -m src.feature_engineering.ieee_cis.build_feature_tables --input data/external/ieee_cis/train_transaction.csv
# Used by: the Round I2 feature build, the verification helpers, and docs/ieee-cis-features.md.

# Parse command-line options without touching any file.
import argparse

# Use JSON for a small build summary next to the outputs.
import json

# Resolve output paths with pathlib.
from pathlib import Path

# Use numpy for event order, window labels, and array work.
import numpy as np

# Read and write CSV chunks with pandas, matching the rest of the data layer.
import pandas as pd

# Import every frozen setting from the IEEE-CIS feature config.
from src.feature_engineering.ieee_cis.config import (
    CORE_COLUMNS,
    DEFAULT_CHUNK_ROWS,
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_ROOT,
    LAYER_NAMES,
    M4_MINIMUM_USABLE_SHARE,
    MANIFEST_COLUMNS,
    PRIMARY_KEY_COLUMNS,
    SENSITIVITY_KEY_COLUMNS,
    STEP_SECONDS,
    TRAIN_END_TRANSACTION_DT,
    VALIDATION_END_TRANSACTION_DT,
    VENDOR_COLUMNS,
    VENDOR_M_COLUMNS,
    WINDOW_NAMES,
)

# Import the state engine and the key helper used to build the proxy entity.
from src.feature_engineering.ieee_cis.state_engine import (
    IEEECISStateEngine,
    M1Encoder,
    category_label,
    entity_key_from_values,
)

# Define the run directory names in a stable order.
RUN_NAMES = ("primary", "sensitivity_c", "vendor")

# Define the vendor manifest layer label.
VENDOR_LAYER = "vendor"

# Define the mapping from a vendor M value to its numeric form.
VENDOR_M_MAP = {"T": 1.0, "F": 0.0}


# Sort a frame into the frozen event order and add the hour bucket and window labels.
def assign_event_order(frame):
    # Sort by the frozen event order key with a stable merge sort.
    ordered = frame.sort_values(
        ["TransactionDT", "TransactionID"], kind="mergesort"
    ).reset_index(drop=True).copy()
    # Add the 0-based event rank used as the output join key.
    ordered["event_sequence"] = np.arange(len(ordered), dtype=np.int64)
    # Add the hour bucket used as the protocol clock.
    ordered["step"] = (ordered["TransactionDT"] // STEP_SECONDS).astype(np.int64)
    # Start every row as test and overwrite the earlier windows.
    labels = np.full(len(ordered), "test", dtype=object)
    # Mark the validation rows by the first frozen cut point.
    labels[ordered["TransactionDT"].to_numpy() <= VALIDATION_END_TRANSACTION_DT] = "validation"
    # Mark the train rows by the second frozen cut point.
    labels[ordered["TransactionDT"].to_numpy() <= TRAIN_END_TRANSACTION_DT] = "train"
    # Store the window labels on the ordered frame.
    ordered["window"] = labels
    # Return the ordered frame.
    return ordered


# Build the proxy key column for one set of key columns.
def _build_key_column(frame, key_columns):
    # Build one key per row from the configured key components.
    return [
        entity_key_from_values(values)
        for values in frame[list(key_columns)].itertuples(index=False, name=None)
    ]


# Write one layer CSV incrementally so a large input never needs one giant frame.
class _LayerWriter:
    # Remember the target path, columns, dtypes, and whether the header exists.
    def __init__(self, path, columns, dtypes) -> None:
        # Store the CSV path for this table.
        self.path = Path(path)
        # Store the ordered output column names.
        self.columns = list(columns)
        # Store the intended dtype for each feature column.
        self.dtypes = dict(dtypes)
        # Track whether the header has been written.
        self._header_written = False
        # Count how many data rows this table received.
        self.row_count = 0

    # Append one chunk of rows for this table.
    def write(self, rows) -> None:
        # Do nothing when this chunk produced no rows.
        if not rows:
            # Return early so an empty chunk does not create a stray file.
            return
        # Build a frame with the key and feature columns.
        frame = pd.DataFrame(rows, columns=self.columns)
        # Cast every feature column to its declared dtype.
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
        # Count the data rows written for this table.
        self.row_count += len(rows)

    # Ensure a table file exists even when no row was emitted.
    def finalize(self) -> None:
        # Write a header-only file when the whole input produced no rows.
        if not self._header_written:
            # Build an empty frame with the same columns.
            frame = pd.DataFrame(columns=self.columns)
            # Write the empty frame with its header.
            frame.to_csv(self.path, mode="w", header=True, index=False)
            # Remember that the header now exists.
            self._header_written = True


# Build dtype maps from the engine manifest rows for every layer.
def _layer_dtypes(engine):
    # Start one dtype map per layer.
    dtypes = {layer: {} for layer in LAYER_NAMES}
    # Walk every manifest row.
    for column, layer, _formula, _cold_rule, dtype_name in engine.manifest_rows():
        # Store the dtype for this feature column.
        dtypes[layer][column] = dtype_name
    # Return the dtype maps.
    return dtypes


# Compute the per-column missing counts for every layer in a run directory.
def _missing_counts(run_dir):
    # Start one row per feature column with its missing count.
    rows = []
    # Walk every layer file in the run directory.
    for layer in LAYER_NAMES:
        # Resolve the layer path.
        layer_path = Path(run_dir) / f"{layer}.csv"
        # Skip a layer that does not exist in this run.
        if not layer_path.exists():
            # Continue to the next layer.
            continue
        # Read only the layer table.
        frame = pd.read_csv(layer_path)
        # Count missing values per feature column.
        for column_name, missing_count in frame.isna().sum().items():
            # Skip the join keys because they are never features.
            if column_name in {"TransactionID", "event_sequence"}:
                # Continue to the next column.
                continue
            # Store the layer, column, and missing count.
            rows.append((layer, column_name, int(missing_count)))
    # Return the missing-count rows.
    return rows


# Format a share with enough precision to audit the frozen outputs.
def _format_share(value):
    # Return NA for a non-finite share.
    if value is None or not np.isfinite(value):
        # Return the readable missing marker.
        return "NA"
    # Format the share with six decimal places.
    return f"{float(value):.6f}"


# Write the feature report for one primary or sensitivity run.
def _meta_arrays(meta):
    # Convert the window labels to an object array.
    window = np.asarray(meta["window"], dtype=object)
    # Convert the completeness flags to a boolean array.
    key_complete = np.asarray(meta["key_complete"], dtype=bool)
    # Convert the history flags to an integer array.
    has_history = np.asarray(meta["has_history"], dtype=np.int64)
    # Convert the M4 usability flags to a boolean array.
    m4_usable = np.asarray(meta["m4_usable"], dtype=bool)
    # Return the typed metadata columns.
    return {
        "window": window,
        "key_complete": key_complete,
        "has_history": has_history,
        "m4_usable": m4_usable,
    }


def _write_run_report(path, run_name, key_description, meta, run_dir):
    # Count the reported rows from the window column.
    row_count = len(meta["window"])
    # Start the report lines with a title.
    lines = [
        f"# IEEE-CIS {run_name} feature report",
        "",
        f"Run: {run_name}",
        f"Entity key: {key_description}",
        f"Input rows: {row_count:,}",
        "",
    ]
    # Add the row counts per window.
    lines.append("## Row counts by window")
    # Walk every frozen window.
    for window_name in WINDOW_NAMES:
        # Count the rows in this window.
        window_rows = int((meta["window"] == window_name).sum())
        # Add the row count.
        lines.append(f"{window_name}: {window_rows:,}")
    # Add a blank separator line.
    lines.append("")
    # Add the incomplete-key shares overall and per window.
    lines.append("## Incomplete-key share")
    # Compute the overall incomplete share.
    incomplete_overall = float((~meta["key_complete"]).mean()) if row_count else float("nan")
    # Add the overall incomplete share.
    lines.append(f"overall: {_format_share(incomplete_overall)}")
    # Walk every window.
    for window_name in WINDOW_NAMES:
        # Select the rows in this window.
        mask = meta["window"] == window_name
        # Compute the incomplete share for this window.
        share = float((~meta["key_complete"][mask]).mean()) if mask.any() else float("nan")
        # Add the window share.
        lines.append(f"{window_name}: {_format_share(share)}")
    # Add a blank separator line.
    lines.append("")
    # Add the cold-start rate per window.
    lines.append("## Cold-start rate (has_history == 0)")
    # Walk every window.
    for window_name in WINDOW_NAMES:
        # Select the rows in this window.
        mask = meta["window"] == window_name
        # Compute the cold-start share for this window.
        share = float((meta["has_history"][mask] == 0).mean()) if mask.any() else float("nan")
        # Add the window rate.
        lines.append(f"{window_name}: {_format_share(share)}")
    # Add a blank separator line.
    lines.append("")
    # Add the M4 edge coverage per window.
    lines.append("## M4 edge coverage (usable edge share)")
    # Walk every window.
    for window_name in WINDOW_NAMES:
        # Select the rows in this window.
        mask = meta["window"] == window_name
        # Compute the usable-edge share for this window.
        share = float(meta["m4_usable"][mask].mean()) if mask.any() else float("nan")
        # Add the window share.
        lines.append(f"{window_name}: {_format_share(share)}")
    # Compute the overall M4 coverage.
    m4_overall = float(meta["m4_usable"].mean()) if row_count else float("nan")
    # Add the availability decision from the frozen threshold.
    available = bool(np.isfinite(m4_overall) and m4_overall >= M4_MINIMUM_USABLE_SHARE)
    # Add the overall coverage and availability line.
    lines.append(f"overall: {_format_share(m4_overall)}")
    # Add the availability decision.
    lines.append(f"M4 available at the {M4_MINIMUM_USABLE_SHARE:.2f} threshold: {available}")
    # Record the omitted shared-neighbour feature.
    lines.append("shared-neighbour count: unavailable (not built in Round I2)")
    # Add a blank separator line.
    lines.append("")
    # Add the output row counts and key uniqueness.
    lines.append("## Output tables")
    # Walk every layer.
    for layer in LAYER_NAMES:
        # Resolve the layer path.
        layer_path = Path(run_dir) / f"{layer}.csv"
        # Read the layer table.
        frame = pd.read_csv(layer_path)
        # Count unique event sequences.
        unique_sequences = int(frame["event_sequence"].nunique())
        # Add the layer row count and key uniqueness.
        lines.append(
            f"{layer}: rows={len(frame):,} unique_event_sequence={unique_sequences:,}"
        )
    # Add a blank separator line.
    lines.append("")
    # Add the per-column missing counts.
    lines.append("## Per-column missing counts")
    # Write the table header.
    lines.append("layer | column | missing_count")
    # Add one row per feature column.
    for layer, column_name, missing_count in _missing_counts(run_dir):
        # Add the missing-count row.
        lines.append(f"{layer} | {column_name} | {missing_count}")
    # End the report with a newline.
    lines.append("")
    # Write the report text.
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# Build the primary and sensitivity feature tables from one core read.
def build_ieee_cis_primary(input_csv, output_root, chunk_rows=DEFAULT_CHUNK_ROWS):
    # Reject a non-positive chunk size before reading.
    if int(chunk_rows) <= 0:
        # Explain the chunk-size requirement.
        raise ValueError("chunk_rows must be a positive integer")
    # Read only the core transaction columns, never the label.
    core = pd.read_csv(input_csv, usecols=list(CORE_COLUMNS))
    # Sort into the frozen event order and add step and window labels.
    ordered = assign_event_order(core)
    # Build the primary key A column.
    ordered["key_a"] = _build_key_column(ordered, PRIMARY_KEY_COLUMNS)
    # Build the sensitivity key C column.
    ordered["key_c"] = _build_key_column(ordered, SENSITIVITY_KEY_COLUMNS)
    # Select the train window rows for the M1 vocabulary.
    train_frame = ordered[ordered["window"] == "train"]
    # Learn the M1 encoder on the train window only.
    encoder = M1Encoder.from_frame(train_frame)
    # Build the primary engine with key A.
    primary_engine = IEEECISStateEngine(encoder)
    # Build the sensitivity engine with key C.
    sensitivity_engine = IEEECISStateEngine(encoder)
    # Resolve the output root.
    root = Path(output_root)
    # Resolve the primary output directory.
    primary_dir = root / "primary"
    # Resolve the sensitivity output directory.
    sensitivity_dir = root / "sensitivity_c"
    # Create both output directories.
    primary_dir.mkdir(parents=True, exist_ok=True)
    # Create the sensitivity directory.
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    # Build the dtype maps for both engines.
    primary_dtypes = _layer_dtypes(primary_engine)
    # The sensitivity engine shares the same feature dtypes.
    sensitivity_dtypes = _layer_dtypes(sensitivity_engine)
    # Create one writer per layer for the primary run.
    primary_writers = {
        layer: _LayerWriter(
            primary_dir / f"{layer}.csv",
            ["TransactionID", "event_sequence"] + list(primary_engine.layer_columns[layer]),
            primary_dtypes[layer],
        )
        for layer in LAYER_NAMES
    }
    # Create one writer per layer for the sensitivity run.
    sensitivity_writers = {
        layer: _LayerWriter(
            sensitivity_dir / f"{layer}.csv",
            ["TransactionID", "event_sequence"] + list(sensitivity_engine.layer_columns[layer]),
            sensitivity_dtypes[layer],
        )
        for layer in LAYER_NAMES
    }
    # Collect the per-row report metadata for the primary run.
    primary_meta = {
        "window": [],
        "key_complete": [],
        "has_history": [],
        "m4_usable": [],
    }
    # Collect the per-row report metadata for the sensitivity run.
    sensitivity_meta = {
        "window": [],
        "key_complete": [],
        "has_history": [],
        "m4_usable": [],
    }
    # Walk the ordered frame in bounded chunks.
    for start in range(0, len(ordered), int(chunk_rows)):
        # Slice the next chunk.
        chunk = ordered.iloc[start : start + int(chunk_rows)]
        # Start one row buffer per primary layer.
        primary_rows = {layer: [] for layer in LAYER_NAMES}
        # Start one row buffer per sensitivity layer.
        sensitivity_rows = {layer: [] for layer in LAYER_NAMES}
        # Iterate the chunk in event order.
        for record in chunk.itertuples(index=False):
            # Read the recipient email label once so both runs agree.
            r_label = category_label(record.R_emaildomain)
            # Build the shared event fields without any label or raw key column.
            base_event = {
                "TransactionID": int(record.TransactionID),
                "event_sequence": int(record.event_sequence),
                "step": int(record.step),
                "amount": float(record.TransactionAmt),
                "ProductCD": record.ProductCD,
                "addr2": record.addr2,
                "dist1": record.dist1,
                "dist2": record.dist2,
                "P_emaildomain": record.P_emaildomain,
                "R_emaildomain": record.R_emaildomain,
            }
            # Compute the primary features with key A.
            primary_features = primary_engine.process_event(dict(base_event, entity_key=record.key_a))
            # Compute the sensitivity features with key C.
            sensitivity_features = sensitivity_engine.process_event(dict(base_event, entity_key=record.key_c))
            # Add one row to every primary layer.
            for layer in LAYER_NAMES:
                # Append the key and the layer features in manifest order.
                primary_rows[layer].append(
                    [int(record.TransactionID), int(record.event_sequence)]
                    + [primary_features[name] for name in primary_engine.layer_columns[layer]]
                )
            # Add one row to every sensitivity layer.
            for layer in LAYER_NAMES:
                # Append the key and the layer features in manifest order.
                sensitivity_rows[layer].append(
                    [int(record.TransactionID), int(record.event_sequence)]
                    + [sensitivity_features[name] for name in sensitivity_engine.layer_columns[layer]]
                )
            # Record the primary report metadata for this row.
            primary_meta["window"].append(record.window)
            # Record whether the primary key is complete, treating pandas NaN as missing.
            primary_complete = not pd.isna(record.key_a)
            # Store the primary completeness flag.
            primary_meta["key_complete"].append(primary_complete)
            # Record the primary history flag.
            primary_meta["has_history"].append(primary_features["has_history"])
            # Record whether this row has a usable primary edge.
            primary_meta["m4_usable"].append(primary_complete and r_label is not None)
            # Record the sensitivity report metadata for this row.
            sensitivity_meta["window"].append(record.window)
            # Record whether the sensitivity key is complete, treating pandas NaN as missing.
            sensitivity_complete = not pd.isna(record.key_c)
            # Store the sensitivity completeness flag.
            sensitivity_meta["key_complete"].append(sensitivity_complete)
            # Record the sensitivity history flag.
            sensitivity_meta["has_history"].append(sensitivity_features["has_history"])
            # Record whether this row has a usable sensitivity edge.
            sensitivity_meta["m4_usable"].append(sensitivity_complete and r_label is not None)
        # Write this chunk's primary rows.
        for layer in LAYER_NAMES:
            # Append the buffered rows to the primary layer CSV.
            primary_writers[layer].write(primary_rows[layer])
        # Write this chunk's sensitivity rows.
        for layer in LAYER_NAMES:
            # Append the buffered rows to the sensitivity layer CSV.
            sensitivity_writers[layer].write(sensitivity_rows[layer])
    # Make sure every primary layer file exists.
    for writer in primary_writers.values():
        # Write a header-only file if needed.
        writer.finalize()
    # Make sure every sensitivity layer file exists.
    for writer in sensitivity_writers.values():
        # Write a header-only file if needed.
        writer.finalize()
    # Build the primary manifest frame from the engine rows.
    primary_manifest = pd.DataFrame(primary_engine.manifest_rows(), columns=list(MANIFEST_COLUMNS))
    # Write the primary manifest.
    primary_manifest.to_csv(primary_dir / "manifest.csv", index=False)
    # Build the sensitivity manifest frame from the same frozen rows.
    sensitivity_manifest = pd.DataFrame(sensitivity_engine.manifest_rows(), columns=list(MANIFEST_COLUMNS))
    # Write the sensitivity manifest.
    sensitivity_manifest.to_csv(sensitivity_dir / "manifest.csv", index=False)
    # Convert the primary metadata to typed numpy columns for the report.
    primary_meta_arrays = _meta_arrays(primary_meta)
    # Convert the sensitivity metadata to typed numpy columns for the report.
    sensitivity_meta_arrays = _meta_arrays(sensitivity_meta)
    # Write the primary feature report.
    _write_run_report(
        primary_dir / "feature_report.txt",
        "primary",
        "card1|card2|card3|card4|card5|card6 (candidate A)",
        primary_meta_arrays,
        primary_dir,
    )
    # Write the sensitivity feature report.
    _write_run_report(
        sensitivity_dir / "feature_report.txt",
        "sensitivity_c",
        "card1 (candidate C)",
        sensitivity_meta_arrays,
        sensitivity_dir,
    )
    # Return the output paths for callers, tests, and later documentation.
    return {
        "primary": {
            **{layer: primary_dir / f"{layer}.csv" for layer in LAYER_NAMES},
            "manifest": primary_dir / "manifest.csv",
            "report": primary_dir / "feature_report.txt",
        },
        "sensitivity_c": {
            **{layer: sensitivity_dir / f"{layer}.csv" for layer in LAYER_NAMES},
            "manifest": sensitivity_dir / "manifest.csv",
            "report": sensitivity_dir / "feature_report.txt",
        },
    }


# Map one vendor M value to the frozen T=1 and F=0 rule, with every other value missing.
def _map_vendor_m(value):
    # Return the mapped value or NaN for anything that is not T or F.
    return VENDOR_M_MAP.get(value, float("nan"))


# Build the vendor feature table in its own file.
def build_vendor_table(input_csv, output_root, chunk_rows=DEFAULT_CHUNK_ROWS):
    # Reject a non-positive chunk size before reading.
    if int(chunk_rows) <= 0:
        # Explain the chunk-size requirement.
        raise ValueError("chunk_rows must be a positive integer")
    # Read the transaction id, timestamp, and vendor columns only.
    frame = pd.read_csv(
        input_csv,
        usecols=["TransactionID", "TransactionDT"] + list(VENDOR_COLUMNS),
    )
    # Sort into the frozen event order and add step and window labels.
    ordered = assign_event_order(frame)
    # Map every vendor M column with the frozen T=1 and F=0 rule.
    for column_name in VENDOR_M_COLUMNS:
        # Apply the scalar mapping across the column.
        ordered[column_name] = ordered[column_name].map(_map_vendor_m)
    # Resolve the vendor output directory.
    vendor_dir = Path(output_root) / "vendor"
    # Create the vendor directory.
    vendor_dir.mkdir(parents=True, exist_ok=True)
    # Build the output columns with the join keys first.
    output_columns = ["TransactionID", "event_sequence"] + list(VENDOR_COLUMNS)
    # Build the dtype map for the vendor features.
    vendor_dtypes = {column_name: "float64" for column_name in VENDOR_COLUMNS}
    # Create the vendor writer.
    writer = _LayerWriter(vendor_dir / "vendor.csv", output_columns, vendor_dtypes)
    # Walk the ordered frame in bounded chunks.
    for start in range(0, len(ordered), int(chunk_rows)):
        # Slice the next chunk.
        chunk = ordered.iloc[start : start + int(chunk_rows)]
        # Build one row per transaction.
        rows = [
            [int(record.TransactionID), int(record.event_sequence)]
            + [getattr(record, column_name) for column_name in VENDOR_COLUMNS]
            for record in chunk.itertuples(index=False)
        ]
        # Append this chunk's rows.
        writer.write(rows)
    # Make sure the vendor file exists even for an empty input.
    writer.finalize()
    # Build the vendor manifest rows.
    manifest_rows = [
        (
            column_name,
            VENDOR_LAYER,
            f"vendor {column_name} as given"
            + (" (T=1, F=0, other values missing)" if column_name in VENDOR_M_COLUMNS else ""),
            "not applicable",
            "float64",
        )
        for column_name in VENDOR_COLUMNS
    ]
    # Write the vendor manifest.
    pd.DataFrame(manifest_rows, columns=list(MANIFEST_COLUMNS)).to_csv(
        vendor_dir / "manifest.csv", index=False
    )
    # Read the written vendor table for the missing counts.
    vendor_frame = pd.read_csv(vendor_dir / "vendor.csv")
    # Start the report with a title.
    lines = [
        "# IEEE-CIS vendor feature report",
        "",
        "Run: vendor",
        "Entity key: none (vendor features are row-level)",
        f"Input rows: {len(vendor_frame):,}",
        "",
        "## Row counts by window",
    ]
    # Add the row counts per window.
    for window_name in WINDOW_NAMES:
        # Count the rows in this window.
        window_rows = int((ordered["window"] == window_name).sum())
        # Add the row count.
        lines.append(f"{window_name}: {window_rows:,}")
    # Add the mapping assumption for vendor M values.
    lines.append("")
    # Record the vendor M mapping rule.
    lines.append("Vendor M mapping: T=1, F=0, missing and all other values NaN.")
    # Add the per-column missing counts.
    lines.append("")
    # Add the missing-count header.
    lines.append("## Per-column missing counts")
    # Write the table header.
    lines.append("layer | column | missing_count")
    # Walk every vendor column.
    for column_name in VENDOR_COLUMNS:
        # Add the missing-count row.
        lines.append(f"{VENDOR_LAYER} | {column_name} | {int(vendor_frame[column_name].isna().sum())}")
    # End the report with a newline.
    lines.append("")
    # Write the vendor report.
    (vendor_dir / "feature_report.txt").write_text("\n".join(lines), encoding="utf-8")
    # Return the output paths for callers and later documentation.
    return {
        "vendor": {
            "vendor": vendor_dir / "vendor.csv",
            "manifest": vendor_dir / "manifest.csv",
            "report": vendor_dir / "feature_report.txt",
        }
    }


# Build all three output directories and write a small summary.
def build_all(input_csv=DEFAULT_INPUT_PATH, output_root=DEFAULT_OUTPUT_ROOT, chunk_rows=DEFAULT_CHUNK_ROWS):
    # Build the primary and sensitivity runs.
    primary_outputs = build_ieee_cis_primary(input_csv, output_root, chunk_rows)
    # Build the vendor run.
    vendor_outputs = build_vendor_table(input_csv, output_root, chunk_rows)
    # Combine the output paths.
    outputs = {**primary_outputs, **vendor_outputs}
    # Resolve the output root.
    root = Path(output_root)
    # Write a small JSON summary beside the run directories.
    summary = {
        "input": str(input_csv),
        "output_root": str(root),
        "chunk_rows": int(chunk_rows),
        "runs": {run: {key: str(value) for key, value in paths.items()} for run, paths in outputs.items()},
    }
    # Write the summary without an index.
    (root / "build_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Return every output path.
    return outputs


# Parse the command-line interface for the IEEE-CIS feature builder.
def _parse_args(argv=None):
    # Create the argument parser with the module purpose.
    parser = argparse.ArgumentParser(
        description="Build the frozen IEEE-CIS M1-M4, sensitivity, and vendor feature tables."
    )
    # Accept the input transaction CSV path.
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input transaction CSV path.")
    # Accept the output root.
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root for the feature runs.")
    # Bound the chunk size so memory stays controlled on large inputs.
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS, help="Rows per read chunk.")
    # Return the parsed options.
    return parser.parse_args(argv)


# Provide the console entry point.
def main(argv=None) -> None:
    # Parse the command-line options.
    args = _parse_args(argv)
    # Run the full feature build.
    outputs = build_all(args.input, args.output_root, args.chunk_rows)
    # Print the written run directories.
    for run_name, paths in outputs.items():
        # Print the run name with its manifest path.
        print(f"{run_name}: {paths['manifest']}")


# Run the CLI only when this module is executed directly.
if __name__ == "__main__":
    # Start the command-line workflow.
    main()
