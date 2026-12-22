# Purpose: Implement chunked Model A/Model B audit loaders that exclude test rows per sections 5 and 12.1-12.2 before A3 execution.
# Inputs: Caller-supplied frozen feature directory path, raw CSV path, chunk size, optional expected row count, and manifest/layer/raw CSVs; no repository data is opened at import time.
# Outputs: In-memory merged train/validation (Model A) or train-only (Model B) frames, feature column lists, manifests, and LoaderOrderError/LoaderCountMismatch exceptions; Model B frame attrs report excluded history row count.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_loaders -v
# Used by: A3 trust-audit runner after A3a toy tests pass; tests.test_trust_audit_loaders verifies equivalence and guards on toy files only.

# Use Path to resolve manifest and layer CSV paths.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy for global raw row indices and float32 feature casting.
import numpy as np  # Standard repository numeric dependency.
# Use pandas for chunked CSV reads, joins, and window assignments.
import pandas as pd  # Standard repository data-frame dependency.
# Import A2b guards used to assign windows and reject test labels.
from src.audits.trust_audit_guards import assert_no_test_rows, model_window  # Frozen window and no-test helpers.

# Freeze the section 12.1 Model A last allowed validation step.
_MODEL_A_ALLOWED_END = 620  # Model A validation ends at step 620.
# Freeze the section 12.1 Model B last allowed train step.
_MODEL_B_ALLOWED_END = 1056  # Model B train ends at step 1056.
# Mirror the old Model A protocol transaction types exactly.
_MODEL_A_TYPES = ("TRANSFER", "CASH_OUT")  # Old loader emitted-type filter.
# Mirror the old Model B allowed raw window labels for validation.
_MODEL_B_WINDOW_VALUES = ("history", "validation", "test")  # Old loader accepted raw windows.
# Require the same manifest schema columns as the old loader.
_MANIFEST_REQUIRED_COLUMNS = {"column", "layer", "formula", "dtype"}  # Old manifest schema check.


# Signal a raw step or feature event_sequence ordering violation.
class LoaderOrderError(ValueError):  # ValueError subclass required by A3a.
    # Keep the exception stateless; the message identifies the ordering failure.
    pass  # No extra attributes are needed.


# Signal a row-count mismatch against a caller-supplied expected_rows value.
class LoaderCountMismatch(ValueError):  # ValueError subclass required by A3a.
    # Keep the exception stateless; the message carries the observed row count.
    pass  # No extra attributes are needed.


# Read and validate the manifest exactly as the old loader does.
def _read_manifest(feature_dir):  # Return the frozen manifest frame.
    # Resolve manifest.csv under the caller-supplied feature directory.
    path = Path(feature_dir) / "manifest.csv"  # Manifest path inside feature_dir.
    # Read the small manifest fully; section 12.1 chunking applies to data tables.
    manifest = pd.read_csv(path)  # Same CSV reader as the old loader.
    # Check the same required schema columns as the old loader.
    missing = _MANIFEST_REQUIRED_COLUMNS.difference(manifest.columns)  # Detect malformed manifests.
    # Refuse a manifest missing required columns.
    if missing:  # Missing-column guard.
        raise RuntimeError(f"manifest {path} missing columns: {sorted(missing)}")  # Mirror old error text.
    # Refuse duplicate feature names like the old loader.
    if manifest["column"].duplicated().any():  # Duplicate feature-name guard.
        raise RuntimeError(f"manifest {path} has duplicate feature columns")  # Mirror old error text.
    # Return the validated manifest for layer and feature order.
    return manifest  # Caller reads layers and columns from it.


# Return manifest layers in first-seen order like the old loader.
def _manifest_layers(manifest):  # Return ordered unique layer names.
    # Deduplicate layers while preserving manifest order.
    return list(dict.fromkeys(manifest["layer"].tolist()))  # Same order rule as old load_feature_tables.


# Verify a numeric Series is non-decreasing and follows the previous chunk's last value.
def _check_non_decreasing(values, previous_last, label):  # Return last value or previous_last if empty.
    # Only non-empty chunks can update the ordering cursor.
    if len(values) == 0:  # Empty-chunk guard.
        return previous_last  # Nothing to compare.
    # Check ordering within this chunk.
    if not bool(values.is_monotonic_increasing):  # Within-chunk order check.
        raise LoaderOrderError(f"{label} is not non-decreasing")  # Stop on an internal decrease.
    # Compare the first value with the prior chunk's last value.
    first_value = values.iloc[0]  # First value of this chunk.
    # Reject a cross-chunk decrease before any filtering or join.
    if previous_last is not None and first_value < previous_last:  # Cross-chunk order check.
        raise LoaderOrderError(f"{label} decreases across chunks")  # Stop on a cross-chunk decrease.
    # Return the last value so the next chunk can compare against it.
    return values.iloc[-1]  # Last value of this chunk.


# Read one layer CSV in file order up to the allowed event_sequence maximum.
def _load_feature_layer(path, layer_columns, allowed_max, chunksize):  # Return filtered layer frame.
    # Accumulate only rows at or below the allowed event_sequence maximum.
    pieces = []  # Chunk pieces kept for this layer.
    # Track the prior chunk's last event_sequence for cross-chunk ordering.
    previous_last = None  # No previous chunk yet.
    # Read chunks lazily and close the reader on early stop or exception.
    with pd.read_csv(path, chunksize=chunksize) as reader:  # Same CSV reader with closing context.
        # Walk chunks in file order.
        for chunk in reader:  # Lazy iterator reads only as far as needed.
            # Require the join key in every chunk because old loaders require it.
            if "event_sequence" not in chunk.columns:  # Join-key check.
                raise RuntimeError(f"{path} is missing event_sequence")  # Mirror old error text.
            # Detect manifest features missing from this chunk.
            missing = set(layer_columns).difference(chunk.columns)  # Missing-feature check.
            # Refuse a layer that does not match its manifest.
            if missing:  # Missing-column guard.
                raise RuntimeError(f"{path} missing manifest columns: {sorted(missing)}")  # Mirror old error text.
            # Check event_sequence ordering before any boundary filtering.
            previous_last = _check_non_decreasing(chunk["event_sequence"], previous_last, f"{path} event_sequence")  # Enforce section 12.1 order check.
            # Determine whether this chunk crosses the allowed maximum.
            beyond = chunk["event_sequence"].to_numpy() > allowed_max  # Positional beyond-boundary mask.
            # Keep only rows at or below the allowed maximum.
            kept = chunk.loc[~beyond, ["event_sequence", *layer_columns]]  # Drop test-window feature rows before join.
            # Append the filtered chunk when it retains rows.
            if len(kept):  # Avoid empty concat pieces.
                pieces.append(kept)  # Save retained rows.
            # Stop at the first chunk containing a row beyond the maximum.
            if bool(beyond.any()):  # Section 12.1 early-stop rule.
                break  # Later chunks are never read or parsed.
    # A valid layer must provide at least one retained row within the boundary.
    if not pieces:  # Empty-boundary guard.
        raise RuntimeError(f"{path} has no rows at or below event_sequence {allowed_max}")  # Report unusable boundary.
    # Concatenate chunk pieces with a fresh RangeIndex like a full read.
    layer_frame = pd.concat(pieces, ignore_index=True)  # Restore contiguous index.
    # Preserve the old loader's duplicate-key rejection on retained rows.
    if not layer_frame["event_sequence"].is_unique:  # Duplicate-key guard.
        raise RuntimeError(f"{path} has duplicate event_sequence values")  # Mirror old error text.
    # Return the key and manifest features in manifest order.
    return layer_frame  # Caller concatenates layers by position.


# Load all manifest layers in chunked form and guard the boundary from one to the next.
def _load_features_to_boundary(feature_dir, allowed_max, chunksize):  # Return combined features, manifest, feature names.
    # Read manifest first so feature columns come from the frozen definition.
    manifest = _read_manifest(feature_dir)  # Same manifest source as old loader.
    # Load every manifest layer in manifest order.
    layers = _manifest_layers(manifest)  # Preserve first-seen layer order.
    # Refuse an empty manifest just as the old loader refuses no layers.
    if not layers:  # Empty-layer guard.
        raise RuntimeError("no feature layers selected")  # Mirror old error text.
    # Refuse a missing boundary because chunked filtering needs a finite maximum.
    if allowed_max is None:  # Missing-boundary guard.
        raise RuntimeError("no allowed event_sequence boundary was found")  # Cannot filter without a boundary.
    # Prepare per-layer frames for positional concatenation.
    frames = []  # Layer frames in manifest order.
    # Prepare the expected feature order across layers.
    expected_columns = []  # Feature columns in manifest order.
    # Walk each manifest layer in order.
    for layer in layers:  # Same loop structure as old loader.
        # Resolve the layer CSV path.
        path = Path(feature_dir) / f"{layer}.csv"  # Layer file inside feature_dir.
        # Read the manifest columns belonging to this layer.
        layer_columns = manifest.loc[manifest["layer"] == layer, "column"].tolist()  # Preserve manifest column order.
        # Read this layer in chunks with boundary filtering.
        frame = _load_feature_layer(path, layer_columns, allowed_max, chunksize)  # Chunked replacement for full read.
        # Save the layer frame for concatenation.
        frames.append(frame)  # Keep manifest layer order.
        # Extend feature order in manifest order.
        expected_columns.extend(layer_columns)  # Same expected_columns order as old loader.
    # Start from the first layer frame.
    combined = frames[0]  # First layer supplies the event key.
    # Append each remaining layer after verifying identical event keys in identical order.
    for frame in frames[1:]:  # Same alignment check as old loader.
        # Require same event keys and order like the old loader.
        if not combined["event_sequence"].equals(frame["event_sequence"]):  # Misaligned-layer guard.
            raise RuntimeError("feature layers have different event_sequence order or length")  # Mirror old error text.
        # Append layer features without repeating the key.
        combined = pd.concat([combined, frame.drop(columns=["event_sequence"])], axis=1)  # Positional feature concat.
    # Convert combined features to float32 exactly like the old loader.
    combined[expected_columns] = combined[expected_columns].astype(np.float32)  # Same memory dtype as old loader.
    # Return features, manifest, and ordered feature names.
    return combined, manifest, expected_columns  # Caller joins labels to this frame.


# Read Model A raw labels in chunks and return emitted train/validation rows before any join.
def _read_model_a_emitted(raw_path, chunksize):  # Return allowed emitted labels with raw event_sequence.
    # Accumulate emitted rows at or below the allowed end.
    pieces = []  # Emitted chunk pieces kept for this loader.
    # Track previous chunk's last step across chunk boundaries.
    previous_last = None  # No previous chunk yet.
    # Track global raw row positions for event_sequence indices.
    raw_offset = 0  # First raw row has index zero.
    # Read only the columns needed by old loader in lazy chunks and close on early stop.
    with pd.read_csv(raw_path, usecols=["step", "type", "isFraud"], chunksize=chunksize) as reader:  # Same columns as old loader.
        # Walk chunks in file order.
        for chunk in reader:  # Lazy iterator reads only as far as needed.
            # Verify step ordering across the whole read chunk before filtering.
            previous_last = _check_non_decreasing(chunk["step"], previous_last, "Model A raw step")  # Enforce section 12.1 order check.
            # Identify rows beyond Model A validation end 620.
            beyond = chunk["step"].to_numpy() > _MODEL_A_ALLOWED_END  # Positional beyond-boundary mask.
            # Recreate the zero-based full-file raw row index seen by the old loader.
            event_sequences = raw_offset + np.arange(len(chunk), dtype=np.int64)  # Global raw positions.
            # Copy the chunk before adding the temporary event key.
            working = chunk.copy()  # Avoid modifying the parsed chunk.
            # Attach the raw event_sequence position.
            working["event_sequence"] = event_sequences  # Same key as old loader.
            # Drop every row beyond the allowed step before any join.
            kept = working.loc[~beyond]  # Section 12.1 drop-before-join rule.
            # Keep only protocol transaction types with the old column order.
            emitted = kept.loc[kept["type"].isin(_MODEL_A_TYPES), ["event_sequence", "step", "isFraud"]]  # Same filter as old loader.
            # Append emitted labels when any survive in this chunk.
            if len(emitted):  # Avoid empty concat pieces.
                pieces.append(emitted)  # Save retained rows.
            # Stop at the first chunk containing a row beyond the allowed step.
            if bool(beyond.any()):  # Section 12.1 early-stop rule.
                break  # Later chunks are never read or parsed.
            # Advance the full-file raw position for the next chunk.
            raw_offset += len(chunk)  # Keep event_sequence aligned with full-file raw indices.
    # Return an empty typed frame if no emitted rows survived.
    if not pieces:  # Empty-result guard.
        return pd.DataFrame(columns=["event_sequence", "step", "isFraud"])  # Caller join will detect mismatch.
    # Concatenate emitted rows with a fresh RangeIndex.
    return pd.concat(pieces, ignore_index=True)  # Same columns and dtypes as old emitted filter.


# Load Model A train and validation rows only using section 12.1 chunked rules.
def load_model_a_train_validation(feature_dir, raw_path, chunksize=100000, expected_rows=None):  # Return merged frame, feature columns, manifest.
    # Read allowed emitted labels first so the feature boundary can be derived.
    emitted = _read_model_a_emitted(raw_path, chunksize)  # Chunked raw read up to step 620.
    # Use the highest allowed emitted event_sequence as the feature boundary.
    allowed_max = int(emitted["event_sequence"].max()) if len(emitted) else None  # Maximum retained feature key.
    # Load feature layers only through that boundary.
    features, manifest, feature_columns = _load_features_to_boundary(feature_dir, allowed_max, chunksize)  # Chunked feature read.
    # Join labels onto features exactly like the old loader.
    merged = features.merge(emitted, on="event_sequence", how="inner", validate="one_to_one")  # Same one-to-one join.
    # Require every retained feature row to receive one label and vice versa.
    if len(merged) != len(features) or len(merged) != len(emitted):  # Join completeness guard.
        raise RuntimeError(  # Mirror old mismatch failure.
            "Model A label join mismatch: "  # Same message prefix as old loader.
            f"features={len(features):,} emitted={len(emitted):,} merged={len(merged):,}"  # Include all counts.
        )  # Finish error call.
    # Rename the raw target to the common label column.
    merged = merged.rename(columns={"isFraud": "label"})  # Same rename as old loader.
    # Assign canonical windows with the frozen A2b helper.
    merged["window"] = [model_window("Model A", int(step)) for step in merged["step"].tolist()]  # Canonical window labels.
    # Refuse rows outside frozen Model A windows like the old loader.
    if bool((merged["window"] == "unassigned").any()):  # Window coverage guard.
        raise RuntimeError("Model A has rows outside the frozen windows")  # Mirror old error behavior.
    # Guard that no test window label reached the retained frame.
    assert_no_test_rows(merged["window"])  # A2b no-test guard requested by section 12.1(d).
    # Cast the label to int64 for metrics like the old loader.
    merged["label"] = merged["label"].astype(np.int64)  # Same label dtype as old loader.
    # Enforce optional recorded row count against retained train+validation rows.
    if expected_rows is not None and len(merged) != expected_rows:  # Section 12.1(b) count guard.
        raise LoaderCountMismatch(f"Model A row count mismatch: expected {expected_rows}, got {len(merged)}")  # Report mismatch.
    # Return frame, ordered feature names, and manifest.
    return merged, feature_columns, manifest  # Same tuple shape as old Model A loader.


# Read Model B raw audit rows in chunks and return rows up to allowed train end 1056.
def _read_model_b_raw(raw_path, chunksize):  # Return allowed raw rows before any join.
    # Accumulate raw rows at or below allowed end.
    pieces = []  # Raw chunk pieces kept for this loader.
    # Track previous chunk's last step.
    previous_last = None  # No previous chunk yet.
    # Read the five raw columns used by the old loader lazily and close on early stop.
    with pd.read_csv(raw_path, usecols=["event_sequence", "step", "isATO", "ato_scenario", "window"], chunksize=chunksize) as reader:  # Same raw columns as old loader.
        # Walk chunks in file order.
        for chunk in reader:  # Lazy iterator reads only as far as needed.
            # Verify step ordering across the whole read chunk before filtering.
            previous_last = _check_non_decreasing(chunk["step"], previous_last, "Model B raw step")  # Enforce section 12.1 order check.
            # Refuse unexpected raw window names exactly like the old loader.
            unexpected = sorted(set(chunk["window"].unique()).difference(set(_MODEL_B_WINDOW_VALUES)))  # Same window-value validation.
            # Stop on an unexpected raw window label.
            if unexpected:  # Unexpected-window guard.
                raise RuntimeError(f"unexpected Model B window values: {unexpected}")  # Mirror old error text.
            # Identify rows beyond Model B train end 1056.
            beyond = chunk["step"].to_numpy() > _MODEL_B_ALLOWED_END  # Positional beyond-boundary mask.
            # Drop rows beyond the allowed step before any join.
            kept = chunk.loc[~beyond]  # Section 12.1 drop-before-join rule.
            # Append surviving rows when any exist.
            if len(kept):  # Avoid empty concat pieces.
                pieces.append(kept)  # Save retained rows.
            # Stop at first chunk containing a row beyond allowed end.
            if bool(beyond.any()):  # Section 12.1 early-stop rule.
                break  # Later chunks are never read or parsed.
    # Return an empty typed frame if no rows survived.
    if not pieces:  # Empty-result guard.
        return pd.DataFrame(columns=["event_sequence", "step", "isATO", "ato_scenario", "window"])  # Caller join will detect mismatch.
    # Concatenate allowed raw rows with a fresh RangeIndex.
    raw_allowed = pd.concat(pieces, ignore_index=True)  # Restore contiguous index.
    # Require unique raw event keys like the old loader.
    if not raw_allowed["event_sequence"].is_unique:  # Duplicate-key guard.
        raise RuntimeError("Model B raw file has duplicate event_sequence values")  # Mirror old error text.
    # Return retained raw rows up to step 1056.
    return raw_allowed  # Includes history and train rows only.


# Load Model B train rows only using section 12.1 chunked rules and report excluded history count.
def load_model_b_train(feature_dir, raw_path, chunksize=100000, expected_rows=None):  # Return train frame, feature columns, manifest.
    # Read allowed raw rows through step 1056 so history and train counts can be checked.
    raw_allowed = _read_model_b_raw(raw_path, chunksize)  # Chunked raw read up to step 1056.
    # Use the highest allowed event_sequence as the feature boundary.
    allowed_max = int(raw_allowed["event_sequence"].max()) if len(raw_allowed) else None  # Maximum retained feature key.
    # Load feature layers only through that boundary; history features are transient but non-test.
    features, manifest, feature_columns = _load_features_to_boundary(feature_dir, allowed_max, chunksize)  # Chunked feature read.
    # Join raw columns onto features with the old inner one-to-one join.
    merged = features.merge(raw_allowed, on="event_sequence", how="inner", validate="one_to_one")  # Same one-to-one join.
    # Require an exact one-to-one join in both directions.
    if len(merged) != len(features) or len(merged) != len(raw_allowed):  # Join completeness guard.
        raise RuntimeError(  # Mirror old mismatch failure.
            "Model B label join mismatch: "  # Same message prefix as old loader.
            f"features={len(features):,} raw={len(raw_allowed):,} merged={len(merged):,}"  # Include all counts.
        )  # Finish error call.
    # Rename the raw target to the common label column.
    merged = merged.rename(columns={"isATO": "label"})  # Same rename as old loader.
    # Cast label to int64 like the old loader.
    merged["label"] = merged["label"].astype(np.int64)  # Same label dtype as old loader.
    # Assign canonical windows with the frozen A2b helper.
    merged["window"] = [model_window("Model B", int(step)) for step in merged["step"].tolist()]  # Canonical window labels.
    # Refuse any allowed row outside the canonical history/train ranges.
    if bool((merged["window"] == "unassigned").any()):  # Window coverage guard.
        raise RuntimeError("Model B has rows outside the frozen windows")  # Avoid undefined window labels.
    # Count history rows excluded from returned train-only frame.
    history_count = int((merged["window"] == "history").sum())  # Report excluded history count for section 12.1(b).
    # Keep only Model B train rows 721-1056.
    result = merged.loc[merged["window"] == "train"].copy()  # History rows excluded from returned frame.
    # Guard that no test window label reached the returned train frame.
    assert_no_test_rows(result["window"])  # A2b no-test guard requested by section 12.1(d).
    # Report excluded history rows through frame attrs for section 12.1 count reporting.
    result.attrs["history_rows_excluded"] = history_count  # Allows A3 to verify recorded history count.
    # Enforce optional recorded row count against returned train rows.
    if expected_rows is not None and len(result) != expected_rows:  # Section 12.1(b) count guard.
        raise LoaderCountMismatch(f"Model B row count mismatch: expected {expected_rows}, got {len(result)}")  # Report mismatch.
    # Return train-only frame, ordered feature names, and manifest.
    return result, feature_columns, manifest  # Same tuple shape as old Model B loader with train-only rows.
