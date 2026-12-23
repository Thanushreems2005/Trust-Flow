# Purpose: Build time-safe account graphs, graph-only node features, sparse capped neighbor matrices, and dev-only Model A feature frames for A12a GraphSAGE.
# Inputs: Dev-only PaySim Model A edges/rows (steps 1-500 train, 501-620 validation), frozen feature tables and manifest under data/features/model_a, and toy edge frames in tests.
# Outputs: Sorted account nodes, five-column graph-only node feature arrays, row-normalized scipy sparse capped neighbor matrices, unique directed pair indices, and guarded Model A dev frames/feature lists.
# How to run: Imported by src/graphsage/sage_model.py, src/graphsage/step_run_graphsage.py, and tests/test_graphsage.py.
# Used by: the A12a GraphSAGE baseline pipeline; never reads test steps 621-743 and never writes data/ or models/.

# Use csv to stream raw PaySim rows and stop before any forbidden test row is materialized.
import csv

# Use math for finite window-start validation.
import math

# Resolve repository data and feature paths from this file location.
from pathlib import Path

# Use numpy for finite guards, node indexing, sparse pair construction, and feature arrays.
import numpy as np

# Use pandas for manifest/layer tables and in-memory dev frames.
import pandas as pd

# Use scipy.sparse for the sparse row-normalized neighbor aggregation matrix.
from scipy import sparse

# Reuse the frozen six-feature graph list and ablation selector from existing graph-ablation code.
from src.ablation.graph_ablation import GRAPH_FEATURES, select_ablated_features

# Reuse the frozen feature-contract guards and manifest readers from the Model A pipeline.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    manifest_layers,
    read_manifest,
    select_model_a_features,
)

# Resolve the repository root as two levels above src/graphsage/graph_build.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Point at the frozen Model A feature-table directory.
MODEL_A_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_a"

# Point at the raw PaySim file used read-only for dev edges and labels.
MODEL_A_RAW_PATH = REPO_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"

# Keep the two allowed Model A transaction types for graph edges.
ALLOWED_EDGE_TYPES = ("TRANSFER", "CASH_OUT")

# Freeze the inclusive Model A train window by step.
TRAIN_STEP_RANGE = (1, 500)

# Freeze the inclusive Model A validation window by step.
VALIDATION_STEP_RANGE = (501, 620)

# Freeze the forbidden Model A test window by step so guards can reject it.
TEST_STEP_RANGE = (621, 743)

# Use 60-step time-safety windows as specified.
WINDOW_WIDTH = 60

# List train windows in ascending order with a partial final 481-500 window.
TRAIN_WINDOWS = (
    (1, 60),
    (61, 120),
    (121, 180),
    (181, 240),
    (241, 300),
    (301, 360),
    (361, 420),
    (421, 480),
    (481, 500),
)

# List validation windows in ascending 60-step order.
VALIDATION_WINDOWS = (
    (501, 560),
    (561, 620),
)

# Combine train and validation windows for embedding construction.
ALL_WINDOWS = TRAIN_WINDOWS + VALIDATION_WINDOWS

# Name the five graph-only node input features in fixed order.
NODE_FEATURE_COLUMNS = (
    "in_degree",
    "out_degree",
    "log_sum_amount_in",
    "log_sum_amount_out",
    "distinct_counterparties",
)

# List labels, audit fields, balances, and raw IDs that must never enter node input features.
FORBIDDEN_NODE_FEATURE_COLUMNS = frozenset(
    (
        "label",
        "isFraud",
        "isFlaggedFraud",
        "isATO",
        "ato_scenario",
        "window",
        "step",
        "event_sequence",
        "nameOrig",
        "nameDest",
        "type",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
)

# Cap neighbor aggregation at 15 unique neighbors per node.
NEIGHBOR_CAP = 15

# Fix the deterministic graph-sampling and training seed.
SEED = 2026


# Convert a scalar or iterable of steps into a flat finite-checkable float array.
def _step_values(steps):
    # Wrap a scalar step so callers can pass either one step or an iterable.
    if np.isscalar(steps):
        # Build a one-element array for the scalar.
        return np.asarray([steps], dtype=float).reshape(-1)
    # Materialize an iterable once so generators are not consumed twice.
    return np.asarray(list(steps), dtype=float).reshape(-1)


# Reject any non-finite or forbidden Model A test-window step with ValueError.
def assert_no_test_steps(steps, test_range=TEST_STEP_RANGE):
    # Materialize steps once so both finite and range checks use the same values.
    values = _step_values(steps)
    # Require finite step values before the range comparison.
    if not np.isfinite(values).all():
        # Report non-finite steps rather than silently dropping them.
        raise ValueError("steps contain non-finite values")
    # Read the inclusive test bounds.
    low, high = test_range
    # Reject a malformed test range.
    if not np.isfinite(low) or not np.isfinite(high) or float(low) > float(high):
        # Report the invalid test range.
        raise ValueError("test_range must be a finite ordered pair")
    # Refuse any step inside the forbidden inclusive test range.
    if values.size and bool(((values >= float(low)) & (values <= float(high))).any()):
        # State the exact forbidden test window in the error.
        raise ValueError(
            f"test steps {int(low)}-{int(high)} are forbidden in A12a GraphSAGE"
        )
    # Return None explicitly so the guard reads as a check.
    return None


# Assert every edge step is strictly before the requested window start and not a test step.
def assert_window_time_safe(edge_steps, window_start, test_range=TEST_STEP_RANGE):
    # Materialize edge steps once for both guards and the max check.
    values = _step_values(edge_steps)
    # Refuse forbidden test steps before any window comparison.
    assert_no_test_steps(values, test_range)
    # Read the window start as a finite float.
    start = float(window_start)
    # Refuse a non-finite window start.
    if not math.isfinite(start):
        # Report the invalid window boundary.
        raise ValueError("window_start must be finite")
    # Require every edge step to be strictly less than the window start.
    if values.size and float(values.max()) >= start:
        # Report the maximum edge step and the window boundary.
        raise ValueError(
            f"edge step {float(values.max()):g} is not before window start {start:g}"
        )
    # Return None when the historical window contract holds.
    return None


# Build sorted node IDs and five graph-only node features from historical edges.
def build_node_features(edges, node_ids=None):
    # Require the minimal edge columns needed for node feature computation.
    required = {"nameOrig", "nameDest", "amount"}
    # Detect missing columns before accessing them.
    missing = required.difference(edges.columns)
    # Report missing edge columns clearly.
    if missing:
        # Raise a value error naming the missing columns.
        raise ValueError(f"edges missing columns: {sorted(missing)}")
    # Guard any provided step column against forbidden test rows.
    if "step" in edges.columns:
        # Reject test-step edges before computing any graph features.
        assert_no_test_steps(edges["step"].to_numpy())
    # Read sender IDs as strings in row order.
    sources = edges["nameOrig"].astype(str).to_numpy()
    # Read recipient IDs as strings in row order.
    destinations = edges["nameDest"].astype(str).to_numpy()
    # Read amounts as float64 for accumulation before log1p.
    amounts = edges["amount"].to_numpy(dtype=np.float64)
    # Require finite, non-negative amounts before graph feature sums.
    if not np.isfinite(amounts).all() or bool((amounts < 0.0).any()):
        # Report the invalid amount values.
        raise ValueError("edge amounts must be finite and non-negative")
    # Start node IDs from edge endpoints when no explicit node list is provided.
    node_parts = [sources, destinations]
    # Include explicit window-account nodes so cold/isolated accounts receive zero features.
    if node_ids is not None:
        # Normalize explicit node IDs to strings for consistent sorting and lookup.
        node_parts.append(np.asarray([str(value) for value in node_ids], dtype=object))
    # Concatenate available node arrays before sorting unique account IDs.
    all_accounts = np.concatenate(node_parts) if node_parts else np.array([], dtype=object)
    # Sort unique account IDs deterministically.
    nodes = np.unique(all_accounts.astype(str))
    # Count sorted unique nodes.
    node_count = int(nodes.size)
    # Return an empty feature matrix when there are no nodes.
    if node_count == 0:
        # Use float32 to match encoder inputs.
        return nodes, np.zeros((0, len(NODE_FEATURE_COLUMNS)), dtype=np.float32)
    # Map each sender ID to its position in the sorted node array.
    source_index = np.searchsorted(nodes, sources)
    # Map each recipient ID to its position in the sorted node array.
    destination_index = np.searchsorted(nodes, destinations)
    # Count incoming edges per node.
    in_degree = np.bincount(destination_index, minlength=node_count).astype(np.float32)
    # Count outgoing edges per node.
    out_degree = np.bincount(source_index, minlength=node_count).astype(np.float32)
    # Sum incoming edge amounts per node.
    sum_amount_in = np.bincount(destination_index, weights=amounts, minlength=node_count)
    # Sum outgoing edge amounts per node.
    sum_amount_out = np.bincount(source_index, weights=amounts, minlength=node_count)
    # Build undirected endpoint pairs for distinct counterparty counting.
    pair_low = np.minimum(source_index, destination_index)
    # Pair the higher endpoint index with the lower one.
    pair_high = np.maximum(source_index, destination_index)
    # Exclude self loops from counterparty counts.
    keep_pairs = pair_low != pair_high
    # Prepare a zero counterparty count vector for isolated nodes.
    distinct_counterparties = np.zeros(node_count, dtype=np.float32)
    # Count distinct counterparts only when at least one non-self edge exists.
    if bool(keep_pairs.any()):
        # Encode undirected pairs with int64 arithmetic for uniqueness.
        pair_codes = (
            pair_low[keep_pairs].astype(np.int64) * node_count
            + pair_high[keep_pairs].astype(np.int64)
        )
        # Deduplicate undirected counterparty pairs.
        unique_pairs = np.unique(pair_codes)
        # Decode unique pair low endpoints.
        unique_low = unique_pairs // node_count
        # Decode unique pair high endpoints.
        unique_high = unique_pairs % node_count
        # Count each unique counterparty once at both endpoint nodes.
        distinct_counterparties = np.bincount(
            np.concatenate([unique_low, unique_high]),
            minlength=node_count,
        ).astype(np.float32)
    # Assemble the five graph-only node features in fixed spec order.
    features = np.column_stack(
        (
            in_degree,
            out_degree,
            np.log1p(sum_amount_in).astype(np.float32),
            np.log1p(sum_amount_out).astype(np.float32),
            distinct_counterparties,
        )
    ).astype(np.float32)
    # Return sorted nodes and the graph-only feature matrix.
    return nodes, features


# Build a sparse row-normalized undirected neighbor mean matrix capped at neighbor_cap per node.
def build_neighbor_matrix(
    edges,
    node_ids=None,
    neighbor_cap=NEIGHBOR_CAP,
    seed=SEED,
):
    # Require the endpoint columns needed for adjacency construction.
    required = {"nameOrig", "nameDest"}
    # Detect missing columns before accessing them.
    missing = required.difference(edges.columns)
    # Report missing edge columns clearly.
    if missing:
        # Raise a value error naming the missing columns.
        raise ValueError(f"edges missing columns: {sorted(missing)}")
    # Guard any provided step column against forbidden test rows.
    if "step" in edges.columns:
        # Reject test-step edges before constructing adjacency.
        assert_no_test_steps(edges["step"].to_numpy())
    # Reject boolean or non-positive neighbor caps.
    if isinstance(neighbor_cap, bool) or not isinstance(neighbor_cap, int) or neighbor_cap < 1:
        # Report the invalid neighbor cap.
        raise ValueError("neighbor_cap must be a positive integer")
    # Reject boolean or non-integer seeds.
    if isinstance(seed, bool) or not isinstance(seed, int):
        # Report the invalid seed type.
        raise ValueError("seed must be an integer")
    # Read sender IDs as strings in row order.
    sources = edges["nameOrig"].astype(str).to_numpy()
    # Read recipient IDs as strings in row order.
    destinations = edges["nameDest"].astype(str).to_numpy()
    # Start node list from edge endpoints.
    node_parts = [sources, destinations]
    # Include explicit node IDs so isolated account nodes still have zero rows.
    if node_ids is not None:
        # Normalize explicit node IDs to strings for consistent sorting and lookup.
        node_parts.append(np.asarray([str(value) for value in node_ids], dtype=object))
    # Build sorted unique node IDs.
    nodes = np.unique(np.concatenate(node_parts).astype(str))
    # Count nodes for square matrix construction.
    node_count = int(nodes.size)
    # Return an empty matrix when there are no nodes or no edges.
    if node_count == 0 or sources.size == 0:
        # Use float32 CSR matrix with the expected square shape.
        return nodes, sparse.csr_matrix((node_count, node_count), dtype=np.float32)
    # Map sender IDs to sorted node indices.
    source_index = np.searchsorted(nodes, sources)
    # Map recipient IDs to sorted node indices.
    destination_index = np.searchsorted(nodes, destinations)
    # Collapse directed edges into unordered endpoint pairs.
    pair_low = np.minimum(source_index, destination_index)
    # Pair with the higher endpoint index.
    pair_high = np.maximum(source_index, destination_index)
    # Exclude self-loop neighbor pairs.
    keep_pairs = pair_low != pair_high
    # Return an all-zero matrix when only self loops or no valid edges exist.
    if not bool(keep_pairs.any()):
        # Keep the explicit node count in the empty sparse matrix.
        return nodes, sparse.csr_matrix((node_count, node_count), dtype=np.float32)
    # Encode unordered pairs for deduplication.
    pair_codes = (
        pair_low[keep_pairs].astype(np.int64) * node_count
        + pair_high[keep_pairs].astype(np.int64)
    )
    # Deduplicate account neighbor pairs.
    unique_pairs = np.unique(pair_codes)
    # Decode low endpoint indices.
    unique_low = (unique_pairs // node_count).astype(np.int64)
    # Decode high endpoint indices.
    unique_high = (unique_pairs % node_count).astype(np.int64)
    # Build symmetric row indices for an undirected neighbor relation.
    rows = np.concatenate([unique_low, unique_high])
    # Build symmetric column indices for an undirected neighbor relation.
    cols = np.concatenate([unique_high, unique_low])
    # Use unit weights before row normalization.
    values = np.ones(rows.size, dtype=np.float32)
    # Construct the symmetric binary adjacency as CSR.
    adjacency = sparse.csr_matrix((values, (rows, cols)), shape=(node_count, node_count), dtype=np.float32)
    # Sort each row's neighbor indices so deterministic cap sampling uses sorted neighbors.
    adjacency.sort_indices()
    # Read CSR indptr for row slicing.
    indptr = adjacency.indptr
    # Read CSR column indices for neighbor IDs.
    indices = adjacency.indices
    # Compute degree per node.
    degrees = np.diff(indptr)
    # Cap each row count at neighbor_cap.
    capped_degrees = np.minimum(degrees, neighbor_cap).astype(np.int64)
    # Build the new CSR indptr after capping.
    capped_indptr = np.empty(node_count + 1, dtype=np.int64)
    # Start the CSR indptr at zero.
    capped_indptr[0] = 0
    # Fill cumulative row lengths.
    np.cumsum(capped_degrees, out=capped_indptr[1:])
    # Allocate column indices for capped rows.
    capped_indices = np.empty(int(capped_indptr[-1]), dtype=indices.dtype)
    # Create one deterministic RNG stream fixed per graph construction.
    rng = np.random.default_rng(seed)
    # Process rows in sorted node order so the RNG stream is deterministic.
    for node_position in range(node_count):
        # Read the original row degree.
        degree = int(degrees[node_position])
        # Skip empty rows because their neighbor mean is zero.
        if degree == 0:
            # Continue to the next node.
            continue
        # Read original start and end offsets.
        start = int(indptr[node_position])
        # Read original row end offset.
        end = int(indptr[node_position + 1])
        # Read new row start offset.
        new_start = int(capped_indptr[node_position])
        # Read new row end offset.
        new_end = int(capped_indptr[node_position + 1])
        # Keep all neighbors when the row is within the cap.
        if degree <= neighbor_cap:
            # Copy neighbor IDs unchanged.
            capped_indices[new_start:new_end] = indices[start:end]
        # Sample exactly neighbor_cap sorted neighbors when above the cap.
        else:
            # Select positions without replacement from the sorted neighbor row.
            chosen_positions = rng.choice(degree, size=neighbor_cap, replace=False)
            # Sort chosen positions so neighbor IDs remain sorted.
            chosen_positions.sort()
            # Copy only the selected neighbor IDs.
            capped_indices[new_start:new_end] = indices[start + chosen_positions]
    # Prepare inverse row degree weights for mean aggregation.
    inverse = np.zeros(node_count, dtype=np.float32)
    # Fill positive-degree rows with 1 / capped_degree.
    positive_rows = capped_degrees > 0
    # Compute the reciprocal for non-empty rows only.
    inverse[positive_rows] = 1.0 / capped_degrees[positive_rows].astype(np.float32)
    # Repeat each row weight for every retained neighbor entry.
    normalized_values = np.repeat(inverse, capped_degrees).astype(np.float32)
    # Build the row-normalized capped CSR neighbor mean matrix.
    neighbor_matrix = sparse.csr_matrix(
        (normalized_values, capped_indices, capped_indptr),
        shape=(node_count, node_count),
        dtype=np.float32,
    )
    # Return sorted nodes and the sparse neighbor mean matrix.
    return nodes, neighbor_matrix


# Stream raw PaySim rows only up to the validation boundary and return emitted Model A dev rows.
def load_dev_raw(raw_path=MODEL_A_RAW_PATH, max_step=VALIDATION_STEP_RANGE[1]):
    # Require a positive integer boundary inside the development windows.
    if int(max_step) < 1:
        # Report the invalid boundary.
        raise ValueError("max_step must be positive")
    # Refuse any configured boundary that would enter or exceed the forbidden test window.
    if int(max_step) >= int(TEST_STEP_RANGE[0]):
        # Report the dev-boundary violation.
        raise ValueError("max_step must stay below the forbidden test window")
    # Open the raw CSV as UTF-8 text without writing it.
    with Path(raw_path).open("r", encoding="utf-8", newline="") as handle:
        # Create a streaming CSV reader to avoid loading test rows into a DataFrame.
        reader = csv.reader(handle)
        # Read the header row.
        header = next(reader)
        # Map required column names to positions.
        positions = {name: header.index(name) for name in ("step", "type", "nameOrig", "nameDest", "amount", "isFraud")}
        # Collect only emitted dev rows with their raw zero-based event sequence.
        collected = []
        # Enumerate raw data rows starting after the header.
        for raw_index, row in enumerate(reader):
            # Skip an unexpected empty line while preserving the raw row counter.
            if not row:
                # Continue to the next line.
                continue
            # Parse the step as an integer before any other fields.
            step = int(row[positions["step"]])
            # Stop before collecting any row past the allowed dev boundary.
            if step > int(max_step):
                # Break once PaySim's ordered rows pass the validation boundary.
                break
            # Refuse an unexpected forbidden test step even below the configured boundary.
            if int(TEST_STEP_RANGE[0]) <= step <= int(TEST_STEP_RANGE[1]):
                # Raise without the per-row numpy overhead of the shared guard.
                raise ValueError(
                    f"test steps {TEST_STEP_RANGE[0]}-{TEST_STEP_RANGE[1]} are forbidden in A12a GraphSAGE"
                )
            # Read the transaction type string.
            transaction_type = row[positions["type"]]
            # Skip transaction types outside Model A's allowed two types.
            if transaction_type not in ALLOWED_EDGE_TYPES:
                # Continue streaming the next raw row.
                continue
            # Append one emitted dev row with raw row index and label.
            collected.append(
                (
                    raw_index,
                    step,
                    transaction_type,
                    row[positions["nameOrig"]],
                    row[positions["nameDest"]],
                    float(row[positions["amount"]]),
                    int(row[positions["isFraud"]]),
                )
            )
    # Name the dev raw frame columns in fixed order.
    columns = [
        "event_sequence",
        "step",
        "type",
        "nameOrig",
        "nameDest",
        "amount",
        "label",
    ]
    # Build the dev raw frame from streamed emitted rows.
    frame = pd.DataFrame(collected, columns=columns)
    # Guard the collected steps against forbidden test rows as a final assertion.
    assert_no_test_steps(frame["step"].to_numpy())
    # Require every collected step to stay inside the dev range.
    if len(frame) and int(frame["step"].max()) > int(VALIDATION_STEP_RANGE[1]):
        # Report any accidental post-dev step.
        raise RuntimeError("dev raw loader collected steps past the validation boundary")
    # Return the guarded dev-only emitted raw frame.
    return frame


# Load only dev Model A feature rows, join dev labels, and enforce test-step guards.
def load_dev_model_a(
    feature_dir=MODEL_A_FEATURE_DIR,
    raw_path=MODEL_A_RAW_PATH,
    max_step=VALIDATION_STEP_RANGE[1],
):
    # Stream raw dev emitted rows up to the requested dev-only step boundary.
    raw_dev = load_dev_raw(raw_path, max_step=max_step)
    # Read the frozen feature manifest.
    manifest = read_manifest(feature_dir)
    # Read the manifest's layer order without loading test rows.
    layers = manifest_layers(manifest)
    # List all manifest feature columns in fixed manifest order.
    feature_columns = manifest["column"].tolist()
    # Prepare per-layer dev-only feature frames.
    frames = []
    # Walk each frozen feature layer in manifest order.
    for layer in layers:
        # Resolve the layer CSV path under data/features/model_a.
        path = Path(feature_dir) / f"{layer}.csv"
        # Read only the number of dev emitted rows so no test-window feature row is loaded.
        layer_frame = pd.read_csv(path, nrows=int(len(raw_dev)))
        # Require the layer table to contain the event key.
        if "event_sequence" not in layer_frame.columns:
            # Refuse a malformed layer table.
            raise RuntimeError(f"{path} is missing event_sequence")
        # Read this layer's manifest columns.
        layer_columns = manifest.loc[manifest["layer"] == layer, "column"].tolist()
        # Detect missing manifest feature columns.
        missing = set(layer_columns).difference(layer_frame.columns)
        # Refuse a layer table that does not match its manifest.
        if missing:
            # Report the missing feature columns.
            raise RuntimeError(f"{path} missing manifest columns: {sorted(missing)}")
        # Require the dev-only event_sequence rows to align exactly with streamed raw dev rows.
        if not layer_frame["event_sequence"].astype(np.int64).reset_index(drop=True).equals(
            raw_dev["event_sequence"].astype(np.int64).reset_index(drop=True)
        ):
            # Stop before joining misaligned rows.
            raise RuntimeError(f"{path} dev event_sequence rows do not match raw dev rows")
        # Keep only the event key and this layer's manifest feature columns.
        frames.append(layer_frame[["event_sequence", *layer_columns]].copy())
    # Refuse an empty layer selection.
    if not frames:
        # Report the missing manifest layers.
        raise RuntimeError("no Model A feature layers available")
    # Start with the first layer frame.
    combined = frames[0]
    # Append remaining layers positionally after exact event-key verification.
    for frame in frames[1:]:
        # Require identical event keys before horizontal concatenation.
        if not combined["event_sequence"].astype(np.int64).reset_index(drop=True).equals(
            frame["event_sequence"].astype(np.int64).reset_index(drop=True)
        ):
            # Refuse misaligned frozen feature layers.
            raise RuntimeError("Model A feature layers have different event_sequence order")
        # Append the layer without repeating the key.
        combined = pd.concat([combined, frame.drop(columns=["event_sequence"])], axis=1)
    # Cast feature columns to float32 to match the frozen pipeline.
    combined[feature_columns] = combined[feature_columns].astype(np.float32)
    # Exclude raw copies of manifest features so pandas cannot suffix-collide the frozen feature names.
    raw_overlap = [name for name in feature_columns if name in raw_dev.columns]
    # Keep only raw row metadata, labels, and graph IDs/amount supplied by the manifest feature path.
    raw_for_join = raw_dev.drop(columns=raw_overlap)
    # Join raw dev rows onto the frozen dev feature rows by event_sequence.
    merged = combined.merge(raw_for_join, on="event_sequence", how="inner", validate="one_to_one")
    # Require every manifest feature name to survive the join exactly once.
    missing_features = [name for name in feature_columns if name not in merged.columns]
    # Refuse any renamed or missing manifest feature column.
    if missing_features:
        # Report the broken feature-column contract before any selection.
        raise RuntimeError(f"Model A dev merge lost manifest feature columns: {missing_features}")
    # Require an exact one-to-one join in both directions.
    if len(merged) != len(raw_dev) or len(merged) != len(combined):
        # Report the join mismatch before any modelling.
        raise RuntimeError(
            f"Model A dev join mismatch: features={len(combined):,} raw={len(raw_dev):,} merged={len(merged):,}"
        )
    # Guard the merged dev frame against forbidden test steps.
    assert_no_test_steps(merged["step"].to_numpy())
    # Return the dev-only frame, all manifest columns, and the manifest.
    return merged.reset_index(drop=True), feature_columns, manifest


# Derive the frozen 27- and 21-feature lists from the selected dev train window using existing ablation code.
def derive_feature_sets(frame, feature_columns, train_range=TRAIN_STEP_RANGE):
    # Guard the requested train window bounds against forbidden test steps.
    assert_no_test_steps([train_range[0], train_range[1]])
    # Select the frozen Model A training rows only.
    train_frame = frame.loc[frame["step"].between(*train_range)].copy()
    # Apply the frozen Model A TRAIN drop rule.
    features_27, dropped = select_model_a_features(train_frame, list(feature_columns))
    # Refuse forbidden feature names after selection.
    assert_no_forbidden_features(features_27)
    # Remove exactly the frozen six M4 graph features to obtain the 21 non-graph features.
    features_21, removed_graph = select_ablated_features(features_27, GRAPH_FEATURES)
    # Require the exact frozen feature counts from the graph-ablation contract.
    if len(features_27) != 27 or len(features_21) != 21 or len(removed_graph) != 6:
        # Stop on a changed feature contract.
        raise RuntimeError(
            f"unexpected Model A feature counts: 27={len(features_27)} 21={len(features_21)} removed={len(removed_graph)}"
        )
    # Return feature lists and the dropped-column audit.
    return list(features_27), list(features_21), list(removed_graph), dropped


# Build sorted node IDs and index rows for a list of account IDs.
def account_index(node_ids):
    # Normalize and sort unique account IDs as strings.
    nodes = np.unique(np.asarray([str(value) for value in node_ids], dtype=object))
    # Return sorted nodes and a lookup from account ID string to index.
    return nodes, {str(value): index for index, value in enumerate(nodes.tolist())}


# Return unique directed account-pair indices in sorted node order for positive link training.
def directed_pair_indices(edges, nodes):
    # Read sender IDs as strings.
    sources = edges["nameOrig"].astype(str).to_numpy()
    # Read recipient IDs as strings.
    destinations = edges["nameDest"].astype(str).to_numpy()
    # Return an empty pair array when there are no edges.
    if sources.size == 0:
        # Use int64 with an explicit two-column shape.
        return np.zeros((0, 2), dtype=np.int64)
    # Map sender IDs to sorted node positions.
    source_index = np.searchsorted(nodes, sources)
    # Map recipient IDs to sorted node positions.
    destination_index = np.searchsorted(nodes, destinations)
    # Exclude self-loop pairs from positive links.
    keep = source_index != destination_index
    # Return empty pairs when no non-self links exist.
    if not bool(keep.any()):
        # Use int64 with an explicit two-column shape.
        return np.zeros((0, 2), dtype=np.int64)
    # Count nodes for pair-code encoding.
    node_count = int(len(nodes))
    # Encode directed pairs uniquely with int64 arithmetic.
    pair_codes = source_index[keep].astype(np.int64) * node_count + destination_index[keep].astype(np.int64)
    # Deduplicate directed pairs in sorted code order.
    unique_codes = np.unique(pair_codes)
    # Decode sender node indices.
    pair_sources = unique_codes // node_count
    # Decode recipient node indices.
    pair_destinations = unique_codes % node_count
    # Return the unique directed pair index matrix.
    return np.column_stack((pair_sources, pair_destinations)).astype(np.int64)


# Select only the edge columns needed by GraphSAGE and enforce Model A type guards.
def extract_graph_edges(frame):
    # Guard every row against forbidden test steps before edge extraction.
    assert_no_test_steps(frame["step"].to_numpy())
    # Require payload and transaction types to be present in the dev frame.
    if "type" in frame.columns:
        # Require every row to be one of the two allowed Model A types.
        allowed = frame["type"].astype(str).isin(ALLOWED_EDGE_TYPES)
        # Refuse unexpected transaction types rather than silently keeping them.
        if not bool(allowed.all()):
            # Report the unexpected transaction types.
            unexpected = sorted(set(frame.loc[~allowed, "type"].astype(str)))
            # Raise a clear type-contract error.
            raise ValueError(f"unexpected Model A transaction types: {unexpected}")
    # Keep only graph edge columns so labels cannot enter GraphSAGE training.
    edges = frame.loc[:, ["step", "nameOrig", "nameDest", "amount"]].copy()
    # Return a positional edge frame without labels or raw balances.
    return edges.reset_index(drop=True)


# Filter edges to a single window's strictly historical prefix and enforce guards.
def historical_edges_for_window(edges, window_start):
    # Require finite edges and no forbidden test rows.
    assert_no_test_steps(edges["step"].to_numpy())
    # Select only edges with step strictly before the window start.
    historical = edges.loc[edges["step"] < int(window_start)].copy()
    # Assert the selected historical edge maximum is strictly before window start.
    assert_window_time_safe(historical["step"].to_numpy(), window_start)
    # Return the guarded historical edge frame.
    return historical.reset_index(drop=True)


# Return rows for a window from a dev frame and assert the step bounds are dev-only.
def rows_for_window(frame, window_bounds):
    # Read the inclusive window start and end.
    start, end = window_bounds
    # Guard the requested window bounds against the forbidden test range.
    assert_no_test_steps([start, end])
    # Select rows inside the inclusive window.
    rows = frame.loc[frame["step"].between(int(start), int(end))].copy()
    # Return the window rows without touching any test step.
    return rows.reset_index(drop=True)
