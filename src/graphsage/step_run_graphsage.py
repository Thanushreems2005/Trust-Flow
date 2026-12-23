# Purpose: Run the pre-registered A12a GraphSAGE baseline for Model A with time-safe dev windows, frozen XGBoost settings, and account-clustered bootstrap comparisons.
# Inputs: Streamed PaySim dev rows only (steps 1-500 train, 501-620 validation), frozen Model A feature tables and dev_selection.json, and frozen joblib hashes (read-only).
# Outputs: One aggregate-only one-shot docs/graphsage-raw.json containing metrics, gate outcome, hashes, settings, and no row-level predictions, labels, embeddings, or account IDs.
# How to run: .venv\Scripts\python.exe -m src.graphsage.step_run_graphsage (full run, refuses to overwrite docs/graphsage-raw.json) or add --smoke for the dev-only no-write check.
# Used by: the A12a GraphSAGE baseline report; downstream XGBoost models are fit in memory only and never written under models/.

# Parse the optional --smoke CLI flag.
import argparse

# Read CLI arguments when invoked as a module.
import sys

# Measure per-stage wall-clock timings for smoke and full runs.
import time

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 hashes before and after the run to prove frozen artifacts are unchanged.
import hashlib

# Read and write the committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for arrays, bootstrap sampling, and finite guards.
import numpy as np

# Use pandas for dev frames and embedding column tables.
import pandas as pd

# Use scikit-learn ranking metrics for reported validation metrics and the gate.
from sklearn.metrics import average_precision_score, roc_auc_score

# Use PyTorch only to construct tensors passed to the GraphSAGE encoder.
import torch

# Reuse the frozen graph-ablation graph feature list and bootstrap settings.
from src.ablation.graph_ablation import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CI_LEVEL,
    GRAPH_FEATURES,
)

# Reuse frozen Model A feature-matrix guards and JSON/XGBoost helpers.
from src.models.model_utils import load_json, xgboost_factory
from src.models.step01_load_training_tables import feature_matrix

# Reuse GraphSAGE graph construction helpers and dev-only loaders.
from src.graphsage.graph_build import (
    ALL_WINDOWS,
    MODEL_A_FEATURE_DIR,
    MODEL_A_RAW_PATH,
    NEIGHBOR_CAP,
    SEED,
    TEST_STEP_RANGE,
    TRAIN_STEP_RANGE,
    VALIDATION_STEP_RANGE,
    assert_no_test_steps,
    build_neighbor_matrix,
    build_node_features,
    derive_feature_sets,
    directed_pair_indices,
    extract_graph_edges,
    historical_edges_for_window,
    load_dev_model_a,
)

# Reuse the plain PyTorch GraphSAGE model and deterministic training helpers.
from src.graphsage.sage_model import (
    EPOCHS,
    HIDDEN_DIM,
    LEARNING_RATE,
    OUTPUT_DIM,
    encode_embeddings,
    train_link_prediction,
)

# Resolve the repository root as two levels above src/graphsage/step_run_graphsage.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model A selection and recorded validation metrics here.
MODEL_A_DEV_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Hash the frozen Model A XGBoost joblib before and after the run.
MODEL_A_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Write the one-shot aggregate output JSON here.
RAW_PATH = REPO_ROOT / "docs" / "graphsage-raw.json"

# Freeze the dev-only smoke train steps.
SMOKE_TRAIN_STEP_RANGE = (1, 120)

# Freeze the dev-only smoke check steps.
SMOKE_CHECK_STEP_RANGE = (121, 180)

# Stop smoke data loading at the dev-only check boundary.
SMOKE_MAX_STEP = 180

# Use the three time-safe smoke windows covering steps 1-180.
SMOKE_WINDOWS = ((1, 60), (61, 120), (121, 180))

# Fix smoke unsupervised training to two epochs.
SMOKE_EPOCHS = 2

# Fix smoke bootstrap to 20 resamples.
SMOKE_BOOTSTRAP_RESAMPLES = 20

# Require the 27-feature baseline to reproduce the recorded PR-AUC within this tolerance.
GATE_TOLERANCE = 1e-3

# Refuse aggregate JSON containing any list longer than this aggregate bound.
MAX_LIST_LENGTH = 1000

# Freeze the forbidden Model A test-step range for explicit guards.
MODEL_A_TEST_RANGE = TEST_STEP_RANGE

# Name the three pre-registered comparison feature sets.
SET_A = "a_21_non_graph"
SET_B = "b_27_full"
SET_C = "c_53_with_graphsage_embeddings"

# Fix the paired difference labels in pre-registered report order.
DIFFERENCE_PAIRS = (
    ("b_minus_a", SET_B, SET_A),
    ("c_minus_a", SET_C, SET_A),
    ("c_minus_b", SET_C, SET_B),
)

# Record the required interpretation limits verbatim from the specification.
LIMITS = (
    "Simulated PaySim data, not real account-takeover transactions.",
    "Validation split only; no test-window claims.",
    "Descriptive baseline comparison; no pass/fail conclusion.",
    "One fixed seed (2026); no seed-robustness claim.",
    "GraphSAGE training is unsupervised and may learn structural patterns only weakly related to the supervised fraud label.",
    "Feature set (c) may not improve over (b); all three are reported regardless.",
)


# Print one stage timing immediately so long runs expose failures before completion.
def print_stage_timing(stage, started_at, details=""):
    # Measure elapsed wall-clock seconds for this stage.
    elapsed = float(time.perf_counter() - started_at)
    # Append optional stage details after the elapsed time.
    suffix = f" {details}" if details else ""
    # Print and flush the line so redirected logs show progress before a later crash.
    print(f"[GraphSAGE] stage={stage} seconds={elapsed:.2f}{suffix}", flush=True)
    # Return the elapsed seconds for optional accumulation.
    return elapsed


# Print per-window row counts for the active dev-only split configuration.
def print_window_row_counts(frame, window_list, mode):
    # Walk every configured window in ascending order.
    for start, end in window_list:
        # Count rows inside this inclusive window.
        count = int(frame["step"].between(int(start), int(end)).sum())
        # Print the mode, window bounds, and row count.
        print(
            f"[GraphSAGE] mode={mode} window={int(start)}-{int(end)} rows={count}",
            flush=True,
        )


# Assert and print matrix/label row alignment for one named feature set.
def assert_matrix_label_alignment(name, x_train, y_train, x_valid, y_valid):
    # Count training matrix rows and training label values.
    train_rows = int(len(x_train))
    # Count flattened training label values.
    train_labels = int(np.asarray(y_train).reshape(-1).size)
    # Count validation matrix rows.
    valid_rows = int(len(x_valid))
    # Count flattened validation label values.
    valid_labels = int(np.asarray(y_valid).reshape(-1).size)
    # Read training matrix column counts when available.
    train_cols = int(x_train.shape[1]) if hasattr(x_train, "shape") and len(x_train.shape) > 1 else 0
    # Read validation matrix column counts when available.
    valid_cols = int(x_valid.shape[1]) if hasattr(x_valid, "shape") and len(x_valid.shape) > 1 else 0
    # Print row counts and shapes for smoke and full run traceability.
    print(
        f"[GraphSAGE] alignment={name} train_rows={train_rows} train_labels={train_labels} "
        f"train_shape=({train_rows},{train_cols}) valid_rows={valid_rows} "
        f"valid_labels={valid_labels} valid_shape=({valid_rows},{valid_cols})",
        flush=True,
    )
    # Stop on any training row/label mismatch.
    if train_rows != train_labels:
        # Report exact counts for the broken training alignment.
        raise ValueError(
            f"{name} training matrix and labels have different lengths: "
            f"matrix={train_rows} labels={train_labels}"
        )
    # Stop on any validation row/label mismatch.
    if valid_rows != valid_labels:
        # Report exact counts for the broken validation alignment.
        raise ValueError(
            f"{name} validation matrix and labels have different lengths: "
            f"matrix={valid_rows} labels={valid_labels}"
        )
    # Return exact counts for callers that print summaries.
    return train_rows, train_cols, valid_rows, valid_cols


# Compute the SHA-256 hex digest of one frozen artifact.
def sha256_file(path):
    # Read the unchanged bytes and hash them.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Refuse to overwrite an existing raw output so the run stays one-shot.
def assert_output_absent(path):
    # Resolve the output path.
    target = Path(path)
    # Detect an existing output from an earlier run.
    if target.exists():
        # Stop before any fitting or writing.
        raise RuntimeError(f"GraphSAGE baseline already ran; refusing to overwrite {target}")
    # Return None when the output is absent.
    return None


# Re-hash one artifact and stop if its bytes changed during the run.
def assert_hash_unchanged(path, before):
    # Compute the after hash.
    after = sha256_file(path)
    # Stop when the frozen artifact changed.
    if after != before:
        # Report both hashes for diagnosis.
        raise RuntimeError(f"{path} changed during GraphSAGE run: {before} -> {after}")
    # Return the matching after hash.
    return after


# Compare recomputed and recorded full-feature PR-AUC and stop on mismatch.
def check_gate(recorded_pr_auc, recomputed_pr_auc, tolerance=GATE_TOLERANCE):
    # Read the recorded value as a float.
    recorded = float(recorded_pr_auc)
    # Read the recomputed value as a float.
    recomputed = float(recomputed_pr_auc)
    # Require both gate values to be finite.
    if not np.isfinite(recorded) or not np.isfinite(recomputed):
        # Report the non-finite gate problem.
        raise ValueError("gate values must be finite")
    # Compute the absolute difference.
    abs_diff = abs(recorded - recomputed)
    # Allow a tiny binary float margin so an exact 1e-3 boundary counts as inside.
    passed = abs_diff <= float(tolerance) + 1e-12
    # Build the gate record for JSON.
    result = {
        "recorded_pr_auc": recorded,
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": float(tolerance),
        "passed": bool(passed),
    }
    # Stop the run when the gate fails.
    if not passed:
        # Report both values, the difference, and the tolerance.
        raise RuntimeError(
            f"reproduction gate failed: recorded={recorded:.12g} recomputed={recomputed:.12g} "
            f"abs_diff={abs_diff:.12g} tolerance={float(tolerance):.12g}"
        )
    # Return the passing gate record.
    return result


# Refuse aggregate JSON containing any row-level-sized list.
def assert_aggregates_only(payload, max_list=MAX_LIST_LENGTH):
    # Walk dictionaries and lists recursively without emitting row-level data.
    def _walk(node):
        # Inspect dictionary values at this level.
        if isinstance(node, dict):
            # Visit every child value.
            for value in node.values():
                # Recurse into the child value.
                _walk(value)
        # Inspect list and tuple containers.
        elif isinstance(node, (list, tuple)):
            # Refuse any list that could hold row-level records.
            if len(node) > int(max_list):
                # Report the offending list length.
                raise ValueError(
                    f"aggregate output contains a list of length {len(node)} > {int(max_list)}"
                )
            # Visit every item in the allowed list.
            for item in node:
                # Recurse into the item.
                _walk(item)
    # Start the recursive walk at the payload root.
    _walk(payload)
    # Return None when the payload is aggregate-only.
    return None


# Compute PR-AUC, ROC-AUC, row count, and positives for one validation path.
def compute_metrics(y_true, scores):
    # Read labels as a flat integer array.
    labels = np.asarray(y_true, dtype=int).reshape(-1)
    # Read scores as a flat float array.
    values = np.asarray(scores, dtype=float).reshape(-1)
    # Require aligned validation labels and scores.
    if labels.size != values.size:
        # Report the metric length mismatch.
        raise ValueError("validation labels and scores have different lengths")
    # Refuse NaN or infinite scores.
    if not np.isfinite(values).all():
        # Report the non-finite scores.
        raise ValueError("scores contain NaN")
    # Refuse empty or single-class labels because ranking metrics are undefined.
    if labels.size == 0 or labels.min() == labels.max():
        # Report the metric problem.
        raise ValueError("metrics need non-empty two-class labels")
    # Guard validation steps against the forbidden test range in the caller; return aggregates.
    return {
        # Use average precision to match the frozen pipeline's PR-AUC.
        "pr_auc": float(average_precision_score(labels, values)),
        # Use the standard ROC-AUC.
        "roc_auc": float(roc_auc_score(labels, values)),
        # Record the number of scored validation rows.
        "rows": int(labels.size),
        # Record the number of scored validation positives.
        "positives": int(labels.sum()),
    }


# Fit one frozen-hyperparameter XGBoost model in memory and score validation matrices.
def fit_and_score_matrices(x_train, y_train, x_valid, y_valid, params, name="feature_set"):
    # Read training labels as a flat integer array.
    y_train_values = np.asarray(y_train, dtype=int).reshape(-1)
    # Read validation labels as a flat integer array.
    y_valid_values = np.asarray(y_valid, dtype=int).reshape(-1)
    # Require and print exact matrix/label row alignment before fitting.
    assert_matrix_label_alignment(name, x_train, y_train_values, x_valid, y_valid_values)
    # Build a fresh XGBoost estimator with frozen Model A hyperparameters.
    model = xgboost_factory(params, y_train_values)
    # Fit in memory only; no artifact is saved anywhere.
    model.fit(x_train, y_train_values)
    # Score validation positives with the fitted estimator.
    scores = np.asarray(model.predict_proba(x_valid)[:, 1], dtype=float)
    # Compute aggregate validation metrics from the in-memory scores.
    metrics = compute_metrics(y_valid_values, scores)
    # Return only scores and aggregate metrics so the estimator can be released.
    return scores, metrics


# Fit one frozen-hyperparameter XGBoost model in memory and score validation rows.
def fit_and_score_feature_set(train_frame, valid_frame, feature_columns, params, name=SET_A):
    # Build the training matrix using the frozen feature contract guard.
    x_train = feature_matrix(train_frame, list(feature_columns))
    # Build the validation matrix with the same feature order.
    x_valid = feature_matrix(valid_frame, list(feature_columns))
    # Delegate fitting, scoring, and aggregate metrics to the matrix helper.
    return fit_and_score_matrices(
        x_train,
        train_frame["label"].to_numpy(dtype=int),
        x_valid,
        valid_frame["label"].to_numpy(dtype=int),
        params,
        name=name,
    )


# Train the unsupervised GraphSAGE encoder on the configured dev train edges only.
def train_graphsage_model(
    train_edges,
    hidden_dim=HIDDEN_DIM,
    output_dim=OUTPUT_DIM,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    neighbor_cap=NEIGHBOR_CAP,
    seed=SEED,
    train_step_range=TRAIN_STEP_RANGE,
):
    # Refuse labels or audit columns in GraphSAGE training input.
    forbidden = {"label", "isFraud", "isFlaggedFraud", "isATO", "ato_scenario"}
    # Detect any forbidden column present in the passed edge frame.
    present_forbidden = sorted(forbidden.intersection(train_edges.columns))
    # Stop if a caller accidentally passes labels into unsupervised training.
    if present_forbidden:
        # Report the forbidden columns.
        raise ValueError(f"GraphSAGE training received forbidden columns: {present_forbidden}")
    # Guard every training edge step against forbidden test rows.
    assert_no_test_steps(train_edges["step"].to_numpy())
    # Guard the configured train step bounds against forbidden test steps.
    assert_no_test_steps([train_step_range[0], train_step_range[1]])
    # Require every training edge to be inside the configured dev train range.
    if not bool(train_edges["step"].between(*train_step_range).all()):
        # Report any out-of-train-range edge.
        raise ValueError(
            f"GraphSAGE training edges must be within steps {int(train_step_range[0])}-{int(train_step_range[1])}"
        )
    # Build sorted train-graph nodes and five graph-only node features.
    nodes, features = build_node_features(train_edges)
    # Build the sparse capped row-normalized neighbor mean matrix on the same nodes.
    neighbor_nodes, neighbor_matrix = build_neighbor_matrix(
        train_edges,
        node_ids=nodes,
        neighbor_cap=int(neighbor_cap),
        seed=int(seed),
    )
    # Require both graph builders to produce identical sorted node orders.
    if not np.array_equal(nodes, neighbor_nodes):
        # Report the node-order mismatch.
        raise RuntimeError("GraphSAGE training graph node orders differ")
    # Build unique directed positive account-pair indices from train edges only.
    positive_pairs = directed_pair_indices(train_edges, nodes)
    # Require positive links for unsupervised link prediction.
    if positive_pairs.size == 0:
        # Report the missing positive links.
        raise ValueError("GraphSAGE training graph has no positive links")
    # Convert node features to a float32 torch tensor.
    feature_tensor = torch.tensor(features, dtype=torch.float32)
    # Convert positive pair indices to a long torch tensor.
    positive_tensor = torch.tensor(positive_pairs, dtype=torch.long)
    # Train the two-layer mean GraphSAGE encoder with deterministic seed 2026.
    model, losses, _embeddings = train_link_prediction(
        feature_tensor,
        neighbor_matrix,
        positive_tensor,
        hidden_dim=int(hidden_dim),
        output_dim=int(output_dim),
        epochs=int(epochs),
        learning_rate=float(learning_rate),
        seed=int(seed),
    )
    # Release final training embeddings to save memory before window inference.
    del _embeddings
    # Build aggregate training metadata without labels or row-level data.
    metadata = {
        "training_steps": list(train_step_range),
        "uses_labels": False,
        "loss": "unsupervised_link_prediction_bce_with_negatives",
        "node_count": int(len(nodes)),
        "positive_pair_count": int(len(positive_pairs)),
        "node_feature_dim": int(features.shape[1]),
        "hidden_dim": int(hidden_dim),
        "output_dim": int(output_dim),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "neighbor_cap": int(neighbor_cap),
        "seed": int(seed),
        "epoch_losses": [float(value) for value in losses],
    }
    # Return the encoder and aggregate training metadata.
    return model, metadata


# Encode sender and recipient GraphSAGE embeddings for every dev window safely.
def build_window_embedding_table(
    frame,
    edges,
    model,
    windows=ALL_WINDOWS,
    neighbor_cap=NEIGHBOR_CAP,
    seed=SEED,
    output_dim=OUTPUT_DIM,
):
    # Require every frame row to stay in dev steps only.
    assert_no_test_steps(frame["step"].to_numpy())
    # Require every edge row to stay in dev steps only.
    assert_no_test_steps(edges["step"].to_numpy())
    # Require the account and step columns needed for window embedding lookup.
    needed = {"step", "nameOrig", "nameDest"}
    # Detect missing frame columns.
    missing = needed.difference(frame.columns)
    # Report missing frame columns.
    if missing:
        # Raise a clear value error.
        raise ValueError(f"frame missing window embedding columns: {sorted(missing)}")
    # Allocate sender embeddings in frame row order.
    sender_embeddings = np.zeros((len(frame), int(output_dim)), dtype=np.float32)
    # Allocate recipient embeddings in frame row order.
    recipient_embeddings = np.zeros((len(frame), int(output_dim)), dtype=np.float32)
    # Track which rows received time-safe window embeddings.
    assigned = np.zeros(len(frame), dtype=bool)
    # Walk the pre-registered windows in ascending order.
    for window_bounds in windows:
        # Read the inclusive window start and end.
        start, end = window_bounds
        # Guard window bounds against the forbidden test range.
        assert_no_test_steps([start, end])
        # Select frame rows belonging to this window by positional mask.
        row_mask = frame["step"].between(int(start), int(end)).to_numpy()
        # Skip an empty window while leaving its rows for another window check.
        if not bool(row_mask.any()):
            # Continue to the next window.
            continue
        # Build strictly historical edges for this window and assert max step < start.
        historical_edges = historical_edges_for_window(edges, start)
        # Read sender IDs for window rows as strings.
        row_senders = frame.loc[row_mask, "nameOrig"].astype(str).to_numpy()
        # Read recipient IDs for window rows as strings.
        row_recipients = frame.loc[row_mask, "nameDest"].astype(str).to_numpy()
        # Build window node IDs including cold-start accounts from window rows.
        window_node_ids = np.concatenate([row_senders, row_recipients])
        # Build time-safe node features using only historical edges before window start.
        nodes, features = build_node_features(historical_edges, node_ids=window_node_ids)
        # Build the sparse capped neighbor matrix on the same window nodes and history.
        neighbor_nodes, neighbor_matrix = build_neighbor_matrix(
            historical_edges,
            node_ids=nodes,
            neighbor_cap=int(neighbor_cap),
            seed=int(seed),
        )
        # Require both builders to agree on sorted window nodes.
        if not np.array_equal(nodes, neighbor_nodes):
            # Report the node-order mismatch.
            raise RuntimeError("GraphSAGE window graph node orders differ")
        # Encode all window nodes with the trained GraphSAGE model without labels.
        encoded = encode_embeddings(
            model,
            torch.tensor(features, dtype=torch.float32),
            neighbor_matrix,
        )
        # Convert encoded embeddings to a CPU float32 numpy matrix.
        encoded = encoded.detach().cpu().numpy().astype(np.float32)
        # Require the encoder output width to match the requested output dimension.
        if encoded.shape[1] != int(output_dim):
            # Report the embedding width mismatch.
            raise RuntimeError(
                f"GraphSAGE embedding width {encoded.shape[1]} != expected {int(output_dim)}"
            )
        # Map each window sender ID to its sorted node row.
        sender_positions = np.searchsorted(nodes, row_senders)
        # Map each window recipient ID to its sorted node row.
        recipient_positions = np.searchsorted(nodes, row_recipients)
        # Locate the corresponding frame positions.
        frame_positions = np.flatnonzero(row_mask)
        # Assign sender embeddings for this window's rows.
        sender_embeddings[frame_positions] = encoded[sender_positions]
        # Assign recipient embeddings for this window's rows.
        recipient_embeddings[frame_positions] = encoded[recipient_positions]
        # Mark these frame rows as covered.
        assigned[frame_positions] = True
        # Release window-scoped graph objects before the next window.
        del nodes, features, neighbor_nodes, neighbor_matrix, encoded
    # Require every dev row to belong to exactly one pre-registered window.
    if not bool(assigned.all()):
        # Report how many rows were not covered.
        missing_rows = int((~assigned).sum())
        # Stop rather than leaving zero-filled embeddings for unexpected steps.
        raise RuntimeError(f"{missing_rows} dev rows were not covered by time-safe windows")
    # Name sender embedding columns deterministically.
    sender_columns = [f"sage_sender_{index:02d}" for index in range(int(output_dim))]
    # Name recipient embedding columns deterministically.
    recipient_columns = [f"sage_recipient_{index:02d}" for index in range(int(output_dim))]
    # Stack sender and recipient embeddings into a positional DataFrame.
    embedding_table = pd.DataFrame(
        np.hstack([sender_embeddings, recipient_embeddings]),
        columns=sender_columns + recipient_columns,
    )
    # Return the embedding table and both ordered column lists.
    return embedding_table, sender_columns, recipient_columns


# Resample recipient account clusters and return percentile CIs for metrics and paired differences.
def account_clustered_bootstrap(
    y_true,
    scores_by_name,
    accounts,
    difference_pairs=DIFFERENCE_PAIRS,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    ci_level=CI_LEVEL,
):
    # Read labels as a flat integer array.
    labels = np.asarray(y_true, dtype=int).reshape(-1)
    # Read account cluster IDs as strings.
    cluster_values = np.asarray([str(value) for value in accounts], dtype=object).reshape(-1)
    # Require aligned labels and account cluster IDs.
    if labels.size != cluster_values.size:
        # Report the length mismatch.
        raise ValueError("labels and account clusters have different lengths")
    # Refuse empty or single-class validation labels.
    if labels.size == 0 or labels.min() == labels.max():
        # Report the metric problem.
        raise ValueError("bootstrap needs non-empty two-class labels")
    # Require binary labels.
    if not np.isin(labels, (0, 1)).all():
        # Report the label contract violation.
        raise ValueError("bootstrap labels must be binary 0/1")
    # Verify every score vector is aligned and finite.
    clean_scores = {}
    # Walk named score vectors in caller-provided order.
    for name, scores in scores_by_name.items():
        # Convert scores to a flat float array.
        values = np.asarray(scores, dtype=float).reshape(-1)
        # Require aligned score length.
        if values.size != labels.size:
            # Report the score length mismatch.
            raise ValueError(f"scores for {name} have a different length")
        # Refuse non-finite scores.
        if not np.isfinite(values).all():
            # Report the non-finite score problem.
            raise ValueError(f"scores for {name} contain NaN")
        # Store the validated score vector.
        clean_scores[name] = values
    # Require positive resample count.
    if int(n_resamples) < 1:
        # Report the invalid resample count.
        raise ValueError("n_resamples must be positive")
    # Require a valid two-sided interval level.
    if not (0.0 < float(ci_level) < 1.0):
        # Report the invalid interval level.
        raise ValueError("ci_level must be between 0 and 1")
    # Require at least two defined resamples for percentile intervals.
    if int(n_resamples) < 2:
        # Report the insufficient resample count.
        raise ValueError("at least two bootstrap resamples are required")
    # Factorize recipient account clusters into deterministic integer IDs.
    unique_clusters, cluster_index = np.unique(cluster_values, return_inverse=True)
    # Count recipient clusters.
    cluster_count = int(unique_clusters.size)
    # Compute unweighted point estimates for every named score vector.
    point_estimates = {
        name: float(average_precision_score(labels, values))
        for name, values in clean_scores.items()
    }
    # Compute unweighted point estimates for every requested paired difference.
    point_differences = {
        label: float(point_estimates[right_name] - point_estimates[left_name])
        for label, right_name, left_name in difference_pairs
    }
    # Prepare lists for valid resample PR-AUC values.
    sampled_metrics = {name: [] for name in clean_scores}
    # Prepare lists for valid resample paired differences.
    sampled_differences = {label: [] for label, _right, _left in difference_pairs}
    # Build positive-label mask once for class checks.
    positive_mask = labels == 1
    # Build negative-label mask once for class checks.
    negative_mask = ~positive_mask
    # Create one deterministic local numpy RNG stream.
    rng = np.random.default_rng(int(seed))
    # Run the pre-registered number of recipient-cluster bootstrap resamples.
    for _resample in range(int(n_resamples)):
        # Draw recipient clusters with replacement.
        chosen = rng.integers(0, cluster_count, size=cluster_count, dtype=np.int64)
        # Count how many times each cluster was selected.
        counts = np.bincount(chosen, minlength=cluster_count).astype(np.int64)
        # Expand cluster multiplicities to per-row integer weights preserving all rows in each cluster.
        weights = counts[cluster_index]
        # Skip a resample containing only one weighted class.
        if int(weights[positive_mask].sum()) == 0 or int(weights[negative_mask].sum()) == 0:
            # Continue to the next resample without recording an undefined PR-AUC.
            continue
        # Compute weighted PR-AUC for every score vector on the same resampled rows.
        resampled_values = {}
        # Walk every named score vector.
        for name, values in clean_scores.items():
            # Compute PR-AUC with row multiplicity weights equivalent to duplicating rows.
            resampled_values[name] = float(
                average_precision_score(labels, values, sample_weight=weights)
            )
            # Store the defined resample metric.
            sampled_metrics[name].append(resampled_values[name])
        # Compute paired differences on the same valid resample.
        for label, right_name, left_name in difference_pairs:
            # Store right-minus-left PR-AUC difference.
            sampled_differences[label].append(
                float(resampled_values[right_name] - resampled_values[left_name])
            )
    # Count valid resamples with both classes present.
    valid_resamples = int(len(sampled_metrics[next(iter(clean_scores))]))
    # Require at least two valid resamples so a percentile CI is defined.
    if valid_resamples < 2:
        # Report the insufficient valid-resample count.
        raise RuntimeError(f"only {valid_resamples} bootstrap resamples had both classes")
    # Compute percentile bounds for a two-sided confidence interval.
    lower_percentile = (1.0 - float(ci_level)) / 2.0 * 100.0
    # Compute the matching upper percentile.
    upper_percentile = (1.0 + float(ci_level)) / 2.0 * 100.0
    # Build aggregate feature PR-AUC intervals.
    feature_intervals = {}
    # Walk every named score vector in fixed order.
    for name, values in sampled_metrics.items():
        # Compute lower and upper percentile bounds.
        low, high = np.percentile(np.asarray(values, dtype=float), [lower_percentile, upper_percentile])
        # Store point estimate and interval only.
        feature_intervals[name] = {
            "point_estimate": float(point_estimates[name]),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    # Build aggregate paired difference intervals.
    difference_intervals = {}
    # Walk every requested difference in fixed order.
    for label, values in sampled_differences.items():
        # Compute lower and upper percentile bounds.
        low, high = np.percentile(np.asarray(values, dtype=float), [lower_percentile, upper_percentile])
        # Store point estimate and interval only.
        difference_intervals[label] = {
            "point_estimate": float(point_differences[label]),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    # Return the aggregate-only bootstrap block.
    return {
        "cluster_column": "nameDest",
        "cluster_count": int(cluster_count),
        "n_resamples": int(n_resamples),
        "valid_resamples": int(valid_resamples),
        "seed": int(seed),
        "ci_level": float(ci_level),
        "feature_pr_auc": feature_intervals,
        "difference_pr_auc": difference_intervals,
    }


# Build the deterministic aggregate payload from gate, hashes, settings, and results.
def build_payload(gate, hashes, training, results, bootstrap, dropped_features):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/graphsage-spec.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "PaySim Model A",
        "descriptive_only": True,
        "pass_fail_rule": None,
        "seed": int(SEED),
        "train_steps": list(TRAIN_STEP_RANGE),
        "validation_steps": list(VALIDATION_STEP_RANGE),
        "test_steps_forbidden": list(MODEL_A_TEST_RANGE),
        "graph": {
            "nodes": "accounts",
            "edge_types": ["TRANSFER", "CASH_OUT"],
            "windows": [list(window) for window in ALL_WINDOWS],
            "time_safety": "rows in window w use edges with step < window start; max edge step asserted < start",
            "node_feature_columns": [
                "in_degree",
                "out_degree",
                "log_sum_amount_in",
                "log_sum_amount_out",
                "distinct_counterparties",
            ],
            "neighbor_cap": int(NEIGHBOR_CAP),
        },
        "model": {
            "name": "GraphSAGE",
            "implementation": "plain PyTorch with scipy sparse mean aggregation",
            "layers": 2,
            "aggregator": "mean",
            "hidden_dim": int(HIDDEN_DIM),
            "output_dim": int(OUTPUT_DIM),
            "neighbor_cap": int(NEIGHBOR_CAP),
            "uses_pyg": False,
        },
        "training": dict(training),
        "dropped_model_a_features": list(dropped_features),
        "graph_features": list(GRAPH_FEATURES),
        "gate": dict(gate),
        "hashes": hashes,
        "results": results,
        "bootstrap": bootstrap,
        "limits": list(LIMITS),
    }


# Write one deterministic JSON file without NaN literals.
def _write_json(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Ensure the parent directory exists.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open the file as UTF-8 text.
    with target.open("w", encoding="utf-8") as handle:
        # Write readable deterministic JSON with no NaN literals.
        json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
        # End the file with a newline.
        handle.write("\n")


# Run the smoke or one-shot A12a GraphSAGE baseline with explicit row/label alignment guards.
def main(argv=None):
    # Parse the optional dev-only smoke flag without reading unittest process args when argv is omitted.
    parser = argparse.ArgumentParser(description="Run the A12a GraphSAGE baseline.")
    # Add the smoke mode flag.
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the dev-only steps 1-180 smoke pipeline without writing docs/.",
    )
    # Parse an explicit argv or an empty list for in-process callers.
    args = parser.parse_args([] if argv is None else list(argv))
    # Read the smoke flag as a boolean.
    smoke = bool(args.smoke)
    # Choose the smoke or full pipeline settings.
    if smoke:
        # Name this run mode for diagnostics.
        mode = "smoke"
        # Use dev-only smoke train steps 1-120.
        train_range = SMOKE_TRAIN_STEP_RANGE
        # Use dev-only smoke check steps 121-180.
        check_range = SMOKE_CHECK_STEP_RANGE
        # Use the three smoke windows covering steps 1-180.
        windows = SMOKE_WINDOWS
        # Stop loading at step 180 so no test-window row is read.
        max_step = SMOKE_MAX_STEP
        # Train GraphSAGE for two epochs.
        epochs = SMOKE_EPOCHS
        # Use 20 bootstrap resamples.
        bootstrap_resamples = SMOKE_BOOTSTRAP_RESAMPLES
    else:
        # Name the full pre-registered run mode.
        mode = "full"
        # Use frozen train steps 1-500.
        train_range = TRAIN_STEP_RANGE
        # Use frozen validation steps 501-620.
        check_range = VALIDATION_STEP_RANGE
        # Use all pre-registered dev windows.
        windows = ALL_WINDOWS
        # Stop loading at frozen validation step 620.
        max_step = VALIDATION_STEP_RANGE[1]
        # Train GraphSAGE for the frozen 10 epochs.
        epochs = EPOCHS
        # Use the frozen bootstrap resample count.
        bootstrap_resamples = BOOTSTRAP_RESAMPLES
    # Guard the configured train bounds against forbidden test steps.
    assert_no_test_steps([train_range[0], train_range[1]])
    # Guard the configured check bounds against forbidden test steps.
    assert_no_test_steps([check_range[0], check_range[1]])
    # Guard the loader boundary against the forbidden test window.
    assert_no_test_steps([max_step])
    # Start the total runtime timer.
    total_started = time.perf_counter()
    # Print mode, epochs, ranges, and bootstrap settings immediately.
    print(
        f"[GraphSAGE] mode={mode} epochs={int(epochs)} train_steps={int(train_range[0])}-{int(train_range[1])} "
        f"check_steps={int(check_range[0])}-{int(check_range[1])} "
        f"bootstrap_resamples={int(bootstrap_resamples)}",
        flush=True,
    )
    # Keep the one-shot output guard and frozen hashing unchanged for full runs only.
    if not smoke:
        # Refuse to overwrite an existing raw output before any work.
        assert_output_absent(RAW_PATH)
        # Hash the frozen Model A XGBoost joblib before any fitting.
        hash_a_before = sha256_file(MODEL_A_JOBLIB_PATH)
    # Time dev loading, window row counts, and frozen selection metadata.
    stage_started = time.perf_counter()
    # Read the frozen Model A selection and recorded validation metrics.
    dev_a = load_json(MODEL_A_DEV_PATH)
    # Load only streamed dev raw rows up to the requested dev-only boundary.
    frame, feature_columns, _manifest = load_dev_model_a(
        MODEL_A_FEATURE_DIR,
        MODEL_A_RAW_PATH,
        max_step=max_step,
    )
    # Guard the merged dev frame against forbidden test steps.
    assert_no_test_steps(frame["step"].to_numpy())
    # Restore a positional RangeIndex matching the embedding table contract.
    frame = frame.reset_index(drop=True)
    # Print exact row counts per active window before graph work.
    print_window_row_counts(frame, windows, mode)
    # Print the load stage timing and row count.
    print_stage_timing("load_dev", stage_started, details=f"rows={len(frame)}")
    # Time feature-list derivation from the selected train window only.
    stage_started = time.perf_counter()
    # Derive the exact 27- and 21-feature lists from the selected train window.
    features_27, features_21, removed_graph, dropped = derive_feature_sets(
        frame,
        feature_columns,
        train_range=train_range,
    )
    # Require exactly the six graph features to have been removed for set (a).
    if tuple(removed_graph) != tuple(GRAPH_FEATURES):
        # Report the changed feature contract.
        raise RuntimeError("removed graph feature list does not match frozen GRAPH_FEATURES")
    # Print feature derivation timing and counts.
    print_stage_timing(
        "derive_features",
        stage_started,
        details=f"features27={len(features_27)} features21={len(features_21)}",
    )
    # Time train/check splitting and label/account extraction.
    stage_started = time.perf_counter()
    # Build positional masks before any frame deletion.
    train_mask = frame["step"].between(*train_range).to_numpy()
    # Build the matching check positional mask.
    valid_mask = frame["step"].between(*check_range).to_numpy()
    # Select and index-reset the active train rows.
    train_frame = frame.loc[train_mask].reset_index(drop=True)
    # Select and index-reset the active check rows.
    valid_frame = frame.loc[valid_mask].reset_index(drop=True)
    # Require non-empty train and check windows.
    if len(train_frame) == 0 or len(valid_frame) == 0:
        # Report the empty split.
        raise RuntimeError("Model A dev train or check window is empty")
    # Guard both split step arrays against forbidden test rows.
    assert_no_test_steps(train_frame["step"].to_numpy())
    # Guard the check split steps against forbidden test rows.
    assert_no_test_steps(valid_frame["step"].to_numpy())
    # Save exact split row counts for final diagnostics.
    train_count = int(len(train_frame))
    # Save exact check row counts for final diagnostics.
    valid_count = int(len(valid_frame))
    # Save aligned train labels before frame release.
    train_labels = train_frame["label"].to_numpy(dtype=int)
    # Save aligned check labels before frame release.
    valid_labels = valid_frame["label"].to_numpy(dtype=int)
    # Save check recipient clusters in exact row order for bootstrap pairing.
    valid_accounts = valid_frame["nameDest"].to_numpy()
    # Print exact split rows and feature shapes.
    print(
        f"[GraphSAGE] mode={mode} split=train rows={train_count} "
        f"shape=({train_count},{len(features_27)}) split=check rows={valid_count} "
        f"shape=({valid_count},{len(features_27)})",
        flush=True,
    )
    # Print the split stage timing.
    print_stage_timing("select_split", stage_started)
    # Read the frozen XGBoost parameters from dev_selection.json.
    params = dict(dev_a["xgboost"]["params"])
    # Time feature set (b) fitting so full-feature reproduction runs first.
    stage_started = time.perf_counter()
    # Fit and score feature set (b), the frozen 27 features.
    b_scores, b_metrics = fit_and_score_feature_set(
        train_frame,
        valid_frame,
        features_27,
        params,
        name=SET_B,
    )
    # Print set (b) timing.
    print_stage_timing("fit_set_b", stage_started)
    # Initialize the gate record for full runs.
    gate = None
    # Run the frozen reproduction gate only outside smoke mode.
    if not smoke:
        # Time the reproduction gate comparison.
        stage_started = time.perf_counter()
        # Compare set (b) PR-AUC with the frozen recorded Model A validation PR-AUC.
        gate = check_gate(
            dev_a["xgboost"]["validation_metrics"]["pr_auc"],
            b_metrics["pr_auc"],
        )
        # Record validation counts on the gate block for auditability.
        gate["rows"] = int(b_metrics["rows"])
        # Record validation positives on the gate block for auditability.
        gate["positives"] = int(b_metrics["positives"])
        # Print the gate stage timing and outcome.
        print_stage_timing(
            "reproduction_gate",
            stage_started,
            details=f"passed={bool(gate['passed'])} diff={float(gate['abs_diff']):.6g}",
        )
    # Time feature set (a) fitting on the 21 non-graph features.
    stage_started = time.perf_counter()
    # Fit and score feature set (a), the 21 non-graph features.
    a_scores, a_metrics = fit_and_score_feature_set(
        train_frame,
        valid_frame,
        features_21,
        params,
        name=SET_A,
    )
    # Print set (a) timing.
    print_stage_timing("fit_set_a", stage_started)
    # Time label-free GraphSAGE training on train-window edges only.
    stage_started = time.perf_counter()
    # Extract only label-free graph edge columns from the active train window.
    train_edges = extract_graph_edges(train_frame)
    # Train the unsupervised GraphSAGE encoder with the active epoch and train-range settings.
    sage_model, training_metadata = train_graphsage_model(
        train_edges,
        epochs=epochs,
        train_step_range=train_range,
    )
    # Release training edge rows before building multi-window embeddings.
    del train_edges
    # Print GraphSAGE training timing, epochs, and node count.
    print_stage_timing(
        "train_graphsage",
        stage_started,
        details=f"epochs={int(training_metadata['epochs'])} nodes={int(training_metadata['node_count'])}",
    )
    # Time time-safe historical window embedding construction.
    stage_started = time.perf_counter()
    # Extract all active dev graph edges for historical window construction.
    dev_edges = extract_graph_edges(frame)
    # Build sender and recipient embeddings for every active window using historical edges only.
    embedding_table, sender_columns, recipient_columns = build_window_embedding_table(
        frame,
        dev_edges,
        sage_model,
        windows=windows,
    )
    # Release the full frame, dev edges, and encoder before downstream set (c) matrices.
    del frame, dev_edges, sage_model
    # Print embedding timing, row count, and width.
    print_stage_timing(
        "build_embeddings",
        stage_started,
        details=f"rows={len(embedding_table)} cols={int(embedding_table.shape[1])}",
    )
    # Build the exact 53-feature set (c) column list in fixed order.
    features_53 = list(features_21) + list(sender_columns) + list(recipient_columns)
    # Require exactly 53 features and exactly 32 embedding columns.
    if len(features_53) != 53 or len(sender_columns) + len(recipient_columns) != 32:
        # Report the changed feature-set contract.
        raise RuntimeError(f"unexpected set (c) feature count: {len(features_53)}")
    # Time set (c) matrix construction with exact positional embedding lookup.
    stage_started = time.perf_counter()
    # Build the ordered embedding column list for set (c).
    embedding_columns = list(sender_columns) + list(recipient_columns)
    # Build the training base feature matrix in frozen feature order.
    x_base_train = feature_matrix(train_frame, list(features_21)).to_numpy(dtype=np.float32)
    # Build the check base feature matrix in the same frozen feature order.
    x_base_valid = feature_matrix(valid_frame, list(features_21)).to_numpy(dtype=np.float32)
    # Look up training-window embeddings by exact positional mask.
    x_emb_train = embedding_table.loc[train_mask, embedding_columns].to_numpy(dtype=np.float32)
    # Look up check-window embeddings by exact positional mask.
    x_emb_valid = embedding_table.loc[valid_mask, embedding_columns].to_numpy(dtype=np.float32)
    # Require exact embedding row alignment with the split frames before stacking.
    if len(x_emb_train) != train_count or len(x_emb_valid) != valid_count:
        # Report exact row counts instead of silently misaligning labels.
        raise RuntimeError(
            "set (c) embedding rows do not match split rows: "
            f"train={len(x_emb_train)}/{train_count} check={len(x_emb_valid)}/{valid_count}"
        )
    # Stack base features and embeddings for the set (c) train matrix.
    x_train_c = np.hstack([x_base_train, x_emb_train])
    # Stack base features and embeddings for the set (c) check matrix.
    x_valid_c = np.hstack([x_base_valid, x_emb_valid])
    # Release intermediate arrays, embedding storage, and frames before fitting set (c).
    del x_base_train, x_base_valid, x_emb_train, x_emb_valid, embedding_table, train_frame, valid_frame
    # Print matrix build timing and final set (c) shapes.
    print_stage_timing(
        "build_set_c_matrices",
        stage_started,
        details=f"train_shape={x_train_c.shape} valid_shape={x_valid_c.shape}",
    )
    # Time feature set (c) fitting with the aligned train and check label vectors.
    stage_started = time.perf_counter()
    # Fit and score feature set (c) with frozen hyperparameters in memory only.
    c_scores, c_metrics = fit_and_score_matrices(
        x_train_c,
        train_labels,
        x_valid_c,
        valid_labels,
        params,
        name=SET_C,
    )
    # Release set (c) matrices and train labels before bootstrap resampling.
    del x_train_c, x_valid_c, train_labels
    # Print set (c) timing.
    print_stage_timing("fit_set_c", stage_started)
    # Time account-clustered bootstrap for metrics and paired differences.
    stage_started = time.perf_counter()
    # Resample check recipient account clusters for all three feature sets and paired differences.
    bootstrap = account_clustered_bootstrap(
        valid_labels,
        {
            SET_A: a_scores,
            SET_B: b_scores,
            SET_C: c_scores,
        },
        valid_accounts,
        difference_pairs=DIFFERENCE_PAIRS,
        n_resamples=bootstrap_resamples,
        seed=BOOTSTRAP_SEED,
        ci_level=CI_LEVEL,
    )
    # Print bootstrap timing and valid resample count.
    print_stage_timing(
        "bootstrap",
        stage_started,
        details=f"resamples={int(bootstrap['n_resamples'])} valid={int(bootstrap['valid_resamples'])}",
    )
    # Stop smoke mode before any frozen hash write, payload write, or docs write.
    if smoke:
        # Measure total smoke runtime.
        total_seconds = float(time.perf_counter() - total_started)
        # Print smoke completion with row counts, metrics, and total runtime.
        print(
            f"[GraphSAGE] mode=smoke complete train_rows={train_count} check_rows={valid_count} "
            f"set_c_train_shape={(train_count, 53)} set_c_check_shape={(valid_count, 53)} "
            f"pr_auc a={a_metrics['pr_auc']:.6f} b={b_metrics['pr_auc']:.6f} "
            f"c={c_metrics['pr_auc']:.6f} seconds={total_seconds:.2f}",
            flush=True,
        )
        # Return without touching docs/ or the one-shot guard.
        return
    # Re-hash the frozen Model A XGBoost joblib and stop if bytes changed.
    hash_a_after = assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before)
    # Build aggregate hash provenance for the output JSON.
    hashes = {
        "model_a_xgboost": {
            "path": "models/model_a/final_xgboost.joblib",
            "before": hash_a_before,
            "after": hash_a_after,
            "unchanged": bool(hash_a_before == hash_a_after),
        }
    }
    # Build per-feature-set aggregate result blocks without row-level outputs.
    results = {
        SET_A: {
            "feature_count": int(len(features_21)),
            "features": list(features_21),
            "metrics": dict(a_metrics),
        },
        SET_B: {
            "feature_count": int(len(features_27)),
            "features": list(features_27),
            "metrics": dict(b_metrics),
            "reproduction_gate_passed": bool(gate["passed"]),
        },
        SET_C: {
            "feature_count": int(len(features_53)),
            "features": list(features_53),
            "sender_embedding_columns": list(sender_columns),
            "recipient_embedding_columns": list(recipient_columns),
            "metrics": dict(c_metrics),
        },
    }
    # Build the final aggregate-only payload.
    payload = build_payload(
        gate,
        hashes,
        training_metadata,
        results,
        bootstrap,
        dropped,
    )
    # Refuse any row-level-sized list before writing.
    assert_aggregates_only(payload, max_list=MAX_LIST_LENGTH)
    # Time deterministic aggregate JSON writing.
    stage_started = time.perf_counter()
    # Write the one-shot aggregate JSON only after all guards and the gate pass.
    _write_json(RAW_PATH, payload)
    # Print the output write timing.
    print_stage_timing("write_output", stage_started)
    # Measure total full-run runtime.
    total_seconds = float(time.perf_counter() - total_started)
    # Print a concise completion summary with aggregate metrics and total runtime.
    print(
        f"[GraphSAGE] gate passed (diff={gate['abs_diff']:.6g}); "
        f"pr_auc a={a_metrics['pr_auc']:.6f} b={b_metrics['pr_auc']:.6f} "
        f"c={c_metrics['pr_auc']:.6f} seconds={total_seconds:.2f}",
        flush=True,
    )
    # Prefer a repository-relative output path for normal runs.
    try:
        # Render the committed docs path relative to the repository root.
        output_display = RAW_PATH.relative_to(REPO_ROOT).as_posix()
    # Keep temporary or external test output paths printable.
    except ValueError:
        # Fall back to the resolved filesystem path.
        output_display = str(RAW_PATH)
    # Print the written output path.
    print(f"[GraphSAGE] wrote {output_display}")


# Run the smoke or one-shot baseline only when invoked as a module.
if __name__ == "__main__":
    # Execute the guarded main routine with real CLI arguments.
    main(sys.argv[1:])
