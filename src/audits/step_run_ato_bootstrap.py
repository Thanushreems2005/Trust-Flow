# Purpose: Run the A14 one-shot account-clustered bootstrap for Model B full and ablated OOF scores with guarded outputs.
# Inputs: Required gitignored artifacts/ato_policy/oof_scores_model_b_logistic.npz, frozen feature tables, models/model_b/dev_selection.json, and frozen joblib hashes only; never test steps 1057-1560.
# Outputs: Committed docs/ato-bootstrap-raw.json and docs/ato-bootstrap.md generated from that JSON; all row-level arrays stay in memory.
# How to run: .venv\Scripts\python.exe -m src.audits.step_run_ato_bootstrap
# Used by: the A14 ato-bootstrap record; frozen joblibs are hashed but never loaded or written.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 digests for frozen artifact guards.
import hashlib

# Read and write committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for artifact arrays, finite masks, and gate checks.
import numpy as np

# Compute the OOF PR-AUC reproduction gates.
from sklearn.metrics import average_precision_score

# Import the existing graph-ablation feature selection path and M4 feature list.
from src.ablation.graph_ablation import (
    # Use the six frozen recipient_* graph features.
    GRAPH_FEATURES,
    # Remove exactly those six graph features in manifest order.
    select_ablated_features,
)

# Import the pure account-clustered bootstrap helpers and frozen constants.
from src.audits.ato_bootstrap import (
    # Use the frozen bootstrap resample count for both parts.
    BOOTSTRAP_RESAMPLES,
    # Use the frozen bootstrap seed for both parts.
    BOOTSTRAP_SEED,
    # Use the frozen percentile interval level.
    CI_LEVEL,
    # Use the frozen full OOF row count gate.
    EXPECTED_OOF_FP,
    # Use the frozen positive count gate.
    EXPECTED_OOF_POSITIVES,
    # Use the frozen scored row count gate.
    EXPECTED_OOF_ROWS,
    # Use the frozen step range gate.
    EXPECTED_OOF_STEPS,
    # Use the frozen true-positive gate.
    EXPECTED_OOF_TP,
    # Use the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Use the frozen Model B test-window range for guards.
    MODEL_B_TEST_RANGE,
    # Use the recorded ablated Model B logistic PR-AUC target from graph ablation.
    RECORDED_ABLATED_PR_AUC,
    # Use the recorded full Model B logistic OOF PR-AUC gate target.
    RECORDED_OOF_PR_AUC,
    # Reject any test-window step before scoring or evaluating.
    assert_no_test_steps,
    # Run the account-clustered descriptive bootstrap.
    account_cluster_bootstrap_ci,
    # Compute descriptive point metrics and scored counts.
    compute_point_metrics,
    # Run the paired account-clustered PR-AUC difference bootstrap.
    paired_account_cluster_bootstrap_ci,
)

# Import the frozen Model B loader, splitter, and feature matrix builder.
from src.models.step01_load_training_tables import (
    # Build the float32 feature matrix from named manifest columns.
    feature_matrix,
    # Load the frozen Model B feature and label frame.
    load_model_b,
    # Split Model B into validation and test windows without scoring test rows.
    split_model_b,
)

# Import the frozen model utilities used to regenerate ablated per-fold OOF scores.
from src.models.model_utils import (
    # Read the frozen Model B dev_selection JSON.
    load_json,
    # Build the frozen logistic pipeline with C=0.1.
    logistic_factory,
    # Produce time-ordered out-of-fold validation scores.
    out_of_fold_predictions,
    # Confirm the frozen three-fold assignment remains present.
    time_ordered_folds,
)

# Resolve the repository root as two levels above src/audits/step_run_ato_bootstrap.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model B selection and recorded validation metrics here.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Hash the frozen Model A XGBoost joblib before and after the run.
MODEL_A_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Hash the frozen Model B logistic joblib before and after the run.
MODEL_B_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"

# Read the committed graph-ablation record to source the gate 2 ablated PR-AUC.
GRAPH_ABLATION_RAW_PATH = REPO_ROOT / "docs" / "graph-ablation-raw.json"

# Require the earlier A11 OOF score artifact to exist here without rewriting it.
OOF_SCORES_PATH = REPO_ROOT / "artifacts" / "ato_policy" / "oof_scores_model_b_logistic.npz"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "ato-bootstrap-raw.json"

# Write the committed markdown generated from the raw JSON here.
MD_PATH = REPO_ROOT / "docs" / "ato-bootstrap.md"

# Require both OOF PR-AUC gates to reproduce their recorded values within this tolerance.
GATE_TOLERANCE = 1e-3

# Refuse aggregate JSON containing any list longer than this limit.
MAX_LIST_LENGTH = 1000

# Freeze the expected full feature count from the Model B manifest.
EXPECTED_FULL_FEATURES = 35

# Freeze the expected ablated feature count after removing six recipient_* features.
EXPECTED_ABLATED_FEATURES = 29

# Record the required interpretation limits verbatim.
LIMITS = (
    "simulated data",
    "dev OOF only; Model B test steps 1057-1560 are never scored",
    "only 61 ATO accounts so CIs are wide",
    "descriptive only; no pass/fail rule",
    "one seed (2026); resampling variability only, not model-selection uncertainty",
    "no test claim",
)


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
        # Stop before any scoring, fitting, or writing.
        raise RuntimeError(f"ato bootstrap already ran; refusing to overwrite {target}")
    # Return None when the output is absent.
    return None


# Require the earlier A11 OOF score artifact to exist before the run starts.
def assert_input_present(path):
    # Resolve the input artifact path.
    target = Path(path)
    # Stop when the required input artifact is missing.
    if not target.exists():
        # Report the missing required artifact.
        raise RuntimeError(f"required input artifact is missing: {target}")
    # Return None when the artifact exists.
    return None


# Re-hash one artifact and stop if its bytes changed during the run.
def assert_hash_unchanged(path, before):
    # Compute the after hash.
    after = sha256_file(path)
    # Stop when the frozen artifact changed.
    if after != before:
        # Report both hashes for diagnosis.
        raise RuntimeError(f"{path} changed during ato bootstrap: {before} -> {after}")
    # Return the matching after hash.
    return after


# Refuse aggregate JSON containing any list longer than the frozen limit.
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


# Load the required A11 OOF artifact into memory without writing anything.
def load_oof_artifact(path=OOF_SCORES_PATH):
    # Require the input artifact to exist before opening it.
    assert_input_present(path)
    # Open the npz archive without object payloads.
    with np.load(Path(path), allow_pickle=False) as archive:
        # Read the required key names once.
        available = set(archive.files)
        # Define the core aligned arrays required by the bootstrap.
        required = {"score", "label", "step", "account_id"}
        # Stop when any required array is absent.
        if not required.issubset(available):
            # Report the missing arrays.
            raise RuntimeError(f"OOF artifact is missing keys: {sorted(required - available)}")
        # Read finite scores as float64.
        scores = np.asarray(archive["score"], dtype=np.float64)
        # Read labels as int64.
        labels = np.asarray(archive["label"], dtype=np.int64)
        # Read step numbers as int64.
        steps = np.asarray(archive["step"], dtype=np.int64)
        # Read deterministic account ids as int64.
        accounts = np.asarray(archive["account_id"], dtype=np.int64)
        # Read fold ids when present for completeness without using them for resampling.
        folds = np.asarray(archive["fold_id"], dtype=np.int64) if "fold_id" in available else None
        # Read event sequences when present for completeness without writing them.
        events = (
            np.asarray(archive["event_sequence"], dtype=np.int64)
            if "event_sequence" in available
            else None
        )
    # Require one-dimensional aligned core arrays.
    if not (scores.ndim == labels.ndim == steps.ndim == accounts.ndim == 1):
        # Report the shape problem.
        raise RuntimeError("OOF artifact arrays must be one-dimensional")
    # Require equal row counts across every core array.
    if not (len(scores) == len(labels) == len(steps) == len(accounts)):
        # Report the alignment mismatch.
        raise RuntimeError("OOF artifact arrays are not aligned")
    # Refuse non-finite scores before any gate or metric uses them.
    if not np.isfinite(scores).all():
        # Report the non-finite score problem.
        raise RuntimeError("OOF artifact scores contain non-finite values")
    # Build the in-memory artifact mapping.
    arrays = {
        "score": scores,
        "label": labels,
        "step": steps,
        "account_id": accounts,
    }
    # Include fold ids only when they exist in the artifact.
    if folds is not None:
        # Store fold ids in memory for alignment checks only.
        arrays["fold_id"] = folds
    # Include event sequences only when they exist in the artifact.
    if events is not None:
        # Store event sequences in memory for alignment checks only.
        arrays["event_sequence"] = events
    # Return the in-memory arrays.
    return arrays


# Validate the OOF arrays against every frozen gate 1 requirement and stop on mismatch.
def compute_oof_gate(
    arrays,
    recorded_pr_auc=RECORDED_OOF_PR_AUC,
    expected_rows=EXPECTED_OOF_ROWS,
    expected_positives=EXPECTED_OOF_POSITIVES,
    expected_steps=EXPECTED_OOF_STEPS,
    expected_tp=EXPECTED_OOF_TP,
    expected_fp=EXPECTED_OOF_FP,
    threshold=FROZEN_THRESHOLD,
    tolerance=GATE_TOLERANCE,
):
    # Require every core array key before reading values.
    for key in ("score", "label", "step", "account_id"):
        # Stop when a required key is absent.
        if key not in arrays:
            # Report the missing key name.
            raise RuntimeError(f"OOF gate arrays are missing key: {key}")
    # Read scores as floats.
    scores = np.asarray(arrays["score"], dtype=float)
    # Read labels as int64.
    labels = np.asarray(arrays["label"], dtype=np.int64)
    # Read steps as int64.
    steps = np.asarray(arrays["step"], dtype=np.int64)
    # Read account ids as int64.
    accounts = np.asarray(arrays["account_id"], dtype=np.int64)
    # Refuse any forbidden test-window step in the OOF arrays.
    assert_no_test_steps(steps)
    # Require aligned one-dimensional arrays with finite scores.
    if not (scores.ndim == labels.ndim == steps.ndim == accounts.ndim == 1):
        # Report the shape problem.
        raise RuntimeError("OOF gate arrays must be one-dimensional")
    # Require equal row counts across every array.
    if not (len(scores) == len(labels) == len(steps) == len(accounts)):
        # Report the alignment mismatch.
        raise RuntimeError("OOF gate arrays are not aligned")
    # Refuse non-finite scores before computing PR-AUC.
    if not np.isfinite(scores).all():
        # Report the non-finite score problem.
        raise RuntimeError("OOF gate scores contain non-finite values")
    # Refuse non-binary labels before computing PR-AUC.
    if not np.isin(labels, (0, 1)).all():
        # Report the invalid labels.
        raise RuntimeError("OOF gate labels must be binary 0/1")
    # Count the scored rows.
    rows = int(len(labels))
    # Count the positive rows.
    positives = int(labels.sum())
    # Require the exact scored-row count.
    if rows != int(expected_rows):
        # Report the row-count mismatch.
        raise RuntimeError(f"OOF gate rows mismatch: expected={int(expected_rows)} actual={rows}")
    # Require the exact positive count.
    if positives != int(expected_positives):
        # Report the positive-count mismatch.
        raise RuntimeError(
            f"OOF gate positives mismatch: expected={int(expected_positives)} actual={positives}"
        )
    # Compute the observed inclusive step range.
    observed_steps = (int(steps.min()), int(steps.max()))
    # Require the exact recorded step range.
    if observed_steps != (int(expected_steps[0]), int(expected_steps[1])):
        # Report the step-range mismatch.
        raise RuntimeError(
            f"OOF gate steps mismatch: expected={list(expected_steps)} actual={list(observed_steps)}"
        )
    # Require finite recorded and tolerance values.
    recorded = float(recorded_pr_auc)
    # Read the tolerance as a finite float.
    tolerance_value = float(tolerance)
    # Refuse unusable gate controls.
    if not np.isfinite(recorded) or not np.isfinite(tolerance_value):
        # Report the invalid gate controls.
        raise ValueError("gate values must be finite")
    # Compute the observed OOF PR-AUC.
    recomputed = float(average_precision_score(labels, scores))
    # Compute the absolute difference from the recorded value.
    abs_diff = abs(recorded - recomputed)
    # Allow a tiny binary float margin at the tolerance boundary.
    passed = bool(abs_diff <= tolerance_value + 1e-12)
    # Stop the run when the reconstruction gate fails.
    if not passed:
        # Report both values, the difference, and the tolerance.
        raise RuntimeError(
            f"reproduction gate failed: recorded={recorded:.12g} recomputed={recomputed:.12g} "
            f"abs_diff={abs_diff:.12g} tolerance={tolerance_value:.12g}"
        )
    # Require a finite threshold before counting threshold alerts.
    threshold_value = float(threshold)
    # Refuse an unusable threshold.
    if not np.isfinite(threshold_value):
        # Report the non-finite threshold.
        raise ValueError("threshold must be finite")
    # Apply the frozen threshold to the OOF scores.
    predicted = scores >= threshold_value
    # Count true positives at the frozen threshold.
    tp = int(np.sum(predicted & (labels == 1)))
    # Count false positives at the frozen threshold.
    fp = int(np.sum(predicted & (labels == 0)))
    # Require the recorded threshold true-positive count.
    if tp != int(expected_tp):
        # Report the true-positive mismatch.
        raise RuntimeError(f"OOF gate threshold TP mismatch: expected={int(expected_tp)} actual={tp}")
    # Require the recorded threshold false-positive count.
    if fp != int(expected_fp):
        # Report the false-positive mismatch.
        raise RuntimeError(f"OOF gate threshold FP mismatch: expected={int(expected_fp)} actual={fp}")
    # Return the aggregate gate record for JSON and markdown.
    return {
        "recorded_pr_auc": recorded,
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": tolerance_value,
        "passed": passed,
        "scored_rows": rows,
        "positives": positives,
        "steps": [int(observed_steps[0]), int(observed_steps[1])],
        "threshold": threshold_value,
        "threshold_tp": tp,
        "threshold_fp": fp,
    }


# Compare recomputed ablated PR-AUC with the recorded graph-ablation value and stop on mismatch.
def check_ablated_gate(recorded_pr_auc, recomputed_pr_auc, tolerance=GATE_TOLERANCE):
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
    # Allow a tiny binary float margin so an exact boundary counts as inside.
    passed = bool(abs_diff <= float(tolerance) + 1e-12)
    # Build the gate record for JSON and markdown.
    result = {
        "recorded_pr_auc": recorded,
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": float(tolerance),
        "passed": passed,
    }
    # Stop the run when the ablated gate fails.
    if not passed:
        # Report both values, the difference, and the tolerance.
        raise RuntimeError(
            f"ablated reproduction gate failed: recorded={recorded:.12g} recomputed={recomputed:.12g} "
            f"abs_diff={abs_diff:.12g} tolerance={float(tolerance):.12g}"
        )
    # Return the passing gate record.
    return result


# Load the recorded ablated Model B logistic PR-AUC from the committed graph-ablation JSON.
def load_recorded_ablated_pr_auc(path=GRAPH_ABLATION_RAW_PATH):
    # Require the graph-ablation JSON to exist before reading it.
    if not Path(path).exists():
        # Report the missing source record.
        raise RuntimeError(f"graph-ablation record is missing: {path}")
    # Read the committed JSON payload.
    payload = _load_json(path)
    # Navigate to the recorded ablated Model B logistic PR-AUC.
    try:
        # Extract the recorded ablated PR-AUC value.
        value = float(payload["results"]["model_b"]["estimators"]["logistic"]["ablated"]["pr_auc"])
    # Convert missing keys or bad numeric values into a clear gate error.
    except (KeyError, TypeError, ValueError) as error:
        # Report the malformed graph-ablation record.
        raise RuntimeError(f"graph-ablation record lacks ablated Model B PR-AUC: {path}") from error
    # Require the recorded value to be finite.
    if not np.isfinite(value):
        # Report the non-finite recorded value.
        raise RuntimeError(f"graph-ablation ablated PR-AUC is not finite: {path}")
    # Require the record to remain consistent with the pre-registered gate 2 target.
    if abs(value - RECORDED_ABLATED_PR_AUC) > GATE_TOLERANCE + 1e-12:
        # Report the changed recorded target.
        raise RuntimeError(
            f"graph-ablation ablated PR-AUC changed: expected={RECORDED_ABLATED_PR_AUC:.12g} "
            f"actual={value:.12g}"
        )
    # Return the finite recorded value.
    return value


# Regenerate ablated Model B logistic OOF scores in memory using the graph-ablation code path.
def generate_ablated_model_b_oof_scores(dev_path=MODEL_B_DEV_PATH):
    # Read the frozen Model B selection and recorded validation metrics.
    dev_selection = load_json(dev_path)
    # Read the frozen logistic params.
    params = dict(dev_selection["logistic"]["params"])
    # Refuse an unexpected penalty strength because this path must mirror the frozen C=0.1 model.
    if abs(float(params.get("C", 1.0)) - 0.1) > 1e-12:
        # Report the unexpected params.
        raise RuntimeError(f"unexpected Model B logistic params: {params}")
    # Load the frozen Model B frame and manifest feature order.
    frame, feature_columns, _manifest = load_model_b()
    # Split into named windows but never score or touch test-window rows.
    windows = split_model_b(frame)
    # Use only the validation-window rows in their frozen order.
    validation_frame = windows["validation"]
    # Read the frozen manifest feature order used by the graph-ablation path.
    features = list(feature_columns)
    # Require the expected 35-feature manifest before ablation.
    if len(features) != EXPECTED_FULL_FEATURES:
        # Report the unexpected manifest size.
        raise RuntimeError(f"unexpected Model B feature count: {len(features)}")
    # Cross-check the dev_selection feature list when it is present.
    if "features" in dev_selection and list(dev_selection["features"]) != features:
        # Stop if the frozen feature order disagrees with the loader manifest.
        raise RuntimeError("dev_selection feature order does not match loaded manifest")
    # Read validation steps before any fitting.
    steps = validation_frame["step"].to_numpy(dtype=np.int64)
    # Refuse any forbidden Model B test-window step before scoring.
    assert_no_test_steps(steps)
    # Remove exactly the six recipient_* graph features through the existing ablation helper.
    kept, removed = select_ablated_features(features, GRAPH_FEATURES)
    # Require exactly 29 remaining features and six removed graph features.
    if len(kept) != EXPECTED_ABLATED_FEATURES or len(removed) != len(GRAPH_FEATURES):
        # Report the unexpected ablation shape.
        raise RuntimeError(
            f"unexpected ablated feature counts: kept={len(kept)} removed={len(removed)}"
        )
    # Confirm the frozen three time-ordered folds still partition the validation rows.
    if len(time_ordered_folds(len(validation_frame))) != 3:
        # Report the unexpected fold count.
        raise RuntimeError("Model B OOF path must use exactly three time-ordered folds")
    # Build the float32 ablated feature matrix with the frozen manifest columns minus graph features.
    x_ablated = feature_matrix(validation_frame, kept)
    # Read validation labels aligned with the validation frame rows.
    labels = validation_frame["label"].to_numpy(dtype=np.int64)
    # Refuse non-binary labels before OOF scoring.
    if not np.isin(labels, (0, 1)).all():
        # Report the invalid labels.
        raise ValueError("Model B validation labels must be binary 0/1")
    # Score the ablated matrix with the same three time-ordered folds and frozen logistic factory.
    scores = np.asarray(
        out_of_fold_predictions(logistic_factory, params, x_ablated, labels),
        dtype=float,
    )
    # Require one score for every validation row.
    if len(scores) != len(validation_frame):
        # Report the OOF length mismatch.
        raise RuntimeError("ablated Model B OOF scores do not align with validation rows")
    # Keep only finite OOF scores exactly as the A11 full artifact does.
    keep = np.isfinite(scores)
    # Refuse an empty finite score set.
    if not bool(keep.any()):
        # Report the empty OOF path.
        raise RuntimeError("ablated Model B logistic OOF produced no finite scores")
    # Return the aligned ablated arrays and compact feature metadata in memory only.
    return {
        "score": scores[keep].astype(np.float64),
        "label": labels[keep].astype(np.int64),
        "step": steps[keep].astype(np.int64),
        "features_full": features,
        "features_ablated": kept,
        "graph_features": removed,
    }


# Build the committed payload from the gate, bootstrap, counts, and hash blocks.
def build_payload(gate_full, full_bootstrap, gate_ablated, paired_bootstrap, counts, hashes):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/ato-bootstrap.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "graph_check_rule": "no pass/fail rule",
        "method": {
            "resampling_unit": "account_id",
            "keep_all_rows_per_chosen_account": True,
            "with_replacement": True,
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "ci_level": CI_LEVEL,
            "percentile_ci": True,
            "skip_single_class_resamples": True,
            "paired_resamples_use_identical_accounts": True,
            "threshold": FROZEN_THRESHOLD,
        },
        "counts": dict(counts),
        "gate_1_full_oof": dict(gate_full),
        "full_oof_bootstrap": dict(full_bootstrap),
        "gate_2_ablated_oof": dict(gate_ablated),
        "paired_graph_check": dict(paired_bootstrap),
        "hashes": dict(hashes),
        "limits": list(LIMITS),
    }


# Render the committed markdown only from values in the payload.
def render_markdown(payload):
    # Prepare the markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# ATO Account-Clustered Bootstrap Results")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the A14 descriptive account-clustered bootstrap for the "
        "Model B logistic full OOF scores and the paired graph-ablated OOF scores."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Required `artifacts/ato_policy/oof_scores_model_b_logistic.npz`, "
        "frozen feature tables, `models/model_b/dev_selection.json`, and frozen joblib hashes; "
        "Model B test steps are never used."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/ato-bootstrap-raw.json` and this markdown generated from that JSON; "
        "row-level arrays remain in memory only."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.audits.step_run_ato_bootstrap`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The A14 ato-bootstrap record; descriptive only with no pass/fail rule."
    )
    # Write the descriptive-only note from the payload flag.
    lines.append(
        f"**Descriptive only.** `descriptive_only={payload['descriptive_only']}`; "
        f"`graph_check_rule={payload['graph_check_rule']}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the method heading.
    lines.append("## Method")
    # Add a blank line.
    lines.append("")
    # Read the method block.
    method = payload["method"]
    # Write the resampling method sentence from payload values.
    lines.append(
        f"Resample `{method['resampling_unit']}` with replacement, keeping all rows per chosen "
        f"account; `{method['n_resamples']}` resamples, seed `{method['seed']}`, percentile "
        f"`{method['ci_level'] * 100.0:.0f}%` CI; skip single-class resamples; paired draws use "
        f"identical accounts; threshold `{method['threshold']:.16f}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the counts heading.
    lines.append("## Counts")
    # Add a blank line.
    lines.append("")
    # Read the counts block.
    counts = payload["counts"]
    # Write the scored counts table heading.
    lines.append("| Scored rows | Positives | Scored accounts | ATO accounts |")
    # Write the counts table alignment row.
    lines.append("|---:|---:|---:|---:|")
    # Append the counts row from payload values.
    lines.append(
        f"| {counts['scored_rows']:,} | {counts['positives']:,} | "
        f"{counts['scored_accounts']:,} | {counts['ato_accounts']:,} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 1 heading.
    lines.append("## Gate 1: full OOF reproduction")
    # Add a blank line.
    lines.append("")
    # Read the full OOF gate block.
    gate_full = payload["gate_1_full_oof"]
    # Write the gate 1 table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed "
        "| Scored rows | Positives | Steps | Threshold | TP | FP |"
    )
    # Write the gate 1 table alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    # Append the gate 1 row from payload values.
    lines.append(
        f"| {gate_full['recorded_pr_auc']:.6f} | {gate_full['recomputed_pr_auc']:.6f} | "
        f"{gate_full['abs_diff']:.6f} | {gate_full['tolerance']:.6f} | `{gate_full['passed']}` | "
        f"{gate_full['scored_rows']:,} | {gate_full['positives']:,} | "
        f"{gate_full['steps'][0]}-{gate_full['steps'][1]} | {gate_full['threshold']:.16f} | "
        f"{gate_full['threshold_tp']:,} | {gate_full['threshold_fp']:,} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the Part 1 heading.
    lines.append("## Part 1: full Model B OOF account-clustered bootstrap")
    # Add a blank line.
    lines.append("")
    # Read the full bootstrap block.
    full_bootstrap = payload["full_oof_bootstrap"]
    # Write the metrics table heading.
    lines.append("| Metric | Point estimate | 95% CI low | 95% CI high |")
    # Write the metrics table alignment row.
    lines.append("|---|---:|---:|---:|")
    # Write one row per descriptive metric in fixed order.
    for metric_name, block in full_bootstrap["metrics"].items():
        # Append the formatted metric row from payload values.
        lines.append(
            f"| `{metric_name}` | {block['point_estimate']:.6f} | "
            f"{block['ci_low']:.6f} | {block['ci_high']:.6f} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the resample accounting sentence from payload values.
    lines.append(
        f"Valid resamples: `{full_bootstrap['valid_resamples']}`; skipped single-class: "
        f"`{full_bootstrap['skipped_single_class']}`; requested: `{full_bootstrap['n_resamples']}`; "
        f"seed: `{full_bootstrap['seed']}`; CI level: `{full_bootstrap['ci_level']}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 2 heading.
    lines.append("## Gate 2: ablated OOF reproduction")
    # Add a blank line.
    lines.append("")
    # Read the ablated OOF gate block.
    gate_ablated = payload["gate_2_ablated_oof"]
    # Write the gate 2 table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed "
        "| Rows | Positives | Features full -> ablated |"
    )
    # Write the gate 2 table alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---|")
    # Append the gate 2 row from payload values.
    lines.append(
        f"| {gate_ablated['recorded_pr_auc']:.6f} | {gate_ablated['recomputed_pr_auc']:.6f} | "
        f"{gate_ablated['abs_diff']:.6f} | {gate_ablated['tolerance']:.6f} | "
        f"`{gate_ablated['passed']}` | {gate_ablated['rows']:,} | "
        f"{gate_ablated['positives']:,} | {gate_ablated['full_features']} -> "
        f"{gate_ablated['ablated_features']} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the removed graph features heading.
    lines.append(
        f"Removed graph features (`{len(gate_ablated['removed_graph_features'])}`):"
    )
    # Add a blank line.
    lines.append("")
    # Write every removed graph feature name from payload values.
    for name in gate_ablated["removed_graph_features"]:
        # Append one bullet per removed feature.
        lines.append(f"- `{name}`")
    # Add a blank line.
    lines.append("")
    # Write the paired graph check heading.
    lines.append("## Part 2: paired graph check")
    # Add a blank line.
    lines.append("")
    # Read the paired graph block.
    paired = payload["paired_graph_check"]
    # Write the paired table heading.
    lines.append(
        "| Metric | Point estimate | 95% CI low | 95% CI high | CI includes 0 "
        "| Resamples | Valid | Skipped | Seed |"
    )
    # Write the paired table alignment row.
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    # Append the paired result row from payload values.
    lines.append(
        f"| `{paired['metric']}` | {paired['point_estimate']:.6f} | "
        f"{paired['ci_low']:.6f} | {paired['ci_high']:.6f} | "
        f"`{paired['ci_includes_zero']}` | {paired['n_resamples']} | "
        f"{paired['valid_resamples']} | {paired['skipped_single_class']} | {paired['seed']} |"
    )
    # Add a blank line.
    lines.append("")
    # State explicitly that the paired graph check has no pass/fail rule.
    lines.append("No pass/fail rule is applied to the paired graph check.")
    # Add a blank line.
    lines.append("")
    # Write the hashes heading.
    lines.append("## Frozen artifact hashes")
    # Add a blank line.
    lines.append("")
    # Write the hash table heading.
    lines.append("| Artifact | SHA-256 before | SHA-256 after | Unchanged |")
    # Write the hash table alignment row.
    lines.append("|---|---|---|---|")
    # Map frozen hash keys to display labels.
    hash_rows = (
        ("model_a_xgboost", "Model A XGBoost"),
        ("model_b_logistic", "Model B logistic"),
    )
    # Write one hash row per frozen artifact.
    for key, label in hash_rows:
        # Read the hash block.
        block = payload["hashes"][key]
        # Append the formatted hash row.
        lines.append(
            f"| {label} (`{block['path']}`) | `{block['before']}` | `{block['after']}` | "
            f"`{block['unchanged']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the limits heading.
    lines.append("## Limits")
    # Add a blank line.
    lines.append("")
    # Write every interpretation limit from payload values.
    for limit in payload["limits"]:
        # Append one bullet per limit.
        lines.append(f"- {limit}")
    # Join the markdown lines with newline endings.
    return "\n".join(lines) + "\n"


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


# Read one committed JSON file.
def _load_json(path):
    # Open the file as UTF-8 text.
    with Path(path).open("r", encoding="utf-8") as handle:
        # Decode and return the JSON payload.
        return json.load(handle)


# Run the one-shot A14 ato-bootstrap pass and write the two committed outputs.
def main():
    # Refuse to overwrite an existing raw output before any work.
    assert_output_absent(RAW_PATH)
    # Require the earlier A11 OOF artifact before any loading or fitting.
    assert_input_present(OOF_SCORES_PATH)
    # Load the required OOF artifact into memory.
    arrays = load_oof_artifact(OOF_SCORES_PATH)
    # GATE 1: validate the full OOF artifact before any bootstrap or ablated fit.
    gate_full = compute_oof_gate(arrays)
    # Hash the frozen Model A XGBoost joblib before any fitting.
    hash_a_before = sha256_file(MODEL_A_JOBLIB_PATH)
    # Hash the frozen Model B logistic joblib before any fitting.
    hash_b_before = sha256_file(MODEL_B_JOBLIB_PATH)
    # Run Part 1 descriptive account-clustered bootstrap on full OOF scores.
    full_bootstrap = account_cluster_bootstrap_ci(
        arrays["label"],
        arrays["score"],
        arrays["account_id"],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        threshold=FROZEN_THRESHOLD,
        ci_level=CI_LEVEL,
    )
    # Compute point counts for the committed counts block.
    point = compute_point_metrics(
        arrays["label"],
        arrays["score"],
        arrays["account_id"],
        threshold=FROZEN_THRESHOLD,
    )
    # Build the compact counts block from computed values.
    counts = {
        "scored_rows": point["scored_rows"],
        "positives": point["positives"],
        "scored_accounts": point["scored_accounts"],
        "ato_accounts": point["ato_accounts"],
    }
    # Read the recorded ablated PR-AUC from the committed graph-ablation JSON.
    recorded_json_value = load_recorded_ablated_pr_auc()
    # Regenerate ablated Model B logistic OOF scores in memory through the graph-ablation path.
    ablated = generate_ablated_model_b_oof_scores()
    # Require the ablated OOF rows to align exactly with the gated full artifact rows.
    if not np.array_equal(ablated["label"], arrays["label"]):
        # Stop because paired resampling would mix different rows.
        raise RuntimeError("ablated OOF labels do not align with the full OOF artifact")
    # Require the ablated OOF steps to align exactly with the gated full artifact rows.
    if not np.array_equal(ablated["step"], arrays["step"]):
        # Stop because paired resampling would mix different rows.
        raise RuntimeError("ablated OOF steps do not align with the full OOF artifact")
    # Compute the recomputed ablated OOF PR-AUC.
    recomputed_ablated_pr_auc = float(
        average_precision_score(ablated["label"], ablated["score"])
    )
    # GATE 2: compare the ablated PR-AUC with 0.317517 within tolerance and stop on mismatch.
    gate_ablated = check_ablated_gate(RECORDED_ABLATED_PR_AUC, recomputed_ablated_pr_auc)
    # Add descriptive feature and row metadata to the gate 2 block.
    gate_ablated["recorded_from_json"] = float(recorded_json_value)
    # Record the ablated row count in the gate block.
    gate_ablated["rows"] = int(len(ablated["label"]))
    # Record the ablated positive count in the gate block.
    gate_ablated["positives"] = int(ablated["label"].sum())
    # Record the full feature count in the gate block.
    gate_ablated["full_features"] = int(len(ablated["features_full"]))
    # Record the ablated feature count in the gate block.
    gate_ablated["ablated_features"] = int(len(ablated["features_ablated"]))
    # Record the removed graph feature names in aggregate-safe list form.
    gate_ablated["removed_graph_features"] = list(ablated["graph_features"])
    # Run Part 2 paired account-clustered bootstrap on the same resampled accounts.
    paired_bootstrap = paired_account_cluster_bootstrap_ci(
        arrays["label"],
        arrays["score"],
        ablated["score"],
        arrays["account_id"],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        threshold=FROZEN_THRESHOLD,
        ci_level=CI_LEVEL,
    )
    # Re-hash the frozen Model A XGBoost joblib and require an unchanged hash.
    hash_a_after = assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before)
    # Re-hash the frozen Model B logistic joblib and require an unchanged hash.
    hash_b_after = assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before)
    # Assemble the before/after artifact hash block.
    hashes = {
        "model_a_xgboost": {
            "path": MODEL_A_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_a_before,
            "after": hash_a_after,
            "unchanged": hash_a_before == hash_a_after,
        },
        "model_b_logistic": {
            "path": MODEL_B_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_b_before,
            "after": hash_b_after,
            "unchanged": hash_b_before == hash_b_after,
        },
    }
    # Build the committed aggregate payload.
    payload = build_payload(
        gate_full,
        full_bootstrap,
        gate_ablated,
        paired_bootstrap,
        counts,
        hashes,
    )
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(RAW_PATH, payload)
    # Read the JSON back so the markdown is generated from the written file.
    reloaded = _load_json(RAW_PATH)
    # Render the markdown from the reloaded JSON values only.
    markdown = render_markdown(reloaded)
    # Write the committed markdown document.
    MD_PATH.write_text(markdown, encoding="utf-8")
    # Print gate 1 values for the run log.
    print(
        f"[AtoBootstrap] gate1 full recorded={gate_full['recorded_pr_auc']:.12g} "
        f"recomputed={gate_full['recomputed_pr_auc']:.12g} diff={gate_full['abs_diff']:.3g}"
    )
    # Print gate 2 values for the run log.
    print(
        f"[AtoBootstrap] gate2 ablated recorded={gate_ablated['recorded_pr_auc']:.12g} "
        f"recomputed={gate_ablated['recomputed_pr_auc']:.12g} diff={gate_ablated['abs_diff']:.3g}"
    )
    # Print the two committed output paths.
    print(f"[AtoBootstrap] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[AtoBootstrap] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot ato-bootstrap pass.
    main()
