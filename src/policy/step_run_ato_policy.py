# Purpose: Run the A11 one-shot Model B ATO account-level policy study with regenerated OOF scores and guarded outputs.
# Inputs: Frozen Model B feature tables, raw validation-window rows, models/model_b/dev_selection.json params, and frozen joblib hash only; never test steps 1057-1560.
# Outputs: Gitignored artifacts/ato_policy/oof_scores_model_b_logistic.npz, committed docs/ato-policy-raw.json, and docs/ato-policy.md generated from that JSON.
# How to run: .venv\Scripts\python.exe -m src.policy.step_run_ato_policy
# Used by: the A11 ato-policy record; the frozen joblib is hashed but never loaded or written.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 digests for frozen artifact guards.
import hashlib

# Read and write committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for finite score masks, fold ids, and gate checks.
import numpy as np

# Read raw validation-window account identities in bounded chunks.
import pandas as pd

# Compute the OOF PR-AUC reproduction gate.
from sklearn.metrics import average_precision_score

# Import the pure ATO account-policy rules, grids, and frozen constants.
from src.policy.ato_account_policy import (
    # Use the frozen accumulation candidate grid.
    ACCUMULATION_CONFIGS,
    # Use the single held-out evaluation fold.
    EVALUATION_FOLD,
    # Use the recorded frozen false-positive gate count.
    EXPECTED_OOF_FP,
    # Use the recorded frozen positives gate count.
    EXPECTED_OOF_POSITIVES,
    # Use the recorded frozen scored-row gate count.
    EXPECTED_OOF_ROWS,
    # Use the recorded frozen inclusive step gate range.
    EXPECTED_OOF_STEPS,
    # Use the recorded frozen true-positive gate count.
    EXPECTED_OOF_TP,
    # Use the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Use the frozen P1/P2 volume cap multiplier.
    MAX_VOLUME_MULTIPLIER,
    # Use the frozen Model B test-window range for guards.
    MODEL_B_TEST_RANGE,
    # Use the frozen P2 quantile grid.
    QUANTILE_LEVELS,
    # Use the recorded Model B logistic OOF PR-AUC.
    RECORDED_OOF_PR_AUC,
    # Use the fold-1/2 tuning fold list.
    TUNING_FOLDS,
    # Reject any test-window step before scoring or evaluating.
    assert_no_test_steps,
    # Evaluate the selected policies once on fold 3.
    evaluate_fold3_policies,
    # Tune P1 hold lengths on folds 1-2 only.
    tune_p1,
    # Tune P2 accumulation settings on folds 1-2 only.
    tune_p2,
)

# Import the frozen Model B loader, splitter, matrix builder, and raw path.
from src.models.step01_load_training_tables import (
    # Read the frozen raw synthetic_ato path without touching test rows.
    MODEL_B_RAW_PATH,
    # Build the float32 feature matrix from named manifest columns.
    feature_matrix,
    # Load the frozen Model B feature and label frame.
    load_model_b,
    # Split Model B into validation and test windows without reading test rows.
    split_model_b,
)

# Import the frozen model utilities used to regenerate per-fold OOF scores.
from src.models.model_utils import (
    # Read the frozen Model B dev_selection JSON.
    load_json,
    # Build the frozen logistic pipeline with C=0.1.
    logistic_factory,
    # Produce time-ordered out-of-fold validation scores.
    out_of_fold_predictions,
    # Recover the exact fold assignment for the scored rows.
    time_ordered_folds,
)

# Resolve the repository root as two levels above src/policy/step_run_ato_policy.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model B selection and recorded validation metrics here.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Hash the frozen Model B logistic joblib before and after the run.
MODEL_B_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"

# Write the gitignored row-level OOF scores here only.
OOF_SCORES_PATH = REPO_ROOT / "artifacts" / "ato_policy" / "oof_scores_model_b_logistic.npz"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "ato-policy-raw.json"

# Write the committed markdown generated from the raw JSON here.
MD_PATH = REPO_ROOT / "docs" / "ato-policy.md"

# Require the regenerated OOF PR-AUC to reproduce the recorded value within this tolerance.
GATE_TOLERANCE = 1e-3

# Refuse aggregate JSON containing any list longer than this limit.
MAX_LIST_LENGTH = 1000

# Read raw validation-window rows in bounded chunks so test rows are never retained.
RAW_CHUNK_ROWS = 200000

# Record the required interpretation limits verbatim.
LIMITS = (
    "exploratory",
    "fold 3 has few ATO accounts so CIs unreliable",
    "dev data only",
    "simulated",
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
        raise RuntimeError(f"ato policy already ran; refusing to overwrite {target}")
    # Return None when the output is absent.
    return None


# Re-hash one artifact and stop if its bytes changed during the run.
def assert_hash_unchanged(path, before):
    # Compute the after hash.
    after = sha256_file(path)
    # Stop when the frozen artifact changed.
    if after != before:
        # Report both hashes for diagnosis.
        raise RuntimeError(f"{path} changed during ato policy run: {before} -> {after}")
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


# Load only Model B raw validation-window rows with account names for alignment.
def _load_raw_validation_rows(raw_path=MODEL_B_RAW_PATH):
    # Collect validation-window chunks only.
    chunks = []
    # Read bounded chunks so test rows are filtered immediately and never retained.
    for chunk in pd.read_csv(
        raw_path,
        usecols=["event_sequence", "step", "nameOrig", "window", "isATO"],
        chunksize=RAW_CHUNK_ROWS,
    ):
        # Keep only raw validation-window rows for this study.
        validation_chunk = chunk.loc[chunk["window"] == "validation"]
        # Skip empty chunks after filtering.
        if len(validation_chunk) == 0:
            # Continue to the next raw chunk.
            continue
        # Refuse any forbidden test step that appears in the validation window.
        assert_no_test_steps(validation_chunk["step"].to_numpy())
        # Append the validation-only chunk.
        chunks.append(validation_chunk)
    # Require at least one raw validation row.
    if not chunks:
        # Stop because alignment cannot be established.
        raise RuntimeError("no Model B raw validation rows were loaded")
    # Concatenate validation chunks in raw order.
    return pd.concat(chunks, ignore_index=True)


# Encode raw account names into deterministic sorted-order integer ids.
def encode_account_ids(names):
    # Normalise every account name to a string before sorting.
    text_names = [str(name) for name in names]
    # Build a deterministic mapping from sorted unique names to integer codes.
    mapping = {name: index for index, name in enumerate(sorted(set(text_names)))}
    # Return int64 codes in the original row order.
    return np.asarray([mapping[name] for name in text_names], dtype=np.int64)


# Generate Model B logistic OOF arrays in memory without loading the frozen joblib or test window.
def generate_model_b_oof_scores():
    # Read the frozen Model B selection and recorded validation metrics.
    dev_selection = load_json(MODEL_B_DEV_PATH)
    # Read the frozen logistic params and require the recorded C=0.1.
    params = dict(dev_selection["logistic"]["params"])
    # Refuse an unexpected penalty strength because this path must mirror A8/A9.
    if abs(float(params.get("C", 1.0)) - 0.1) > 1e-12:
        # Report the unexpected params.
        raise RuntimeError(f"unexpected Model B logistic params: {params}")
    # Load the frozen Model B frame and manifest feature order.
    frame, feature_columns, _manifest = load_model_b()
    # Split into named windows but never touch the test window object.
    windows = split_model_b(frame)
    # Use only the validation-training window rows in their frozen order.
    validation_frame = windows["validation"]
    # Read the frozen manifest feature order used by A8/A9.
    features = list(feature_columns)
    # Cross-check the dev_selection feature list when it is present.
    if "features" in dev_selection and list(dev_selection["features"]) != features:
        # Stop if the frozen feature order disagrees with the loader manifest.
        raise RuntimeError("dev_selection feature order does not match loaded manifest")
    # Read validation steps before any fitting.
    steps = validation_frame["step"].to_numpy(dtype=np.int64)
    # Refuse any forbidden Model B test-window step before scoring.
    assert_no_test_steps(steps)
    # Build the float32 feature matrix with the frozen manifest columns.
    x_values = feature_matrix(validation_frame, features)
    # Read validation labels aligned with the frame rows.
    labels = validation_frame["label"].to_numpy(dtype=np.int64)
    # Refuse non-binary labels before OOF scoring.
    if not np.isin(labels, (0, 1)).all():
        # Report the invalid labels.
        raise ValueError("Model B validation labels must be binary 0/1")
    # Compute per-fold logistic OOF scores with the frozen factory and params.
    scores = np.asarray(
        out_of_fold_predictions(logistic_factory, params, x_values, labels),
        dtype=float,
    )
    # Require one score for every validation row.
    if len(scores) != len(validation_frame):
        # Report the OOF length mismatch.
        raise RuntimeError("Model B OOF scores do not align with validation rows")
    # Reconstruct fold ids from the exact frozen expanding folds.
    fold_ids_full = np.zeros(len(validation_frame), dtype=np.int64)
    # Walk the three time-ordered folds in order.
    for fold_number, (_train_index, valid_index) in enumerate(
        time_ordered_folds(len(validation_frame)),
        start=1,
    ):
        # Assign this fold id to its validation rows.
        fold_ids_full[np.asarray(valid_index, dtype=np.int64)] = int(fold_number)
    # Load the raw validation-window identity rows for alignment.
    raw_validation = _load_raw_validation_rows()
    # Require the raw validation row count to equal the loaded validation frame.
    if len(raw_validation) != len(validation_frame):
        # Report the raw/frame alignment mismatch.
        raise RuntimeError(
            "Model B raw validation rows do not align with validation frame: "
            f"raw={len(raw_validation):,} frame={len(validation_frame):,}"
        )
    # Read frame event sequences for row-by-row raw alignment.
    frame_events = validation_frame["event_sequence"].to_numpy(dtype=np.int64)
    # Read raw event sequences in raw order.
    raw_events = raw_validation["event_sequence"].to_numpy(dtype=np.int64)
    # Assert event_sequence equality row by row before pairing any account name.
    for row_index, (left_value, right_value) in enumerate(zip(frame_events, raw_events)):
        # Stop on the first pair that disagrees.
        if int(left_value) != int(right_value):
            # Report both values and the row index.
            raise RuntimeError(
                "Model B raw validation alignment mismatch at row "
                f"{row_index}: frame={int(left_value)} raw={int(right_value)}"
            )
    # Require raw steps to match the validation frame steps row by row.
    if not np.array_equal(
        validation_frame["step"].to_numpy(dtype=np.int64),
        raw_validation["step"].to_numpy(dtype=np.int64),
    ):
        # Stop because step alignment failed.
        raise RuntimeError("Model B raw validation steps do not align with validation frame")
    # Require raw labels to match the validation frame labels row by row.
    if not np.array_equal(
        labels,
        raw_validation["isATO"].to_numpy(dtype=np.int64),
    ):
        # Stop because label alignment failed.
        raise RuntimeError("Model B raw validation labels do not align with validation frame")
    # Encode raw account names into deterministic integer ids.
    account_ids_full = encode_account_ids(raw_validation["nameOrig"].tolist())
    # Keep only finite OOF scores as required by the gate contract.
    keep = np.isfinite(scores)
    # Refuse an empty finite score set.
    if not bool(keep.any()):
        # Report the empty OOF path.
        raise RuntimeError("Model B logistic OOF produced no finite scores")
    # Refuse finite scores without a assigned fold id.
    if bool((fold_ids_full[keep] <= 0).any()):
        # Report the unscored fold assignment problem.
        raise RuntimeError("finite Model B OOF scores are missing fold ids")
    # Return the six aggregate-safe aligned arrays in fixed key order.
    return {
        "score": scores[keep].astype(np.float64),
        "label": labels[keep].astype(np.int64),
        "step": steps[keep].astype(np.int64),
        "event_sequence": frame_events[keep].astype(np.int64),
        "account_id": account_ids_full[keep].astype(np.int64),
        "fold_id": fold_ids_full[keep].astype(np.int64),
    }


# Save finite row-level OOF arrays only to the gitignored npz path.
def save_oof_scores(path, arrays):
    # Require the exact six matrix-safe keys and no raw account names.
    expected_keys = {"score", "label", "step", "event_sequence", "account_id", "fold_id"}
    # Refuse unexpected or missing arrays.
    if set(arrays) != expected_keys:
        # Report the key mismatch.
        raise ValueError(f"unexpected OOF array keys: {sorted(arrays)}")
    # Convert each allowed array to a numeric dtype with no object payloads.
    clean = {
        "score": np.asarray(arrays["score"], dtype=np.float64),
        "label": np.asarray(arrays["label"], dtype=np.int64),
        "step": np.asarray(arrays["step"], dtype=np.int64),
        "event_sequence": np.asarray(arrays["event_sequence"], dtype=np.int64),
        "account_id": np.asarray(arrays["account_id"], dtype=np.int64),
        "fold_id": np.asarray(arrays["fold_id"], dtype=np.int64),
    }
    # Require finite scores before writing.
    if not np.isfinite(clean["score"]).all():
        # Report the non-finite score problem.
        raise ValueError("OOF scores must be finite before saving")
    # Resolve the target artifact path.
    target = Path(path)
    # Create the gitignored artifact directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write the six arrays as an npz without any raw account names.
    np.savez(target, **clean)


# Validate regenerated OOF arrays against every frozen gate requirement.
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
    # Read finite scores and binary labels from the arrays.
    scores = np.asarray(arrays["score"], dtype=float)
    # Read integer labels.
    labels = np.asarray(arrays["label"], dtype=np.int64)
    # Read integer steps.
    steps = np.asarray(arrays["step"], dtype=np.int64)
    # Refuse any forbidden test-window step in the OOF arrays.
    assert_no_test_steps(steps)
    # Require aligned one-dimensional arrays with finite scores.
    if not (len(scores) == len(labels) == len(steps)):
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
    tp = int(np.sum((predicted) & (labels == 1)))
    # Count false positives at the frozen threshold.
    fp = int(np.sum((predicted) & (labels == 0)))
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


# Build the committed payload from the gate, tuning, fold-3, and hash blocks.
def build_payload(gate, tuning_p1, tuning_p2, fold3, hashes):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/ato-policy.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "exploratory": True,
        "tuning_folds": list(TUNING_FOLDS),
        "evaluation_fold": int(EVALUATION_FOLD),
        "grid": {
            "hold_steps": [6, 12, 24],
            "accumulation_configs": [list(item) for item in ACCUMULATION_CONFIGS],
            "quantile_levels": list(QUANTILE_LEVELS),
            "max_volume_multiplier": int(MAX_VOLUME_MULTIPLIER),
            "test_range_forbidden": list(MODEL_B_TEST_RANGE),
        },
        "gate": dict(gate),
        "tuning_p1": dict(tuning_p1),
        "tuning_p2": dict(tuning_p2),
        "fold3": dict(fold3),
        "hashes": dict(hashes),
        "limits": list(LIMITS),
    }


# Format an optional metric value without emitting undefined placeholders as JSON NaN.
def _format_metric(value, digits=6):
    # Render missing values as an explicit text marker for markdown only.
    if value is None:
        # Return a readable marker for an undefined metric.
        return "undefined"
    # Format a numeric value with the requested decimal digits.
    return f"{float(value):.{int(digits)}f}"


# Render the committed markdown only from values in the payload.
def render_markdown(payload):
    # Prepare the markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# ATO Account Policy Study Results")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the A11 exploratory ATO account-level policy study for "
        "the Model B logistic estimator using regenerated time-ordered OOF scores."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Frozen Model B feature tables, raw validation-window rows, "
        "`models/model_b/dev_selection.json`, and a hash of the frozen joblib; "
        "Model B test steps are never used."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/ato-policy-raw.json` and this markdown generated from that JSON; "
        "row-level OOF arrays stay in the gitignored `artifacts/ato_policy/` path."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.policy.step_run_ato_policy`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The A11 ATO account-policy record; descriptive only with no pass/fail rule."
    )
    # Write the descriptive-only note from the payload flag.
    lines.append(
        f"**Descriptive only.** `descriptive_only={payload['descriptive_only']}`; "
        "no pass/fail rule is applied to the fold-3 metrics."
    )
    # Add a blank line.
    lines.append("")
    # Write the gate heading.
    lines.append("## OOF score regeneration gate")
    # Add a blank line.
    lines.append("")
    # Read the gate block.
    gate = payload["gate"]
    # Write the gate table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed "
        "| Scored rows | Positives | Steps | Threshold | TP | FP |"
    )
    # Write the gate table alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    # Append the gate row from payload values.
    lines.append(
        f"| {gate['recorded_pr_auc']:.6f} | {gate['recomputed_pr_auc']:.6f} | "
        f"{gate['abs_diff']:.6f} | {gate['tolerance']:.6f} | `{gate['passed']}` | "
        f"{gate['scored_rows']:,} | {gate['positives']:,} | "
        f"{gate['steps'][0]}-{gate['steps'][1]} | {gate['threshold']:.16f} | "
        f"{gate['threshold_tp']:,} | {gate['threshold_fp']:,} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the fold-1/2 tuning heading.
    lines.append("## Fold 1-2 tuning")
    # Add a blank line.
    lines.append("")
    # Read the P1 tuning block.
    p1 = payload["tuning_p1"]
    # Write the P1 selected setting and volume cap.
    lines.append(
        f"**P1 selection.** `H={p1['selected']['H']}` with P0 folds-1/2 volume "
        f"{p1['p0_alert_volume']:,} and cap {p1['max_alert_volume']:,} "
        f"({payload['grid']['max_volume_multiplier']}x P0)."
    )
    # Add a blank line.
    lines.append("")
    # Write the P1 candidate table heading.
    lines.append(
        "| H | Eligible | ATO accounts | Accounts caught | ATO events caught/held "
        "| Event precision | Alert volume | Median steps |"
    )
    # Write the P1 candidate table alignment row.
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    # Write one P1 candidate row per declared hold length.
    for row in p1["tuning_rows"]:
        # Read the candidate metrics.
        metrics = row["metrics"]
        # Append the formatted candidate row from payload values.
        lines.append(
            f"| {row['H']} | `{row['eligible']}` | {metrics['distinct_ato_accounts']:,} | "
            f"{metrics['accounts_caught']:,} | {metrics['ato_events_caught_or_held']:,} | "
            f"{_format_metric(metrics['event_precision'])} | {metrics['alert_volume']:,} | "
            f"{_format_metric(metrics['median_steps_from_first_ato_event_to_first_alert'], 3)} |"
        )
    # Add a blank line.
    lines.append("")
    # Read the P2 tuning block.
    p2 = payload["tuning_p2"]
    # Read the selected P2 settings.
    selected_p2 = p2["selected"]
    # Write the P2 selected setting and volume cap.
    lines.append(
        f"**P2 selection.** `m={selected_p2['m']}`, `k={selected_p2['k']}`, "
        f"`q_level={selected_p2['q_level']}`, `q={selected_p2['q']:.6f}` with "
        f"P0 folds-1/2 volume {p2['p0_alert_volume']:,} and cap "
        f"{p2['max_alert_volume']:,} ({payload['grid']['max_volume_multiplier']}x P0)."
    )
    # Add a blank line.
    lines.append("")
    # Write the P2 folds-1/2 quantiles table heading.
    lines.append("| q level | Folds 1-2 quantile q |")
    # Write the quantile table alignment row.
    lines.append("|---:|---:|")
    # Write one row per declared quantile.
    for row in p2["quantiles"]:
        # Append the formatted quantile row.
        lines.append(f"| {row['q_level']:.2f} | {row['q']:.6f} |")
    # Add a blank line.
    lines.append("")
    # Write the P2 candidate table heading.
    lines.append(
        "| m | k | q level | q | Eligible | ATO accounts | Accounts caught "
        "| ATO events caught/held | Event precision | Alert volume | Median steps |"
    )
    # Write the P2 candidate table alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    # Write one P2 candidate row per declared configuration and quantile.
    for row in p2["tuning_rows"]:
        # Read the candidate metrics.
        metrics = row["metrics"]
        # Append the formatted candidate row from payload values.
        lines.append(
            f"| {row['m']} | {row['k']} | {row['q_level']:.2f} | {row['q']:.6f} | "
            f"`{row['eligible']}` | {metrics['distinct_ato_accounts']:,} | "
            f"{metrics['accounts_caught']:,} | {metrics['ato_events_caught_or_held']:,} | "
            f"{_format_metric(metrics['event_precision'])} | {metrics['alert_volume']:,} | "
            f"{_format_metric(metrics['median_steps_from_first_ato_event_to_first_alert'], 3)} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the fold-3 evaluation heading.
    lines.append("## Fold 3 evaluation")
    # Add a blank line.
    lines.append("")
    # Write the descriptive-only reminder from the payload flag.
    lines.append(
        "**Descriptive only.** Fold 3 is evaluated once with the folds-1/2 selected "
        "settings; no pass/fail rule is applied."
    )
    # Add a blank line.
    lines.append("")
    # Write the fold-3 table heading.
    lines.append(
        "| Policy | Settings | Distinct ATO accounts | Accounts caught | ATO events caught/held "
        "| Event precision | Alert volume | Median steps |"
    )
    # Write the fold-3 table alignment row.
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    # Map policy keys to display names and fixed order.
    for policy_key, policy_name in (("p0", "P0"), ("p1", "P1"), ("p2", "P2")):
        # Read the policy evaluation block.
        block = payload["fold3"][policy_key]
        # Read the policy metrics.
        metrics = block["metrics"]
        # Format the settings compactly from payload values.
        settings = ", ".join(f"{key}={value}" for key, value in block["settings"].items())
        # Append the formatted policy row from payload values.
        lines.append(
            f"| {policy_name} | {settings} | {metrics['distinct_ato_accounts']:,} | "
            f"{metrics['accounts_caught']:,} | {metrics['ato_events_caught_or_held']:,} | "
            f"{_format_metric(metrics['event_precision'])} | {metrics['alert_volume']:,} | "
            f"{_format_metric(metrics['median_steps_from_first_ato_event_to_first_alert'], 3)} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the hashes heading.
    lines.append("## Artifact hashes")
    # Add a blank line.
    lines.append("")
    # Write the hash table heading.
    lines.append("| Artifact | SHA-256 before | SHA-256 after | Unchanged |")
    # Write the hash table alignment row.
    lines.append("|---|---|---|---|")
    # Write one row per frozen artifact hash block.
    for key, block in payload["hashes"].items():
        # Append the formatted hash row.
        lines.append(
            f"| `{key}` (`{block['path']}`) | `{block['before']}` | `{block['after']}` "
            f"| `{block['unchanged']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the limits heading.
    lines.append("## Limits")
    # Add a blank line.
    lines.append("")
    # Write every interpretation limit from the payload.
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


# Run the one-shot A11 ATO account-policy study and write the outputs.
def main():
    # Refuse to overwrite an existing raw output before any work.
    assert_output_absent(RAW_PATH)
    # Hash the frozen Model B logistic joblib before any scoring.
    hash_before = sha256_file(MODEL_B_JOBLIB_PATH)
    # Generate the Model B logistic OOF arrays in memory without loading the frozen joblib.
    arrays = generate_model_b_oof_scores()
    # Save finite row-level OOF arrays only to the gitignored artifact path.
    save_oof_scores(OOF_SCORES_PATH, arrays)
    # Validate every regenerated OOF gate requirement.
    gate = compute_oof_gate(arrays)
    # Print the gate values first for the run log.
    print(
        f"[ATOPolicy] gate pr_auc recorded={gate['recorded_pr_auc']:.12g} "
        f"recomputed={gate['recomputed_pr_auc']:.12g} diff={gate['abs_diff']:.3g} "
        f"passed={gate['passed']}"
    )
    # Print the remaining gate counts and threshold values.
    print(
        f"[ATOPolicy] gate rows={gate['scored_rows']} positives={gate['positives']} "
        f"steps={gate['steps'][0]}-{gate['steps'][1]} threshold={gate['threshold']:.16f} "
        f"tp={gate['threshold_tp']} fp={gate['threshold_fp']}"
    )
    # Tune P1 hold lengths on folds 1-2 only.
    tuning_p1 = tune_p1(
        arrays["step"],
        arrays["score"],
        arrays["label"],
        arrays["account_id"],
        arrays["fold_id"],
    )
    # Tune P2 accumulation settings on folds 1-2 only.
    tuning_p2 = tune_p2(
        arrays["step"],
        arrays["score"],
        arrays["label"],
        arrays["account_id"],
        arrays["fold_id"],
    )
    # Evaluate P0 and selected P1/P2 once on fold 3 only.
    fold3 = evaluate_fold3_policies(
        arrays["step"],
        arrays["score"],
        arrays["label"],
        arrays["account_id"],
        arrays["fold_id"],
        tuning_p1["selected"]["H"],
        tuning_p2["selected"]["m"],
        tuning_p2["selected"]["k"],
        tuning_p2["selected"]["q"],
    )
    # Re-hash the frozen joblib and require unchanged bytes.
    hash_after = assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_before)
    # Build the one-artifact unchanged-hash block.
    hashes = {
        "model_b_logistic": {
            "path": MODEL_B_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_before,
            "after": hash_after,
            "unchanged": bool(hash_before == hash_after),
        }
    }
    # Build the committed aggregate payload.
    payload = build_payload(gate, tuning_p1, tuning_p2, fold3, hashes)
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(RAW_PATH, payload)
    # Read the JSON back so markdown is generated from the written file.
    reloaded = _load_json(RAW_PATH)
    # Render the markdown from the reloaded JSON values only.
    markdown = render_markdown(reloaded)
    # Write the committed markdown document.
    MD_PATH.write_text(markdown, encoding="utf-8")
    # Print the tuning selections for the run log.
    print(
        f"[ATOPolicy] selected P1 H={tuning_p1['selected']['H']} "
        f"P2 m={tuning_p2['selected']['m']} k={tuning_p2['selected']['k']} "
        f"q_level={tuning_p2['selected']['q_level']} q={tuning_p2['selected']['q']:.6f}"
    )
    # Print the fold-3 descriptive summaries for the run log.
    for key in ("p0", "p1", "p2"):
        # Read the fold-3 metric block.
        metrics = fold3[key]["metrics"]
        # Print the concise descriptive row.
        print(
            f"[ATOPolicy] fold3 {key.upper()} accounts={metrics['accounts_caught']}/"
            f"{metrics['distinct_ato_accounts']} events={metrics['ato_events_caught_or_held']} "
            f"precision={metrics['event_precision']} volume={metrics['alert_volume']} "
            f"median_steps={metrics['median_steps_from_first_ato_event_to_first_alert']}"
        )
    # Print the committed output paths.
    print(f"[ATOPolicy] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[ATOPolicy] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot ATO account-policy pass.
    main()
