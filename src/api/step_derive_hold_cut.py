# Purpose: Derive the fixed API HOLD cut for Models A and B from development-window scores only as a one-shot step.
# Inputs: Frozen Model A validation rows (steps 501-620, TRANSFER/CASH_OUT), frozen Model B dev OOF npz scores, frozen thresholds, and frozen joblib hash constants; no test-window rows are used.
# Outputs: configs/api_hold_cut.json with aggregate fields only (model, threshold, n_alerts, percentile=75, hold_cut, source_window) and no lists.
# How to run: .venv\Scripts\python.exe -m src.api.step_derive_hold_cut (refuses to overwrite an existing configs/api_hold_cut.json).
# Used by: the A13a API service tier logic; this fixed-cut approximation of the policy study's per-batch "top 25% of alerts" rule is chosen for single-event scoring, is NOT a policy-study result, and HOLD share on live traffic can differ from 25%.

# Compute SHA-256 digests for frozen artifact guards.
import hashlib

# Read and write the aggregate-only configuration JSON deterministically.
import json

# Resolve repository and output paths from this file location.
from pathlib import Path

# Use numpy for finite checks, alert masks, and the 75th-percentile calculation.
import numpy as np

# Resolve the repository root as two levels above src/api/step_derive_hold_cut.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Write the committed aggregate configuration to this exact path.
OUTPUT_PATH = REPO_ROOT / "configs" / "api_hold_cut.json"

# Point at the frozen Model A artifact directory for the existing loader.
MODEL_A_DIR = REPO_ROOT / "models" / "model_a"

# Point at the frozen Model B artifact directory for the existing loader.
MODEL_B_DIR = REPO_ROOT / "models" / "model_b"

# Point at the frozen Model A joblib whose bytes are hashed before and after the run.
MODEL_A_JOBLIB_PATH = MODEL_A_DIR / "final_xgboost.joblib"

# Point at the frozen Model B joblib whose bytes are hashed before and after the run.
MODEL_B_JOBLIB_PATH = MODEL_B_DIR / "final_logistic.joblib"

# Point at the gitignored A11 Model B dev OOF score archive required for the derivation.
MODEL_B_OOF_PATH = (
    REPO_ROOT
    / "artifacts"
    / "ato_policy"
    / "oof_scores_model_b_logistic.npz"
)

# Freeze the required Model A XGBoost SHA-256 digest from the project contract.
MODEL_A_SHA256 = "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09"

# Freeze the required Model B logistic SHA-256 digest from the project contract.
MODEL_B_SHA256 = "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2"

# Freeze the Model A validation step range used to derive the fixed cut.
MODEL_A_VALIDATION_STEPS = (501, 620)

# Freeze the Model A test step range that the guard must refuse.
MODEL_A_TEST_RANGE = (621, 743)

# Freeze the Model B test step range that the guard must refuse.
MODEL_B_TEST_RANGE = (1057, 1560)

# Freeze the Model A decision threshold recorded in models/model_a/dev_selection.json.
MODEL_A_THRESHOLD = 0.9763670563697815

# Freeze the Model B decision threshold recorded in models/model_b/dev_selection.json.
MODEL_B_THRESHOLD = 0.9896317955829664

# Freeze the required 75th-percentile rule for the alert-score fixed cut.
PERCENTILE = 75

# Freeze the recorded Model A validation row count as a loader sanity guard.
EXPECTED_MODEL_A_ROWS = 86155

# List the exact aggregate keys allowed in one model's hold-cut entry.
MODEL_ENTRY_KEYS = (
    "model",
    "threshold",
    "n_alerts",
    "percentile",
    "hold_cut",
    "source_window",
)


# Compute the uppercase SHA-256 hex digest of one frozen file without modifying it.
def sha256_file(path):
    # Read the unchanged bytes once and return the uppercase digest to match the frozen constants.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


# Refuse an existing output path so the hold-cut derivation can only run once.
def assert_output_absent(path):
    # Resolve the output path for the existence check.
    target = Path(path)
    # Stop before any hashing, loading, or writing when the output already exists.
    if target.exists():
        # Name the existing path in the refusal message.
        raise RuntimeError(f"hold-cut derivation already ran; refusing to overwrite {target}")
    # Return None so the guard reads as a check.
    return None


# Require one frozen artifact to match its recorded SHA-256 digest.
def assert_hash_matches(path, expected_sha256, label):
    # Compute the current file digest.
    actual = sha256_file(path)
    # Normalise the expected digest to uppercase for a case-insensitive comparison.
    expected = str(expected_sha256).upper()
    # Stop when the bytes disagree with the frozen contract.
    if actual != expected:
        # Report the label, expected hash, and actual hash for diagnosis.
        raise RuntimeError(
            f"{label} frozen artifact hash mismatch: expected={expected} actual={actual}"
        )
    # Return None when the digest matches.
    return None


# Require one frozen artifact's digest to stay equal to its recorded before-run digest.
def assert_hash_unchanged(path, before_hash, label):
    # Compute the after digest.
    after = sha256_file(path)
    # Stop when any byte changed during the derivation work.
    if after != before_hash:
        # Report both digests for diagnosis.
        raise RuntimeError(
            f"{label} frozen artifact changed during hold-cut derivation: "
            f"{before_hash} -> {after}"
        )
    # Return None when the digest is unchanged.
    return None


# Refuse any step that falls inside a forbidden inclusive test-window range.
def assert_no_test_steps(steps, test_range, model_label):
    # Convert step values to float so finite checks are explicit.
    values = np.asarray(steps, dtype=float)
    # Unpack the inclusive forbidden range endpoints.
    low, high = test_range
    # Refuse a malformed forbidden range before comparing any steps.
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        # Report the malformed range.
        raise ValueError("test_range must be a finite (low, high) pair")
    # Refuse non-finite steps because they cannot be placed in a development window.
    if not np.isfinite(values).all():
        # Report the non-finite steps before any comparison.
        raise ValueError("steps contain non-finite values")
    # Detect any step inside the inclusive forbidden test window.
    if np.any((values >= low) & (values <= high)):
        # Stop before any derivation or metric can use test-window rows.
        raise ValueError(
            f"{model_label} test-window steps {int(low)}-{int(high)} are forbidden"
        )
    # Return None so the guard reads as a check.
    return None


# Compute the fixed HOLD cut as the 75th percentile of scores at or above the threshold.
def compute_hold_cut(scores, threshold, percentile=PERCENTILE):
    # Convert scores to a one-dimensional float64 vector.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector aligned with rows.
    if values.ndim != 1:
        # Refuse a shaped input that cannot be treated as one score per row.
        raise ValueError("scores must be one-dimensional")
    # Refuse non-finite scores because threshold and quantile comparisons need finite values.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError("scores contain non-finite values")
    # Read the threshold as a finite float.
    limit = float(threshold)
    # Refuse a non-finite threshold.
    if not np.isfinite(limit):
        # Report the non-finite threshold.
        raise ValueError("threshold must be finite")
    # Read the percentile as a finite float.
    pct = float(percentile)
    # Require a percentile strictly between zero and one hundred.
    if not np.isfinite(pct) or pct <= 0.0 or pct > 100.0:
        # Report the invalid percentile.
        raise ValueError("percentile must be finite and in (0, 100]")
    # Select scores at or above the frozen threshold, matching the alert rule.
    alerts = values >= limit
    # Count the selected alert rows.
    n_alerts = int(np.sum(alerts))
    # Refuse an alert-free score set because no fixed cut exists.
    if n_alerts == 0:
        # Report the missing alerts.
        raise ValueError("no scores are at or above the threshold")
    # Read only the alert scores for the fixed-cut percentile.
    alert_scores = values[alerts]
    # Compute the requested percentile with numpy's default linear interpolation.
    hold_cut = float(np.percentile(alert_scores, pct))
    # Require the derived cut to stay at or above the frozen threshold.
    if hold_cut < limit:
        # Report the invariant violation rather than writing an inconsistent cut.
        raise RuntimeError(
            f"derived hold cut {hold_cut:.17g} is below threshold {limit:.17g}"
        )
    # Return the aggregate counts and cut for the output schema.
    return {"n_alerts": n_alerts, "hold_cut": hold_cut}


# Recursively refuse any list or tuple so aggregate-only outputs cannot carry row data.
def assert_no_lists(node):
    # Reject list containers at any depth.
    if isinstance(node, (list, tuple)):
        # Report that lists are forbidden in the aggregate config.
        raise ValueError("hold-cut config must not contain lists")
    # Walk dictionary values when the node is a dictionary.
    if isinstance(node, dict):
        # Visit every child value.
        for value in node.values():
            # Recurse into the child value.
            assert_no_lists(value)
    # Return None when no list appears.
    return None


# Build one validated aggregate entry from the fixed six allowed fields.
def build_model_entry(
    model,
    threshold,
    n_alerts,
    hold_cut,
    source_window,
    percentile=PERCENTILE,
):
    # Require one of the two supported lowercase model labels.
    if model not in ("a", "b"):
        # Report the invalid model label.
        raise ValueError("model must be 'a' or 'b'")
    # Read the threshold as a finite float.
    threshold_value = float(threshold)
    # Read the hold cut as a finite float.
    hold_cut_value = float(hold_cut)
    # Require both cut values to be finite.
    if not np.isfinite(threshold_value) or not np.isfinite(hold_cut_value):
        # Report the non-finite cut value.
        raise ValueError("threshold and hold_cut must be finite")
    # Require the cut to stay at or above the threshold.
    if hold_cut_value < threshold_value:
        # Report the inconsistent cut ordering.
        raise ValueError("hold_cut must be at or above threshold")
    # Require a positive integer alert count without accepting bool.
    if isinstance(n_alerts, bool) or not isinstance(n_alerts, (int, np.integer)) or int(n_alerts) <= 0:
        # Report the invalid alert count.
        raise ValueError("n_alerts must be a positive integer")
    # Read the percentile as a finite numeric value without accepting bool.
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float, np.integer, np.floating)):
        # Report the invalid percentile type.
        raise ValueError("percentile must be numeric")
    # Require the frozen 75th-percentile value.
    if float(percentile) != float(PERCENTILE):
        # Report the unexpected percentile.
        raise ValueError(f"percentile must equal {PERCENTILE}")
    # Require a non-empty text source window and reject list-valued windows.
    if not isinstance(source_window, str) or not source_window.strip():
        # Report the invalid source window.
        raise ValueError("source_window must be a non-empty string")
    # Build the entry in the fixed aggregate key order.
    entry = {
        "model": model,
        "threshold": threshold_value,
        "n_alerts": int(n_alerts),
        "percentile": int(PERCENTILE),
        "hold_cut": hold_cut_value,
        "source_window": source_window,
    }
    # Refuse any accidental list value before returning.
    assert_no_lists(entry)
    # Return the validated entry.
    return entry


# Validate the complete two-model aggregate config payload.
def validate_config_payload(payload):
    # Require a dictionary payload with exactly the two model keys.
    if not isinstance(payload, dict):
        # Report the expected top-level mapping.
        raise ValueError("hold-cut config must be a JSON object")
    # Require exactly the two supported top-level keys.
    if set(payload) != {"a", "b"}:
        # Report the key mismatch.
        raise ValueError("hold-cut config must contain exactly keys 'a' and 'b'")
    # Refuse lists anywhere before validating individual fields.
    assert_no_lists(payload)
    # Walk both model entries in fixed key order.
    for model_key in ("a", "b"):
        # Read the current entry.
        entry = payload[model_key]
        # Require each entry to be a dictionary.
        if not isinstance(entry, dict):
            # Report the non-mapping entry.
            raise ValueError(f"hold-cut entry {model_key!r} must be a JSON object")
        # Require exactly the six aggregate fields.
        if set(entry) != set(MODEL_ENTRY_KEYS):
            # Report the exact allowed field set.
            raise ValueError(
                f"hold-cut entry {model_key!r} must contain exactly {list(MODEL_ENTRY_KEYS)}"
            )
        # Require the entry model label to match its top-level key.
        if entry["model"] != model_key:
            # Report the mismatched model label.
            raise ValueError(f"hold-cut entry {model_key!r} has wrong model label")
        # Read the numeric fields for finite checks.
        threshold_value = float(entry["threshold"])
        # Read the hold cut as float.
        hold_cut_value = float(entry["hold_cut"])
        # Refuse non-finite threshold or cut values.
        if not np.isfinite(threshold_value) or not np.isfinite(hold_cut_value):
            # Report the non-finite value.
            raise ValueError("threshold and hold_cut must be finite")
        # Require the cut ordering invariant.
        if hold_cut_value < threshold_value:
            # Report the inconsistent cut ordering.
            raise ValueError("hold_cut must be at or above threshold")
        # Require a positive non-bool integer alert count.
        if (
            isinstance(entry["n_alerts"], bool)
            or not isinstance(entry["n_alerts"], int)
            or entry["n_alerts"] <= 0
        ):
            # Report the invalid alert count.
            raise ValueError("n_alerts must be a positive integer")
        # Require the frozen percentile.
        if (
            isinstance(entry["percentile"], bool)
            or float(entry["percentile"]) != float(PERCENTILE)
        ):
            # Report the unexpected percentile.
            raise ValueError(f"percentile must equal {PERCENTILE}")
        # Require a non-empty text source window.
        if not isinstance(entry["source_window"], str) or not entry["source_window"].strip():
            # Report the invalid source window.
            raise ValueError("source_window must be a non-empty string")
    # Return None when the complete payload is valid.
    return None


# Assemble and validate the complete two-model config payload in fixed key order.
def build_config_payload(entry_a, entry_b):
    # Build the fixed top-level dictionary.
    payload = {"a": entry_a, "b": entry_b}
    # Validate the complete payload before returning it.
    validate_config_payload(payload)
    # Return the validated payload.
    return payload


# Write the validated aggregate payload to the requested JSON path.
def write_config(path, payload):
    # Validate the payload before touching the filesystem.
    validate_config_payload(payload)
    # Resolve the target path.
    target = Path(path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Serialize deterministically with two-space indentation and a trailing newline.
    text = json.dumps(payload, indent=2) + "\n"
    # Write the JSON text as UTF-8.
    target.write_text(text, encoding="utf-8")
    # Return the resolved path for reporting.
    return target


# Load Model A validation scores through the existing frozen loader and adapter.
def derive_model_a_scores():
    # Import the existing validation-only Model A frame loader inside the function to keep module import light.
    from src.policy.step01_score_validation import load_model_a_validation_frame

    # Import the existing frozen model adapter loader inside the function.
    from src.streaming.model_adapter import load_frozen_model

    # Load only Model A validation rows (steps 501-620, TRANSFER/CASH_OUT) through the existing loader.
    frame = load_model_a_validation_frame()
    # Read the aligned step vector before scoring.
    steps = frame["step"].to_numpy(dtype=np.int64)
    # Require the recorded validation row count as a sanity gate.
    if len(frame) != EXPECTED_MODEL_A_ROWS:
        # Report the row-count mismatch before scoring.
        raise RuntimeError(
            f"Model A validation row count mismatch: expected={EXPECTED_MODEL_A_ROWS} actual={len(frame)}"
        )
    # Refuse any forbidden Model A test step before scoring.
    assert_no_test_steps(steps, MODEL_A_TEST_RANGE, "Model A")
    # Unpack the frozen validation window boundaries.
    low, high = MODEL_A_VALIDATION_STEPS
    # Refuse any step outside the frozen validation window.
    if np.any((steps < int(low)) | (steps > int(high))):
        # Report the unexpected step range.
        raise RuntimeError("Model A derivation rows fall outside validation steps 501-620")
    # Load the frozen XGBoost adapter through the existing joblib-based loader.
    adapter = load_frozen_model("A", MODEL_A_DIR)
    # Require the loader threshold to match the frozen Model A threshold.
    if float(adapter.threshold) != float(MODEL_A_THRESHOLD):
        # Report the threshold mismatch.
        raise RuntimeError(
            f"Model A frozen threshold mismatch: loader={adapter.threshold} expected={MODEL_A_THRESHOLD}"
        )
    # Score the validation frame through the frozen feature order.
    scores = np.asarray(adapter.score_rows(frame), dtype=float)
    # Require one score per validation row.
    if len(scores) != len(frame):
        # Report the score alignment failure.
        raise RuntimeError("Model A validation scores do not align with rows")
    # Refuse non-finite scores before the percentile calculation.
    if not np.isfinite(scores).all():
        # Report the non-finite score problem.
        raise RuntimeError("Model A validation scores contain non-finite values")
    # Return the aligned scores and steps.
    return scores, steps


# Load Model B dev OOF scores from the required A11 archive and guard the step window.
def derive_model_b_scores():
    # Stop clearly when the required gitignored OOF score archive is missing.
    if not MODEL_B_OOF_PATH.exists():
        # Report the STOP condition naming the required archive path.
        raise RuntimeError(f"STOP: missing required Model B OOF score archive {MODEL_B_OOF_PATH}")
    # Open the archive without pickle support to avoid loading object arrays.
    with np.load(MODEL_B_OOF_PATH, allow_pickle=False) as archive:
        # Check that both required arrays are present before reading any values.
        missing = {"score", "step"} - set(archive.files)
        # Stop when a required array is absent.
        if missing:
            # Report the missing array names.
            raise RuntimeError(f"Model B OOF archive missing arrays: {sorted(missing)}")
        # Copy the score vector into memory.
        scores = np.asarray(archive["score"], dtype=float).copy()
        # Copy the step vector into memory.
        steps = np.asarray(archive["step"], dtype=np.int64).copy()
    # Require one-dimensional aligned arrays.
    if scores.ndim != 1 or steps.ndim != 1 or len(scores) != len(steps):
        # Report the shape or alignment problem.
        raise RuntimeError("Model B OOF score and step arrays must be aligned 1-D vectors")
    # Require at least one scored row.
    if len(scores) == 0:
        # Report the empty archive.
        raise RuntimeError("Model B OOF archive contains no scores")
    # Refuse any forbidden Model B test step before using the scores.
    assert_no_test_steps(steps, MODEL_B_TEST_RANGE, "Model B")
    # Refuse non-finite scores before the percentile calculation.
    if not np.isfinite(scores).all():
        # Report the non-finite score problem.
        raise RuntimeError("Model B OOF scores contain non-finite values")
    # Return the aligned scores and steps.
    return scores, steps


# Run the guarded one-shot derivation and return the validated config payload.
def run_derivation(output_path=OUTPUT_PATH):
    # Resolve the target output path once.
    target = Path(output_path)
    # Refuse an existing output before hashing, reading, or scoring anything.
    assert_output_absent(target)
    # Hash the frozen Model A joblib before any loading or scoring work.
    hash_a_before = sha256_file(MODEL_A_JOBLIB_PATH)
    # Require the frozen Model A hash to match the project contract.
    assert_hash_matches(MODEL_A_JOBLIB_PATH, MODEL_A_SHA256, "Model A")
    # Hash the frozen Model B joblib before any loading or scoring work.
    hash_b_before = sha256_file(MODEL_B_JOBLIB_PATH)
    # Require the frozen Model B hash to match the project contract.
    assert_hash_matches(MODEL_B_JOBLIB_PATH, MODEL_B_SHA256, "Model B")
    # Derive Model A validation scores from generation-window data only.
    a_scores, a_steps = derive_model_a_scores()
    # Derive Model B OOF scores from the dev OOF archive only.
    b_scores, b_steps = derive_model_b_scores()
    # Compute the Model A alert count and fixed HOLD cut.
    a_stats = compute_hold_cut(a_scores, MODEL_A_THRESHOLD, PERCENTILE)
    # Compute the Model B alert count and fixed HOLD cut.
    b_stats = compute_hold_cut(b_scores, MODEL_B_THRESHOLD, PERCENTILE)
    # Build the Model A aggregate entry with the observed dev window text.
    a_entry = build_model_entry(
        model="a",
        threshold=MODEL_A_THRESHOLD,
        n_alerts=a_stats["n_alerts"],
        hold_cut=a_stats["hold_cut"],
        source_window=(
            f"Model A validation steps {int(a_steps.min())}-{int(a_steps.max())} "
            "(TRANSFER, CASH_OUT)"
        ),
    )
    # Build the Model B aggregate entry with the observed dev OOF window text.
    b_entry = build_model_entry(
        model="b",
        threshold=MODEL_B_THRESHOLD,
        n_alerts=b_stats["n_alerts"],
        hold_cut=b_stats["hold_cut"],
        source_window=(
            f"Model B dev OOF steps {int(b_steps.min())}-{int(b_steps.max())}"
        ),
    )
    # Assemble and validate the aggregate-only payload.
    payload = build_config_payload(a_entry, b_entry)
    # Refuse any accidental list before writing.
    assert_no_lists(payload)
    # Recheck that the Model A frozen joblib stayed unchanged.
    assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before, "Model A")
    # Recheck that the Model B frozen joblib stayed unchanged.
    assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before, "Model B")
    # Require the frozen hashes still match the recorded constants after the run.
    assert_hash_matches(MODEL_A_JOBLIB_PATH, MODEL_A_SHA256, "Model A")
    # Require the Model B hash still matches the recorded constant after the run.
    assert_hash_matches(MODEL_B_JOBLIB_PATH, MODEL_B_SHA256, "Model B")
    # Write the validated aggregate config to the target path.
    write_config(target, payload)
    # Return the payload for the CLI summary.
    return payload


# Run the one-shot derivation and print a compact summary line per model.
def main():
    # Run the guarded derivation and capture the validated payload.
    payload = run_derivation()
    # Print the written output path relative to the repository root.
    print(f"[api-hold-cut] wrote {OUTPUT_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Walk both model entries in fixed order.
    for model_key in ("a", "b"):
        # Read the current aggregate entry.
        entry = payload[model_key]
        # Print the aggregate-only fields for the run log.
        print(
            f"[api-hold-cut] model={entry['model']} n_alerts={entry['n_alerts']} "
            f"threshold={entry['threshold']:.16g} hold_cut={entry['hold_cut']:.16g} "
            f"percentile={entry['percentile']} source_window={entry['source_window']}"
        )


# Guard the CLI entry point so importing the module performs no work.
if __name__ == "__main__":
    # Execute the one-shot derivation when run as a module.
    main()
