# Purpose: Derive the fixed API Isolation Forest shadow cut for Model B from history-window rows only as a one-shot step.
# Inputs: Frozen Model B history rows (steps 1-720), frozen validation rows (steps 721-1056) for a sanity-only alert rate, frozen IF joblib, recorded median fill and 35 features, and frozen hash constants; no test-window rows are used.
# Outputs: configs/api_if_cut.json with aggregate fields only (model, percentile=99.8, alert_fraction=0.002, if_cut, history/validation counts and rates, source_window, approximation_note) and no lists.
# How to run: .venv\Scripts\python.exe -m src.api.step_derive_if_cut (refuses to overwrite an existing configs/api_if_cut.json).
# Used by: the A17 API shadow watchdog; this fixed-cut approximation of A16's per-fold training quantile rule is chosen for single-event shadow scoring, is NOT a policy-study result, and live alert share can differ from 0.2%.

# Compute SHA-256 digests for frozen artifact guards.
import hashlib

# Read and write the aggregate-only configuration JSON deterministically.
import json

# Resolve repository and output paths from this file location.
from pathlib import Path

# Use numpy for finite checks, percentile calculation, and alert masks.
import numpy as np

# Resolve the repository root as two levels above src/api/step_derive_if_cut.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Write the committed aggregate configuration to this exact path.
OUTPUT_PATH = REPO_ROOT / "configs" / "api_if_cut.json"

# Point at the frozen Model A joblib whose bytes are hashed before and after the run.
MODEL_A_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Point at the frozen Model B logistic joblib whose bytes are hashed before and after the run.
MODEL_B_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"

# Point at the frozen Model B IF artifact directory.
MODEL_B_IF_DIR = REPO_ROOT / "models" / "model_b"

# Point at the frozen Model B IF joblib whose bytes are hashed before and after the run.
MODEL_B_IF_JOBLIB_PATH = MODEL_B_IF_DIR / "if_final.joblib"

# Point at the frozen Model B IF results JSON containing the 35 features and recorded median fill.
MODEL_B_IF_RESULTS_PATH = MODEL_B_IF_DIR / "if_final_results.json"

# Point at the frozen Model B feature-table directory.
MODEL_B_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_b"

# Point at the raw synthetic_ato CSV used only for guarded dev-window loading.
MODEL_B_RAW_PATH = REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv"

# Freeze the required Model A XGBoost SHA-256 digest from the project contract.
MODEL_A_SHA256 = "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09"

# Freeze the required Model B logistic SHA-256 digest from the project contract.
MODEL_B_SHA256 = "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2"

# Freeze the required Model B IF SHA-256 digest from the project contract.
MODEL_B_IF_SHA256 = "D5665E697FE31CBC2CB7D33C39697AD532B34BD5D3D1B24E8022C2F93C98762D"

# Freeze the Model B history step range that IF was fit on.
HISTORY_STEPS = (1, 720)

# Freeze the Model B validation step range used only for the sanity alert rate.
VALIDATION_STEPS = (721, 1056)

# Freeze the Model B test step range that the guard must refuse.
MODEL_B_TEST_RANGE = (1057, 1560)

# Freeze the A16 chosen 99.8th-percentile level.
PERCENTILE = 99.8

# Freeze the A16 chosen alert fraction 0.002.
ALERT_FRACTION = 0.002

# Freeze the required IF feature count.
EXPECTED_FEATURES = 35

# Freeze the recorded Model B history row count as a loader sanity guard.
EXPECTED_HISTORY_ROWS = 319680

# Freeze the recorded Model B validation row count as a loader sanity guard.
EXPECTED_VALIDATION_ROWS = 146690

# List the exact aggregate keys allowed in the IF cut config.
CONFIG_KEYS = (
    "model",
    "model_name",
    "percentile",
    "alert_fraction",
    "if_cut",
    "history_steps",
    "history_rows",
    "history_alert_volume",
    "history_alert_rate",
    "validation_steps",
    "validation_rows",
    "validation_alert_volume",
    "validation_alert_rate",
    "source_window",
    "approximation_note",
)

# Freeze the plain-language approximation note stored in the config.
APPROXIMATION_NOTE = (
    "Fixed-cut approximation of A16's per-fold training quantile rule; "
    "not a policy-study result."
)


# Compute the uppercase SHA-256 hex digest of one frozen file without modifying it.
def sha256_file(path):
    # Read the unchanged bytes once and return the uppercase digest to match the frozen constants.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


# Refuse an existing output path so the IF cut derivation can only run once.
def assert_output_absent(path):
    # Resolve the output path for the existence check.
    target = Path(path)
    # Stop before any hashing, loading, or writing when the output already exists.
    if target.exists():
        # Name the existing path in the refusal message.
        raise RuntimeError(f"IF cut derivation already ran; refusing to overwrite {target}")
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
            f"{label} frozen artifact changed during IF cut derivation: "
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


# Recursively refuse any list or tuple so aggregate-only outputs cannot carry row data.
def assert_no_lists(node):
    # Reject list containers at any depth.
    if isinstance(node, (list, tuple)):
        # Report that lists are forbidden in the aggregate config.
        raise ValueError("IF cut config must not contain lists")
    # Walk dictionary values when the node is a dictionary.
    if isinstance(node, dict):
        # Visit every child value.
        for value in node.values():
            # Recurse into the child value.
            assert_no_lists(value)
    # Return None when no list appears.
    return None


# Compute the fixed IF cut as the 99.8th percentile of history anomaly scores.
def compute_if_cut(scores, percentile=PERCENTILE, alert_fraction=ALERT_FRACTION):
    # Convert scores to a one-dimensional float64 vector.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector aligned with rows.
    if values.ndim != 1:
        # Refuse a shaped input that cannot be treated as one score per row.
        raise ValueError("scores must be one-dimensional")
    # Require at least one history score.
    if values.size == 0:
        # Report the empty score vector.
        raise ValueError("scores must not be empty")
    # Refuse non-finite scores because quantile comparisons need finite values.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError("scores contain non-finite values")
    # Read the percentile as a finite float.
    pct = float(percentile)
    # Require a percentile strictly between zero and one hundred.
    if not np.isfinite(pct) or pct <= 0.0 or pct > 100.0:
        # Report the invalid percentile.
        raise ValueError("percentile must be finite and in (0, 100]")
    # Read the alert fraction as a finite float.
    fraction = float(alert_fraction)
    # Require a positive alert fraction at or below one.
    if not np.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        # Report the invalid alert fraction.
        raise ValueError("alert_fraction must be finite and in (0, 1]")
    # Compute the requested percentile with numpy's default linear interpolation.
    cut = float(np.percentile(values, pct))
    # Count history rows at or above the fixed cut.
    alerts = values >= cut
    # Count the selected history alert rows.
    alert_volume = int(np.sum(alerts))
    # Compute the observed history alert rate.
    alert_rate = float(np.mean(alerts))
    # Return the aggregate cut and history statistics.
    return {
        "if_cut": cut,
        "history_alert_volume": alert_volume,
        "history_alert_rate": alert_rate,
    }


# Compute the alert rate and volume of one fixed cut on a score vector.
def compute_alert_rate(scores, cut):
    # Convert scores to a one-dimensional float64 vector.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector aligned with rows.
    if values.ndim != 1:
        # Refuse a shaped input that cannot be treated as one score per row.
        raise ValueError("scores must be one-dimensional")
    # Require at least one score.
    if values.size == 0:
        # Report the empty score vector.
        raise ValueError("scores must not be empty")
    # Refuse non-finite scores because cut comparisons need finite values.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError("scores contain non-finite values")
    # Read the cut as a finite float.
    limit = float(cut)
    # Refuse a non-finite cut.
    if not np.isfinite(limit):
        # Report the non-finite cut.
        raise ValueError("cut must be finite")
    # Count rows at or above the fixed cut.
    alerts = values >= limit
    # Return the aggregate alert rate and volume.
    return {
        "alert_rate": float(np.mean(alerts)),
        "alert_volume": int(np.sum(alerts)),
    }


# Build one validated aggregate payload from the fixed allowed fields.
def build_config_payload(
    if_cut,
    history_rows,
    history_alert_volume,
    history_alert_rate,
    validation_rows,
    validation_alert_volume,
    validation_alert_rate,
    source_window,
    percentile=PERCENTILE,
    alert_fraction=ALERT_FRACTION,
):
    # Build the payload in the fixed aggregate key order.
    payload = {
        "model": "b",
        "model_name": "isolation_forest",
        "percentile": float(percentile),
        "alert_fraction": float(alert_fraction),
        "if_cut": float(if_cut),
        "history_steps": f"{HISTORY_STEPS[0]}-{HISTORY_STEPS[1]}",
        "history_rows": int(history_rows),
        "history_alert_volume": int(history_alert_volume),
        "history_alert_rate": float(history_alert_rate),
        "validation_steps": f"{VALIDATION_STEPS[0]}-{VALIDATION_STEPS[1]}",
        "validation_rows": int(validation_rows),
        "validation_alert_volume": int(validation_alert_volume),
        "validation_alert_rate": float(validation_alert_rate),
        "source_window": source_window,
        "approximation_note": APPROXIMATION_NOTE,
    }
    # Validate the complete payload before returning it.
    validate_config_payload(payload)
    # Return the validated payload.
    return payload


# Validate the complete aggregate IF cut config payload.
def validate_config_payload(payload):
    # Require a dictionary payload with exactly the allowed aggregate keys.
    if not isinstance(payload, dict):
        # Report the expected top-level mapping.
        raise ValueError("IF cut config must be a JSON object")
    # Require exactly the allowed top-level keys.
    if set(payload) != set(CONFIG_KEYS):
        # Report the key mismatch.
        raise ValueError(
            f"IF cut config must contain exactly {list(CONFIG_KEYS)}"
        )
    # Refuse lists anywhere before validating individual fields.
    assert_no_lists(payload)
    # Require the Model B IF model label.
    if payload["model"] != "b":
        # Report the invalid model label.
        raise ValueError("IF cut config model must be 'b'")
    # Require the IF model name.
    if payload["model_name"] != "isolation_forest":
        # Report the invalid model name.
        raise ValueError("IF cut config model_name must be 'isolation_forest'")
    # Require the frozen percentile value without accepting bool.
    if (
        isinstance(payload["percentile"], bool)
        or not isinstance(payload["percentile"], (int, float))
        or float(payload["percentile"]) != float(PERCENTILE)
    ):
        # Report the unexpected percentile.
        raise ValueError(f"percentile must equal {PERCENTILE}")
    # Require the frozen alert fraction value without accepting bool.
    if (
        isinstance(payload["alert_fraction"], bool)
        or not isinstance(payload["alert_fraction"], (int, float))
        or float(payload["alert_fraction"]) != float(ALERT_FRACTION)
    ):
        # Report the unexpected alert fraction.
        raise ValueError(f"alert_fraction must equal {ALERT_FRACTION}")
    # Require a finite cut value without accepting bool.
    if isinstance(payload["if_cut"], bool) or not isinstance(payload["if_cut"], (int, float)):
        # Report the invalid cut type.
        raise ValueError("if_cut must be numeric")
    # Convert the cut to float for finite checks.
    cut_value = float(payload["if_cut"])
    # Require a finite cut.
    if not np.isfinite(cut_value):
        # Report the non-finite cut.
        raise ValueError("if_cut must be finite")
    # Require the frozen history step text.
    if payload["history_steps"] != f"{HISTORY_STEPS[0]}-{HISTORY_STEPS[1]}":
        # Report the unexpected history step text.
        raise ValueError("history_steps must be '1-720'")
    # Require the frozen validation step text.
    if payload["validation_steps"] != f"{VALIDATION_STEPS[0]}-{VALIDATION_STEPS[1]}":
        # Report the unexpected validation step text.
        raise ValueError("validation_steps must be '721-1056'")
    # Require positive non-bool integer row counts.
    for key in ("history_rows", "validation_rows"):
        # Read the current count.
        value = payload[key]
        # Reject bools and non-positive values.
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            # Report the invalid row count.
            raise ValueError(f"{key} must be a positive integer")
    # Require non-negative non-bool integer alert volumes within row counts.
    for volume_key, rows_key in (
        ("history_alert_volume", "history_rows"),
        ("validation_alert_volume", "validation_rows"),
    ):
        # Read the current volume.
        volume = payload[volume_key]
        # Reject bools, negatives, and volumes above the row count.
        if (
            isinstance(volume, bool)
            or not isinstance(volume, int)
            or volume < 0
            or volume > payload[rows_key]
        ):
            # Report the invalid alert volume.
            raise ValueError(f"{volume_key} must be an integer between 0 and {rows_key}")
    # Require finite alert rates in [0, 1] without accepting bool.
    for rate_key in ("history_alert_rate", "validation_alert_rate"):
        # Read the current rate.
        rate = payload[rate_key]
        # Reject bools and non-numeric values.
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            # Report the invalid rate type.
            raise ValueError(f"{rate_key} must be numeric")
        # Convert the rate to float for range checks.
        rate_value = float(rate)
        # Require a finite rate in [0, 1].
        if not np.isfinite(rate_value) or rate_value < 0.0 or rate_value > 1.0:
            # Report the invalid rate range.
            raise ValueError(f"{rate_key} must be finite and in [0, 1]")
    # Require a non-empty text source window.
    if not isinstance(payload["source_window"], str) or not payload["source_window"].strip():
        # Report the invalid source window.
        raise ValueError("source_window must be a non-empty string")
    # Require a non-empty approximation note with the required wording.
    note = payload["approximation_note"]
    # Reject missing or non-text notes.
    if not isinstance(note, str) or not note.strip():
        # Report the invalid note.
        raise ValueError("approximation_note must be a non-empty string")
    # Check the required fixed-cut approximation wording in lowercase.
    note_lower = note.lower()
    # Require the fixed-cut approximation phrase.
    if "fixed-cut approximation" not in note_lower:
        # Report the missing phrase.
        raise ValueError("approximation_note must state fixed-cut approximation")
    # Require the per-fold training quantile phrase.
    if "per-fold training quantile" not in note_lower:
        # Report the missing phrase.
        raise ValueError("approximation_note must state per-fold training quantile")
    # Return None when the complete payload is valid.
    return None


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


# Load the frozen IF feature order and recorded median fill from the results JSON.
def load_if_metadata(path=MODEL_B_IF_RESULTS_PATH):
    # Read the frozen IF results JSON as UTF-8.
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    # Require the recorded 35-feature list.
    features = payload.get("features")
    # Reject a missing or non-list feature field.
    if not isinstance(features, list) or len(features) != EXPECTED_FEATURES:
        # Report the unexpected feature count.
        raise RuntimeError(
            f"IF results features must contain exactly {EXPECTED_FEATURES} entries"
        )
    # Require unique non-empty feature names.
    if len(set(features)) != len(features) or any(
        not isinstance(name, str) or not name.strip() for name in features
    ):
        # Report the malformed feature list.
        raise RuntimeError("IF results features must be unique non-empty strings")
    # Read the recorded median fill mapping.
    median_fill = payload.get("median_fill")
    # Require a mapping keyed by exactly the IF features.
    if not isinstance(median_fill, dict) or set(median_fill) != set(features):
        # Report the median key mismatch.
        raise RuntimeError("IF results median_fill keys do not match IF features")
    # Require finite numeric median values.
    for name in features:
        # Read the current median value.
        value = median_fill[name]
        # Reject bools and non-numeric values.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            # Report the invalid median type.
            raise RuntimeError(f"IF median_fill value for {name!r} must be numeric")
        # Require a finite median value.
        if not np.isfinite(float(value)):
            # Report the non-finite median.
            raise RuntimeError(f"IF median_fill value for {name!r} must be finite")
    # Require the recorded unsupervised fit flag to stay false.
    if bool(payload.get("fit_uses_labels", True)):
        # Report the violated contract.
        raise RuntimeError("IF results unexpectedly record fit_uses_labels=true")
    # Return the ordered features and recorded median fill.
    return list(features), {name: float(median_fill[name]) for name in features}


# Load Model B history and validation rows only through the chunked dev-window loader.
def load_model_b_dev_frame():
    # Import the chunked loader helpers inside the function to keep module import light.
    from src.audits.trust_audit_loaders import _load_features_to_boundary, _read_model_b_raw

    # Read raw rows only through Model B train end step 1056.
    raw_allowed = _read_model_b_raw(MODEL_B_RAW_PATH, chunksize=100000)
    # Require at least one allowed raw row.
    if len(raw_allowed) == 0:
        # Report the empty dev raw frame.
        raise RuntimeError("Model B dev raw frame is empty")
    # Use the highest allowed event sequence as the feature boundary.
    allowed_max = int(raw_allowed["event_sequence"].max())
    # Load feature layers only through the dev boundary.
    features, _manifest, feature_columns = _load_features_to_boundary(
        MODEL_B_FEATURE_DIR,
        allowed_max,
        chunksize=100000,
    )
    # Join raw window labels onto the dev feature rows.
    merged = features.merge(
        raw_allowed,
        on="event_sequence",
        how="inner",
        validate="one_to_one",
    )
    # Require an exact one-to-one join in both directions.
    if len(merged) != len(features) or len(merged) != len(raw_allowed):
        # Report the join mismatch.
        raise RuntimeError(
            "Model B dev join mismatch: "
            f"features={len(features):,} raw={len(raw_allowed):,} merged={len(merged):,}"
        )
    # Return the dev-only frame and ordered feature names.
    return merged, list(feature_columns)


# Derive history and validation IF anomaly scores from dev rows only.
def derive_history_and_validation_scores():
    # Load the frozen IF feature order and recorded median fill.
    if_features, median_fill = load_if_metadata()
    # Load Model B history and validation rows only.
    frame, feature_columns = load_model_b_dev_frame()
    # Require the manifest feature order to match the frozen IF feature order.
    if list(feature_columns) != list(if_features):
        # Report the feature-order mismatch.
        raise RuntimeError("Model B dev feature order does not match IF results features")
    # Read the dev step vector before any window selection.
    steps = frame["step"].to_numpy(dtype=np.int64)
    # Refuse any forbidden Model B test step before scoring.
    assert_no_test_steps(steps, MODEL_B_TEST_RANGE, "Model B")
    # Select the history fit window.
    history_frame = frame.loc[frame["window"] == "history"].copy()
    # Select the validation sanity window.
    validation_frame = frame.loc[frame["window"] == "validation"].copy()
    # Require the recorded history row count.
    if len(history_frame) != EXPECTED_HISTORY_ROWS:
        # Report the history row-count mismatch.
        raise RuntimeError(
            f"Model B history row count mismatch: expected={EXPECTED_HISTORY_ROWS} actual={len(history_frame)}"
        )
    # Require the recorded validation row count.
    if len(validation_frame) != EXPECTED_VALIDATION_ROWS:
        # Report the validation row-count mismatch.
        raise RuntimeError(
            f"Model B validation row count mismatch: expected={EXPECTED_VALIDATION_ROWS} actual={len(validation_frame)}"
        )
    # Read the history step boundaries.
    history_steps = history_frame["step"].to_numpy(dtype=np.int64)
    # Require the history window to match steps 1-720 exactly.
    if int(history_steps.min()) != HISTORY_STEPS[0] or int(history_steps.max()) != HISTORY_STEPS[1]:
        # Report the unexpected history step range.
        raise RuntimeError("Model B history rows fall outside steps 1-720")
    # Read the validation step boundaries.
    validation_steps = validation_frame["step"].to_numpy(dtype=np.int64)
    # Require the validation window to match steps 721-1056 exactly.
    if int(validation_steps.min()) != VALIDATION_STEPS[0] or int(validation_steps.max()) != VALIDATION_STEPS[1]:
        # Report the unexpected validation step range.
        raise RuntimeError("Model B validation rows fall outside steps 721-1056")
    # Import the recorded median fill helper inside the function.
    from src.models.isolation_forest_utils import anomaly_scores, median_fill_recorded

    # Import the frozen feature-matrix builder inside the function.
    from src.models.step01_load_training_tables import feature_matrix

    # Import joblib inside the function to load the frozen IF artifact read-only.
    import joblib

    # Fill history rows with the recorded history medians.
    history_filled = median_fill_recorded(history_frame, if_features, median_fill)
    # Fill validation rows with the recorded history medians.
    validation_filled = median_fill_recorded(validation_frame, if_features, median_fill)
    # Build the float32 history feature matrix.
    x_history = feature_matrix(history_filled, if_features)
    # Build the float32 validation feature matrix.
    x_validation = feature_matrix(validation_filled, if_features)
    # Load the frozen IF estimator without modifying it.
    if_model = joblib.load(MODEL_B_IF_JOBLIB_PATH)
    # Score history rows with the frozen IF anomaly score.
    history_scores = np.asarray(anomaly_scores(if_model, x_history), dtype=float)
    # Score validation rows with the frozen IF anomaly score.
    validation_scores = np.asarray(anomaly_scores(if_model, x_validation), dtype=float)
    # Require finite history scores before the percentile calculation.
    if not np.isfinite(history_scores).all():
        # Report the non-finite history scores.
        raise RuntimeError("Model B history IF scores contain non-finite values")
    # Require finite validation scores before the sanity rate calculation.
    if not np.isfinite(validation_scores).all():
        # Report the non-finite validation scores.
        raise RuntimeError("Model B validation IF scores contain non-finite values")
    # Return the aligned scores and row counts.
    return history_scores, validation_scores, len(history_frame), len(validation_frame)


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
    # Hash the frozen Model B logistic joblib before any loading or scoring work.
    hash_b_before = sha256_file(MODEL_B_JOBLIB_PATH)
    # Require the frozen Model B logistic hash to match the project contract.
    assert_hash_matches(MODEL_B_JOBLIB_PATH, MODEL_B_SHA256, "Model B logistic")
    # Hash the frozen Model B IF joblib before any loading or scoring work.
    hash_if_before = sha256_file(MODEL_B_IF_JOBLIB_PATH)
    # Require the frozen Model B IF hash to match the project contract.
    assert_hash_matches(MODEL_B_IF_JOBLIB_PATH, MODEL_B_IF_SHA256, "Model B IF")
    # Derive history and validation IF scores from dev rows only.
    history_scores, validation_scores, history_rows, validation_rows = (
        derive_history_and_validation_scores()
    )
    # Compute the fixed IF cut and history alert statistics.
    history_stats = compute_if_cut(history_scores, PERCENTILE, ALERT_FRACTION)
    # Compute the validation sanity alert rate at that fixed cut.
    validation_stats = compute_alert_rate(validation_scores, history_stats["if_cut"])
    # Build the aggregate payload with the observed history window text.
    payload = build_config_payload(
        if_cut=history_stats["if_cut"],
        history_rows=history_rows,
        history_alert_volume=history_stats["history_alert_volume"],
        history_alert_rate=history_stats["history_alert_rate"],
        validation_rows=validation_rows,
        validation_alert_volume=validation_stats["alert_volume"],
        validation_alert_rate=validation_stats["alert_rate"],
        source_window=(
            f"Model B IF history steps {HISTORY_STEPS[0]}-{HISTORY_STEPS[1]}"
        ),
    )
    # Refuse any accidental list before writing.
    assert_no_lists(payload)
    # Recheck that the Model A frozen joblib stayed unchanged.
    assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before, "Model A")
    # Recheck that the Model B logistic frozen joblib stayed unchanged.
    assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before, "Model B logistic")
    # Recheck that the Model B IF frozen joblib stayed unchanged.
    assert_hash_unchanged(MODEL_B_IF_JOBLIB_PATH, hash_if_before, "Model B IF")
    # Require the frozen Model A hash still matches the recorded constant after the run.
    assert_hash_matches(MODEL_A_JOBLIB_PATH, MODEL_A_SHA256, "Model A")
    # Require the Model B logistic hash still matches the recorded constant after the run.
    assert_hash_matches(MODEL_B_JOBLIB_PATH, MODEL_B_SHA256, "Model B logistic")
    # Require the Model B IF hash still matches the recorded constant after the run.
    assert_hash_matches(MODEL_B_IF_JOBLIB_PATH, MODEL_B_IF_SHA256, "Model B IF")
    # Write the validated aggregate config to the target path.
    write_config(target, payload)
    # Return the payload for the CLI summary.
    return payload


# Run the one-shot derivation and print a compact summary line.
def main():
    # Run the guarded derivation and capture the validated payload.
    payload = run_derivation()
    # Print the written output path relative to the repository root.
    print(f"[api-if-cut] wrote {OUTPUT_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the aggregate-only fields for the run log.
    print(
        f"[api-if-cut] model={payload['model']} percentile={payload['percentile']} "
        f"alert_fraction={payload['alert_fraction']} if_cut={payload['if_cut']:.17g} "
        f"history_rows={payload['history_rows']} "
        f"history_alert_rate={payload['history_alert_rate']:.17g} "
        f"validation_rows={payload['validation_rows']} "
        f"validation_alert_rate={payload['validation_alert_rate']:.17g}"
    )


# Guard the CLI entry point so importing the module performs no work.
if __name__ == "__main__":
    # Execute the one-shot derivation when run as a module.
    main()
