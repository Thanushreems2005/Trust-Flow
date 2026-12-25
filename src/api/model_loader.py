# Purpose: Load the frozen Model A XGBoost, Model B logistic, and Model B IF artifacts once at startup with SHA-256 verification.
# Inputs: Frozen joblib artifacts, models/model_a and models/model_b selection files through the existing adapter, configs/api_hold_cut.json, configs/api_if_cut.json, configs/reason_codes.json, IF results metadata, and guarded Model B dev feature rows for the SHAP background.
# Outputs: A two-model loaded registry with verified hashes, thresholds, fixed HOLD cuts, reason codes, the Model B linear SHAP background, and the Model B IF shadow watchdog metadata; mismatches raise ModelHashMismatchError and refuse startup.
# How to run: Imported by src/api/app.py and tests/test_api_service.py; every data/ and models/ path is read-only.
# Used by: the A13a/A17 FastAPI scoring service at startup.

# Compute SHA-256 digests for frozen artifact verification.
import hashlib

# Read the frozen IF results JSON metadata.
import json

# Use math for finite median validation.
import math

# Resolve artifact paths from this file location.
from pathlib import Path

# Use a small typed container for one loaded frozen model and its service metadata.
from dataclasses import dataclass, field

# Use joblib to load the frozen Model B IF estimator read-only.
import joblib

# Use pandas for the background feature matrix container.
import pandas as pd

# Reuse the existing frozen model adapter loader without creating new model-loading logic.
from src.streaming.model_adapter import load_frozen_model

# Reuse the existing SHAP deterministic sampler and reason-code validator.
from src.models.shap_explain import deterministic_sample, validate_reason_codes

# Reuse the frozen SHAP background size and seed so API linear SHAP matches the SHAP runner contract.
from src.models.step_run_shap import BACKGROUND_ROWS, SEED

# Reuse the guarded Model B train-only loader that excludes history and test rows.
from src.audits.trust_audit_loaders import load_model_b_train

# Reuse the frozen feature-matrix builder for the Model B background rows.
from src.models.step01_load_training_tables import feature_matrix

# Import shared paths, hash constants, names, and JSON loaders.
from src.api import config


# Use a dedicated startup error so hash mismatches refuse startup clearly.
class ModelHashMismatchError(RuntimeError):
    # Keep normal runtime-error behavior with a hash-specific type name.
    pass


# Hold one loaded frozen model with its service metadata and SHAP background.
@dataclass(frozen=True)
class LoadedModel:
    # Store the lowercase model key.
    key: str

    # Store the human-readable model name for /health.
    name: str

    # Store the frozen adapter that owns the estimator, feature order, and threshold.
    adapter: object

    # Store the frozen decision threshold as a float.
    threshold: float

    # Store the fixed HOLD cut read from configs/api_hold_cut.json.
    hold_cut: float

    # Store the source-window text from the config for health/debug metadata.
    source_window: str

    # Store the config alert count for reference.
    n_alerts: int

    # Store the config percentile for reference.
    percentile: int

    # Store the verified frozen artifact SHA-256 digest.
    sha256: str

    # Store descriptive reason-code text for every feature.
    reason_codes: dict

    # Store the Model B linear SHAP background frame, or None for Model A.
    background: object

    # Store the frozen Model B IF estimator for shadow scoring, or None for Model A.
    if_model: object = None

    # Store the ordered 35 IF feature names for Model B shadow scoring.
    if_features: tuple = ()

    # Store the recorded history median fill mapping for Model B IF features.
    if_median_fill: dict = field(default_factory=dict)

    # Store the fixed IF shadow cut from configs/api_if_cut.json.
    if_cut: float = None

    # Store the verified frozen IF artifact SHA-256 digest.
    if_sha256: str = None


# Compute the uppercase SHA-256 hex digest of one frozen artifact without modifying it.
def sha256_file(path):
    # Read the unchanged bytes and return the uppercase digest matching config constants.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


# Verify the frozen Model A, Model B logistic, and Model B IF joblib hashes before any load.
def verify_frozen_hashes():
    # Prepare the verified hash mapping in fixed key order.
    verified = {}
    # Walk the two model keys plus the Model B IF artifact in fixed order.
    checks = (
        ("a", config.MODEL_JOBLIB_PATHS["a"], config.MODEL_SHA256["a"]),
        ("b", config.MODEL_JOBLIB_PATHS["b"], config.MODEL_SHA256["b"]),
        ("b_if", config.MODEL_B_IF_JOBLIB_PATH, config.MODEL_B_IF_SHA256),
    )
    # Check every frozen artifact before loading any model.
    for key, path, expected_value in checks:
        # Read the recorded constant digest.
        expected = str(expected_value).upper()
        # Require the frozen artifact file to exist before hashing.
        if not Path(path).exists():
            # Refuse startup with a clear missing-artifact hash error.
            raise ModelHashMismatchError(f"frozen {key} artifact is missing: {path}")
        # Compute the current file digest through the patchable module function.
        actual = str(sha256_file(path)).upper()
        # Refuse startup when the artifact bytes do not match the frozen constant.
        if actual != expected:
            # Report both digests for actionable diagnosis.
            raise ModelHashMismatchError(
                f"frozen {key} artifact hash mismatch: expected={expected} actual={actual}"
            )
        # Keep the matching digest for /health reporting.
        verified[key] = actual
    # Return the verified digests.
    return verified


# Load the guarded Model B dev training matrix and draw the frozen SHAP background.
def _load_model_b_background(feature_names):
    # Load only Model B train-window rows through the guarded loader that excludes history and test rows.
    frame, feature_columns, _manifest = load_model_b_train(
        config.MODEL_B_FEATURE_DIR,
        config.MODEL_B_RAW_PATH,
    )
    # Require the loader feature order to match the frozen adapter feature order.
    if [str(name) for name in feature_columns] != [str(name) for name in feature_names]:
        # Stop if the background matrix would be built with a different feature contract.
        raise RuntimeError("Model B background feature order does not match frozen adapter")
    # Build the float32 feature matrix using the existing matrix builder.
    x_train = feature_matrix(frame, list(feature_names))
    # Draw the same deterministic no-replacement background row indices as the SHAP runner.
    indices = deterministic_sample(len(x_train), BACKGROUND_ROWS, seed=SEED)
    # Build the background frame in sampled training-row order.
    background = x_train.iloc[indices].reset_index(drop=True)
    # Return the background frame for analytic linear SHAP.
    return background


# Load the frozen IF feature order and recorded median fill from the results JSON.
def _load_if_metadata(results_path):
    # Read the frozen IF results JSON as UTF-8.
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    # Read the recorded feature list.
    features = payload.get("features")
    # Require exactly the 35 frozen IF features.
    if not isinstance(features, list) or len(features) != 35:
        # Refuse startup when the IF feature contract drifted.
        raise RuntimeError("Model B IF results must contain exactly 35 features")
    # Require unique non-empty feature names.
    if len(set(features)) != len(features) or any(
        not isinstance(name, str) or not name.strip() for name in features
    ):
        # Refuse malformed feature names.
        raise RuntimeError("Model B IF features must be unique non-empty strings")
    # Read the recorded median fill mapping.
    median_fill = payload.get("median_fill")
    # Require a median value for every IF feature.
    if not isinstance(median_fill, dict) or set(median_fill) != set(features):
        # Refuse startup when the median-fill contract drifted.
        raise RuntimeError("Model B IF median_fill keys do not match IF features")
    # Require finite numeric median values.
    for name in features:
        # Read the current median value.
        value = median_fill[name]
        # Reject bools and non-numeric values.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            # Refuse the invalid median type.
            raise RuntimeError(f"Model B IF median_fill value for {name!r} must be numeric")
        # Require a finite median value.
        if not math.isfinite(float(value)):
            # Refuse the non-finite median.
            raise RuntimeError(f"Model B IF median_fill value for {name!r} must be finite")
    # Require the recorded unsupervised fit flag to stay false.
    if bool(payload.get("fit_uses_labels", True)):
        # Refuse startup when the IF fit contract drifted.
        raise RuntimeError("Model B IF results unexpectedly record fit_uses_labels=true")
    # Return the ordered features and recorded median fill.
    return list(features), {name: float(median_fill[name]) for name in features}


# Load both frozen models once, verify hashes, and bind config-driven metadata.
def load_models(
    hold_cut_path=config.HOLD_CUT_CONFIG_PATH,
    reason_codes_path=config.REASON_CODES_PATH,
    if_cut_path=config.IF_CUT_CONFIG_PATH,
    if_results_path=config.MODEL_B_IF_RESULTS_PATH,
):
    # Verify all frozen joblib hashes before loading any model artifact.
    verified_hashes = verify_frozen_hashes()
    # Load and validate the committed fixed HOLD-cut configuration.
    hold_cut_config = config.load_hold_cut_config(hold_cut_path)
    # Load and validate the committed fixed IF shadow-cut configuration.
    if_cut_config = config.load_if_cut_config(if_cut_path)
    # Load the descriptive feature reason-code map.
    reason_codes = config.load_reason_codes(reason_codes_path)
    # Load the frozen IF feature order and recorded median fill.
    if_features, if_median_fill = _load_if_metadata(if_results_path)
    # Load the frozen IF estimator read-only for Model B shadow scoring.
    if_model = joblib.load(config.MODEL_B_IF_JOBLIB_PATH)
    # Require the loaded IF estimator to expose score_samples.
    if not hasattr(if_model, "score_samples"):
        # Refuse startup when the IF artifact is not an Isolation Forest.
        raise RuntimeError("Model B IF artifact does not expose score_samples")
    # Prepare the loaded model registry in fixed key order.
    models = {}
    # Load both frozen adapters through the existing loader in fixed order.
    for key in ("a", "b"):
        # Read the validated hold-cut entry for this model.
        entry = hold_cut_config[key]
        # Load the frozen estimator, feature order, and threshold through the existing adapter loader.
        adapter = load_frozen_model(key.upper(), config.MODEL_DIRS[key])
        # Require the frozen adapter threshold to equal the config threshold exactly.
        if float(adapter.threshold) != float(entry["threshold"]):
            # Refuse startup when the threshold contract drifted.
            raise RuntimeError(
                f"model {key} adapter threshold {adapter.threshold} does not match "
                f"config threshold {entry['threshold']}"
            )
        # Require every adapter feature to have a non-empty descriptive reason code.
        validate_reason_codes(reason_codes, list(adapter.feature_names))
        # Build the Model B frozen SHAP background only for the linear model.
        background = (
            _load_model_b_background(adapter.feature_names)
            if key == "b"
            else None
        )
        # Store the loaded model metadata in the registry.
        models[key] = LoadedModel(
            key=key,
            name=config.MODEL_NAMES[key],
            adapter=adapter,
            threshold=float(adapter.threshold),
            hold_cut=float(entry["hold_cut"]),
            source_window=str(entry["source_window"]),
            n_alerts=int(entry["n_alerts"]),
            percentile=int(entry["percentile"]),
            sha256=verified_hashes[key],
            reason_codes=dict(reason_codes),
            background=background,
            if_model=if_model if key == "b" else None,
            if_features=tuple(if_features) if key == "b" else (),
            if_median_fill=dict(if_median_fill) if key == "b" else {},
            if_cut=float(if_cut_config["if_cut"]) if key == "b" else None,
            if_sha256=verified_hashes["b_if"] if key == "b" else None,
        )
    # Return the complete two-model registry.
    return models
