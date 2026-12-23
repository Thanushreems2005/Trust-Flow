# Purpose: Load the frozen Model A XGBoost and Model B logistic artifacts once at startup with SHA-256 verification.
# Inputs: Frozen joblib artifacts, models/model_a and models/model_b selection files through the existing adapter, configs/api_hold_cut.json, configs/reason_codes.json, and guarded Model B dev feature rows for the SHAP background.
# Outputs: A two-model loaded registry with verified hashes, thresholds, fixed HOLD cuts, reason codes, and the Model B linear SHAP background; mismatches raise ModelHashMismatchError and refuse startup.
# How to run: Imported by src/api/app.py and tests/test_api_service.py; every data/ and models/ path is read-only.
# Used by: the A13a FastAPI scoring service at startup.

# Compute SHA-256 digests for frozen artifact verification.
import hashlib

# Resolve artifact paths from this file location.
from pathlib import Path

# Use a small typed container for one loaded frozen model and its service metadata.
from dataclasses import dataclass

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


# Compute the uppercase SHA-256 hex digest of one frozen artifact without modifying it.
def sha256_file(path):
    # Read the unchanged bytes and return the uppercase digest matching config constants.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


# Verify both frozen model joblib hashes against the recorded constants before any load.
def verify_frozen_hashes():
    # Prepare the verified hash mapping in fixed key order.
    verified = {}
    # Walk both model keys in fixed order.
    for key in ("a", "b"):
        # Resolve the frozen artifact path and expected digest.
        path = config.MODEL_JOBLIB_PATHS[key]
        # Read the recorded constant digest.
        expected = str(config.MODEL_SHA256[key]).upper()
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


# Load both frozen models once, verify hashes, and bind config-driven metadata.
def load_models(
    hold_cut_path=config.HOLD_CUT_CONFIG_PATH,
    reason_codes_path=config.REASON_CODES_PATH,
):
    # Verify both frozen joblib hashes before loading any model artifact.
    verified_hashes = verify_frozen_hashes()
    # Load and validate the committed fixed HOLD-cut configuration.
    hold_cut_config = config.load_hold_cut_config(hold_cut_path)
    # Load the descriptive feature reason-code map.
    reason_codes = config.load_reason_codes(reason_codes_path)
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
        )
    # Return the complete two-model registry.
    return models
