# Purpose: Hold the A13a API service paths, frozen model hash constants, and guarded JSON config loaders.
# Inputs: Committed configs/api_hold_cut.json and configs/reason_codes.json plus frozen artifact paths; no data/model file is modified.
# Outputs: Validated per-model hold-cut entries, reason-code mappings, and shared frozen hash/path constants.
# How to run: Imported by src/api/model_loader.py, src/api/scoring.py, src/api/app.py, and tests/test_api_service.py.
# Used by: the A13a FastAPI scoring service; tier logic reads hold_cut from configs/api_hold_cut.json through this module.

# Read committed JSON configurations deterministically.
import json

# Resolve repository and configuration paths from this file location.
from pathlib import Path

# Reuse the A13a0 frozen artifact paths, hash constants, and payload schema validator.
from src.api.step_derive_hold_cut import (
    # Reuse the frozen Model A directory path.
    MODEL_A_DIR,
    # Reuse the frozen Model A joblib path.
    MODEL_A_JOBLIB_PATH,
    # Reuse the recorded Model A SHA-256 constant.
    MODEL_A_SHA256,
    # Reuse the frozen Model B directory path.
    MODEL_B_DIR,
    # Reuse the frozen Model B joblib path.
    MODEL_B_JOBLIB_PATH,
    # Reuse the recorded Model B SHA-256 constant.
    MODEL_B_SHA256,
    # Reuse the exact aggregate entry key tuple.
    MODEL_ENTRY_KEYS,
    # Reuse the frozen 75th-percentile constant for schema checks.
    PERCENTILE,
    # Reuse the aggregate-only config validator to reject extra keys and lists.
    validate_config_payload,
)

# Resolve the repository root as two levels above src/api/config.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the derived fixed HOLD cuts from this committed configuration file.
HOLD_CUT_CONFIG_PATH = REPO_ROOT / "configs" / "api_hold_cut.json"

# Read descriptive feature reason text from this committed configuration file.
REASON_CODES_PATH = REPO_ROOT / "configs" / "reason_codes.json"

# Point at the frozen Model A feature tables for feature-name validation if needed.
MODEL_A_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_a"

# Point at the frozen Model B feature tables for the linear SHAP background.
MODEL_B_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_b"

# Point at the raw synthetic_ato file only for guarded Model B train-window background loading.
MODEL_B_RAW_PATH = REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv"

# Map model keys to display names used by /health and service metadata.
MODEL_NAMES = {
    # Name the frozen Model A XGBoost estimator.
    "a": "Model A XGBoost",
    # Name the frozen Model B logistic estimator.
    "b": "Model B logistic",
}

# Map model keys to their frozen artifact directories.
MODEL_DIRS = {
    # Model A artifact directory.
    "a": MODEL_A_DIR,
    # Model B artifact directory.
    "b": MODEL_B_DIR,
}

# Map model keys to their frozen joblib paths for hash verification.
MODEL_JOBLIB_PATHS = {
    # Model A frozen XGBoost joblib path.
    "a": MODEL_A_JOBLIB_PATH,
    # Model B frozen logistic joblib path.
    "b": MODEL_B_JOBLIB_PATH,
}

# Map model keys to their frozen SHA-256 digest constants.
MODEL_SHA256 = {
    # Model A frozen hash constant.
    "a": MODEL_A_SHA256,
    # Model B frozen hash constant.
    "b": MODEL_B_SHA256,
}

# Map model keys to their frozen feature-table directories.
MODEL_FEATURE_DIRS = {
    # Model A feature-table directory.
    "a": MODEL_A_FEATURE_DIR,
    # Model B feature-table directory.
    "b": MODEL_B_FEATURE_DIR,
}


# Load and validate the committed hold-cut configuration from JSON.
def load_hold_cut_config(path=HOLD_CUT_CONFIG_PATH):
    # Resolve the configuration path.
    source = Path(path)
    # Read the JSON text as UTF-8.
    payload = json.loads(source.read_text(encoding="utf-8"))
    # Reuse the exact A13a0 aggregate schema validation before returning values.
    validate_config_payload(payload)
    # Return the validated two-model mapping.
    return payload


# Load and validate the descriptive feature reason-code mapping from JSON.
def load_reason_codes(path=REASON_CODES_PATH):
    # Resolve the reason-code path.
    source = Path(path)
    # Read the JSON mapping as UTF-8.
    mapping = json.loads(source.read_text(encoding="utf-8"))
    # Require a dictionary of feature names to non-empty strings.
    if not isinstance(mapping, dict):
        # Report the expected mapping shape.
        raise ValueError("reason_codes.json must be a JSON object")
    # Walk every mapping entry to validate keys and values.
    for feature, text in mapping.items():
        # Require a non-empty feature key.
        if not isinstance(feature, str) or not feature:
            # Report the invalid key.
            raise ValueError("reason-code keys must be non-empty strings")
        # Require a non-empty descriptive reason string.
        if not isinstance(text, str) or not text.strip():
            # Report the invalid reason text.
            raise ValueError(f"empty reason code for feature {feature!r}")
    # Return the validated mapping.
    return mapping
