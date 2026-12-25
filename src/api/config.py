# Purpose: Hold the A13a/A13b API service paths, frozen model hash constants, database path helpers, and guarded JSON config loaders.
# Inputs: Committed configs/api_hold_cut.json, configs/api_monitor.json, and configs/reason_codes.json plus frozen artifact paths; no data/model file is modified.
# Outputs: Validated per-model hold-cut entries, monitor baselines, reason-code mappings, and shared frozen hash/path constants.
# How to run: Imported by src/api/model_loader.py, src/api/monitor.py, src/api/store.py, src/api/scoring.py, src/api/app.py, and tests/test_api_service.py.
# Used by: the A13a/A13b FastAPI scoring service; tier logic reads hold_cut from configs/api_hold_cut.json and monitor baselines/database path from configs/api_monitor.json through this module.

# Read committed JSON configurations deterministically.
import json

# Use math for finite baseline-rate validation.
import math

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

# Reuse the A17 frozen IF artifact paths, hash constant, and aggregate config validator.
from src.api.step_derive_if_cut import (
    # Reuse the frozen Model B IF directory path.
    MODEL_B_IF_DIR,
    # Reuse the frozen Model B IF joblib path.
    MODEL_B_IF_JOBLIB_PATH,
    # Reuse the frozen Model B IF results JSON path.
    MODEL_B_IF_RESULTS_PATH,
    # Reuse the recorded Model B IF SHA-256 constant.
    MODEL_B_IF_SHA256,
    # Reuse the aggregate-only IF cut config validator.
    validate_config_payload as validate_if_cut_config_payload,
)

# Resolve the repository root as two levels above src/api/config.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the derived fixed HOLD cuts from this committed configuration file.
HOLD_CUT_CONFIG_PATH = REPO_ROOT / "configs" / "api_hold_cut.json"

# Read the derived fixed IF shadow cut from this committed configuration file.
IF_CUT_CONFIG_PATH = REPO_ROOT / "configs" / "api_if_cut.json"

# Read descriptive feature reason text from this committed configuration file.
REASON_CODES_PATH = REPO_ROOT / "configs" / "reason_codes.json"

# Read the DEV-only monitor baselines and database path from this committed configuration file.
MONITOR_CONFIG_PATH = REPO_ROOT / "configs" / "api_monitor.json"

# Default to the gitignored API artifact database path when the config does not override it.
DEFAULT_DB_PATH = REPO_ROOT / "artifacts" / "api" / "trustflow.db"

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


# Load and validate the committed IF shadow-cut configuration from JSON.
def load_if_cut_config(path=IF_CUT_CONFIG_PATH):
    # Resolve the configuration path.
    source = Path(path)
    # Read the JSON text as UTF-8.
    payload = json.loads(source.read_text(encoding="utf-8"))
    # Reuse the A17 aggregate schema validation before returning values.
    validate_if_cut_config_payload(payload)
    # Return the validated aggregate IF cut mapping.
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


# Load and validate the committed monitor baseline and database-path config from JSON.
def load_monitor_config(path=MONITOR_CONFIG_PATH):
    # Resolve the monitor configuration path.
    source = Path(path)
    # Read the JSON text as UTF-8.
    payload = json.loads(source.read_text(encoding="utf-8"))
    # Require a JSON object payload.
    if not isinstance(payload, dict):
        # Report the expected top-level mapping.
        raise ValueError("api_monitor.json must be a JSON object")
    # Require a non-empty source note documenting the DEV-only baselines.
    if not isinstance(payload.get("source_note"), str) or not payload["source_note"].strip():
        # Report the missing source note.
        raise ValueError("api_monitor.json must contain a non-empty source_note")
    # Require a non-empty configured database path string.
    if not isinstance(payload.get("database_path"), str) or not payload["database_path"].strip():
        # Report the missing database path.
        raise ValueError("api_monitor.json must contain a non-empty database_path")
    # Read the per-model baseline mapping.
    models = payload.get("models")
    # Require the mapping to carry exactly the two supported model keys.
    if not isinstance(models, dict) or set(models) != {"a", "b"}:
        # Report the required model key set.
        raise ValueError("api_monitor.json models must contain exactly 'a' and 'b'")
    # Validate every model baseline entry in fixed key order.
    for key in ("a", "b"):
        # Read the current model entry.
        entry = models[key]
        # Require each entry to be a JSON object with the three baseline fields.
        if not isinstance(entry, dict) or set(entry) != {"n_alerts", "n_scored", "baseline_rate"}:
            # Report the exact required baseline fields.
            raise ValueError(
                f"api_monitor.json model {key!r} must contain n_alerts, n_scored, baseline_rate"
            )
        # Read the alert count without accepting booleans.
        n_alerts = entry["n_alerts"]
        # Read the scored denominator without accepting booleans.
        n_scored = entry["n_scored"]
        # Require positive integer counts.
        if (
            isinstance(n_alerts, bool)
            or not isinstance(n_alerts, int)
            or n_alerts <= 0
            or isinstance(n_scored, bool)
            or not isinstance(n_scored, int)
            or n_scored <= 0
        ):
            # Report the invalid count values.
            raise ValueError(f"api_monitor.json model {key!r} counts must be positive integers")
        # Require alerts not to exceed scored rows.
        if n_alerts > n_scored:
            # Report the impossible ratio.
            raise ValueError(f"api_monitor.json model {key!r} n_alerts exceeds n_scored")
        # Read the baseline rate without accepting booleans.
        baseline_rate = entry["baseline_rate"]
        # Require a numeric baseline rate.
        if isinstance(baseline_rate, bool) or not isinstance(baseline_rate, (int, float)):
            # Report the invalid baseline rate type.
            raise ValueError(f"api_monitor.json model {key!r} baseline_rate must be numeric")
        # Convert the baseline rate to float for finite checks.
        baseline_value = float(baseline_rate)
        # Require a finite positive rate at or below one.
        if not math.isfinite(baseline_value) or baseline_value <= 0.0 or baseline_value > 1.0:
            # Report the invalid baseline range.
            raise ValueError(f"api_monitor.json model {key!r} baseline_rate must be in (0, 1]")
        # Require the stored rate to match the recorded count ratio within float tolerance.
        if abs(baseline_value - (n_alerts / n_scored)) > 1e-15:
            # Report the inconsistent count and rate values.
            raise ValueError(
                f"api_monitor.json model {key!r} baseline_rate does not match n_alerts / n_scored"
            )
    # Return the validated monitor configuration mapping.
    return payload


# Resolve the SQLite database path from an explicit override or the monitor config.
def get_database_path(monitor_config=None, override=None):
    # Prefer an explicit caller override for tests or runtime deployment.
    if override is not None:
        # Resolve the override path as supplied.
        return Path(override)
    # Read the configured relative or absolute database path when available.
    configured = monitor_config.get("database_path") if isinstance(monitor_config, dict) else None
    # Use the configured path only when it is a non-empty string.
    if isinstance(configured, str) and configured.strip():
        # Convert the configured path to a Path object.
        configured_path = Path(configured)
        # Resolve relative paths against the repository root.
        return configured_path if configured_path.is_absolute() else REPO_ROOT / configured_path
    # Fall back to the committed default artifacts/api path.
    return DEFAULT_DB_PATH
