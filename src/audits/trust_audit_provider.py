# Purpose: Implement the A3c-2 RealProvider for frozen-config trust-audit inputs, toggles, recorded constants, guarded split caches, and the A6 v2 Model B account diagnostic.
# Inputs: Caller-supplied repository root paths for recorded JSON configs, Model A/B/IEEE audit loaders, frozen factories, Model B train-window account ids, and metadata only; no test rows or saved-estimator loads.
# Outputs: RealProvider metadata methods, lazy cached numeric splits, estimator callables, drift specs, existing-test commands, Model B train-row account ids, and relative frozen hash paths.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_provider -v
# Used by: A3c-2 red/green verification and the later single real audit run through trust_audit_runner.

# Use gc to release an evicted previous IEEE-CIS split cache promptly.
import gc  # Standard-library garbage collector.
# Use json to read recorded configuration JSON files read-only.
import json  # Standard-library JSON decoder.
# Use Path to resolve every repository-relative input under the caller's root.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy to produce integer label and event arrays.
import numpy as np  # Standard repository numeric dependency.
# Use pandas to read only Model B train-window account ids for the A6 v2 diagnostic.
import pandas as pd  # Standard repository dataframe dependency.
# Import A3a Model A/B audit loaders that never retain test windows.
from src.audits.trust_audit_loaders import load_model_a_train_validation, load_model_b_train  # Frozen chunked audit loaders.
# Import the frozen A3b-2 existing-test commands and expected counts for Audit 1c.
from src.audits.trust_audit_leak import A3_0_COMMANDS, A3_0_EXPECTED_COUNTS  # Recorded existing-test contract.
# Import the frozen Audit 2 drift spec table so recorded JSON key maps stay consistent.
from src.audits.trust_audit_drift import DRIFT_SPEC  # Frozen 15-estimator drift specification.
# Import the frozen no-test window guard for split construction.
from src.audits.trust_audit_guards import assert_no_test_rows  # Section 5 window guard.
# Import the Model A/B feature-matrix helper from the frozen feature module.
from src.models.step01_load_training_tables import feature_matrix  # Model A/B float32 feature matrix.
# Import the guarded IEEE-CIS loader and its feature-matrix helper.
from src.models.ieee_cis.step01_load_tables import feature_matrix as ieee_feature_matrix, load_ieee_cis_frame  # IEEE train/validation loader and matrix helper.
# Import the Model A/B frozen estimator factories.
from src.models.model_utils import logistic_factory, xgboost_factory  # Model A/B fresh diagnostic factories.
# Import the IEEE-CIS frozen estimator factories.
from src.models.ieee_cis.development import ieee_logistic_factory, ieee_xgboost_factory  # IEEE fresh diagnostic factories.

# Freeze the single allowed validation-only reference archive relative path.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Section 5 allowed reference path.
# Freeze the three IEEE-CIS configuration names in report order.
_IEEE_CONFIGS = ("primary", "sensitivity_c", "secondary_vendor")  # Frozen IEEE-CIS configurations.
# Freeze the two supervised estimator names supported by build_estimator.
_SUPERVISED_ESTIMATORS = ("logistic", "xgboost")  # Supervised estimator names.
# Freeze the three estimator names for recorded IEEE feature-list metadata.
_IEEE_ESTIMATORS = ("logistic", "xgboost", "isolation_forest")  # IEEE estimator names.
# Freeze the expected Model A retained row count from section 12.1(b).
_MODEL_A_EXPECTED_ROWS = 2731934  # Model A train plus validation rows.
# Freeze the expected Model B retained train row count from section 12.1(b).
_MODEL_B_EXPECTED_ROWS = 146690  # Model B train rows.
# Freeze the expected Model B excluded history row count from section 12.1(b).
_MODEL_B_HISTORY_EXCLUDED = 319680  # Model B history rows excluded.
# Freeze the Model A/B feature count expectations from section 12.3.
_MODEL_A_FEATURE_COUNT = 27  # Model A frozen feature count.
# Freeze the Model B feature count expectation from section 12.3.
_MODEL_B_FEATURE_COUNT = 35  # Model B frozen feature count.
# Freeze the per-configuration IEEE-CIS feature count expectations from section 12.3.
_IEEE_FEATURE_COUNTS = {"primary": 66, "sensitivity_c": 66, "secondary_vendor": 441}  # IEEE frozen feature counts.
# Freeze the recorded split row/positive counts from the A3 protocol freeze.
_RECORDED_COUNTS = {  # Split key to recorded rows and positives.
    "model_a_train": {"rows": 2645779, "positives": 5561},  # Model A train window.
    "model_a_validation": {"rows": 86155, "positives": 1286},  # Model A validation window.
    "model_b_train": {"rows": 146690, "positives": 609},  # Model B train window.
    "model_b_oof": {"rows": 110016, "positives": 458},  # Model B OOF validation rows.
    "ieee_primary_train": {"rows": 438125, "positives": 15364},  # IEEE primary train.
    "ieee_primary_validation": {"rows": 75560, "positives": 2617},  # IEEE primary validation.
    "ieee_sensitivity_c_train": {"rows": 438125, "positives": 15364},  # IEEE sensitivity_c train.
    "ieee_sensitivity_c_validation": {"rows": 75560, "positives": 2617},  # IEEE sensitivity_c validation.
    "ieee_secondary_vendor_train": {"rows": 438125, "positives": 15364},  # IEEE secondary_vendor train.
    "ieee_secondary_vendor_validation": {"rows": 75560, "positives": 2617},  # IEEE secondary_vendor validation.
}  # Finish recorded split count table.
# Freeze the recorded Model A full-model validation PR-AUC cross-check value and A6 v2 Model B reference.
_RECORDED_REFERENCES = {  # Section 4 and A6 v2 recorded reference constants.
    "model_a_pr_auc": 0.5433,  # Model A recorded validation reference PR-AUC.
    "model_b_pr_auc": 0.16230866641023795,  # A6 v2 recorded Model B explanatory reference PR-AUC.
}  # Finish the recorded reference map.
# Freeze the aggregate validation/OOF fraud rates documented in section 11.3.
_RECORDED_FRAUD_RATES = {  # Aggregate fraud rates only.
    "model_a_validation": 1286 / 86155,  # Model A validation prevalence.
    "model_b_oof": 458 / 110016,  # Model B OOF prevalence.
    "ieee_validation": 2617 / 75560,  # IEEE validation prevalence.
}  # Finish aggregate fraud-rate constants.
# Freeze the 15 estimator ids to their recorded frozen joblib relative paths.
ESTIMATOR_PATHS = {  # Estimator id to frozen final estimator relative path.
    "model_a_logistic": "models/model_a/final_logistic.joblib",  # Model A logistic.
    "model_a_xgboost": "models/model_a/final_xgboost.joblib",  # Model A XGBoost.
    "model_a_isolation_forest": "models/model_a/if_final.joblib",  # Model A isolation forest.
    "model_b_logistic": "models/model_b/final_logistic.joblib",  # Model B logistic.
    "model_b_xgboost": "models/model_b/final_xgboost.joblib",  # Model B XGBoost.
    "model_b_isolation_forest": "models/model_b/if_final.joblib",  # Model B isolation forest.
    "ieee_primary_logistic": "models/ieee_cis/primary/frozen_logistic.joblib",  # IEEE primary logistic.
    "ieee_primary_xgboost": "models/ieee_cis/primary/frozen_xgboost.joblib",  # IEEE primary XGBoost.
    "ieee_primary_isolation_forest": "models/ieee_cis/primary/frozen_isolation_forest.joblib",  # IEEE primary IF.
    "ieee_sensitivity_c_logistic": "models/ieee_cis/sensitivity_c/frozen_logistic.joblib",  # IEEE sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost": "models/ieee_cis/sensitivity_c/frozen_xgboost.joblib",  # IEEE sensitivity_c XGBoost.
    "ieee_sensitivity_c_isolation_forest": "models/ieee_cis/sensitivity_c/frozen_isolation_forest.joblib",  # IEEE sensitivity_c IF.
    "ieee_secondary_vendor_logistic": "models/ieee_cis/secondary_vendor/frozen_logistic.joblib",  # IEEE secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost": "models/ieee_cis/secondary_vendor/frozen_xgboost.joblib",  # IEEE secondary_vendor XGBoost.
    "ieee_secondary_vendor_isolation_forest": "models/ieee_cis/secondary_vendor/frozen_isolation_forest.joblib",  # IEEE secondary_vendor IF.
}  # Finish frozen estimator path table.
# Build the recorded JSON key-presence specifications keyed by relative path.
_config_specs = {  # Configuration JSON paths and required key paths.
    "models/model_a/dev_selection.json": (("features",), ("logistic", "params"), ("xgboost", "params")),  # Model A dev selection keys.
    "models/model_a/if_dev_selection.json": (("features",), ("selected_params",)),  # Model A IF selection keys.
    "models/model_b/dev_selection.json": (("features",), ("logistic", "params"), ("xgboost", "params")),  # Model B dev selection keys.
    "models/model_b/if_dev_selection.json": (("features",), ("selected_params",)),  # Model B IF selection keys.
}  # Finish configuration JSON specs.
# Build the recorded-result JSON specs read by drift and preflight only.
_result_specs = {  # Recorded result JSON paths and required top-level keys.
    "models/model_a/final_results.json": (("estimators",),),  # Model A final results.
    "models/model_a/if_final_results.json": (("validation_metrics",), ("test_metrics",), ("threshold",), ("threshold_rule",)),  # Model A IF results.
    "models/model_b/final_results.json": (("estimators",),),  # Model B final results.
    "models/model_b/if_final_results.json": (("validation_metrics",), ("test_metrics",), ("threshold",), ("threshold_rule",)),  # Model B IF results.
    "models/ieee_cis/dev_results.json": (("configs",),),  # IEEE combined validation results.
}  # Finish recorded-result JSON specs.
# Build the per-configuration IEEE frozen and final-metrics JSON specs.
_ieee_specs = {  # IEEE-CIS JSON paths and required key paths.
    f"models/ieee_cis/{config}/frozen_{estimator}.json": (("features",), ("selected_params",))  # Frozen estimator config keys.
    for config in _IEEE_CONFIGS  # Cover every frozen IEEE configuration.
    for estimator in _IEEE_ESTIMATORS  # Cover every frozen IEEE estimator.
}  # Finish IEEE frozen config specs.
# Add per-configuration final-metrics JSON paths used by recorded drift reads.
for _config in _IEEE_CONFIGS:  # Walk every IEEE configuration.
    # Require the metrics block in each recorded final-metrics JSON.
    _ieee_specs[f"models/ieee_cis/{_config}/final_metrics.json"] = (("metrics",),)  # IEEE final metrics keys.
# Freeze the combined JSON key-presence specification table after construction.
JSON_SPECS = {**_config_specs, **_result_specs, **_ieee_specs}  # Complete preflight JSON-key map.
# Delete construction temporaries so only the frozen table remains public.
del _config_specs, _result_specs, _ieee_specs, _config  # Remove loop and dict temporaries.


# Build one failure ValueError for malformed recorded configuration content.
def _config_error(message):  # Return a ValueError with a stable prefix.
    # Prefix every configuration error so callers can identify the source.
    return ValueError("invalid frozen config: " + message)  # Configuration error instance.


# Build a fresh RealProvider bound to one repository root.
class RealProvider:  # Real frozen-input provider for the trust-audit runner.
    # Store the caller's repository root and empty per-process split caches.
    def __init__(self, repo_root):  # Initialise paths and lazy caches only.
        # Keep the caller's root as a Path so all relative reads stay under it.
        self.repo_root = Path(repo_root)  # Repository root for every input path.
        # Cache loaded configuration JSON objects read-only per instance.
        self._json_cache = {}  # Relative path to decoded JSON object.
        # Cache the per-estimator frozen feature lists after first read.
        self._feature_lists_cache = None  # Estimator id to feature-name list.
        # Cache the Model A train/validation split for the process lifetime.
        self._model_a_cache = None  # Cached six-item Model A split tuple.
        # Cache the Model B train-only split for the process lifetime.
        self._model_b_cache = None  # Cached four-item Model B train tuple.
        # Cache the Model B train-window account ids for the A6 v2 diagnostic.
        self._model_b_accounts_cache = None  # Cached train-only account id array.
        # Hold at most one IEEE-CIS configuration split at a time.
        self._ieee_cache = None  # Latest IEEE-CIS split tuple.
        # Track which IEEE configuration the single cache entry belongs to.
        self._ieee_cache_config = None  # Configuration token for the cached IEEE split.

    # Decode one recorded JSON file under the caller's repository root.
    def _load_json(self, rel_path):  # Return the read-only decoded JSON object.
        # Normalise the key once for cache lookup and error messages.
        key = str(rel_path).replace("\\", "/")  # POSIX-style relative path.
        # Reuse a decoded JSON object already read by this provider.
        if key in self._json_cache:  # Cache-hit branch.
            # Return the same read-only object for repeated metadata reads.
            return self._json_cache[key]  # Cached JSON payload.
        # Resolve the relative input under the supplied repository root.
        path = self.repo_root / key  # Recorded JSON file path.
        # Decode the UTF-8 JSON text using the standard library decoder.
        payload = json.loads(path.read_text(encoding="utf-8"))  # Parsed recorded JSON.
        # Store the decoded object for later metadata reads.
        self._json_cache[key] = payload  # Cache the read-only payload.
        # Return the decoded object to the caller.
        return payload  # Parsed JSON payload.

    # Read the frozen Model A/B dev_selection feature list from recorded JSON.
    def _ab_selection_features(self, model):  # Return the frozen feature-name list.
        # Resolve the recorded dev_selection path for the requested model.
        rel_path = f"models/{model}/dev_selection.json"  # Frozen Model A/B selection path.
        # Decode the recorded JSON read-only.
        payload = self._load_json(rel_path)  # Recorded selection payload.
        # Require a real list so feature order cannot be guessed.
        features = payload.get("features") if isinstance(payload, dict) else None  # Recorded features.
        # Reject missing or non-list feature metadata.
        if not isinstance(features, list):  # Missing-feature-list guard.
            # Report the malformed recorded path.
            raise _config_error(f"{rel_path} features must be a list")  # Malformed selection.
        # Return a fresh list of string names in recorded order.
        return [str(name) for name in features]  # Recorded feature order.

    # Read the frozen Model A/B isolation-forest feature list from recorded JSON.
    def _ab_if_features(self, model):  # Return the frozen IF feature-name list.
        # Resolve the recorded if_dev_selection path for the requested model.
        rel_path = f"models/{model}/if_dev_selection.json"  # Frozen IF selection path.
        # Decode the recorded JSON read-only.
        payload = self._load_json(rel_path)  # Recorded IF selection payload.
        # Require a real list so IF feature order cannot be guessed.
        features = payload.get("features") if isinstance(payload, dict) else None  # Recorded IF features.
        # Reject missing or non-list feature metadata.
        if not isinstance(features, list):  # Missing-feature-list guard.
            # Report the malformed recorded path.
            raise _config_error(f"{rel_path} features must be a list")  # Malformed IF selection.
        # Return a fresh list of string names in recorded order.
        return [str(name) for name in features]  # Recorded IF feature order.

    # Read one frozen IEEE-CIS estimator feature list from recorded JSON.
    def _ieee_features(self, config, estimator):  # Return the frozen IEEE feature-name list.
        # Only frozen IEEE configurations are supported.
        if config not in _IEEE_CONFIGS:  # Unknown configuration guard.
            # Reject the unknown IEEE configuration token.
            raise ValueError(f"unknown IEEE-CIS configuration: {config}")  # Unsupported config.
        # Resolve the recorded frozen estimator JSON path.
        rel_path = f"models/ieee_cis/{config}/frozen_{estimator}.json"  # Frozen IEEE estimator path.
        # Decode the recorded JSON read-only.
        payload = self._load_json(rel_path)  # Recorded frozen estimator payload.
        # Require a real list so IEEE feature order cannot be guessed.
        features = payload.get("features") if isinstance(payload, dict) else None  # Recorded IEEE features.
        # Reject missing or non-list feature metadata.
        if not isinstance(features, list):  # Missing-feature-list guard.
            # Report the malformed recorded path.
            raise _config_error(f"{rel_path} features must be a list")  # Malformed IEEE config.
        # Return a fresh list of string names in recorded order.
        return [str(name) for name in features]  # Recorded IEEE feature order.

    # Return the common supervised feature list for one IEEE configuration split.
    def _ieee_config_features(self, config):  # Return shared logistic/XGBoost feature list.
        # Read the frozen logistic feature list for this configuration.
        logistic_features = self._ieee_features(config, "logistic")  # Logistic frozen features.
        # Read the frozen XGBoost feature list for this configuration.
        xgboost_features = self._ieee_features(config, "xgboost")  # XGBoost frozen features.
        # A single split matrix can serve both supervised estimators only when lists agree.
        if logistic_features != xgboost_features:  # Feature-list consistency guard.
            # Refuse to guess which frozen list should drive the shared matrix.
            raise _config_error(f"IEEE-CIS {config} logistic/xgboost features differ")  # Inconsistent config.
        # Return the shared frozen feature order.
        return logistic_features  # Shared supervised feature list.

    # Resolve repository-relative frozen feature/raw input paths.
    def _model_a_inputs(self):  # Return Model A feature directory and raw CSV path.
        # Resolve the frozen Model A feature directory under the caller root.
        feature_dir = self.repo_root / "data/features/model_a"  # Model A frozen features.
        # Resolve the frozen PaySim raw CSV under the caller root.
        raw_path = self.repo_root / "data/raw/PS_20174392719_1491204439457_log.csv"  # Model A raw labels.
        # Return both loader inputs.
        return feature_dir, raw_path  # Model A loader inputs.

    # Resolve repository-relative frozen Model B input paths.
    def _model_b_inputs(self):  # Return Model B feature directory and raw CSV path.
        # Resolve the frozen Model B feature directory under the caller root.
        feature_dir = self.repo_root / "data/features/model_b"  # Model B frozen features.
        # Resolve the frozen synthetic_ato raw CSV under the caller root.
        raw_path = self.repo_root / "data/synthetic_ato/synthetic_ato_transactions.csv"  # Model B raw labels.
        # Return both loader inputs.
        return feature_dir, raw_path  # Model B loader inputs.

    # Split a merged train/validation frame into feature matrices and labels without test rows.
    def _split_two_windows(self, frame, features, matrix_func):  # Return the six-item split tuple.
        # Read every window label once for the no-test guard.
        window_values = frame["window"].astype(str).tolist()  # Window labels in frame order.
        # Refuse any test-window label before building matrices.
        assert_no_test_rows(window_values)  # Section 5 no-test guard.
        # Require every retained row to be train or validation.
        if not set(window_values).issubset({"train", "validation"}):  # Unexpected-window guard.
            # Report the unexpected non-train/validation window labels.
            raise RuntimeError(f"unexpected retained windows: {sorted(set(window_values))}")  # Refuse undefined windows.
        # Select train rows in frame order.
        train_frame = frame.loc[frame["window"] == "train"].reset_index(drop=True)  # Model train subset.
        # Select validation rows in frame order.
        val_frame = frame.loc[frame["window"] == "validation"].reset_index(drop=True)  # Model validation subset.
        # Build the float32 train feature matrix using the frozen feature order.
        X_train = matrix_func(train_frame, features)  # Train feature matrix.
        # Build the float32 validation feature matrix using the frozen feature order.
        X_val = matrix_func(val_frame, features)  # Validation feature matrix.
        # Read integer train labels as a flat array.
        y_train = train_frame["label"].to_numpy(dtype=np.int64)  # Train labels.
        # Read integer validation labels as a flat array.
        y_val = val_frame["label"].to_numpy(dtype=np.int64)  # Validation labels.
        # Use event_sequence when present, otherwise TransactionID, for validation alignment.
        event_column = "event_sequence" if "event_sequence" in val_frame.columns else "TransactionID"  # Validation event key.
        # Read validation event keys as integers.
        val_events = val_frame[event_column].to_numpy(dtype=np.int64)  # Validation event keys.
        # Keep separate train and validation window label lists in row order.
        windows = {  # Window labels split by window name.
            "train": train_frame["window"].astype(str).tolist(),  # Train window labels.
            "validation": val_frame["window"].astype(str).tolist(),  # Validation window labels.
        }  # Finish window mapping.
        # Return the six-item split tuple used by the runner.
        return X_train, y_train, X_val, y_val, val_events, windows  # Model split tuple.

    # Load, select frozen features, and cache the Model A train/validation split.
    def model_a_split(self):  # Return the cached six-item Model A split.
        # Return the cached split on repeated calls.
        if self._model_a_cache is not None:  # Cache-hit branch.
            # Reuse the process-lifetime Model A split.
            return self._model_a_cache  # Cached Model A split.
        # Resolve the frozen Model A input paths.
        feature_dir, raw_path = self._model_a_inputs()  # Model A loader inputs.
        # Load only train/validation rows with the section 12.1 row count guard.
        frame, _loader_features, _manifest = load_model_a_train_validation(feature_dir, raw_path, expected_rows=_MODEL_A_EXPECTED_ROWS)  # Chunked Model A audit loader.
        # Read the frozen Model A supervised feature list from JSON.
        features = self._ab_selection_features("model_a")  # Frozen Model A feature order.
        # Split, select frozen features, and guard against test rows.
        split = self._split_two_windows(frame, features, feature_matrix)  # Model A split tuple.
        # Cache the split for the process lifetime.
        self._model_a_cache = split  # Store cached Model A split.
        # Return the newly built split.
        return split  # Model A split tuple.

    # Load, select frozen features, and cache the Model B train-only split.
    def model_b_train(self):  # Return the cached four-item Model B train tuple.
        # Return the cached split on repeated calls.
        if self._model_b_cache is not None:  # Cache-hit branch.
            # Reuse the process-lifetime Model B train split.
            return self._model_b_cache  # Cached Model B train tuple.
        # Resolve the frozen Model B input paths.
        feature_dir, raw_path = self._model_b_inputs()  # Model B loader inputs.
        # Load only train rows with the section 12.1 row count guard.
        frame, _loader_features, _manifest = load_model_b_train(feature_dir, raw_path, expected_rows=_MODEL_B_EXPECTED_ROWS)  # Chunked Model B audit loader.
        # Read the frozen Model B supervised feature list from JSON.
        features = self._ab_selection_features("model_b")  # Frozen Model B feature order.
        # Read the train window labels for the no-test guard.
        windows = frame["window"].astype(str).tolist()  # Model B train window labels.
        # Refuse any test-window label before building the feature matrix.
        assert_no_test_rows(windows)  # Section 5 no-test guard.
        # Require the Model B train-only frame to contain only train window labels.
        if not set(windows).issubset({"train"}):  # Unexpected-window guard.
            # Report the unexpected non-train window labels.
            raise RuntimeError(f"unexpected Model B train windows: {sorted(set(windows))}")  # Refuse non-train rows.
        # Build the float32 Model B feature matrix using the frozen feature order.
        X = feature_matrix(frame, features)  # Model B train feature matrix.
        # Read integer Model B train labels as a flat array.
        y = frame["label"].to_numpy(dtype=np.int64)  # Model B train labels.
        # Require the loader-provided history exclusion count before caching.
        if "history_rows_excluded" not in frame.attrs:  # Missing-history-count guard.
            # Refuse to guess the history row count.
            raise RuntimeError("Model B loader did not report history_rows_excluded")  # Missing loader metadata.
        # Convert the excluded history row count to a plain integer.
        history_excluded = int(frame.attrs["history_rows_excluded"])  # Excluded history rows.
        # Build the four-item split tuple used by the runner.
        split = (X, y, windows, history_excluded)  # Model B train tuple.
        # Cache the split for the process lifetime.
        self._model_b_cache = split  # Store cached Model B train split.
        # Return the newly built split.
        return split  # Model B train tuple.

    # Read Model B train-window account ids aligned with the Model B train rows for diagnostics.
    def model_b_accounts(self):  # Return train-only nameOrig account ids in row order.
        # Reuse the cached account ids on repeated calls.
        if self._model_b_accounts_cache is not None:  # Cache-hit branch.
            # Return a copy so callers cannot mutate cached ids.
            return self._model_b_accounts_cache.copy()  # Cached account ids copy.
        # Resolve the frozen Model B raw CSV path without reading any test labels.
        _feature_dir, raw_path = self._model_b_inputs()  # Frozen Model B raw input path.
        # Accumulate only raw rows through the allowed Model B train end 1056.
        pieces = []  # Kept train-window account rows.
        # Read only the three diagnostic columns in bounded chunks.
        with pd.read_csv(raw_path, usecols=["event_sequence", "step", "nameOrig"], chunksize=100000) as reader:  # Lazy raw read.
            # Walk chunks in file order and stop at the first row beyond step 1056.
            for chunk in reader:  # Chunked raw iteration.
                # Detect rows beyond the frozen Model B train boundary.
                beyond = chunk["step"].to_numpy() > 1056  # Section 12.1 allowed end.
                # Drop every row beyond the allowed boundary before retaining train rows.
                kept = chunk.loc[~beyond]  # Never process test-window rows.
                # Retain rows whose frozen step window is Model B train (721-1056).
                kept = kept.loc[kept["step"].between(721, 1056)]  # Train-window filter only.
                # Append the retained chunk rows when present.
                if len(kept):  # Avoid empty pieces.
                    # Store the train-window account rows.
                    pieces.append(kept[["event_sequence", "step", "nameOrig"]])  # Keep diagnostic columns only.
                # Stop as soon as a chunk crosses the allowed boundary.
                if bool(beyond.any()):  # Early-stop guard.
                    # Later chunks are never read or parsed.
                    break  # Stop before test rows.
        # Build one train-window frame or an empty typed frame.
        if pieces:  # Non-empty branch.
            # Concatenate kept chunks with a fresh index.
            accounts_frame = pd.concat(pieces, ignore_index=True)  # Train-window account frame.
        # Handle the no-row case explicitly.
        else:  # Empty branch.
            # Return an empty typed frame so callers see zero accounts.
            accounts_frame = pd.DataFrame(columns=["event_sequence", "step", "nameOrig"])  # Empty account frame.
        # Require unique retained event keys before aligning account ids by position.
        if not accounts_frame["event_sequence"].is_unique:  # Duplicate-key guard.
            # Refuse an ambiguous account ordering.
            raise RuntimeError("Model B raw file has duplicate event_sequence values")  # Duplicate account keys.
        # Sort retained rows by event_sequence so ids align with loader row order.
        accounts_frame = accounts_frame.sort_values("event_sequence", kind="mergesort").reset_index(drop=True)  # Event-order alignment.
        # Store plain string account ids in loader row order.
        accounts = accounts_frame["nameOrig"].astype(str).to_numpy(dtype=object)  # Train-row account ids.
        # Cache the account ids for repeated diagnostic reads.
        self._model_b_accounts_cache = accounts  # Store cached account ids.
        # Return a copy so callers cannot mutate the cache.
        return accounts.copy()  # Train-only account ids copy.

    # Load one IEEE-CIS configuration split, keeping only the latest configuration cached.
    def ieee_split(self, config):  # Return the six-item IEEE-CIS split tuple.
        # Only frozen IEEE configurations are supported.
        if config not in _IEEE_CONFIGS:  # Unknown configuration guard.
            # Reject the unknown IEEE configuration token.
            raise ValueError(f"unknown IEEE-CIS configuration: {config}")  # Unsupported config.
        # Return the cached split only when the same configuration is requested.
        if self._ieee_cache_config == config and self._ieee_cache is not None:  # Cache-hit branch.
            # Reuse the latest configuration split.
            return self._ieee_cache  # Cached IEEE split tuple.
        # Drop any previous configuration cache before loading the next one.
        if self._ieee_cache is not None:  # Existing-cache branch.
            # Explicitly remove the cached split reference before collection.
            del self._ieee_cache  # Release previous IEEE split.
            # Restore the attribute to None without keeping the old object.
            self._ieee_cache = None  # Clear cached split attribute.
            # Clear the configuration token for the released cache.
            self._ieee_cache_config = None  # Clear cached configuration token.
            # Force collection of the previous configuration's matrix frames.
            gc.collect()  # Free previous IEEE split promptly.
        # Load only train/validation rows with explicit section 12.1(c) guards.
        frame, _loader_features, _manifest = load_ieee_cis_frame(config, windows=("train", "validation"), allow_test=False)  # Guarded IEEE loader.
        # Read the shared frozen supervised feature list for this configuration.
        features = self._ieee_config_features(config)  # Frozen IEEE feature order.
        # Split, select frozen features, and guard against test rows.
        split = self._split_two_windows(frame, features, ieee_feature_matrix)  # IEEE split tuple.
        # Cache the latest IEEE configuration split.
        self._ieee_cache = split  # Store latest IEEE split.
        # Remember which configuration produced the cached split.
        self._ieee_cache_config = config  # Store cached configuration token.
        # Return the newly built split.
        return split  # IEEE split tuple.

    # Return frozen feature lists for all 15 estimators from recorded JSON configs.
    def feature_lists(self):  # Return estimator id to feature-name list mapping.
        # Reuse the cached feature-list mapping when already built.
        if self._feature_lists_cache is not None:  # Cache-hit branch.
            # Return independent list copies so callers cannot mutate provider state.
            return {key: list(value) for key, value in self._feature_lists_cache.items()}  # Copied feature lists.
        # Read Model A and Model B supervised feature lists once.
        model_a_features = self._ab_selection_features("model_a")  # Model A supervised features.
        # Read Model B supervised feature lists once.
        model_b_features = self._ab_selection_features("model_b")  # Model B supervised features.
        # Read Model A isolation-forest features once.
        model_a_if_features = self._ab_if_features("model_a")  # Model A IF features.
        # Read Model B isolation-forest features once.
        model_b_if_features = self._ab_if_features("model_b")  # Model B IF features.
        # Build the complete 15-estimator feature-list mapping in report order.
        lists = {  # Estimator id to frozen feature list.
            "model_a_logistic": list(model_a_features),  # Model A logistic.
            "model_a_xgboost": list(model_a_features),  # Model A XGBoost.
            "model_a_isolation_forest": list(model_a_if_features),  # Model A IF.
            "model_b_logistic": list(model_b_features),  # Model B logistic.
            "model_b_xgboost": list(model_b_features),  # Model B XGBoost.
            "model_b_isolation_forest": list(model_b_if_features),  # Model B IF.
        }  # Finish Model A/B entries.
        # Add every IEEE-CIS estimator feature list from its frozen JSON config.
        for config in _IEEE_CONFIGS:  # Cover all IEEE configurations.
            # Add each estimator's own frozen feature list.
            for estimator in _IEEE_ESTIMATORS:  # Cover all IEEE estimator files.
                # Store the recorded frozen feature order under its estimator id.
                lists[f"ieee_{config}_{estimator}"] = self._ieee_features(config, estimator)  # IEEE estimator features.
        # Cache the completed mapping for future calls.
        self._feature_lists_cache = lists  # Store frozen lists.
        # Return independent list copies so callers cannot mutate provider state.
        return {key: list(value) for key, value in lists.items()}  # Copied feature lists.

    # Return the 15 estimator id to frozen joblib relative path mapping.
    def estimator_paths(self):  # Return estimator id to path string mapping.
        # Return a shallow copy so callers cannot mutate the frozen table.
        return dict(ESTIMATOR_PATHS)  # Frozen estimator path map.

    # Return paths for read-only pre/post SHA-256 hashing of referenced frozen files.
    def hash_paths(self):  # Return label to relative path mapping.
        # Start with every frozen estimator file path.
        paths = {f"estimator_{estimator_id}": rel_path for estimator_id, rel_path in ESTIMATOR_PATHS.items()}  # Estimator hash targets.
        # Add every recorded JSON config/result file read by the audit.
        for index, rel_path in enumerate(JSON_SPECS):  # Walk configured JSON paths deterministically.
            # Store a stable label that is not itself the path value.
            paths[f"json_{index}_{Path(rel_path).name}"] = rel_path  # JSON hash target.
        # Add the single allowed validation-only reference archive.
        paths["reference_npz"] = _ALLOWED_NPZ  # Reference archive hash target.
        # Return the complete frozen-file hash map.
        return paths  # Hash label to relative path map.

    # Return recorded split row/positive counts for runner validation.
    def recorded_counts(self):  # Return a copy of the frozen count mapping.
        # Copy both outer and inner mappings so callers cannot mutate constants.
        return {key: dict(value) for key, value in _RECORDED_COUNTS.items()}  # Recorded counts copy.

    # Return the recorded Model B excluded history row count.
    def recorded_history_excluded(self):  # Return the frozen history exclusion count.
        # Return the integer recorded from the protocol freeze.
        return _MODEL_B_HISTORY_EXCLUDED  # Recorded history row count.

    # Return aggregate recorded fraud rates for raw JSON reporting.
    def recorded_fraud_rates(self):  # Return a copy of the aggregate rates.
        # Copy the aggregate rate mapping so callers cannot mutate constants.
        return dict(_RECORDED_FRAUD_RATES)  # Recorded fraud-rate copy.

    # Return recorded reference constants for Audit 3 cross-check reporting.
    def recorded_references(self):  # Return a copy of recorded reference values.
        # Copy the recorded reference mapping so callers cannot mutate constants.
        return dict(_RECORDED_REFERENCES)  # Recorded reference copy.

    # Return the single allowlisted validation-only reference npz relative path.
    def reference_npz(self):  # Return the frozen reference archive path.
        # Return only the section 5 allowed reference path.
        return _ALLOWED_NPZ  # Allowed reference path.

    # Return the frozen Audit 2 drift spec table for all 15 estimators.
    def drift_spec_table(self):  # Return recorded drift path/key specifications.
        # Return a shallow copy of the frozen 15-entry drift table.
        return dict(DRIFT_SPEC)  # Frozen drift specification table.

    # Return the frozen existing-test commands and expected test counts for Audit 1c.
    def existing_tests(self):  # Return commands and expected counts.
        # Materialize lists so callers can iterate commands and counts safely.
        return [list(command) for command in A3_0_COMMANDS], list(A3_0_EXPECTED_COUNTS)  # Frozen A3-0 test commands.

    # Return the JSON key-presence specification table for preflight validation.
    def json_specs(self):  # Return relative path to key-path tuples mapping.
        # Return a shallow copy so callers cannot mutate the frozen path table.
        return dict(JSON_SPECS)  # Preflight JSON specification copy.

    # Build a fresh diagnostic estimator callable from recorded frozen parameters.
    def build_estimator(self, model, config, estimator):  # Return a callable(y_fit) -> estimator.
        # Only supervised frozen estimators have fresh-fit factories.
        if estimator not in _SUPERVISED_ESTIMATORS:  # Unsupported estimator guard.
            # Reject unsupported estimators rather than inventing fallback settings.
            raise ValueError(f"unsupported estimator builder: {estimator}")  # Unsupported estimator.
        # Handle Model A/B frozen dev_selection parameters.
        if model in ("model_a", "model_b"):  # Model A/B branch.
            # Resolve the recorded dev_selection path for the requested model.
            rel_path = f"models/{model}/dev_selection.json"  # Frozen Model A/B selection path.
            # Decode the recorded JSON read-only.
            payload = self._load_json(rel_path)  # Recorded selection payload.
            # Read the estimator-specific parameter block.
            block = payload.get(estimator) if isinstance(payload, dict) else None  # Logistic or XGBoost block.
            # Read the nested params object from the block.
            params = block.get("params") if isinstance(block, dict) else None  # Recorded frozen params.
            # Require a mapping of frozen parameters.
            if not isinstance(params, dict):  # Missing-params guard.
                # Report the malformed frozen params path.
                raise _config_error(f"{rel_path} {estimator}.params must be an object")  # Missing params.
            # Copy the frozen parameters once for the closure.
            frozen_params = dict(params)  # Independent parameter copy.
            # Choose the Model A/B frozen factory for this estimator.
            factory = logistic_factory if estimator == "logistic" else xgboost_factory  # Model A/B factory.
            # Return a fresh-estimator callable matching the runner contract.
            return lambda y_fit: factory(dict(frozen_params), y_fit)  # Callable(y_fit) -> fresh estimator.
        # Handle IEEE-CIS frozen estimator parameters.
        if model == "ieee":  # IEEE branch.
            # Only frozen IEEE configurations are supported.
            if config not in _IEEE_CONFIGS:  # Unknown configuration guard.
                # Reject the unknown IEEE configuration token.
                raise ValueError(f"unknown IEEE-CIS configuration: {config}")  # Unsupported config.
            # Resolve the recorded frozen estimator JSON path.
            rel_path = f"models/ieee_cis/{config}/frozen_{estimator}.json"  # Frozen IEEE estimator path.
            # Decode the recorded JSON read-only.
            payload = self._load_json(rel_path)  # Recorded frozen estimator payload.
            # Read the recorded selected parameter object.
            params = payload.get("selected_params") if isinstance(payload, dict) else None  # Recorded selected params.
            # Require a mapping of frozen parameters.
            if not isinstance(params, dict):  # Missing-params guard.
                # Report the malformed frozen params path.
                raise _config_error(f"{rel_path} selected_params must be an object")  # Missing params.
            # Copy the frozen parameters once for the closure.
            frozen_params = dict(params)  # Independent parameter copy.
            # Choose the IEEE frozen factory for this estimator.
            factory = ieee_logistic_factory if estimator == "logistic" else ieee_xgboost_factory  # IEEE factory.
            # Return a fresh-estimator callable matching the runner contract.
            return lambda y_fit: factory(dict(frozen_params), y_fit)  # Callable(y_fit) -> fresh estimator.
        # Reject any unknown model token rather than guessing a factory.
        raise ValueError(f"unsupported model: {model}")  # Unsupported model token.
