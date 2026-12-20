# Purpose: Specify the A3c-1 toy contracts for the trust-audit runner, provider interface, resume logic, CLI, and aggregate output guard, plus A6 v2 reference, multi-seed, positives-per-account, and v2 output contracts.
# Inputs: A temporary ToyProvider that writes only toy joblib estimators, toy JSON, a toy hash target, and toy .npz files under TemporaryDirectory; no real data, models/, artifacts/, or real audit run.
# Outputs: Unittest pass/fail outcomes for run_all, resume, count checks, hash guard, output path guard, npz allowlist, and CLI main.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_runner -v
# Used by: A3c-1/A3c-2 red/green verification and later real-provider wiring.

# Use contextlib to capture CLI dry-run output.
import contextlib  # Standard-library output redirection helper.
# Use io to provide a text stream for dry-run output capture.
import io  # Standard-library in-memory text stream.
# Use json to read the written aggregate raw JSON.
import json  # Standard-library JSON decoder.
# Use sys to resolve the current interpreter for the toy existing-test command.
import sys  # Standard-library interpreter path lookup.
# Use tempfile to keep every toy file under a disposable repository root.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use datetime to parse ISO timestamps recorded in run_log.
from datetime import datetime  # Standard-library ISO timestamp parser.
# Use Path to build and inspect temporary toy paths.
from pathlib import Path  # Standard-library path wrapper.
# Use mock to intercept numpy.load and capture stdout without touching real files.
from unittest import mock  # Standard-library patching helper.
# Use numpy for toy arrays, events, labels, and the decoy npz check.
import numpy as np  # Standard repository numeric dependency.
# Use pandas for small named-column toy frames.
import pandas as pd  # Standard repository dataframe dependency.
# Use joblib to save toy fitted estimators for Audit 1b checks.
import joblib  # Repository estimator serialization dependency.
# Use LogisticRegression to create fitted toy estimators with feature_names_in_.
from sklearn.linear_model import LogisticRegression  # Small toy fitted estimator.
# Use XGBClassifier for the required small toy shortcut and shuffle fits.
from xgboost import XGBClassifier  # Repository gradient-boosting dependency.
# Import the runner entry points under test; the missing module is the intended RED state.
from src.audits.trust_audit_runner import main, run_all  # Load the new runner module only.
# Import frozen A6 v2 interpretation and diagnostic helpers for expected toy values.
from src.audits.trust_audit_core import interpret_multiseed, positives_per_account  # Expected v2 summary helpers.
# Import the frozen time-ordered fold helper to derive OOF scored rows.
from src.models.model_utils import time_ordered_folds  # Frozen fold protocol.

# Freeze the single allowed relative npz path used by the toy provider.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Section 5 allowed reference path.
# Freeze the required check keys in the runner's documented order.
_CHECK_KEYS = (  # Ordered aggregate result keys expected in a full toy run.
    "hash_before",  # Pre-run frozen-input hashes.
    "audit2",  # Audit 2 recorded drift check.
    "audit_1b",  # Audit 1b forbidden-name check.
    "audit_1c",  # Audit 1c split/order/existing-test check.
    "audit_1a",  # Audit 1a seed-2026 label-shuffle check.
    "audit3_model_a",  # Required Audit 3 Model A shortcut check.
    "audit3_model_b_exploratory",  # Exploratory Audit 3 Model B mirror.
    "hash_after",  # Post-run frozen-input hashes.
    "hash_guard",  # Before/after preservation status.
)  # Finish the expected check-key order.
# Freeze the frozen estimator scope ids and feature counts for the toy provider.
_TOY_ESTIMATORS = {  # Estimator id to frozen expected feature count.
    "model_a_logistic": 27,  # Model A logistic count.
    "model_a_xgboost": 27,  # Model A XGBoost count.
    "model_a_isolation_forest": 27,  # Model A isolation forest count.
    "model_b_logistic": 35,  # Model B logistic count.
    "model_b_xgboost": 35,  # Model B XGBoost count.
    "model_b_isolation_forest": 35,  # Model B isolation forest count.
    "ieee_primary_logistic": 66,  # IEEE-CIS primary logistic count.
    "ieee_primary_xgboost": 66,  # IEEE-CIS primary XGBoost count.
    "ieee_primary_isolation_forest": 66,  # IEEE-CIS primary isolation forest count.
    "ieee_sensitivity_c_logistic": 66,  # IEEE-CIS sensitivity_c logistic count.
    "ieee_sensitivity_c_xgboost": 66,  # IEEE-CIS sensitivity_c XGBoost count.
    "ieee_sensitivity_c_isolation_forest": 66,  # IEEE-CIS sensitivity_c isolation forest count.
    "ieee_secondary_vendor_logistic": 441,  # IEEE-CIS secondary_vendor logistic count.
    "ieee_secondary_vendor_xgboost": 441,  # IEEE-CIS secondary_vendor XGBoost count.
    "ieee_secondary_vendor_isolation_forest": 441,  # IEEE-CIS secondary_vendor isolation forest count.
}  # Finish the toy estimator scope map.
# Freeze the recorded reference PR-AUC used for descriptive alignment cross-check.
_RECORDED_PR = 0.5433  # Section 4 recorded full-model validation PR-AUC.
# Freeze the recorded Model B exploratory reference PR-AUC from spec section 4.
_RECORDED_MODEL_B_PR = 0.16230866641023795  # A6 v2 recorded Model B reference.


# Build clean toy feature names with no forbidden exact names, substrings, or id_ prefix.
def _feature_names(count):  # Return count clean feature names.
    # Generate unique deterministic names that contain none of the frozen forbidden tokens.
    return [f"feature_{index}" for index in range(count)]  # Clean toy feature list.


# Build a small deterministic toy provider that writes every toy file under the temporary repo root.
class ToyProvider:  # Plain class implementing the documented runner provider interface.
    # Prepare toy splits, estimator files, drift JSON, reference npz, and hash target under repo_root.
    def __init__(self, repo_root, mutate_hash=False):  # Store the temporary repo root and options.
        # Keep the temporary repository root as a Path.
        self.repo_root = Path(repo_root)  # Temporary root for all toy files.
        # Record every estimator-builder call for skip, order, and no-fit assertions.
        self.builder_calls = []  # Ordered builder call log.
        # Remember whether the hash target should change during the first builder call.
        self.mutate_hash = mutate_hash  # Simulated frozen-file mutation flag.
        # Track whether the simulated mutation has happened.
        self._mutated = False  # One-shot mutation marker.
        # Track the history_excluded value returned by model_b_train.
        self.history_excluded = 0  # Toy Model B excluded-history count.
        # Build the toy in-memory splits and labels.
        self._build_splits()  # Create toy data only.
        # Write the allowlisted reference npz plus a decoy non-allowlisted npz.
        self._write_reference_files()  # Create toy npz archives only.
        # Write one toy recorded drift JSON file.
        self._write_drift_json()  # Create toy recorded drift JSON only.
        # Write 15 toy fitted joblib estimators with exact feature counts.
        self._write_estimators()  # Create toy estimator files only.
        # Write the toy hash target under the temporary root.
        self._write_hash_target()  # Create one toy hash file only.

    # Build deterministic toy train/validation and Model B frames with no test windows.
    def _build_splits(self):  # Create in-memory toy arrays and frames.
        # Use a fixed toy generator so every test sees identical splits.
        rng = np.random.default_rng(11)  # Fixed toy feature generator.
        # Create 100 toy rows for small deterministic splits.
        n_rows = 100  # Toy row count.
        # Build a small frame with the two time columns and an informative signal.
        frame = pd.DataFrame(  # Small toy feature frame.
            {  # Toy columns.
                "hour_of_day": rng.integers(0, 24, n_rows).astype(float),  # Toy hour column.
                "day_of_week": rng.integers(0, 7, n_rows).astype(float),  # Toy day column.
                "signal": rng.normal(size=n_rows),  # Informative non-time signal.
                "noise": rng.normal(size=n_rows),  # Noise column.
            }  # Finish toy columns.
        )  # Finish toy frame.
        # Balance labels by the median signal so toy fraud rates are near one half.
        labels = (frame["signal"].to_numpy() > np.median(frame["signal"])).astype(int)  # Signal-driven labels.
        # Keep the six train rows and forty validation rows in separate frames.
        self.X_train = frame.iloc[:60].reset_index(drop=True)  # Model A/IEEE toy train frame.
        # Keep the unchanged train labels aligned with the train frame.
        self.y_train = labels[:60].copy()  # Model A/IEEE toy train labels.
        # Keep the forty validation rows in a separate frame.
        self.X_val = frame.iloc[60:].reset_index(drop=True)  # Model A/IEEE toy validation frame.
        # Keep the unchanged validation labels aligned with the validation frame.
        self.y_val = labels[60:].copy()  # Model A/IEEE toy validation labels.
        # Use sequential event numbers for the validation window.
        self.val_event_sequence = np.arange(100, 140, dtype=int)  # Validation event sequence.
        # Store window labels as a mapping with train and validation lists.
        self.window_labels = {  # Frozen-window labels for the toy split.
            "train": ["train"] * 60,  # Toy train window labels.
            "validation": ["validation"] * 40,  # Toy validation window labels.
        }  # Finish window label mapping.
        # Use the full toy frame for Model B OOF checks.
        self.X_model_b = frame.copy()  # Model B toy train frame.
        # Reuse the balanced signal-driven labels for Model B.
        self.y_model_b = labels.copy()  # Model B toy labels.
        # Assign deterministic toy account ids aligned with Model B train rows.
        self.model_b_accounts_values = np.array([f"acct_{index % 7}" for index in range(n_rows)], dtype=object)  # Toy account ids.
        # Label every Model B row as train so no test label exists.
        self.model_b_windows = ["train"] * n_rows  # Model B toy window labels.
        # Record row and positive counts for every split key the runner validates.
        self.counts = {  # Split key to recorded counts.
            "model_a_train": {"rows": 60, "positives": int(self.y_train.sum())},  # Model A train counts.
            "model_a_validation": {"rows": 40, "positives": int(self.y_val.sum())},  # Model A validation counts.
            "model_b_train": {"rows": 100, "positives": int(self.y_model_b.sum())},  # Model B train counts.
        }  # Finish split count table.
        # Add IEEE count entries matching the shared toy split for all three configurations.
        for config in ("primary", "sensitivity_c", "secondary_vendor"):  # Cover frozen IEEE configurations.
            # Record train counts under the configuration-specific key.
            self.counts[f"ieee_{config}_train"] = {"rows": 60, "positives": int(self.y_train.sum())}  # IEEE train counts.
            # Record validation counts under the configuration-specific key.
            self.counts[f"ieee_{config}_validation"] = {"rows": 40, "positives": int(self.y_val.sum())}  # IEEE validation counts.
        # Store a few toy recorded fraud rates for aggregate output.
        self.fraud_rates = {  # Recorded rate constants for reporting.
            "model_a_validation": float(self.y_val.mean()),  # Model A validation fraud rate.
            "model_b_oof": float(self.y_model_b.mean()),  # Model B toy OOF fraud rate.
            "ieee_validation": float(self.y_val.mean()),  # IEEE validation fraud rate.
        }  # Finish toy fraud rate table.
        # Store the recorded references needed by runner audit3.
        self.references = {"model_a_pr_auc": _RECORDED_PR, "model_b_pr_auc": _RECORDED_MODEL_B_PR}  # Toy reference constants.

    # Write the allowlisted reference npz and a decoy npz that must never be loaded.
    def _write_reference_files(self):  # Create toy npz files under the temporary root.
        # Join the allowlisted path under the temporary root.
        target = self.repo_root / _ALLOWED_NPZ  # Allowed toy reference path.
        # Create parent directories for the toy reference archive.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure artifacts/policy_study exists in temp.
        # Save the validation-only reference arrays without pickle support.
        np.savez(  # Write the toy allowed reference archive.
            target,  # Allowed temporary archive path.
            event_sequence=self.val_event_sequence,  # Validation event sequence.
            step=np.arange(501, 541, dtype=int),  # Validation-only Model A steps.
            label=self.y_val,  # Validation labels.
            score=self.X_val["signal"].to_numpy(dtype=float),  # Toy validation scores.
        )  # Finish allowed archive.
        # Write a decoy test-score name under the same temporary artifacts tree.
        decoy = self.repo_root / "artifacts/policy_study/test_scores_model_a_xgboost.npz"  # Decoy forbidden-name archive.
        # Save a tiny decoy array under the forbidden test-score name.
        np.savez(decoy, score=np.array([0.0, 1.0]))  # Decoy must never be opened.

    # Write one toy recorded drift JSON matching a minimal spec table entry.
    def _write_drift_json(self):  # Create a toy recorded drift JSON file.
        # Choose a relative toy path under the temporary root.
        target = self.repo_root / "toy/drift_results.json"  # Toy recorded drift path.
        # Create the toy directory before writing.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy directory exists in temp.
        # Build a complete recorded drift payload with identical validation and test metrics.
        payload = {  # Toy recorded drift JSON.
            "test_positives": 20,  # Toy test positives remain top-level.
            "estimators": {  # Recorded estimator block.
                "logistic": {  # Toy logistic estimator record.
                    "validation_metrics": {"tp": 15, "fp": 10, "rows": 40, "positives": 20},  # Nested validation positives match the v2 key path.
                    "test_metrics": {"tp": 15, "fp": 10, "rows": 40},  # Toy test metrics.
                    "threshold": 0.5,  # Toy threshold.
                    "threshold_rule": "toy fixed threshold",  # Toy threshold rule text.
                },  # Finish toy logistic record.
            },  # Finish estimator block.
        }  # Finish toy drift payload.
        # Write the toy JSON as UTF-8 text.
        target.write_text(json.dumps(payload), encoding="utf-8")  # Save toy drift JSON.

    # Write 15 toy joblib estimators whose feature_names_in_ match the frozen feature counts.
    def _write_estimators(self):  # Create toy fitted estimators under the temporary root.
        # Prepare the feature-list map and estimator-path map.
        self._feature_lists = {}  # Estimator id to toy feature names.
        # Prepare the estimator path map with relative toy paths.
        self._estimator_paths = {}  # Estimator id to relative toy joblib path.
        # Use a fixed generator for deterministic toy estimator fitting.
        rng = np.random.default_rng(13)  # Fixed estimator fixture generator.
        # Cache one fitted toy estimator per distinct feature count.
        fitted_by_count = {}  # Feature count to fitted toy estimator.
        # Walk every estimator id in the frozen toy scope.
        for estimator_id, count in _TOY_ESTIMATORS.items():  # Create one estimator file per id.
            # Build the clean feature names for this estimator's frozen count.
            names = _feature_names(count)  # Toy feature names.
            # Store the feature list for Audit 1b.
            self._feature_lists[estimator_id] = names  # Register toy feature list.
            # Fit one toy estimator per distinct count and reuse it for identical counts.
            if count not in fitted_by_count:  # Cache-miss check.
                # Build a tiny toy frame with the exact named columns and a couple of rows.
                toy_x = pd.DataFrame(rng.normal(size=(8, count)), columns=names)  # Toy design frame.
                # Balance toy labels for a valid two-class fit.
                toy_y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int)  # Toy binary labels.
                # Fit a toy logistic estimator so feature_names_in_ is present.
                fitted_by_count[count] = LogisticRegression(max_iter=100, solver="liblinear", random_state=0).fit(toy_x, toy_y)  # Toy fitted estimator.
            # Choose a relative toy estimator path under the temporary root.
            rel_path = f"toy/estimators/{estimator_id}.joblib"  # Relative toy joblib path.
            # Resolve the toy estimator path under the temporary root.
            target = self.repo_root / rel_path  # Toy joblib target.
            # Create the toy estimator directory.
            target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy estimators directory exists in temp.
            # Save the fitted toy estimator read-only for runner loading.
            joblib.dump(fitted_by_count[count], target)  # Save toy joblib file.
            # Register the relative path for Audit 1b.
            self._estimator_paths[estimator_id] = rel_path  # Register toy estimator path.

    # Write one toy hash target file under the temporary root.
    def _write_hash_target(self):  # Create the toy hash target.
        # Resolve the toy hash target path.
        target = self.repo_root / "toy/hash_target.bin"  # Toy frozen-file stand-in.
        # Create the toy directory before writing.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy directory exists in temp.
        # Write fixed toy bytes so the before hash is deterministic.
        target.write_bytes(b"toy-hash-target")  # Save toy hash target bytes.

    # Return feature lists for Audit 1b.
    def feature_lists(self):  # Provider contract: estimator id to feature names.
        # Return the prepared toy feature lists.
        return self._feature_lists  # Feature-name map for 1b.

    # Return estimator paths for Audit 1b.
    def estimator_paths(self):  # Provider contract: estimator id to estimator path.
        # Return a shallow copy so callers cannot mutate the provider map.
        return dict(self._estimator_paths)  # Toy estimator path map.

    # Return hash target paths for hash_before and hash_after.
    def hash_paths(self):  # Provider contract: label to hash target path.
        # Return one relative toy hash target.
        return {"toy_artifact": "toy/hash_target.bin"}  # Toy hash target map.

    # Return the Model A/IEEE train-validation split and validation event sequence.
    def model_a_split(self):  # Provider contract: Model A train/validation split.
        # Return the six required Model A split items.
        return (  # Tuple matching the documented model_a_split contract.
            self.X_train,  # Model A train features.
            self.y_train,  # Model A train labels.
            self.X_val,  # Model A validation features.
            self.y_val,  # Model A validation labels.
            self.val_event_sequence,  # Validation event sequence for reference alignment.
            self.window_labels,  # Train/validation window labels.
        )  # Finish Model A split tuple.

    # Return the Model B train frame, labels, windows, and excluded-history count.
    def model_b_train(self):  # Provider contract: Model B train-only data.
        # Return the four required Model B train items.
        return (  # Tuple matching the documented model_b_train contract.
            self.X_model_b,  # Model B train features.
            self.y_model_b,  # Model B train labels.
            self.model_b_windows,  # Model B train window labels.
            self.history_excluded,  # Excluded history row count.
        )  # Finish Model B train tuple.

    # Return toy Model B train-row account ids for the positives-per-account diagnostic.
    def model_b_accounts(self):  # Provider contract: account ids aligned with Model B train rows.
        # Return a copy so callers cannot mutate provider state.
        return self.model_b_accounts_values.copy()  # Toy account ids aligned with y_model_b.

    # Return a toy train/validation split for an IEEE configuration.
    def ieee_split(self, config):  # Provider contract: IEEE configuration split.
        # Ignore the configuration and reuse the deterministic toy split.
        return self.model_a_split()  # Toy IEEE split tuple.

    # Build a fresh toy estimator callable for the requested model/configuration/estimator.
    def build_estimator(self, model, config, estimator):  # Provider contract: estimator factory.
        # Record the requested estimator build for order and skip assertions.
        self.builder_calls.append((model, config, estimator))  # Log one builder request.
        # Optionally mutate the toy hash target on the first builder call.
        if self.mutate_hash and not self._mutated:  # One-shot mutation branch.
            # Open the toy hash target in append mode under the temporary root.
            with open(self.repo_root / "toy/hash_target.bin", "ab") as handle:  # Simulated frozen-file change.
                # Append bytes so the post-run hash differs from the pre-run hash.
                handle.write(b"-changed")  # One-shot mutation bytes.
            # Mark the mutation as completed.
            self._mutated = True  # Prevent further hash changes.
        # Build the requested small toy estimator type.
        if estimator == "xgboost":  # Toy XGBoost branch.
            # Return a callable accepting fit labels and returning a fresh 5-tree toy XGBoost.
            def build_xgb(y_fit):  # Toy XGBoost factory.
                # Read labels as integers for a simple toy positive weight.
                y_array = np.asarray(y_fit, dtype=int)  # Toy fit labels.
                # Count toy positives safely.
                positives = int(y_array.sum())  # Toy positive count.
                # Count toy negatives safely.
                negatives = int(len(y_array) - positives)  # Toy negative count.
                # Compute a simple scale_pos_weight without inventing new frozen settings.
                scale = (negatives / positives) if positives else 1.0  # Toy positive weight.
                # Return a deterministic five-tree toy XGBoost classifier.
                return XGBClassifier(  # Toy 5-tree XGBoost classifier.
                    n_estimators=5,  # Required small toy tree count.
                    max_depth=2,  # Shallow toy trees.
                    learning_rate=0.1,  # Fixed toy learning rate.
                    subsample=1.0,  # Deterministic row sampling.
                    colsample_bytree=1.0,  # Deterministic column sampling.
                    min_child_weight=1,  # Fixed toy leaf weight.
                    reg_lambda=1.0,  # Fixed toy L2 penalty.
                    scale_pos_weight=float(scale),  # Label-derived toy weight.
                    objective="binary:logistic",  # Binary probability objective.
                    eval_metric="aucpr",  # Recorded ranking metric.
                    tree_method="hist",  # Deterministic histogram trees.
                    random_state=0,  # Frozen estimator seed.
                    n_jobs=1,  # Single-thread determinism for the toy test.
                )  # Finish toy estimator.
            # Return the toy XGBoost builder closure.
            return build_xgb  # Callable(y) -> fresh estimator.
        # Build a small toy logistic estimator for logistic requests.
        if estimator == "logistic":  # Toy logistic branch.
            # Return a callable accepting fit labels and returning a fresh toy logistic estimator.
            def build_logistic(y_fit):  # Toy logistic factory.
                # Ignore labels and return a fresh deterministic toy logistic classifier.
                return LogisticRegression(max_iter=200, solver="liblinear", random_state=0)  # Fresh toy logistic.
            # Return the toy logistic builder closure.
            return build_logistic  # Callable(y) -> fresh estimator.
        # Refuse unsupported estimator names rather than inventing a toy fallback.
        raise ValueError(f"unsupported toy estimator: {estimator}")  # Explicit unsupported request.

    # Return a minimal toy drift spec table for load_drift_records.
    def drift_spec_table(self):  # Provider contract: Audit 2 recorded JSON spec.
        # Return one complete spec entry pointing at the temporary toy JSON.
        return {  # Toy drift spec table.
            "model_a_logistic": {  # One toy estimator entry.
                "dataset": "Model A",  # Toy dataset label.
                "configuration": "model_a",  # Toy configuration label.
                "estimator": "logistic",  # Toy estimator label.
                "validation": {  # Validation-side record keys.
                    "path": "toy/drift_results.json",  # Toy JSON path under temp root.
                    "keys": {  # Validation field paths.
                        "tp": ("estimators", "logistic", "validation_metrics", "tp"),  # Validation TP key path.
                        "fp": ("estimators", "logistic", "validation_metrics", "fp"),  # Validation FP key path.
                        "rows": ("estimators", "logistic", "validation_metrics", "rows"),  # Validation rows key path.
                        "positives": ("estimators", "logistic", "validation_metrics", "positives"),  # A6 v2 nested validation positives path.
                        "threshold": ("estimators", "logistic", "threshold"),  # Threshold key path.
                        "threshold_rule": ("estimators", "logistic", "threshold_rule"),  # Threshold-rule key path.
                    },  # Finish validation key map.
                },  # Finish validation side.
                "test": {  # Test-side record keys read only as recorded numbers.
                    "path": "toy/drift_results.json",  # Toy JSON path under temp root.
                    "keys": {  # Test field paths.
                        "tp": ("estimators", "logistic", "test_metrics", "tp"),  # Test TP key path.
                        "fp": ("estimators", "logistic", "test_metrics", "fp"),  # Test FP key path.
                        "rows": ("estimators", "logistic", "test_metrics", "rows"),  # Test rows key path.
                        "positives": ("test_positives",),  # Test positives key path.
                        "threshold": ("estimators", "logistic", "threshold"),  # Threshold key path.
                        "threshold_rule": ("estimators", "logistic", "threshold_rule"),  # Threshold-rule key path.
                    },  # Finish test key map.
                },  # Finish test side.
            },  # Finish toy estimator spec.
        }  # Finish toy drift spec table.

    # Return a tiny toy command that only prints unittest-shaped output.
    def existing_tests(self):  # Provider contract: existing test commands and expected counts.
        # Build one toy command that prints one parsed test and an OK line.
        command = [sys.executable, "-c", "print('Ran 1 test in 0.001s'); print('OK')"]  # Toy unittest-shaped command.
        # Return the command list and matching expected count list.
        return [command], [1]  # One toy command expecting one test.

    # Return the single allowed reference npz relative path.
    def reference_npz(self):  # Provider contract: Audit 3 reference archive path.
        # Return only the section 5 allowlisted path.
        return _ALLOWED_NPZ  # Allowed validation-only reference path.

    # Return recorded row and positive counts for split validation.
    def recorded_counts(self):  # Provider contract: recorded counts table.
        # Return the prepared count mapping.
        return self.counts  # Recorded split counts.

    # Return the recorded Model B excluded-history count.
    def recorded_history_excluded(self):  # Provider contract: recorded history_excluded.
        # Return zero history excluded for the toy Model B train frame.
        return 0  # Recorded excluded-history count.

    # Return toy recorded fraud rates for aggregate output.
    def recorded_fraud_rates(self):  # Provider contract: recorded fraud rates.
        # Return the prepared toy rate mapping.
        return dict(self.fraud_rates)  # Recorded fraud rates.

    # Return toy recorded references used by Audit 3 reporting.
    def recorded_references(self):  # Provider contract: recorded reference constants.
        # Return a shallow copy of the toy reference constants.
        return dict(self.references)  # Recorded references.


# Read the written aggregate raw JSON from the temporary repo root.
def _read_raw(repo_root):  # Return the decoded raw JSON object.
    # Build the allowed raw JSON path under the temporary root.
    path = Path(repo_root) / "docs/trust-audit-raw.json"  # Allowed aggregate output path.
    # Decode the file as UTF-8 JSON.
    return json.loads(path.read_text(encoding="utf-8"))  # Parsed raw JSON object.


# Recursively verify aggregate JSON has no arrays and no list longer than 1000.
def _assert_aggregate_only(test_case, value):  # Recursively check one JSON value.
    # Reject any numpy array anywhere in the returned aggregate object.
    test_case.assertNotIsInstance(value, np.ndarray)  # No ndarray values permitted.
    # Recurse into dictionary values.
    if isinstance(value, dict):  # Dictionary branch.
        # Walk every dictionary value.
        for item in value.values():  # Cover every aggregate field.
            # Check the nested value recursively.
            _assert_aggregate_only(test_case, item)  # Recursive dictionary check.
        # Stop after handling the dictionary.
        return  # Done with this dictionary.
    # Inspect list and tuple containers.
    if isinstance(value, (list, tuple)):  # Sequence branch.
        # Require every sequence to respect the aggregate list limit.
        test_case.assertLessEqual(len(value), 1000)  # No list longer than 1000.
        # Walk every sequence item.
        for item in value:  # Cover every aggregate sequence item.
            # Check the nested item recursively.
            _assert_aggregate_only(test_case, item)  # Recursive sequence check.
        # Stop after handling the sequence.
        return  # Done with this sequence.


# Hold the A3c-1 runner toy tests.
class AuditRunnerTests(unittest.TestCase):  # Runner toy contract tests.
    # Verify a full toy run writes every check key, per-audit statuses, and a complete run log.
    def test_full_toy_run_produces_all_keys_and_statuses(self):  # Full toy run test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks through the runner.
            raw = run_all(provider, tmp)  # Full toy run.
            # Require every documented check key to be present.
            for key in _CHECK_KEYS:  # Check every required aggregate key.
                # Assert the key exists in the returned raw object.
                self.assertIn(key, raw)  # Required aggregate key.
            # Require every per-audit status key.
            self.assertEqual(set(raw["audit_status"]), {"audit1", "audit2", "audit3", "audit3_exploratory"})  # Per-audit status keys.
            # Require every status to be one of the three frozen values.
            for status in raw["audit_status"].values():  # Check every aggregate status.
                # Assert the status spelling.
                self.assertIn(status, ("PASS", "FAIL", "INCONCLUSIVE"))  # Frozen status value.
            # Require the clean toy Audit 1, Audit 2, and required Audit 3 to pass.
            self.assertEqual(raw["audit_status"]["audit1"], "PASS")  # Toy Audit 1 should pass.
            self.assertEqual(raw["audit_status"]["audit2"], "PASS")  # Toy Audit 2 should pass.
            self.assertEqual(raw["audit_status"]["audit3"], "PASS")  # Required Audit 3 should pass.
            self.assertEqual(raw["audit_status"]["audit3_exploratory"], "PASS")  # Exploratory toy mirror should pass.
            # Require the exploratory mirror to be explicitly marked exploratory.
            self.assertIs(raw["audit3_model_b_exploratory"]["exploratory"], True)  # Exploratory label.
            # Require all ten supervised estimators in Audit 1a with secondary_vendor last.
            ids_1a = list(raw["audit_1a"]["estimators"])  # Ordered 1a estimator ids.
            self.assertEqual(len(ids_1a), 10)  # Ten supervised estimators.
            self.assertEqual(ids_1a[-1], "ieee_secondary_vendor_xgboost")  # Secondary vendor last.
            # Require the run log to list each check once in execution order.
            self.assertEqual([entry["key"] for entry in raw["run_log"]], list(_CHECK_KEYS))  # Ordered run log keys.
            # Require every run-log timestamp to be a parseable ISO timestamp.
            for entry in raw["run_log"]:  # Check every run-log entry.
                # Parse the start timestamp.
                self.assertIsNotNone(datetime.fromisoformat(entry["start"]))  # ISO start timestamp.
                # Parse the end timestamp.
                self.assertIsNotNone(datetime.fromisoformat(entry["end"]))  # ISO end timestamp.
            # Require the allowed raw JSON file to exist under the temporary root.
            self.assertTrue((Path(tmp) / "docs/trust-audit-raw.json").exists())  # Output file exists.

    # Verify A6 v2 Model B rows include the ten-seed summary and positives-per-account diagnostic only.
    def test_full_toy_run_reports_multiseed_and_positives_per_account(self):  # A6 v2 Model B diagnostic integration test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks through the runner.
            raw = run_all(provider, tmp)  # Full toy run.
            # Derive the frozen OOF scored rows from the Model B toy labels.
            folds = time_ordered_folds(len(provider.y_model_b))  # Frozen three expanding folds.
            # Collect the scored row indices across folds.
            scored_indices = np.concatenate([valid_index for _, valid_index in folds])  # OOF scored rows.
            # Compute the expected diagnostic on scored rows only.
            expected_accounts = positives_per_account(provider.model_b_accounts_values[scored_indices], provider.y_model_b[scored_indices])  # Expected diagnostic values.
            # Check both supervised Model B estimators.
            for estimator_id in ("model_b_logistic", "model_b_xgboost"):  # Cover both Model B estimators.
                # Read the reported Audit 1a row.
                row = raw["audit_1a"]["estimators"][estimator_id]  # Model B 1a row.
                # Require the frozen ten-seed sequence in order.
                self.assertEqual(row["seeds"], list(range(2026, 2036)))  # Seeds 2026-2035.
                # Require ten per-seed PR-AUC values.
                self.assertEqual(len(row["pr_aucs"]), 10)  # Ten PR-AUCs.
                # Require the median to match the reported PR-AUCs.
                self.assertAlmostEqual(row["median_pr_auc"], float(np.median(row["pr_aucs"])))  # Median check.
                # Require the fraction above limit to equal count divided by ten.
                self.assertAlmostEqual(row["fraction_above_limit"], row["above_limit"] / 10)  # Fraction check.
                # Require the rule outcome to follow the frozen interpretation rule.
                self.assertEqual(row["rule_outcome"], interpret_multiseed(row["fraction_above_limit"]))  # Rule outcome check.
                # Read the reported diagnostic block.
                diagnostic = row["positives_per_account"]  # Positives-per-account summary.
                # Check every integer statistic against the independently computed expected values.
                for key in ("rows", "positives", "distinct_accounts", "distinct_positive_accounts", "max_positives_per_positive_account", "min_positives_per_positive_account"):  # Integer fields.
                    # Require exact equality for this integer field.
                    self.assertEqual(diagnostic[key], expected_accounts[key], key)  # Diagnostic integer match.
                # Check mean and median statistics against independently computed expected values.
                for key in ("mean_positives_per_positive_account", "median_positives_per_positive_account"):  # Float fields.
                    # Require approximate equality for this float field.
                    self.assertAlmostEqual(diagnostic[key], expected_accounts[key], msg=key)  # Diagnostic float match.
            # Require the diagnostic not to change the seed-2026 row statuses.
            for estimator_id in ("model_b_logistic", "model_b_xgboost"):  # Cover both Model B rows.
                # Read the row again for status check.
                row = raw["audit_1a"]["estimators"][estimator_id]  # Model B 1a row.
                # Require the seed-2026 PR-AUC to equal the first reported per-seed value.
                self.assertAlmostEqual(row["pr_auc"], row["pr_aucs"][0])  # Seed-2026 row preserved.

    # Verify the exploratory Audit 3 Model B mirror uses the recorded Model B reference PR-AUC.
    def test_exploratory_audit3_uses_recorded_model_b_reference(self):  # A6 v2 reference fix test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks through the runner.
            raw = run_all(provider, tmp)  # Full toy run.
            # Require the exploratory operand to equal the recorded Model B reference.
            self.assertAlmostEqual(raw["audit3_model_b_exploratory"]["reference_pr_auc"], _RECORDED_MODEL_B_PR)  # A6 v2 recorded reference.

    # Verify run_all accepts the declared A6 v2 raw path and writes only that file.
    def test_run_all_accepts_v2_raw_path_and_leaves_v1_absent(self):  # A6 v2 output path test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks writing the v2 raw aggregate path.
            raw = run_all(provider, tmp, raw_rel_path="docs/trust-audit-v2-raw.json")  # A6 v2 raw path.
            # Require the v2 raw file to exist.
            v2_path = Path(tmp) / "docs/trust-audit-v2-raw.json"  # Expected v2 output.
            # Check the file exists.
            self.assertTrue(v2_path.exists())  # v2 raw written.
            # Require the v1 raw file to remain absent.
            self.assertFalse((Path(tmp) / "docs/trust-audit-raw.json").exists())  # v1 raw untouched.
            # Require the written v2 JSON to include the aggregate statuses.
            written = json.loads(v2_path.read_text(encoding="utf-8"))  # Parsed v2 raw JSON.
            # Compare statuses with the returned raw object.
            self.assertEqual(written["audit_status"], raw["audit_status"])  # v2 output matches result.

    # Verify the A6 v2 CLI flag records HEAD in the v2 raw JSON and passes the v2 path to run_all.
    def test_cli_v2_flag_records_head_in_v2_raw_and_passes_path(self):  # A6 v2 CLI output test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Prepare fake git subprocess results for status and HEAD.
            def fake_git(cmd, *args, **kwargs):  # Fake git subprocess boundary.
                # Report README-only porcelain status.
                if cmd == ["git", "status", "--porcelain"]:  # Status command branch.
                    # Return allowed README-only dirty status.
                    return mock.Mock(returncode=0, stdout=" M README.md\n", stderr="")  # Clean-enough status.
                # Report a fixed HEAD for rev-parse.
                if cmd == ["git", "rev-parse", "HEAD"]:  # HEAD command branch.
                    # Return a fixed fake commit hash.
                    return mock.Mock(returncode=0, stdout="abc123def456\n", stderr="")  # Fake HEAD.
                # Reject any unexpected command.
                raise AssertionError(f"unexpected command: {cmd}")  # Unexpected git call.

            # Track the raw path passed to run_all.
            called = {}  # Captured run_all keyword arguments.

            # Fake run_all that records the raw path argument.
            def fake_run_all(provider, repo_root, raw_rel_path="docs/trust-audit-raw.json"):  # Fake runner boundary.
                # Record the requested raw output path.
                called["raw_rel_path"] = raw_rel_path  # Capture v2 path.
                # Return a minimal aggregate object.
                return {"raw": True}  # Fake result.

            # Patch the repository root, git subprocess, provider factory, and run_all boundary.
            with mock.patch("src.audits.trust_audit_runner.REPO_ROOT", Path(tmp)), mock.patch("src.audits.trust_audit_runner.subprocess.run", side_effect=fake_git), mock.patch("src.audits.trust_audit_runner.RealProvider", side_effect=lambda root: ("provider", Path(root))), mock.patch("src.audits.trust_audit_runner.run_all", side_effect=fake_run_all):  # Guard boundaries only.
                # Invoke the CLI with the v2 flag and required confirmation.
                code = main(["--run", "--confirm-single-run", "--v2"])  # A6 v2 guarded run.
            # Require successful exit code.
            self.assertEqual(code, 0)  # Successful CLI exit.
            # Require run_all to receive the v2 raw path.
            self.assertEqual(called["raw_rel_path"], "docs/trust-audit-v2-raw.json")  # v2 raw path passed.
            # Require the v2 raw file to be recorded with the git HEAD.
            v2_path = Path(tmp) / "docs/trust-audit-v2-raw.json"  # Expected v2 raw path.
            # Check the v2 raw file exists.
            self.assertTrue(v2_path.exists())  # HEAD recorded in v2 raw.
            # Require the v1 raw file not to be created by the v2 invocation.
            self.assertFalse((Path(tmp) / "docs/trust-audit-raw.json").exists())  # v1 raw untouched.
            # Read the recorded HEAD from the v2 raw JSON.
            self.assertEqual(json.loads(v2_path.read_text(encoding="utf-8"))["git_head"], "abc123def456")  # HEAD recorded in v2 raw.

    # Verify a second run skips every recorded check and does not call the estimator builder again.
    def test_second_run_skips_everything(self):  # Resume skip-all test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks once.
            first = run_all(provider, tmp)  # First full toy run.
            # Capture the builder call count after the first run.
            calls_after_first = len(provider.builder_calls)  # Builder call count.
            # Capture the run-log length after the first run.
            log_after_first = len(first["run_log"])  # Run-log entry count.
            # Run again against the existing raw JSON.
            second = run_all(provider, tmp)  # Resume run with every key recorded.
            # Require no additional estimator builds.
            self.assertEqual(len(provider.builder_calls), calls_after_first)  # No recomputation.
            # Require no additional run-log entries.
            self.assertEqual(len(second["run_log"]), log_after_first)  # No skipped check logged.
            # Require the same aggregate statuses.
            self.assertEqual(second["audit_status"], first["audit_status"])  # Statuses unchanged.

    # Verify a KeyboardInterrupt during a check is not caught and a rerun fills only missing keys.
    def test_resume_after_keyboard_interrupt_keeps_earlier_results_and_fills_rest(self):  # Crash-resume test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Save the original estimator_paths method for restoration.
            original_estimator_paths = provider.estimator_paths  # Original provider method.
            # Track whether the interrupt has already fired.
            interrupted = {"fired": False}  # One-shot interrupt marker.
            # Replace estimator_paths with a one-shot KeyboardInterrupt raiser.
            def crashing_estimator_paths():  # Simulate a crash during Audit 1b.
                # Fire the interrupt only on the first call.
                if not interrupted["fired"]:  # First-call branch.
                    # Mark the interrupt as fired.
                    interrupted["fired"] = True  # Prevent a second interrupt.
                    # Raise KeyboardInterrupt so run_isolated must not catch it.
                    raise KeyboardInterrupt("simulated runner crash")  # Section 12.4 isolation boundary.
                # Return the original map on any later call.
                return original_estimator_paths()  # Normal estimator path map.
            # Install the crashing method on the provider.
            provider.estimator_paths = crashing_estimator_paths  # Inject simulated crash.
            # Require KeyboardInterrupt to escape run_all rather than become INCONCLUSIVE.
            with self.assertRaises(KeyboardInterrupt):  # Interrupt must propagate.
                # Start the run until Audit 1b raises KeyboardInterrupt.
                run_all(provider, tmp)  # Crashing run.
            # Read the partial raw JSON that was written after earlier checks completed.
            partial = _read_raw(tmp)  # Partial aggregate output.
            # Require earlier checks to be preserved.
            self.assertIn("hash_before", partial)  # Earliest check persisted.
            self.assertIn("audit2", partial)  # Second check persisted.
            # Require the interrupted check and later checks to be absent.
            self.assertNotIn("audit_1b", partial)  # Interrupted check not recorded.
            self.assertNotIn("audit_1c", partial)  # Later check not recorded.
            # Restore the original estimator_paths method.
            provider.estimator_paths = original_estimator_paths  # Restore normal provider.
            # Rerun to fill only the missing checks.
            resumed = run_all(provider, tmp)  # Resumed run.
            # Require every check key to be present after resume.
            for key in _CHECK_KEYS:  # Check every required aggregate key.
                # Assert the key now exists.
                self.assertIn(key, resumed)  # Filled aggregate key.
            # Require each check key to appear once in the run log.
            self.assertEqual([entry["key"] for entry in resumed["run_log"]], list(_CHECK_KEYS))  # No duplicate earlier work.

    # Verify a split count mismatch makes that check INCONCLUSIVE and prevents any fit.
    def test_count_mismatch_gives_inconclusive_with_no_fit(self):  # Section 12.1b count mismatch test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Corrupt the recorded Model A train row count by one.
            provider.counts["model_a_train"]["rows"] += 1  # Deliberate count mismatch.
            # Run all checks with the corrupted recorded count.
            raw = run_all(provider, tmp)  # Full run with mismatch.
            # Require the required Audit 3 Model A check to be INCONCLUSIVE.
            self.assertEqual(raw["audit3_model_a"]["status"], "INCONCLUSIVE")  # Mismatch cannot pass.
            # Require the reason to cite the row count mismatch.
            self.assertIn("row count mismatch", raw["audit3_model_a"]["reason"])  # Explicit count reason.
            # Require no Model A estimator builder call anywhere.
            model_a_calls = [call for call in provider.builder_calls if call[0] == "model_a"]  # Model A builder calls.
            self.assertEqual(model_a_calls, [])  # No fit on mismatch.
            # Require the Model A Audit 1a row to be INCONCLUSIVE too.
            self.assertEqual(raw["audit_1a"]["estimators"]["model_a_xgboost"]["status"], "INCONCLUSIVE")  # 1a mismatch.

    # Verify a Model B history_excluded mismatch makes Model B checks INCONCLUSIVE without fitting.
    def test_model_b_history_excluded_mismatch_gives_inconclusive_with_no_fit(self):  # Section 12.1b history guard test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Report a history_excluded value that differs from the recorded zero.
            provider.history_excluded = 1  # Deliberate history_excluded mismatch.
            # Run all checks with the mismatched history_excluded value.
            raw = run_all(provider, tmp)  # Full run with mismatch.
            # Require the exploratory Audit 3 Model B check to be INCONCLUSIVE.
            self.assertEqual(raw["audit3_model_b_exploratory"]["status"], "INCONCLUSIVE")  # Mismatch cannot pass.
            # Require the reason to cite history_excluded.
            self.assertIn("history_excluded", raw["audit3_model_b_exploratory"]["reason"])  # Explicit history reason.
            # Require no Model B estimator builder call anywhere.
            model_b_calls = [call for call in provider.builder_calls if call[0] == "model_b"]  # Model B builder calls.
            self.assertEqual(model_b_calls, [])  # No fit on mismatch.

    # Verify changing a toy hash target during the run makes hash_guard FAIL.
    def test_changed_estimator_file_between_before_and_after_fails_hash_guard(self):  # Section 6 hash preservation test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build a toy provider that mutates its hash target on the first builder call.
            provider = ToyProvider(tmp, mutate_hash=True)  # Provider with simulated frozen-file change.
            # Run all checks so hash_before is recorded before the mutation and hash_after after it.
            raw = run_all(provider, tmp)  # Full run with changed hash target.
            # Require the hash guard to report FAIL.
            self.assertEqual(raw["hash_guard"]["status"], "FAIL")  # Changed hash must fail.
            # Require the before and after hash maps to differ.
            self.assertNotEqual(raw["hash_before"], raw["hash_after"])  # Hashes differ.

    # Verify aggregate JSON limits and rejection of non-permitted output paths.
    def test_raw_json_has_no_long_lists_or_arrays_and_rejects_other_output_paths(self):  # Section 7 output shape test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Run all checks and receive the raw aggregate object.
            raw = run_all(provider, tmp)  # Full toy run.
            # Recursively require no ndarrays and no list longer than 1000.
            _assert_aggregate_only(self, raw)  # Aggregate-only shape check.
            # Require the reference summary to exclude row-level arrays.
            self.assertNotIn("event_sequence", raw["audit3_model_a"]["reference"])  # No row-level events.
            # Require the reference summary to exclude row-level labels.
            self.assertNotIn("label", raw["audit3_model_a"]["reference"])  # No row-level labels.
            # Create a separate temporary root for the invalid output path check.
            other_root = Path(tmp) / "other_root"  # Separate temporary root.
            # Create the separate root directory.
            other_root.mkdir()  # Ensure the second root exists.
            # Build a fresh toy provider under the separate root.
            other_provider = ToyProvider(other_root)  # Provider for invalid output test.
            # Require any non-permitted raw JSON path to raise.
            with self.assertRaises(ValueError):  # Invalid output path must be rejected.
                # Attempt to write a non-permitted output path.
                run_all(other_provider, other_root, raw_rel_path="docs/other.json")  # Forbidden output path.
            # Require the forbidden output file to be absent.
            self.assertFalse((other_root / "docs/other.json").exists())  # No forbidden output created.

    # Verify only the allowlisted reference npz path is ever passed to np.load.
    def test_only_allowed_npz_is_passed_to_np_load(self):  # Section 5 npz allowlist test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider, which also writes a decoy test-score npz.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Collect any .npz paths seen by numpy.load.
            seen_npz = []  # Observed npz load paths.
            # Save the real numpy.load function.
            real_load = np.load  # Original numpy.load.
            # Wrap numpy.load to record .npz paths before delegating.
            def recording_load(file, *args, **kwargs):  # Recording np.load wrapper.
                # Convert the input path to slash-normalized text.
                path_text = Path(file).as_posix()  # Normalized load path.
                # Record only .npz loads.
                if path_text.endswith(".npz"):  # Npz suffix check.
                    # Append the observed npz path.
                    seen_npz.append(path_text)  # Record one npz load.
                # Delegate to the real numpy.load unchanged.
                return real_load(file, *args, **kwargs)  # Unchanged load behavior.
            # Patch numpy.load for the duration of one toy run.
            with mock.patch("numpy.load", side_effect=recording_load):  # Intercept npz loads.
                # Run all checks under the patched loader.
                run_all(provider, tmp)  # Full toy run under patch.
            # Require at least one npz load to have been observed.
            self.assertTrue(seen_npz)  # Reference archive was read.
            # Require every observed npz path to be the single allowlisted path.
            for path_text in seen_npz:  # Check every observed npz path.
                # Assert the path ends with the allowed relative path.
                self.assertTrue(path_text.endswith(_ALLOWED_NPZ))  # Only allowlisted npz.
                # Assert no decoy test-score path was loaded.
                self.assertNotIn("test_scores", path_text)  # No test-score archive.

    # Verify --run without confirmation is refused and confirmed --run refuses a dirty tree.
    def test_cli_run_requires_confirm_and_refuses_dirty_tree(self):  # CLI run guard test.
        # Require --run alone to be rejected.
        with self.assertRaises(ValueError):  # Missing confirmation must raise.
            # Call the CLI with --run but no confirmation flag.
            main(["--run"])  # Missing --confirm-single-run.
        # Build a mocked dirty porcelain result containing a non-README path.
        dirty = mock.Mock(returncode=0, stdout="?? src/new_file.py\n", stderr="")  # Dirty git status result.
        # Use a temporary root and mock git plus the real provider boundary.
        with tempfile.TemporaryDirectory() as tmp, mock.patch("src.audits.trust_audit_runner.REPO_ROOT", Path(tmp)), mock.patch("subprocess.run", return_value=dirty), mock.patch("src.audits.trust_audit_runner.RealProvider", side_effect=AssertionError("must not build provider")):  # Guard boundary.
            # Require confirmed --run to refuse the dirty tree before provider work.
            with self.assertRaises(RuntimeError):  # Dirty tree must raise.
                # Call the CLI with both required run flags on a dirty tree.
                main(["--run", "--confirm-single-run"])  # Confirmed dirty run attempt.

    # Verify --dry-run builds a toy provider in a temporary root and prints a summary.
    def test_cli_dry_run_prints_summary(self):  # CLI dry-run test.
        # Capture stdout in an in-memory stream.
        buffer = io.StringIO()  # Output capture stream.
        # Redirect stdout while invoking the dry-run command.
        with contextlib.redirect_stdout(buffer):  # Capture printed summary.
            # Invoke the CLI dry-run mode.
            code = main(["--dry-run"])  # Toy dry-run invocation.
        # Require a successful exit code.
        self.assertEqual(code, 0)  # Dry-run returns zero.
        # Read the captured summary text.
        text = buffer.getvalue()  # Captured stdout.
        # Require the summary to mention the audit statuses.
        self.assertIn("audit1", text)  # Audit 1 status printed.
        # Require the summary to mention Audit 3.
        self.assertIn("audit3", text)  # Audit 3 status printed.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run this test module.
