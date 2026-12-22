# Purpose: Specify the A3c-2 toy contracts for RealProvider, runner preflight output, and guarded --run, plus A6 v2 Model B reference and account diagnostic coverage.
# Inputs: Temporary toy Model A/Model B fixtures reused from A3a toy builders, toy JSON configs, toy npz arrays, and mocked loader/factory/subprocess calls only; no real data, models/, artifacts/, or real audit run.
# Outputs: Unittest pass/fail outcomes for provider loading, IEEE call guards and cache release, factory wiring, preflight whitelist/count handling, and CLI run guards.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_provider -v
# Used by: A3c-2 red/green verification and the later single real run; this test never opens real data or runs --preflight/--run on real inputs.

# Use contextlib to capture CLI stdout.
import contextlib  # Standard-library output redirection helper.
# Use gc to check released IEEE cache objects after collection.
import gc  # Standard-library garbage collector.
# Use io to provide an in-memory stdout stream.
import io  # Standard-library in-memory text stream.
# Use json to write toy configs, read raw JSON, and parse preflight stdout.
import json  # Standard-library JSON encoder/decoder.
# Use shutil to move A3a toy fixtures into the frozen repository-relative paths.
import shutil  # Standard-library filesystem move helper.
# Use subprocess only to build fake CompletedProcess values in tests.
import subprocess  # Standard-library subprocess result type.
# Use sys to build toy existing-test commands when needed.
import sys  # Standard-library interpreter path lookup.
# Use tempfile to keep every toy file under TemporaryDirectory.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match repository test style.
import unittest  # Standard-library test framework.
# Use weakref to verify the previous IEEE configuration cache is released.
import weakref  # Standard-library weak-reference helper.
# Use Path for temporary repository paths and assertions.
from pathlib import Path  # Standard-library path wrapper.
# Use mock to replace loaders, factories, and git subprocess calls.
from unittest import mock  # Standard-library patching helper.
# Use numpy for toy labels, arrays, and npz writing.
import numpy as np  # Standard repository numeric dependency.
# Use pandas for toy IEEE and feature frames.
import pandas as pd  # Standard repository dataframe dependency.
# Import the provider module under test.
import src.audits.trust_audit_provider as provider_module  # Provider module under test.
# Import the runner module to test preflight and guarded run behavior.
import src.audits.trust_audit_runner as runner_module  # Runner module under test.
# Import A3a toy builders so the provider tests reuse the established toy fixtures.
from tests.test_trust_audit_loaders import _make_model_a, _make_model_b  # Reuse A3a toy builders.

# Freeze the single allowed reference npz relative path.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Section 5 allowed path.
# Freeze the toy feature names produced by the four-layer A3a fixture.
_TOY_FEATURES = ["toy_m1", "toy_m2", "toy_m3", "toy_m4"]  # Four clean toy feature names.
# Freeze the three IEEE configuration names.
_IEEE_CONFIGS = ("primary", "sensitivity_c", "secondary_vendor")  # Frozen IEEE configurations.
# Freeze the 15 estimator id to relative joblib path mapping expected from RealProvider.
_EXPECTED_ESTIMATOR_PATHS = {  # Estimator id to frozen final estimator relative path.
    "model_a_logistic": "models/model_a/final_logistic.joblib",  # Model A logistic.
    "model_a_xgboost": "models/model_a/final_xgboost.joblib",  # Model A XGBoost.
    "model_a_isolation_forest": "models/model_a/if_final.joblib",  # Model A isolation forest.
    "model_b_logistic": "models/model_b/final_logistic.joblib",  # Model B logistic.
    "model_b_xgboost": "models/model_b/final_xgboost.joblib",  # Model B XGBoost.
    "model_b_isolation_forest": "models/model_b/if_final.joblib",  # Model B isolation forest.
    "ieee_primary_logistic": "models/ieee_cis/primary/frozen_logistic.joblib",  # IEEE primary logistic.
    "ieee_primary_xgboost": "models/ieee_cis/primary/frozen_xgboost.joblib",  # IEEE primary XGBoost.
    "ieee_primary_isolation_forest": "models/ieee_cis/primary/frozen_isolation_forest.joblib",  # IEEE primary IF.
    "ieee_sensitivity_c_logistic": "models/ieee_cis/sensitivity_c/frozen_logistic.joblib",  # IEEE sensitivity logistic.
    "ieee_sensitivity_c_xgboost": "models/ieee_cis/sensitivity_c/frozen_xgboost.joblib",  # IEEE sensitivity XGBoost.
    "ieee_sensitivity_c_isolation_forest": "models/ieee_cis/sensitivity_c/frozen_isolation_forest.joblib",  # IEEE sensitivity IF.
    "ieee_secondary_vendor_logistic": "models/ieee_cis/secondary_vendor/frozen_logistic.joblib",  # IEEE vendor logistic.
    "ieee_secondary_vendor_xgboost": "models/ieee_cis/secondary_vendor/frozen_xgboost.joblib",  # IEEE vendor XGBoost.
    "ieee_secondary_vendor_isolation_forest": "models/ieee_cis/secondary_vendor/frozen_isolation_forest.joblib",  # IEEE vendor IF.
}  # Finish frozen estimator path table.


# Write a UTF-8 JSON object, creating parent directories first.
def _write_json(path, payload):  # Write one toy JSON file.
    # Ensure the target parent directory exists.
    path.parent.mkdir(parents=True, exist_ok=True)  # Create parent directories.
    # Encode the toy payload as UTF-8 text.
    path.write_text(json.dumps(payload), encoding="utf-8")  # Write toy JSON.


# Move one A3a toy fixture into the repository-relative data location RealProvider uses.
def _place_ab_fixture(root, make_fixture, feature_rel, raw_rel):  # Move toy feature/raw files into place.
    # Build the A3a fixture under the temporary root.
    feature_dir, raw_path = make_fixture(root)  # Create toy layers and raw CSV.
    # Resolve the final feature directory under the temporary root.
    target_feature = root / feature_rel  # Repository-relative feature directory.
    # Create parent directories for the feature target.
    target_feature.parent.mkdir(parents=True, exist_ok=True)  # Ensure data/features exists.
    # Move the toy feature directory into the frozen relative location.
    shutil.move(str(feature_dir), str(target_feature))  # Relocate toy feature files.
    # Resolve the final raw path under the temporary root.
    target_raw = root / raw_rel  # Repository-relative raw CSV path.
    # Create parent directories for the raw target.
    target_raw.parent.mkdir(parents=True, exist_ok=True)  # Ensure data/raw or synthetic_ato exists.
    # Move the toy raw CSV into the frozen relative location.
    shutil.move(str(raw_path), str(target_raw))  # Relocate toy raw file.
    # Return the relocated paths for assertions if needed.
    return target_feature, target_raw  # Return relocated toy inputs.


# Build a temporary toy repository with Model A/B fixtures, configs, placeholder estimators, and reference npz.
def _build_toy_repo(root):  # Create all toy inputs under TemporaryDirectory.
    # Convert the root to a Path.
    root = Path(root)  # Temporary repository root.
    # Place the Model A fixture at the frozen relative paths.
    _place_ab_fixture(root, _make_model_a, "data/features/model_a", "data/raw/PS_20174392719_1491204439457_log.csv")  # Model A toy inputs.
    # Place the Model B fixture at the frozen relative paths.
    _place_ab_fixture(root, _make_model_b, "data/features/model_b", "data/synthetic_ato/synthetic_ato_transactions.csv")  # Model B toy inputs.
    # Add deterministic nameOrig account ids to the toy Model B raw CSV for diagnostics.
    model_b_raw = root / "data/synthetic_ato/synthetic_ato_transactions.csv"  # Relocated toy Model B raw CSV.
    # Read the toy raw rows without touching any real data.
    model_b_frame = pd.read_csv(model_b_raw)  # Toy raw table.
    # Assign cycling toy account ids in row order.
    model_b_frame["nameOrig"] = [f"acct_{index % 3}" for index in range(len(model_b_frame))]  # Toy account ids.
    # Write the extended toy raw table back for provider tests.
    model_b_frame.to_csv(model_b_raw, index=False)  # Save extended toy raw CSV.
    # Write Model A dev_selection with toy features and selected params.
    _write_json(root / "models/model_a/dev_selection.json", {"features": list(_TOY_FEATURES), "logistic": {"params": {"C": 0.01}}, "xgboost": {"params": {"n_estimators": 5, "max_depth": 2}}})  # Model A frozen config.
    # Write Model B dev_selection with toy features and selected params.
    _write_json(root / "models/model_b/dev_selection.json", {"features": list(_TOY_FEATURES), "logistic": {"params": {"C": 0.1}}, "xgboost": {"params": {"n_estimators": 6, "max_depth": 3}}})  # Model B frozen config.
    # Write Model A isolation-forest feature and selected-param config.
    _write_json(root / "models/model_a/if_dev_selection.json", {"features": list(_TOY_FEATURES), "selected_params": {"n_estimators": 5}})  # Model A IF frozen config.
    # Write Model B isolation-forest feature and selected-param config.
    _write_json(root / "models/model_b/if_dev_selection.json", {"features": list(_TOY_FEATURES), "selected_params": {"n_estimators": 6}})  # Model B IF frozen config.
    # Write every IEEE frozen config JSON and placeholder joblib file.
    for config in _IEEE_CONFIGS:  # Cover every frozen IEEE configuration.
        # Create one frozen record per estimator.
        for estimator in ("logistic", "xgboost", "isolation_forest"):  # Cover all three frozen estimators.
            # Write the frozen JSON with selected params and toy features.
            _write_json(root / f"models/ieee_cis/{config}/frozen_{estimator}.json", {"features": list(_TOY_FEATURES), "selected_params": {"C": 0.01, "n_estimators": 7}})  # IEEE frozen config.
        # Write one per-configuration final metrics JSON for drift/preflight key checks.
        _write_json(root / f"models/ieee_cis/{config}/final_metrics.json", {"metrics": {}, "test_rows": 10, "test_positives": 1})  # IEEE recorded final metrics.
    # Write combined IEEE development results JSON for preflight key checks.
    _write_json(root / "models/ieee_cis/dev_results.json", {"configs": {}})  # IEEE recorded validation record.
    # Write Model A final results JSON for drift/preflight key checks.
    _write_json(root / "models/model_a/final_results.json", {"estimators": {}, "features": list(_TOY_FEATURES)})  # Model A recorded final results.
    # Write Model B final results JSON for drift/preflight key checks.
    _write_json(root / "models/model_b/final_results.json", {"estimators": {}})  # Model B recorded final results.
    # Write Model A IF final results JSON for drift/preflight key checks.
    _write_json(root / "models/model_a/if_final_results.json", {"validation_metrics": {}, "test_metrics": {}, "threshold": 0.5, "threshold_rule": "toy"})  # Model A IF recorded results.
    # Write Model B IF final results JSON for drift/preflight key checks.
    _write_json(root / "models/model_b/if_final_results.json", {"validation_metrics": {}, "test_metrics": {}, "threshold": 0.5, "threshold_rule": "toy"})  # Model B IF recorded results.
    # Write placeholder estimator bytes so existence checks are true without loading joblib.
    for rel_path in _EXPECTED_ESTIMATOR_PATHS.values():  # Cover all 15 frozen estimator paths.
        # Resolve the placeholder path under the temporary root.
        target = root / rel_path  # Toy estimator placeholder path.
        # Create the estimator directory.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists.
        # Write placeholder bytes that must never be joblib.loaded.
        target.write_bytes(b"toy-estimator-placeholder")  # Placeholder bytes.
    # Write the allowlisted validation-only reference archive matching the Model A toy validation split.
    npz_path = root / _ALLOWED_NPZ  # Allowed toy reference path.
    # Ensure the artifacts directory exists.
    npz_path.parent.mkdir(parents=True, exist_ok=True)  # Create artifacts/policy_study.
    # Save toy reference arrays with the four required array names.
    np.savez(npz_path, event_sequence=np.array([3, 4], dtype=int), step=np.array([501, 620], dtype=int), label=np.array([0, 1], dtype=int), score=np.array([0.2, 0.8], dtype=float))  # Toy reference archive.
    # Return the temporary root for caller convenience.
    return root  # Prepared toy root.


# Build a toy IEEE frame from the four toy features for mocked loader calls.
def _toy_ieee_frame():  # Return a toy train/validation IEEE frame.
    # Build six train rows and four validation rows in one frame.
    return pd.DataFrame({  # Toy IEEE frame matching frozen feature columns.
        "event_sequence": np.arange(10, dtype=int),  # Unique toy event keys.
        "step": np.arange(10, dtype=int),  # Toy ordering step.
        "window": ["train"] * 6 + ["validation"] * 4,  # Frozen window labels.
        "label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],  # Balanced toy labels.
        "toy_m1": np.linspace(0.0, 1.0, 10),  # Toy feature one.
        "toy_m2": np.linspace(1.0, 2.0, 10),  # Toy feature two.
        "toy_m3": np.linspace(2.0, 3.0, 10),  # Toy feature three.
        "toy_m4": np.linspace(3.0, 4.0, 10),  # Toy feature four.
    })  # Finish toy IEEE frame.


# Patch Model A/B loaders so toy fixtures ignore the frozen real row-count expectations while recording them.
def _toy_model_a_loader(calls):  # Return a toy-compatible Model A loader wrapper.
    # Capture the real loader before patching.
    real_loader = provider_module.load_model_a_train_validation  # Original Model A audit loader.
    # Define the wrapper accepting the provider's keyword expected_rows.
    def fake_loader(feature_dir, raw_path, expected_rows=None):  # Toy Model A loader wrapper.
        # Record the expected_rows value requested by RealProvider.
        calls.append(expected_rows)  # Capture frozen count request.
        # Call the real loader without enforcing the full real-data row count.
        return real_loader(feature_dir, raw_path, expected_rows=None)  # Return toy frame from real loader.
    # Return the wrapper for mock.patch.object.
    return fake_loader  # Model A toy loader callable.


# Patch the Model B loader similarly while recording the frozen expected_rows.
def _toy_model_b_loader(calls):  # Return a toy-compatible Model B loader wrapper.
    # Capture the real loader before patching.
    real_loader = provider_module.load_model_b_train  # Original Model B audit loader.
    # Define the wrapper accepting the provider's keyword expected_rows.
    def fake_loader(feature_dir, raw_path, expected_rows=None):  # Toy Model B loader wrapper.
        # Record the expected_rows value requested by RealProvider.
        calls.append(expected_rows)  # Capture frozen count request.
        # Call the real loader without enforcing the full real-data row count.
        return real_loader(feature_dir, raw_path, expected_rows=None)  # Return toy frame from real loader.
    # Return the wrapper for mock.patch.object.
    return fake_loader  # Model B toy loader callable.


# Parse all dictionary keys recursively for whitelist assertions.
def _all_keys(value):  # Return every dictionary key found recursively.
    # Prepare the key list.
    keys = []  # Accumulated keys.
    # Recurse into dictionary values.
    if isinstance(value, dict):  # Dictionary branch.
        # Walk every key/value pair.
        for key, item in value.items():  # Cover every entry.
            # Record this key.
            keys.append(key)  # Append current key.
            # Extend with nested keys.
            keys.extend(_all_keys(item))  # Recursive collection.
    # Recurse into list/tuple contents.
    elif isinstance(value, (list, tuple)):  # Sequence branch.
        # Walk every item.
        for item in value:  # Cover sequence entries.
            # Extend with nested keys.
            keys.extend(_all_keys(item))  # Recursive collection.
    # Return collected keys.
    return keys  # All dictionary keys.


# Hold the RealProvider toy contract tests.
class RealProviderTests(unittest.TestCase):  # Provider toy tests.
    # Verify Model A split loads with frozen expected_rows, frozen features, windows, and process cache.
    def test_model_a_split_streams_toy_fixture_and_caches(self):  # Model A provider test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Track expected_rows calls to the loader.
            calls = []  # Captured expected_rows values.
            # Patch only the loader while preserving the real toy loading behavior.
            with mock.patch.object(provider_module, "load_model_a_train_validation", side_effect=_toy_model_a_loader(calls)):  # Toy loader boundary.
                # Build the provider under test.
                provider = provider_module.RealProvider(root)  # Provider instance.
                # Load the first split.
                first = provider.model_a_split()  # First Model A split call.
                # Load again to verify caching.
                second = provider.model_a_split()  # Cached Model A split call.
            # Require the loader to be called once with the frozen row count.
            self.assertEqual(calls, [2731934])  # Section 12.1 frozen row count.
            # Require both calls to return the same cached tuple.
            self.assertIs(first, second)  # Process-level split cache.
            # Unpack the six split items.
            X_train, y_train, X_val, y_val, val_events, windows = first  # Model A split items.
            # Require frozen feature columns in order.
            self.assertEqual(list(X_train.columns), _TOY_FEATURES)  # Train feature order.
            # Require validation features too.
            self.assertEqual(list(X_val.columns), _TOY_FEATURES)  # Validation feature order.
            # Require toy train labels from the A3a fixture.
            self.assertEqual(y_train.tolist(), [0, 1])  # Train labels.
            # Require toy validation labels from the A3a fixture.
            self.assertEqual(y_val.tolist(), [0, 1])  # Validation labels.
            # Require toy validation event sequence.
            self.assertEqual(val_events.tolist(), [3, 4])  # Validation events.
            # Require window labels to be split into train and validation lists only.
            self.assertEqual(windows, {"train": ["train", "train"], "validation": ["validation", "validation"]})  # Window labels.
            # Require float32 feature matrices from feature_matrix.
            self.assertEqual(str(X_train.to_numpy().dtype), "float32")  # Feature dtype.
            # Require no test rows in the loaded frame.
            self.assertNotIn("test", _all_keys(windows) + list(windows.keys()))  # No test label.

    # Verify Model B train loads with frozen expected_rows, history count, windows, and cache.
    def test_model_b_train_streams_toy_fixture_and_caches(self):  # Model B provider test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Track expected_rows calls to the loader.
            calls = []  # Captured expected_rows values.
            # Patch the Model B loader with a toy wrapper.
            with mock.patch.object(provider_module, "load_model_b_train", side_effect=_toy_model_b_loader(calls)):  # Toy loader boundary.
                # Build the provider under test.
                provider = provider_module.RealProvider(root)  # Provider instance.
                # Load the first Model B train split.
                first = provider.model_b_train()  # First Model B split call.
                # Load again to verify caching.
                second = provider.model_b_train()  # Cached Model B split call.
                # Require recorded history_excluded constant.
                self.assertEqual(provider.recorded_history_excluded(), 319680)  # Frozen history count.
            # Require the loader to be called once with the frozen row count.
            self.assertEqual(calls, [146690])  # Section 12.1 frozen row count.
            # Require cached tuple identity.
            self.assertIs(first, second)  # Process-level split cache.
            # Unpack the four Model B items.
            X, y, windows, history_excluded = first  # Model B split items.
            # Require frozen feature columns in order.
            self.assertEqual(list(X.columns), _TOY_FEATURES)  # Model B feature order.
            # Require toy train labels.
            self.assertEqual(y.tolist(), [1, 0, 1])  # Model B labels.
            # Require all window labels to be train only.
            self.assertEqual(windows, ["train", "train", "train"])  # Model B windows.
            # Require forwarded history count from the toy frame attrs.
            self.assertEqual(history_excluded, 2)  # Toy history rows excluded.
            # Require float32 features.
            self.assertEqual(str(X.to_numpy().dtype), "float32")  # Feature dtype.

    # Verify model_b_accounts returns only Model B train-window account ids aligned by event order.
    def test_model_b_accounts_returns_train_rows_only(self):  # A6 v2 account diagnostic provider test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Build the provider under test without loading any real files.
            provider = provider_module.RealProvider(root)  # Provider instance.
            # Read the toy Model B train account ids.
            accounts = provider.model_b_accounts()  # Accounts for train rows only.
            # Require train events 2, 3, 4 accounts in event order and no history/test accounts.
            self.assertEqual(accounts.tolist(), ["acct_2", "acct_0", "acct_1"])  # Train-only account list.
            # Read again to verify cache behavior returns the same account ids.
            self.assertEqual(provider.model_b_accounts().tolist(), accounts.tolist())  # Cached account list.

    # Verify IEEE split uses the frozen loader arguments and caches only the latest configuration.
    def test_ieee_split_uses_required_kwargs_and_frees_previous_config(self):  # IEEE provider and cache test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Track mocked IEEE loader calls.
            calls = []  # Captured loader arguments.
            # Define a toy IEEE loader returning a fresh frame per call.
            def fake_loader(config_name, windows=("train", "validation"), allow_test=False):  # Toy IEEE loader.
                # Record the configuration and keyword arguments.
                calls.append((config_name, tuple(windows), allow_test))  # Capture frozen call shape.
                # Return a fresh toy frame to make cache release observable.
                frame = _toy_ieee_frame()  # Fresh toy frame.
                # Return the full loader tuple shape.
                return frame, list(_TOY_FEATURES), None  # Frame, features, manifest placeholder.
            # Patch the provider module IEEE loader.
            with mock.patch.object(provider_module, "load_ieee_cis_frame", side_effect=fake_loader):  # Loader boundary.
                # Build the provider under test.
                provider = provider_module.RealProvider(root)  # Provider instance.
                # Request the primary IEEE split.
                first = provider.ieee_split("primary")  # First configuration split.
                # Repeat the same configuration to verify cache hit.
                same = provider.ieee_split("primary")  # Same configuration split.
                # Require same-config cache hit identity before releasing test references.
                self.assertIs(same, first)  # Same object returned twice.
                # Keep a weak reference to the first train matrix.
                first_ref = weakref.ref(first[0])  # Weak reference to primary train frame.
                # Drop the caller's first split references before switching configurations.
                del first, same  # Allow primary split to be collected.
                # Request a second configuration to force eviction of the previous cache.
                second = provider.ieee_split("sensitivity_c")  # Second configuration split.
                # Run collection to make release deterministic.
                gc.collect()  # Collect released previous cache.
            # Require exact loader keyword arguments for both configurations.
            self.assertEqual(calls, [("primary", ("train", "validation"), False), ("sensitivity_c", ("train", "validation"), False)])  # Frozen loader call shape.
            # Require previous configuration matrix to be released.
            self.assertIsNone(first_ref())  # Previous cache freed.
            # Unpack the second split to check train/validation shapes.
            X_train, y_train, X_val, y_val, val_events, windows = second  # IEEE split items.
            # Require frozen feature order.
            self.assertEqual(list(X_train.columns), _TOY_FEATURES)  # IEEE features.
            # Require six toy train rows.
            self.assertEqual(len(y_train), 6)  # IEEE train rows.
            # Require four toy validation rows.
            self.assertEqual(len(y_val), 4)  # IEEE validation rows.
            # Require validation events from toy frame.
            self.assertEqual(val_events.tolist(), [6, 7, 8, 9])  # IEEE validation events.
            # Require no test window labels.
            self.assertEqual(set(windows), {"train", "validation"})  # IEEE window keys.

    # Verify build_estimator routes frozen params and labels to Model A/B and IEEE factories.
    def test_build_estimator_uses_frozen_params_and_factories(self):  # Factory routing test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Prepare captured factory calls.
            calls = []  # Factory call records.
            # Build one sentinel-returning factory for each route.
            def fake_logistic(params, y_train):  # Fake Model A/B logistic factory.
                # Record the parameters and labels.
                calls.append(("logistic", dict(params), np.asarray(y_train).tolist()))  # Capture call.
                # Return a sentinel model object.
                return "logistic-model"  # Sentinel return.
            def fake_xgboost(params, y_train):  # Fake Model A/B XGBoost factory.
                # Record the parameters and labels.
                calls.append(("xgboost", dict(params), np.asarray(y_train).tolist()))  # Capture call.
                # Return a sentinel model object.
                return "xgboost-model"  # Sentinel return.
            def fake_ieee_logistic(params, y_train):  # Fake IEEE logistic factory.
                # Record the parameters and labels.
                calls.append(("ieee_logistic", dict(params), np.asarray(y_train).tolist()))  # Capture call.
                # Return a sentinel model object.
                return "ieee-logistic-model"  # Sentinel return.
            def fake_ieee_xgboost(params, y_train):  # Fake IEEE XGBoost factory.
                # Record the parameters and labels.
                calls.append(("ieee_xgboost", dict(params), np.asarray(y_train).tolist()))  # Capture call.
                # Return a sentinel model object.
                return "ieee-xgboost-model"  # Sentinel return.
            # Patch all four provider factory references.
            with mock.patch.object(provider_module, "logistic_factory", side_effect=fake_logistic), mock.patch.object(provider_module, "xgboost_factory", side_effect=fake_xgboost), mock.patch.object(provider_module, "ieee_logistic_factory", side_effect=fake_ieee_logistic), mock.patch.object(provider_module, "ieee_xgboost_factory", side_effect=fake_ieee_xgboost):  # Factory boundary.
                # Build the provider under test.
                provider = provider_module.RealProvider(root)  # Provider instance.
                # Build Model A logistic with toy labels.
                a_log = provider.build_estimator("model_a", None, "logistic")(np.array([0, 1], dtype=int))  # Callable build.
                # Build Model A XGBoost with toy labels.
                a_xgb = provider.build_estimator("model_a", None, "xgboost")(np.array([1, 0], dtype=int))  # Callable build.
                # Build Model B logistic with toy labels.
                b_log = provider.build_estimator("model_b", None, "logistic")(np.array([1, 1], dtype=int))  # Callable build.
                # Build Model B XGBoost with toy labels.
                b_xgb = provider.build_estimator("model_b", None, "xgboost")(np.array([0, 0], dtype=int))  # Callable build.
                # Build IEEE primary logistic with toy labels.
                i_log = provider.build_estimator("ieee", "primary", "logistic")(np.array([0, 1], dtype=int))  # Callable build.
                # Build IEEE primary XGBoost with toy labels.
                i_xgb = provider.build_estimator("ieee", "primary", "xgboost")(np.array([1, 0], dtype=int))  # Callable build.
            # Require sentinel outputs from all routes.
            self.assertEqual((a_log, a_xgb, b_log, b_xgb, i_log, i_xgb), ("logistic-model", "xgboost-model", "logistic-model", "xgboost-model", "ieee-logistic-model", "ieee-xgboost-model"))  # Route outcomes.
            # Require Model A logistic frozen params and labels.
            self.assertEqual(calls[0], ("logistic", {"C": 0.01}, [0, 1]))  # Model A logistic call.
            # Require Model A XGBoost frozen params and labels.
            self.assertEqual(calls[1], ("xgboost", {"n_estimators": 5, "max_depth": 2}, [1, 0]))  # Model A XGBoost call.
            # Require Model B logistic frozen params and labels.
            self.assertEqual(calls[2], ("logistic", {"C": 0.1}, [1, 1]))  # Model B logistic call.
            # Require Model B XGBoost frozen params and labels.
            self.assertEqual(calls[3], ("xgboost", {"n_estimators": 6, "max_depth": 3}, [0, 0]))  # Model B XGBoost call.
            # Require IEEE logistic selected_params and labels.
            self.assertEqual(calls[4], ("ieee_logistic", {"C": 0.01, "n_estimators": 7}, [0, 1]))  # IEEE logistic call.
            # Require IEEE XGBoost selected_params and labels.
            self.assertEqual(calls[5], ("ieee_xgboost", {"C": 0.01, "n_estimators": 7}, [1, 0]))  # IEEE XGBoost call.

    # Verify feature lists, estimator paths, recorded constants, and hash paths match frozen A3c-2 values.
    def test_frozen_lists_paths_and_recorded_constants(self):  # Provider metadata test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Build the provider under test.
            provider = provider_module.RealProvider(root)  # Provider instance.
            # Require all 15 feature lists with toy features.
            lists = provider.feature_lists()  # Feature-list map.
            # Require all frozen estimator ids.
            self.assertEqual(set(lists), set(_EXPECTED_ESTIMATOR_PATHS))  # Feature-list ids.
            # Require every list to equal the toy frozen features.
            for estimator_id in lists:  # Cover every estimator id.
                # Compare feature order.
                self.assertEqual(lists[estimator_id], _TOY_FEATURES, estimator_id)  # Toy feature list.
            # Require estimator paths to match the expected relative mapping.
            self.assertEqual(provider.estimator_paths(), _EXPECTED_ESTIMATOR_PATHS)  # Frozen estimator paths.
            # Require recorded split counts to match frozen constants.
            self.assertEqual(provider.recorded_counts(), {  # Frozen split counts.
                "model_a_train": {"rows": 2645779, "positives": 5561},  # Model A train.
                "model_a_validation": {"rows": 86155, "positives": 1286},  # Model A validation.
                "model_b_train": {"rows": 146690, "positives": 609},  # Model B train.
                "model_b_oof": {"rows": 110016, "positives": 458},  # Model B OOF.
                "ieee_primary_train": {"rows": 438125, "positives": 15364},  # IEEE primary train.
                "ieee_primary_validation": {"rows": 75560, "positives": 2617},  # IEEE primary validation.
                "ieee_sensitivity_c_train": {"rows": 438125, "positives": 15364},  # IEEE sensitivity train.
                "ieee_sensitivity_c_validation": {"rows": 75560, "positives": 2617},  # IEEE sensitivity validation.
                "ieee_secondary_vendor_train": {"rows": 438125, "positives": 15364},  # IEEE vendor train.
                "ieee_secondary_vendor_validation": {"rows": 75560, "positives": 2617},  # IEEE vendor validation.
            })  # Finish count assertion.
            # Require recorded history count constant.
            self.assertEqual(provider.recorded_history_excluded(), 319680)  # Model B history excluded.
            # Require recorded reference path.
            self.assertEqual(provider.reference_npz(), _ALLOWED_NPZ)  # Reference npz path.
            # Require recorded references include the Model A cross-check value.
            self.assertEqual(provider.recorded_references()["model_a_pr_auc"], 0.5433)  # Recorded PR-AUC.
            # Require recorded references include the Model B exploratory reference value.
            self.assertEqual(provider.recorded_references()["model_b_pr_auc"], 0.16230866641023795)  # A6 v2 recorded reference.
            # Require recorded fraud rates to be aggregate-only floats.
            rates = provider.recorded_fraud_rates()  # Recorded fraud rates.
            # Require expected keys and numeric values.
            self.assertAlmostEqual(rates["model_a_validation"], 1286 / 86155)  # Model A validation rate.
            # Require Model B OOF rate.
            self.assertAlmostEqual(rates["model_b_oof"], 458 / 110016)  # Model B OOF rate.
            # Require IEEE validation rate.
            self.assertAlmostEqual(rates["ieee_validation"], 2617 / 75560)  # IEEE validation rate.
            # Require hash paths to cover every estimator path.
            hash_paths = provider.hash_paths()  # Hash path map.
            # Check all estimator paths are present as values.
            hash_values = set(hash_paths.values())  # Hashed relative paths.
            # Require every estimator file hashed.
            for rel_path in _EXPECTED_ESTIMATOR_PATHS.values():  # Cover 15 estimators.
                # Assert estimator path is hashed.
                self.assertIn(rel_path, hash_values)  # Estimator path hashed.
            # Require no test-score npz is hashed.
            self.assertFalse(any("test_scores" in value or "test_score" in value for value in hash_values))  # No test scores hashed.
            # Require any hashed npz to be only the allowed reference.
            for value in hash_values:  # Cover every hash value.
                # Check npz paths.
                if value.endswith(".npz"):  # Npz branch.
                    # Assert only allowlisted reference npz.
                    self.assertEqual(value, _ALLOWED_NPZ)  # Only allowed npz.
            # Require existing test commands and counts from A3b-2.
            commands, counts = provider.existing_tests()  # Existing test command tuple.
            # Require three commands and three expected counts.
            self.assertEqual(len(commands), 3)  # Three commands.
            # Require expected counts.
            self.assertEqual(list(counts), [5, 4, 5])  # Expected test counts.
            # Require drift spec table covers 15 estimators.
            self.assertEqual(len(provider.drift_spec_table()), 15)  # Drift scope.

    # Verify unsupported estimator requests raise ValueError rather than inventing fallbacks.
    def test_build_estimator_rejects_unsupported_estimator(self):  # Unsupported estimator guard.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Build the provider under test.
            provider = provider_module.RealProvider(root)  # Provider instance.
            # Require isolation forest builder requests to be rejected.
            with self.assertRaises(ValueError):  # Unsupported estimator.
                # Attempt an IF build.
                provider.build_estimator("model_a", None, "isolation_forest")  # Unsupported build.
            # Require unknown IEEE configs to be rejected.
            with self.assertRaises(ValueError):  # Unknown config.
                # Attempt an unknown IEEE configuration build.
                provider.build_estimator("ieee", "unknown", "logistic")  # Unsupported config.

    # Verify preflight whitelist rejects forbidden metric/status keys and unknown keys.
    def test_preflight_whitelist_rejects_forbidden_and_unknown_keys(self):  # Preflight validator test.
        # Require each forbidden key name to raise ValueError.
        for forbidden in ("pr_auc", "roc_auc", "status", "score"):  # Cover frozen forbidden key names.
            # Attempt a minimal payload with this forbidden key.
            with self.assertRaises(ValueError):  # Forbidden key must raise.
                # Call the validator directly.
                runner_module.validate_preflight_output({forbidden: 1})  # Forbidden key payload.
        # Require nested forbidden keys to raise too.
        with self.assertRaises(ValueError):  # Nested forbidden key.
            # Build a nested payload containing score.
            runner_module.validate_preflight_output({"npz": {"score": None}})  # Nested forbidden key.
        # Require unknown top-level keys to raise.
        with self.assertRaises(ValueError):  # Unknown key.
            # Call validator with an unwhitelisted key.
            runner_module.validate_preflight_output({"unexpected_key": True})  # Unknown key payload.
        # Require a valid minimal preflight-shaped payload to pass.
        runner_module.validate_preflight_output({"raw_json_exists": False, "seconds": 0.0, "X_nbytes": 0, "json_key_present": {}, "json_exists": {}})  # Valid minimal payload.

    # Verify preflight reports toy counts as False without crashing, validates keys, and calls no fit.
    def test_preflight_reports_count_mismatch_as_false_without_fit(self):  # Preflight toy collection test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Track Model A and Model B loader expected_rows calls.
            calls_a, calls_b = [], []  # Captured frozen count arguments.
            # Define a toy IEEE loader for preflight.
            def fake_ieee(config_name, windows=("train", "validation"), allow_test=False):  # Toy IEEE loader.
                # Return a fresh toy frame for each configuration.
                return _toy_ieee_frame(), list(_TOY_FEATURES), None  # Toy loader tuple.
            # Patch all loaders while avoiding factory calls.
            with mock.patch.object(provider_module, "load_model_a_train_validation", side_effect=_toy_model_a_loader(calls_a)), mock.patch.object(provider_module, "load_model_b_train", side_effect=_toy_model_b_loader(calls_b)), mock.patch.object(provider_module, "load_ieee_cis_frame", side_effect=fake_ieee):  # Loader boundary.
                # Build the provider under test.
                provider = provider_module.RealProvider(root)  # Provider instance.
                # Replace build_estimator with a failure to prove preflight never fits.
                with mock.patch.object(provider, "build_estimator", side_effect=AssertionError("preflight must not fit")):  # No-fit guard.
                    # Run preflight collection.
                    report = runner_module.run_preflight(provider, root)  # Preflight report.
            # Require Model A toy counts to mismatch frozen recorded counts as False, not crash.
            self.assertFalse(report["loader_counts"]["model_a_train"]["equals_recorded"])  # Train count mismatch.
            # Require Model A validation mismatch false too.
            self.assertFalse(report["loader_counts"]["model_a_validation"]["equals_recorded"])  # Validation count mismatch.
            # Require Model B train mismatch false.
            self.assertFalse(report["loader_counts"]["model_b_train"]["equals_recorded"])  # Model B mismatch.
            # Require toy rows and positives reported as observed counts.
            self.assertEqual(report["loader_counts"]["model_a_train"]["rows"], 2)  # Toy train rows.
            # Require toy positives reported.
            self.assertEqual(report["loader_counts"]["model_a_train"]["positives"], 1)  # Toy train positives.
            # Require feature count booleans to be false for toy 4-feature lists.
            self.assertFalse(report["feature_counts"]["model_a"])  # Model A count false.
            # Require Model B false too.
            self.assertFalse(report["feature_counts"]["model_b"])  # Model B count false.
            # Require every feature count value to be boolean.
            for value in report["feature_counts"].values():  # Cover dataset feature booleans.
                # Check boolean type.
                self.assertIsInstance(value, bool)  # Boolean feature count.
            # Require npz info fields and no PR-AUC field.
            self.assertEqual(set(report["npz"]), {"exists", "arrays_present", "rows", "positives", "steps_within_501_620", "alignment"})  # Npz info shape.
            # Require toy npz exists and has all arrays.
            self.assertTrue(report["npz"]["exists"])  # Toy npz exists.
            # Require arrays present true.
            self.assertTrue(report["npz"]["arrays_present"])  # Toy arrays present.
            # Require toy npz rows.
            self.assertEqual(report["npz"]["rows"], 2)  # Toy npz rows.
            # Require toy npz positives.
            self.assertEqual(report["npz"]["positives"], 1)  # Toy npz positives.
            # Require steps within 501-620 true.
            self.assertTrue(report["npz"]["steps_within_501_620"])  # Toy steps valid.
            # Require alignment true against toy validation split.
            self.assertTrue(report["npz"]["alignment"])  # Toy alignment valid.
            # Require raw JSON exists flag false because no raw output was written.
            self.assertFalse(report["raw_json_exists"])  # No raw JSON written.
            # Require estimator existence map covers all 15 ids with true placeholders.
            self.assertEqual(report["estimator_files_exist"], {key: True for key in _EXPECTED_ESTIMATOR_PATHS})  # Estimator existence.
            # Require X nbytes to be a positive integer total.
            self.assertIsInstance(report["X_nbytes"], int)  # X nbytes integer.
            # Require positive bytes for float32 toy matrices.
            self.assertGreater(report["X_nbytes"], 0)  # Positive X bytes.
            # Require elapsed seconds to be a non-negative float.
            self.assertIsInstance(report["seconds"], float)  # Seconds float.
            # Require non-negative seconds.
            self.assertGreaterEqual(report["seconds"], 0.0)  # Non-negative duration.
            # Require JSON key presence booleans for all configured JSON paths.
            self.assertEqual(set(report["json_key_present"]), set(provider_module.RealProvider(root).json_specs()))  # JSON key map paths.
            # Require every key-presence value to be boolean.
            for value in report["json_key_present"].values():  # Cover JSON key presence map.
                # Check boolean type.
                self.assertIsInstance(value, bool)  # Boolean key presence.
            # Require toy JSON configs to have required keys present.
            self.assertTrue(report["json_key_present"]["models/model_a/dev_selection.json"])  # Model A config present.
            # Require whitelist validation to pass on the actual report.
            runner_module.validate_preflight_output(report)  # Validate collected report.
            # Require every key in the report to be a string, and no forbidden names.
            keys = _all_keys(report)  # Recursively collected keys.
            # Check forbidden key names absent.
            for forbidden in ("pr_auc", "roc_auc", "status", "score"):  # Cover forbidden names.
                # Assert absent from report keys.
                self.assertNotIn(forbidden, keys)  # Forbidden key absent.
            # Require no loader got past the toy wrappers.
            self.assertEqual(calls_a, [2731934])  # Model A loaded once.
            # Require Model B loaded once.
            self.assertEqual(calls_b, [146690])  # Model B loaded once.

    # Verify CLI --preflight prints exactly one whitelisted JSON and writes no file.
    def test_cli_preflight_prints_one_json_and_writes_no_file(self):  # CLI preflight test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build toy fixtures and JSON configs.
            root = _build_toy_repo(tmp)  # Toy repository.
            # Track loader calls.
            calls_a, calls_b = [], []  # Captured expected_rows.
            # Define a toy IEEE loader.
            def fake_ieee(config_name, windows=("train", "validation"), allow_test=False):  # Toy IEEE loader.
                # Return fresh toy frame.
                return _toy_ieee_frame(), list(_TOY_FEATURES), None  # Toy loader tuple.
            # Build the provider and patch runner root/provider plus loaders.
            with mock.patch.object(provider_module, "load_model_a_train_validation", side_effect=_toy_model_a_loader(calls_a)), mock.patch.object(provider_module, "load_model_b_train", side_effect=_toy_model_b_loader(calls_b)), mock.patch.object(provider_module, "load_ieee_cis_frame", side_effect=fake_ieee):  # Loader boundary.
                # Create the toy provider to return from patched RealProvider.
                provider = provider_module.RealProvider(root)  # Toy provider.
                # Patch the runner root and RealProvider constructor.
                with mock.patch.object(runner_module, "REPO_ROOT", root), mock.patch.object(runner_module, "RealProvider", return_value=provider):  # CLI boundary.
                    # Capture stdout while invoking --preflight.
                    buffer = io.StringIO()  # Output capture stream.
                    # Redirect stdout for the CLI call.
                    with contextlib.redirect_stdout(buffer):  # Capture JSON.
                        # Invoke the CLI preflight command.
                        code = runner_module.main(["--preflight"])  # Preflight CLI call.
            # Require successful exit code.
            self.assertEqual(code, 0)  # Preflight returns zero.
            # Read captured stdout.
            output = buffer.getvalue()  # Captured stdout text.
            # Require exactly one JSON line.
            self.assertEqual(len(output.strip().splitlines()), 1)  # One JSON line only.
            # Parse the printed JSON object.
            parsed = json.loads(output)  # Parsed preflight JSON.
            # Require required top-level keys.
            self.assertIn("npz", parsed)  # Npz section.
            # Require loader counts section.
            self.assertIn("loader_counts", parsed)  # Loader counts section.
            # Require no raw JSON file was written.
            self.assertFalse((root / "docs/trust-audit-raw.json").exists())  # Preflight writes no file.
            # Require raw JSON exists flag false.
            self.assertFalse(parsed["raw_json_exists"])  # Raw JSON absent.

    # Verify --run without confirm fails before any git or provider work.
    def test_cli_run_without_confirm_fails(self):  # CLI run confirmation test.
        # Require --run alone to raise ValueError.
        with self.assertRaises(ValueError):  # Missing confirmation.
            # Patch subprocess and RealProvider so no real work can occur.
            with mock.patch.object(subprocess, "run", side_effect=AssertionError("must not run git")), mock.patch.object(runner_module, "RealProvider", side_effect=AssertionError("must not build provider")):  # Guard boundary.
                # Invoke --run without confirmation.
                runner_module.main(["--run"])  # Missing confirm flag.

    # Verify a dirty git tree refuses --run before provider construction or run_all.
    def test_cli_run_dirty_tree_refuses(self):  # Git clean guard test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build a fake dirty git status result.
            dirty = subprocess.CompletedProcess(["git", "status", "--porcelain"], 0, " M README.md\n?? src/new_file.py\n", "")  # Dirty status output.
            # Patch subprocess, RealProvider, and run_all to prove early refusal.
            with mock.patch.object(runner_module, "REPO_ROOT", Path(tmp)), mock.patch.object(subprocess, "run", return_value=dirty), mock.patch.object(runner_module, "RealProvider", side_effect=AssertionError("must not build provider")), mock.patch.object(runner_module, "run_all", side_effect=AssertionError("must not run checks")):  # Dirty-tree boundary.
                # Require refusal with RuntimeError.
                with self.assertRaises(RuntimeError):  # Dirty tree must refuse.
                    # Invoke confirmed --run on dirty tree.
                    runner_module.main(["--run", "--confirm-single-run"])  # Dirty run attempt.

    # Verify README-only porcelain status is allowed and git HEAD is recorded before run_all.
    def test_cli_run_records_git_head_and_runs_provider(self):  # Guarded run success test.
        # Create a disposable temporary repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Track subprocess commands.
            seen_commands = []  # Captured git calls.
            # Define fake git subprocess behavior.
            def fake_subprocess(cmd, *args, **kwargs):  # Fake git runner.
                # Record the command list.
                seen_commands.append(list(cmd))  # Capture git call.
                # Return README-only status for git status.
                if cmd == ["git", "status", "--porcelain"]:  # Status call branch.
                    # Only README.md may be dirty.
                    return subprocess.CompletedProcess(cmd, 0, " M README.md\n", "")  # README-only status.
                # Return HEAD for rev-parse.
                if cmd == ["git", "rev-parse", "HEAD"]:  # HEAD call branch.
                    # Return a fixed fake commit hash.
                    return subprocess.CompletedProcess(cmd, 0, "abc123def456\n", "")  # Fake HEAD.
                # Reject any unexpected command.
                raise AssertionError(f"unexpected command: {cmd}")  # Unexpected git call.
            # Track whether run_all was called.
            called = {}  # Run-all call marker.
            # Define a fake run_all that returns a minimal raw dict.
            def fake_run_all(provider, repo_root):  # Fake runner call.
                # Record provider type and repo root.
                called["provider"] = provider  # Provider passed to run_all.
                # Record root passed to run_all.
                called["root"] = Path(repo_root)  # Root passed to run_all.
                # Return a minimal aggregate result.
                return {"raw": True}  # Fake aggregate result.
            # Patch runner root, subprocess, RealProvider, and run_all.
            with mock.patch.object(runner_module, "REPO_ROOT", Path(tmp)), mock.patch.object(subprocess, "run", side_effect=fake_subprocess), mock.patch.object(runner_module, "RealProvider", side_effect=lambda root: ("provider", Path(root))), mock.patch.object(runner_module, "run_all", side_effect=fake_run_all):  # Run boundary.
                # Invoke confirmed --run.
                code = runner_module.main(["--run", "--confirm-single-run"])  # Guarded run call.
            # Require successful exit code.
            self.assertEqual(code, 0)  # Run returns zero.
            # Require git status then rev-parse HEAD order.
            self.assertEqual(seen_commands, [["git", "status", "--porcelain"], ["git", "rev-parse", "HEAD"]])  # Git calls.
            # Require both git calls to pass the temporary working directory.
            self.assertEqual(called["root"], Path(tmp))  # run_all root.
            # Require provider factory was called with the temporary repository root.
            self.assertEqual(called["provider"], ("provider", Path(tmp)))  # Provider passed through.
            # Read the raw JSON written before run_all.
            raw = json.loads((Path(tmp) / "docs/trust-audit-raw.json").read_text(encoding="utf-8"))  # Pre-recorded raw JSON.
            # Require git HEAD recorded in raw JSON.
            self.assertEqual(raw["git_head"], "abc123def456")  # Frozen HEAD recorded.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run this test module.
