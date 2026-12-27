# Purpose: Define the failing-first contract for the A17 fixed IF shadow cut and API Model B shadow watchdog mode.
# Inputs: Toy score arrays, temporary files/databases, the frozen Model B IF artifact and dev feature rows, and committed configs/docs; no test-window rows are scored.
# Outputs: Unittest pass/fail results for cut derivation guards, aggregate config schema, API watchdog shape/parity, hash refusal, store migration, monitor shadow stats, and docs limits.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_if_shadow -v
# Used by: the A17 implementation in src/api/step_derive_if_cut.py, config.py, model_loader.py, scoring.py, schemas.py, store.py, monitor.py, app.py, configs/api_if_cut.json, and docs/api.md.

# Use contextlib.closing so early-stopped CSV iterators and SQLite connections release handles.
import contextlib

# Use dataclasses.replace to build a no-watchdog Model B copy for the logistic-only comparison.
import dataclasses

# Use hashlib to reproduce expected SHA-256 digests for toy temporary files.
import hashlib

# Use itertools to bound raw development prefixes for parity replay.
import itertools

# Use json to inspect committed config payloads directly.
import json

# Use os to clear inherited API environment variables for each test.
import os

# Use sqlite3 to inspect temporary database schemas and stored shadow fields.
import sqlite3

# Use tempfile so every toy database and config lives outside data/, models/, and configs/.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock to prove one-shot refusal and hash-mismatch refusal happen at the right boundary.
from unittest import mock

# Resolve repository paths without hard-coding machine locations.
from pathlib import Path

# Use joblib to load the frozen IF artifact for batch parity scoring.
import joblib

# Use numpy for finite checks and exact score comparison.
import numpy as np

# Use pandas for the first 20 dev feature rows and ordered IF feature frames.
import pandas as pd

# Use FastAPI's TestClient to exercise the app through its HTTP interface.
from fastapi.testclient import TestClient

# Import the app factory and module-level app.
from src.api import app as app_module

# Import the config loaders and paths.
from src.api import config as config_module

# Import the model loader and its hash mismatch error.
from src.api import model_loader as model_loader_module

# Import the IF cut derivation module under test; this import fails first in the intended red state.
from src.api import step_derive_if_cut as if_cut_module

# Import the pure tier helper for logistic-only output checks.
from src.api.scoring import assign_tier

# Import the guarded Model B feature-matrix builder and recorded median fill helper.
from src.models.isolation_forest_utils import anomaly_scores, median_fill_recorded

# Import the frozen feature-matrix builder.
from src.models.step01_load_training_tables import feature_matrix

# Import the streaming CSV event iterator for dev-prefix replay.
from src.streaming.csv_events import iter_csv_events

# Resolve the repository root as one level above tests/.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Point at the frozen Model B feature-table directory.
MODEL_B_FEATURE_DIR = REPO_ROOT / "data" / "features" / "model_b"

# Point at the frozen Model B raw synthetic_ato CSV.
MODEL_B_RAW_PATH = REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv"

# Point at the frozen Model B IF artifact directory.
MODEL_B_IF_DIR = REPO_ROOT / "models" / "model_b"

# Point at the frozen Model B IF joblib.
MODEL_B_IF_JOBLIB_PATH = MODEL_B_IF_DIR / "if_final.joblib"

# Point at the frozen Model B IF results JSON containing the 35 features and median fill.
MODEL_B_IF_RESULTS_PATH = MODEL_B_IF_DIR / "if_final_results.json"

# Freeze the expected Model B IF SHA-256 digest.
EXPECTED_IF_SHA256 = "D5665E697FE31CBC2CB7D33C39697AD532B34BD5D3D1B24E8022C2F93C98762D"

# Freeze the expected Model A SHA-256 digest.
EXPECTED_A_SHA256 = "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09"

# Freeze the expected Model B logistic SHA-256 digest.
EXPECTED_B_SHA256 = "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2"


# Clear inherited API environment variables for one test and restore them on cleanup.
def _clear_api_env(test_case):
    # Patch os.environ so cleanup restores any inherited values after the test.
    patcher = mock.patch.dict(os.environ, {}, clear=False)
    # Apply the environment patch for the duration of the test.
    patcher.start()
    # Register the patch stop as cleanup so failures still restore the environment.
    test_case.addCleanup(patcher.stop)
    # Remove any inherited API key so protected routes stay callable during the test.
    os.environ.pop("TRUSTFLOW_API_KEY", None)
    # Remove any inherited journal key so tests do not open an inherited journal.
    os.environ.pop("TRUSTFLOW_JOURNAL_KEY", None)


# Build one valid six-field dev event payload with the requested model key.
def _event_payload(model, sequence, step=None, tx_type="TRANSFER", amount=100.0):
    # Build the six-field event plus the API model selector.
    return {
        "model": model,
        "step": int(sequence if step is None else step),
        "event_sequence": int(sequence),
        "nameOrig": f"C{100000 + int(sequence)}",
        "nameDest": f"C{200000 + int(sequence)}",
        "type": tx_type,
        "amount": float(amount),
    }


# Read the first 20 rows of the four frozen Model B feature layers and select the requested features.
def _first_model_b_feature_rows(feature_names, row_count=20):
    # Read the first layer with its event key so parity rows can be aligned to raw events.
    first_layer = pd.read_csv(
        MODEL_B_FEATURE_DIR / "m1_transaction.csv",
        nrows=row_count,
    )
    # Copy the event keys for response alignment.
    event_keys = first_layer["event_sequence"].to_numpy(dtype=np.int64).copy()
    # Prepare the layer columns.
    layer_parts = []
    # Walk all four frozen layers in fixed order.
    for layer in ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"):
        # Read the same first rows from this layer.
        frame = pd.read_csv(MODEL_B_FEATURE_DIR / f"{layer}.csv", nrows=row_count)
        # Drop the duplicate event key before concatenating side by side.
        layer_parts.append(frame.drop(columns=["event_sequence"]))
    # Concatenate the aligned layer columns into one frame.
    combined = pd.concat(layer_parts, axis=1)
    # Select only the recorded feature order used by the frozen IF model.
    ordered = combined.loc[:, list(feature_names)].copy()
    # Return the aligned event keys and ordered feature frame.
    return event_keys, ordered


# Cover the fixed IF cut arithmetic, guards, aggregate schema, and one-shot behavior.
class IfCutRuleTests(unittest.TestCase):
    # Clear inherited API env vars before each cut-rule test so shell state cannot change behavior.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require the cut to be the 99.8th percentile of history anomaly scores.
    def test_compute_if_cut_uses_99_8_percentile(self):
        # Build toy anomaly scores with a clear upper tail.
        scores = np.linspace(0.0, 1.0, 1001, dtype=float)
        # Compute the fixed cut and history alert statistics.
        result = if_cut_module.compute_if_cut(scores)
        # Require the cut to equal numpy's 99.8th percentile.
        self.assertAlmostEqual(
            result["if_cut"],
            float(np.percentile(scores, 99.8)),
            places=12,
        )
        # Require the alert fraction to be the frozen 0.002 value.
        self.assertEqual(if_cut_module.ALERT_FRACTION, 0.002)
        # Require the percentile constant to be the frozen 99.8 value.
        self.assertEqual(if_cut_module.PERCENTILE, 99.8)
        # Require the history alert rate to count scores at or above the cut.
        expected_alerts = scores >= result["if_cut"]
        # Check the recorded history alert volume.
        self.assertEqual(result["history_alert_volume"], int(expected_alerts.sum()))
        # Check the recorded history alert rate.
        self.assertAlmostEqual(
            result["history_alert_rate"],
            float(expected_alerts.mean()),
            places=12,
        )

    # Require the validation sanity rate to count scores at or above the fixed cut.
    def test_compute_alert_rate_uses_inclusive_cut(self):
        # Build toy validation scores including exact cut boundaries.
        scores = np.array([0.10, 0.50, 0.50, 0.90], dtype=float)
        # Compute the alert rate at cut 0.50.
        result = if_cut_module.compute_alert_rate(scores, 0.50)
        # Require both boundary rows to count as alerts.
        self.assertEqual(result["alert_volume"], 3)
        # Require the rate to equal 3 / 4.
        self.assertAlmostEqual(result["alert_rate"], 0.75, places=12)

    # Refuse non-finite scores and cuts instead of producing an undefined quantile.
    def test_compute_if_cut_rejects_non_finite_inputs(self):
        # Require NaN scores to be refused.
        with self.assertRaises(ValueError):
            # Pass a NaN score into the quantile helper.
            if_cut_module.compute_if_cut(np.array([0.1, np.nan], dtype=float))
        # Require an empty score vector to be refused.
        with self.assertRaises(ValueError):
            # Pass an empty score vector.
            if_cut_module.compute_if_cut(np.array([], dtype=float))
        # Require a non-finite validation cut to be refused.
        with self.assertRaises(ValueError):
            # Pass an infinite cut into the validation rate helper.
            if_cut_module.compute_alert_rate(
                np.array([0.1, 0.2], dtype=float),
                float("inf"),
            )

    # Require the frozen constants to match the A17 brief.
    def test_frozen_constants_match_the_brief(self):
        # Require the frozen IF hash constant.
        self.assertEqual(if_cut_module.MODEL_B_IF_SHA256, EXPECTED_IF_SHA256)
        # Require the frozen Model B test range.
        self.assertEqual(if_cut_module.MODEL_B_TEST_RANGE, (1057, 1560))
        # Require the frozen history step range.
        self.assertEqual(if_cut_module.HISTORY_STEPS, (1, 720))
        # Require the frozen validation step range.
        self.assertEqual(if_cut_module.VALIDATION_STEPS, (721, 1056))
        # Require the frozen feature count.
        self.assertEqual(if_cut_module.EXPECTED_FEATURES, 35)

    # Require the test-window guard to reject Model B test steps 1057-1560.
    def test_test_step_guard_rejects_model_b_test_steps(self):
        # Accept the dev boundary steps 1, 720, 721, and 1056.
        self.assertIsNone(
            if_cut_module.assert_no_test_steps(
                np.array([1, 720, 721, 1056]),
                if_cut_module.MODEL_B_TEST_RANGE,
                "Model B",
            )
        )
        # Reject both forbidden Model B test boundaries.
        for bad_step in (1057, 1560):
            # Check each forbidden boundary independently.
            with self.subTest(bad_step=bad_step):
                # Require the guard to raise for this test step.
                with self.assertRaises(ValueError):
                    # Pass a dev step next to the forbidden test step.
                    if_cut_module.assert_no_test_steps(
                        np.array([1056, bad_step]),
                        if_cut_module.MODEL_B_TEST_RANGE,
                        "Model B",
                    )

    # Require the one-shot output guard to refuse an existing config file.
    def test_output_absent_guard_refuses_existing_file(self):
        # Create a temporary directory for the toy output.
        with tempfile.TemporaryDirectory() as tmp:
            # Create an existing output path.
            target = Path(tmp) / "api_if_cut.json"
            # Write placeholder bytes to make the output exist.
            target.write_text("{}", encoding="utf-8")
            # Require the guard to refuse overwriting the existing file.
            with self.assertRaises(RuntimeError):
                # Ask the guard to accept the existing output.
                if_cut_module.assert_output_absent(target)

    # Require the one-shot runner to stop before hashing or data work when the output exists.
    def test_run_refuses_existing_output_before_reading_frozen_inputs(self):
        # Create a temporary directory for the existing output file.
        with tempfile.TemporaryDirectory() as tmp:
            # Create an existing output path.
            target = Path(tmp) / "api_if_cut.json"
            # Write placeholder bytes to make the output exist.
            target.write_text("{}", encoding="utf-8")
            # Patch hashing to fail if the runner touches any frozen artifact.
            with mock.patch.object(
                if_cut_module,
                "sha256_file",
                side_effect=AssertionError("runner hashed a frozen artifact"),
            ):
                # Require the runner to raise its overwrite refusal first.
                with self.assertRaises(RuntimeError):
                    # Call the runner with the existing temporary output path.
                    if_cut_module.run_derivation(output_path=target)

    # Require the hash guard to accept a match and reject a mismatch or mutation.
    def test_hash_guard_accepts_match_and_rejects_mismatch(self):
        # Create a temporary toy artifact file.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the toy artifact path.
            path = Path(tmp) / "artifact.bin"
            # Write deterministic bytes.
            path.write_bytes(b"trustflow-if-toy-artifact")
            # Compute the expected SHA-256 digest in the module's uppercase format.
            expected = hashlib.sha256(b"trustflow-if-toy-artifact").hexdigest().upper()
            # Require the matching hash to pass.
            self.assertIsNone(if_cut_module.assert_hash_matches(path, expected, "toy"))
            # Require a mismatching expected hash to raise.
            with self.assertRaises(RuntimeError):
                # Pass a deliberately wrong expected hash.
                if_cut_module.assert_hash_matches(path, "0" * 64, "toy")
            # Record the initial hash for the unchanged check.
            before = if_cut_module.sha256_file(path)
            # Mutate the toy bytes to simulate a changed artifact.
            path.write_bytes(b"changed-trustflow-if-toy-artifact")
            # Require the unchanged check to detect the mutation.
            with self.assertRaises(RuntimeError):
                # Compare the mutated file with the recorded before hash.
                if_cut_module.assert_hash_unchanged(path, before, "toy")

    # Require the aggregate payload to have exact keys, no lists, and the validation sanity rate.
    def test_config_payload_is_aggregate_only_and_records_validation_rate(self):
        # Build one valid toy payload through the module builder.
        payload = if_cut_module.build_config_payload(
            if_cut=0.60,
            history_rows=1000,
            history_alert_volume=2,
            history_alert_rate=0.002,
            validation_rows=500,
            validation_alert_volume=1,
            validation_alert_rate=0.002,
            source_window="Model B IF history steps 1-720",
        )
        # Require the exact aggregate key set.
        self.assertEqual(set(payload), set(if_cut_module.CONFIG_KEYS))
        # Require no list anywhere in the aggregate payload.
        self.assertIsNone(if_cut_module.assert_no_lists(payload))
        # Require the validation sanity rate to be recorded.
        self.assertEqual(payload["validation_alert_rate"], 0.002)
        # Require the payload validator to accept the valid payload.
        self.assertIsNone(if_cut_module.validate_config_payload(payload))
        # Copy the payload to test an injected list without mutating the original.
        with_list = json.loads(json.dumps(payload))
        # Replace one scalar with a list.
        with_list["source_window"] = ["1", "720"]
        # Require list rejection.
        with self.assertRaises(ValueError):
            # Validate the list-containing payload.
            if_cut_module.validate_config_payload(with_list)
        # Copy the payload to test an extra key without mutating the original.
        with_extra = json.loads(json.dumps(payload))
        # Add an unapproved key.
        with_extra["extra"] = 1
        # Require extra-key rejection.
        with self.assertRaises(ValueError):
            # Validate the extra-key payload.
            if_cut_module.validate_config_payload(with_extra)

    # Require the module header to plainly state the fixed-cut approximation of A16's rule.
    def test_header_states_fixed_cut_approximation_of_a16_rule(self):
        # Read the module header text directly from this repository file.
        header_text = Path(if_cut_module.__file__).read_text(encoding="utf-8").lower()
        # Require the fixed-cut approximation wording.
        self.assertIn("fixed-cut approximation", header_text)
        # Require the A16 reference.
        self.assertIn("a16", header_text)
        # Require the per-fold training quantile rule wording.
        self.assertIn("per-fold training quantile", header_text)

    # Require the committed config to exist, load through config.py, and match the schema.
    def test_committed_config_matches_schema_and_values(self):
        # Load the committed config through the service loader.
        loaded = config_module.load_if_cut_config()
        # Read the committed file directly for equality checking.
        raw = json.loads(
            (REPO_ROOT / "configs" / "api_if_cut.json").read_text(encoding="utf-8")
        )
        # Require the loader to return the committed config unchanged.
        self.assertEqual(loaded, raw)
        # Require the Model B IF model label.
        self.assertEqual(loaded["model"], "b")
        # Require the frozen percentile value.
        self.assertEqual(loaded["percentile"], 99.8)
        # Require the frozen alert fraction value.
        self.assertEqual(loaded["alert_fraction"], 0.002)
        # Require the frozen history step text.
        self.assertEqual(loaded["history_steps"], "1-720")
        # Require the frozen validation step text.
        self.assertEqual(loaded["validation_steps"], "721-1056")
        # Require a finite derived cut.
        self.assertTrue(np.isfinite(float(loaded["if_cut"])))
        # Require a valid validation sanity alert rate.
        self.assertGreaterEqual(float(loaded["validation_alert_rate"]), 0.0)
        # Require the validation sanity rate to stay at or below one.
        self.assertLessEqual(float(loaded["validation_alert_rate"]), 1.0)
        # Require no list anywhere in the committed aggregate config.
        self.assertIsNone(if_cut_module.assert_no_lists(loaded))


# Cover the API Model B shadow watchdog response, hash refusal, and Model A omission.
class ApiShadowTests(unittest.TestCase):
    # Clear inherited API env vars before each shadow test so shell state cannot change responses.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Build an isolated app and keep one TestClient so shared module state cannot collide.
    @classmethod
    def setUpClass(cls):
        # Create a class-scoped temporary directory for the isolated database.
        cls._temp_dir = tempfile.TemporaryDirectory()
        # Reuse the frozen loaded models from the module app with fresh service state.
        cls.app = app_module.create_app(
            models=app_module.app.state.models,
            db_path=Path(cls._temp_dir.name) / "shadow-endpoints.db",
        )
        # Build a TestClient around the isolated app.
        cls.client = TestClient(cls.app)
        # Track per-model event sequence counters so shared state stays ordered.
        cls.counters = {"a": 0, "b": 0}

    # Clean up the class-scoped temporary database directory after tests finish.
    @classmethod
    def tearDownClass(cls):
        # Remove the temporary database files.
        cls._temp_dir.cleanup()

    # Return the next ordered event payload for one model on the shared test app.
    def _next_payload(self, model, **overrides):
        # Advance the model-specific sequence and step together.
        sequence = self.counters[model] + 1
        # Remember the new sequence for the next request to this model.
        self.counters[model] = sequence
        # Build the default payload and apply any per-test overrides.
        payload = _event_payload(model, sequence)
        # Apply caller overrides while preserving the chosen sequence by default.
        payload.update(overrides)
        # Return the ready request body.
        return payload

    # Require /health to report the verified IF hash alongside the frozen model hashes.
    def test_health_reports_if_hash(self):
        # Call the health endpoint.
        response = self.client.get("/health")
        # Require a successful health response.
        self.assertEqual(response.status_code, 200)
        # Parse the JSON health body.
        body = response.json()
        # Require the frozen Model A hash to remain unchanged.
        self.assertEqual(body["hashes"]["a"], EXPECTED_A_SHA256)
        # Require the frozen Model B logistic hash to remain unchanged.
        self.assertEqual(body["hashes"]["b"], EXPECTED_B_SHA256)
        # Require the frozen Model B IF hash to be reported.
        self.assertEqual(body["hashes"]["b_if"], EXPECTED_IF_SHA256)

    # Require model b to add the shadow watchdog object and model a to omit it.
    def test_score_response_shape_for_model_a_and_model_b(self):
        # Load the hold-cut config to verify logistic tier logic reads its cut.
        hold_cut_config = config_module.load_hold_cut_config()
        # Load the IF cut config to verify would_alert reads its cut.
        if_cut_config = config_module.load_if_cut_config()
        # Score one ordered event with each model.
        for model in ("a", "b"):
            # Send one valid event for this model.
            response = self.client.post("/score", json=self._next_payload(model))
            # Require a successful score response.
            self.assertEqual(response.status_code, 200)
            # Parse the response body.
            body = response.json()
            # Require the logistic fields to remain present for both models.
            self.assertTrue(
                {"score", "threshold", "flagged", "tier", "top3_reasons"}.issubset(body)
            )
            # Require the logistic threshold to equal that model's frozen threshold.
            expected_threshold = hold_cut_config[model]["threshold"]
            # Check the threshold value exactly.
            self.assertEqual(float(body["threshold"]), float(expected_threshold))
            # Require the flagged flag to follow score >= threshold.
            self.assertEqual(
                bool(body["flagged"]),
                bool(float(body["score"]) >= float(body["threshold"])),
            )
            # Require the response tier to equal the pure tier rule using the config cut.
            self.assertEqual(
                body["tier"],
                assign_tier(
                    body["score"],
                    body["threshold"],
                    hold_cut_config[model]["hold_cut"],
                ),
            )
            # Require exactly three selected SHAP features for these feature-rich models.
            self.assertEqual(len(body["top3_reasons"]), 3)
            # Check the model-specific watchdog contract.
            if model == "a":
                # Require model a to have exactly the five logistic fields and no watchdog.
                self.assertEqual(
                    set(body),
                    {"score", "threshold", "flagged", "tier", "top3_reasons"},
                )
                # Require the watchdog key to be absent for model a.
                self.assertNotIn("watchdog", body)
            else:
                # Require model b to add exactly the watchdog field.
                self.assertEqual(
                    set(body),
                    {
                        "score",
                        "threshold",
                        "flagged",
                        "tier",
                        "top3_reasons",
                        "watchdog",
                    },
                )
                # Read the shadow watchdog object.
                watchdog = body["watchdog"]
                # Require exactly the three documented watchdog fields.
                self.assertEqual(set(watchdog), {"score", "would_alert", "mode"})
                # Require shadow mode.
                self.assertEqual(watchdog["mode"], "shadow")
                # Require a finite IF anomaly score.
                self.assertTrue(np.isfinite(float(watchdog["score"])))
                # Require a boolean would_alert flag.
                self.assertIsInstance(watchdog["would_alert"], bool)
                # Require would_alert to follow score >= fixed IF cut.
                self.assertEqual(
                    watchdog["would_alert"],
                    bool(float(watchdog["score"]) >= float(if_cut_config["if_cut"])),
                )

    # Require tier, flagged, score, and top3 reasons to be identical with and without the watchdog on 20 dev rows.
    def test_logistic_outputs_identical_with_and_without_watchdog_on_20_dev_rows(self):
        # Build a fresh app with the full registry and an isolated database.
        with tempfile.TemporaryDirectory() as tmp:
            # Create the full-watchdog app.
            full_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "full-watchdog.db",
            )
            # Copy the registry and remove only the Model B IF estimator for the no-watchdog app.
            no_watchdog_models = dict(app_module.app.state.models)
            # Replace Model B with a copy whose IF estimator is absent.
            no_watchdog_models["b"] = dataclasses.replace(
                no_watchdog_models["b"],
                if_model=None,
            )
            # Create the no-watchdog app with the same logistic model.
            no_watchdog_app = app_module.create_app(
                models=no_watchdog_models,
                db_path=Path(tmp) / "no-watchdog.db",
            )
            # Read the first 20 raw Model B events for replay.
            with contextlib.closing(
                iter_csv_events(MODEL_B_RAW_PATH, "synthetic_ato")
            ) as raw_event_iter:
                # Bound the raw prefix to the first 20 dev events.
                raw_events = list(itertools.islice(raw_event_iter, 20))
            # Open both clients and replay the same ordered events.
            with TestClient(full_app) as full_client, TestClient(no_watchdog_app) as no_client:
                # Walk every dev prefix event in order.
                for event in raw_events:
                    # Build the request body with the six event fields plus model.
                    payload = {"model": "b", **event}
                    # Score through the full watchdog app.
                    full_response = full_client.post("/score", json=payload)
                    # Require the full request to succeed.
                    self.assertEqual(full_response.status_code, 200)
                    # Score through the no-watchdog app.
                    no_response = no_client.post("/score", json=payload)
                    # Require the no-watchdog request to succeed.
                    self.assertEqual(no_response.status_code, 200)
                    # Parse both response bodies.
                    full_body = full_response.json()
                    # Parse the no-watchdog response body.
                    no_body = no_response.json()
                    # Require the full response to include the shadow watchdog.
                    self.assertIn("watchdog", full_body)
                    # Require the no-watchdog response to omit the shadow watchdog.
                    self.assertNotIn("watchdog", no_body)
                    # Require every logistic output field to be identical.
                    for field in ("score", "threshold", "flagged", "tier", "top3_reasons"):
                        # Compare the field exactly.
                        self.assertEqual(full_body[field], no_body[field])

    # Require API IF scores to equal batch IF scores on 20 dev rows and report the max diff.
    def test_api_if_score_matches_batch_if_score_on_20_dev_rows(self):
        # Read the frozen IF metadata containing the 35 features and recorded median fill.
        metadata = json.loads(MODEL_B_IF_RESULTS_PATH.read_text(encoding="utf-8"))
        # Read the ordered IF feature list.
        if_features = list(metadata["features"])
        # Read the recorded history median fill mapping.
        median_fill = dict(metadata["median_fill"])
        # Read the first 20 dev feature rows and their event keys.
        event_keys, feature_frame = _first_model_b_feature_rows(if_features, row_count=20)
        # Fill missing values with the recorded median fill.
        filled_frame = median_fill_recorded(feature_frame, if_features, median_fill)
        # Build the float32 IF feature matrix exactly as the batch path does.
        x_if = feature_matrix(filled_frame, if_features)
        # Load the frozen IF estimator for batch scoring.
        if_model = joblib.load(MODEL_B_IF_JOBLIB_PATH)
        # Compute batch IF anomaly scores.
        batch_scores = np.asarray(anomaly_scores(if_model, x_if), dtype=float)
        # Build a fresh app with isolated state and database.
        with tempfile.TemporaryDirectory() as tmp:
            # Create the fresh app with the already loaded registry.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "if-parity.db",
            )
            # Read the first 20 raw Model B events for replay.
            with contextlib.closing(
                iter_csv_events(MODEL_B_RAW_PATH, "synthetic_ato")
            ) as raw_event_iter:
                # Bound the raw prefix to the first 20 dev events.
                raw_events = list(itertools.islice(raw_event_iter, 20))
            # Replay the prefix through the API and collect watchdog scores by event sequence.
            with TestClient(fresh_app) as client:
                # Prepare a mapping from event sequence to API IF score.
                api_scores_by_sequence = {}
                # Walk every raw prefix event in order.
                for event in raw_events:
                    # Build the request body with the six event fields plus model.
                    payload = {"model": "b", **event}
                    # Send the event to the API score endpoint.
                    response = client.post("/score", json=payload)
                    # Require every prefix request to succeed.
                    self.assertEqual(response.status_code, 200)
                    # Store this event's IF shadow score under its event sequence.
                    api_scores_by_sequence[int(event["event_sequence"])] = float(
                        response.json()["watchdog"]["score"]
                    )
        # Collect API IF scores in the same row order as the 20 batch rows.
        api_scores = np.asarray(
            [api_scores_by_sequence[int(key)] for key in event_keys],
            dtype=float,
        )
        # Compute the maximum absolute difference from batch IF scores.
        max_abs_diff = float(np.max(np.abs(api_scores - batch_scores)))
        # Require exact parity with zero difference and report the max diff on failure.
        self.assertEqual(
            max_abs_diff,
            0.0,
            msg=f"API IF max abs score difference was {max_abs_diff}",
        )

    # Require an IF hash mismatch to refuse startup before loading models.
    def test_if_hash_mismatch_refuses_startup(self):
        # Save the real hashing function before patching.
        original_sha = model_loader_module.sha256_file
        # Return a wrong digest only for the frozen IF artifact.
        def fake_sha(path):
            # Detect the IF artifact by filename.
            if Path(path).name == "if_final.joblib":
                # Return a deliberately wrong digest.
                return "0" * 64
            # Return the real digest for Model A and Model B logistic.
            return original_sha(path)
        # Patch the hashing function to simulate a changed IF artifact.
        with mock.patch.object(
            model_loader_module,
            "sha256_file",
            side_effect=fake_sha,
        ):
            # Require the dedicated hash mismatch error from the loader contract.
            with self.assertRaises(model_loader_module.ModelHashMismatchError):
                # Ask the app factory to start the service with the mismatched IF hash.
                app_module.create_app()

    # Require the store to migrate old schemas and round-trip shadow score/flag fields.
    def test_store_migrates_old_schema_and_round_trips_shadow_fields(self):
        # Import the store class under test.
        from src.api.store import ScoreStore

        # Create a temporary directory for an isolated database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path.
            db_path = Path(tmp) / "old-schema.db"
            # Create an old six-column database with one pre-existing row.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Create the pre-A17 schema.
                connection.execute(
                    "CREATE TABLE scored_events ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "model TEXT NOT NULL, "
                    "scored_at TEXT NOT NULL, "
                    "score REAL NOT NULL, "
                    "tier TEXT NOT NULL, "
                    "flagged INTEGER NOT NULL)"
                )
                # Insert one old row without shadow columns.
                connection.execute(
                    "INSERT INTO scored_events (model, scored_at, score, tier, flagged) "
                    "VALUES ('a', '2026-01-01T00:00:00+00:00', 0.10, 'ALLOW', 0)"
                )
                # Commit the old schema and row.
                connection.commit()
            # Open the store so ensure_schema migrates the old table safely.
            store = ScoreStore(db_path)
            # Inspect the migrated table columns directly through sqlite3.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Read PRAGMA table_info rows to verify the migrated schema.
                columns = [
                    row[1]
                    for row in connection.execute("PRAGMA table_info(scored_events)")
                ]
            # Require the two shadow columns to be appended in order.
            self.assertEqual(
                columns,
                [
                    "id",
                    "model",
                    "scored_at",
                    "score",
                    "tier",
                    "flagged",
                    "shadow_score",
                    "shadow_flag",
                ],
            )
            # Insert a Model B row with shadow fields.
            shadow_id = store.insert_scored_event(
                model="b",
                scored_at="2026-01-01T00:00:01+00:00",
                score=0.99,
                tier="HOLD",
                flagged=True,
                shadow_score=0.70,
                shadow_flag=True,
            )
            # Insert a Model A row without shadow fields.
            plain_id = store.insert_scored_event(
                model="a",
                scored_at="2026-01-01T00:00:02+00:00",
                score=0.10,
                tier="ALLOW",
                flagged=False,
            )
            # Read the stored shadow values directly from SQLite.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Read the new shadow row.
                shadow_row = connection.execute(
                    "SELECT shadow_score, shadow_flag FROM scored_events WHERE id = ?",
                    (shadow_id,),
                ).fetchone()
                # Read the old pre-migration row.
                old_row = connection.execute(
                    "SELECT shadow_score, shadow_flag FROM scored_events WHERE id = 1"
                ).fetchone()
                # Read the plain Model A row.
                plain_row = connection.execute(
                    "SELECT shadow_score, shadow_flag FROM scored_events WHERE id = ?",
                    (plain_id,),
                ).fetchone()
            # Require the shadow row to round-trip both values.
            self.assertEqual(shadow_row, (0.70, 1))
            # Require old rows to keep NULL shadow values.
            self.assertEqual(old_row, (None, None))
            # Require Model A rows to keep NULL shadow values.
            self.assertEqual(plain_row, (None, None))
            # Require alerts to keep exactly the five public fields.
            alerts = store.list_alerts(limit=10)
            # Require the flagged Model B row to be returned.
            self.assertEqual(len(alerts), 1)
            # Require no shadow fields to leak into /alerts rows.
            self.assertEqual(
                set(alerts[0]),
                {"id", "model", "scored_at", "score", "tier"},
            )

    # Require /score to persist shadow score and flag per Model B event and NULL for Model A.
    def test_score_persists_shadow_fields_per_event(self):
        # Create a temporary directory for an isolated app database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path.
            db_path = Path(tmp) / "shadow-store-api.db"
            # Build a fresh app with isolated store state and the already loaded models.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=db_path,
            )
            # Wrap the fresh app in a TestClient for HTTP checks.
            with TestClient(fresh_app) as client:
                # Score one Model B event.
                b_response = client.post("/score", json=_event_payload("b", 1))
                # Require the Model B request to succeed.
                self.assertEqual(b_response.status_code, 200)
                # Parse the Model B response body.
                b_body = b_response.json()
                # Score one Model A event.
                a_response = client.post("/score", json=_event_payload("a", 1))
                # Require the Model A request to succeed.
                self.assertEqual(a_response.status_code, 200)
            # Read the stored rows directly from SQLite.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Select model and shadow fields in insertion order.
                rows = connection.execute(
                    "SELECT model, shadow_score, shadow_flag FROM scored_events ORDER BY id"
                ).fetchall()
            # Require two stored rows.
            self.assertEqual(len(rows), 2)
            # Require the Model B row to store the watchdog score and flag.
            self.assertEqual(rows[0][0], "b")
            # Check the stored shadow score matches the response.
            self.assertAlmostEqual(rows[0][1], b_body["watchdog"]["score"], places=12)
            # Check the stored shadow flag matches would_alert.
            self.assertEqual(
                rows[0][2],
                1 if b_body["watchdog"]["would_alert"] else 0,
            )
            # Require the Model A row to store NULL shadow fields.
            self.assertEqual(rows[1], ("a", None, None))

    # Require /monitor to expose separate Model B shadow stats without changing fallback logic.
    def test_monitor_shadow_stats_are_separate_and_do_not_set_fallback(self):
        # Create a temporary directory for an isolated app database.
        with tempfile.TemporaryDirectory() as tmp:
            # Build a fresh app with isolated store and monitor state.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "shadow-monitor.db",
            )
            # Load the committed IF cut config for the expected shadow baseline.
            if_cut_config = config_module.load_if_cut_config()
            # Wrap the fresh app in a TestClient.
            with TestClient(fresh_app) as client:
                # Call the monitor endpoint before any scored event.
                initial = client.get("/monitor").json()
                # Require Model A to keep exactly the five logistic monitor fields.
                self.assertEqual(
                    set(initial["a"]),
                    {
                        "status",
                        "alert_rate",
                        "baseline_rate",
                        "window_size",
                        "fallback_recommended",
                    },
                )
                # Require Model B to add the separate shadow object.
                self.assertIn("shadow", initial["b"])
                # Read the initial shadow snapshot.
                shadow = initial["b"]["shadow"]
                # Require exactly the four shadow fields and no fallback recommendation.
                self.assertEqual(
                    set(shadow),
                    {"status", "alert_rate", "baseline_rate", "window_size"},
                )
                # Require the shadow baseline to come from configs/api_if_cut.json.
                self.assertEqual(
                    shadow["baseline_rate"],
                    if_cut_config["validation_alert_rate"],
                )
                # Require zero shadow events initially.
                self.assertEqual(shadow["window_size"], 0)
                # Require no fallback recommendation initially.
                self.assertFalse(initial["b"]["fallback_recommended"])
                # Score one Model B event.
                b_response = client.post("/score", json=_event_payload("b", 1))
                # Require the Model B request to succeed.
                self.assertEqual(b_response.status_code, 200)
                # Parse the Model B response body.
                b_body = b_response.json()
                # Read the updated monitor snapshot.
                updated = client.get("/monitor").json()
                # Require the shadow window to count the Model B event.
                self.assertEqual(updated["b"]["shadow"]["window_size"], 1)
                # Require the shadow alert rate to match would_alert.
                self.assertEqual(
                    updated["b"]["shadow"]["alert_rate"],
                    1.0 if b_body["watchdog"]["would_alert"] else 0.0,
                )
                # Score one Model A event.
                a_response = client.post("/score", json=_event_payload("a", 1))
                # Require the Model A request to succeed.
                self.assertEqual(a_response.status_code, 200)
                # Read the monitor after the Model A event.
                after_a = client.get("/monitor").json()
                # Require the Model B shadow window to remain unchanged.
                self.assertEqual(after_a["b"]["shadow"]["window_size"], 1)
                # Force the shadow monitor HIGH with 200 shadow alerts.
                for _ in range(200):
                    # Record one shadow alert directly on the isolated app monitor.
                    fresh_app.state.shadow_monitor.record(True)
                # Read the monitor with a HIGH shadow status.
                shadow_high = client.get("/monitor").json()
                # Require the shadow status to be HIGH.
                self.assertEqual(shadow_high["b"]["shadow"]["status"], "HIGH")
                # Require shadow HIGH not to set the logistic fallback recommendation.
                self.assertFalse(shadow_high["b"]["fallback_recommended"])
                # Force the logistic monitor HIGH with 200 logistic alerts.
                for _ in range(200):
                    # Record one logistic alert directly on the isolated app monitor.
                    fresh_app.state.monitors["b"].record(True)
                # Read the monitor with a HIGH logistic status.
                logistic_high = client.get("/monitor").json()
                # Require the logistic status to be HIGH.
                self.assertEqual(logistic_high["b"]["status"], "HIGH")
                # Require logistic HIGH to set fallback_recommended.
                self.assertTrue(logistic_high["b"]["fallback_recommended"])

    # Require docs/api.md to document shadow mode, the A15/A15b/A16 evidence, and limits.
    def test_docs_document_shadow_mode_evidence_and_limits(self):
        # Read the API docs text in lowercase for phrase checks.
        docs_text = (REPO_ROOT / "docs" / "api.md").read_text(encoding="utf-8").lower()
        # Require the shadow mode wording.
        self.assertIn("shadow", docs_text)
        # Require the A15 reference.
        self.assertIn("a15", docs_text)
        # Require the A15b reference.
        self.assertIn("a15b", docs_text)
        # Require the A16 reference.
        self.assertIn("a16", docs_text)
        # Require the matched-alert-volume evidence wording.
        self.assertIn("matched alert volume", docs_text)
        # Require the no-gain conclusion wording.
        self.assertIn("no gain", docs_text)
        # Require the watchdog response field wording.
        self.assertIn("would_alert", docs_text)
        # Require the IF health hash key wording.
        self.assertIn("b_if", docs_text)
        # Require the limits section wording.
        self.assertIn("limits", docs_text)

    # Require docs/api.md to state the IF shadow alert rates and volume ratio.
    def test_docs_states_if_shadow_alert_rates(self):
        # Read the API docs text without case folding so percent strings match exactly.
        docs_text = (REPO_ROOT / "docs" / "api.md").read_text(encoding="utf-8")
        # Require the history in-sample alert rate wording.
        self.assertIn("0.2%", docs_text)
        # Require the validation alert rate wording.
        self.assertIn("1.04%", docs_text)
        # Require the in-sample explanation wording.
        self.assertIn("in-sample", docs_text)
        # Require the A16 volume ratio wording.
        self.assertIn("3.6", docs_text)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
