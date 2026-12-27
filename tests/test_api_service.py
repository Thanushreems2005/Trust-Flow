# Purpose: Define the failing-first contract for the A13a FastAPI scoring service (health, score, tiers, errors, hash refusal, and dev-row parity).
# Inputs: The real frozen models and configs read-only for service tests, tiny request payloads, and the first 20 dev feature-table rows per model for parity; no test-window rows are sent.
# Outputs: Unittest pass/fail results for /health, /score shape, tier logic, 422/400 behavior, patched hash-mismatch refusal, and max-diff-zero parity against batch scores.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_service -v
# Used by: the A13a implementation in src/api/config.py, schemas.py, model_loader.py, scoring.py, and app.py.

# Use contextlib.closing so early-stopped CSV event generators release file handles.
import contextlib

# Use itertools to bound raw development prefixes for parity replay.
import itertools

# Use json to build a mutable payload copy for invalid-input tests.
import json

# Use os to clear inherited API environment variables for each test.
import os

# Use unittest to match the repository test style.
import unittest

# Use mock to trigger a hash-mismatch refusal before any joblib load.
from unittest import mock

# Resolve repository feature-table and config paths without hard-coding machine locations.
from pathlib import Path

# Use numpy for finite checks and exact score comparison.
import numpy as np

# Use pandas to read the first 20 rows of each frozen feature layer for batch parity.
import pandas as pd

# Use FastAPI's TestClient to exercise the app through its HTTP interface.
from fastapi.testclient import TestClient

# Import the config loader, loader error, pure tier function, app factory, and module-level app.
from src.api import app as app_module
from src.api import config as config_module
from src.api import model_loader as model_loader_module
from src.api.scoring import assign_tier
from src.streaming.csv_events import iter_csv_events
from src.streaming.model_adapter import load_frozen_model

# Resolve the repository root as one level above tests/.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Map model keys to their frozen artifact directories for batch parity scoring.
MODEL_DIRS = {
    "a": REPO_ROOT / "models" / "model_a",
    "b": REPO_ROOT / "models" / "model_b",
}

# Map model keys to frozen feature-table directories for batch parity scoring.
FEATURE_DIRS = {
    "a": REPO_ROOT / "data" / "features" / "model_a",
    "b": REPO_ROOT / "data" / "features" / "model_b",
}

# Map model keys to raw event paths and dataset readers for dev-prefix replay.
RAW_SPECS = {
    "a": (REPO_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv", "paysim"),
    "b": (REPO_ROOT / "data" / "synthetic_ato" / "synthetic_ato_transactions.csv", "synthetic_ato"),
}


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


# Read the first 20 rows of the four frozen feature layers and return their keys and frame.
def _first_feature_rows(model_key, feature_names, row_count=20):
    # Read the first layer with its event key so the parity rows can be aligned to raw events.
    first_layer = pd.read_csv(
        FEATURE_DIRS[model_key] / "m1_transaction.csv",
        nrows=row_count,
    )
    # Copy the event keys for response alignment.
    event_keys = first_layer["event_sequence"].to_numpy(dtype=np.int64).copy()
    # Prepare the layer columns.
    layer_parts = []
    # Walk all four frozen layers in fixed order.
    for layer in ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"):
        # Read the same first rows from this layer.
        frame = pd.read_csv(FEATURE_DIRS[model_key] / f"{layer}.csv", nrows=row_count)
        # Drop the duplicate event key before concatenating side by side.
        layer_parts.append(frame.drop(columns=["event_sequence"]))
    # Concatenate the aligned layer columns into one frame.
    combined = pd.concat(layer_parts, axis=1)
    # Select only the recorded feature order used by the frozen model.
    ordered = combined.loc[:, list(feature_names)].copy()
    # Return the aligned event keys and ordered feature frame.
    return event_keys, ordered


# Cover health, score shape, config-driven tiering, and input errors through TestClient.
class ApiEndpointTests(unittest.TestCase):
    # Clear inherited API env vars before each endpoint test so shell state cannot change responses.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Load the module-level app once and keep one TestClient for endpoint tests.
    @classmethod
    def setUpClass(cls):
        # Use the module-level app that loaded the frozen models once at import.
        cls.app = app_module.app
        # Build a TestClient around the app.
        cls.client = TestClient(cls.app)
        # Track per-model event sequence counters so shared state stays ordered.
        cls.counters = {"a": 0, "b": 0}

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

    # Require /health to report status, model names, hashes, and loaded=true.
    def test_health_reports_loaded_models_and_hashes(self):
        # Call the health endpoint.
        response = self.client.get("/health")
        # Require a successful health response.
        self.assertEqual(response.status_code, 200)
        # Parse the JSON health body.
        body = response.json()
        # Require the status marker.
        self.assertEqual(body["status"], "ok")
        # Require the loaded flag to be boolean true.
        self.assertIs(body["loaded"], True)
        # Require both model keys to appear in the reported names.
        self.assertEqual(set(body["model_names"]), {"a", "b"})
        # Require both reported names to be non-empty text.
        for key in ("a", "b"):
            # Check each model name is a useful label.
            self.assertIsInstance(body["model_names"][key], str)
            # Require at least one character in the name.
            self.assertTrue(body["model_names"][key].strip())
        # Require the frozen Model A hash to match the recorded constant.
        self.assertEqual(
            body["hashes"]["a"],
            "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09",
        )
        # Require the frozen Model B hash to match the recorded constant.
        self.assertEqual(
            body["hashes"]["b"],
            "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2",
        )
        # Require the frozen Model B IF hash to match the recorded constant.
        self.assertEqual(
            body["hashes"]["b_if"],
            "D5665E697FE31CBC2CB7D33C39697AD532B34BD5D3D1B24E8022C2F93C98762D",
        )

    # Require /score to return the documented response fields with valid types.
    def test_score_response_shape_for_both_models(self):
        # Load the derived hold-cut config to verify tier logic reads its cut.
        hold_cut_config = config_module.load_hold_cut_config()
        # Score one ordered event with each model.
        for model in ("a", "b"):
            # Send one valid event for this model.
            response = self.client.post("/score", json=self._next_payload(model))
            # Require a successful score response.
            self.assertEqual(response.status_code, 200)
            # Parse the response body.
            body = response.json()
            # Require the five logistic fields plus the Model B shadow watchdog only.
            expected_fields = {"score", "threshold", "flagged", "tier", "top3_reasons"}
            # Add the watchdog field only for Model B.
            if model == "b":
                # Include the shadow watchdog response object.
                expected_fields.add("watchdog")
            # Require exactly the documented response fields for this model.
            self.assertEqual(set(body), expected_fields)
            # Require a finite probability score.
            self.assertTrue(np.isfinite(float(body["score"])))
            # Require the response threshold to equal that model's frozen threshold.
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
            # Require the top3 reasons field to be a list.
            self.assertIsInstance(body["top3_reasons"], list)
            # Require exactly three selected SHAP features for these feature-rich models.
            self.assertEqual(len(body["top3_reasons"]), 3)
            # Check every reason entry has the required descriptive fields.
            for entry in body["top3_reasons"]:
                # Require feature name, signed SHAP value, and descriptive reason text.
                self.assertEqual(set(entry), {"feature", "shap_value", "reason"})
                # Require a non-empty feature name.
                self.assertTrue(str(entry["feature"]).strip())
                # Require a finite signed SHAP value.
                self.assertTrue(np.isfinite(float(entry["shap_value"])))
                # Require non-empty descriptive reason text.
                self.assertTrue(str(entry["reason"]).strip())

    # Require the pure tier function to match the documented toy-score boundaries.
    def test_tier_function_matches_rule_on_toy_scores(self):
        # Fix toy threshold and fixed hold cut values for the rule.
        threshold = 0.50
        # Place the toy hold cut above the threshold.
        hold_cut = 0.90
        # Require below-threshold scores to be ALLOW.
        self.assertEqual(assign_tier(0.49, threshold, hold_cut), "ALLOW")
        # Require a score exactly at threshold to be VERIFY.
        self.assertEqual(assign_tier(0.50, threshold, hold_cut), "VERIFY")
        # Require a score below the hold cut to remain VERIFY.
        self.assertEqual(assign_tier(0.899, threshold, hold_cut), "VERIFY")
        # Require a score exactly at the hold cut to be HOLD.
        self.assertEqual(assign_tier(0.90, threshold, hold_cut), "HOLD")
        # Require a score above the hold cut to remain HOLD.
        self.assertEqual(assign_tier(1.00, threshold, hold_cut), "HOLD")

    # Require config loading to read both aggregate entries from the committed config file.
    def test_hold_cut_config_is_loaded_from_repo_file(self):
        # Load the committed config through the service loader.
        loaded = config_module.load_hold_cut_config()
        # Read the committed file directly for equality checking.
        raw = json.loads((REPO_ROOT / "configs" / "api_hold_cut.json").read_text(encoding="utf-8"))
        # Require the loader to return exactly the two committed model entries.
        self.assertEqual(loaded, raw)
        # Require each entry to retain a hold cut at or above threshold.
        for model in ("a", "b"):
            # Check the ordering invariant on the loaded values.
            self.assertGreaterEqual(loaded[model]["hold_cut"], loaded[model]["threshold"])

    # Require unknown models to return 400 and invalid payloads to return 422 without stack traces.
    def test_unknown_model_is_400_and_invalid_input_is_422(self):
        # Build a valid baseline payload and replace only its model selector for the unknown-model check.
        unknown_payload = self._next_payload("b")
        # Set an unsupported lowercase model key after building the payload.
        unknown_payload["model"] = "c"
        # Send an unknown model key.
        unknown_response = self.client.post("/score", json=unknown_payload)
        # Require the documented 400 status for unknown models.
        self.assertEqual(unknown_response.status_code, 400)
        # Require no traceback text in the error response.
        self.assertNotIn("Traceback", unknown_response.text)
        # Build a valid payload and remove a required event field.
        missing_payload = self._next_payload("b")
        # Drop the amount field to make the request invalid.
        missing_payload.pop("amount")
        # Send the incomplete payload.
        missing_response = self.client.post("/score", json=missing_payload)
        # Require the documented 422 status for invalid input.
        self.assertEqual(missing_response.status_code, 422)
        # Require no traceback text in the validation error response.
        self.assertNotIn("Traceback", missing_response.text)
        # Build a valid payload and inject a forbidden label field.
        extra_payload = self._next_payload("b")
        # Add a forbidden label field to test the strict contract.
        extra_payload["isFraud"] = 0
        # Send the extra-field payload.
        extra_response = self.client.post("/score", json=extra_payload)
        # Require the strict contract to reject it with 422.
        self.assertEqual(extra_response.status_code, 422)
        # Require no traceback text in the extra-field error response.
        self.assertNotIn("Traceback", extra_response.text)
        # Build a valid payload and make the amount negative.
        negative_payload = self._next_payload("b", amount=-1.0)
        # Send the negative-amount payload.
        negative_response = self.client.post("/score", json=negative_payload)
        # Require the contract to reject negative amounts with 422.
        self.assertEqual(negative_response.status_code, 422)
        # Require no traceback text in the negative-amount response.
        self.assertNotIn("Traceback", negative_response.text)
        # Build a valid payload and use an unknown transaction type.
        bad_type_payload = self._next_payload("a", type="BOGUS")
        # Send the unknown-type payload.
        bad_type_response = self.client.post("/score", json=bad_type_payload)
        # Require the contract to reject unknown transaction types with 422.
        self.assertEqual(bad_type_response.status_code, 422)
        # Require no traceback text in the unknown-type response.
        self.assertNotIn("Traceback", bad_type_response.text)


# Cover startup refusal when a frozen model hash does not match its recorded constant.
class StartupGuardTests(unittest.TestCase):
    # Clear inherited API env vars before each startup test so shell state cannot change startup.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require a patched hash mismatch to refuse app startup before loading models.
    def test_patched_hash_mismatch_refuses_startup(self):
        # Patch the artifact hashing function to simulate a changed frozen file.
        with mock.patch.object(
            model_loader_module,
            "sha256_file",
            return_value="0" * 64,
        ):
            # Require the dedicated hash mismatch error from the loader contract.
            with self.assertRaises(model_loader_module.ModelHashMismatchError):
                # Ask the app factory to start the service with the mismatched hash.
                app_module.create_app()


# Cover exact score parity between API requests and batch scoring on dev feature rows.
class ParityTests(unittest.TestCase):
    # Clear inherited API env vars before each parity test so shell state cannot change responses.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Score 20 dev rows per model through fresh API state and compare to batch model scores.
    def test_api_score_matches_batch_score_on_20_dev_rows(self):
        # Reuse the already loaded model registry but build fresh engines in a new app.
        models = app_module.app.state.models
        # Build a fresh app with empty streaming state for deterministic dev-prefix replay.
        fresh_app = app_module.create_app(models=models)
        # Wrap the fresh app in a TestClient.
        with TestClient(fresh_app) as client:
            # Check exact parity for both frozen models.
            for model in ("a", "b"):
                # Load the frozen adapter used to compute batch feature-table scores.
                adapter = load_frozen_model(model.upper(), MODEL_DIRS[model])
                # Read the first 20 dev feature rows and their event keys.
                event_keys, feature_frame = _first_feature_rows(
                    model,
                    adapter.feature_names,
                    row_count=20,
                )
                # Compute batch scores through the same frozen adapter and feature order.
                batch_scores = adapter.score_rows(feature_frame)
                # Resolve the raw CSV path and dataset name for this model.
                raw_path, dataset = RAW_SPECS[model]
                # Select the raw prefix length needed to cover all 20 dev feature rows.
                prefix_length = 84 if model == "a" else 20
                # Close the early-stopped generator explicitly so its CSV handle is released.
                with contextlib.closing(
                    iter_csv_events(raw_path, dataset)
                ) as raw_event_iter:
                    # Read enough raw prefix events to cover all 20 dev feature rows.
                    raw_events = list(itertools.islice(raw_event_iter, prefix_length))
                # Record scores returned by the API in request order.
                api_scores_by_sequence = {}
                # Replay every prefix event through the fresh API in order.
                for event in raw_events:
                    # Build the request body with the six event fields plus model.
                    payload = {"model": model, **event}
                    # Send the event to the API score endpoint.
                    response = client.post("/score", json=payload)
                    # Require every prefix request to succeed.
                    self.assertEqual(response.status_code, 200)
                    # Store this event's score under its event sequence.
                    api_scores_by_sequence[int(event["event_sequence"])] = float(
                        response.json()["score"]
                    )
                # Collect API scores in the same row order as the 20 batch rows.
                api_scores = np.asarray(
                    [api_scores_by_sequence[int(key)] for key in event_keys],
                    dtype=float,
                )
                # Compute the maximum absolute difference from batch scores.
                max_abs_diff = float(np.max(np.abs(api_scores - batch_scores)))
                # Require exact parity with zero difference for this model.
                self.assertEqual(
                    max_abs_diff,
                    0.0,
                    msg=f"model {model} max abs score difference was {max_abs_diff}",
                )


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
