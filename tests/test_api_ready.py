# Purpose: Define the failing-first contract for the A25a GET /ready readiness probe in the FastAPI scoring service.
# Inputs: Dummy test-only API and journal keys, isolated temporary SQLite paths, patched environments, forced probe failures, and the already loaded frozen model registry.
# Outputs: Unittest pass/fail results for open readiness access, probe failure 503 behavior, journal disabled/ok checks, zero readiness database writes, and unchanged /health output.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_ready -v
# Used by: the A25a implementation in src/api/app.py and src/api/store.py, plus docs/api.md.

# Use contextlib.closing so sqlite3 inspection connections close before temp cleanup.
import contextlib

# Use os to copy the environment before patch.dict isolates each readiness test.
import os

# Use sqlite3 to count scored_events rows and build a realistic forced probe failure.
import sqlite3

# Use tempfile so every readiness database stays outside repository artifacts.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock.patch and mock.patch.dict for environment isolation and forced probe failures.
from unittest import mock

# Use pathlib to resolve isolated temporary database paths.
from pathlib import Path

# Use FastAPI's TestClient to exercise readiness and health routes over HTTP.
from fastapi.testclient import TestClient

# Import the app factory and module-level app that holds the loaded frozen models.
from src.api import app as app_module

# Import ScoreStore so readiness tests can force its write probe to fail.
from src.api.store import ScoreStore

# Define a dummy API key only inside this test file so no real credential appears anywhere.
DUMMY_API_KEY = "dummy-ready-api-key-not-real"

# Define a dummy journal key only inside this test file for journal-enabled readiness.
DUMMY_JOURNAL_KEY = "dummy-ready-journal-key-not-real"

# Define distinctive exception text to prove readiness errors never leak secrets.
FORCED_PROBE_ERROR = "forced-probe-secret-exception-path-/private/readiness.db"


# Build a patch.dict context that removes inherited API and journal keys for one test.
def _ready_env(api_key=None, journal_key=None):
    # Copy the current environment so unrelated variables remain present.
    env = dict(os.environ)
    # Remove any inherited API key so each test controls auth explicitly.
    env.pop("TRUSTFLOW_API_KEY", None)
    # Remove any inherited journal key so each test controls journal state explicitly.
    env.pop("TRUSTFLOW_JOURNAL_KEY", None)
    # Set the dummy API key only when the test needs auth enabled.
    if api_key is not None:
        # Provide the test-only API key through the documented environment variable.
        env["TRUSTFLOW_API_KEY"] = api_key
    # Set the dummy journal key only when the test needs the journal enabled.
    if journal_key is not None:
        # Provide the test-only journal key through the documented environment variable.
        env["TRUSTFLOW_JOURNAL_KEY"] = journal_key
    # Return the patch.dict context that applies this environment for one block.
    return mock.patch.dict(os.environ, env, clear=True)


# Hold the GET /ready contract tests for the FastAPI scoring service.
class ApiReadyTests(unittest.TestCase):
    # Reuse the frozen model registry already loaded by the module-level app.
    @classmethod
    def setUpClass(cls):
        # Keep model loading out of every isolated readiness app.
        cls.models = app_module.app.state.models

    # Create one readiness app against an isolated temporary database path.
    def _client(self, db_path):
        # Return a TestClient wrapping a fresh app with the shared frozen models.
        return TestClient(
            app_module.create_app(models=self.models, db_path=db_path)
        )

    # Requirement 1: /ready stays open without X-API-Key when API auth is enabled.
    def test_ready_is_open_without_api_key_when_auth_enabled(self):
        # Create an isolated database for this readiness request.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path once.
            db_path = Path(tmp) / "ready-auth.db"
            # Enable API key auth while leaving the journal unset.
            with _ready_env(api_key=DUMMY_API_KEY):
                # Build one fresh app and call /ready without any API key header.
                with self._client(db_path) as client:
                    # Send the open readiness probe with no headers.
                    response = client.get("/ready")
        # Require the readiness probe to succeed despite enabled API auth.
        self.assertEqual(response.status_code, 200, msg=response.text)
        # Require the exact ready response shape and check values.
        self.assertEqual(
            response.json(),
            {
                # Report overall readiness as boolean true.
                "ready": True,
                # Report each readiness check using only allowed status words.
                "checks": {
                    # Models are present in the loaded registry.
                    "models": "ok",
                    # The rollback store probe passed.
                    "store": "ok",
                    # The journal is off because its environment variable is unset.
                    "journal": "disabled",
                },
            },
        )
        # Require the configured dummy API key to stay out of the response body.
        self.assertNotIn(DUMMY_API_KEY, response.text)

    # Requirement 2: a forced probe failure returns 503 without leaking paths or exception text.
    def test_probe_failure_returns_503_without_leaking_path_or_exception_text(self):
        # Create an isolated database for this forced failure.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path once.
            db_path = Path(tmp) / "ready-probe-failure.db"
            # Build a realistic SQLite failure carrying secret-like path and exception text.
            forced_error = sqlite3.OperationalError(FORCED_PROBE_ERROR)
            # Enable both optional features so their key values can be checked for leakage.
            with _ready_env(
                api_key=DUMMY_API_KEY,
                journal_key=DUMMY_JOURNAL_KEY,
            ):
                # Force only the store write probe to raise the prepared failure.
                with mock.patch.object(
                    ScoreStore,
                    "probe_writable",
                    side_effect=forced_error,
                ):
                    # Capture app logs to verify only the exception class is logged.
                    with self.assertLogs("src.api.app", level="WARNING") as captured:
                        # Build a fresh app and request readiness under the forced failure.
                        with self._client(db_path) as client:
                            # Send the readiness probe that must fail safely.
                            response = client.get("/ready")
        # Require a service-unavailable status when any readiness check fails.
        self.assertEqual(response.status_code, 503)
        # Parse the readiness failure body.
        body = response.json()
        # Require ready to be boolean false on failure.
        self.assertIs(body["ready"], False)
        # Require models to remain healthy because both registry entries exist.
        self.assertEqual(body["checks"]["models"], "ok")
        # Require the forced store failure to be reported as fail.
        self.assertEqual(body["checks"]["store"], "fail")
        # Require the journal probe to pass when the same SQLite path is writable.
        self.assertEqual(body["checks"]["journal"], "ok")
        # Require every check value to use only the documented status words.
        for value in body["checks"].values():
            # Check each status word against the allowed set.
            self.assertIn(value, {"ok", "fail", "disabled"})
        # Require the database path not to leak into the response body.
        self.assertNotIn(str(db_path), response.text)
        # Require the database file name not to leak either.
        self.assertNotIn(db_path.name, response.text)
        # Require the forced exception text not to leak into the response body.
        self.assertNotIn(FORCED_PROBE_ERROR, response.text)
        # Require the exception class text not to leak into the HTTP response.
        self.assertNotIn("OperationalError", response.text)
        # Require the configured API key not to appear in the response.
        self.assertNotIn(DUMMY_API_KEY, response.text)
        # Require the configured journal key not to appear in the response.
        self.assertNotIn(DUMMY_JOURNAL_KEY, response.text)
        # Join captured log lines for safe-log assertions.
        logs = "\n".join(captured.output)
        # Require the failure log to identify only the exception class name.
        self.assertIn("OperationalError", logs)
        # Require the exception message not to leak into logs.
        self.assertNotIn(FORCED_PROBE_ERROR, logs)
        # Require the database path not to leak into logs.
        self.assertNotIn(str(db_path), logs)
        # Require the API key not to leak into logs.
        self.assertNotIn(DUMMY_API_KEY, logs)
        # Require the journal key not to leak into logs.
        self.assertNotIn(DUMMY_JOURNAL_KEY, logs)

    # Requirement 3: journal check reports disabled when unset and ok when enabled.
    def test_journal_check_disabled_when_unset_and_ok_when_enabled(self):
        # Create one temporary root for the two independent cases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Check the journal-off case with both optional environment keys unset.
            with _ready_env():
                # Build a fresh app whose journal must stay disabled.
                with self._client(tmp_path / "journal-disabled.db") as client:
                    # Call readiness with the journal environment unset.
                    disabled_response = client.get("/ready")
            # Require the journal-off precedence check to succeed overall.
            self.assertEqual(disabled_response.status_code, 200)
            # Require the journal check to report disabled when the key is unset.
            self.assertEqual(
                disabled_response.json()["checks"]["journal"],
                "disabled",
            )
            # Check the journal-on case using a dummy test-only key.
            with _ready_env(journal_key=DUMMY_JOURNAL_KEY):
                # Build a fresh app whose journal is enabled and probed.
                with self._client(tmp_path / "journal-enabled.db") as client:
                    # Call readiness with the journal environment set.
                    enabled_response = client.get("/ready")
            # Require the journal-enabled readiness probe to succeed.
            self.assertEqual(enabled_response.status_code, 200)
            # Require the journal check to report ok when its probe passes.
            self.assertEqual(
                enabled_response.json()["checks"]["journal"],
                "ok",
            )
            # Require the dummy journal key not to leak into the response.
            self.assertNotIn(DUMMY_JOURNAL_KEY, enabled_response.text)

    # Requirement 4: readiness probes perform zero writes to scored_events.
    def test_ready_writes_zero_rows_to_scored_events(self):
        # Create an isolated database for the no-write readiness call.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path once.
            db_path = Path(tmp) / "ready-no-writes.db"
            # Enable the journal so both SQLite probe paths are exercised.
            with _ready_env(journal_key=DUMMY_JOURNAL_KEY):
                # Build one fresh app and send a successful readiness probe.
                with self._client(db_path) as client:
                    # Call readiness after schema setup has created the SQLite tables.
                    response = client.get("/ready")
                    # Require the readiness call to succeed before counting rows.
                    self.assertEqual(response.status_code, 200, msg=response.text)
            # Inspect the closed database file for row counts left by the probe.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Count aggregate scored-event rows after the readiness call.
                scored_count = connection.execute(
                    "SELECT COUNT(*) FROM scored_events"
                ).fetchone()[0]
                # Count journal event rows to confirm the journal probe wrote nothing.
                journal_count = connection.execute(
                    "SELECT COUNT(*) FROM journal_events"
                ).fetchone()[0]
            # Require the readiness probe to leave scored_events unchanged at zero rows.
            self.assertEqual(scored_count, 0)
            # Require the journal probe to leave journal_events unchanged at zero rows.
            self.assertEqual(journal_count, 0)

    # Requirement 5: /health remains identical to its pre-A25a response.
    def test_health_response_identical_to_before(self):
        # Build the exact documented /health response expected before A25a.
        expected_health = {
            # Keep the existing status marker unchanged.
            "status": "ok",
            # Keep the loaded boolean unchanged.
            "loaded": True,
            # Keep the frozen Model A and Model B display names unchanged.
            "model_names": {
                "a": "Model A XGBoost",
                "b": "Model B logistic",
            },
            # Keep the verified frozen model hashes unchanged.
            "hashes": {
                "a": "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09",
                "b": "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2",
                "b_if": "D5665E697FE31CBC2CB7D33C39697AD532B34BD5D3D1B24E8022C2F93C98762D",
            },
        }
        # Create an isolated database for this health parity check.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path once.
            db_path = Path(tmp) / "ready-health.db"
            # Enable API auth to confirm /health remains open alongside /ready.
            with _ready_env(api_key=DUMMY_API_KEY):
                # Build one fresh app and request health without any key header.
                with self._client(db_path) as client:
                    # Call the unchanged health endpoint.
                    response = client.get("/health")
        # Require the health endpoint to remain successful.
        self.assertEqual(response.status_code, 200)
        # Require the entire health response body to match the pre-A25a shape exactly.
        self.assertEqual(response.json(), expected_health)


# Run the readiness contract directly when invoked as a script.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
