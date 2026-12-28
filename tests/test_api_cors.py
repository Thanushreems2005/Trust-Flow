# Purpose: Define the failing-first contract for A31 opt-in CORS on the FastAPI scoring service.
# Inputs: Dummy test-only API and journal keys defined inside this file, patched TRUSTFLOW_API_KEY, TRUSTFLOW_JOURNAL_KEY, and TRUSTFLOW_CORS_ORIGINS environments, isolated temporary SQLite paths, and the already loaded frozen model registry.
# Outputs: Unittest pass/fail results for CORS-off behavior, allowed-origin preflight without a key, disallowed-origin headers, startup validation of wildcard and malformed origins, protected-route 401 preservation, absent credentials headers, and the single CORS startup log line.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_cors -v
# Used by: the A31 CORS implementation in src/api/cors.py and src/api/app.py, plus docs/api.md and docs/threat-model.md.

# Use os to set and clear CORS, API-key, and journal-key environment variables per test.
import os

# Use tempfile so test databases live outside data/, models/, and repository artifacts.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock.patch.dict to isolate and restore the process environment after each test.
from unittest import mock

# Use pathlib to resolve isolated temporary database paths.
from pathlib import Path

# Use FastAPI's TestClient to exercise HTTP routes and CORS middleware behavior.
from fastapi.testclient import TestClient

# Import the app factory and module-level app holding the already loaded frozen models.
from src.api import app as app_module

# Define a dummy test-only API key so no real credential appears in this file.
DUMMY_API_KEY = "dummy-cors-api-key-not-real"

# Define a dummy test-only journal key so no real credential appears in this file.
DUMMY_JOURNAL_KEY = "dummy-cors-journal-key-not-real"

# Define one allowed test origin using the documented http scheme and an explicit port.
ALLOWED_ORIGIN = "http://localhost:3000"

# Define a second allowed test origin using https so comma-separated parsing is covered.
SECOND_ALLOWED_ORIGIN = "https://demo.example.test"

# Define a disallowed origin that must never receive an allow-origin header.
DISALLOWED_ORIGIN = "http://evil.example.test"


# Clear inherited API and CORS environment variables for one test and restore them on cleanup.
def _clear_api_env(test_case):
    # Patch os.environ so cleanup restores any inherited values after the test.
    patcher = mock.patch.dict(os.environ, {}, clear=False)
    # Apply the environment patch for the duration of the test.
    patcher.start()
    # Register the patch stop as cleanup so failures still restore the environment.
    test_case.addCleanup(patcher.stop)
    # Remove any inherited API key so protected routes start in the documented unset state.
    os.environ.pop("TRUSTFLOW_API_KEY", None)
    # Remove any inherited journal key so tests do not open an inherited journal.
    os.environ.pop("TRUSTFLOW_JOURNAL_KEY", None)
    # Remove any inherited CORS origins so each test opts into CORS explicitly.
    os.environ.pop("TRUSTFLOW_CORS_ORIGINS", None)


# Build one valid six-field scoring request plus model selector accepted by /score.
def _score_payload():
    # Return a deterministic payload with dummy IDs only.
    return {
        # Select Model A for the protected-route check.
        "model": "a",
        # Use the first step and sequence so a fresh app accepts the event.
        "step": 1,
        # Use the first sequence so a fresh app accepts the event.
        "event_sequence": 1,
        # Use a dummy origin account ID inside this test only.
        "nameOrig": "C100001",
        # Use a dummy destination account ID inside this test only.
        "nameDest": "C200001",
        # Use a valid transfer type from the event contract.
        "type": "TRANSFER",
        # Use a valid positive amount from the event contract.
        "amount": 100.0,
    }


# Cover opt-in CORS behavior while preserving the existing API key and open probes.
class ApiCorsTests(unittest.TestCase):
    # Build one class-scoped temporary directory and reuse the already loaded frozen models.
    @classmethod
    def setUpClass(cls):
        # Create a temporary directory for all isolated SQLite databases in this test class.
        cls._temp_dir = tempfile.TemporaryDirectory()
        # Reuse loaded frozen models so tests do not reload or modify model artifacts.
        cls.models = app_module.app.state.models

    # Remove temporary database files after the class finishes.
    @classmethod
    def tearDownClass(cls):
        # Clean up the temporary directory and its SQLite files.
        cls._temp_dir.cleanup()

    # Clear inherited API and CORS environment variables before every test.
    def setUp(self):
        # Restore inherited values after the test and clear all relevant variables during it.
        _clear_api_env(self)

    # Build a fresh app and TestClient with an isolated SQLite path.
    def _make_client(self, name):
        # Allocate one database path so requests cannot share state across test cases.
        db_path = Path(self._temp_dir.name) / f"{name}.db"
        # Create fresh monitors, service state, and store while reusing the frozen models.
        return TestClient(
            app_module.create_app(models=self.models, db_path=db_path)
        )

    # Build preflight headers for one requested origin and method.
    def _preflight_headers(self, origin, method):
        # Return CORS preflight headers requesting the API key and JSON content type headers.
        return {
            # Identify the browser origin to the CORS middleware.
            "Origin": origin,
            # State the protected route method the browser intends to call.
            "Access-Control-Request-Method": method,
            # Request the documented allowed headers for the real call.
            "Access-Control-Request-Headers": "X-API-Key, Content-Type",
        }

    # Requirement 1: unset CORS adds no CORS headers to any response type.
    def test_cors_unset_adds_no_cors_headers(self):
        # Build a fresh app with TRUSTFLOW_CORS_ORIGINS unset and auth disabled.
        with self._make_client("cors-off") as client:
            # Collect simple requests across open and previously protected routes plus preflight.
            responses = [
                # Check the open health endpoint with an Origin header.
                client.get("/health", headers={"Origin": ALLOWED_ORIGIN}),
                # Check the open readiness endpoint with an Origin header.
                client.get("/ready", headers={"Origin": ALLOWED_ORIGIN}),
                # Check the score endpoint with an Origin header and auth disabled.
                client.post(
                    "/score",
                    json=_score_payload(),
                    headers={"Origin": ALLOWED_ORIGIN},
                ),
                # Check the monitor endpoint with an Origin header and auth disabled.
                client.get("/monitor", headers={"Origin": ALLOWED_ORIGIN}),
                # Check the alerts endpoint with an Origin header and auth disabled.
                client.get("/alerts", headers={"Origin": ALLOWED_ORIGIN}),
                # Check that OPTIONS is not treated as an enabled CORS preflight.
                client.options(
                    "/score",
                    headers=self._preflight_headers(ALLOWED_ORIGIN, "POST"),
                ),
            ]
        # Inspect every response for the absence of any Access-Control header.
        for response in responses:
            # Check every response header name case-insensitively.
            for header in response.headers:
                # Require no Access-Control-* header when CORS is unset.
                self.assertFalse(
                    header.lower().startswith("access-control-"),
                    f"{header}={response.headers[header]}",
                )

    # Requirement 2: an allowed origin gets a key-free preflight 200 with required headers.
    def test_allowed_origin_preflight_succeeds_without_key(self):
        # Configure both allowed origins and enable API key authentication.
        os.environ["TRUSTFLOW_CORS_ORIGINS"] = (
            f"{ALLOWED_ORIGIN}, {SECOND_ALLOWED_ORIGIN}"
        )
        # Enable auth so the key-free preflight proves CORS runs before route auth.
        os.environ["TRUSTFLOW_API_KEY"] = DUMMY_API_KEY
        # Build a fresh app under the controlled environment.
        with self._make_client("cors-allowed") as client:
            # Check preflight for every previously protected route and method.
            for path, method in (("/score", "POST"), ("/monitor", "GET"), ("/alerts", "GET")):
                # Send OPTIONS with no X-API-Key header.
                response = client.options(
                    path,
                    headers=self._preflight_headers(ALLOWED_ORIGIN, method),
                )
                # Require the preflight to succeed without the API key.
                self.assertEqual(response.status_code, 200, path)
                # Require the allowed origin to be echoed exactly.
                self.assertEqual(
                    response.headers.get("access-control-allow-origin"),
                    ALLOWED_ORIGIN,
                    path,
                )
                # Read the allowed methods header and require all three configured methods.
                allowed_methods = response.headers.get("access-control-allow-methods", "")
                # Check each configured method appears in the preflight response.
                for expected_method in ("GET", "POST", "OPTIONS"):
                    # Require this method to be advertised.
                    self.assertIn(expected_method, allowed_methods, path)
                # Read the allowed headers header case-insensitively.
                allowed_headers = response.headers.get(
                    "access-control-allow-headers", ""
                ).lower()
                # Require the documented API key header to be allowed.
                self.assertIn("x-api-key", allowed_headers, path)
                # Require the documented JSON content type header to be allowed.
                self.assertIn("content-type", allowed_headers, path)
            # Verify /health stays open without a key while CORS is enabled.
            health = client.get("/health", headers={"Origin": ALLOWED_ORIGIN})
            # Require the open health probe to succeed.
            self.assertEqual(health.status_code, 200)
            # Require the CORS header on the allowed-origin health response.
            self.assertEqual(
                health.headers.get("access-control-allow-origin"), ALLOWED_ORIGIN
            )
            # Verify /ready stays open without a key while CORS is enabled.
            ready = client.get("/ready", headers={"Origin": ALLOWED_ORIGIN})
            # Require the open readiness probe to succeed.
            self.assertEqual(ready.status_code, 200)
            # Require the CORS header on the allowed-origin readiness response.
            self.assertEqual(
                ready.headers.get("access-control-allow-origin"), ALLOWED_ORIGIN
            )

    # Requirement 5: a disallowed origin receives no Access-Control-Allow-Origin header.
    def test_disallowed_origin_gets_no_allow_origin_header(self):
        # Configure one allowed origin while testing a different origin.
        os.environ["TRUSTFLOW_CORS_ORIGINS"] = ALLOWED_ORIGIN
        # Build a fresh app under the controlled environment.
        with self._make_client("cors-disallowed") as client:
            # Send a simple health request from the disallowed origin.
            simple = client.get("/health", headers={"Origin": DISALLOWED_ORIGIN})
            # Send a preflight from the disallowed origin.
            preflight = client.options(
                "/score",
                headers=self._preflight_headers(DISALLOWED_ORIGIN, "POST"),
            )
        # Require the simple request to succeed as an open endpoint.
        self.assertEqual(simple.status_code, 200)
        # Require no allow-origin header for the disallowed simple request.
        self.assertNotIn("access-control-allow-origin", simple.headers)
        # Require the disallowed preflight not to succeed as an allowed origin.
        self.assertEqual(preflight.status_code, 400)
        # Require no allow-origin header for the disallowed preflight.
        self.assertNotIn("access-control-allow-origin", preflight.headers)

    # Requirement 2 (startup): a wildcard origin entry is rejected with a clear error.
    def test_star_origin_rejected_at_startup(self):
        # Check both a bare wildcard and a wildcard mixed into a list.
        for value in ("*", f"{ALLOWED_ORIGIN},*"):
            # Replace the CORS environment value for this validation case.
            os.environ["TRUSTFLOW_CORS_ORIGINS"] = value
            # Require app startup to fail instead of accepting wildcard CORS.
            with self.assertRaises(ValueError) as caught:
                # Build a fresh app so startup validation runs.
                self._make_client("cors-star")
            # Require the error message to name the environment variable.
            self.assertIn("TRUSTFLOW_CORS_ORIGINS", str(caught.exception))
            # Require the error message to explain that "*" is rejected.
            self.assertIn("*", str(caught.exception))

    # Requirement 2 (startup): origins without http:// or https:// are rejected.
    def test_bad_origin_format_rejected_at_startup(self):
        # Check schemes, missing scheme, and missing host cases.
        for value in ("localhost:3000", "ftp://example.test", "http://"):
            # Replace the CORS environment value for this validation case.
            os.environ["TRUSTFLOW_CORS_ORIGINS"] = value
            # Require app startup to fail with a clear validation error.
            with self.assertRaises(ValueError) as caught:
                # Build a fresh app so startup validation runs.
                self._make_client("cors-bad-format")
            # Require the error message to name the environment variable.
            self.assertIn("TRUSTFLOW_CORS_ORIGINS", str(caught.exception))

    # Requirement 4: POST /score from an allowed origin still requires the API key.
    def test_post_score_without_key_from_allowed_origin_still_401(self):
        # Enable CORS for the allowed origin and enable API key authentication.
        os.environ["TRUSTFLOW_CORS_ORIGINS"] = ALLOWED_ORIGIN
        # Configure the dummy API key so /score is protected.
        os.environ["TRUSTFLOW_API_KEY"] = DUMMY_API_KEY
        # Build a fresh app under the controlled environment.
        with self._make_client("cors-auth-required") as client:
            # Send a real /score request from the allowed origin without X-API-Key.
            response = client.post(
                "/score",
                json=_score_payload(),
                headers={"Origin": ALLOWED_ORIGIN},
            )
        # Require authentication to reject the request despite the allowed origin.
        self.assertEqual(response.status_code, 401)
        # Require the CORS header to remain usable by browser JavaScript on the 401 response.
        self.assertEqual(
            response.headers.get("access-control-allow-origin"), ALLOWED_ORIGIN
        )
        # Require the configured key never to appear in the response body.
        self.assertNotIn(DUMMY_API_KEY, response.text)

    # Requirement 3: allow_credentials is False so no credentials header is emitted.
    def test_credentials_header_absent(self):
        # Enable CORS for the allowed origin.
        os.environ["TRUSTFLOW_CORS_ORIGINS"] = ALLOWED_ORIGIN
        # Build a fresh app under the controlled environment.
        with self._make_client("cors-no-credentials") as client:
            # Send a simple request from the allowed origin.
            simple = client.get("/health", headers={"Origin": ALLOWED_ORIGIN})
            # Send a preflight from the allowed origin.
            preflight = client.options(
                "/score",
                headers=self._preflight_headers(ALLOWED_ORIGIN, "POST"),
            )
        # Require the simple response not to advertise credentials support.
        self.assertNotIn("access-control-allow-credentials", simple.headers)
        # Require the preflight response not to advertise credentials support.
        self.assertNotIn("access-control-allow-credentials", preflight.headers)

    # Requirement 6: one startup log line lists origins and never logs keys.
    def test_startup_log_line_lists_origins_without_keys(self):
        # Enable both allowed origins and set dummy API and journal keys.
        os.environ["TRUSTFLOW_CORS_ORIGINS"] = (
            f"{ALLOWED_ORIGIN},{SECOND_ALLOWED_ORIGIN}"
        )
        # Set the dummy API key to prove the startup log never includes key material.
        os.environ["TRUSTFLOW_API_KEY"] = DUMMY_API_KEY
        # Set the dummy journal key to prove the startup log never includes key material.
        os.environ["TRUSTFLOW_JOURNAL_KEY"] = DUMMY_JOURNAL_KEY
        # Capture app logger output during startup.
        with self.assertLogs("src.api.app", level="INFO") as captured:
            # Build a fresh app so the CORS startup line is emitted once.
            with self._make_client("cors-log") as client:
                # Make one request so per-request behavior cannot add another startup line.
                client.get("/health")
        # Collect CORS-specific startup messages from captured records.
        cors_messages = [
            record.getMessage()
            for record in captured.records
            if "CORS" in record.getMessage()
        ]
        # Require exactly one CORS startup log line.
        self.assertEqual(len(cors_messages), 1)
        # Require the first configured origin to be listed.
        self.assertIn(ALLOWED_ORIGIN, cors_messages[0])
        # Require the second configured origin to be listed.
        self.assertIn(SECOND_ALLOWED_ORIGIN, cors_messages[0])
        # Join all captured messages so dummy keys would be found in any record.
        joined_logs = "\n".join(record.getMessage() for record in captured.records)
        # Require the dummy API key never to appear in startup logs.
        self.assertNotIn(DUMMY_API_KEY, joined_logs)
        # Require the dummy journal key never to appear in startup logs.
        self.assertNotIn(DUMMY_JOURNAL_KEY, joined_logs)


# Run the CORS contract directly when invoked as a script.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
