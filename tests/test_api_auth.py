# Purpose: Define the failing-first contract for A23 optional API key authentication on the FastAPI scoring service.
# Inputs: A dummy API key defined inside this test file, isolated temporary SQLite paths, the shared frozen model registry, and process environment values.
# Outputs: Unittest pass/fail results for missing and wrong key 401s, authenticated response parity, open /health, key-unset behavior, the startup warning, and key non-disclosure.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_auth -v
# Used by: the A23 implementation in src/api/auth.py and src/api/app.py, plus docs/api.md.

# Use contextlib to manage the temporary API-key environment and log capture cleanly.
import contextlib

# Use logging to attach a temporary handler that captures every log record during a request block.
import logging

# Use os to set and clear TRUSTFLOW_API_KEY for each behavior under test.
import os

# Use tempfile so test databases live outside data/, models/, and configs/.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Resolve isolated per-test database paths without touching repository artifacts.
from pathlib import Path

# Use FastAPI's TestClient to exercise the HTTP routes as clients do.
from fastapi.testclient import TestClient

# Import the app factory and module-level app holding the already loaded frozen models.
from src.api import app as app_module

# Define a dummy test-only key so no real credential appears in any file.
DUMMY_API_KEY = "dummy-test-api-key-not-real"

# Define a different dummy wrong key so wrong-key responses can be checked without reusing the configured key.
WRONG_DUMMY_KEY = "wrong-dummy-test-key-not-real"


# Build one valid scoring request used for protected-route checks.
def _score_payload():
    # Return a single deterministic request accepted by the existing /score contract.
    return {
        "model": "a",
        "step": 1,
        "event_sequence": 1,
        "nameOrig": "C100001",
        "nameDest": "C200001",
        "type": "TRANSFER",
        "amount": 100.0,
    }


# Temporarily set or clear TRUSTFLOW_API_KEY for one test block.
@contextlib.contextmanager
def _api_key_env(value):
    # Remember whether an inherited key existed so the process environment is restored exactly.
    previous = os.environ.get("TRUSTFLOW_API_KEY")
    # Clear any inherited key before applying this test's requested state.
    os.environ.pop("TRUSTFLOW_API_KEY", None)
    # Set the dummy key only when the test needs authentication enabled.
    if value is not None:
        # Provide the test key through the documented environment variable.
        os.environ["TRUSTFLOW_API_KEY"] = value
    # Yield control while requests run under the controlled environment.
    try:
        # Execute the test body with the requested key state.
        yield
    # Restore the process environment even when an assertion fails.
    finally:
        # Remove the test key before restoring any prior value.
        os.environ.pop("TRUSTFLOW_API_KEY", None)
        # Restore the inherited value only when one existed.
        if previous is not None:
            # Put the original environment value back for later tests.
            os.environ["TRUSTFLOW_API_KEY"] = previous


# Capture formatted log messages emitted through the root logger during a block.
@contextlib.contextmanager
def _capture_logs():
    # Collect every formatted record emitted while the block executes.
    messages = []

    # Create a minimal logging handler that records message text without relying on log levels.
    class _ListHandler(logging.Handler):
        # Emit one formatted record into the shared message list.
        def emit(self, record):
            # Store the rendered record text for leakage checks.
            messages.append(self.format(record))

    # Build the temporary handler and include logger names and levels in captured text.
    handler = _ListHandler()
    # Format records fully so any printed key would be detectable.
    handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    # Attach to the root logger so logs from any API module are captured.
    root_logger = logging.getLogger()
    # Remember the original logger level so capture does not alter later tests.
    previous_level = root_logger.level
    # Lower the root threshold to DEBUG when necessary so all API log records propagate.
    if root_logger.level == logging.NOTSET or root_logger.level > logging.DEBUG:
        # Enable full capture for the lifetime of this block.
        root_logger.setLevel(logging.DEBUG)
    # Register the temporary handler on the root logger.
    root_logger.addHandler(handler)
    # Yield the mutable message list to the test body.
    try:
        # Execute requests and app startup while logs are captured.
        yield messages
    # Always detach the handler and restore the original logging level.
    finally:
        # Remove the temporary handler so later tests do not append to this list.
        root_logger.removeHandler(handler)
        # Restore the root logger threshold exactly.
        root_logger.setLevel(previous_level)


# Cover the API key authentication contract across all protected routes and /health.
class ApiAuthTests(unittest.TestCase):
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

    # Build a fresh app and TestClient with an isolated SQLite path.
    def _make_client(self, name):
        # Allocate one database path so requests cannot share state across test cases.
        db_path = Path(self._temp_dir.name) / f"{name}.db"
        # Create fresh monitors, service state, and store while reusing the frozen models.
        application = app_module.create_app(models=self.models, db_path=db_path)
        # Return a TestClient that calls the fresh application over HTTP.
        return TestClient(application)

    # Send the same request to each protected route with optional headers.
    def _call_protected_routes(self, client, headers):
        # Return responses keyed by route so failures identify the affected endpoint.
        return {
            "/monitor": client.get("/monitor", headers=headers),
            "/alerts": client.get("/alerts", headers=headers),
            "/score": client.post("/score", json=_score_payload(), headers=headers),
        }

    # Requirement 1: when the key is set, all three protected routes reject a missing header.
    def test_key_set_without_header_returns_401_for_all_protected_routes(self):
        # Enable authentication with the dummy key while building and calling the app.
        with _api_key_env(DUMMY_API_KEY):
            # Build a fresh app under the configured key.
            client = self._make_client("missing-header")
            # Call every protected route without an X-API-Key header.
            responses = self._call_protected_routes(client, {})
        # Check each protected route independently.
        for route, response in responses.items():
            # Require HTTP 401 for a missing key on this route.
            self.assertEqual(response.status_code, 401, route)
            # Require the response body never to disclose the configured key.
            self.assertNotIn(DUMMY_API_KEY, response.text, route)

    # Requirement 2: a wrong header value returns 401 on all three protected routes.
    def test_wrong_key_returns_401_for_all_protected_routes(self):
        # Enable authentication and send a different dummy key in the header.
        with _api_key_env(DUMMY_API_KEY):
            # Build a fresh app under the configured key.
            client = self._make_client("wrong-key")
            # Call every protected route with the wrong key.
            responses = self._call_protected_routes(
                client,
                {"X-API-Key": WRONG_DUMMY_KEY},
            )
        # Check each protected route independently.
        for route, response in responses.items():
            # Require HTTP 401 for a wrong key on this route.
            self.assertEqual(response.status_code, 401, route)
            # Require neither configured nor supplied key text in the generic response.
            self.assertNotIn(DUMMY_API_KEY, response.text, route)
            # Check the wrong key is not echoed back either.
            self.assertNotIn(WRONG_DUMMY_KEY, response.text, route)

    # Requirement 3: the right key returns 200 with JSON identical to the no-auth response.
    def test_right_key_returns_identical_json_to_no_auth_response(self):
        # Capture today's no-auth responses from a fresh app with the environment unset.
        with _api_key_env(None):
            # Build a fresh no-auth app for the baseline requests.
            no_auth_client = self._make_client("parity-no-auth")
            # Call all three protected routes without any key.
            no_auth_responses = self._call_protected_routes(no_auth_client, {})
        # Capture authenticated responses from another fresh app with the key set.
        with _api_key_env(DUMMY_API_KEY):
            # Build a fresh auth-enabled app for the same requests.
            auth_client = self._make_client("parity-auth")
            # Send the right header to all three protected routes.
            auth_responses = self._call_protected_routes(
                auth_client,
                {"X-API-Key": DUMMY_API_KEY},
            )
        # Compare each route's authenticated result with its no-auth baseline.
        for route, auth_response in auth_responses.items():
            # Require HTTP 200 for the right key on this route.
            self.assertEqual(auth_response.status_code, 200, route)
            # Require the same successful status as the no-auth baseline.
            self.assertEqual(auth_response.status_code, no_auth_responses[route].status_code, route)
            # Require byte-for-byte identical JSON semantics for the same request.
            self.assertEqual(auth_response.json(), no_auth_responses[route].json(), route)

    # Requirement 4: /health stays open without any key even when authentication is enabled.
    def test_health_remains_open_without_key_when_auth_enabled(self):
        # Enable authentication while calling the health endpoint.
        with _api_key_env(DUMMY_API_KEY):
            # Build a fresh app under the configured key.
            client = self._make_client("health-open")
            # Call /health without an X-API-Key header.
            response = client.get("/health")
        # Require the Docker-compatible health check to stay reachable.
        self.assertEqual(response.status_code, 200)
        # Require the normal health status body.
        self.assertEqual(response.json()["status"], "ok")

    # Requirement 5: when the key is unset, all routes work and startup logs one warning.
    def test_key_unset_keeps_routes_working_and_logs_one_startup_warning(self):
        # Capture auth logger output while creating the app and serving requests.
        with _api_key_env(None):
            # Record warnings from the auth module during startup and requests.
            with self.assertLogs("src.api.auth", level="WARNING") as captured:
                # Build a fresh app with authentication disabled.
                client = self._make_client("auth-disabled")
                # Require /health to keep working with auth disabled.
                health_response = client.get("/health")
                # Call all three protected routes with no key and auth disabled.
                protected_responses = self._call_protected_routes(client, {})
        # Require /health success with authentication disabled.
        self.assertEqual(health_response.status_code, 200)
        # Require every protected route to keep its no-auth success.
        for route, response in protected_responses.items():
            # Require HTTP 200 on this route while auth is disabled.
            self.assertEqual(response.status_code, 200, route)
        # Count startup warning records whose message is exactly the documented text.
        warning_messages = [
            record.getMessage()
            for record in captured.records
            if record.getMessage() == "API auth disabled"
        ]
        # Require exactly one startup warning rather than one warning per request.
        self.assertEqual(len(warning_messages), 1)

    # Requirement 6: the configured key never appears in response bodies or captured logs.
    def test_key_never_appears_in_responses_or_captured_logs(self):
        # Collect response bodies and logs from authenticated, unauthenticated, and wrong-key requests.
        response_bodies = []
        # Capture every log record emitted during app startup and requests.
        with _capture_logs() as captured_logs:
            # Enable authentication with the dummy key for the requests.
            with _api_key_env(DUMMY_API_KEY):
                # Build a fresh auth-enabled app while logs are captured.
                client = self._make_client("no-key-leak")
                # Send missing, wrong, and correct headers to every protected route.
                for headers in (
                    {},
                    {"X-API-Key": WRONG_DUMMY_KEY},
                    {"X-API-Key": DUMMY_API_KEY},
                ):
                    # Collect every response produced under this header style.
                    for response in self._call_protected_routes(client, headers).values():
                        # Store the raw response text for leakage scanning.
                        response_bodies.append(response.text)
                # Include the open health response because it also runs under the configured key.
                response_bodies.append(client.get("/health").text)
            # Also exercise startup with auth disabled so its warning is part of captured logs.
            with _api_key_env(None):
                # Create another app to emit the auth-disabled startup warning.
                self._make_client("no-key-leak-disabled")
        # Require the dummy key to be absent from every captured response body.
        for body in response_bodies:
            # Check one response body at a time.
            self.assertNotIn(DUMMY_API_KEY, body)
        # Join captured logs so the key would be found regardless of which record contained it.
        joined_logs = "\n".join(captured_logs)
        # Require the dummy key to be absent from every captured log message.
        self.assertNotIn(DUMMY_API_KEY, joined_logs)
        # Require the wrong supplied key not to be echoed into logs either.
        self.assertNotIn(WRONG_DUMMY_KEY, joined_logs)


# Run the auth contract directly when invoked as a script.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
