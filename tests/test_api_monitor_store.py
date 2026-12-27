# Purpose: Define the failing-first contract for the A13b API alert-volume monitor, SQLite store, /monitor and /alerts endpoints, and store-failure behavior.
# Inputs: Toy monitor streams, the committed monitor config, temporary SQLite databases, valid toy API payloads, and the already loaded frozen model registry; no test-window rows or data/model writes are used.
# Outputs: Unittest pass/fail results for monitor status transitions, config baselines, store schema and round trip, alert filtering and cap, endpoint shapes, and score survival on store failure.
# How to run: .venv\\Scripts\\python.exe -m unittest tests.test_api_monitor_store -v
# Used by: the A13b implementation in src/api/monitor.py, src/api/store.py, src/api/config.py, src/api/scoring.py, src/api/schemas.py, src/api/app.py, and configs/api_monitor.json.

# Use contextlib.closing so short-lived test SQLite connections close before Windows temp cleanup.
import contextlib

# Use json to inspect the committed monitor config directly.
import json

# Use os to clear inherited API environment variables for each test.
import os

# Use sqlite3 to inspect the temporary database schema and stored flagged values.
import sqlite3

# Use tempfile so every test database lives outside data/, models/, and configs/.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock to make the store raise during a /score request.
from unittest import mock

# Resolve repository and temporary paths without hard-coding machine locations.
from pathlib import Path

# Use FastAPI's TestClient to exercise the app through its HTTP interface.
from fastapi.testclient import TestClient

# Import existing app and config modules for factory and path checks.
from src.api import app as app_module
from src.api import config as config_module

# Resolve the repository root as one level above tests/.
REPO_ROOT = Path(__file__).resolve().parents[1]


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


# Build one valid six-field event payload for endpoint tests.
def _event_payload(model, sequence):
    # Build the six-field event plus the API model selector for a simple TRANSFER event.
    return {
        "model": model,
        "step": int(sequence),
        "event_sequence": int(sequence),
        "nameOrig": f"C{800000 + int(sequence)}",
        "nameDest": f"C{900000 + int(sequence)}",
        "type": "TRANSFER",
        "amount": 100.0,
    }


# Feed a toy monitor stream with the requested total events and flagged count.
def _feed_events(monitor, total_events, flagged_count):
    # Validate the toy counts before feeding the stream.
    if flagged_count < 0 or flagged_count > total_events:
        # Reject impossible toy stream counts.
        raise ValueError("flagged_count must be between zero and total_events")
    # Feed all non-flagged events first to keep toy streams deterministic.
    for _ in range(total_events - flagged_count):
        # Record one non-alert event.
        monitor.record(False)
    # Feed the requested flagged events after the non-flagged events.
    for _ in range(flagged_count):
        # Record one alert event.
        monitor.record(True)


# Cover monitor status transitions, rolling window behavior, and fallback flag rules.
class MonitorTests(unittest.TestCase):
    # Clear inherited API env vars before each monitor test so shell state cannot change behavior.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require WARMING_UP, OK, LOW, HIGH, and fallback_recommended to follow the documented rule.
    def test_status_transitions_on_toy_streams(self):
        # Import the monitor module under test inside the test so the red run reports the missing implementation.
        from src.api.monitor import AlertMonitor

        # Use a toy baseline of 0.10 so LOW is below 0.05 and HIGH is above 0.20.
        baseline_rate = 0.10
        # Build a fresh toy monitor with the default 1000-event window and 200-event warm-up threshold.
        monitor = AlertMonitor(baseline_rate=baseline_rate)
        # Check the initial empty snapshot.
        initial = monitor.snapshot()
        # Require the empty stream to be WARMING_UP.
        self.assertEqual(initial["status"], "WARMING_UP")
        # Require zero observed events in the empty window.
        self.assertEqual(initial["window_size"], 0)
        # Require zero alert rate for the empty window.
        self.assertEqual(initial["alert_rate"], 0.0)
        # Require no fallback recommendation while warming up.
        self.assertFalse(initial["fallback_recommended"])
        # Feed 199 events so the stream stays below the 200-event warm-up threshold.
        _feed_events(monitor, 199, 0)
        # Require the stream to remain WARMING_UP below 200 events.
        self.assertEqual(monitor.snapshot()["status"], "WARMING_UP")
        # Add one event to reach exactly 200 events with zero flagged events.
        monitor.record(False)
        # With rate 0.0 below 0.05, the 200-event stream must be LOW.
        low_snapshot = monitor.snapshot()
        # Require LOW status at 200 events with zero alert rate.
        self.assertEqual(low_snapshot["status"], "LOW")
        # Require no fallback recommendation for LOW.
        self.assertFalse(low_snapshot["fallback_recommended"])
        # Require the baseline and count to be reported from the monitor.
        self.assertEqual(low_snapshot["baseline_rate"], baseline_rate)
        # Require the observed window size to equal the 200 fed events.
        self.assertEqual(low_snapshot["window_size"], 200)

        # Build a fresh monitor for the exact lower boundary 0.5x baseline = 0.05.
        boundary_monitor = AlertMonitor(baseline_rate=baseline_rate)
        # Feed 200 events with exactly 10 flagged events for rate 0.05.
        _feed_events(boundary_monitor, 200, 10)
        # Require the exact 0.5x boundary to remain OK because LOW is strictly below the boundary.
        self.assertEqual(boundary_monitor.snapshot()["status"], "OK")
        # Require the alert rate to equal 10 / 200.
        self.assertAlmostEqual(boundary_monitor.snapshot()["alert_rate"], 0.05, places=12)

        # Build a fresh monitor for an OK stream inside the 0.5x-2x band.
        ok_monitor = AlertMonitor(baseline_rate=baseline_rate)
        # Feed 200 events with 15 flagged events for rate 0.075.
        _feed_events(ok_monitor, 200, 15)
        # Require the in-band rate to be OK.
        self.assertEqual(ok_monitor.snapshot()["status"], "OK")
        # Require no fallback recommendation for OK.
        self.assertFalse(ok_monitor.snapshot()["fallback_recommended"])

        # Build a fresh monitor for the exact upper boundary 2x baseline = 0.20.
        upper_monitor = AlertMonitor(baseline_rate=baseline_rate)
        # Feed 200 events with exactly 40 flagged events for rate 0.20.
        _feed_events(upper_monitor, 200, 40)
        # Require the exact 2x boundary to remain OK because HIGH is strictly above the boundary.
        self.assertEqual(upper_monitor.snapshot()["status"], "OK")

        # Build a fresh monitor for a HIGH stream above 2x baseline.
        high_monitor = AlertMonitor(baseline_rate=baseline_rate)
        # Feed 200 events with 41 flagged events for rate 0.205.
        _feed_events(high_monitor, 200, 41)
        # Capture the HIGH snapshot.
        high_snapshot = high_monitor.snapshot()
        # Require the above-band rate to be HIGH.
        self.assertEqual(high_snapshot["status"], "HIGH")
        # Require fallback_recommended to be true only for HIGH.
        self.assertTrue(high_snapshot["fallback_recommended"])
        # Require the reported alert rate to equal 41 / 200.
        self.assertAlmostEqual(high_snapshot["alert_rate"], 0.205, places=12)
        # Require the reported window size to equal 200.
        self.assertEqual(high_snapshot["window_size"], 200)

    # Require the monitor deque to retain only the last 1000 scored events.
    def test_rolling_window_keeps_last_1000_events(self):
        # Import the monitor class under test.
        from src.api.monitor import AlertMonitor

        # Build a monitor with the frozen 1000-event deque length.
        monitor = AlertMonitor(baseline_rate=0.10)
        # Feed 1000 non-flagged events to fill the window.
        _feed_events(monitor, 1000, 0)
        # Require the filled window to report LOW with size 1000.
        self.assertEqual(monitor.snapshot()["window_size"], 1000)
        # Feed 1000 flagged events to evict all old non-flagged events.
        for _ in range(1000):
            # Record one flagged event.
            monitor.record(True)
        # Capture the rolled snapshot.
        rolled = monitor.snapshot()
        # Require the window size to remain capped at 1000.
        self.assertEqual(rolled["window_size"], 1000)
        # Require the alert rate to reflect only the last 1000 flagged events.
        self.assertEqual(rolled["alert_rate"], 1.0)
        # Require the high rate to be HIGH with fallback recommended.
        self.assertEqual(rolled["status"], "HIGH")
        # Require the recommendation flag to match HIGH.
        self.assertTrue(rolled["fallback_recommended"])

    # Require monitor baselines to be loaded from the committed DEV-only config.
    def test_baseline_rates_are_read_from_config(self):
        # Load the monitor config through the service config loader.
        loaded = config_module.load_monitor_config()
        # Read the committed JSON directly to compare scalar values.
        raw = json.loads(
            (REPO_ROOT / "configs" / "api_monitor.json").read_text(encoding="utf-8")
        )
        # Require the loader to return the committed config unchanged.
        self.assertEqual(loaded, raw)
        # Require a non-empty source note documenting the DEV-only origin.
        self.assertTrue(str(raw["source_note"]).strip())
        # Require the Model A baseline to equal the DEV alert count and DEV scored count.
        self.assertEqual(raw["models"]["a"]["n_alerts"], 1218)
        # Require the Model A scored denominator to equal the recorded validation rows.
        self.assertEqual(raw["models"]["a"]["n_scored"], 86155)
        # Require the Model A baseline rate to equal 1218 / 86155.
        self.assertEqual(raw["models"]["a"]["baseline_rate"], 1218 / 86155)
        # Require the Model B baseline to equal the DEV alert count and DEV scored count.
        self.assertEqual(raw["models"]["b"]["n_alerts"], 300)
        # Require the Model B scored denominator to equal the recorded dev OOF rows.
        self.assertEqual(raw["models"]["b"]["n_scored"], 110016)
        # Require the Model B baseline rate to equal 300 / 110016.
        self.assertEqual(raw["models"]["b"]["baseline_rate"], 300 / 110016)
        # Build per-model monitors from the loaded config.
        from src.api.monitor import build_monitors

        # Build the monitor mapping through the implementation helper.
        monitors = build_monitors(loaded)
        # Require one monitor for each model key in fixed order.
        self.assertEqual(list(monitors), ["a", "b"])
        # Require each monitor snapshot baseline to match the config baseline exactly.
        self.assertEqual(monitors["a"].snapshot()["baseline_rate"], 1218 / 86155)
        # Require the Model B monitor baseline to match the config baseline exactly.
        self.assertEqual(monitors["b"].snapshot()["baseline_rate"], 300 / 110016)


# Cover SQLite store schema, round trip, and alert filtering behavior.
class StoreTests(unittest.TestCase):
    # Clear inherited API env vars before each store test so shell state cannot change behavior.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require the table to have exactly the allowed columns and round-trip inserted rows.
    def test_store_round_trip_and_no_raw_id_columns(self):
        # Import the store class under test.
        from src.api.store import ScoreStore

        # Create a temporary directory for an isolated database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary database path.
            db_path = Path(tmp) / "trustflow-test.db"
            # Open the store and create the table on startup.
            store = ScoreStore(db_path)
            # Inspect the created table columns directly through sqlite3.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Read PRAGMA table_info rows to verify the exact schema.
                columns = [row[1] for row in connection.execute("PRAGMA table_info(scored_events)")]
            # Require exactly the eight documented columns in order.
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
            # Require no raw account-id or input-field columns to exist.
            forbidden = {"nameorig", "namedest", "amount", "step", "event_sequence", "type"}
            # Require the lowercase schema column set to avoid all forbidden input names.
            self.assertTrue(forbidden.isdisjoint({name.lower() for name in columns}))
            # Insert a HOLD alert row into the store.
            hold_id = store.insert_scored_event(
                model="a",
                scored_at="2026-01-01T00:00:00+00:00",
                score=0.99,
                tier="HOLD",
                flagged=True,
            )
            # Insert a VERIFY alert row after the HOLD row.
            verify_id = store.insert_scored_event(
                model="b",
                scored_at="2026-01-01T00:00:01+00:00",
                score=0.98,
                tier="VERIFY",
                flagged=True,
            )
            # Insert an ALLOW non-alert row after the VERIFY row.
            allow_id = store.insert_scored_event(
                model="a",
                scored_at="2026-01-01T00:00:02+00:00",
                score=0.10,
                tier="ALLOW",
                flagged=False,
            )
            # Require auto-increment ids in insertion order.
            self.assertEqual((hold_id, verify_id, allow_id), (1, 2, 3))
            # Read the recent alerts without a tier filter.
            alerts = store.list_alerts(limit=10)
            # Require only the two flagged alert rows to be returned.
            self.assertEqual(len(alerts), 2)
            # Require newest-first id order.
            self.assertEqual([row["id"] for row in alerts], [verify_id, hold_id])
            # Require each alert to have exactly the five public fields.
            self.assertEqual(
                set(alerts[0]),
                {"id", "model", "scored_at", "score", "tier"},
            )
            # Require the HOLD tier filter to keep only the HOLD alert.
            hold_alerts = store.list_alerts(limit=10, tier="HOLD")
            # Check the filtered row id and tier.
            self.assertEqual(len(hold_alerts), 1)
            # Require the filtered row to be the inserted HOLD alert.
            self.assertEqual(hold_alerts[0]["id"], hold_id)
            # Check the stored flagged values directly in SQLite.
            with contextlib.closing(sqlite3.connect(db_path)) as connection:
                # Read all stored rows ordered by id.
                raw_rows = connection.execute(
                    "SELECT id, tier, flagged FROM scored_events ORDER BY id"
                ).fetchall()
            # Require all three rows to retain their tier and flagged values.
            self.assertEqual(
                raw_rows,
                [(1, "HOLD", 1), (2, "VERIFY", 1), (3, "ALLOW", 0)],
            )

    # Require /alerts to filter tiers, cap limit at 200, and reject invalid tiers with 422.
    def test_alerts_filter_and_limit_cap_through_api(self):
        # Create a temporary directory for an isolated app database.
        with tempfile.TemporaryDirectory() as tmp:
            # Build a fresh app with isolated store state and the already loaded models.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "alerts-api.db",
            )
            # Wrap the fresh app in a TestClient for HTTP checks.
            with TestClient(fresh_app) as client:
                # Access the isolated store backing this fresh app.
                store = fresh_app.state.store
                # Insert 205 alternating HOLD and VERIFY flagged alerts.
                for index in range(205):
                    # Choose HOLD for even indices and VERIFY for odd indices.
                    tier = "HOLD" if index % 2 == 0 else "VERIFY"
                    # Insert one flagged alert row with increasing timestamps.
                    store.insert_scored_event(
                        model="a" if index % 2 == 0 else "b",
                        scored_at=f"2026-01-01T00:{index // 60:02d}:{index % 60:02d}+00:00",
                        score=0.995 if tier == "HOLD" else 0.985,
                        tier=tier,
                        flagged=True,
                    )
                # Insert a newer non-flagged ALLOW row that /alerts must exclude.
                store.insert_scored_event(
                    model="a",
                    scored_at="2026-01-02T00:00:00+00:00",
                    score=0.10,
                    tier="ALLOW",
                    flagged=False,
                )
                # Request more than the cap so the endpoint must cap at 200.
                capped = client.get("/alerts", params={"limit": 500})
                # Require a successful capped response.
                self.assertEqual(capped.status_code, 200)
                # Parse the capped alert list.
                capped_body = capped.json()
                # Require exactly the 200-row cap when 205 alerts exist.
                self.assertEqual(len(capped_body), 200)
                # Require the newest stored alert id 205 to be first and the ALLOW row excluded.
                self.assertEqual(capped_body[0]["id"], 205)
                # Require each alert row to have exactly the five public fields.
                self.assertEqual(
                    set(capped_body[0]),
                    {"id", "model", "scored_at", "score", "tier"},
                )
                # Require default limit 50 to be applied when limit is omitted.
                default_response = client.get("/alerts")
                # Require a successful default request.
                self.assertEqual(default_response.status_code, 200)
                # Require exactly 50 rows for the default limit.
                self.assertEqual(len(default_response.json()), 50)
                # Request the two newest HOLD alerts.
                hold_response = client.get("/alerts", params={"limit": 2, "tier": "HOLD"})
                # Require a successful HOLD-filtered response.
                self.assertEqual(hold_response.status_code, 200)
                # Parse the filtered HOLD rows.
                hold_rows = hold_response.json()
                # Require exactly two HOLD rows.
                self.assertEqual(len(hold_rows), 2)
                # Require every returned row to have the HOLD tier.
                self.assertTrue(all(row["tier"] == "HOLD" for row in hold_rows))
                # Require newest-first ordering among HOLD rows (ids 205, 203).
                self.assertEqual([row["id"] for row in hold_rows], [205, 203])
                # Request the one newest VERIFY alert.
                verify_response = client.get("/alerts", params={"limit": 1, "tier": "VERIFY"})
                # Require a successful VERIFY-filtered response.
                self.assertEqual(verify_response.status_code, 200)
                # Parse the filtered VERIFY rows.
                verify_rows = verify_response.json()
                # Require exactly one VERIFY row.
                self.assertEqual(len(verify_rows), 1)
                # Require the newest VERIFY alert id 204.
                self.assertEqual(verify_rows[0]["id"], 204)
                # Request an unknown tier label.
                bad_tier = client.get("/alerts", params={"tier": "BOGUS"})
                # Require 422 for an invalid tier parameter.
                self.assertEqual(bad_tier.status_code, 422)
                # Require no traceback text in the invalid-tier response.
                self.assertNotIn("Traceback", bad_tier.text)
                # Request the ALLOW tier which is not an alert filter option.
                allow_tier = client.get("/alerts", params={"tier": "ALLOW"})
                # Require 422 for the unsupported ALLOW filter.
                self.assertEqual(allow_tier.status_code, 422)
                # Require no traceback text in the unsupported-filter response.
                self.assertNotIn("Traceback", allow_tier.text)


# Cover endpoint integration and store-failure resilience.
class EndpointTests(unittest.TestCase):
    # Clear inherited API env vars before each endpoint test so shell state cannot change responses.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require /monitor to report the documented per-model fields and update after /score.
    def test_monitor_endpoint_shape_and_updates_on_score(self):
        # Create a temporary directory for an isolated app database.
        with tempfile.TemporaryDirectory() as tmp:
            # Build a fresh app with isolated store and monitor state.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "monitor-api.db",
            )
            # Wrap the fresh app in a TestClient.
            with TestClient(fresh_app) as client:
                # Call the monitor endpoint before any scored event.
                response = client.get("/monitor")
                # Require a successful monitor response.
                self.assertEqual(response.status_code, 200)
                # Parse the monitor response body.
                body = response.json()
                # Require exactly the two model keys.
                self.assertEqual(set(body), {"a", "b"})
                # Load the monitor config for expected baselines.
                monitor_config = config_module.load_monitor_config()
                # Check every per-model monitor field and initial value.
                for model_key in ("a", "b"):
                    # Read the model snapshot.
                    snapshot = body[model_key]
                    # Require the five logistic monitor fields plus Model B shadow stats.
                    expected_fields = {
                        "status",
                        "alert_rate",
                        "baseline_rate",
                        "window_size",
                        "fallback_recommended",
                    }
                    # Add the separate shadow object only for Model B.
                    if model_key == "b":
                        # Include the shadow monitor snapshot.
                        expected_fields.add("shadow")
                    # Require exactly the documented monitor fields for this model.
                    self.assertEqual(set(snapshot), expected_fields)
                    # Require the empty stream to be WARMING_UP.
                    self.assertEqual(snapshot["status"], "WARMING_UP")
                    # Require zero alert rate initially.
                    self.assertEqual(snapshot["alert_rate"], 0.0)
                    # Require the config baseline to be reported.
                    self.assertEqual(
                        snapshot["baseline_rate"],
                        monitor_config["models"][model_key]["baseline_rate"],
                    )
                    # Require zero observed events initially.
                    self.assertEqual(snapshot["window_size"], 0)
                    # Require no fallback recommendation initially.
                    self.assertFalse(snapshot["fallback_recommended"])
                    # Check the separate Model B shadow snapshot when present.
                    if model_key == "b":
                        # Require exactly the four shadow monitor fields.
                        self.assertEqual(
                            set(snapshot["shadow"]),
                            {"status", "alert_rate", "baseline_rate", "window_size"},
                        )
                        # Require zero shadow events initially.
                        self.assertEqual(snapshot["shadow"]["window_size"], 0)
                # Score one valid event for model a.
                score_response = client.post("/score", json=_event_payload("a", 1))
                # Require the score request to succeed.
                self.assertEqual(score_response.status_code, 200)
                # Require the score response to preserve the five-field shape.
                self.assertEqual(
                    set(score_response.json()),
                    {"score", "threshold", "flagged", "tier", "top3_reasons"},
                )
                # Call the monitor endpoint after scoring one event.
                updated = client.get("/monitor").json()
                # Require the scored model stream to report one observed event.
                self.assertEqual(updated["a"]["window_size"], 1)
                # Require the other model stream to remain empty.
                self.assertEqual(updated["b"]["window_size"], 0)
                # Require the score write to persist one row in the store.
                alert_rows = fresh_app.state.store.list_alerts(limit=10)
                # Require no alert for a likely ALLOW score unless the toy score is flagged.
                self.assertIn(len(alert_rows), (0, 1))
                # Inspect the raw stored row count directly through SQLite.
                with contextlib.closing(sqlite3.connect(Path(tmp) / "monitor-api.db")) as connection:
                    # Count all scored_events rows including ALLOW rows.
                    total_rows = connection.execute(
                        "SELECT COUNT(*) FROM scored_events"
                    ).fetchone()[0]
                    # Read the stored model key for the scored event.
                    stored_model = connection.execute(
                        "SELECT model FROM scored_events"
                    ).fetchone()[0]
                # Require exactly one scored event row after one /score request.
                self.assertEqual(total_rows, 1)
                # Require the stored model key to be lowercase a.
                self.assertEqual(stored_model, "a")

    # Require /score to keep working and update the monitor when the SQLite write raises.
    def test_score_survives_store_failure_and_logs_error(self):
        # Create a temporary directory for an isolated app database.
        with tempfile.TemporaryDirectory() as tmp:
            # Build a fresh app with isolated store and monitor state.
            fresh_app = app_module.create_app(
                models=app_module.app.state.models,
                db_path=Path(tmp) / "failing-store.db",
            )
            # Wrap the fresh app in a TestClient.
            with TestClient(fresh_app) as client:
                # Patch the isolated store insert method to raise a simulated disk error.
                with mock.patch.object(
                    fresh_app.state.store,
                    "insert_scored_event",
                    side_effect=RuntimeError("simulated sqlite failure"),
                ):
                    # Require the failure to be logged and run the score request under log capture.
                    with self.assertLogs(level="ERROR") as captured:
                        # Send one valid event while the store is failing.
                        response = client.post("/score", json=_event_payload("b", 1))
                # Require the score response to still return 200.
                self.assertEqual(response.status_code, 200)
                # Require no traceback text in the response body.
                self.assertNotIn("Traceback", response.text)
                # Require the five logistic fields plus the Model B shadow watchdog.
                self.assertEqual(
                    set(response.json()),
                    {
                        "score",
                        "threshold",
                        "flagged",
                        "tier",
                        "top3_reasons",
                        "watchdog",
                    },
                )
                # Require the log output to contain the simulated store failure.
                self.assertTrue(
                    any("simulated sqlite failure" in line for line in captured.output)
                )
                # Require the monitor to update even though the store failed.
                monitor_response = client.get("/monitor")
                # Require the monitor endpoint to succeed.
                self.assertEqual(monitor_response.status_code, 200)
                # Require one observed event for model b after the failed write.
                self.assertEqual(monitor_response.json()["b"]["window_size"], 1)
                # Require no rows to have been persisted by the failed write.
                with contextlib.closing(sqlite3.connect(Path(tmp) / "failing-store.db")) as connection:
                    # Count all scored_events rows after the failed write.
                    total_rows = connection.execute(
                        "SELECT COUNT(*) FROM scored_events"
                    ).fetchone()[0]
                # Require the failed store write to leave zero persisted rows.
                self.assertEqual(total_rows, 0)


# Cover config-derived default paths and static Docker ignore contract.
class ConfigAndProcessTests(unittest.TestCase):
    # Clear inherited API env vars before each config test so shell state cannot change behavior.
    def setUp(self):
        # Restore inherited values after the test and clear both API keys during it.
        _clear_api_env(self)

    # Require the default SQLite path and monitor config source note to come from config.
    def test_database_path_and_monitor_config_defaults(self):
        # Load the committed monitor config through the config module.
        monitor_config = config_module.load_monitor_config()
        # Require the config database path to point at the ignored artifacts/api location.
        self.assertEqual(
            monitor_config["database_path"],
            "artifacts/api/trustflow.db",
        )
        # Require the resolved default database path to equal the repository default.
        self.assertEqual(
            config_module.get_database_path(monitor_config),
            REPO_ROOT / "artifacts" / "api" / "trustflow.db",
        )
        # Read the repository .gitignore text.
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        # Require the API artifact directory to be ignored.
        self.assertIn("/artifacts/api/", gitignore)
        # Require the Dockerfile and .dockerignore to exist.
        self.assertTrue((REPO_ROOT / "Dockerfile").exists())
        # Require the Docker ignore file to exist.
        self.assertTrue((REPO_ROOT / ".dockerignore").exists())


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()

