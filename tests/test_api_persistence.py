# Purpose: Define the failing-first contract for opt-in EventJournal wiring in the FastAPI scoring service.
# Inputs: Temporary SQLite paths, deterministic six-field fixtures, patched TRUSTFLOW_JOURNAL_KEY environments, and the already loaded frozen model registry.
# Outputs: Unittest pass/fail results for restart score parity, sequence guards, journal write failures, engine-rejected replay rows, startup journal errors, raw-ID absence, and journal-off behavior.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_persistence -v
# Used by: the A24c implementation in src/api/scoring.py and src/api/app.py.

# Use contextlib.closing so direct sqlite3 inspection connections close before temp cleanup.
import contextlib

# Use os to copy the environment before patch.dict applies per-test values.
import os

# Use sqlite3 to inspect tables and inject journal write failures or corruption.
import sqlite3

# Use tempfile so every test database stays outside repository artifacts.
import tempfile

# Use unittest for the repository test style.
import unittest

# Use mock.patch.dict as the required per-test environment mechanism.
from unittest import mock

# Use pathlib to resolve isolated temporary database paths.
from pathlib import Path

# Use FastAPI's TestClient to exercise the app through HTTP.
from fastapi.testclient import TestClient

# Import the app factory and module-level app that holds the loaded frozen models.
from src.api import app as app_module

# Import the startup journal error types asserted by persistence tests.
from src.api.journal import (
    # Import the malformed-row startup error.
    JournalCorruptError,
    # Import the wrong-key startup error.
    JournalKeyMismatch,
    # Import the unsupported-version startup error.
    JournalVersionError,
)

# Use a fixed non-empty key for normal journal-enabled tests.
JOURNAL_KEY = "a24c-test-journal-key-0123456789"

# Record the number of events accepted before the simulated restart.
N_EVENTS = 30

# Record the number of events accepted after the simulated restart.
M_EVENTS = 20

# Use the full parity fixture length for control and restarted runs.
TOTAL_EVENTS = N_EVENTS + M_EVENTS

# Record the pre-restart event count for the long-horizon parity test.
N_LONG = 300

# Record the post-restart event count for the long-horizon parity test.
M_LONG = 100

# Use all long-horizon events for the no-journal control run.
TOTAL_LONG = N_LONG + M_LONG


# Build a patch.dict context that removes API auth and controls the journal key.
def _journal_env(journal_key=None):
    # Copy the current environment so unrelated variables remain present.
    env = dict(os.environ)
    # Remove any inherited journal key so unset behavior is explicit.
    env.pop("TRUSTFLOW_JOURNAL_KEY", None)
    # Remove any inherited API key so test requests do not require a header.
    env.pop("TRUSTFLOW_API_KEY", None)
    # Add the requested key only when a non-None value was supplied.
    if journal_key is not None:
        # Set the journal key to the requested value, including an explicit empty string.
        env["TRUSTFLOW_JOURNAL_KEY"] = journal_key
    # Return the patch.dict context that replaces the environment for one test block.
    return mock.patch.dict(os.environ, env, clear=True)


# Build a deterministic fixture with repeats, same-step events, step boundaries, and C/M IDs.
def _fixture_events(total=TOTAL_EVENTS):
    # Reuse three senders including a PaySim-style merchant sender prefix.
    senders = ("C100001", "C100002", "M900001")
    # Reuse three recipients including a PaySim-style merchant recipient prefix.
    recipients = ("C200001", "M200002", "C200003")
    # Cycle through valid transaction types without introducing unknown values.
    tx_types = ("TRANSFER", "PAYMENT", "CASH_OUT")
    # Collect the ordered six-field events.
    events = []
    # Build the requested number of ordered events.
    for index in range(total):
        # Group three events per step to exercise same-step state and step boundaries.
        step = 1 + index // 3
        # Append one valid six-field event with deterministic repeated identities.
        events.append(
            {
                # Store the non-decreasing group step.
                "step": step,
                # Use a strictly increasing sequence starting at zero.
                "event_sequence": index,
                # Repeat senders across steps while including both C and M prefixes.
                "nameOrig": senders[index % len(senders)],
                # Repeat recipients across events and steps, including both prefixes.
                "nameDest": recipients[(index // 2) % len(recipients)],
                # Assign a frozen transaction type in rotation.
                "type": tx_types[index % len(tx_types)],
                # Assign a deterministic non-negative floating amount.
                "amount": float(10.0 + index * 3.25),
            }
        )
    # Return the ordered event list.
    return events


# Build a long deterministic fixture with one distinct step per event and repeated C/M accounts.
def _long_horizon_events(total=TOTAL_LONG):
    # Alternate C and M prefixes across 12 repeated senders.
    senders = tuple(
        # Build each sender with a prefix chosen by index parity.
        ("M" if index % 2 else "C") + f"LONGORIG{index:02d}"
        # Cover all 12 distinct sender accounts.
        for index in range(12)
    )
    # Mix C and M prefixes across 12 repeated recipients.
    recipients = tuple(
        # Build each recipient with an M prefix on every third index.
        ("M" if index % 3 == 0 else "C") + f"LONGDEST{index:02d}"
        # Cover all 12 distinct recipient accounts.
        for index in range(12)
    )
    # Cycle through all three transaction types used by the existing fixture.
    tx_types = ("TRANSFER", "PAYMENT", "CASH_OUT")
    # Collect events in strictly increasing sequence order.
    events = []
    # Build exactly total events with unique steps.
    for index in range(total):
        # Assign one unique step per event so 400 steps exceed the 168-step window.
        step = 1 + index
        # Append one six-field event with deterministic rotated accounts and varying amount.
        events.append(
            {
                # Store the strictly increasing step.
                "step": step,
                # Store the strictly increasing event sequence starting at zero.
                "event_sequence": index,
                # Repeat one of 12 senders across the stream.
                "nameOrig": senders[index % len(senders)],
                # Rotate recipients by a co-prime stride to vary sender-recipient pairs.
                "nameDest": recipients[(index * 5) % len(recipients)],
                # Rotate through the valid transaction types.
                "type": tx_types[index % len(tx_types)],
                # Vary non-negative amounts while keeping them deterministic.
                "amount": float(25.0 + index * 1.75),
            }
        )
    # Return the ordered long-horizon fixture.
    return events


# Send one six-field event plus the model selector through the /score endpoint.
def _post_event(client, model, event):
    # Return the raw response so tests can assert status codes and bodies.
    return client.post("/score", json={"model": model, **event})


# Hold all API EventJournal wiring tests.
class ApiPersistenceTests(unittest.TestCase):
    # Load the frozen model registry once for all temporary app instances.
    @classmethod
    def setUpClass(cls):
        # Reuse the registry already loaded by the module-level app.
        cls.models = app_module.app.state.models

    # Send events in order and require every response to be a successful score.
    def _score_events(self, client, model, events):
        # Collect parsed JSON bodies in request order.
        responses = []
        # Walk every event in the supplied order.
        for event in events:
            # Send one event through /score.
            response = _post_event(client, model, event)
            # Require success and include the response text on failure.
            self.assertEqual(response.status_code, 200, msg=response.text)
            # Store the parsed score response body.
            responses.append(response.json())
        # Return all parsed responses in order.
        return responses

    # Run a no-journal control app over every event for both models.
    def _control_scores(self, db_path, events):
        # Open the journal-off environment for the control run.
        with _journal_env():
            # Create and close a temporary control app around its TestClient.
            with TestClient(
                app_module.create_app(models=self.models, db_path=db_path)
            ) as client:
                # Return per-model responses collected for all events.
                return {
                    # Collect Model A control responses.
                    "a": self._score_events(client, "a", events),
                    # Collect Model B control responses.
                    "b": self._score_events(client, "b", events),
                }

    # Run both models over one event slice in a fresh temporary app.
    def _score_slice(self, db_path, events):
        # Open one fresh app against the supplied journal database.
        with TestClient(
            app_module.create_app(models=self.models, db_path=db_path)
        ) as client:
            # Return per-model responses for this app lifetime.
            return {
                # Score Model A for the requested event slice.
                "a": self._score_events(client, "a", events),
                # Score Model B for the requested event slice.
                "b": self._score_events(client, "b", events),
            }

    # Assert identical score, tier, and flag values across two response lists.
    def _assert_score_parity(self, actual, expected):
        # Require one response for every fixture event.
        self.assertEqual(len(actual), len(expected))
        # Collect every absolute score difference as a float.
        differences = [
            # Compare each score as floats without tolerance.
            abs(float(got["score"]) - float(want["score"]))
            # Match actual and expected responses by event order.
            for got, want in zip(actual, expected)
        ]
        # Require zero maximum absolute score difference when responses exist.
        max_abs_diff = max(differences, default=0.0)
        # Require exact zero difference for every score.
        self.assertEqual(max_abs_diff, 0.0, msg=f"max abs diff was {max_abs_diff}")
        # Compare tier and flag fields for every event.
        for got, want in zip(actual, expected):
            # Require exactly matching tier labels.
            self.assertEqual(got["tier"], want["tier"])
            # Require exactly matching boolean flags.
            self.assertEqual(got["flagged"], want["flagged"])

    # Test 1: restart parity holds for both models across all N+M events.
    def test_restart_parity_both_models(self):
        # Build the deterministic N+M fixture with repeated identities and step changes.
        events = _fixture_events()
        # Create an isolated directory for the control and journal databases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Run the uninterrupted no-journal control over all N+M events.
            control = self._control_scores(tmp_path / "control.db", events)
            # Use one journal database across the two test app lifetimes.
            journal_db = tmp_path / "journal.db"
            # Enable the journal with the shared test key.
            with _journal_env(JOURNAL_KEY):
                # Score the first N events before discarding the app with no shutdown hook.
                prefix = self._score_slice(journal_db, events[:N_EVENTS])
                # Create a fresh app against the same journal and score the remaining M events.
                suffix = self._score_slice(journal_db, events[N_EVENTS:])
            # Require exact restart parity for both frozen models.
            for model in ("a", "b"):
                # Combine the pre-restart N responses with the post-restart M responses.
                combined = prefix[model] + suffix[model]
                # Require every score, tier, and flag to match the uninterrupted control.
                self._assert_score_parity(combined, control[model])

    # Test 2: after restart, duplicate and backward sequences return 422.
    def test_restart_rejects_duplicate_and_backward_sequences(self):
        # Use a short prefix that is quick to replay.
        events = _fixture_events(5)
        # Create an isolated temporary journal database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the journal database path.
            journal_db = Path(tmp) / "journal.db"
            # Enable the journal for the initial app.
            with _journal_env(JOURNAL_KEY):
                # Score all five events for both models before restart.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as first_client:
                    # Seed both model streams and their sequence guards.
                    for model in ("a", "b"):
                        # Require the initial requests to succeed.
                        self._score_events(first_client, model, events)
                # Restart against the same database and replay state.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as restarted_client:
                    # Check duplicate sequence 4 and backward sequence 3 for both models.
                    for model in ("a", "b"):
                        # Exercise both invalid sequence cases.
                        for index in (4, 3):
                            # Send a fixture event whose sequence is not greater than the restored guard.
                            response = _post_event(restarted_client, model, events[index])
                            # Require the existing sequence-guard 422 behavior.
                            self.assertEqual(response.status_code, 422)

    # Test 3: journal write failure returns 503 without advancing state and retry succeeds.
    def test_journal_write_failure_returns_503_and_retry_preserves_parity(self):
        # Build the full fixture used for control parity.
        events = _fixture_events()
        # Create an isolated directory for both databases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Run the uninterrupted control without the journal.
            control = self._control_scores(tmp_path / "control.db", events)
            # Resolve the journal-enabled database path.
            journal_db = tmp_path / "journal.db"
            # Enable the journal with the shared test key.
            with _journal_env(JOURNAL_KEY):
                # Keep one app open while injecting a temporary SQLite write failure.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as first_client:
                    # Score the first N events for both models.
                    prefix = {
                        model: self._score_events(first_client, model, events[:N_EVENTS])
                        for model in ("a", "b")
                    }
                    # Install a trigger that aborts every journal insert.
                    with contextlib.closing(sqlite3.connect(journal_db)) as connection:
                        # Create the test-only failure trigger on journal_events.
                        connection.execute(
                            "CREATE TRIGGER block_api_journal_insert "
                            "BEFORE INSERT ON journal_events "
                            "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
                        )
                        # Commit the trigger definition before sending requests.
                        connection.commit()
                    # Send the next event for both models while writes are blocked.
                    for model in ("a", "b"):
                        # Attempt the journaled event that must fail with 503.
                        failed = _post_event(first_client, model, events[N_EVENTS])
                        # Require the documented 503 status.
                        self.assertEqual(failed.status_code, 503)
                        # Require the generic error body without internal details.
                        self.assertEqual(failed.json().get("detail"), "journal write failed")
                        # Require the key and raw fixture IDs to stay out of the response text.
                        self.assertNotIn(JOURNAL_KEY, failed.text)
                        # Check the sender fixture ID is absent from the failure response.
                        self.assertNotIn(events[N_EVENTS]["nameOrig"], failed.text)
                    # Drop the trigger so the same event can be retried.
                    with contextlib.closing(sqlite3.connect(journal_db)) as connection:
                        # Remove the temporary failure trigger.
                        connection.execute("DROP TRIGGER block_api_journal_insert")
                        # Commit the trigger removal before retrying.
                        connection.commit()
                    # Retry the exact same boundary event for both models.
                    for model in ("a", "b"):
                        # Retry must succeed because the failed append did not advance state.
                        retried = _post_event(first_client, model, events[N_EVENTS])
                        # Require the same event to be accepted after the write failure clears.
                        self.assertEqual(retried.status_code, 200, msg=retried.text)
                        # Add the accepted retry response to the pre-restart prefix.
                        prefix[model].append(retried.json())
                # Discard the first app and restart against the same journal database.
                suffix = self._score_slice(journal_db, events[N_EVENTS + 1 :])
            # Require full N+M score parity after the failed write and retry.
            for model in ("a", "b"):
                # Combine prefix, retried boundary event, and post-restart suffix.
                combined = prefix[model] + suffix[model]
                # Compare every response against the uninterrupted control.
                self._assert_score_parity(combined, control[model])

    # Test 4: an engine-rejected row is skipped on replay and parity still holds.
    def test_engine_rejected_event_is_skipped_on_restart_replay(self):
        # Build the full fixture used for control parity.
        events = _fixture_events()
        # Create an isolated directory for both databases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Run the uninterrupted control without the journal.
            control = self._control_scores(tmp_path / "control.db", events)
            # Resolve the journal-enabled database path.
            journal_db = tmp_path / "journal.db"
            # Build an event with rising sequence but a backward step so StateEngine rejects it.
            rejected_event = {**events[N_EVENTS], "step": 0}
            # Enable the journal with the shared test key.
            with _journal_env(JOURNAL_KEY):
                # Run the first app through the rejected event without restarting yet.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as first_client:
                    # Score the first N accepted events for both models.
                    prefix = {
                        model: self._score_events(first_client, model, events[:N_EVENTS])
                        for model in ("a", "b")
                    }
                    # Send the engine-rejected event for both models.
                    for model in ("a", "b"):
                        # Require the backward step to map to 422 after journal append.
                        rejected = _post_event(first_client, model, rejected_event)
                        # Require the existing engine-order 422 behavior.
                        self.assertEqual(rejected.status_code, 422)
                # Restart and replay both journal streams, skipping engine-rejected rows.
                suffix = self._score_slice(journal_db, events[N_EVENTS:])
            # Require the restarted accepted events to match the uninterrupted control.
            for model in ("a", "b"):
                # Combine accepted prefix and post-restart events.
                combined = prefix[model] + suffix[model]
                # Require exact score, tier, and flag parity.
                self._assert_score_parity(combined, control[model])

    # Test 5: a wrong journal key fails startup without exposing the key or raw IDs.
    def test_wrong_key_at_restart_fails_startup(self):
        # Build two events for seeding the journal under the first key.
        events = _fixture_events(2)
        # Create an isolated temporary journal database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the journal database path.
            journal_db = Path(tmp) / "journal.db"
            # Seed the database under the first key.
            with _journal_env("first-a24c-key-0123456789"):
                # Open one app and score the seed event for Model A.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as client:
                    # Write one journal row before closing the app.
                    self._score_events(client, "a", events[:1])
            # Attempt to open the same journal with a different key.
            with _journal_env("second-a24c-key-9876543210"):
                # Require the dedicated key-mismatch startup failure.
                with self.assertRaises(JournalKeyMismatch) as caught:
                    # Startup must fail when key_check does not match.
                    app_module.create_app(models=self.models, db_path=journal_db)
            # Read the raised exception message for generic-message checks.
            message = str(caught.exception)
            # Require a clear key-mismatch message.
            self.assertIn("journal key does not match", message)
            # Require the wrong key value to remain absent from the message.
            self.assertNotIn("second-a24c-key-9876543210", message)
            # Require the raw sender ID to remain absent from the message.
            self.assertNotIn(events[0]["nameOrig"], message)

    # Test 6: version mismatch and corrupt stored rows fail startup clearly.
    def test_version_mismatch_and_corrupt_row_fail_startup(self):
        # Build two minimal seed events for database setup.
        events = _fixture_events(1)
        # Use one temporary directory for both independent corruption cases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Case one: a different stored schema_version must fail startup.
            version_db = tmp_path / "version.db"
            # Seed a valid journal before changing its metadata.
            with _journal_env(JOURNAL_KEY):
                # Create one journal row in a temporary app.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=version_db)
                ) as client:
                    # Score one accepted event to initialize and use the journal.
                    self._score_events(client, "a", events)
            # Change schema_version directly to simulate a future unsupported database.
            with contextlib.closing(sqlite3.connect(version_db)) as connection:
                # Update the single metadata row to an unsupported version.
                connection.execute("UPDATE journal_meta SET schema_version = 999")
                # Commit the test-only metadata change.
                connection.commit()
            # Require startup to reject the unsupported journal version.
            with _journal_env(JOURNAL_KEY):
                # Require the dedicated version startup failure.
                with self.assertRaises(JournalVersionError):
                    # Startup must validate schema_version before replay.
                    app_module.create_app(models=self.models, db_path=version_db)
            # Case two: a malformed stored row must fail startup instead of being skipped.
            corrupt_db = tmp_path / "corrupt.db"
            # Seed a valid journal before corrupting its stored token.
            with _journal_env(JOURNAL_KEY):
                # Create one journal row in a temporary app.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=corrupt_db)
                ) as client:
                    # Score one accepted event to initialize and use the journal.
                    self._score_events(client, "a", events)
            # Replace the stored sender token with an empty malformed value.
            with contextlib.closing(sqlite3.connect(corrupt_db)) as connection:
                # Corrupt the single journal row's sender token.
                connection.execute("UPDATE journal_events SET orig_token = ''")
                # Commit the test-only row corruption.
                connection.commit()
            # Require startup replay to raise the corrupt-row error.
            with _journal_env(JOURNAL_KEY):
                # Require the dedicated corrupt-row startup failure.
                with self.assertRaises(JournalCorruptError):
                    # Startup replay must validate each row and never skip malformed rows.
                    app_module.create_app(models=self.models, db_path=corrupt_db)

    # Test 7: raw account IDs and the journal key never appear in database bytes.
    def test_raw_ids_and_key_are_absent_from_database_bytes(self):
        # Use distinctive raw account IDs that cannot occur in SQL schema text.
        raw_sender = "C-SECRET-ORIG-A24C-5519"
        # Use a distinctive raw recipient ID for the same absence check.
        raw_recipient = "M-SECRET-DEST-A24C-8827"
        # Build one valid event carrying the distinctive raw IDs.
        event = {
            # Use a valid non-negative step.
            "step": 1,
            # Use a valid non-negative event sequence.
            "event_sequence": 0,
            # Supply the distinctive raw sender ID.
            "nameOrig": raw_sender,
            # Supply the distinctive raw recipient ID.
            "nameDest": raw_recipient,
            # Use a frozen transaction type.
            "type": "TRANSFER",
            # Use a finite non-negative amount.
            "amount": 12.34,
        }
        # Create an isolated temporary journal database.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the journal database path.
            journal_db = Path(tmp) / "journal.db"
            # Enable the journal and score the event so the row is persisted.
            with _journal_env(JOURNAL_KEY):
                # Open one app for the raw-ID persistence check.
                with TestClient(
                    app_module.create_app(models=self.models, db_path=journal_db)
                ) as client:
                    # Require the journaled score request to succeed.
                    response = _post_event(client, "a", event)
                    # Check the response status before inspecting the database.
                    self.assertEqual(response.status_code, 200, msg=response.text)
            # Read the closed SQLite database bytes after all connections end.
            database_bytes = journal_db.read_bytes()
            # Require raw sender bytes to be absent from the database file.
            self.assertNotIn(raw_sender.encode("utf-8"), database_bytes)
            # Require raw recipient bytes to be absent from the database file.
            self.assertNotIn(raw_recipient.encode("utf-8"), database_bytes)
            # Require key bytes to be absent from the database file.
            self.assertNotIn(JOURNAL_KEY.encode("utf-8"), database_bytes)
            # Confirm the journal row was actually written using tokens only.
            with contextlib.closing(sqlite3.connect(journal_db)) as connection:
                # Read the stored journal row count.
                count = connection.execute(
                    "SELECT COUNT(*) FROM journal_events"
                ).fetchone()[0]
            # Require exactly one journal row for the accepted event.
            self.assertEqual(count, 1)

    # Test 8: unset or empty journal env creates no journal tables.
    def test_env_unset_or_empty_creates_no_journal_tables(self):
        # Build one event for a basic score request with the journal off.
        events = _fixture_events(1)
        # Check both a truly unset key and an explicit empty key.
        for env_value in (None, ""):
            # Run each environment case as an independent subtest.
            with self.subTest(journal_key=env_value):
                # Create a temporary directory for this case's isolated database.
                with tempfile.TemporaryDirectory() as tmp:
                    # Resolve the isolated database path.
                    db_path = Path(tmp) / "journal-off.db"
                    # Apply the unset or empty environment through patch.dict.
                    with _journal_env(env_value):
                        # Create one app and send a score request with the journal off.
                        with TestClient(
                            app_module.create_app(models=self.models, db_path=db_path)
                        ) as client:
                            # Require normal scoring behavior without a journal.
                            response = _post_event(client, "a", events[0])
                            # Require the unchanged 200 score response.
                            self.assertEqual(response.status_code, 200, msg=response.text)
                    # Inspect the database tables after closing the app.
                    with contextlib.closing(sqlite3.connect(db_path)) as connection:
                        # List all non-internal tables in name order.
                        tables = [
                            row[0]
                            for row in connection.execute(
                                "SELECT name FROM sqlite_master "
                                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                                "ORDER BY name"
                            )
                        ]
                    # Require only the existing aggregate store table.
                    self.assertEqual(tables, ["scored_events"])

    # Test 9: long-horizon restart parity holds for both models beyond all state windows.
    def test_long_horizon_restart_parity_both_models(self):
        # Build 400 unique-step events that repeatedly update 12 senders and 12 recipients.
        events = _long_horizon_events()
        # Create an isolated directory for control and journal databases.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary root once.
            tmp_path = Path(tmp)
            # Run the no-journal control over all 400 events for both models.
            with _journal_env():
                # Open one control app against a separate database.
                with TestClient(
                    app_module.create_app(
                        models=self.models,
                        db_path=tmp_path / "control.db",
                    )
                ) as control_client:
                    # Record all control responses for both frozen models.
                    control = {
                        # Score Model A over all 400 control events.
                        "a": self._score_events(control_client, "a", events),
                        # Score Model B over all 400 control events.
                        "b": self._score_events(control_client, "b", events),
                    }
            # Use one journal database across the two journal-enabled app lifetimes.
            journal_db = tmp_path / "journal.db"
            # Enable the journal with the shared dummy test key.
            with _journal_env(JOURNAL_KEY):
                # Create the first journal app to process the 300-event prefix.
                first_app = app_module.create_app(
                    models=self.models,
                    db_path=journal_db,
                )
                # Run the prefix requests through the first app.
                with TestClient(first_app) as first_client:
                    # Score the first 300 events for Model A before restart.
                    self._score_events(first_client, "a", events[:N_LONG])
                    # Score the first 300 events for Model B before restart.
                    self._score_events(first_client, "b", events[:N_LONG])
                    # Capture the live last_sequences after accepting the 300 events.
                    live_last_sequences = dict(
                        first_app.state.service.last_sequences
                    )
                # Require the live sequence guards to equal the last accepted sequence.
                self.assertEqual(
                    live_last_sequences,
                    {"a": N_LONG - 1, "b": N_LONG - 1},
                )
                # Confirm the journal stored 300 rows per model before replay.
                with contextlib.closing(sqlite3.connect(journal_db)) as connection:
                    # Count stored journal rows grouped by model key.
                    row_counts = dict(
                        connection.execute(
                            "SELECT model, COUNT(*) FROM journal_events GROUP BY model"
                        )
                    )
                # Require exactly 300 rows for each model so replay reads 300 rows.
                self.assertEqual(row_counts, {"a": N_LONG, "b": N_LONG})
                # Create a fresh app against the same journal and key to trigger replay.
                restarted_app = app_module.create_app(
                    models=self.models,
                    db_path=journal_db,
                )
                # Require replay to restore the exact live last_sequences value.
                self.assertEqual(
                    restarted_app.state.service.last_sequences,
                    live_last_sequences,
                )
                # Run the remaining 100 events through the restarted app.
                with TestClient(restarted_app) as restarted_client:
                    # Score the last 100 events for both models after restart.
                    suffix = {
                        # Score Model A for the post-restart suffix.
                        "a": self._score_events(
                            restarted_client,
                            "a",
                            events[N_LONG:],
                        ),
                        # Score Model B for the post-restart suffix.
                        "b": self._score_events(
                            restarted_client,
                            "b",
                            events[N_LONG:],
                        ),
                    }
            # Require exact post-restart score, tier, and flag parity for both models.
            for model in ("a", "b"):
                # Require all M=100 post-restart responses to be present.
                self.assertEqual(len(suffix[model]), M_LONG)
                # Compare each post-restart response with the same control event.
                for offset, got in enumerate(suffix[model]):
                    # Compute the absolute fixture index for failure messages.
                    event_index = N_LONG + offset
                    # Read the corresponding no-journal control response.
                    want = control[model][event_index]
                    # Require exact score equality and name the first differing event index and values.
                    self.assertEqual(
                        got["score"],
                        want["score"],
                        msg=(
                            f"model={model} event_index={event_index} "
                            f"post_restart={got['score']!r} control={want['score']!r} "
                            f"event={events[event_index]!r}"
                        ),
                    )
                    # Require exact tier equality and name event index and values.
                    self.assertEqual(
                        got["tier"],
                        want["tier"],
                        msg=(
                            f"model={model} event_index={event_index} "
                            f"post_restart={got['tier']!r} control={want['tier']!r} "
                            f"event={events[event_index]!r}"
                        ),
                    )
                    # Require exact flag equality and name event index and values.
                    self.assertEqual(
                        got["flagged"],
                        want["flagged"],
                        msg=(
                            f"model={model} event_index={event_index} "
                            f"post_restart={got['flagged']!r} control={want['flagged']!r} "
                            f"event={events[event_index]!r}"
                        ),
                    )


# Run the tests when this module is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
