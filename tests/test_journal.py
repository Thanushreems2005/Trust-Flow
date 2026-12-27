# Purpose: Define the failing-first contract for the SQLite-persisted A24b event journal module.
# Inputs: Temporary SQLite databases, fixed HMAC keys, valid six-field event fixtures, and direct SQL corruption or failure setup.
# Outputs: Unittest pass/fail results for tokenization, round-trip replay, raw-ID absence, key/version checks, corruption, write failure, model streams, and schema isolation.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_journal -v
# Used by: the A24b journal implementation in src/api/journal.py and the full repository test suite.

# Use contextlib.closing so every direct sqlite3 connection closes before temporary cleanup.
import contextlib

# Use hashlib to compute the expected HMAC-SHA256 digests in token assertions.
import hashlib

# Use hmac to compute expected keyed tokens and key checks in assertions.
import hmac

# Use sqlite3 to inspect tables and inject test-only corruption and failures.
import sqlite3

# Use struct to compare the stored floating-point amount bit-for-bit.
import struct

# Use tempfile so every test database stays outside data/, models(), and configs/.
import tempfile

# Use unittest for the repository test style.
import unittest

# Use pathlib to resolve temporary database paths.
from pathlib import Path

# Import the journal implementation and its public error types under test.
from src.api.journal import (
    # Import the main journal class.
    EventJournal,
    # Import the malformed-row exception.
    JournalCorruptError,
    # Import the wrong-key exception.
    JournalKeyMismatch,
    # Import the unsupported-schema-version exception.
    JournalVersionError,
    # Import the failed-write exception.
    JournalWriteError,
)


# Build one valid six-field event with optional account, amount, and step overrides.
def _event(sequence, sender="C0001", recipient="M0001", amount=10.0, step=None):
    # Use the requested step when supplied and otherwise mirror the sequence.
    event_step = int(sequence) if step is None else int(step)
    # Return exactly the six fields accepted by the event contract.
    return {
        # Store the non-negative integer step.
        "step": event_step,
        # Store the non-negative integer event sequence.
        "event_sequence": int(sequence),
        # Store the sender account identifier supplied by the caller.
        "nameOrig": sender,
        # Store the recipient account identifier supplied by the caller.
        "nameDest": recipient,
        # Use one frozen transaction type accepted by the event contract.
        "type": "TRANSFER",
        # Store the finite non-negative amount supplied by the caller.
        "amount": amount,
    }


# Hold all event journal contract tests.
class EventJournalTests(unittest.TestCase):
    # Create one isolated temporary database path and fixed HMAC key per test.
    def setUp(self):
        # Create a temporary directory that is cleaned up after the test.
        self._tmp = tempfile.TemporaryDirectory()
        # Register cleanup so Windows file handles are released before removal.
        self.addCleanup(self._tmp.cleanup)
        # Build an isolated SQLite database path inside the temporary directory.
        self.db_path = Path(self._tmp.name) / "journal-test.db"
        # Use a fixed multi-byte HMAC key for deterministic token checks.
        self.key = b"unit-test-journal-key-0123456789"

    # Test 1: tokens are deterministic, separate str/int tags, and change with the key.
    def test_tokens_are_deterministic_and_distinguish_type_and_key(self):
        # Open the first journal with the fixed key.
        first = EventJournal(self.db_path, self.key)
        # Append a string account identifier "1" for model a.
        first.append("a", _event(0, sender="1", recipient="C2", amount=1.0))
        # Read the first replayed record through the public replay API.
        first_record = list(first.replay("a"))[0]
        # Compute the expected string-tagged HMAC-SHA256 token.
        expected_string = hmac.new(self.key, b"s:1", hashlib.sha256).hexdigest()
        # Require the stored sender token to equal the specified string-tagged digest.
        self.assertEqual(first_record["nameOrig"], expected_string)
        # Open a second journal instance against the same database and key.
        second = EventJournal(self.db_path, self.key)
        # Append the same string account identifier in model b.
        second.append("b", _event(1, sender="1", recipient="C2", amount=1.0))
        # Read the model b record to check determinism across instances.
        second_record = list(second.replay("b"))[0]
        # Require the same raw string and key to produce the same token.
        self.assertEqual(second_record["nameOrig"], expected_string)
        # Append the integer account identifier 1 in model b.
        second.append("b", _event(2, sender=1, recipient="C2", amount=1.0))
        # Read both model b records in order.
        both_records = list(second.replay("b"))
        # Require the integer-tagged token to differ from the string-tagged token.
        self.assertNotEqual(both_records[1]["nameOrig"], both_records[0]["nameOrig"])
        # Compute the expected integer-tagged HMAC-SHA256 token.
        expected_integer = hmac.new(self.key, b"i:1", hashlib.sha256).hexdigest()
        # Require integer 1 to use the integer tag with the same stringified value.
        self.assertEqual(both_records[1]["nameOrig"], expected_integer)
        # Build a second database path to test a different key independently.
        other_path = Path(self._tmp.name) / "other-key.db"
        # Use a different key for the other journal.
        other = EventJournal(other_path, b"different-unit-test-key-9876543210")
        # Append the same raw string account identifier with the other key.
        other.append("a", _event(0, sender="1", recipient="C2", amount=1.0))
        # Read the other journal's returned token.
        other_token = list(other.replay("a"))[0]["nameOrig"]
        # Require a different key to produce a different token.
        self.assertNotEqual(other_token, expected_string)

    # Test 2: append and replay round trip exact event values and bit-exact amounts.
    def test_append_and_replay_round_trip_amount_is_bit_exact(self):
        # Use the classic inexact binary floating sum to catch formatting or rounding loss.
        amount = 0.1 + 0.2
        # Build one valid event with explicit sender, recipient, step, and amount.
        event = _event(4, sender="C123", recipient="M456", amount=amount, step=7)
        # Open a fresh journal for the round-trip test.
        journal = EventJournal(self.db_path, self.key)
        # Append the event and require an inserted row id.
        row_id = journal.append("a", event)
        # Require the append to return a positive integer identifier.
        self.assertIsInstance(row_id, int)
        # Require the inserted identifier to be positive.
        self.assertGreater(row_id, 0)
        # Replay model a and read the single stored event.
        records = list(journal.replay("a"))
        # Require exactly one replayed event.
        self.assertEqual(len(records), 1)
        # Read the replayed mapping.
        replayed = records[0]
        # Require exactly the six event fields in the replayed mapping.
        self.assertEqual(
            # Compare the replayed field names.
            set(replayed),
            # Require the six-field event contract keys.
            {"step", "event_sequence", "nameOrig", "nameDest", "type", "amount"},
        )
        # Require the stored step to round-trip exactly.
        self.assertEqual(replayed["step"], 7)
        # Require the stored event sequence to round-trip exactly.
        self.assertEqual(replayed["event_sequence"], 4)
        # Require the stored transaction type to round-trip exactly.
        self.assertEqual(replayed["type"], "TRANSFER")
        # Require the sender token to match the expected string-tagged digest.
        self.assertEqual(
            # Read the replayed sender token.
            replayed["nameOrig"],
            # Compute the expected sender token.
            hmac.new(self.key, b"s:C123", hashlib.sha256).hexdigest(),
        )
        # Require the recipient token to match the expected string-tagged digest.
        self.assertEqual(
            # Read the replayed recipient token.
            replayed["nameDest"],
            # Compute the expected recipient token.
            hmac.new(self.key, b"s:M456", hashlib.sha256).hexdigest(),
        )
        # Require the replayed amount to match the original IEEE-754 bytes exactly.
        self.assertEqual(
            # Serialize the replayed amount as a big-endian double.
            struct.pack(">d", replayed["amount"]),
            # Serialize the original amount as a big-endian double.
            struct.pack(">d", amount),
        )

    # Test 3: raw account IDs and the key never appear in columns or the SQLite file bytes.
    def test_raw_ids_and_key_are_absent_from_columns_and_file_bytes(self):
        # Use distinctive raw account IDs that cannot coincide with SQL schema text.
        raw_sender = "RAWSENDER-SECRET-9271"
        # Use a distinctive raw recipient ID that cannot coincide with SQL schema text.
        raw_recipient = "RAWRECIP-SECRET-3814"
        # Open a fresh journal for the raw-ID absence check.
        journal = EventJournal(self.db_path, self.key)
        # Append one event containing the distinctive raw account IDs.
        journal.append(
            # Store the event in model a.
            "a",
            # Build the valid event with the raw IDs.
            _event(0, sender=raw_sender, recipient=raw_recipient, amount=12.5),
        )
        # Open a direct connection to inspect stored columns and values.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Read the exact journal_events column names.
            columns = [
                # Extract each column name from PRAGMA metadata.
                row[1]
                # Walk every PRAGMA table_info row.
                for row in connection.execute("PRAGMA table_info(journal_events)")
            ]
            # Require the exact specified journal_events columns in order.
            self.assertEqual(
                # Compare the actual column list.
                columns,
                # Require the specified journal_events columns.
                [
                    # Require the autoincrement row id column.
                    "id",
                    # Require the model stream column.
                    "model",
                    # Require the event sequence column.
                    "event_sequence",
                    # Require the step column.
                    "step",
                    # Require the transaction type column.
                    "type",
                    # Require the amount column.
                    "amount",
                    # Require the tokenized sender column.
                    "orig_token",
                    # Require the tokenized recipient column.
                    "dest_token",
                ],
            )
            # Read every stored journal row for value inspection.
            rows = connection.execute("SELECT * FROM journal_events").fetchall()
        # Require exactly one stored journal row.
        self.assertEqual(len(rows), 1)
        # Walk every stored value in the row.
        for value in rows[0]:
            # Check only text values because SQLite stores IDs as numbers here.
            if isinstance(value, str):
                # Require the raw sender ID to be absent from every text column.
                self.assertNotIn(raw_sender, value)
                # Require the raw recipient ID to be absent from every text column.
                self.assertNotIn(raw_recipient, value)
        # Read the raw SQLite database bytes after all connections close.
        database_bytes = self.db_path.read_bytes()
        # Require the raw sender ID bytes to be absent from the database file.
        self.assertNotIn(raw_sender.encode("utf-8"), database_bytes)
        # Require the raw recipient ID bytes to be absent from the database file.
        self.assertNotIn(raw_recipient.encode("utf-8"), database_bytes)
        # Require the raw HMAC key bytes to be absent from the database file.
        self.assertNotIn(self.key, database_bytes)

    # Test 4: wrong keys and unsupported schema versions fail on open.
    def test_wrong_key_raises_key_mismatch_and_version_mismatch_raises_version_error(self):
        # Open and initialize the journal metadata with the correct key.
        journal = EventJournal(self.db_path, self.key)
        # Append one event so the database has journal data as well as metadata.
        journal.append("a", _event(0))
        # Require opening the same database with a different key to fail.
        with self.assertRaises(JournalKeyMismatch):
            # Attempt to open the journal using the wrong key bytes.
            EventJournal(self.db_path, b"wrong-key-bytes")
        # Open a direct connection to simulate an unsupported schema version.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Change the stored schema version to a value this module does not support.
            connection.execute("UPDATE journal_meta SET schema_version = 999")
            # Commit the test-only version corruption.
            connection.commit()
        # Require opening the database with the right key to detect the version mismatch.
        with self.assertRaises(JournalVersionError):
            # Attempt to open the journal with the mismatched schema version.
            EventJournal(self.db_path, self.key)

    # Test 5: a malformed row raises JournalCorruptError naming the row id.
    def test_corrupt_row_raises_journal_corrupt_error_with_row_id(self):
        # Open a fresh journal for the corruption check.
        journal = EventJournal(self.db_path, self.key)
        # Append one initially valid event in model a.
        journal.append("a", _event(0))
        # Append a second event so a skipping implementation would still have data after the corrupt row.
        journal.append("a", _event(1))
        # Open a direct connection to corrupt the first stored row.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Find the id of the first stored journal row.
            row_id = connection.execute(
                # Read the smallest row id.
                "SELECT MIN(id) FROM journal_events"
            ).fetchone()[0]
            # Replace the sender token with an empty malformed value.
            connection.execute(
                # Update only the first stored row.
                "UPDATE journal_events SET orig_token = ? WHERE id = ?",
                # Supply the invalid empty token and target row id.
                ("", row_id),
            )
            # Commit the test-only corruption.
            connection.commit()
        # Require replay to raise the malformed-row exception instead of skipping the row.
        with self.assertRaises(JournalCorruptError) as caught:
            # Materialize replay so every row is validated.
            list(journal.replay("a"))
        # Require the exception message to identify the malformed row id.
        self.assertIn(str(row_id), str(caught.exception))

    # Test 6: a failed SQLite write raises JournalWriteError and leaves no row.
    def test_failed_write_raises_journal_write_error_and_leaves_no_row(self):
        # Open a fresh journal before installing the failure trigger.
        journal = EventJournal(self.db_path, self.key)
        # Open a direct connection to create a trigger that aborts every insert.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Install a deterministic SQLite trigger that simulates a write failure.
            connection.execute(
                # Create a temporary test trigger on journal_events.
                "CREATE TRIGGER block_journal_insert BEFORE INSERT ON journal_events "
                # Abort the insert with a SQLite error.
                "BEGIN SELECT RAISE(ABORT, 'blocked journal insert'); END"
            )
            # Commit the test-only trigger definition.
            connection.commit()
        # Require append to translate the sqlite3 error into JournalWriteError.
        with self.assertRaises(JournalWriteError):
            # Attempt one append that the trigger rejects.
            journal.append("a", _event(0))
        # Open a direct connection to count any rows left behind.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Count all rows in the journal_events table.
            count = connection.execute(
                # Read the total journal event count.
                "SELECT COUNT(*) FROM journal_events"
            ).fetchone()[0]
        # Require the failed write to leave zero rows.
        self.assertEqual(count, 0)

    # Test 7: separate models keep separate ordered event streams.
    def test_two_models_keep_separate_ordered_streams(self):
        # Open a fresh journal for the two-model ordering test.
        journal = EventJournal(self.db_path, self.key)
        # Append model a sequence 0 first.
        journal.append("a", _event(0, sender="C1", recipient="M1"))
        # Append model b sequence 100 between model a events.
        journal.append("b", _event(100, sender="C2", recipient="M2"))
        # Append model a sequence 2 second.
        journal.append("a", _event(2, sender="C3", recipient="M3"))
        # Append another model b sequence 105 after the interleaved model a event.
        journal.append("b", _event(105, sender="C4", recipient="M4"))
        # Read all model a events in stored order.
        model_a_events = list(journal.replay("a"))
        # Read all model b events in stored order.
        model_b_events = list(journal.replay("b"))
        # Require model a to contain only its own two sequences in append order.
        self.assertEqual(
            # Extract the replayed model a sequences.
            [event["event_sequence"] for event in model_a_events],
            # Require sequence 0 then sequence 2.
            [0, 2],
        )
        # Require model b to contain only its own two sequences in append order.
        self.assertEqual(
            # Extract the replayed model b sequences.
            [event["event_sequence"] for event in model_b_events],
            # Require sequence 100 then sequence 105.
            [100, 105],
        )
        # Require model a sender tokens to follow only model a's appended accounts.
        self.assertEqual(
            # Read model a sender tokens in order.
            [event["nameOrig"] for event in model_a_events],
            # Require tokens for C1 then C3.
            [
                # Compute the expected token for C1.
                hmac.new(self.key, b"s:C1", hashlib.sha256).hexdigest(),
                # Compute the expected token for C3.
                hmac.new(self.key, b"s:C3", hashlib.sha256).hexdigest(),
            ],
        )

    # Test 8: the journal adds only new tables and leaves scored_events untouched.
    def test_existing_scored_events_table_is_untouched(self):
        # Open a direct connection to pre-create a toy scored_events table.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Create a legacy shaped scored_events table with a sentinel column.
            connection.execute(
                # Create a simple test schema that the journal must not alter.
                "CREATE TABLE scored_events (id INTEGER PRIMARY KEY AUTOINCREMENT, legacy TEXT)"
            )
            # Insert one sentinel row that the journal must preserve.
            connection.execute(
                # Insert the sentinel row value.
                "INSERT INTO scored_events (legacy) VALUES (?)",
                # Use a stable sentinel string.
                ("keep-me",),
            )
            # Commit the toy scored_events table and sentinel row.
            connection.commit()
        # Open the journal against the same SQLite file.
        journal = EventJournal(self.db_path, self.key)
        # Append one journal event to initialize and use the new tables.
        journal.append("a", _event(0))
        # Open a direct connection to verify table isolation.
        with contextlib.closing(sqlite3.connect(self.db_path)) as connection:
            # Read the unchanged scored_events columns.
            scored_columns = [
                # Extract each column name from PRAGMA metadata.
                row[1]
                # Walk every scored_events column metadata row.
                for row in connection.execute("PRAGMA table_info(scored_events)")
            ]
            # Read the unchanged scored_events sentinel row.
            scored_rows = connection.execute(
                # Read both scored_events columns in order.
                "SELECT id, legacy FROM scored_events"
            ).fetchall()
            # Read the exact journal_meta column names.
            meta_columns = [
                # Extract each metadata column name.
                row[1]
                # Walk every journal_meta column metadata row.
                for row in connection.execute("PRAGMA table_info(journal_meta)")
            ]
            # Read the stored journal metadata row.
            meta_rows = connection.execute(
                # Read the schema version and key check columns.
                "SELECT schema_version, key_check FROM journal_meta"
            ).fetchall()
        # Require scored_events to keep exactly its original two columns.
        self.assertEqual(scored_columns, ["id", "legacy"])
        # Require scored_events to keep exactly its original sentinel row.
        self.assertEqual(scored_rows, [(1, "keep-me")])
        # Require journal_meta to contain exactly the two specified columns.
        self.assertEqual(meta_columns, ["schema_version", "key_check"])
        # Require exactly one metadata row with the expected key check.
        self.assertEqual(
            # Compare the metadata rows.
            meta_rows,
            # Require the version and HMAC key check for this key.
            [
                (
                    # Store the initial schema version.
                    1,
                    # Compute the required key check over the fixed label.
                    hmac.new(
                        # Use the journal key.
                        self.key,
                        # Hash the fixed key-check label.
                        b"trustflow-journal-v1",
                        # Use SHA-256 for the key check.
                        hashlib.sha256,
                    ).hexdigest(),
                )
            ],
        )


# Run the tests when this file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
