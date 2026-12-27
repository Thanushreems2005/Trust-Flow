# Purpose: Persist API feature-state events in SQLite with keyed account tokens for restart replay.
# Inputs: A SQLite path, HMAC key bytes, model keys, and validated six-field event dictionaries.
# Outputs: journal_meta and journal_events tables, appended row ids, replayed tokenized events, and typed journal errors.
# How to run: Imported by tests/test_journal.py; no API wiring is included in A24b.
# Used by: tests/test_journal.py and later API restart-replay wiring; scored_events is never touched.

# Use contextlib.closing so every short-lived SQLite connection is explicitly closed.
import contextlib

# Use hashlib for SHA-256 inside the HMAC token and key-check computations.
import hashlib

# Use hmac for keyed account tokens and the fixed journal key check.
import hmac

# Use sqlite3 from the Python standard library so no new dependency is added.
import sqlite3

# Use threading so schema setup, appends, and replay reads share one reentrant lock.
import threading

# Resolve the configured database path without touching any other file.
from pathlib import Path

# Reuse the existing six-field event validator and its contract exception.
from src.streaming.event_contract import EventContractError, validate_event

# Store the initial metadata schema version for mismatch detection on open.
SCHEMA_VERSION = 1

# Fix the key-check label required by the A24b journal contract.
KEY_CHECK_LABEL = b"trustflow-journal-v1"

# Accept only lowercase hex characters in stored HMAC-SHA256 tokens.
TOKEN_HEX_DIGITS = frozenset("0123456789abcdef")

# Create the metadata table with exactly the schema_version and key_check columns.
CREATE_META_SQL = """
CREATE TABLE IF NOT EXISTS journal_meta (
    schema_version INTEGER NOT NULL,
    key_check TEXT NOT NULL
)
"""

# Create the event journal table with exactly the specified columns and order.
CREATE_EVENTS_SQL = """
CREATE TABLE IF NOT EXISTS journal_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    event_sequence INTEGER NOT NULL,
    step INTEGER NOT NULL,
    type TEXT NOT NULL,
    amount REAL NOT NULL,
    orig_token TEXT NOT NULL,
    dest_token TEXT NOT NULL
)
"""

# Read the single metadata row when the database already has journal metadata.
SELECT_META_SQL = "SELECT schema_version, key_check FROM journal_meta LIMIT 1"

# Insert the initial schema version and key check without storing the key itself.
INSERT_META_SQL = "INSERT INTO journal_meta (schema_version, key_check) VALUES (?, ?)"

# Insert one tokenized event without any raw account identifier columns.
INSERT_EVENT_SQL = """
INSERT INTO journal_events (
    model, event_sequence, step, type, amount, orig_token, dest_token
)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""

# Read one model's events in auto-increment id order for deterministic replay.
SELECT_EVENTS_SQL = """
SELECT id, model, event_sequence, step, type, amount, orig_token, dest_token
FROM journal_events
WHERE model = ?
ORDER BY id ASC
"""


# Base exception for journal open, replay, and write failures.
class JournalError(Exception):
    # Keep standard exception behavior with a journal-specific base class.
    pass


# Raised when existing journal metadata was written with a different HMAC key.
class JournalKeyMismatch(JournalError):
    # Keep the standard exception behavior for key mismatches.
    pass


# Raised when existing journal metadata uses an unsupported schema version.
class JournalVersionError(JournalError):
    # Keep the standard exception behavior for version mismatches.
    pass


# Raised when a stored journal row is malformed during replay.
class JournalCorruptError(JournalError):
    # Keep the standard exception behavior for malformed rows.
    pass


# Raised when SQLite rejects a journal append or connection attempt.
class JournalWriteError(JournalError):
    # Keep the standard exception behavior for failed writes.
    pass


# Validate and normalize one model key before reading or writing its stream.
def _normalize_model(model):
    # Require a non-empty string because other values cannot identify a model stream.
    if not isinstance(model, str) or not model.strip():
        # Report the invalid model key without echoing arbitrary input.
        raise ValueError("model must be a non-empty string")
    # Match the aggregate store normalization so model keys stay consistent.
    return model.strip().lower()


# Return a deterministic lowercase hex token for one string or integer account id.
def _token_for(key_bytes, value):
    # Use the string tag only for string account identifiers.
    if isinstance(value, str):
        # Require the string id to be non-empty, matching the event contract.
        if not value:
            # Reject an empty string without echoing it in the error.
            raise EventContractError("account id must be a non-empty string or integer")
        # Build the tagged message required by the journal token format.
        message = ("s:" + value).encode("utf-8")
    # Use the integer tag for real integers but never for booleans.
    elif isinstance(value, int) and not isinstance(value, bool):
        # Build the tagged message with the decimal integer text.
        message = ("i:" + str(value)).encode("utf-8")
    # Reject every other account-id representation before hashing.
    else:
        # Name only the type requirement so raw values never enter an error message.
        raise EventContractError("account id must be a non-empty string or integer")
    # Return the HMAC-SHA256 hex digest so raw identifiers are never stored.
    return hmac.new(key_bytes, message, hashlib.sha256).hexdigest()


# Check that a stored token is one lowercase 64-character SHA-256 hex digest.
def _is_token(value):
    # Require text so non-text SQLite values cannot pass token validation.
    if not isinstance(value, str):
        # Reject non-string values without echoing stored content.
        return False
    # Require the exact hex length produced by SHA-256.
    if len(value) != 64:
        # Reject short or long values as malformed tokens.
        return False
    # Verify every character belongs to lowercase hexadecimal.
    return all(character in TOKEN_HEX_DIGITS for character in value)


# Roll back a failed SQLite transaction without masking the original write error.
def _rollback_quietly(connection):
    # Attempt the rollback because SQLite may have left an open transaction.
    try:
        # Roll back every uncommitted change from the failed append.
        connection.rollback()
    # Ignore a rollback failure because the append error is the primary failure.
    except sqlite3.Error:
        # Leave the original JournalWriteError to propagate.
        pass


# Provide the SQLite-backed journal for tokenized six-field API events.
class EventJournal:
    # Resolve the path, keep key bytes private, and create or verify the journal schema.
    def __init__(self, db_path, key_bytes):
        # Require non-empty byte key material for HMAC tokens and metadata checks.
        if not isinstance(key_bytes, (bytes, bytearray)) or not key_bytes:
            # Reject missing or wrong-typed key material without echoing it.
            raise ValueError("key_bytes must be non-empty bytes")
        # Resolve the database path once so every connection uses the same file.
        self.db_path = Path(db_path)
        # Keep an immutable key copy for HMAC calls without exposing it in outputs.
        self._key_bytes = bytes(key_bytes)
        # Protect schema setup, appends, and replay reads with one reentrant lock.
        self._lock = threading.RLock()
        # Create the new journal tables or verify existing metadata before returning.
        self._ensure_schema()

    # Compute the HMAC key check stored in journal_meta without persisting the key.
    def _key_check(self):
        # Return the hex digest over the fixed contract label.
        return hmac.new(self._key_bytes, KEY_CHECK_LABEL, hashlib.sha256).hexdigest()

    # Open a short-lived SQLite connection with row access by column name.
    def _connect(self):
        # Connect to the configured file with the same short busy timeout as ScoreStore.
        connection = sqlite3.connect(str(self.db_path), timeout=5.0)
        # Return rows by column name for robust replay validation.
        connection.row_factory = sqlite3.Row
        # Return the open connection to the caller.
        return connection

    # Create the new tables, initialize metadata, and enforce key and schema version.
    def _ensure_schema(self):
        # Create the database parent directory when it does not exist yet.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize schema setup with appends and replay reads.
        with self._lock:
            # Always close the short-lived connection after schema setup or checks.
            with contextlib.closing(self._connect()) as connection:
                # Create journal_meta if missing without touching scored_events.
                connection.execute(CREATE_META_SQL)
                # Create journal_events if missing without touching scored_events.
                connection.execute(CREATE_EVENTS_SQL)
                # Commit both new-table statements before metadata checks.
                connection.commit()
                # Read the existing metadata row when this database is already initialized.
                meta_row = connection.execute(SELECT_META_SQL).fetchone()
                # Initialize metadata only when no journal metadata row exists yet.
                if meta_row is None:
                    # Store the supported schema version and the keyed check value.
                    connection.execute(
                        INSERT_META_SQL, (SCHEMA_VERSION, self._key_check())
                    )
                    # Commit the metadata row before returning the initialized journal.
                    connection.commit()
                    # Stop setup because the new metadata matches this key and version.
                    return
                # Read the stored key check for constant-time comparison.
                key_check = meta_row["key_check"]
                # Reject a database written with a different key before checking version.
                if not isinstance(key_check, str) or not hmac.compare_digest(
                    key_check, self._key_check()
                ):
                    # Raise the specified wrong-key error without exposing either key.
                    raise JournalKeyMismatch("journal key does not match this database")
                # Read the stored schema version after the key check succeeds.
                schema_version = meta_row["schema_version"]
                # Reject unsupported schema versions instead of guessing how to read them.
                if schema_version != SCHEMA_VERSION:
                    # Raise the specified version error without echoing database values.
                    raise JournalVersionError("unsupported journal schema version")

    # Validate one event, tokenize its account ids, and commit one journal row.
    def append(self, model, event):
        # Normalize the model key so each model has one ordered stream.
        model_key = _normalize_model(model)
        # Validate exactly the six event fields before writing any row.
        validated = validate_event(event)
        # Tokenize the sender without writing the raw account id.
        orig_token = _token_for(self._key_bytes, validated["nameOrig"])
        # Tokenize the recipient without writing the raw account id.
        dest_token = _token_for(self._key_bytes, validated["nameDest"])
        # Store the validated amount as an IEEE-754 double in the REAL column.
        amount_value = float(validated["amount"])
        # Serialize the append with other schema, append, and replay operations.
        with self._lock:
            # Capture connection-open and connection-close SQLite failures as write errors.
            try:
                # Always close the short-lived connection after the append attempt.
                with contextlib.closing(self._connect()) as connection:
                    # Translate only SQLite failures from this append's execute or commit.
                    try:
                        # Execute the parameterized insert with only tokens and event values.
                        cursor = connection.execute(
                            INSERT_EVENT_SQL,
                            (
                                model_key,
                                validated["event_sequence"],
                                validated["step"],
                                validated["type"],
                                amount_value,
                                orig_token,
                                dest_token,
                            ),
                        )
                        # Commit before returning so the caller sees a durable row on success.
                        connection.commit()
                        # Read the generated row id after the commit succeeds.
                        row_id = int(cursor.lastrowid)
                    # Translate SQLite execute or commit errors into JournalWriteError.
                    except sqlite3.Error as exc:
                        # Roll back any partial transaction so no row remains.
                        _rollback_quietly(connection)
                        # Raise a generic error that never includes raw ids or keys.
                        raise JournalWriteError("journal event write failed") from exc
            # Translate a connection-open or connection-close SQLite failure too.
            except sqlite3.Error as exc:
                # Raise the same generic write error without leaking parameters.
                raise JournalWriteError("journal event write failed") from exc
        # Return the new journal row id only after the commit succeeds.
        return row_id

    # Yield one model's events in row id order with tokens as account ids.
    def replay(self, model):
        # Normalize the model key to select only that model's stream.
        model_key = _normalize_model(model)
        # Read all rows under the lock so the connection closes before yielding.
        with self._lock:
            # Always close the short-lived connection after reading the stream rows.
            with contextlib.closing(self._connect()) as connection:
                # Fetch rows in insertion order for deterministic startup replay.
                rows = connection.execute(SELECT_EVENTS_SQL, (model_key,)).fetchall()
        # Validate and yield each row in stored id order without skipping bad rows.
        for row in rows:
            # Read the row id for corruption diagnostics and ordering.
            row_id = row["id"]
            # Convert one stored row into a six-field event or raise JournalCorruptError.
            try:
                # Copy each stored field so validation failures map to this row id.
                event = {
                    "step": row["step"],
                    "event_sequence": row["event_sequence"],
                    "nameOrig": row["orig_token"],
                    "nameDest": row["dest_token"],
                    "type": row["type"],
                    "amount": row["amount"],
                }
                # Require both stored account columns to be exact SHA-256 hex tokens.
                if not _is_token(event["nameOrig"]) or not _is_token(event["nameDest"]):
                    # Reject a malformed token instead of skipping the row.
                    raise ValueError("stored account token is malformed")
                # Apply the same six-field validation used for appended events.
                validated = validate_event(event)
            # Turn every stored-row shape or value failure into the corrupt-row error.
            except (KeyError, TypeError, ValueError, EventContractError) as exc:
                # Name only the row id so corrupt values and tokens are never echoed.
                raise JournalCorruptError(f"journal row {row_id} is malformed") from exc
            # Yield a validated six-field event with tokens in the account-id fields.
            yield validated
