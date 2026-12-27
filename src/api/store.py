# Purpose: Provide a stdlib sqlite3 store for aggregate scored-event rows written by the A13b API and a no-write readiness probe.
# Inputs: A configured database path, aggregate score fields (model, scored_at, score, tier, flagged), alert query filters, and GET /ready probe calls.
# Outputs: A scored_events table created on startup if missing, inserted row ids, recent alert rows with only id, model, scored_at, score, tier, and a rollback-only writability result.
# How to run: Imported by src/api/app.py, src/api/scoring.py, tests/test_api_monitor_store.py, and tests/test_api_ready.py; the default path is artifacts/api/trustflow.db.
# Used by: POST /score persistence, GET /alerts queries, and the GET /ready store check; no raw account IDs or input fields are stored.

# Use contextlib.closing so every short-lived SQLite connection is explicitly closed.
import contextlib

# Use math for finite score validation before insertion.
import math

# Use sqlite3 from the Python standard library.
import sqlite3

# Use threading so concurrent writes and reads use one store lock.
import threading

# Resolve the configured database path.
from pathlib import Path

# Keep the exact startup table creation statement with only aggregate columns.
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS scored_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    scored_at TEXT NOT NULL,
    score REAL NOT NULL,
    tier TEXT NOT NULL,
    flagged INTEGER NOT NULL,
    shadow_score REAL,
    shadow_flag INTEGER
)
"""

# Insert one aggregate scored event without storing raw account IDs or input fields.
INSERT_EVENT_SQL = """
INSERT INTO scored_events (
    model, scored_at, score, tier, flagged, shadow_score, shadow_flag
)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""

# Require a store object bound to one database path with startup schema creation.
class ScoreStore:
    # Store the database path, create the parent directory, and create the table if missing.
    def __init__(self, db_path):
        # Resolve the database path once for this store instance.
        self.db_path = Path(db_path)
        # Protect schema setup and reads/writes with one reentrant lock.
        self._lock = threading.RLock()
        # Create the table on startup when it does not exist yet.
        self.ensure_schema()

    # Open a short-lived SQLite connection with row access by column name.
    def _connect(self):
        # Connect to the configured database file with a short busy timeout.
        connection = sqlite3.connect(str(self.db_path), timeout=5.0)
        # Return dictionary-like rows for alert query serialization.
        connection.row_factory = sqlite3.Row
        # Return the configured connection to the caller.
        return connection

    # Probe write access without changing rows using BEGIN IMMEDIATE followed by ROLLBACK.
    def probe_writable(self):
        # Serialize the probe with other store operations using the same store lock.
        with self._lock:
            # Always close the short-lived probe connection after the transaction check.
            with contextlib.closing(self._connect()) as connection:
                # Acquire a write transaction on the same configured SQLite database path.
                connection.execute("BEGIN IMMEDIATE")
                # Roll back immediately so the probe leaves no persistent changes.
                connection.execute("ROLLBACK")
        # Return True only when both probe statements completed successfully.
        return True

    # Create the artifacts parent directory when needed and create or migrate the scored_events table.
    def ensure_schema(self):
        # Create the database parent directory when it is missing.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize schema creation with other store operations.
        with self._lock:
            # Always close the short-lived connection after ensuring the schema.
            with contextlib.closing(self._connect()) as connection:
                # Create the scored_events table if it does not exist.
                connection.execute(CREATE_TABLE_SQL)
                # Read existing columns so pre-A17 databases migrate safely.
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(scored_events)")
                }
                # Add the shadow score column when an old table lacks it.
                if "shadow_score" not in columns:
                    # Append the nullable shadow score column.
                    connection.execute(
                        "ALTER TABLE scored_events ADD COLUMN shadow_score REAL"
                    )
                # Add the shadow flag column when an old table lacks it.
                if "shadow_flag" not in columns:
                    # Append the nullable shadow flag column.
                    connection.execute(
                        "ALTER TABLE scored_events ADD COLUMN shadow_flag INTEGER"
                    )
                # Commit the schema statements.
                connection.commit()
        # Return None because schema creation has no payload.
        return None

    # Insert one scored-event aggregate row and return its auto-generated id.
    def insert_scored_event(
        self,
        model,
        scored_at,
        score,
        tier,
        flagged,
        shadow_score=None,
        shadow_flag=None,
    ):
        # Require a non-empty model key string.
        if not isinstance(model, str) or not model.strip():
            # Report the invalid model key.
            raise ValueError("model must be a non-empty string")
        # Require a non-empty scored_at timestamp string.
        if not isinstance(scored_at, str) or not scored_at.strip():
            # Report the invalid timestamp.
            raise ValueError("scored_at must be a non-empty string")
        # Reject boolean score values before float conversion.
        if isinstance(score, bool):
            # Report the invalid score type.
            raise ValueError("score must be a finite number")
        # Convert the score to float for finite validation.
        score_value = float(score)
        # Require a finite score value.
        if not math.isfinite(score_value):
            # Report the non-finite score.
            raise ValueError("score must be a finite number")
        # Require a non-empty tier string.
        if not isinstance(tier, str) or not tier.strip():
            # Report the invalid tier value.
            raise ValueError("tier must be a non-empty string")
        # Store the flag as SQLite integer 0 or 1.
        flagged_value = 1 if bool(flagged) else 0
        # Validate the optional shadow score when supplied.
        if shadow_score is None:
            # Keep NULL for Model A and old callers.
            shadow_score_value = None
        else:
            # Reject boolean shadow score values before float conversion.
            if isinstance(shadow_score, bool):
                # Report the invalid shadow score type.
                raise ValueError("shadow_score must be a finite number or None")
            # Convert the shadow score to float for finite validation.
            shadow_score_value = float(shadow_score)
            # Require a finite shadow score value.
            if not math.isfinite(shadow_score_value):
                # Report the non-finite shadow score.
                raise ValueError("shadow_score must be a finite number or None")
        # Validate the optional shadow flag when supplied.
        if shadow_flag is None:
            # Keep NULL for Model A and old callers.
            shadow_flag_value = None
        else:
            # Store the shadow flag as SQLite integer 0 or 1.
            shadow_flag_value = 1 if bool(shadow_flag) else 0
        # Serialize the write with other store operations.
        with self._lock:
            # Always close the short-lived connection after the insert.
            with contextlib.closing(self._connect()) as connection:
                # Execute the parameterized insert with aggregate fields only.
                cursor = connection.execute(
                    INSERT_EVENT_SQL,
                    (
                        model.strip().lower(),
                        scored_at.strip(),
                        score_value,
                        tier.strip().upper(),
                        flagged_value,
                        shadow_score_value,
                        shadow_flag_value,
                    ),
                )
                # Commit the inserted row before reading the generated id.
                connection.commit()
                # Read the auto-generated row id before closing the connection.
                row_id = int(cursor.lastrowid)
        # Return the new row id.
        return row_id

    # Return recent flagged alert rows filtered by optional HOLD or VERIFY tier.
    def list_alerts(self, limit=50, tier=None):
        # Reject boolean limits before integer checks.
        if isinstance(limit, bool) or not isinstance(limit, int):
            # Report the invalid limit type.
            raise ValueError("limit must be an integer")
        # Cap the effective alert limit at 200 and keep it at least one.
        effective_limit = min(max(int(limit), 1), 200)
        # Normalize the optional tier filter only when one was supplied.
        selected_tier = None if tier is None else str(tier).strip().upper()
        # Reject tier filters outside the two alert tiers.
        if selected_tier is not None and selected_tier not in ("HOLD", "VERIFY"):
            # Report the unsupported alert tier filter.
            raise ValueError("tier must be HOLD or VERIFY")
        # Start with the flagged-only alert selection and exact public fields.
        query = (
            "SELECT id, model, scored_at, score, tier "
            "FROM scored_events WHERE flagged = 1"
        )
        # Build the parameter tuple for the optional tier filter and limit.
        parameters = []
        # Add the tier condition when a valid alert tier was requested.
        if selected_tier is not None:
            # Filter to the requested alert tier.
            query += " AND tier = ?"
            # Bind the normalized tier string.
            parameters.append(selected_tier)
        # Order most recent rows first by auto-increment id and apply the cap.
        query += " ORDER BY id DESC LIMIT ?"
        # Bind the capped limit as the final parameter.
        parameters.append(effective_limit)
        # Serialize the read and always close the short-lived connection.
        with self._lock, contextlib.closing(self._connect()) as connection:
            # Execute the parameterized alert query.
            rows = connection.execute(query, tuple(parameters)).fetchall()
        # Convert SQLite rows to plain dictionaries with only public fields.
        return [dict(row) for row in rows]
