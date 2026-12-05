
from pathlib import Path
import sqlite3

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

CHUNK_SIZE = 100_000

REQUIRED_COLUMNS = [
    "step",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_investigation"
)

DATABASE_PATH = OUTPUT_DIR / "temporal_investigation.db"


# ============================================================
# 2. DATABASE INITIALIZATION
# ============================================================

def connect_database():
    """Create and connect to the dedicated investigation database."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")

    return connection


def initialize_database(connection):
    """
    Create the tables used by the investigation.

    Existing investigation tables are rebuilt each time
    so that every run starts with a clean dataset.
    """

    connection.executescript(
        """
        DROP TABLE IF EXISTS sender_step;
        DROP TABLE IF EXISTS recipient_step;
        DROP TABLE IF EXISTS pair_step;
        DROP TABLE IF EXISTS sender_history;
        DROP TABLE IF EXISTS recipient_new_sender_step;
        DROP TABLE IF EXISTS recipient_history;

        CREATE TABLE sender_step (
            nameOrig TEXT NOT NULL,
            step INTEGER NOT NULL,
            transaction_count INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            fraud_count INTEGER NOT NULL,
            PRIMARY KEY (nameOrig, step)
        );

        CREATE TABLE recipient_step (
            nameDest TEXT NOT NULL,
            step INTEGER NOT NULL,
            transaction_count INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            fraud_count INTEGER NOT NULL,
            PRIMARY KEY (nameDest, step)
        );

        CREATE TABLE pair_step (
            nameOrig TEXT NOT NULL,
            nameDest TEXT NOT NULL,
            step INTEGER NOT NULL,
            transaction_count INTEGER NOT NULL,
            fraud_count INTEGER NOT NULL,
            PRIMARY KEY (nameOrig, nameDest, step)
        );
        """
    )

    connection.commit()


# ============================================================
# 3. CHUNKED DATA INGESTION
# ============================================================

def ingest_dataset(connection):
    """
    Read PaySim in chunks and aggregate:

    1. Sender activity per step.
    2. Recipient activity per step.
    3. Sender-recipient activity per step.

    Repeated account-step records are incrementally combined.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {DATASET_PATH}"
        )

    print("\n===== FULL DATASET INGESTION =====")

    sender_insert = """
        INSERT INTO sender_step (
            nameOrig,
            step,
            transaction_count,
            total_amount,
            fraud_count
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(nameOrig, step)
        DO UPDATE SET
            transaction_count =
                transaction_count + excluded.transaction_count,
            total_amount =
                total_amount + excluded.total_amount,
            fraud_count =
                fraud_count + excluded.fraud_count
    """

    recipient_insert = """
        INSERT INTO recipient_step (
            nameDest,
            step,
            transaction_count,
            total_amount,
            fraud_count
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(nameDest, step)
        DO UPDATE SET
            transaction_count =
                transaction_count + excluded.transaction_count,
            total_amount =
                total_amount + excluded.total_amount,
            fraud_count =
                fraud_count + excluded.fraud_count
    """

    pair_insert = """
        INSERT INTO pair_step (
            nameOrig,
            nameDest,
            step,
            transaction_count,
            fraud_count
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(nameOrig, nameDest, step)
        DO UPDATE SET
            transaction_count =
                transaction_count + excluded.transaction_count,
            fraud_count =
                fraud_count + excluded.fraud_count
    """

    total_processed = 0

    chunks = pd.read_csv(
        DATASET_PATH,
        usecols=REQUIRED_COLUMNS,
        chunksize=CHUNK_SIZE,
    )

    for chunk_number, chunk in enumerate(chunks, start=1):

        # Keep the expected data types consistent.
        chunk["step"] = chunk["step"].astype("int64")
        chunk["amount"] = chunk["amount"].astype("float64")
        chunk["isFraud"] = chunk["isFraud"].astype("int64")

        # ----------------------------------------------------
        # Sender aggregation
        # ----------------------------------------------------

        sender_group = (
            chunk.groupby(
                ["nameOrig", "step"],
                as_index=False,
                sort=False,
            )
            .agg(
                transaction_count=("amount", "size"),
                total_amount=("amount", "sum"),
                fraud_count=("isFraud", "sum"),
            )
        )

        connection.executemany(
            sender_insert,
            sender_group.itertuples(index=False, name=None),
        )

        # ----------------------------------------------------
        # Recipient aggregation
        # ----------------------------------------------------

        recipient_group = (
            chunk.groupby(
                ["nameDest", "step"],
                as_index=False,
                sort=False,
            )
            .agg(
                transaction_count=("amount", "size"),
                total_amount=("amount", "sum"),
                fraud_count=("isFraud", "sum"),
            )
        )

        connection.executemany(
            recipient_insert,
            recipient_group.itertuples(index=False, name=None),
        )

        # ----------------------------------------------------
        # Sender-recipient aggregation
        # ----------------------------------------------------

        pair_group = (
            chunk.groupby(
                ["nameOrig", "nameDest", "step"],
                as_index=False,
                sort=False,
            )
            .agg(
                transaction_count=("isFraud", "size"),
                fraud_count=("isFraud", "sum"),
            )
        )

        connection.executemany(
            pair_insert,
            pair_group.itertuples(index=False, name=None),
        )

        total_processed += len(chunk)

        connection.commit()

        print(
            f"Chunk {chunk_number}: "
            f"{len(chunk):,} rows | "
            f"Total processed: {total_processed:,}"
        )

    print("\nDataset ingestion completed.")
    print(f"Total transactions processed: {total_processed:,}")

    return total_processed


# ============================================================
# 4. CREATE INDEXES
# ============================================================

def create_indexes(connection):
    """Create indexes for temporal queries."""

    print("\n===== CREATING DATABASE INDEXES =====")

    connection.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_sender_step
        ON sender_step(step);

        CREATE INDEX IF NOT EXISTS idx_recipient_step
        ON recipient_step(step);

        CREATE INDEX IF NOT EXISTS idx_pair_recipient
        ON pair_step(nameDest, nameOrig);

        CREATE INDEX IF NOT EXISTS idx_pair_step
        ON pair_step(step);

        CREATE INDEX IF NOT EXISTS idx_pair_recipient_step
        ON pair_step(nameDest, step);
        """
    )

    connection.commit()

    print("Database indexes created.")


# ============================================================
# 5. CALCULATE SENDER HISTORICAL FEATURES
# ============================================================

def build_sender_history(connection):
    """
    Calculate sender history using all strictly earlier steps.

    Features:
        sender_previous_count
        sender_previous_total_amount
        sender_previous_average_amount
    """

    print("\n===== BUILDING SENDER HISTORY =====")

    connection.execute("DROP TABLE IF EXISTS sender_history")

    connection.execute(
        """
        CREATE TABLE sender_history AS

        SELECT
            nameOrig,
            step,

            transaction_count,
            total_amount,

            COALESCE(
                SUM(transaction_count) OVER (
                    PARTITION BY nameOrig
                    ORDER BY step
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ),
                0
            ) AS sender_previous_count,

            COALESCE(
                SUM(total_amount) OVER (
                    PARTITION BY nameOrig
                    ORDER BY step
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ),
                0
            ) AS sender_previous_total_amount

        FROM sender_step
        """
    )

    connection.execute(
        """
        ALTER TABLE sender_history
        ADD COLUMN sender_previous_average_amount REAL
        """
    )

    connection.execute(
        """
        UPDATE sender_history

        SET sender_previous_average_amount =
            CASE
                WHEN sender_previous_count = 0 THEN 0
                ELSE
                    sender_previous_total_amount
                    / sender_previous_count
            END
        """
    )

    connection.execute(
        """
        CREATE INDEX idx_sender_history_key
        ON sender_history(nameOrig, step)
        """
    )

    connection.commit()

    print("Sender historical features calculated.")


# ============================================================
# 6. CALCULATE FIRST-TIME SENDER-RECIPIENT RELATIONSHIPS
# ============================================================

def build_recipient_new_sender_history(connection):
    """
    Find the first step in which each sender transacts
    with each recipient.

    A sender is counted only once for a given recipient.
    """

    print("\n===== IDENTIFYING NEW RECIPIENT SENDERS =====")

    connection.execute(
        "DROP TABLE IF EXISTS recipient_new_sender_step"
    )

    connection.execute(
        """
        CREATE TABLE recipient_new_sender_step AS

        SELECT
            nameDest,
            first_seen_step AS step,
            COUNT(*) AS new_unique_senders

        FROM (
            SELECT
                nameDest,
                nameOrig,
                MIN(step) AS first_seen_step

            FROM pair_step

            GROUP BY
                nameDest,
                nameOrig
        )

        GROUP BY
            nameDest,
            first_seen_step
        """
    )

    connection.execute(
        """
        CREATE INDEX idx_new_sender_step
        ON recipient_new_sender_step(nameDest, step)
        """
    )

    connection.commit()

    print("First-time sender relationships identified.")


# ============================================================
# 7. CALCULATE RECIPIENT HISTORICAL FEATURES
# ============================================================

def build_recipient_history(connection):
    """
    Calculate recipient history using strictly earlier steps.

    Features:
        recipient_previous_count
        recipient_previous_total_amount
        recipient_previous_average_amount
        recipient_previous_unique_senders
    """

    print("\n===== BUILDING RECIPIENT HISTORY =====")

    connection.execute("DROP TABLE IF EXISTS recipient_history")

    connection.execute(
        """
        CREATE TABLE recipient_history AS

        WITH recipient_activity AS (

            SELECT
                r.nameDest,
                r.step,
                r.transaction_count,
                r.total_amount,

                COALESCE(n.new_unique_senders, 0)
                    AS new_unique_senders

            FROM recipient_step r

            LEFT JOIN recipient_new_sender_step n
                ON r.nameDest = n.nameDest
                AND r.step = n.step
        )

        SELECT
            nameDest,
            step,

            transaction_count,
            total_amount,

            COALESCE(
                SUM(transaction_count) OVER (
                    PARTITION BY nameDest
                    ORDER BY step
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ),
                0
            ) AS recipient_previous_count,

            COALESCE(
                SUM(total_amount) OVER (
                    PARTITION BY nameDest
                    ORDER BY step
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ),
                0
            ) AS recipient_previous_total_amount,

            COALESCE(
                SUM(new_unique_senders) OVER (
                    PARTITION BY nameDest
                    ORDER BY step
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND 1 PRECEDING
                ),
                0
            ) AS recipient_previous_unique_senders

        FROM recipient_activity
        """
    )

    connection.execute(
        """
        ALTER TABLE recipient_history
        ADD COLUMN recipient_previous_average_amount REAL
        """
    )

    connection.execute(
        """
        UPDATE recipient_history

        SET recipient_previous_average_amount =
            CASE
                WHEN recipient_previous_count = 0 THEN 0
                ELSE
                    recipient_previous_total_amount
                    / recipient_previous_count
            END
        """
    )

    connection.execute(
        """
        CREATE INDEX idx_recipient_history_key
        ON recipient_history(nameDest, step)
        """
    )

    connection.commit()

    print("Recipient historical features calculated.")


# ============================================================
# 8. STEP-WISE TEMPORAL INVESTIGATION
# ============================================================

def investigate_step_activity(connection):
    """
    Generate activity statistics for every observed step.

    Includes:
        transaction volume
        fraud transaction volume
        unique senders
        unique recipients
    """

    print("\n===== STEP-WISE TEMPORAL INVESTIGATION =====")

    query = """
        WITH sender_metrics AS (

            SELECT
                step,
                SUM(transaction_count) AS transactions,
                SUM(fraud_count) AS fraud_transactions,
                COUNT(*) AS unique_senders

            FROM sender_step

            GROUP BY step
        ),

        recipient_metrics AS (

            SELECT
                step,
                COUNT(*) AS unique_recipients

            FROM recipient_step

            GROUP BY step
        ),

        sender_history_metrics AS (

            SELECT
                s.step,

                SUM(
                    CASE
                        WHEN h.sender_previous_count > 0
                        THEN s.transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_sender_history

            FROM sender_step s

            JOIN sender_history h
                ON s.nameOrig = h.nameOrig
                AND s.step = h.step

            GROUP BY s.step
        ),

        recipient_history_metrics AS (

            SELECT
                r.step,

                SUM(
                    CASE
                        WHEN h.recipient_previous_count > 0
                        THEN r.transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_recipient_history

            FROM recipient_step r

            JOIN recipient_history h
                ON r.nameDest = h.nameDest
                AND r.step = h.step

            GROUP BY r.step
        )

        SELECT
            s.step,
            s.transactions,
            s.fraud_transactions,
            s.unique_senders,
            r.unique_recipients,

            COALESCE(
                sh.transactions_with_sender_history, 0
            ) AS transactions_with_sender_history,

            COALESCE(
                rh.transactions_with_recipient_history, 0
            ) AS transactions_with_recipient_history,

            ROUND(
                100.0 * s.fraud_transactions
                / NULLIF(s.transactions, 0),
                4
            ) AS fraud_percentage

        FROM sender_metrics s

        LEFT JOIN recipient_metrics r
            ON s.step = r.step

        LEFT JOIN sender_history_metrics sh
            ON s.step = sh.step

        LEFT JOIN recipient_history_metrics rh
            ON s.step = rh.step

        ORDER BY s.step
    """

    result = pd.read_sql_query(query, connection)

    output_path = OUTPUT_DIR / "step_temporal_metrics.csv"

    result.to_csv(output_path, index=False)

    print(f"Steps analyzed: {len(result)}")
    print("\nFirst 10 steps:")
    print(result.head(10).to_string(index=False))

    print("\nLast 10 steps:")
    print(result.tail(10).to_string(index=False))

    print(f"\nSaved: {output_path.name}")

    return result


# ============================================================
# 9. SENDER HISTORY OVERVIEW
# ============================================================

def investigate_sender_history(connection):
    """
    Summarize sender history across the complete dataset.
    """

    print("\n===== FULL SENDER HISTORY INVESTIGATION =====")

    query = """
        WITH account_summary AS (

            SELECT
                nameOrig,

                SUM(transaction_count) AS total_transactions,

                COUNT(*) AS active_steps,

                SUM(
                    CASE
                        WHEN sender_previous_count > 0
                        THEN transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_history

            FROM sender_history

            GROUP BY nameOrig
        )

        SELECT
            COUNT(*) AS total_sender_accounts,

            SUM(
                CASE WHEN total_transactions = 1
                THEN 1 ELSE 0 END
            ) AS single_transaction_senders,

            SUM(
                CASE WHEN total_transactions > 1
                THEN 1 ELSE 0 END
            ) AS repeated_transaction_senders,

            SUM(
                CASE WHEN active_steps > 1
                THEN 1 ELSE 0 END
            ) AS senders_across_multiple_steps,

            SUM(
                CASE WHEN transactions_with_history > 0
                THEN 1 ELSE 0 END
            ) AS senders_with_history,

            MAX(total_transactions) AS maximum_transactions,

            MAX(active_steps) AS maximum_active_steps,

            AVG(total_transactions) AS average_transactions

        FROM account_summary
    """

    result = pd.read_sql_query(query, connection)

    output_path = OUTPUT_DIR / "sender_history_overview.csv"

    result.to_csv(output_path, index=False)

    print(result.to_string(index=False))

    print(f"\nSaved: {output_path.name}")

    return result


# ============================================================
# 10. RECIPIENT HISTORY OVERVIEW
# ============================================================

def investigate_recipient_history(connection):
    """
    Summarize recipient history across the complete dataset.
    """

    print("\n===== FULL RECIPIENT HISTORY INVESTIGATION =====")

    query = """
        WITH account_summary AS (

            SELECT
                nameDest,

                SUM(transaction_count) AS total_transactions,

                COUNT(*) AS active_steps,

                SUM(
                    CASE
                        WHEN recipient_previous_count > 0
                        THEN transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_history,

                MAX(recipient_previous_unique_senders)
                    AS maximum_previous_unique_senders

            FROM recipient_history

            GROUP BY nameDest
        )

        SELECT
            COUNT(*) AS total_recipient_accounts,

            SUM(
                CASE WHEN total_transactions = 1
                THEN 1 ELSE 0 END
            ) AS single_transaction_recipients,

            SUM(
                CASE WHEN total_transactions > 1
                THEN 1 ELSE 0 END
            ) AS repeated_transaction_recipients,

            SUM(
                CASE WHEN active_steps > 1
                THEN 1 ELSE 0 END
            ) AS recipients_across_multiple_steps,

            SUM(
                CASE WHEN transactions_with_history > 0
                THEN 1 ELSE 0 END
            ) AS recipients_with_history,

            MAX(total_transactions) AS maximum_transactions,

            MAX(active_steps) AS maximum_active_steps,

            MAX(maximum_previous_unique_senders)
                AS maximum_previous_unique_senders,

            AVG(total_transactions) AS average_transactions

        FROM account_summary
    """

    result = pd.read_sql_query(query, connection)

    output_path = OUTPUT_DIR / "recipient_history_overview.csv"

    result.to_csv(output_path, index=False)

    print(result.to_string(index=False))

    print(f"\nSaved: {output_path.name}")

    return result


# ============================================================
# 11. TEMPORAL FEATURE COVERAGE
# ============================================================

def investigate_feature_coverage(connection):
    """
    Measure how many transactions have historical information.

    Also measures transactions with both sender and
    recipient history available.
    """

    print("\n===== TEMPORAL FEATURE COVERAGE =====")

    query = """
        WITH sender_coverage AS (

            SELECT
                SUM(s.transaction_count) AS total_transactions,

                SUM(
                    CASE
                        WHEN h.sender_previous_count > 0
                        THEN s.transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_history

            FROM sender_step s

            JOIN sender_history h
                ON s.nameOrig = h.nameOrig
                AND s.step = h.step
        ),

        recipient_coverage AS (

            SELECT
                SUM(r.transaction_count) AS total_transactions,

                SUM(
                    CASE
                        WHEN h.recipient_previous_count > 0
                        THEN r.transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_history

            FROM recipient_step r

            JOIN recipient_history h
                ON r.nameDest = h.nameDest
                AND r.step = h.step
        ),

        both_coverage AS (

            SELECT
                SUM(p.transaction_count) AS total_transactions,

                SUM(
                    CASE
                        WHEN sh.sender_previous_count > 0
                         AND rh.recipient_previous_count > 0
                        THEN p.transaction_count
                        ELSE 0
                    END
                ) AS transactions_with_both_histories

            FROM pair_step p

            JOIN sender_history sh
                ON p.nameOrig = sh.nameOrig
                AND p.step = sh.step

            JOIN recipient_history rh
                ON p.nameDest = rh.nameDest
                AND p.step = rh.step
        )

        SELECT
            'Sender history' AS feature_group,
            total_transactions,
            transactions_with_history AS transactions_with_history,

            ROUND(
                100.0 * transactions_with_history
                / NULLIF(total_transactions, 0),
                4
            ) AS coverage_percentage

        FROM sender_coverage

        UNION ALL

        SELECT
            'Recipient history',
            total_transactions,
            transactions_with_history,

            ROUND(
                100.0 * transactions_with_history
                / NULLIF(total_transactions, 0),
                4
            )

        FROM recipient_coverage

        UNION ALL

        SELECT
            'Both histories',
            total_transactions,
            transactions_with_both_histories,

            ROUND(
                100.0 * transactions_with_both_histories
                / NULLIF(total_transactions, 0),
                4
            )

        FROM both_coverage
    """

    result = pd.read_sql_query(query, connection)

    output_path = OUTPUT_DIR / "feature_coverage.csv"

    result.to_csv(output_path, index=False)

    print(result.to_string(index=False))

    print(f"\nSaved: {output_path.name}")

    return result


# ============================================================
# 12. FRAUD VS LEGITIMATE HISTORICAL COMPARISON
# ============================================================

def investigate_fraud_history(connection):
    """
    Compare historical features between fraud-labelled
    and legitimate transactions.

    Each pair-step is weighted by its number of transactions
    belonging to the relevant label.

    These are descriptive comparisons, not causal findings.
    """

    print("\n===== FRAUD VS LEGITIMATE HISTORY =====")

    query = """
        WITH joined_features AS (

            SELECT
                p.transaction_count,
                p.fraud_count,

                (p.transaction_count - p.fraud_count)
                    AS legitimate_count,

                sh.sender_previous_count,
                sh.sender_previous_total_amount,
                sh.sender_previous_average_amount,

                rh.recipient_previous_count,
                rh.recipient_previous_total_amount,
                rh.recipient_previous_average_amount,
                rh.recipient_previous_unique_senders

            FROM pair_step p

            JOIN sender_history sh
                ON p.nameOrig = sh.nameOrig
                AND p.step = sh.step

            JOIN recipient_history rh
                ON p.nameDest = rh.nameDest
                AND p.step = rh.step
        ),

        labelled AS (

            SELECT
                'Fraud' AS transaction_label,
                fraud_count AS weight,

                sender_previous_count,
                sender_previous_total_amount,
                sender_previous_average_amount,

                recipient_previous_count,
                recipient_previous_total_amount,
                recipient_previous_average_amount,
                recipient_previous_unique_senders

            FROM joined_features

            WHERE fraud_count > 0

            UNION ALL

            SELECT
                'Legitimate',
                legitimate_count,

                sender_previous_count,
                sender_previous_total_amount,
                sender_previous_average_amount,

                recipient_previous_count,
                recipient_previous_total_amount,
                recipient_previous_average_amount,
                recipient_previous_unique_senders

            FROM joined_features

            WHERE legitimate_count > 0
        )

        SELECT
            transaction_label,

            SUM(weight) AS transaction_count,

            ROUND(
                1.0 * SUM(
                    sender_previous_count * weight
                ) / NULLIF(SUM(weight), 0),
                4
            ) AS avg_sender_previous_count,

            ROUND(
                1.0 * SUM(
                    sender_previous_total_amount * weight
                ) / NULLIF(SUM(weight), 0),
                2
            ) AS avg_sender_previous_total_amount,

            ROUND(
                1.0 * SUM(
                    sender_previous_average_amount * weight
                ) / NULLIF(SUM(weight), 0),
                2
            ) AS avg_sender_previous_average_amount,

            ROUND(
                1.0 * SUM(
                    recipient_previous_count * weight
                ) / NULLIF(SUM(weight), 0),
                4
            ) AS avg_recipient_previous_count,

            ROUND(
                1.0 * SUM(
                    recipient_previous_total_amount * weight
                ) / NULLIF(SUM(weight), 0),
                2
            ) AS avg_recipient_previous_total_amount,

            ROUND(
                1.0 * SUM(
                    recipient_previous_average_amount * weight
                ) / NULLIF(SUM(weight), 0),
                2
            ) AS avg_recipient_previous_average_amount,

            ROUND(
                1.0 * SUM(
                    recipient_previous_unique_senders * weight
                ) / NULLIF(SUM(weight), 0),
                4
            ) AS avg_recipient_previous_unique_senders,

            ROUND(
                100.0 * SUM(
                    CASE
                        WHEN sender_previous_count > 0
                        THEN weight
                        ELSE 0
                    END
                ) / NULLIF(SUM(weight), 0),
                4
            ) AS sender_history_coverage_percentage,

            ROUND(
                100.0 * SUM(
                    CASE
                        WHEN recipient_previous_count > 0
                        THEN weight
                        ELSE 0
                    END
                ) / NULLIF(SUM(weight), 0),
                4
            ) AS recipient_history_coverage_percentage

        FROM labelled

        GROUP BY transaction_label

        ORDER BY transaction_label
    """

    result = pd.read_sql_query(query, connection)

    output_path = (
        OUTPUT_DIR / "fraud_history_comparison.csv"
    )

    result.to_csv(output_path, index=False)

    print(result.to_string(index=False))

    print(f"\nSaved: {output_path.name}")

    return result


# ============================================================
# 13. DATABASE VALIDATION
# ============================================================

def validate_investigation(connection, total_processed):
    """Check that aggregated transaction totals are consistent."""

    print("\n===== INVESTIGATION VALIDATION =====")

    sender_totals = connection.execute(
        """
        SELECT
            SUM(transaction_count),
            SUM(fraud_count)
        FROM sender_step
        """
    ).fetchone()

    recipient_totals = connection.execute(
        """
        SELECT
            SUM(transaction_count),
            SUM(fraud_count)
        FROM recipient_step
        """
    ).fetchone()

    pair_totals = connection.execute(
        """
        SELECT
            SUM(transaction_count),
            SUM(fraud_count)
        FROM pair_step
        """
    ).fetchone()

    print(f"Original transactions: {total_processed:,}")

    print(f"Sender transaction total: {sender_totals[0]:,}")
    print(f"Recipient transaction total: {recipient_totals[0]:,}")
    print(f"Pair transaction total: {pair_totals[0]:,}")

    print(f"Sender fraud total: {sender_totals[1]:,}")
    print(f"Recipient fraud total: {recipient_totals[1]:,}")
    print(f"Pair fraud total: {pair_totals[1]:,}")

    assert sender_totals[0] == total_processed
    assert recipient_totals[0] == total_processed
    assert pair_totals[0] == total_processed

    assert sender_totals[1] == recipient_totals[1]
    assert sender_totals[1] == pair_totals[1]

    print("\nAll transaction-total validation checks passed.")


# ============================================================
# 14. MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("COMPLETE PAYSim TEMPORAL INVESTIGATION")
    print("=" * 65)

    print(f"\nDataset: {DATASET_PATH}")
    print(f"Chunk size: {CHUNK_SIZE:,}")
    print(f"Output directory: {OUTPUT_DIR}")

    connection = connect_database()

    try:

        # 1. Initialize database.
        initialize_database(connection)

        # 2. Read and aggregate the complete dataset.
        total_processed = ingest_dataset(connection)

        # 3. Create indexes.
        create_indexes(connection)

        # 4. Validate aggregate transaction totals.
        validate_investigation(
            connection,
            total_processed,
        )

        # 5. Calculate sender history.
        build_sender_history(connection)

        # 6. Identify first-time sender-recipient relationships.
        build_recipient_new_sender_history(connection)

        # 7. Calculate recipient history.
        build_recipient_history(connection)

        # 8. Investigate all temporal steps.
        investigate_step_activity(connection)

        # 9. Investigate sender behaviour.
        investigate_sender_history(connection)

        # 10. Investigate recipient behaviour.
        investigate_recipient_history(connection)

        # 11. Measure feature coverage.
        investigate_feature_coverage(connection)

        # 12. Compare fraud and legitimate transactions.
        investigate_fraud_history(connection)

        print("\n" + "=" * 65)
        print("COMPLETE TEMPORAL INVESTIGATION FINISHED")
        print("=" * 65)

        print(f"\nReports saved in:\n{OUTPUT_DIR}")

        print("\nDatabase:")
        print(DATABASE_PATH)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
