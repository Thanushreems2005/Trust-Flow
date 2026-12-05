
from pathlib import Path
import sqlite3
import csv
import time

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

CHUNK_SIZE = 100_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

DATABASE_PATH = OUTPUT_DIR / "graph_processing.db"

ACCOUNT_CSV_PATH = OUTPUT_DIR / "all_graph_accounts.csv"

SUMMARY_PATH = OUTPUT_DIR / "graph_summary.txt"


# ============================================================
# 1. CREATE OUTPUT DIRECTORY
# ============================================================

def create_output_directory():
    """Create the processed data directory if necessary."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 2. CREATE DATABASE AND ACCOUNT TABLE
# ============================================================

def create_database():
    """
    Create SQLite database and account table.

    Each account will have one row.

    Incoming metrics represent transactions received.
    Outgoing metrics represent transactions sent.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    # Start fresh whenever the complete pipeline is run.
    cursor.execute("DROP TABLE IF EXISTS accounts")

    cursor.execute("""
        CREATE TABLE accounts (

            account TEXT PRIMARY KEY,

            appears_as_sender INTEGER DEFAULT 0,

            appears_as_recipient INTEGER DEFAULT 0,

            outgoing_count INTEGER DEFAULT 0,

            incoming_count INTEGER DEFAULT 0,

            total_outgoing_amount REAL DEFAULT 0,

            total_incoming_amount REAL DEFAULT 0,

            fraud_sent_count INTEGER DEFAULT 0,

            fraud_received_count INTEGER DEFAULT 0

        )
    """)

    connection.commit()

    return connection


# ============================================================
# 3. INSERT OR UPDATE SENDER METRICS
# ============================================================

def update_sender_metrics(connection, sender_stats):
    """
    Store outgoing transaction metrics for each sender.

    Multiple batches may contain the same account.
    Therefore, existing account metrics are updated.
    """

    query = """
        INSERT INTO accounts (
            account,
            appears_as_sender,
            outgoing_count,
            total_outgoing_amount,
            fraud_sent_count
        )

        VALUES (?, 1, ?, ?, ?)

        ON CONFLICT(account) DO UPDATE SET

            appears_as_sender = 1,

            outgoing_count =
                outgoing_count + excluded.outgoing_count,

            total_outgoing_amount =
                total_outgoing_amount + excluded.total_outgoing_amount,

            fraud_sent_count =
                fraud_sent_count + excluded.fraud_sent_count
    """

    records = [
        (
            str(row.nameOrig),
            int(row.outgoing_count),
            float(row.total_outgoing_amount),
            int(row.fraud_sent_count)
        )
        for row in sender_stats.itertuples(index=False)
    ]

    connection.executemany(query, records)


# ============================================================
# 4. INSERT OR UPDATE RECIPIENT METRICS
# ============================================================

def update_recipient_metrics(connection, recipient_stats):
    """
    Store incoming transaction metrics for each recipient.

    Multiple batches may contain the same account.
    Existing account metrics are updated.
    """

    query = """
        INSERT INTO accounts (
            account,
            appears_as_recipient,
            incoming_count,
            total_incoming_amount,
            fraud_received_count
        )

        VALUES (?, 1, ?, ?, ?)

        ON CONFLICT(account) DO UPDATE SET

            appears_as_recipient = 1,

            incoming_count =
                incoming_count + excluded.incoming_count,

            total_incoming_amount =
                total_incoming_amount + excluded.total_incoming_amount,

            fraud_received_count =
                fraud_received_count + excluded.fraud_received_count
    """

    records = [
        (
            str(row.nameDest),
            int(row.incoming_count),
            float(row.total_incoming_amount),
            int(row.fraud_received_count)
        )
        for row in recipient_stats.itertuples(index=False)
    ]

    connection.executemany(query, records)


# ============================================================
# 5. PROCESS ONE TRANSACTION CHUNK
# ============================================================

def process_transaction_chunk(connection, transactions):
    """
    Calculate sender and recipient metrics for one batch.

    This function does not build a NetworkX graph.
    It calculates account-level transaction relationships.
    """

    # --------------------------------------------------------
    # Sender metrics
    # --------------------------------------------------------

    sender_stats = (
        transactions
        .groupby("nameOrig")
        .agg(
            outgoing_count=("nameDest", "size"),

            total_outgoing_amount=("amount", "sum"),

            fraud_sent_count=("isFraud", "sum")
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Recipient metrics
    # --------------------------------------------------------

    recipient_stats = (
        transactions
        .groupby("nameDest")
        .agg(
            incoming_count=("nameOrig", "size"),

            total_incoming_amount=("amount", "sum"),

            fraud_received_count=("isFraud", "sum")
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Store metrics in SQLite
    # --------------------------------------------------------

    update_sender_metrics(
        connection,
        sender_stats
    )

    update_recipient_metrics(
        connection,
        recipient_stats
    )


# ============================================================
# 6. PROCESS COMPLETE PAYSIM DATASET
# ============================================================

def process_complete_dataset():
    """
    Read the entire PaySim dataset in batches.

    Each batch is processed independently.
    Account metrics are accumulated in SQLite.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {DATASET_PATH}"
        )

    print("===== FULL DATASET GRAPH PROCESSING =====")

    print("Dataset:", DATASET_PATH)

    print("Chunk size:", CHUNK_SIZE)

    connection = create_database()

    columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud"
    ]

    total_transactions = 0

    fraud_transactions = 0

    start_time = time.time()

    try:

        reader = pd.read_csv(
            DATASET_PATH,
            usecols=columns,
            dtype={
                "nameOrig": "string",
                "nameDest": "string"
            },
            chunksize=CHUNK_SIZE
        )

        for batch_number, transactions in enumerate(
            reader,
            start=1
        ):

            # Calculate account-level metrics
            process_transaction_chunk(
                connection,
                transactions
            )

            # Update dataset counters
            batch_transactions = len(transactions)

            batch_fraud = int(
                transactions["isFraud"].sum()
            )

            total_transactions += batch_transactions

            fraud_transactions += batch_fraud

            # Commit each batch
            connection.commit()

            elapsed_time = time.time() - start_time

            print(
                f"Batch {batch_number} | "
                f"Transactions: {total_transactions:,} | "
                f"Fraud: {fraud_transactions:,} | "
                f"Time: {elapsed_time:.2f} seconds"
            )

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()

    elapsed_time = time.time() - start_time

    print("\nDataset processing completed!")

    print("Total transactions:", f"{total_transactions:,}")

    print("Fraud transactions:", f"{fraud_transactions:,}")

    print("Processing time:", f"{elapsed_time:.2f} seconds")

    return total_transactions, fraud_transactions, elapsed_time


# ============================================================
# 7. EXPORT COMPLETE ACCOUNT LIST
# ============================================================

def export_all_accounts():
    """
    Export every unique account from SQLite into CSV.

    Uses fetchmany() to avoid loading all accounts
    into Pandas or Python memory at once.
    """

    print("\n===== EXPORTING ACCOUNT DATA =====")

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    query = """
        SELECT
            account,
            appears_as_sender,
            appears_as_recipient,
            outgoing_count,
            incoming_count,
            total_outgoing_amount,
            total_incoming_amount,
            fraud_sent_count,
            fraud_received_count

        FROM accounts

        ORDER BY account
    """

    cursor.execute(query)

    total_accounts = 0

    with open(
        ACCOUNT_CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "account",
            "appears_as_sender",
            "appears_as_recipient",
            "outgoing_count",
            "incoming_count",
            "total_outgoing_amount",
            "total_incoming_amount",
            "fraud_sent_count",
            "fraud_received_count"
        ])

        while True:

            records = cursor.fetchmany(10_000)

            if not records:
                break

            writer.writerows(records)

            total_accounts += len(records)

    connection.close()

    print("Unique accounts exported:", f"{total_accounts:,}")

    print("CSV saved to:", ACCOUNT_CSV_PATH)

    return total_accounts


# ============================================================
# 8. GENERATE GRAPH SUMMARY
# ============================================================

def generate_graph_summary(
    total_transactions,
    fraud_transactions,
    total_accounts,
    elapsed_time
):
    """Generate a summary report for faculty verification."""

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            SUM(appears_as_sender),
            SUM(appears_as_recipient),
            SUM(outgoing_count),
            SUM(incoming_count),
            SUM(fraud_sent_count),
            SUM(fraud_received_count)

        FROM accounts
    """)

    results = cursor.fetchone()

    sender_accounts = results[0] or 0

    recipient_accounts = results[1] or 0

    outgoing_transactions = results[2] or 0

    incoming_transactions = results[3] or 0

    fraud_sent = results[4] or 0

    fraud_received = results[5] or 0

    connection.close()

    summary = [
        "===== TRUSTFLOW FULL GRAPH SUMMARY =====",
        "",
        f"Total transactions processed: {total_transactions:,}",
        f"Fraud-labelled transactions: {fraud_transactions:,}",
        f"Unique accounts: {total_accounts:,}",
        f"Accounts appearing as senders: {sender_accounts:,}",
        f"Accounts appearing as recipients: {recipient_accounts:,}",
        f"Outgoing transaction records: {outgoing_transactions:,}",
        f"Incoming transaction records: {incoming_transactions:,}",
        f"Fraud sent involvement: {fraud_sent:,}",
        f"Fraud received involvement: {fraud_received:,}",
        f"Processing time: {elapsed_time:.2f} seconds",
        "",
        "Outgoing transaction count matches processed transaction count: "
        f"{outgoing_transactions == total_transactions}",
        "Incoming transaction count matches processed transaction count: "
        f"{incoming_transactions == total_transactions}",
        "",
        "Database:",
        str(DATABASE_PATH),
        "",
        "Account CSV:",
        str(ACCOUNT_CSV_PATH)
    ]

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(summary))

    print("\n".join(summary))

    print("\nSummary saved to:", SUMMARY_PATH)


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    create_output_directory()

    # Process all transactions in batches
    (
        total_transactions,
        fraud_transactions,
        elapsed_time
    ) = process_complete_dataset()

    # Export all unique accounts
    total_accounts = export_all_accounts()

    # Generate verification report
    generate_graph_summary(
        total_transactions,
        fraud_transactions,
        total_accounts,
        elapsed_time
    )

    print("\n===== FULL GRAPH PROCESSING COMPLETED =====")


if __name__ == "__main__":
    main()
