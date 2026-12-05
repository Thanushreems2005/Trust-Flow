
import csv
import sqlite3
from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "graph_processing.db"
)

CSV_PATH = (
    PROJECT_ROOT / "data" / "processed" / "all_graph_accounts.csv"
)


# --------------------------------------------------
# VALIDATE SQLITE DATABASE
# --------------------------------------------------

def validate_database():

    print("\n===== DATABASE VALIDATION =====")

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    # Total unique accounts
    cursor.execute("SELECT COUNT(*) FROM accounts")
    total_accounts = cursor.fetchone()[0]

    # Sender accounts
    cursor.execute("""
        SELECT COUNT(*)
        FROM accounts
        WHERE appears_as_sender = 1
    """)
    sender_accounts = cursor.fetchone()[0]

    # Recipient accounts
    cursor.execute("""
        SELECT COUNT(*)
        FROM accounts
        WHERE appears_as_recipient = 1
    """)
    recipient_accounts = cursor.fetchone()[0]

    # Accounts appearing in both roles
    cursor.execute("""
        SELECT COUNT(*)
        FROM accounts
        WHERE appears_as_sender = 1
        AND appears_as_recipient = 1
    """)
    both_roles = cursor.fetchone()[0]

    # Total outgoing transactions
    cursor.execute("""
        SELECT SUM(outgoing_count)
        FROM accounts
    """)
    total_outgoing = cursor.fetchone()[0]

    # Total incoming transactions
    cursor.execute("""
        SELECT SUM(incoming_count)
        FROM accounts
    """)
    total_incoming = cursor.fetchone()[0]

    # Total fraud sent
    cursor.execute("""
        SELECT SUM(fraud_sent_count)
        FROM accounts
    """)
    fraud_sent = cursor.fetchone()[0]

    # Total fraud received
    cursor.execute("""
        SELECT SUM(fraud_received_count)
        FROM accounts
    """)
    fraud_received = cursor.fetchone()[0]

    # Missing account IDs
    cursor.execute("""
        SELECT COUNT(*)
        FROM accounts
        WHERE account IS NULL OR TRIM(account) = ''
    """)
    missing_accounts = cursor.fetchone()[0]

    connection.close()

    results = {
        "Total unique accounts": total_accounts,
        "Sender accounts": sender_accounts,
        "Recipient accounts": recipient_accounts,
        "Accounts in both roles": both_roles,
        "Outgoing transactions": total_outgoing,
        "Incoming transactions": total_incoming,
        "Fraud sent": fraud_sent,
        "Fraud received": fraud_received,
        "Missing account IDs": missing_accounts
    }

    for name, value in results.items():
        print(f"{name}: {value:,}")

    return results


# --------------------------------------------------
# VALIDATE EXPORTED CSV
# --------------------------------------------------

def validate_csv():

    print("\n===== CSV VALIDATION =====")

    total_rows = 0
    missing_values = 0

    outgoing_total = 0
    incoming_total = 0

    fraud_sent_total = 0
    fraud_received_total = 0

    with open(
        CSV_PATH,
        mode="r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = [
            "account",
            "outgoing_count",
            "incoming_count",
            "fraud_sent_count",
            "fraud_received_count"
        ]

        if not reader.fieldnames or not all(
            column in reader.fieldnames
            for column in required_columns
        ):
            raise ValueError(
                "CSV is missing one or more required columns."
            )

        for row in reader:

            total_rows += 1

            # Check missing values in every exported column
            if any(
                value is None or value.strip() == ""
                for value in row.values()
            ):
                missing_values += 1

            outgoing_total += int(row["outgoing_count"])
            incoming_total += int(row["incoming_count"])

            fraud_sent_total += int(row["fraud_sent_count"])
            fraud_received_total += int(
                row["fraud_received_count"]
            )

    print("CSV account records:", f"{total_rows:,}")
    print("Rows containing missing values:", f"{missing_values:,}")
    print("Outgoing transaction total:", f"{outgoing_total:,}")
    print("Incoming transaction total:", f"{incoming_total:,}")
    print("Fraud sent total:", f"{fraud_sent_total:,}")
    print("Fraud received total:", f"{fraud_received_total:,}")

    return {
        "total_rows": total_rows,
        "missing_values": missing_values,
        "outgoing_total": outgoing_total,
        "incoming_total": incoming_total,
        "fraud_sent_total": fraud_sent_total,
        "fraud_received_total": fraud_received_total
    }


# --------------------------------------------------
# COMPARE DATABASE AND CSV
# --------------------------------------------------

def compare_results(database, csv_results):

    print("\n===== FINAL VALIDATION =====")

    checks = {
        "CSV rows match database accounts":
            csv_results["total_rows"] == database["Total unique accounts"],

        "CSV outgoing total matches database":
            csv_results["outgoing_total"] == database["Outgoing transactions"],

        "CSV incoming total matches database":
            csv_results["incoming_total"] == database["Incoming transactions"],

        "CSV fraud sent matches database":
            csv_results["fraud_sent_total"] == database["Fraud sent"],

        "CSV fraud received matches database":
            csv_results["fraud_received_total"] == database["Fraud received"],

        "No missing CSV values":
            csv_results["missing_values"] == 0,

        "No missing account IDs":
            database["Missing account IDs"] == 0
    }

    for description, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{description}: {status}")

    if all(checks.values()):
        print("\nALL VALIDATION CHECKS PASSED!")
    else:
        print("\nVALIDATION FAILED. Investigate the failed checks.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("===== TRUSTFLOW ACCOUNT DATA VALIDATION =====")

    database_results = validate_database()

    csv_results = validate_csv()

    compare_results(database_results, csv_results)


if __name__ == "__main__":
    main()
