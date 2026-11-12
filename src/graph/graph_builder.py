
from pathlib import Path

import pandas as pd
import networkx as nx


def load_sample_transactions():
    """Load a small sample of PaySim transactions."""

    # Locate the project root directory
    project_root = Path(__file__).resolve().parents[2]

    dataset_path = (
        project_root
        / "data"
        / "raw"
        / "PS_20174392719_1491204439457_log.csv"
    )

    # Load only the columns required for graph construction
    columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud"
    ]

    df = pd.read_csv(
        dataset_path,
        usecols=columns,
        nrows=100
    )

    return df


def build_transaction_graph(transactions):
    """Build a directed multigraph from transaction records."""

    # MultiDiGraph preserves multiple transactions
    # between the same sender and recipient.
    G = nx.MultiDiGraph()

    for _, row in transactions.iterrows():

        sender = row["nameOrig"]
        recipient = row["nameDest"]

        G.add_edge(
            sender,
            recipient,
            amount=float(row["amount"]),
            transaction_type=row["type"],
            step=int(row["step"]),
            is_fraud=int(row["isFraud"])
        )

    return G


def main():

    # Step 1: Load sample transactions
    transactions = load_sample_transactions()

    # Step 2: Build the transaction graph
    G = build_transaction_graph(transactions)

    # Step 3: Display graph summary
    print("===== TRANSACTION GRAPH SUMMARY =====")

    print("Transactions loaded:", len(transactions))
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    print("Is directed graph:", G.is_directed())
    print("Is multigraph:", G.is_multigraph())

    # Step 4: Display sample transaction edges
    print("\n===== SAMPLE TRANSACTION EDGES =====")

    for edge in list(G.edges(data=True))[:5]:
        print(edge)

    # Step 5: Display sample node connections
    print("\n===== SAMPLE NODE CONNECTIONS =====")

    for node in list(G.nodes())[:5]:

        print(
            f"Node: {node} | "
            f"Incoming transactions: {G.in_degree(node)} | "
            f"Outgoing transactions: {G.out_degree(node)}"
        )


if __name__ == "__main__":
    main()
