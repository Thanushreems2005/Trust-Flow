
from pathlib import Path

import pandas as pd
import networkx as nx


def get_dataset_path():
    """Return the path to the original PaySim dataset."""

    project_root = Path(__file__).resolve().parents[2]

    dataset_path = (
        project_root
        / "data"
        / "raw"
        / "PS_20174392719_1491204439457_log.csv"
    )

    return dataset_path


def load_transactions(nrows=None):
    """
    Load PaySim transactions.

    nrows=None  -> Load the complete dataset.
    nrows=100   -> Load only the first 100 transactions.
    nrows=500   -> Load only the first 500 transactions.
    """

    dataset_path = get_dataset_path()

    columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud"
    ]

    transactions = pd.read_csv(
        dataset_path,
        usecols=columns,
        nrows=nrows
    )

    print("Dataset loaded successfully!")
    print("Transactions loaded:", len(transactions))

    return transactions


def load_sample_transactions(nrows=100):
    """Load a limited number of transactions for testing."""

    return load_transactions(nrows=nrows)


def build_transaction_graph(transactions):
    """
    Build a directed multigraph.

    Nodes represent accounts.
    Directed edges represent transactions.
    Edge attributes store transaction information.
    """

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


def display_graph_summary(G, transactions):

    print("\n===== TRANSACTION GRAPH SUMMARY =====")

    print("Transactions loaded:", len(transactions))
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())
    print("Is directed graph:", G.is_directed())
    print("Is multigraph:", G.is_multigraph())

    print("\n===== SAMPLE TRANSACTION EDGES =====")

    for edge in list(G.edges(data=True))[:5]:
        print(edge)


def main():

    # Load first 100 transactions for graph testing
    transactions = load_sample_transactions(100)

    # Build transaction graph
    G = build_transaction_graph(transactions)

    # Display graph summary
    display_graph_summary(G, transactions)


if __name__ == "__main__":
    main()
