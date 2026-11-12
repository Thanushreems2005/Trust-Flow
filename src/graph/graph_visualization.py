
from pathlib import Path
import sys

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

if __package__:
    from .graph_builder import load_sample_transactions, build_transaction_graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.graph.graph_builder import load_sample_transactions, build_transaction_graph


def visualize_transaction_graph(G):
    """Visualize a small transaction network."""

    # Assign different colours based on account ID prefix
    node_colors = []

    for node in G.nodes():

        if str(node).startswith("C"):
            node_colors.append("skyblue")

        elif str(node).startswith("M"):
            node_colors.append("lightgreen")

        else:
            node_colors.append("orange")

    # Calculate node positions
    pos = nx.spring_layout(G, seed=42, k=1.5)

    # Create the figure
    plt.figure(figsize=(14, 10))

    # Draw nodes
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=900,
        edgecolors="black"
    )

    # Draw directed transaction edges
    nx.draw_networkx_edges(
        G,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        edge_color="gray",
        width=1.5
    )

    # Display account IDs
    nx.draw_networkx_labels(
        G,
        pos,
        font_size=7,
        font_weight="bold"
    )

    # Add a legend
    legend_items = [
        Patch(facecolor="skyblue", edgecolor="black",
              label="Customer-like account (C)"),
        Patch(facecolor="lightgreen", edgecolor="black",
              label="Merchant-like account (M)")
    ]

    plt.legend(handles=legend_items, loc="upper right")

    plt.title(
        "TrustFlow - Transaction Network Visualization",
        fontsize=15,
        fontweight="bold"
    )

    plt.axis("off")
    plt.tight_layout()

    # Display the graph
    plt.show()


def main():

    # Load the sample transactions
    transactions = load_sample_transactions()

    # Select only 20 transactions for a readable visualization
    small_sample = transactions.head(20)

    # Build the graph
    G = build_transaction_graph(small_sample)

    print("===== GRAPH VISUALIZATION =====")
    print("Transactions visualized:", len(small_sample))
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    # Visualize the graph
    visualize_transaction_graph(G)


if __name__ == "__main__":
    main()
