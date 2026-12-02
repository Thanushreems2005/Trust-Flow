
from pathlib import Path
import sys

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Support both module execution and direct file execution
if __package__:
    from .graph_builder import (
        load_transactions,
        build_transaction_graph
    )
else:
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2])
    )

    from src.graph.graph_builder import (
        load_transactions,
        build_transaction_graph
    )


def visualize_transaction_graph(G):
    """Visualize a transaction network."""

    # Assign node colours based on account ID prefix
    node_colors = []

    for node in G.nodes():

        if str(node).startswith("C"):
            node_colors.append("skyblue")

        elif str(node).startswith("M"):
            node_colors.append("lightgreen")

        else:
            node_colors.append("orange")

    # Calculate node positions
    pos = nx.spring_layout(
        G,
        seed=42,
        k=1.5
    )

    # Create figure
    plt.figure(figsize=(16, 12))

    # Draw nodes
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=700,
        edgecolors="black"
    )

    # Draw directed transaction edges
    nx.draw_networkx_edges(
        G,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=15,
        edge_color="gray",
        width=1.2
    )

    # Display account IDs
    nx.draw_networkx_labels(
        G,
        pos,
        font_size=7,
        font_weight="bold"
    )

    # Add legend
    legend_items = [

        Patch(
            facecolor="skyblue",
            edgecolor="black",
            label="Customer-like account (C)"
        ),

        Patch(
            facecolor="lightgreen",
            edgecolor="black",
            label="Merchant-like account (M)"
        ),

        Patch(
            facecolor="orange",
            edgecolor="black",
            label="Other account"
        )
    ]

    plt.legend(
        handles=legend_items,
        loc="upper right"
    )

    plt.title(
        "TrustFlow - Transaction Network Visualization",
        fontsize=16,
        fontweight="bold"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.show()


def main():

    # Number of transactions to visualize
    visualization_limit = 500

    # Load selected transactions
    visualization_sample = load_transactions(
        nrows=visualization_limit
    )

    # Build transaction graph
    G = build_transaction_graph(visualization_sample)

    print("\n===== GRAPH VISUALIZATION =====")

    print(
        "Transactions visualized:",
        len(visualization_sample)
    )

    print(
        "Number of nodes:",
        G.number_of_nodes()
    )

    print(
        "Number of edges:",
        G.number_of_edges()
    )

    # Visualize graph
    visualize_transaction_graph(G)


if __name__ == "__main__":
    main()
