
from pathlib import Path
import sys
import networkx as nx

if __package__:
    from .graph_builder import load_sample_transactions, build_transaction_graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.graph.graph_builder import load_sample_transactions, build_transaction_graph


def calculate_degree_metrics(G):
    """Calculate incoming and outgoing transaction metrics."""

    account_metrics = []

    for account in G.nodes():

        # Number of incoming and outgoing transaction edges
        incoming_transactions = G.in_degree(account)
        outgoing_transactions = G.out_degree(account)

        # Number of distinct accounts connected to this account
        unique_senders = len(list(G.predecessors(account)))
        unique_recipients = len(list(G.successors(account)))

        account_metrics.append({
            "account": account,
            "in_degree": incoming_transactions,
            "out_degree": outgoing_transactions,
            "unique_senders": unique_senders,
            "unique_recipients": unique_recipients
        })

    return account_metrics



def calculate_degree_centrality(G):
    """Calculate centrality based on unique connected accounts."""

    total_accounts = G.number_of_nodes()

    if total_accounts <= 1:
        return []

    centrality_metrics = []

    for account in G.nodes():

        # Count distinct accounts, not transaction edges
        unique_senders = len(list(G.predecessors(account)))
        unique_recipients = len(list(G.successors(account)))

        in_centrality = unique_senders / (total_accounts - 1)
        out_centrality = unique_recipients / (total_accounts - 1)

        centrality_metrics.append({
            "account": account,
            "in_centrality": in_centrality,
            "out_centrality": out_centrality
        })

    return centrality_metrics


def display_centrality(centrality_metrics):

    top_incoming = sorted(
        centrality_metrics,
        key=lambda x: x["in_centrality"],
        reverse=True
    )[:10]

    top_outgoing = sorted(
        centrality_metrics,
        key=lambda x: x["out_centrality"],
        reverse=True
    )[:10]

    print("\n===== TOP 10 ACCOUNTS BY IN-DEGREE CENTRALITY =====")

    for account in top_incoming:
        print(
            f"Account: {account['account']} | "
            f"In-degree centrality: {account['in_centrality']:.4f}"
        )

    print("\n===== TOP 10 ACCOUNTS BY OUT-DEGREE CENTRALITY =====")

    for account in top_outgoing:
        print(
            f"Account: {account['account']} | "
            f"Out-degree centrality: {account['out_centrality']:.4f}"
        )


def analyze_connected_components(G):
    """Identify separate groups of connected accounts."""

    components = list(nx.weakly_connected_components(G))

    # Sort components by their size, largest first
    components.sort(key=len, reverse=True)

    print("\n===== CONNECTED COMPONENT ANALYSIS =====")

    print("Total connected components:", len(components))

    print("\n===== TOP 10 LARGEST COMPONENTS =====")

    for index, component in enumerate(components[:10], start=1):

        print(
            f"Component {index} | "
            f"Number of accounts: {len(component)}"
        )

        print("Accounts:", list(component)[:10])


def analyze_component_size_distribution(G):
    """Analyze the number of accounts in each connected component."""

    components = list(nx.weakly_connected_components(G))

    # Calculate the size of every component
    component_sizes = [len(component) for component in components]

    # Count how frequently each component size occurs
    size_distribution = {}

    for size in component_sizes:
        size_distribution[size] = size_distribution.get(size, 0) + 1

    print("\n===== COMPONENT SIZE DISTRIBUTION =====")

    for size, count in sorted(size_distribution.items()):
        print(
            f"Components with {size} accounts: {count}"
        )


def display_top_accounts(account_metrics):

    # Sort accounts by incoming transaction count
    top_incoming = sorted(
        account_metrics,
        key=lambda x: x["in_degree"],
        reverse=True
    )[:10]

    # Sort accounts by outgoing transaction count
    top_outgoing = sorted(
        account_metrics,
        key=lambda x: x["out_degree"],
        reverse=True
    )[:10]

    print("\n===== TOP 10 ACCOUNTS BY IN-DEGREE =====")

    for account in top_incoming:
        print(
            f"Account: {account['account']} | "
            f"Incoming transactions: {account['in_degree']} | "
            f"Unique senders: {account['unique_senders']}"
        )

    print("\n===== TOP 10 ACCOUNTS BY OUT-DEGREE =====")

    for account in top_outgoing:
        print(
            f"Account: {account['account']} | "
            f"Outgoing transactions: {account['out_degree']} | "
            f"Unique recipients: {account['unique_recipients']}"
        )


def main():

    # Load sample transactions
    transactions = load_sample_transactions()

    # Build transaction graph
    G = build_transaction_graph(transactions)

    # Calculate graph metrics
    account_metrics = calculate_degree_metrics(G)
    centrality_metrics = calculate_degree_centrality(G)
    

    print("===== GRAPH ANALYSIS SUMMARY =====")
    print("Total accounts:", G.number_of_nodes())
    print("Total transactions:", G.number_of_edges())

    # Display top accounts
    display_top_accounts(account_metrics)
    display_centrality(centrality_metrics)
    analyze_connected_components(G)
    analyze_component_size_distribution(G)


if __name__ == "__main__":
    main()
