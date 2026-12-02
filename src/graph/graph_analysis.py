
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import networkx as nx

if __package__:
    from .graph_builder import load_sample_transactions, build_transaction_graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.graph.graph_builder import load_sample_transactions, build_transaction_graph


# ============================================================
# 1. CALCULATE DEGREE METRICS
# ============================================================

def calculate_degree_metrics(G):

    account_metrics = []

    for account in G.nodes():

        account_metrics.append({
            "account": account,
            "in_degree": G.in_degree(account),
            "out_degree": G.out_degree(account),
            "unique_senders": len(list(G.predecessors(account))),
            "unique_recipients": len(list(G.successors(account)))
        })

    return account_metrics


# ============================================================
# 2. DISPLAY TOP ACCOUNTS BY DEGREE
# ============================================================

def display_top_accounts(account_metrics):

    df = pd.DataFrame(account_metrics)

    if df.empty:
        print("\nNo account metrics available.")
        return

    print("\n===== TOP ACCOUNTS BY IN-DEGREE =====")

    print(
        df.nlargest(10, "in_degree")[
            ["account", "in_degree", "unique_senders"]
        ].to_string(index=False)
    )

    print("\n===== TOP ACCOUNTS BY OUT-DEGREE =====")

    print(
        df.nlargest(10, "out_degree")[
            ["account", "out_degree", "unique_recipients"]
        ].to_string(index=False)
    )


# ============================================================
# 3. CALCULATE DEGREE CENTRALITY
# ============================================================

def calculate_degree_centrality(G):

    centrality_metrics = []

    total_accounts = G.number_of_nodes()

    if total_accounts <= 1:
        return centrality_metrics

    for account in G.nodes():

        unique_senders = len(list(G.predecessors(account)))
        unique_recipients = len(list(G.successors(account)))

        centrality_metrics.append({
            "account": account,
            "in_degree_centrality": (
                unique_senders / (total_accounts - 1)
            ),
            "out_degree_centrality": (
                unique_recipients / (total_accounts - 1)
            )
        })

    return centrality_metrics


# ============================================================
# 4. DISPLAY DEGREE CENTRALITY
# ============================================================

def display_centrality(centrality_metrics):

    df = pd.DataFrame(centrality_metrics)

    if df.empty:
        print("\nNo centrality metrics available.")
        return

    print("\n===== TOP ACCOUNTS BY IN-DEGREE CENTRALITY =====")

    print(
        df.nlargest(10, "in_degree_centrality").to_string(
            index=False
        )
    )

    print("\n===== TOP ACCOUNTS BY OUT-DEGREE CENTRALITY =====")

    print(
        df.nlargest(10, "out_degree_centrality").to_string(
            index=False
        )
    )


# ============================================================
# 5. ANALYZE CONNECTED COMPONENTS
# ============================================================

def analyze_connected_components(G):

    components = list(nx.weakly_connected_components(G))

    components.sort(key=len, reverse=True)

    print("\n===== CONNECTED COMPONENT ANALYSIS =====")

    print("Total weakly connected components:", len(components))

    print("\nLargest connected components:")

    for index, component in enumerate(components[:10], start=1):

        print(
            f"Component {index}: "
            f"{len(component)} accounts"
        )

    return components


# ============================================================
# 6. ANALYZE COMPONENT SIZE DISTRIBUTION
# ============================================================

def analyze_component_size_distribution(G):

    components = list(nx.weakly_connected_components(G))

    component_sizes = [len(component) for component in components]

    size_distribution = pd.Series(
        component_sizes
    ).value_counts().sort_index()

    print("\n===== COMPONENT SIZE DISTRIBUTION =====")

    print(size_distribution)

    return size_distribution


# ============================================================
# 7. CALCULATE WEIGHTED METRICS
# ============================================================

def calculate_weighted_metrics(G):

    weighted_metrics = []

    for account in G.nodes():

        incoming_edges = list(
            G.in_edges(account, data=True)
        )

        outgoing_edges = list(
            G.out_edges(account, data=True)
        )

        incoming_amounts = [
            data["amount"]
            for _, _, data in incoming_edges
        ]

        outgoing_amounts = [
            data["amount"]
            for _, _, data in outgoing_edges
        ]

        all_amounts = incoming_amounts + outgoing_amounts

        weighted_metrics.append({

            "account": account,

            "total_incoming_amount": sum(incoming_amounts),

            "total_outgoing_amount": sum(outgoing_amounts),

            "average_incoming_amount": (
                np.mean(incoming_amounts)
                if incoming_amounts else 0
            ),

            "average_outgoing_amount": (
                np.mean(outgoing_amounts)
                if outgoing_amounts else 0
            ),

            "highest_transaction_amount": (
                max(all_amounts)
                if all_amounts else 0
            )
        })

    return weighted_metrics


# ============================================================
# 8. DISPLAY WEIGHTED METRICS
# ============================================================

def display_weighted_metrics(weighted_metrics):

    df = pd.DataFrame(weighted_metrics)

    if df.empty:
        print("\nNo weighted metrics available.")
        return

    print("\n===== TOP ACCOUNTS BY TOTAL INCOMING AMOUNT =====")

    print(
        df.nlargest(10, "total_incoming_amount")[
            ["account", "total_incoming_amount"]
        ].to_string(index=False)
    )

    print("\n===== TOP ACCOUNTS BY TOTAL OUTGOING AMOUNT =====")

    print(
        df.nlargest(10, "total_outgoing_amount")[
            ["account", "total_outgoing_amount"]
        ].to_string(index=False)
    )

    print("\n===== TOP ACCOUNTS BY HIGHEST TRANSACTION AMOUNT =====")

    print(
        df.nlargest(10, "highest_transaction_amount")[
            ["account", "highest_transaction_amount"]
        ].to_string(index=False)
    )


# ============================================================
# 9. ANALYZE TRANSACTION TYPES
# ============================================================

def analyze_transaction_types(transactions):

    print("\n===== TRANSACTION TYPE ANALYSIS =====")

    print("\nNumber of transactions by type:")

    print(transactions["type"].value_counts())

    print("\nTotal transaction amount by type:")

    print(
        transactions.groupby("type")["amount"].sum()
    )

    print("\nAverage transaction amount by type:")

    print(
        transactions.groupby("type")["amount"].mean()
    )


# ============================================================
# 10. ANALYZE ACCOUNT-LEVEL TRANSACTION TYPES
# ============================================================

def analyze_account_transaction_types(transactions):

    print("\n===== ACCOUNT-LEVEL TRANSACTION TYPE ANALYSIS =====")

    sent = transactions[
        ["nameOrig", "type", "amount"]
    ].copy()

    sent.columns = ["account", "type", "amount"]

    sent["role"] = "SENT"

    received = transactions[
        ["nameDest", "type", "amount"]
    ].copy()

    received.columns = ["account", "type", "amount"]

    received["role"] = "RECEIVED"

    account_transactions = pd.concat(
        [sent, received],
        ignore_index=True
    )

    account_type_summary = (
        account_transactions
        .groupby(["account", "role", "type"])
        .agg(
            transaction_count=("amount", "size"),
            total_amount=("amount", "sum"),
            average_amount=("amount", "mean")
        )
        .reset_index()
    )

    print("\nSample account-level transaction type summary:")

    print(account_type_summary.head(20).to_string(index=False))

    return account_type_summary


# ============================================================
# 11. CALCULATE ACCOUNT ACTIVITY METRICS
# ============================================================

def calculate_account_activity_metrics(transactions):

    print("\n===== ACCOUNT ACTIVITY ANALYSIS =====")

    sent = transactions[
        ["nameOrig", "amount"]
    ].copy()

    sent.columns = ["account", "amount"]

    sent["role"] = "SENT"

    received = transactions[
        ["nameDest", "amount"]
    ].copy()

    received.columns = ["account", "amount"]

    received["role"] = "RECEIVED"

    activity = pd.concat(
        [sent, received],
        ignore_index=True
    )

    activity_summary = (
        activity
        .groupby(["account", "role"])
        .agg(
            transaction_count=("amount", "size"),
            total_amount=("amount", "sum"),
            average_amount=("amount", "mean")
        )
        .unstack(fill_value=0)
    )

    activity_summary.columns = [
        f"{metric}_{role.lower()}"
        for metric, role in activity_summary.columns
    ]

    activity_summary = activity_summary.reset_index()

    print("\nSample account activity metrics:")

    print(activity_summary.head(10).to_string(index=False))

    return activity_summary


# ============================================================
# 12. CALCULATE ACCOUNT VELOCITY METRICS
# ============================================================

def calculate_account_velocity_metrics(transactions):

    print("\n===== ACCOUNT TRANSACTION VELOCITY ANALYSIS =====")

    velocity_results = []

    # Analyse sent and received activity separately.
    for role, account_column in [
        ("sent", "nameOrig"),
        ("received", "nameDest")
    ]:

        activity = transactions[
            [account_column, "step"]
        ].copy()

        activity.columns = ["account", "step"]

        # Count transactions for each account at each hourly step.
        step_counts = (
            activity
            .groupby(["account", "step"])
            .size()
            .reset_index(name="transaction_count")
        )

        for account, account_data in step_counts.groupby("account"):

            account_data = account_data.sort_values("step")

            steps = account_data["step"].to_numpy()

            counts = account_data["transaction_count"].to_numpy()

            cumulative_counts = np.cumsum(counts)

            for window in [1, 6, 24]:

                # Include the current step and preceding hourly bins.
                lower_indices = np.searchsorted(
                    steps,
                    steps - window + 1,
                    side="left"
                )

                rolling_counts = (
                    cumulative_counts
                    - np.where(
                        lower_indices > 0,
                        cumulative_counts[
                            np.maximum(lower_indices - 1, 0)
                        ],
                        0
                    )
                )

                maximum_velocity = int(rolling_counts.max())

                velocity_results.append({
                    "account": account,
                    f"max_{role}_transactions_{window}h":
                        maximum_velocity
                })

    if not velocity_results:
        return pd.DataFrame(columns=["account"])

    velocity_df = pd.DataFrame(velocity_results)

    velocity_df = (
        velocity_df
        .groupby("account")
        .max()
        .reset_index()
    )

    print("\nSample account velocity metrics:")

    print(velocity_df.head(10).to_string(index=False))

    return velocity_df


# ============================================================
# 13. CALCULATE PRELIMINARY ACCOUNT RISK INDICATORS
# ============================================================

def calculate_account_risk_indicators(
    G,
    transactions,
    activity_metrics,
    velocity_metrics
):

    print("\n===== PRELIMINARY ACCOUNT RISK INDICATORS =====")

    degree_df = pd.DataFrame(calculate_degree_metrics(G))

    weighted_df = pd.DataFrame(calculate_weighted_metrics(G))

    risk_df = (
        degree_df
        .merge(weighted_df, on="account", how="left")
        .merge(activity_metrics, on="account", how="left")
        .merge(velocity_metrics, on="account", how="left")
    )

    numeric_columns = risk_df.select_dtypes(
        include=np.number
    ).columns

    risk_df[numeric_columns] = (
        risk_df[numeric_columns].fillna(0)
    )

    # Use the 95th percentile to identify unusually high
    # values within the current analysis sample.
    indicators = [
        ("in_degree", "high_incoming_connections"),
        ("out_degree", "high_outgoing_connections"),
        ("total_incoming_amount", "high_incoming_amount"),
        ("total_outgoing_amount", "high_outgoing_amount"),
        ("transaction_count_sent", "high_sent_activity"),
        ("transaction_count_received", "high_received_activity"),
        ("max_sent_transactions_1h", "high_sent_velocity"),
        ("max_received_transactions_1h", "high_received_velocity")
    ]

    risk_df["risk_indicator_score"] = 0

    for metric, indicator in indicators:

        if metric not in risk_df.columns:
            risk_df[indicator] = 0
            continue

        threshold = risk_df[metric].quantile(0.95)

        risk_df[indicator] = (
            risk_df[metric] > threshold
        ).astype(int)

        risk_df["risk_indicator_score"] += risk_df[indicator]

    print("\nAccounts with the highest preliminary indicator scores:")

    print(
        risk_df.nlargest(10, "risk_indicator_score")[
            ["account", "risk_indicator_score"]
        ].to_string(index=False)
    )

    return risk_df


# ============================================================
# 14. ANALYZE FRAUD CONNECTIONS
# ============================================================

def analyze_fraud_connections(G):

    print("\n===== FRAUD CONNECTION ANALYSIS =====")

    fraud_edges = [
        (sender, recipient, data)
        for sender, recipient, data in G.edges(data=True)
        if data.get("is_fraud") == 1
    ]

    print("Fraud-labelled transactions:", len(fraud_edges))

    fraud_accounts = {}

    for sender, recipient, data in fraud_edges:

        fraud_accounts.setdefault(sender, 0)
        fraud_accounts.setdefault(recipient, 0)

        fraud_accounts[sender] += 1
        fraud_accounts[recipient] += 1

    fraud_account_df = pd.DataFrame(
        [
            {
                "account": account,
                "fraud_connection_count": count
            }
            for account, count in fraud_accounts.items()
        ]
    )

    if fraud_account_df.empty:

        print("No fraud-labelled connections found in this sample.")

    else:

        print("\nAccounts involved in the most fraud-labelled connections:")

        print(
            fraud_account_df
            .sort_values(
                "fraud_connection_count",
                ascending=False
            )
            .head(10)
            .to_string(index=False)
        )

    return fraud_account_df


# ============================================================
# 15. ANALYZE FRAUD-ASSOCIATED ACCOUNT PATTERNS
# ============================================================

def analyze_fraud_account_patterns(transactions):

    print("\n===== FRAUD-ASSOCIATED ACCOUNT PATTERN ANALYSIS =====")

    fraud_transactions = transactions[
        transactions["isFraud"] == 1
    ].copy()

    print(
        "Fraud-labelled transactions:",
        len(fraud_transactions)
    )

    if fraud_transactions.empty:

        print("No fraud-labelled transactions found.")

        return pd.DataFrame(
            columns=[
                "account",
                "fraud_sent_count",
                "fraud_received_count",
                "total_fraud_involvement"
            ]
        )

    fraud_sent = (
        fraud_transactions
        .groupby("nameOrig")
        .size()
        .rename("fraud_sent_count")
    )

    fraud_received = (
        fraud_transactions
        .groupby("nameDest")
        .size()
        .rename("fraud_received_count")
    )

    fraud_patterns = pd.concat(
        [fraud_sent, fraud_received],
        axis=1
    ).fillna(0)

    fraud_patterns.index.name = "account"

    fraud_patterns = fraud_patterns.reset_index()

    fraud_patterns["total_fraud_involvement"] = (
        fraud_patterns["fraud_sent_count"]
        + fraud_patterns["fraud_received_count"]
    )

    print("\nAccounts with the highest fraud involvement:")

    print(
        fraud_patterns
        .sort_values(
            "total_fraud_involvement",
            ascending=False
        )
        .head(10)
        .to_string(index=False)
    )

    return fraud_patterns


# ============================================================
# 16. EXPORT GRAPH FEATURES
# ============================================================

def export_graph_features(account_metrics, output_path=None):

    print("\n===== EXPORTING GRAPH FEATURES =====")

    if isinstance(account_metrics, pd.DataFrame):

        features_df = account_metrics.copy()

    else:

        features_df = pd.DataFrame(account_metrics)

    if output_path is None:

        project_root = Path(__file__).resolve().parents[2]

        output_path = (
            project_root
            / "data"
            / "processed"
            / "graph_features.csv"
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features_df.to_csv(
        output_path,
        index=False
    )

    print("Features exported successfully!")

    print("Total account records:", len(features_df))

    print("Saved to:", output_path)

    return output_path


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # Load transactions.
    transactions = load_sample_transactions()

    # Build graph.
    G = build_transaction_graph(transactions)

    print("===== GRAPH ANALYSIS SUMMARY =====")

    print("Total accounts:", G.number_of_nodes())

    print("Total transactions:", G.number_of_edges())

    # 1 and 2: Degree metrics.
    account_metrics = calculate_degree_metrics(G)

    display_top_accounts(account_metrics)

    # 3 and 4: Degree centrality.
    centrality_metrics = calculate_degree_centrality(G)

    display_centrality(centrality_metrics)

    # 5 and 6: Connected components.
    analyze_connected_components(G)

    analyze_component_size_distribution(G)

    # 7 and 8: Weighted metrics.
    weighted_metrics = calculate_weighted_metrics(G)

    display_weighted_metrics(weighted_metrics)

    # 9: Overall transaction types.
    analyze_transaction_types(transactions)

    # 10: Account-level transaction types.
    account_type_metrics = analyze_account_transaction_types(
        transactions
    )

    # 11: Account activity.
    activity_metrics = calculate_account_activity_metrics(
        transactions
    )

    # 12: Account velocity.
    velocity_metrics = calculate_account_velocity_metrics(
        transactions
    )

    # 13: Preliminary risk indicators.
    risk_metrics = calculate_account_risk_indicators(
        G,
        transactions,
        activity_metrics,
        velocity_metrics
    )

    # 14: Fraud-labelled graph connections.
    fraud_connections = analyze_fraud_connections(G)

    # 15: Fraud-associated account patterns.
    fraud_patterns = analyze_fraud_account_patterns(
        transactions
    )

    # Prepare a combined account-level feature dataset.
    final_features = risk_metrics.copy()

    final_features = final_features.merge(
        account_type_metrics,
        on="account",
        how="left"
    )

    final_features = final_features.merge(
        fraud_connections,
        on="account",
        how="left"
    )

    final_features = final_features.merge(
        fraud_patterns,
        on="account",
        how="left"
    )

    # 16: Export graph features.
    export_graph_features(final_features)

    print("\n===== GRAPH ANALYSIS COMPLETED =====")


if __name__ == "__main__":
    main()
