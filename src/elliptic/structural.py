# Purpose: Compute the six pre-registered same-time-step structural features on directed Elliptic graphs.
# Inputs: Node table with txId/time_step (labels optional and ignored) and directed edge table txId1/txId2.
# Outputs: One row per node with txId and the six numeric structural columns, all computed within each time step only.
# How to run: Imported by src.elliptic.study and exercised on toy graphs by tests.test_elliptic.
# Used by: The A19 feature set (b) local plus structural and feature set (d) all features.

# Use pandas for the node, edge, and result frames.
import pandas as pd

# Fix the six structural feature names in the preregistered order.
STRUCTURAL_COLUMNS = (
    "struct_in_degree",
    "struct_out_degree",
    "struct_undirected_degree",
    "struct_two_hop_count",
    "struct_mean_pred_in_degree",
    "struct_mean_succ_out_degree",
)


# Compute all six structural features using only same-step directed edges.
def compute_structural_features(nodes, edges):
    # Require the node txId and time_step columns without reading any label column.
    if "txId" not in nodes.columns or "time_step" not in nodes.columns:
        # Refuse a node table missing the structural join keys.
        raise ValueError("node frame must contain txId and time_step columns")
    # Require the directed edge endpoint columns.
    if list(edges.columns) != ["txId1", "txId2"]:
        # Refuse an edge table with the wrong schema.
        raise ValueError("edge frame columns must be exactly ['txId1', 'txId2']")
    # Read node ids in their input order so output rows align predictably.
    node_ids = nodes["txId"].tolist()
    # Read integer time steps in the same node order.
    time_steps = nodes["time_step"].astype(int).tolist()
    # Build a node-to-step lookup used only for same-step edge filtering.
    step_by_node = {}
    # Walk every node to build the lookup and refuse duplicate node ids.
    for node_id, step in zip(node_ids, time_steps):
        # Refuse duplicate node rows instead of silently overwriting a step.
        if node_id in step_by_node:
            # Report the duplicate node id condition.
            raise ValueError("node frame contains duplicate txId values")
        # Store the node time step for edge filtering.
        step_by_node[node_id] = int(step)
    # Build same-step outgoing adjacency sets for every node.
    out_adj = {node_id: set() for node_id in node_ids}
    # Build same-step incoming adjacency sets for every node.
    in_adj = {node_id: set() for node_id in node_ids}
    # Walk each directed edge and keep only compatible same-step edges.
    for source, target in zip(edges["txId1"].tolist(), edges["txId2"].tolist()):
        # Refuse edge endpoints missing from the node table.
        if source not in step_by_node or target not in step_by_node:
            # Report the dangling edge condition without printing any row data.
            raise ValueError("edge endpoint missing from node table")
        # Refuse self-loop edges because the preregistered graph excludes them.
        if source == target:
            # Report the self-loop condition.
            raise ValueError("edge frame contains self-loop edges")
        # Ignore cross-step edges so structural features stay within one time step only.
        if step_by_node[source] != step_by_node[target]:
            # Skip this edge without using its endpoints as same-step neighbours.
            continue
        # Record the directed same-step edge in outgoing adjacency.
        out_adj[source].add(target)
        # Record the directed same-step edge in incoming adjacency.
        in_adj[target].add(source)
    # Compute raw in-degree for every node inside its time step.
    in_degree = {node_id: len(in_adj[node_id]) for node_id in node_ids}
    # Compute raw out-degree for every node inside its time step.
    out_degree = {node_id: len(out_adj[node_id]) for node_id in node_ids}
    # Accumulate result rows in the input node order.
    rows = []
    # Walk every node so all nodes including unknown and cross-step-only nodes receive features.
    for node_id in node_ids:
        # Read distinct same-step predecessors of this node.
        predecessors = in_adj[node_id]
        # Read distinct same-step successors of this node.
        successors = out_adj[node_id]
        # Count distinct same-step neighbours connected in either direction.
        undirected_neighbours = predecessors | successors
        # Collect distinct directed two-hop targets excluding the start node itself.
        two_hop_targets = set()
        # Walk every successor as the intermediate node.
        for intermediate in successors:
            # Walk every successor of the intermediate node.
            for target in out_adj[intermediate]:
                # Exclude paths returning to the starting node from the two-hop count.
                if target != node_id:
                    # Record the reachable two-hop target.
                    two_hop_targets.add(target)
        # Compute mean in-degree of distinct predecessors, defaulting to zero when none.
        if predecessors:
            # Average the in-degrees of all distinct same-step predecessors.
            mean_pred_in_degree = sum(in_degree[pred] for pred in predecessors) / float(
                len(predecessors)
            )
        else:
            # Use zero for nodes with no same-step predecessor.
            mean_pred_in_degree = 0.0
        # Compute mean out-degree of distinct successors, defaulting to zero when none.
        if successors:
            # Average the out-degrees of all distinct same-step successors.
            mean_succ_out_degree = sum(out_degree[succ] for succ in successors) / float(
                len(successors)
            )
        else:
            # Use zero for nodes with no same-step successor.
            mean_succ_out_degree = 0.0
        # Append the six numeric features in the preregistered column order.
        rows.append(
            {
                "txId": node_id,
                "struct_in_degree": float(in_degree[node_id]),
                "struct_out_degree": float(out_degree[node_id]),
                "struct_undirected_degree": float(len(undirected_neighbours)),
                "struct_two_hop_count": float(len(two_hop_targets)),
                "struct_mean_pred_in_degree": float(mean_pred_in_degree),
                "struct_mean_succ_out_degree": float(mean_succ_out_degree),
            }
        )
    # Return a frame with txId plus exactly the six structural feature columns.
    return pd.DataFrame(rows, columns=["txId", *STRUCTURAL_COLUMNS])
