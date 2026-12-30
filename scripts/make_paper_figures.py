# Purpose: Generate the four A37 paper figures (P1 framework, P2 illustrative temporal graph, P3 ablation/SHAP, P4 audit sensitivity) from stored JSON under docs only.
# Inputs: <repo>/docs/complete-metrics-raw.json, <repo>/docs/elliptic-raw.json, <repo>/docs/shap-results-raw.json, and <repo>/docs/trust-audit-v2-raw.json.
# Outputs: <repo>/docs/figures/figP1_framework.png, figP2_temporal_graph.png, figP3_ablation_shap.png, and figP4_audit_sensitivity.png at 200 dpi.
# How to run: .venv\Scripts\python.exe scripts\make_paper_figures.py
# Used by: docs/figures.md, the A37 paper-figure deliverable, and tests/test_make_paper_figures.py.

# Use json to read stored aggregate JSON files without opening data/ or models/.
import json

# Use pathlib to resolve repository-relative docs inputs and figure outputs.
from pathlib import Path

# Use matplotlib for headless PNG rendering of all four paper figures.
import matplotlib

# Select the non-interactive Agg backend so rendering works in tests and CI without a display.
matplotlib.use("Agg")

# Use pyplot to build the four concrete paper figures.
import matplotlib.pyplot as plt

# Use numpy for deterministic grid and bar coordinates.
import numpy as np

# Use FancyBboxPatch and FancyArrowPatch for the P1 and P2 schematic boxes and arrows.
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

# Resolve the repository root from this script so default paths work from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Point default docs input paths at <repo>/docs as required by A37.
DEFAULT_DOCS_DIR = REPO_ROOT / "docs"

# Point default figure outputs at <repo>/docs/figures as required by A37.
DEFAULT_OUTPUT_DIR = DEFAULT_DOCS_DIR / "figures"

# Store the exact four output filenames requested for the paper figures.
FIG_P1_NAME = "figP1_framework.png"

# Store the illustrative P2 temporal-graph output filename.
FIG_P2_NAME = "figP2_temporal_graph.png"

# Store the P3 ablation and SHAP output filename.
FIG_P3_NAME = "figP3_ablation_shap.png"

# Store the post-hoc P4 audit sensitivity output filename.
FIG_P4_NAME = "figP4_audit_sensitivity.png"

# Render every paper figure at the repository's 200 dpi paper-figure convention.
DPI = 200

# Use a colourblind-safe palette for PASS/FAIL cells, bars, and schematic blocks.
COLOURS = {
    # Blue encodes stored PASS cells, SHAP bars, and framework data blocks.
    "blue": "#0072B2",
    # Vermilion encodes stored FAIL cells and ablation PR-AUC bars.
    "vermilion": "#D55E00",
    # Green encodes temporally ordered model blocks and illustrative graph nodes.
    "green": "#009E73",
    # Grey encodes not-applicable grid cells and schematic connectors.
    "grey": "#6E6E6E",
}

# Map the three stored audit blocks used by the P4 recount to their exact JSON key paths.
AUDIT_GRID_SPECS = (
    # Audit 1a statuses live under the stored audit_1a estimator rows.
    ("Audit 1a", ("audit_1a", "estimators")),
    # Audit 1b statuses live under the stored audit_1b estimator rows.
    ("Audit 1b", ("audit_1b", "estimators")),
    # Audit 2 statuses live under the stored audit2 estimator rows.
    ("Audit 2", ("audit2", "estimators")),
)

# Store the required post-hoc disclaimer for P4 so captions and figure text match.
P4_NOTE = "Post-hoc summary of stored estimator statuses; not part of the pre-specified audit."

# Store the required illustrative disclaimer for P2 so the schematic cannot be read as empirical graph data.
P2_NOTE = "Illustrative schematic only; not empirical graph data. Step values read from docs/elliptic-raw.json."


# Read a stored JSON file and fail clearly when it is missing.
def _load_json(path):
    # Normalise strings and Path objects into one Path instance.
    source = Path(path)
    # Refuse to continue when the required stored JSON input does not exist.
    if not source.is_file():
        # Raise a clear error naming the missing stored JSON path.
        raise FileNotFoundError(f"Stored JSON file not found: {source}")
    # Open the stored JSON as UTF-8 and parse it with json.
    with source.open("r", encoding="utf-8") as handle:
        # Return the parsed stored object without touching raw data.
        return json.load(handle)


# Walk nested mapping keys and fail clearly when any required stored key is absent.
def _get_required(root, keys, source):
    # Start at the parsed JSON root.
    current = root
    # Track walked keys so errors name the exact missing path.
    walked = []
    # Visit each required key in order.
    for key in keys:
        # Append the current key to the error-path context.
        walked.append(str(key))
        # Refuse a missing key or non-mapping parent instead of silently plotting incomplete data.
        if not isinstance(current, dict) or key not in current:
            # Join the walked path for a precise error message.
            location = ".".join(walked)
            # Raise KeyError naming the missing key and stored file.
            raise KeyError(f"Missing key '{location}' in stored JSON file: {source}")
        # Descend one stored mapping level.
        current = current[key]
    # Return the stored value at the full key path.
    return current


# Load the stored values displayed by the P1 framework figure from docs JSON files.
def load_framework(docs_dir):
    # Normalise the docs directory path.
    docs = Path(docs_dir)
    # Read the stored Elliptic split counts and step bounds.
    elliptic = _load_json(docs / "elliptic-raw.json")
    # Read the stored complete metrics for the frozen model PR-AUC values.
    metrics = _load_json(docs / "complete-metrics-raw.json")
    # Read the stored SHAP metadata for the frozen feature counts.
    shap = _load_json(docs / "shap-results-raw.json")
    # Read the stored trust audit statuses for the audit stage.
    audit = _load_json(docs / "trust-audit-v2-raw.json")
    # Return a framework record whose displayed numbers all come from stored JSON.
    return {
        # Store the Elliptic test split bounds and counts from elliptic-raw.json.
        "elliptic_test": {
            # Read the stored test step range.
            "steps": _get_required(elliptic, ("splits", "test", "steps"), docs / "elliptic-raw.json"),
            # Read the stored test row count.
            "rows": _get_required(elliptic, ("splits", "test", "counts", "rows"), docs / "elliptic-raw.json"),
            # Read the stored labelled test row count.
            "labelled_rows": _get_required(
                elliptic, ("splits", "test", "counts", "labelled_rows"), docs / "elliptic-raw.json"
            ),
            # Read the stored test positive count.
            "positives": _get_required(
                elliptic, ("splits", "test", "counts", "positives"), docs / "elliptic-raw.json"
            ),
        },
        # Store the frozen feature counts from shap-results-raw.json.
        "feature_counts": {
            # Read the Model A feature count.
            "model_a": _get_required(shap, ("models", "model_a", "feature_count"), docs / "shap-results-raw.json"),
            # Read the Model B feature count.
            "model_b": _get_required(shap, ("models", "model_b", "feature_count"), docs / "shap-results-raw.json"),
        },
        # Store the frozen model PR-AUC values from complete-metrics-raw.json.
        "metrics": {
            # Read the stored Model A XGBoost test PR-AUC.
            "model_a": float(
                _get_required(metrics, ("model_a", "xgboost", "pr_auc"), docs / "complete-metrics-raw.json")
            ),
            # Read the stored Model B logistic test PR-AUC.
            "model_b": float(
                _get_required(metrics, ("model_b", "logistic", "pr_auc"), docs / "complete-metrics-raw.json")
            ),
            # Read the stored IEEE-CIS primary XGBoost test PR-AUC.
            "ieee_primary": float(
                _get_required(
                    metrics, ("ieee_cis_primary", "xgboost", "pr_auc"), docs / "complete-metrics-raw.json"
                )
            ),
        },
        # Store the overall audit statuses from trust-audit-v2-raw.json.
        "audits": {
            # Read the stored Audit 1 overall status.
            "audit1": _get_required(audit, ("audit_status", "audit1"), docs / "trust-audit-v2-raw.json"),
            # Read the stored Audit 2 overall status.
            "audit2": _get_required(audit, ("audit_status", "audit2"), docs / "trust-audit-v2-raw.json"),
            # Read the stored required Audit 3 overall status.
            "audit3": _get_required(audit, ("audit_status", "audit3"), docs / "trust-audit-v2-raw.json"),
            # Read the stored hash-guard status.
            "hash_guard": _get_required(audit, ("hash_guard", "status"), docs / "trust-audit-v2-raw.json"),
        },
    }


# Load the stored Elliptic split ranges and counts used by the illustrative P2 temporal graph.
def load_temporal_graph(docs_dir):
    # Normalise the docs directory path.
    docs = Path(docs_dir)
    # Resolve the stored Elliptic JSON path.
    elliptic_path = docs / "elliptic-raw.json"
    # Read the stored Elliptic JSON file.
    elliptic = _load_json(elliptic_path)
    # Build the split record for the three chronological windows.
    splits = {}
    # Read each stored split in chronological order.
    for split_name in ("train", "validation", "test"):
        # Store the split step range and counts read from the JSON path.
        splits[split_name] = {
            # Read the stored step range without retyping its bounds.
            "steps": _get_required(elliptic, ("splits", split_name, "steps"), elliptic_path),
            # Read the stored row count for this split.
            "rows": _get_required(elliptic, ("splits", split_name, "counts", "rows"), elliptic_path),
            # Read the stored labelled row count for this split.
            "labelled_rows": _get_required(
                elliptic, ("splits", split_name, "counts", "labelled_rows"), elliptic_path
            ),
            # Read the stored positive count for this split.
            "positives": _get_required(
                elliptic, ("splits", split_name, "counts", "positives"), elliptic_path
            ),
        }
    # Return the split records plus the stored exploratory window bounds.
    return {
        # Store the three chronological splits.
        "splits": splits,
        # Store the stored pre-step-43 exploratory step bounds.
        "exploratory_before": _get_required(
            elliptic, ("splits", "exploratory", "steps_35_42", "steps"), elliptic_path
        ),
        # Store the stored post-step-43 exploratory step bounds.
        "exploratory_after": _get_required(
            elliptic, ("splits", "exploratory", "steps_43_49", "steps"), elliptic_path
        ),
    }


# Load stored layer-level SHAP shares and recorded ablation PR-AUC values for P3.
def load_ablation_shap(path):
    # Normalise the stored SHAP JSON path.
    source = Path(path)
    # Read the stored SHAP result JSON file.
    raw = _load_json(source)
    # Build the per-model figure data without changing stored floats.
    loaded = {}
    # Walk both stored model keys in documented order.
    for model_key in ("model_a", "model_b"):
        # Read the stored model block.
        block = _get_required(raw, ("models", model_key), source)
        # Build a fresh list of layer rows preserving stored row order.
        rows = []
        # Walk every stored layer-link row.
        for stored_row in _get_required(block, ("layer_link", "rows"), source):
            # Store the exact values needed for the SHAP and ablation bars.
            rows.append(
                {
                    # Keep the stored layer key for traceability.
                    "layer": stored_row["layer"],
                    # Keep the stored human-readable layer label for axis ticks.
                    "label": stored_row["layer_label"],
                    # Keep the stored SHAP share unchanged as a float.
                    "shap_share": float(stored_row["shap_share"]),
                    # Keep the stored ablation row name or None unchanged.
                    "ablation_row": stored_row.get("recorded_ablation_row"),
                    # Keep the stored ablation PR-AUC float or None unchanged.
                    "recorded_pr_auc": (
                        None
                        if stored_row.get("recorded_pr_auc") is None
                        else float(stored_row["recorded_pr_auc"])
                    ),
                    # Keep the stored ablation delta PR-AUC float or None unchanged.
                    "recorded_delta_pr_vs_full": (
                        None
                        if stored_row.get("recorded_delta_pr_vs_full") is None
                        else float(stored_row["recorded_delta_pr_vs_full"])
                    ),
                    # Keep the stored ablated feature count or None unchanged.
                    "recorded_ablation_features": stored_row.get("recorded_ablation_features"),
                }
            )
        # Store this model's title, estimator, and layer rows.
        loaded[model_key] = {
            # Keep the stored model display name.
            "model": _get_required(block, ("model",), source),
            # Keep the stored estimator name.
            "estimator": _get_required(block, ("estimator",), source),
            # Store the ordered layer rows for plotting and tests.
            "rows": rows,
        }
    # Return both models' stored SHAP and ablation values.
    return loaded


# Return the exact stored ablation PR-AUC values that the P3 bars plot.
def plotted_ablation_values(loaded):
    # Build one list per model containing only stored non-null ablation values.
    return {
        # Keep row order so the plotted values align with the loaded layer rows.
        model_key: [
            # Return the exact loaded PR-AUC float for each row that has a stored ablation.
            row["recorded_pr_auc"]
            # Visit every loaded layer row for this model.
            for row in loaded[model_key]["rows"]
            # Exclude rows whose stored ablation PR-AUC is null.
            if row["recorded_pr_auc"] is not None
        ]
        # Walk both model keys in documented order.
        for model_key in ("model_a", "model_b")
    }


# Recount stored pass/fail statuses into the P4 post-hoc sensitivity grid.
def load_audit_sensitivity(path):
    # Normalise the stored raw audit JSON path.
    source = Path(path)
    # Read the stored v2 raw audit JSON file.
    raw = _load_json(source)
    # Build audit-level pass/fail/total counts from stored estimator statuses.
    counts = {}
    # Track per-estimator statuses for each audit block.
    per_audit_statuses = {}
    # Recount each stored audit block named in the P4 grid.
    for label, keys in AUDIT_GRID_SPECS:
        # Read the stored estimator mapping at the exact audit key path.
        estimators = _get_required(raw, keys, source)
        # Refuse a non-mapping estimator block instead of guessing counts.
        if not isinstance(estimators, dict):
            # Raise a clear error naming the malformed stored block.
            raise ValueError(f"Stored audit estimators for {label} are not a mapping in {source}")
        # Collect statuses keyed by estimator identifier for the grid.
        statuses = {}
        # Count stored PASS rows for this audit.
        pass_count = 0
        # Count stored FAIL rows for this audit.
        fail_count = 0
        # Visit every stored estimator row in this audit block.
        for estimator_key, row in estimators.items():
            # Read the stored status string without inventing or recomputing it.
            status = row.get("status") if isinstance(row, dict) else None
            # Refuse any row outside the stored PASS/FAIL vocabulary.
            if status not in ("PASS", "FAIL"):
                # Raise a clear error naming the bad row and source file.
                raise ValueError(f"Unexpected audit status {status!r} for {estimator_key} in {source}")
            # Record this estimator's stored status for the grid.
            statuses[estimator_key] = status
            # Add one to the stored PASS count when the status is PASS.
            if status == "PASS":
                # Increment the stored passing row count.
                pass_count += 1
            # Otherwise the status is the validated FAIL value.
            else:
                # Increment the stored failing row count.
                fail_count += 1
        # Store the recounted pass/fail/total cell for this audit.
        counts[label] = {"pass": pass_count, "fail": fail_count, "total": pass_count + fail_count}
        # Store the per-estimator statuses for grid assembly.
        per_audit_statuses[label] = statuses
    # Use the stored Audit 2 estimator order as the 15-row grid order.
    master_order = list(_get_required(raw, ("audit2", "estimators"), source).keys())
    # Build one grid row per stored estimator identifier.
    grid = []
    # Walk the stored 15-estimator order.
    for estimator_key in master_order:
        # Build the per-audit status map for this estimator row.
        row_statuses = {}
        # Read each audit's status for this estimator or mark not applicable when that audit does not list it.
        for label, _keys in AUDIT_GRID_SPECS:
            # Use the stored status when present, otherwise mark n/a for an audit that does not cover this estimator.
            row_statuses[label] = per_audit_statuses[label].get(estimator_key, "n/a")
        # Append the completed grid row.
        grid.append({"estimator": estimator_key, "statuses": row_statuses})
    # Return the recounted cells and the 15-row sensitivity grid.
    return {"counts": counts, "grid": grid}


# Draw one rounded schematic box with centred text for P1 and P2.
def _draw_box(ax, x, y, width, height, text, edge_colour, face_colour, fontsize=7.0):
    # Add a rounded box patch at the requested data coordinates.
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.0,rounding_size=0.04",
        linewidth=0.9,
        edgecolor=edge_colour,
        facecolor=face_colour,
        zorder=2,
    )
    # Attach the box to the axis.
    ax.add_patch(patch)
    # Write the centred label text inside the box.
    ax.text(
        x + width / 2.0,
        y + height / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1A1A1A",
        linespacing=1.15,
        zorder=3,
    )


# Draw one directed arrow between schematic boxes for P1.
def _draw_arrow(ax, start, end):
    # Add a short rightward arrow patch between adjacent framework boxes.
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color="#333333",
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


# Draw the P1 framework figure from stored JSON values only.
def _plot_framework(framework, output_path):
    # Create a landscape figure wide enough for four framework boxes.
    fig = plt.figure(figsize=(7.2, 2.6))
    # Use the full figure canvas in inch-like coordinates for deterministic box placement.
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    # Set horizontal schematic coordinates.
    ax.set_xlim(0.0, 7.2)
    # Set vertical schematic coordinates.
    ax.set_ylim(0.0, 2.6)
    # Hide axes because the diagram uses patches and text only.
    ax.axis("off")
    # Read the stored Elliptic test split record for the first box text.
    elliptic_test = framework["elliptic_test"]
    # Read the stored feature counts for the second box text.
    feature_counts = framework["feature_counts"]
    # Read the stored model metrics for the third box text.
    metrics = framework["metrics"]
    # Read the stored audit statuses for the fourth box text.
    audits = framework["audits"]
    # Build the first box text only from stored JSON values.
    box1 = (
        "Temporal splits\n"
        f"Elliptic test steps {elliptic_test['steps'][0]}-{elliptic_test['steps'][1]}\n"
        f"{elliptic_test['rows']:,} rows / {elliptic_test['positives']:,} positives"
    )
    # Build the second box text only from stored JSON values.
    box2 = (
        "Feature layers\n"
        f"Model A: {feature_counts['model_a']} features\n"
        f"Model B: {feature_counts['model_b']} features"
    )
    # Build the third box text only from stored JSON values.
    box3 = (
        "Frozen models\n"
        f"Model A XGBoost PR-AUC {metrics['model_a']:.4f}\n"
        f"Model B logistic PR-AUC {metrics['model_b']:.4f}\n"
        f"IEEE XGBoost PR-AUC {metrics['ieee_primary']:.4f}"
    )
    # Build the fourth box text only from stored JSON statuses.
    box4 = (
        "Trust audits\n"
        f"Audit 1: {audits['audit1']}\n"
        f"Audit 2: {audits['audit2']}\n"
        f"Audit 3: {audits['audit3']}\n"
        f"Hash guard: {audits['hash_guard']}"
    )
    # Draw the four framework boxes left to right with shared styling.
    _draw_box(ax, 0.10, 0.55, 1.55, 1.35, box1, COLOURS["blue"], "#EEF5FB")
    # Draw the feature-layer box second.
    _draw_box(ax, 1.95, 0.55, 1.55, 1.35, box2, COLOURS["blue"], "#EEF5FB")
    # Draw the frozen-model box third.
    _draw_box(ax, 3.80, 0.55, 1.55, 1.35, box3, COLOURS["green"], "#E8F5EF")
    # Draw the trust-audit box fourth.
    _draw_box(ax, 5.65, 0.55, 1.45, 1.35, box4, COLOURS["vermilion"], "#FBEEE7")
    # Connect the first box rightward to the second box.
    _draw_arrow(ax, (1.65, 1.225), (1.95, 1.225))
    # Connect the second box rightward to the third box.
    _draw_arrow(ax, (3.50, 1.225), (3.80, 1.225))
    # Connect the third box rightward to the fourth box.
    _draw_arrow(ax, (5.35, 1.225), (5.65, 1.225))
    # Write the framework title above the boxes.
    ax.text(
        3.60,
        2.25,
        "TrustFlow evaluation framework (stored values)",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
    )
    # Write a source note below the boxes.
    ax.text(
        3.60,
        0.20,
        "All numbers read at generation time from docs/*.json; no data/ or models/ files read.",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#333333",
    )
    # Save the P1 framework figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw the P2 illustrative temporal-graph figure from stored split definitions.
def _plot_temporal_graph(temporal, output_path):
    # Create a two-panel figure for the stored timeline and the illustrative graph schematic.
    fig, (timeline_ax, graph_ax) = plt.subplots(
        2, 1, figsize=(7.2, 3.8), gridspec_kw={"height_ratios": [1.0, 1.55]}
    )
    # Read the chronological stored split records for timeline drawing.
    splits = temporal["splits"]
    # Define the chronological split order.
    order = ("train", "validation", "test")
    # Assign the shared colour palette to the three stored windows.
    split_colours = {
        "train": COLOURS["blue"],
        "validation": COLOURS["vermilion"],
        "test": COLOURS["green"],
    }
    # Draw one horizontal rectangle per stored chronological split.
    for split_name in order:
        # Read the stored inclusive start and end step bounds.
        start, end = splits[split_name]["steps"]
        # Draw an inclusive-step block read directly from stored bounds.
        timeline_ax.add_patch(
            plt.Rectangle(
                (start - 0.5, 0.25),
                end - start + 1,
                0.50,
                facecolor=split_colours[split_name],
                edgecolor="white",
            )
        )
        # Format a compact label using only stored split bounds so narrow windows do not overlap.
        label = f"{split_name.title()}\n{start}-{end}"
        # Place the stored-value label at the centre of the stored split block.
        timeline_ax.text(
            (start + end) / 2.0,
            0.50,
            label,
            ha="center",
            va="center",
            color="white",
            fontsize=6.8,
        )
    # Derive the timeline limits from stored split bounds.
    all_starts = [splits[name]["steps"][0] for name in order]
    # Derive the timeline upper limit from stored split ends.
    all_ends = [splits[name]["steps"][1] for name in order]
    # Set timeline x limits from stored stored bounds with half-step padding.
    timeline_ax.set_xlim(min(all_starts) - 0.5, max(all_ends) + 0.5)
    # Set vertical room for the stored-value split labels.
    timeline_ax.set_ylim(0.0, 1.0)
    # Hide y ticks because the timeline is a single horizontal bar.
    timeline_ax.set_yticks([])
    # Label the timeline with the stored step axis.
    timeline_ax.set_xlabel("Time step (stored split bounds)", fontsize=7.0)
    # Title the timeline with the stored chronological windows.
    timeline_ax.set_title("Stored chronological split timeline", fontsize=8.0)
    # Keep only the bottom timeline spine for a clean diagram.
    timeline_ax.spines["top"].set_visible(False)
    # Hide the right timeline spine.
    timeline_ax.spines["right"].set_visible(False)
    # Hide the left timeline spine.
    timeline_ax.spines["left"].set_visible(False)
    # Hide graph axes because the lower panel is a schematic illustration only.
    graph_ax.axis("off")
    # Set illustrative schematic horizontal coordinates.
    graph_ax.set_xlim(0.0, 7.2)
    # Set illustrative schematic vertical coordinates.
    graph_ax.set_ylim(0.0, 2.5)
    # Place illustrative graph columns at three schematic x positions not derived from data.
    node_columns = (0.55, 2.35, 4.15, 5.95)
    # Place illustrative graph rows at two schematic y positions.
    node_rows = (0.75, 1.65)
    # Store illustrative node coordinates for drawing edges and nodes.
    nodes = []
    # Draw three illustrative nodes per schematic column.
    for col_index, x_pos in enumerate(node_columns):
        # Draw the first illustrative node in this column.
        nodes.append((x_pos, node_rows[0] + 0.15 * (col_index % 2)))
        # Draw the second illustrative node in this column.
        nodes.append((x_pos, node_rows[1] - 0.10 * (col_index % 2)))
    # Draw illustrative directed edges from each node to later-column nodes only.
    for left_index in range(0, len(nodes) - 2, 2):
        # Connect left column upper node to the next column lower node.
        graph_ax.add_patch(
            FancyArrowPatch(
                nodes[left_index],
                nodes[left_index + 3],
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.8,
                color=COLOURS["grey"],
                shrinkA=7,
                shrinkB=7,
            )
        )
        # Connect left column lower node to the next column upper node.
        graph_ax.add_patch(
            FancyArrowPatch(
                nodes[left_index + 1],
                nodes[left_index + 2],
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.8,
                color=COLOURS["grey"],
                shrinkA=7,
                shrinkB=7,
            )
        )
        # Whenever a further column exists, add one longer cross-column edge.
        if left_index + 4 < len(nodes):
            # Connect the left upper node to a later-column upper node.
            graph_ax.add_patch(
                FancyArrowPatch(
                    nodes[left_index],
                    nodes[left_index + 4],
                    arrowstyle="-|>",
                    mutation_scale=7,
                    linewidth=0.6,
                    linestyle="--",
                    color=COLOURS["grey"],
                    shrinkA=7,
                    shrinkB=7,
                )
            )
    # Draw the illustrative node circles over the edges.
    for x_pos, y_pos in nodes:
        # Add one illustrative node circle without encoding real raw rows.
        graph_ax.add_patch(
            Circle(
                (x_pos, y_pos),
                radius=0.10,
                facecolor=COLOURS["green"],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        )
    # Label each schematic column with the stored split step bounds where available.
    column_labels = (
        f"train\n{splits['train']['steps'][0]}-{splits['train']['steps'][1]}",
        f"validation\n{splits['validation']['steps'][0]}-{splits['validation']['steps'][1]}",
        f"test\n{splits['test']['steps'][0]}-{splits['test']['steps'][1]}",
        "test continuation",
    )
    # Place the column labels beneath the illustrative nodes.
    for x_pos, label in zip(node_columns, column_labels):
        # Write the illustrative column label.
        graph_ax.text(x_pos, 0.42, label, ha="center", va="center", fontsize=6.5)
    # Write the illustrative disclaimer in the graph panel.
    graph_ax.text(
        3.60,
        2.30,
        "Illustrative temporal graph schematic",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
    )
    # Write the required illustrative statement and stored-source note.
    graph_ax.text(3.60, 0.02, P2_NOTE, ha="center", va="bottom", fontsize=6.0, color="#333333")
    # Use tight layout so the two panels fit within the figure.
    fig.tight_layout()
    # Save the P2 temporal graph figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw the P3 layer-ablation and SHAP figure from stored JSON values only.
def _plot_ablation_shap(loaded, output_path):
    # Create a two-row by two-column figure for both stored models.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4))
    # Walk both stored models in documented order.
    for row_index, model_key in enumerate(("model_a", "model_b")):
        # Read the loaded model record.
        model_record = loaded[model_key]
        # Read the loaded layer rows for this model.
        rows = model_record["rows"]
        # Use the stored layer labels for the y-axis ticks.
        labels = [row["label"] for row in rows]
        # Read the exact stored SHAP shares for the SHAP bars.
        shares = [row["shap_share"] for row in rows]
        # Select the left axis for the SHAP share panel.
        shap_ax = axes[row_index][0]
        # Draw horizontal SHAP share bars using exact stored shares.
        bars = shap_ax.barh(labels, shares, color=COLOURS["blue"])
        # Print the stored SHAP share value to three decimals beside each bar.
        shap_ax.bar_label(bars, labels=[f"{value:.3f}" for value in shares], padding=2.0, fontsize=5.8)
        # Label the SHAP panel with the stored model and estimator names.
        shap_ax.set_title(f"{model_record['model']} ({model_record['estimator']}) SHAP share", fontsize=7.5)
        # Label the SHAP x axis with the stored share unit.
        shap_ax.set_xlabel("SHAP share", fontsize=6.5)
        # Set readable tick sizes for the compact paper panel.
        shap_ax.tick_params(axis="both", labelsize=6.0)
        # Leave horizontal headroom for the value labels.
        shap_ax.set_xlim(0.0, max(shares) * 1.25 if max(shares) > 0 else 1.0)
        # Remove the top and right spines for the SHAP panel.
        shap_ax.spines["top"].set_visible(False)
        # Remove the right SHAP spine.
        shap_ax.spines["right"].set_visible(False)
        # Select the right axis for the recorded ablation panel.
        ablation_ax = axes[row_index][1]
        # Collect loaded rows that carry a stored ablation PR-AUC value.
        ablation_rows = [row for row in rows if row["recorded_pr_auc"] is not None]
        # Build short labels from stored ablation row names and stored layer labels.
        ablation_labels = [
            f"{row['ablation_row']} ({row['label']})" for row in ablation_rows
        ]
        # Read the exact stored PR-AUC values for the ablation bars.
        ablation_values = [row["recorded_pr_auc"] for row in ablation_rows]
        # Read the exact stored delta PR-AUC values for annotation only.
        ablation_deltas = [row["recorded_delta_pr_vs_full"] for row in ablation_rows]
        # Draw horizontal ablation PR-AUC bars using exact stored values.
        ablation_bars = ablation_ax.barh(ablation_labels, ablation_values, color=COLOURS["vermilion"])
        # Print each stored ablation PR-AUC value and stored delta beside its bar.
        ablation_ax.bar_label(
            ablation_bars,
            labels=[
                f"{value:.3f} (delta {delta:+.4f})" if delta is not None else f"{value:.3f}"
                for value, delta in zip(ablation_values, ablation_deltas)
            ],
            padding=2.0,
            fontsize=5.8,
        )
        # Title the ablation panel with the stored model name.
        ablation_ax.set_title(f"{model_record['model']} recorded layer ablation PR-AUC", fontsize=7.5)
        # Label the ablation x axis with the stored metric name.
        ablation_ax.set_xlabel("Recorded PR-AUC", fontsize=6.5)
        # Set readable tick sizes for the compact paper panel.
        ablation_ax.tick_params(axis="both", labelsize=6.0)
        # Leave horizontal headroom for the value annotations.
        ablation_ax.set_xlim(0.0, max(ablation_values) * 1.45 if ablation_values else 1.0)
        # Remove the top and right spines for the ablation panel.
        ablation_ax.spines["top"].set_visible(False)
        # Remove the right ablation spine.
        ablation_ax.spines["right"].set_visible(False)
    # Add a shared figure title above both model rows.
    fig.suptitle("Stored layer ablation PR-AUC and SHAP layer share", fontsize=9.0, y=0.99)
    # Reserve bottom room for the stored-source note.
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    # Write the stored-source note beneath the panels.
    fig.text(
        0.5,
        0.008,
        "All plotted ablation and SHAP values read from docs/shap-results-raw.json.",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#333333",
    )
    # Save the P3 ablation/SHAP figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw the P4 post-hoc audit sensitivity grid from recounted stored statuses only.
def _plot_audit_sensitivity(sensitivity, output_path):
    # Read the recounted audit pass/fail/total cells.
    counts = sensitivity["counts"]
    # Read the 15-estimator grid rows.
    grid = sensitivity["grid"]
    # Create a figure tall enough for all 15 estimator rows plus headers and notes.
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    # Define the three audit column labels shown in the grid.
    column_labels = ("Audit 1a", "Audit 1b", "Audit 2")
    # Set the x axis to the three audit column slots.
    ax.set_xlim(0.0, len(column_labels))
    # Set the y axis to the 15 estimator row slots.
    ax.set_ylim(0.0, len(grid))
    # Hide numeric axes because cells encode stored statuses.
    ax.axis("off")
    # Map stored statuses and not-applicable cells to accessible fill colours.
    status_colours = {
        "PASS": COLOURS["blue"],
        "FAIL": COLOURS["vermilion"],
        "n/a": COLOURS["grey"],
    }
    # Draw one coloured cell per estimator and audit column.
    for row_index, grid_row in enumerate(reversed(grid)):
        # Draw each audit cell across the three columns.
        for col_index, label in enumerate(column_labels):
            # Read the stored status or not-applicable marker for this cell.
            status = grid_row["statuses"][label]
            # Draw the cell rectangle with the status colour.
            ax.add_patch(
                plt.Rectangle(
                    (col_index + 0.02, row_index + 0.06),
                    0.96,
                    0.88,
                    facecolor=status_colours[status],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
            # Write the stored status text inside the cell in white.
            ax.text(
                col_index + 0.5,
                row_index + 0.50,
                status,
                ha="center",
                va="center",
                color="white",
                fontsize=6.5,
                fontweight="bold",
            )
    # Place the estimator labels along the left side of each grid row.
    for row_index, grid_row in enumerate(reversed(grid)):
        # Write the stored estimator key as the row label.
        ax.text(
            -0.05,
            row_index + 0.50,
            grid_row["estimator"],
            ha="right",
            va="center",
            fontsize=6.5,
        )
    # Place each audit column header with its recounted pass/total cell value.
    for col_index, label in enumerate(column_labels):
        # Build the header from the recounted stored counts only.
        cell = counts[label]
        # Format the header as audit name plus recounted pass count over total.
        header = f"{label}\n{cell['pass']}/{cell['total']} PASS"
        # Write the header above the grid column.
        ax.text(
            col_index + 0.5,
            len(grid) + 0.18,
            header,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    # Title the grid with the required post-hoc framing.
    ax.set_title("Trust audit sensitivity grid (post-hoc recount)", fontsize=9.0, pad=34.0)
    # Reserve bottom space for the required post-hoc disclaimer and source note.
    fig.tight_layout(rect=(0.18, 0.075, 0.99, 0.93))
    # Write the required post-hoc disclaimer beneath the grid.
    fig.text(0.5, 0.036, P4_NOTE, ha="center", va="bottom", fontsize=6.5, color="#333333")
    # Write the stored-source note beneath the grid.
    fig.text(
        0.5,
        0.010,
        "Counts recounted from docs/trust-audit-v2-raw.json stored estimator statuses.",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#333333",
    )
    # Save the P4 audit sensitivity figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Load all stored docs JSON inputs and write the four named paper-figure PNGs.
def write_paper_figures(docs_dir=DEFAULT_DOCS_DIR, output_dir=DEFAULT_OUTPUT_DIR):
    # Normalise the docs input directory path.
    docs = Path(docs_dir)
    # Normalise the output directory path.
    destination = Path(output_dir)
    # Create the figure output directory under docs/figures when it is absent.
    destination.mkdir(parents=True, exist_ok=True)
    # Load the stored P1 framework values from docs JSON files.
    framework = load_framework(docs)
    # Load the stored P2 split ranges and counts from docs JSON files.
    temporal = load_temporal_graph(docs)
    # Load the stored P3 ablation and SHAP values from docs JSON.
    ablation = load_ablation_shap(docs / "shap-results-raw.json")
    # Recount the P4 sensitivity grid from the stored v2 audit JSON.
    sensitivity = load_audit_sensitivity(docs / "trust-audit-v2-raw.json")
    # Resolve the exact P1 output path.
    figure1_path = destination / FIG_P1_NAME
    # Resolve the exact P2 output path.
    figure2_path = destination / FIG_P2_NAME
    # Resolve the exact P3 output path.
    figure3_path = destination / FIG_P3_NAME
    # Resolve the exact P4 output path.
    figure4_path = destination / FIG_P4_NAME
    # Render and save the P1 framework figure.
    _plot_framework(framework, figure1_path)
    # Render and save the P2 illustrative temporal graph figure.
    _plot_temporal_graph(temporal, figure2_path)
    # Render and save the P3 ablation and SHAP figure.
    _plot_ablation_shap(ablation, figure3_path)
    # Render and save the P4 audit sensitivity grid.
    _plot_audit_sensitivity(sensitivity, figure4_path)
    # Return the four generated PNG paths for callers and tests.
    return [figure1_path, figure2_path, figure3_path, figure4_path]


# Allow direct execution with the documented command.
if __name__ == "__main__":
    # Generate the four paper figures into the default docs/figures directory.
    written_paths = write_paper_figures()
    # Print each written path so command-line runs show concrete outputs.
    for written_path in written_paths:
        # Print one generated figure path per line.
        print(written_path)
