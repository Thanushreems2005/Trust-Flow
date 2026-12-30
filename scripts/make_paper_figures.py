# Purpose: Build the five A37b/P5 paper figures (framework, temporal graph, ablation+SHAP, audit sensitivity, confusion matrices + GraphSAGE) from stored aggregate docs/*.json files.
# Inputs: <repo>/docs/graph-ablation-raw.json, <repo>/docs/shap-results-raw.json, <repo>/docs/trust-audit-v2-raw.json, <repo>/docs/complete-metrics-raw.json, and <repo>/docs/graphsage-raw.json (aggregates only).
# Outputs: <repo>/docs/figures/figP1_framework.png, figP2_temporal_graph.png, figP3_ablation_shap.png, figP4_audit_sensitivity.png, and figP5_confusion_graphsage.png (200 dpi).
# How to run: .venv\Scripts\python.exe scripts\make_paper_figures.py
# Used by: body.tex.

# Use json to read stored aggregate JSON files without opening raw data or models.
import json

# Use pathlib to resolve repository-relative docs inputs and figure outputs.
from pathlib import Path

# Use matplotlib for headless PNG rendering of all five paper figures.
import matplotlib

# Select the non-interactive Agg backend so rendering works in tests and CI without a display.
matplotlib.use("Agg")

# Use pyplot to create the five concrete paper figures.
import matplotlib.pyplot as plt

# Use FancyBboxPatch, FancyArrowPatch, and Circle for schematic boxes and temporal-graph marks.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

# Use numpy for deterministic bar positions and audit-grid arrays.
import numpy as np

# Point stored aggregate inputs at <repo>/docs so the generator reads the repository's stored JSON files.
DOCS = Path(__file__).resolve().parent.parent / "docs"

# Point figure outputs at <repo>/docs/figures so generated PNGs land beside the existing figures.
OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

# Use an Okabe-Ito colourblind-safe palette shared by all five paper figures.
BLUE, VERM, GREEN, ORANGE, SKY, GREY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#8c8c8c"

# Set compact paper typography and remove top/right spines globally for consistent panel styling.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6,
                     # Keep the top/right spines hidden in every panel through the shared rc settings.
                     "axes.spines.top": False, "axes.spines.right": False})

# Load a named stored JSON aggregate from the docs directory using UTF-8.
def load(name):
    # Return the parsed stored JSON object for the requested aggregate filename.
    return json.loads((DOCS / name).read_text(encoding="utf-8"))

# Draw a rounded schematic box with a bold optional first line for P1 and P2 layouts.
def box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", ls="-", fs=7.2, bold_first=True):
    # Add the rounded box patch at the supplied data coordinates and styling.
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.8, ls=ls))
    # Split the label into lines so each line can be centred independently.
    lines = text.split("\n")
    # Count label lines to distribute them vertically inside the box.
    n = len(lines)
    # Visit each label line from top to bottom.
    for i, ln in enumerate(lines):
        # Compute the vertical centre of this line using compact paper line spacing.
        yy = y + h / 2 + (n / 2 - i - 0.5) * (fs * 0.2)
        # Place the line text centred horizontally and bold only when requested for the first line.
        ax.text(x + w / 2, yy, ln, ha="center", va="center", fontsize=fs,
                # Bold the first line only when this box requests a bold heading.
                fontweight="bold" if (i == 0 and bold_first) else "normal")

# Draw a directed schematic arrow between two coordinates for the framework figures.
def arrow(ax, p, q, ls="-", color="#333333", rad=0.0):
    # Add a FancyArrowPatch with the supplied colour, line style, and curvature.
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color, ls=ls,
                                 # Apply the requested curvature so arrows can arc around labels.
                                 connectionstyle=f"arc3,rad={rad}"))

# ---------- P1: research framework ----------
# Define the earlier P1 framework layout retained from the paper script; the revised definition below overrides it.
def fig_framework():
    # Create the earlier 7.0 x 2.45 inch P1 canvas that the later layout replaces.
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    # Set fixed schematic coordinates and hide axes because the framework is drawn as patches.
    ax.set_xlim(0, 100); ax.set_ylim(0, 35); ax.axis("off")
    # Set the earlier box width, gap, left margin, bottom, and height in schematic units.
    w, g, x0, y, h = 17.6, 2.5, 1.0, 19.0, 13.0
    # List the earlier five framework boxes with their titles and bodies.
    items = [
        # First box names the datasets used by the study.
        ("Data", "PaySim, ATO stream\n(synthetic)\nIEEE-CIS, Elliptic\n(public)"),
        # Second box states the chronological split rule.
        ("Chronological split", "train / validation /\ntest by time step;\nno random shuffling"),
        # Third box states the pre-event feature rule.
        ("Pre-event features", "state before the event;\nsender behaviour,\nrecipient graph;\nupdate after scoring"),
        # Fourth box states the validation-then-freeze model rule.
        ("Fit and freeze", "model and threshold\nchosen on validation;\nSHA-256 of model files"),
        # Fifth box states the single test-window evaluation and audits.
        ("Evaluate once", "test window scored once;\nPR-AUC, graph ablation,\ntrust audits"),
    # Close the earlier framework item list after all five boxes are declared.
    ]
    # Collect each box's left x coordinate so arrows can connect adjacent boxes.
    xs = []
    # Draw the five earlier framework boxes and arrows between them.
    for i, (t, b) in enumerate(items):
        # Compute this box's x coordinate from the schema.
        x = x0 + i * (w + g); xs.append(x)
        # Draw this box with blue styling for the first four blocks and orange for evaluation.
        box(ax, x, y, w, h, t + "\n" + b, fc="#eaf3fb" if i < 4 else "#fdf0e6")
        # Connect each box after the first to its left neighbour.
        if i:
            # Draw a rightward arrow across the gap from the previous box.
            arrow(ax, (xs[i - 1] + w + 0.3, y + h / 2), (x - 0.3, y + h / 2))
    # Draw the earlier serving-prototype box beneath the middle boxes.
    box(ax, xs[2], 2.0, 2 * w + g + 22, 11.0,
        # Label the earlier serving box with its HTTP endpoints and response tiers.
        "Serving prototype (HTTP)\nPOST /score  \u2192  score, tier (HOLD / VERIFY / ALLOW), top-3 SHAP reasons;  /monitor, /alerts",
        # Use the earlier serving box's green tint and compact font size.
        fc="#eaf6f1", fs=7.2)
    # Connect the fourth framework box downward to the serving-prototype box.
    arrow(ax, (xs[3] + w / 2, y - 0.4), (xs[3] + w / 2, 13.4))
    # Add the earlier italic note about which models use the state engine.
    ax.text(1.0, 8.0, "Model A (PaySim) and Model B (ATO) use the\nstate engine. IEEE-CIS and Elliptic use\ndataset-specific features.", fontsize=6.8, va="center", ha="left", color="#444444", style="italic")
    # Save the earlier P1 layout at 200 dpi if this definition is called directly.
    fig.savefig(OUT / "figP1_framework.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# ---------- P2: temporal graph schematic ----------
# Define the earlier P2 temporal-graph layout retained from the paper script; the revised definition below overrides it.
def fig_temporal():
    # Create the earlier narrow 3.45 x 2.5 inch P2 canvas that the later layout replaces.
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    # Set fixed schematic coordinates and hide axes because the graph is illustrative only.
    ax.set_xlim(0, 100); ax.set_ylim(0, 72); ax.axis("off")
    # List the three earlier earlier-event sender nodes with their y positions and time labels.
    senders = [("S1", 60, "t1"), ("S2", 46, "t2"), ("S3", 32, "t3")]
    # Set the earlier recipient node centre coordinates.
    rx, ry = 62, 36
    # Draw each earlier sender node, its edge to the recipient, and its time label.
    for name, yy, tl in senders:
        # Draw the sender circle.
        ax.add_patch(Circle((12, yy), 4.2, fc="#eaf3fb", ec=BLUE, lw=0.9))
        # Centre the sender label inside its circle.
        ax.text(12, yy, name, ha="center", va="center", fontsize=7)
        # Connect this earlier sender to the recipient with a blue arrow.
        arrow(ax, (16.5, yy), (rx - 5.2, ry + (yy - 46) * 0.12), color=BLUE)
        # Place the sender's time label near its edge.
        ax.text(34, (yy + ry) / 2 + 3 + (yy - 46) * 0.05, tl, fontsize=7, color=BLUE)
    # Draw the current-event sender node at the bottom left.
    ax.add_patch(Circle((12, 14), 4.2, fc="#fdf0e6", ec=VERM, lw=0.9))
    # Centre the current-event sender label inside its circle.
    ax.text(12, 14, "S4", ha="center", va="center", fontsize=7)
    # Draw the current-event edge as a dashed vermilion arrow because it is scored before state update.
    arrow(ax, (16.5, 14), (rx - 4.2, ry - 4.6), color=VERM, ls="--")
    # Explain the dashed current-event edge beside it.
    ax.text(30, 17.5, "t (now): scored, not yet in state", fontsize=6.6, color=VERM)
    # Draw the recipient node circle.
    ax.add_patch(Circle((rx, ry), 5.2, fc="#eaf6f1", ec=GREEN, lw=1.1))
    # Centre the recipient label inside its circle.
    ax.text(rx, ry, "R", ha="center", va="center", fontsize=8, fontweight="bold")
    # Label the recipient node above its circle.
    ax.text(rx, ry + 8.2, "recipient", ha="center", fontsize=6.8, color="#444444")
    # Add the earlier feature-list heading to the right of the graph.
    ax.text(70, 60, "Features at time t\n(earlier events only):", fontsize=6.9, va="top", ha="left", fontweight="bold")
    # List the illustrative earlier-event feature values in monospace.
    ax.text(70, 46.5, "in-degree = 3\ndistinct senders = 3\nage = t \u2212 t1", fontsize=6.9, va="top", ha="left", family="DejaVu Sans Mono")
    # Draw the earlier horizontal time arrow beneath the graph.
    ax.annotate("", xy=(96, 3), xytext=(4, 3), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555"))
    # Label the earlier time axis with the event ordering.
    ax.text(50, 0.3, "time  (t1 < t2 < t3 < t)", ha="center", fontsize=6.8, color="#444444")
    # Save the earlier P2 layout at 200 dpi if this definition is called directly.
    fig.savefig(OUT / "figP2_temporal_graph.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# ---------- P3: ablation + SHAP ----------
# Classify a stored SHAP feature into graph, time, or other for the earlier P3 colour mapping.
def shap_cat(f):
    # Treat recipient graph features as the graph category.
    if f.startswith("recipient_"): return "graph"
    # Treat calendar-time features as the time category.
    if f in ("hour_of_day", "day_of_week"): return "time"
    # Put every other stored feature in the other category.
    return "other"

# Define the earlier P3 ablation+SHAP layout retained from the paper script; the revised definition below overrides it.
def fig_ablation_shap():
    # Load the stored graph-ablation results mapping for the earlier P3 layout.
    ab = load("graph-ablation-raw.json")["results"]
    # Load the stored per-model SHAP results mapping for the earlier P3 layout.
    sh = load("shap-results-raw.json")["models"]
    # Create the earlier 7.0 x 2.75 inch three-panel P3 figure.
    fig = plt.figure(figsize=(7.0, 2.75))
    # Arrange three side-by-side panels with enough spacing for labels and legends.
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.72)
    # Add the left ablation axis.
    ax = fig.add_subplot(gs[0, 0])
    # List the four earlier estimator rows with their stored ablation records.
    rows = [("A XGB", ab["model_a"]["estimators"]["xgboost"]), ("A LR", ab["model_a"]["estimators"]["logistic"]),
            # Add the two Model B estimator rows after the two Model A rows.
            ("B LR", ab["model_b"]["estimators"]["logistic"]), ("B XGB", ab["model_b"]["estimators"]["xgboost"])]
    # Place the four estimator groups at integer x positions with paired bar width.
    xs = np.arange(len(rows)); bw = 0.36
    # Read the stored full and ablated PR-AUC values for each estimator.
    full = [r["full"]["pr_auc"] for _, r in rows]; abl = [r["ablated"]["pr_auc"] for _, r in rows]
    # Draw full-model PR-AUC bars on the left of each pair.
    ax.bar(xs - bw / 2, full, bw, color=BLUE, label="full")
    # Draw graph-ablated PR-AUC bars on the right of each pair.
    ax.bar(xs + bw / 2, abl, bw, color=VERM, label="no graph")
    # Annotate each bar with its stored value to two decimals.
    for i, (_, r) in enumerate(rows):
        # Label the full bar above its top.
        ax.text(i - bw / 2, full[i] + 0.01, f"{full[i]:.2f}", ha="center", fontsize=6.3)
        # Label the ablated bar above its top.
        ax.text(i + bw / 2, abl[i] + 0.01, f"{abl[i]:.2f}", ha="center", fontsize=6.3)
        # Convert the stored rule into a check or cross mark.
        mark = "\u2713" if r["rule"] == "graph supported" else "\u2717"
        # Place the rule mark below the estimator group.
        ax.text(i, -0.085, mark, ha="center", fontsize=8, color=GREEN if mark == "\u2713" else VERM, clip_on=False)
    # Use the four estimator short names as x ticks.
    ax.set_xticks(xs); ax.set_xticklabels([n for n, _ in rows], fontsize=6.8)
    # Add tick padding so the rule marks remain visible.
    ax.tick_params(axis="x", pad=10)
    # Label the y axis with the stored validation PR-AUC metric.
    ax.set_ylabel("validation PR-AUC"); ax.set_ylim(0, 0.66)
    # Title the ablation panel.
    ax.set_title("(a) Graph-feature ablation", fontsize=7.6, loc="left")
    # Add the full/no-graph legend in the upper right.
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1)
    # Map SHAP feature categories to the shared palette.
    colors = {"graph": GREEN, "time": ORANGE, "other": GREY}
    # Draw the two earlier SHAP panels for Models A and B.
    for k, (key, title) in enumerate([("model_a", "(b) Model A SHAP"), ("model_b", "(c) Model B SHAP")]):
        # Add the SHAP panel for this model.
        a2 = fig.add_subplot(gs[0, k + 1])
        # Select the stored top eight features in reverse order for bottom-up barh drawing.
        top = sh[key]["top15_features"][:8][::-1]
        # Read stored mean absolute SHAP values and feature names.
        vals = [t["mean_abs_shap"] for t in top]; names = [t["feature"] for t in top]
        # Draw horizontal SHAP bars coloured by stored feature category.
        a2.barh(range(len(top)), vals, color=[colors[shap_cat(n)] for n in names], height=0.7)
        # Place feature names as y ticks.
        a2.set_yticks(range(len(top))); a2.set_yticklabels([n.replace("recipient_", "rcp_") for n in names], fontsize=6.2)
        # Label the x axis with the mean absolute SHAP metric.
        a2.set_xlabel("mean |SHAP|", fontsize=7)
        # Title this SHAP panel.
        a2.set_title(title, fontsize=7.6, loc="left")
    # Import Patch locally for the shared category legend.
    from matplotlib.patches import Patch
    # Add one shared legend for the SHAP feature categories beneath the panels.
    fig.legend(handles=[Patch(color=GREEN, label="recipient-graph"), Patch(color=ORANGE, label="time"), Patch(color=GREY, label="other")],
               # Anchor the earlier category legend at the lower right without a frame.
               loc="lower right", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.99, -0.02), handlelength=1)
    # Save the earlier P3 layout at 200 dpi if this definition is called directly.
    fig.savefig(OUT / "figP3_ablation_shap.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# ---------- P4: audit sensitivity (post-hoc) ----------
# Draw the P4 post-hoc sensitivity grid recounting Audit 2 rows under alternative thresholds.
def fig_audit_sens():
    # Load the stored v2 raw audit JSON aggregates.
    a = load("trust-audit-v2-raw.json")
    # Read the stored Audit 2 estimator rows used for the sensitivity recount.
    est = a["audit2"]["estimators"]
    # Define the three precision-gap limits shown as grid rows.
    gaps = [0.05, 0.10, 0.15]; highs = [1.5, 2.0, 3.0]
    # Allocate an integer grid for the three precision-gap rows and three upper-limit columns.
    grid = np.zeros((len(gaps), len(highs)), dtype=int)
    # Use the stored Audit 2 estimator count as every cell's denominator.
    total = len(est)
    # Evaluate every precision-gap and upper alert-rate ratio combination.
    for i, g in enumerate(gaps):
        # Evaluate every upper alert-rate ratio limit for this precision-gap row.
        for j, hi in enumerate(highs):
            # Count stored estimators satisfying both documented limits for this cell.
            c = 0
            # Visit each stored Audit 2 estimator row.
            for e in est.values():
                # Read the stored precision difference and alert-rate ratio fields.
                pd_, ar = e["precision_difference"], e["alert_rate_ratio"]
                # Treat a null precision difference or null ratio as a non-pass because no valid comparison exists.
                if pd_ is None or ar is None: continue
                # Count the row only when precision difference and alert ratio both satisfy the cell limits.
                if pd_ <= g and 0.5 <= ar <= hi: c += 1
            # Store this cell's passing count in the sensitivity grid.
            grid[i, j] = c
    # Create the narrow P4 grid figure at its paper dimensions.
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    # Draw the grid as a blue heatmap bounded by zero and the stored estimator count.
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=total)
    # Write each cell's passing count over the stored total.
    for i in range(len(gaps)):
        # Write all three upper-limit cells for this precision-gap row.
        for j in range(len(highs)):
            # Place the count label at the cell centre and switch to white on dark cells.
            ax.text(j, i, f"{grid[i, j]}/{total}", ha="center", va="center", fontsize=8,
                    # Use white text on dark cells so the count stays readable.
                    color="white" if grid[i, j] > total * 0.6 else "black")
    # Label the three upper alert-rate ratio columns.
    ax.set_xticks(range(len(highs))); ax.set_xticklabels([f"\u2264 {h}" for h in highs])
    # Label the three precision-gap rows.
    ax.set_yticks(range(len(gaps))); ax.set_yticklabels([f"\u2264 {g:.2f}" for g in gaps])
    # Identify the x axis as the upper alert-rate ratio limit with its fixed lower limit.
    ax.set_xlabel("upper alert-rate ratio limit (lower limit 0.5)")
    # Identify the y axis as the precision-gap limit.
    ax.set_ylabel("precision-gap limit")
    # Title the grid to make clear it is a post-hoc recount.
    ax.set_title("Audit 2 rows passing (post-hoc)", fontsize=7.6, loc="left")
    # Hide all heatmap spines for a clean paper grid.
    for s in ax.spines.values(): s.set_visible(False)
    # Outline the pre-specified setting (0.10, 2.0) in vermilion for reference.
    ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=VERM, lw=1.6))
    # Save the P4 figure at 200 dpi to the repository figure directory.
    fig.savefig(OUT / "figP4_audit_sensitivity.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)
    # Return the grid and denominator so callers and tests can verify the stored recount.
    return grid.tolist(), total


# ---- revised layouts (override earlier definitions) ----
# Draw a title-plus-body schematic box used by the revised P1 framework layout.
def tbox(ax, x, y, w, h, title, body, fc, fs=6.9):
    # Add the rounded box patch at the supplied coordinates and face colour.
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec="#333333", lw=0.8))
    # Place the bold box title near the top centre.
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=fs + 0.4, fontweight="bold")
    # Place the body text below the title with compact line spacing.
    ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=fs, linespacing=1.3)

# Draw the revised P1 framework layout that is actually saved by the script entry point.
def fig_framework():
    # Create the revised 7.0 x 2.55 inch P1 canvas.
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    # Set fixed schematic coordinates and hide axes because the framework is drawn as patches.
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    # Set the revised box width, gap, left margin, bottom, and height in schematic units.
    w, g, x0, y, h = 17.8, 2.4, 0.6, 21.0, 17.0
    # List the revised five framework blocks with their titles, bodies, and face colours.
    items = [
        # First block names the four datasets.
        ("Data", "PaySim, ATO stream\n(synthetic)\nIEEE-CIS, Elliptic\n(public)", "#eaf3fb"),
        # Second block states the chronological time-split rule.
        ("Time split", "train / validation /\ntest by time step\n(no random\nshuffling)", "#eaf3fb"),
        # Third block states the pre-event state feature rule.
        ("Features", "from state before\nthe event: sender\nbehaviour, recipient\ngraph; update after", "#eaf3fb"),
        # Fourth block states the validation-then-freeze and hashing step.
        ("Fit and freeze", "model, threshold\nfrom validation;\nSHA-256 of\nmodel files", "#eaf3fb"),
        # Fifth block states the single test-window evaluation and audits.
        ("Evaluate once", "test window scored\nonce; PR-AUC, graph\nablation, trust\naudits", "#fdf0e6"),
    # Close the revised framework item list after all five blocks are declared.
    ]
    # Collect each block's left x coordinate so arrows can connect adjacent blocks.
    xs = []
    # Draw the five revised framework blocks and arrows between them.
    for i, (t, b, fc) in enumerate(items):
        # Compute this block's x coordinate from the schema.
        x = x0 + i * (w + g); xs.append(x)
        # Draw this block with its title, body, and face colour.
        tbox(ax, x, y, w, h, t, b, fc)
        # Connect each block after the first to its left neighbour.
        if i:
            # Draw a rightward arrow across the gap from the previous block.
            arrow(ax, (xs[i - 1] + w + 0.4, y + h / 2), (x - 0.4, y + h / 2))
    # Align the serving-prototype box's left edge beneath the Features block.
    sx = xs[2]; sw = xs[4] + w - sx
    # Draw the serving-prototype box spanning from Features through Evaluate once.
    ax.add_patch(FancyBboxPatch((sx, 2.0), sw, 11.5, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#eaf6f1", ec="#333333", lw=0.8))
    # Place the bold serving-prototype title at the top of its box.
    ax.text(sx + sw / 2, 11.6, "Serving prototype (HTTP)", ha="center", va="top", fontsize=7.3, fontweight="bold")
    # Place the HTTP scoring and monitoring endpoints inside the serving box.
    ax.text(sx + sw / 2, 7.3, "POST /score \u2192 score, tier, top-3 SHAP reasons\ntiers HOLD / VERIFY / ALLOW; GET /monitor, GET /alerts", ha="center", va="top", fontsize=6.9, linespacing=1.3)
    # Connect the Fit-and-freeze block downward to the serving prototype.
    arrow(ax, (xs[3] + w / 2, y - 0.5), (xs[3] + w / 2, 14.2))
    # Add the italic note about state-engine versus dataset-specific features at lower left.
    ax.text(0.6, 8.0, "Model A (PaySim) and Model B (ATO)\nuse the state engine. IEEE-CIS and\nElliptic use dataset-specific features.", fontsize=6.7, va="center", ha="left", color="#444444", style="italic", linespacing=1.3)
    # Save the revised P1 framework figure at 200 dpi.
    fig.savefig(OUT / "figP1_framework.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# Draw the revised P2 illustrative temporal-graph schematic that is actually saved by the entry point.
def fig_temporal():
    # Create the revised narrow 3.45 x 2.6 inch P2 canvas.
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    # Set fixed schematic coordinates and hide axes because the graph is illustrative only.
    ax.set_xlim(0, 112); ax.set_ylim(-4, 76); ax.axis("off")
    # Set the recipient node centre coordinates in the revised coordinate system.
    rx, ry = 56, 44
    # Draw the three earlier-event sender nodes, their edges, and their time labels.
    for name, yy, tl in [("S1", 66, "t1"), ("S2", 54, "t2"), ("S3", 42, "t3")]:
        # Draw the sender circle.
        ax.add_patch(Circle((10, yy), 4.0, fc="#eaf3fb", ec=BLUE, lw=0.9))
        # Centre the sender label inside its circle.
        ax.text(10, yy, name, ha="center", va="center", fontsize=7)
        # Connect this earlier sender to the recipient with a blue arrow.
        arrow(ax, (14.4, yy), (rx - 5.4, ry + (yy - 54) * 0.12), color=BLUE)
        # Place the sender's time label beside its edge.
        ax.text(27, yy - 3.2 + (ry - yy) * 0.22, tl, fontsize=7, color=BLUE)
    # Draw the current-event sender node at the bottom left.
    ax.add_patch(Circle((10, 18), 4.0, fc="#fdf0e6", ec=VERM, lw=0.9))
    # Centre the current-event sender label inside its circle.
    ax.text(10, 18, "S4", ha="center", va="center", fontsize=7)
    # Draw the current-event edge as a dashed vermilion arrow because it is scored before state update.
    arrow(ax, (14.4, 19.5), (rx - 3.8, ry - 5.2), color=VERM, ls="--")
    # Explain that the current event is scored at t and not yet included in state.
    ax.text(15, 9.0, "scored at t; not yet in state", fontsize=6.6, color=VERM, ha="left")
    # Draw the recipient node circle.
    ax.add_patch(Circle((rx, ry), 5.2, fc="#eaf6f1", ec=GREEN, lw=1.1))
    # Centre the recipient label inside its circle.
    ax.text(rx, ry, "R", ha="center", va="center", fontsize=8, fontweight="bold")
    # Label the recipient node beneath its circle.
    ax.text(rx, ry - 8.4, "recipient", ha="center", va="top", fontsize=6.8, color="#444444")
    # Add the feature-list heading to the right of the graph.
    ax.text(68, 72, "Features at t\n(earlier events only)", fontsize=6.9, va="top", ha="left", fontweight="bold", linespacing=1.3)
    # List the illustrative earlier-event feature values in monospace.
    ax.text(68, 58, "in-degree = 3\ndistinct senders = 3\nage = t \u2212 t1", fontsize=6.6, va="top", ha="left", family="DejaVu Sans Mono", linespacing=1.4)
    # Draw the horizontal time arrow beneath the graph.
    ax.annotate("", xy=(97, -0.5), xytext=(3, -0.5), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555"))
    # Label the time axis with the event ordering.
    ax.text(50, -2.0, "time: t1 < t2 < t3 < t", ha="center", va="top", fontsize=6.8, color="#444444")
    # Save the revised P2 temporal-graph figure at 200 dpi.
    fig.savefig(OUT / "figP2_temporal_graph.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# Draw the revised P3 graph-ablation and SHAP figure that is actually saved by the entry point.
def fig_ablation_shap():
    # Load the stored graph-ablation results mapping.
    ab = load("graph-ablation-raw.json")["results"]
    # Load the stored per-model SHAP results mapping.
    sh = load("shap-results-raw.json")["models"]
    # Create the revised 7.0 x 2.9 inch three-panel P3 figure.
    fig = plt.figure(figsize=(7.0, 2.9))
    # Arrange three side-by-side panels with wide spacing for model labels.
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=1.05)
    # Add the left graph-ablation axis.
    ax = fig.add_subplot(gs[0, 0])
    # List the four estimator rows with their stored graph-ablation records.
    rows = [("A XGB", ab["model_a"]["estimators"]["xgboost"]), ("A LR", ab["model_a"]["estimators"]["logistic"]),
            # Add the two Model B estimator rows after the two Model A rows.
            ("B LR", ab["model_b"]["estimators"]["logistic"]), ("B XGB", ab["model_b"]["estimators"]["xgboost"])]
    # Place the four estimator groups at integer x positions with paired bar width.
    xs = np.arange(len(rows)); bw = 0.38
    # Read the stored full and ablated PR-AUC values for each estimator.
    full = [r["full"]["pr_auc"] for _, r in rows]; abl = [r["ablated"]["pr_auc"] for _, r in rows]
    # Draw full-model PR-AUC bars on the left of each pair.
    ax.bar(xs - bw / 2, full, bw, color=BLUE, label="full")
    # Draw graph-ablated PR-AUC bars on the right of each pair.
    ax.bar(xs + bw / 2, abl, bw, color=VERM, label="no graph")
    # Annotate each pair of bars with its stored value to two decimals.
    for i in range(len(rows)):
        # Label the full bar above its top.
        ax.text(i - bw / 2, full[i] + 0.01, f"{full[i]:.2f}", ha="center", fontsize=6.0)
        # Label the ablated bar above its top.
        ax.text(i + bw / 2, abl[i] + 0.01, f"{abl[i]:.2f}", ha="center", fontsize=6.0)
    # Append each stored rule verdict as a check or cross under the estimator name.
    labels = [n + "\n" + ("\u2713" if r["rule"] == "graph supported" else "\u2717") for n, r in rows]
    # Use the four labelled estimator groups as x ticks.
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6.6)
    # Label the y axis with the stored validation PR-AUC metric.
    ax.set_ylabel("validation PR-AUC"); ax.set_ylim(0, 0.66)
    # Title the ablation panel.
    ax.set_title("(a) Graph-feature ablation", fontsize=7.6, loc="left")
    # Add the full/no-graph legend in the upper right.
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1)
    # Map SHAP feature categories to the shared palette.
    colors = {"graph": GREEN, "time": ORANGE, "other": GREY}
    # Define compact display labels for the stored SHAP feature names.
    short = {"recipient_in_degree_total": "rcp in-degree total", "recipient_age_steps": "rcp age", "recipient_in_degree_24h": "rcp in-degree 24h",
             # Add compact labels for sender 6-step and 168-step distinct-recipient features.
             "sender_distinct_recipients_6": "sender distinct rcp 6", "sender_distinct_recipients_168": "sender distinct rcp 168",
             # Add compact labels for sender amount-window and same-step count features.
             "sender_amount_sum_168": "sender amount sum 168", "sender_tx_count_this_step": "sender tx this step",
             # Add compact labels for sender history, off-hours, and new-recipient features.
             "sender_prior_count": "sender prior count", "off_hours_surprisal": "off-hours surprisal", "new_recipient_flag": "new recipient"}
    # Import Patch locally for the shared category legend.
    from matplotlib.patches import Patch
    # Draw the two SHAP panels for Models A and B.
    for k, (key, title) in enumerate([("model_a", "(b) Model A, top-8 SHAP"), ("model_b", "(c) Model B, top-8 SHAP")]):
        # Add the SHAP panel for this model.
        a2 = fig.add_subplot(gs[0, k + 1])
        # Select the stored top eight features in reverse order for bottom-up barh drawing.
        top = sh[key]["top15_features"][:8][::-1]
        # Read stored mean absolute SHAP values and feature names.
        vals = [t["mean_abs_shap"] for t in top]; names = [t["feature"] for t in top]
        # Draw horizontal SHAP bars coloured by stored feature category.
        a2.barh(range(len(top)), vals, color=[colors[shap_cat(n)] for n in names], height=0.7)
        # Place compact feature names as y ticks.
        a2.set_yticks(range(len(top))); a2.set_yticklabels([short.get(n, n.replace("_", " ")) for n in names], fontsize=6.0)
        # Label the x axis with the stored log-odds SHAP scale.
        a2.set_xlabel("mean |SHAP| (log-odds)", fontsize=6.8)
        # Title this SHAP panel with the top-8 count.
        a2.set_title(title, fontsize=7.6, loc="left")
        # Keep the panel loop body explicit with a no-op continuation marker.
        pass
    # Add one shared legend for the SHAP feature categories beneath the panels.
    fig.legend(handles=[Patch(color=GREEN, label="recipient-graph"), Patch(color=ORANGE, label="time"), Patch(color=GREY, label="other")],
               # Anchor the revised category legend at lower centre without a frame.
               loc="lower center", ncol=3, fontsize=6.5, frameon=False, handlelength=1, bbox_to_anchor=(0.72, -0.07))
    # Save the revised P3 ablation/SHAP figure at 200 dpi.
    fig.savefig(OUT / "figP3_ablation_shap.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)

# ---------- P5: confusion matrices and GraphSAGE validation ----------
# Draw the P5 confusion matrices and GraphSAGE validation PR-AUC bar panel from stored JSON aggregates.
def fig_confusion_graphsage():
    # Load stored complete-metrics aggregates for the three final-model confusion matrices.
    cm = load("complete-metrics-raw.json")
    # Load stored GraphSAGE validation and bootstrap aggregates for the bar panel.
    gs_raw = load("graphsage-raw.json")
    # Define the three confusion panels with their titles and stored metrics records.
    panels = (
        # Panel (a) shows Model A XGBoost confusion counts.
        ("(a) Model A XGB", cm["model_a"]["xgboost"]),
        # Panel (b) shows Model B logistic regression confusion counts.
        ("(b) Model B LR", cm["model_b"]["logistic"]),
        # Panel (c) shows IEEE-CIS logistic regression confusion counts.
        ("(c) IEEE-CIS LR", cm["ieee_cis_primary"]["logistic"]),
    # Finish the ordered confusion-panel tuple.
    )
    # Create the 7.0-inch P5 figure canvas with the specified short paper height.
    fig = plt.figure(figsize=(7.0, 2.35))
    # Lay out three equal confusion panels and one wider GraphSAGE bar panel.
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.55)
    # Track returned confusion counts by panel title for tests and callers.
    confusion_counts = {}
    # Draw each confusion matrix panel in left-to-right order.
    for panel_index, (title, m) in enumerate(panels):
        # Add the confusion-matrix axes at this column in the one-row grid.
        ax = fig.add_subplot(gs[0, panel_index])
        # Read stored true-negative count as an integer.
        tn = int(m["tn"])
        # Read stored false-positive count as an integer.
        fp = int(m["fp"])
        # Read stored false-negative count as an integer.
        fn = int(m["fn"])
        # Read stored true-positive count as an integer.
        tp = int(m["tp"])
        # Build the row-major confusion matrix [[tn, fp], [fn, tp]] as floats.
        mat = np.array([[tn, fp], [fn, tp]], dtype=float)
        # Normalise each true-class row to a 0..1 within-row proportion.
        norm = mat / mat.sum(axis=1, keepdims=True)
        # Draw the row-normalised confusion matrix using the blue sequential colormap.
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        # Write the count and row percentage label into every confusion cell.
        for row in range(2):
            # Visit both predicted-class columns for this true-class row.
            for col in range(2):
                # Read the stored integer count for this confusion cell.
                count = int(mat[row, col])
                # Convert the row-normalised value to a percentage for the label.
                pct = float(norm[row, col]) * 100.0
                # Place the count and percentage label at the cell centre.
                ax.text(col, row, f"{count:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=6.4,
                        # Switch to white text when the row-normalised cell exceeds the 0.55 threshold.
                        color="white" if norm[row, col] > 0.55 else "black")
        # Label the predicted-class x ticks with compact labels at 6.4 pt.
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred. 0", "pred. 1"], fontsize=6.4)
        # Label the true-class y ticks with compact labels at 6.4 pt.
        ax.set_yticks([0, 1]); ax.set_yticklabels(["true 0", "true 1"], fontsize=6.4)
        # Title the confusion panel at the left edge in compact paper type.
        ax.set_title(title, fontsize=7.2, loc="left")
        # Hide every confusion-matrix spine for a clean cell grid.
        for spine in ax.spines.values():
            # Make this spine invisible.
            spine.set_visible(False)
        # Remove tick marks while keeping the class tick labels.
        ax.tick_params(length=0)
        # Return the plotted counts for this panel keyed by its exact title.
        confusion_counts[title] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    # Add the GraphSAGE validation bar panel in the fourth grid column.
    ax = fig.add_subplot(gs[0, 3])
    # List the three GraphSAGE feature-set keys in the required plotted order.
    keys = ("a_21_non_graph", "b_27_full", "c_53_with_graphsage_embeddings")
    # Read validation PR-AUC bar heights from the stored GraphSAGE results.
    vals = [float(gs_raw["results"][k]["metrics"]["pr_auc"]) for k in keys]
    # Read low bootstrap confidence bounds for asymmetric error bars.
    lows = [float(gs_raw["bootstrap"]["feature_pr_auc"][k]["ci_low"]) for k in keys]
    # Read high bootstrap confidence bounds for asymmetric error bars.
    highs = [float(gs_raw["bootstrap"]["feature_pr_auc"][k]["ci_high"]) for k in keys]
    # Compute lower error-bar lengths from each PR-AUC value to its low confidence bound.
    lower = [v - lo for v, lo in zip(vals, lows)]
    # Compute upper error-bar lengths from each PR-AUC value to its high confidence bound.
    upper = [hi - v for v, hi in zip(vals, highs)]
    # Place the three bars at integer x positions.
    xs = np.arange(len(keys))
    # Draw the validation PR-AUC bars with stored colours, width, and asymmetric error bars.
    ax.bar(xs, vals, width=0.62, color=[GREY, BLUE, GREEN], yerr=[lower, upper], capsize=2, error_kw={"lw": 0.7})
    # Label each bar with its stored PR-AUC value to three decimals.
    for x, v, hi in zip(xs, vals, highs):
        # Place the compact value label at the stored high confidence bound plus the required offset.
        ax.text(x, hi + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4)
    # Label the three GraphSAGE feature-set bars with compact two-line captions.
    ax.set_xticks(xs); ax.set_xticklabels(["21\nnone", "27\ngraph", "53\n+SAGE"], fontsize=6.0)
    # Label the y axis with the validation PR-AUC metric at 6.8 pt.
    ax.set_ylabel("validation PR-AUC", fontsize=6.8)
    # Set the y-axis range to 0..0.66 as required for the paper panel.
    ax.set_ylim(0, 0.66)
    # Title the GraphSAGE bar panel at the left edge at 7.2 pt.
    ax.set_title("(d) GraphSAGE", fontsize=7.2, loc="left")
    # Save the P5 figure at 200 dpi to the repository figure directory with tight padding.
    fig.savefig(OUT / "figP5_confusion_graphsage.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    # Close the figure to release memory after writing.
    plt.close(fig)
    # Return the plotted confusion counts and GraphSAGE bar heights for test verification.
    return {
        # Map each confusion-panel title to its plotted tp/fp/fn/tn counts.
        "confusion_counts": confusion_counts,
        # Map each GraphSAGE feature-set key to its plotted PR-AUC bar height.
        "graphsage_pr_auc": {k: v for k, v in zip(keys, vals)},
    # Finish the returned P5 plotted-values dictionary.
    }

# Generate the five PNGs when this script is executed directly.
if __name__ == "__main__":
    # Ensure the repository docs/figures output directory exists before saving figures.
    OUT.mkdir(exist_ok=True)
    # Draw the four paper figures in P1-to-P4 order.
    fig_framework(); fig_temporal(); fig_ablation_shap()
    # Run the P4 recount and print the returned grid and denominator to stdout.
    print(fig_audit_sens())
    # Generate the P5 confusion and GraphSAGE figure after P4 and print its returned values.
    print(fig_confusion_graphsage())
