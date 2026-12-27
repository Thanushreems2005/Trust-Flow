# Purpose: Generate the three A30 paper figures from stored aggregate result JSON files only.
# Inputs: docs/elliptic-raw.json for Elliptic ablation and step-43 segment PR-AUC values; docs/trust-audit-v2-raw.json for stored audit statuses.
# Outputs: docs/figures/fig1_elliptic_ablation.png, docs/figures/fig2_elliptic_step43.png, and docs/figures/fig3_audit_status.png at 200 dpi.
# How to run: .venv\Scripts\python.exe scripts\make_figures.py
# Used by: docs/figures.md, the A30 paper figure deliverable, and tests/test_make_figures.py.

# Use argparse for explicit input and output path overrides.
import argparse

# Use json to read stored aggregate result files without reading raw data or models.
import json

# Use pathlib to resolve default paths and write PNG outputs safely.
from pathlib import Path

# Use the non-interactive Agg backend so figures render headlessly in tests and CI.
import matplotlib

# Select Agg before importing pyplot to avoid any display dependency.
matplotlib.use("Agg")

# Use pyplot for the three concrete paper figures.
import matplotlib.pyplot as plt

# Use Rectangle to draw the stored-status audit grid tiles.
from matplotlib.patches import Rectangle

# Use numpy for bar positions on the categorical axes.
import numpy as np

# Resolve the repository root from this script so defaults work from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Define the two model keys present in the stored Elliptic result file.
MODELS = ("xgboost", "logistic")

# Define the four stored feature-set keys in their report order.
FEATURE_SETS = ("a", "b", "c", "d")

# Map stored model keys to human-readable figure labels without changing any stored value.
MODEL_LABELS = {"xgboost": "XGBoost", "logistic": "Logistic"}

# Map the seven stored audit status keys to figure labels in the documented status-table order.
AUDIT_SPECS = (
    # Audit 1 overall status lives under the raw audit_status block.
    ("Audit 1", ("audit_status", "audit1")),
    # Audit 1b status lives under its raw audit block.
    ("Audit 1b", ("audit_1b", "status")),
    # Audit 1c status lives under its raw audit block.
    ("Audit 1c", ("audit_1c", "status")),
    # Audit 2 overall status lives under the raw audit_status block.
    ("Audit 2", ("audit_status", "audit2")),
    # Required Audit 3 status lives under the raw audit_status block.
    ("Audit 3 (required)", ("audit_status", "audit3")),
    # Exploratory Audit 3 Model B status lives under the raw audit_status block.
    ("Audit 3 Model B (exploratory)", ("audit_status", "audit3_exploratory")),
    # Hash-guard status lives under its raw guard block.
    ("Hash guard", ("hash_guard", "status")),
)

# Use Okabe-Ito colourblind-safe colours for every figure encoding.
COLOURS = {
    # Blue encodes XGBoost in figure 1 and the before segment in figure 2.
    "blue": "#0072B2",
    # Vermilion encodes logistic in figure 1 and the after segment in figure 2.
    "vermilion": "#D55E00",
}

# Render at 200 dpi as required for the paper figures.
DPI = 200

# Size every figure at 3.5 inches wide so it remains readable at half-column width.
HALF_COLUMN_WIDTH = 3.5

# Point the default Elliptic input at the stored A19 aggregate JSON file.
DEFAULT_ELLIPTIC = REPO_ROOT / "docs" / "elliptic-raw.json"

# Point the default audit input at the stored declared-amendment v2 raw audit JSON file.
DEFAULT_AUDIT = REPO_ROOT / "docs" / "trust-audit-v2-raw.json"

# Point the default output directory at docs/figures inside the repository.
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "figures"


# Read a stored JSON file and fail with a clear message when the file is absent.
def _load_json(path):
    # Normalise the input path so Path objects and strings both work.
    source = Path(path)
    # Refuse to continue when the stored result file does not exist.
    if not source.is_file():
        # Raise a clear FileNotFoundError naming the missing stored result path.
        raise FileNotFoundError(f"Stored result file not found: {source}")
    # Open the stored result file as UTF-8 JSON and return the parsed object.
    with source.open("r", encoding="utf-8") as handle:
        # Parse the stored JSON without reading any other data source.
        return json.load(handle)


# Walk a nested mapping and fail with a clear message when any stored key is absent.
def _get_required(root, keys, source):
    # Start at the parsed JSON root and descend through the requested keys.
    current = root
    # Track the walked key path so errors name the exact missing stored key.
    walked = []
    # Visit every required key in order.
    for key in keys:
        # Append the current key to the error-path context.
        walked.append(str(key))
        # Fail clearly when the current object or key is missing.
        if not isinstance(current, dict) or key not in current:
            # Join the walked path for a precise error message.
            location = ".".join(walked)
            # Raise KeyError so callers cannot silently plot incomplete data.
            raise KeyError(f"Missing key '{location}' in stored result file: {source}")
        # Descend one level into the stored value.
        current = current[key]
    # Return the stored value at the full key path.
    return current


# Load the eight stored Elliptic ablation test PR-AUC values from a JSON file.
def load_elliptic_ablation(path):
    # Parse the stored Elliptic JSON file.
    data = _load_json(path)
    # Build the nested result keyed by model and feature set.
    values = {}
    # Read each model family from the stored test block.
    for model in MODELS:
        # Initialise the per-model dictionary.
        values[model] = {}
        # Read each pre-registered feature set from the stored test block.
        for feature_set in FEATURE_SETS:
            # Read the stored PR-AUC from test.<model>.<set>.metrics.pr_auc.
            raw_value = _get_required(
                data,
                ("test", model, feature_set, "metrics", "pr_auc"),
                path,
            )
            # Keep the stored numeric value as a float without retyping it.
            values[model][feature_set] = float(raw_value)
    # Return all eight stored PR-AUC values.
    return values


# Load the sixteen stored Elliptic before/after step-43 segment PR-AUC values from a JSON file.
def load_elliptic_step43(path):
    # Parse the stored Elliptic JSON file.
    data = _load_json(path)
    # Build the nested result keyed by model and feature set.
    values = {}
    # Read each model family from the stored exploratory windows block.
    for model in MODELS:
        # Initialise the per-model dictionary.
        values[model] = {}
        # Read each pre-registered feature set from the stored exploratory windows block.
        for feature_set in FEATURE_SETS:
            # Build one before/after segment record for this model and feature set.
            segment = {}
            # Map the stored before/after output names to their stored JSON window keys.
            for label, window_key in (("before", "steps_35_42"), ("after", "steps_43_49")):
                # Read the stored step bounds for this exploratory segment.
                steps = _get_required(
                    data,
                    ("exploratory_test_windows", model, feature_set, window_key, "steps"),
                    path,
                )
                # Read the stored segment PR-AUC from the exploratory window metrics block.
                raw_value = _get_required(
                    data,
                    ("exploratory_test_windows", model, feature_set, window_key, "metrics", "pr_auc"),
                    path,
                )
                # Store the segment step bounds as integers exactly as recorded.
                segment[f"{label}_steps"] = [int(step) for step in steps]
                # Store the segment PR-AUC as a float without retyping it.
                segment[f"{label}_pr_auc"] = float(raw_value)
            # Attach the complete before/after segment record.
            values[model][feature_set] = segment
    # Return all stored before/after segment values and their stored step bounds.
    return values


# Load the seven stored audit statuses from a raw trust-audit JSON file.
def load_audit_statuses(path):
    # Parse the stored audit JSON file.
    data = _load_json(path)
    # Build the ordered list of audit labels and stored statuses.
    statuses = []
    # Read each audit status from its documented raw JSON key path.
    for label, keys in AUDIT_SPECS:
        # Read the stored status string from the raw audit block.
        status = _get_required(data, keys, path)
        # Refuse statuses outside the pass/fail grid vocabulary.
        if status not in ("PASS", "FAIL"):
            # Raise a clear error naming the unexpected status and its source.
            raise ValueError(f"Unexpected audit status {status!r} for {label} in {path}")
        # Append the audit label and its unmodified stored status.
        statuses.append((label, status))
    # Return the ordered stored audit statuses.
    return statuses


# Draw figure 1: grouped bars of stored Elliptic ablation PR-AUC by feature set.
def _plot_elliptic_ablation(ablation, output_path):
    # Create a half-column-width figure and one axis.
    fig, ax = plt.subplots(figsize=(HALF_COLUMN_WIDTH, 2.6))
    # Place the four feature sets at integer x positions.
    x_positions = np.arange(len(FEATURE_SETS))
    # Set each grouped bar width to half of one category slot.
    bar_width = 0.38
    # Draw one grouped bar series per model family.
    for model_index, model in enumerate(MODELS):
        # Collect the stored PR-AUC values for this model across feature sets.
        series = [ablation[model][feature_set] for feature_set in FEATURE_SETS]
        # Offset each model series around the category centre.
        offsets = x_positions + (model_index - 0.5) * bar_width
        # Draw the bars with a colourblind-safe model colour.
        ax.bar(
            offsets,
            series,
            width=bar_width,
            label=MODEL_LABELS[model],
            color=COLOURS["blue"] if model == "xgboost" else COLOURS["vermilion"],
        )
    # Label the four feature-set ticks with their stored keys.
    ax.set_xticks(x_positions)
    # Show the stored feature-set letters on the x axis.
    ax.set_xticklabels(FEATURE_SETS)
    # Start the PR-AUC y axis at zero per the task requirement and cap it at one.
    ax.set_ylim(0.0, 1.0)
    # Label the x axis with the stored feature-set descriptions from the report.
    ax.set_xlabel("Feature set (a=local, b=+structural, c=+aggregate, d=all)", fontsize=6.5)
    # Label the y axis with the metric name and its unitless 0-1 range.
    ax.set_ylabel("PR-AUC (0-1, unitless)", fontsize=7)
    # Title the figure with the study and metric.
    ax.set_title("Elliptic A19 ablation: PR-AUC by feature set", fontsize=8)
    # Set readable tick label sizes for half-column rendering.
    ax.tick_params(axis="both", labelsize=7)
    # Legend the two model families without a frame to save space.
    ax.legend(frameon=False, fontsize=7)
    # Remove the top and right spines for a cleaner half-column plot.
    ax.spines["top"].set_visible(False)
    # Remove the right spine because only the left metric axis needs a line.
    ax.spines["right"].set_visible(False)
    # Use tight layout so labels fit within the half-column figure box.
    fig.tight_layout()
    # Save the figure at 200 dpi to the requested PNG path.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw figure 2: stored before/after step-43 exploratory segment PR-AUC bars.
def _plot_elliptic_step43(step43, output_path):
    # Define the eight model and feature-set combinations in report order.
    combinations = [(model, feature_set) for model in MODELS for feature_set in FEATURE_SETS]
    # Read stored step bounds once from the first stored exploratory window.
    reference_segment = step43[MODELS[0]][FEATURE_SETS[0]]
    # Unpack the stored pre-step-43 bounds for the legend label.
    before_start, before_end = reference_segment["before_steps"]
    # Unpack the stored post-step-43 bounds for the legend label and title.
    after_start, after_end = reference_segment["after_steps"]
    # Collect all stored before-segment PR-AUC values in combination order.
    before_values = [step43[model][feature_set]["before_pr_auc"] for model, feature_set in combinations]
    # Collect all stored after-segment PR-AUC values in combination order.
    after_values = [step43[model][feature_set]["after_pr_auc"] for model, feature_set in combinations]
    # Create a half-column-width figure tall enough for rotated labels and legend.
    fig, ax = plt.subplots(figsize=(HALF_COLUMN_WIDTH, 3.0))
    # Place the eight model/feature combinations at integer x positions.
    x_positions = np.arange(len(combinations))
    # Set each grouped bar width to half of one category slot.
    bar_width = 0.38
    # Draw the stored before-step-43 segment bars in blue.
    ax.bar(
        x_positions - bar_width / 2.0,
        before_values,
        width=bar_width,
        label=f"Before (steps {before_start}-{before_end})",
        color=COLOURS["blue"],
    )
    # Draw the stored after-step-43 segment bars in vermilion.
    ax.bar(
        x_positions + bar_width / 2.0,
        after_values,
        width=bar_width,
        label=f"After (steps {after_start}-{after_end})",
        color=COLOURS["vermilion"],
    )
    # Label each x tick with a short model and feature-set identifier.
    ax.set_xticks(x_positions)
    # Rotate tick labels so all eight combinations fit at half-column width.
    ax.set_xticklabels(
        [f"{'XGB' if model == 'xgboost' else 'Log'} {feature_set}" for model, feature_set in combinations],
        rotation=45,
        ha="right",
        fontsize=6.5,
    )
    # Start the PR-AUC axis at zero and cap it at one.
    ax.set_ylim(0.0, 1.0)
    # Label the x axis with the grouping dimensions.
    ax.set_xlabel("Model and feature set", fontsize=7)
    # Label the y axis with the metric name and its unitless 0-1 range.
    ax.set_ylabel("PR-AUC (0-1, unitless)", fontsize=7)
    # Title the figure with the stored boundary step and the mandated causal-neutral wording.
    ax.set_title(
        f"Elliptic PR-AUC before vs after step {after_start}:\nconsistent with a shift",
        fontsize=8,
    )
    # Set readable y tick label sizes for half-column rendering.
    ax.tick_params(axis="y", labelsize=7)
    # Legend the before and after segments in the upper right corner.
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    # Remove the top spine for a cleaner half-column plot.
    ax.spines["top"].set_visible(False)
    # Remove the right spine because only the left metric axis needs a line.
    ax.spines["right"].set_visible(False)
    # Use tight layout so rotated labels fit within the half-column figure box.
    fig.tight_layout()
    # Save the figure at 200 dpi to the requested PNG path.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw figure 3: pass/fail grid of stored audit statuses only.
def _plot_audit_status(audits, output_path):
    # Arrange the stored audit tiles in two columns.
    column_count = 2
    # Compute the number of tile rows needed for all stored audits.
    row_count = int(np.ceil(len(audits) / column_count))
    # Create a half-column-width figure whose height fits the tile rows.
    fig, ax = plt.subplots(figsize=(HALF_COLUMN_WIDTH, 0.62 * row_count + 0.55))
    # Set the x axis to tile-column coordinates.
    ax.set_xlim(0, column_count)
    # Set the y axis to tile-row coordinates.
    ax.set_ylim(0, row_count)
    # Hide the numeric axes because the grid itself encodes statuses.
    ax.axis("off")
    # Draw one coloured tile per stored audit status in order.
    for index, (label, status) in enumerate(audits):
        # Place alternating audits in the first and second columns.
        column = index % column_count
        # Fill rows from the top down so reading order matches the stored table.
        row = row_count - 1 - (index // column_count)
        # Choose blue for stored PASS statuses and vermilion for stored FAIL statuses.
        tile_colour = COLOURS["blue"] if status == "PASS" else COLOURS["vermilion"]
        # Draw a white-bordered tile with the selected status colour.
        ax.add_patch(
            Rectangle(
                (column + 0.03, row + 0.06),
                0.94,
                0.88,
                facecolor=tile_colour,
                edgecolor="white",
                linewidth=1.0,
            )
        )
        # Wrap long parenthetical audit details onto a second line for tile fit.
        display_label = label.replace(" (", "\n(")
        # Write the audit label in white inside the upper part of the tile.
        ax.text(
            column + 0.5,
            row + 0.63,
            display_label,
            ha="center",
            va="center",
            color="white",
            fontsize=6.3,
        )
        # Write the unmodified stored status in bold white inside the lower tile part.
        ax.text(
            column + 0.5,
            row + 0.30,
            status,
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
    # Title the grid with the stored-results basis.
    ax.set_title("Trust audit statuses (stored v2 results)", fontsize=8)
    # Use tight layout so tiles and title fit within the half-column figure box.
    fig.tight_layout()
    # Save the figure at 200 dpi to the requested PNG path.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Load all stored inputs and write the three figure PNGs into an output directory.
def write_figures(elliptic_path, audit_path, output_dir):
    # Resolve the output directory path and create it when absent.
    destination = Path(output_dir)
    # Create parent directories without touching data or models directories.
    destination.mkdir(parents=True, exist_ok=True)
    # Load the stored Elliptic ablation values before plotting.
    ablation = load_elliptic_ablation(elliptic_path)
    # Load the stored Elliptic step-43 segment values before plotting.
    step43 = load_elliptic_step43(elliptic_path)
    # Load the stored audit statuses before plotting.
    audits = load_audit_statuses(audit_path)
    # Resolve the exact figure 1 output path.
    figure1_path = destination / "fig1_elliptic_ablation.png"
    # Resolve the exact figure 2 output path.
    figure2_path = destination / "fig2_elliptic_step43.png"
    # Resolve the exact figure 3 output path.
    figure3_path = destination / "fig3_audit_status.png"
    # Render and save figure 1 from the stored ablation values.
    _plot_elliptic_ablation(ablation, figure1_path)
    # Render and save figure 2 from the stored segment values.
    _plot_elliptic_step43(step43, figure2_path)
    # Render and save figure 3 from the stored audit statuses.
    _plot_audit_status(audits, figure3_path)
    # Return the three generated PNG paths for callers and tests.
    return [figure1_path, figure2_path, figure3_path]


# Parse command-line arguments and write the three paper figures.
def main(argv=None):
    # Build a parser documenting the stored-input-only contract.
    parser = argparse.ArgumentParser(description="Generate A30 paper figures from stored result files only.")
    # Allow overriding the stored Elliptic result path while defaulting to docs/elliptic-raw.json.
    parser.add_argument("--elliptic", type=Path, default=DEFAULT_ELLIPTIC)
    # Allow overriding the stored audit result path while defaulting to docs/trust-audit-v2-raw.json.
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    # Allow overriding the output directory while defaulting to docs/figures.
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    # Parse the supplied or process command-line arguments.
    args = parser.parse_args(argv)
    # Generate all three figure PNGs from the resolved stored result files.
    written_paths = write_figures(args.elliptic, args.audit, args.output_dir)
    # Report only the generated figure paths on stdout.
    for path in written_paths:
        # Print each output PNG path for a concise run record.
        print(path)
    # Return a success exit code.
    return 0


# Run the CLI only when this file is executed directly.
if __name__ == "__main__":
    # Exit with the status returned by main.
    raise SystemExit(main())
