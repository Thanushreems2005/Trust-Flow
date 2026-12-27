# Purpose: Generate the five A30/A32 paper figures from stored aggregate result JSON files and verified code-defined architecture labels only.
# Inputs: docs/elliptic-raw.json; docs/trust-audit-v2-raw.json; the listed read-only models/model_a and models/model_b result JSON files; verified API code for figure 4 labels.
# Outputs: docs/figures/fig1_elliptic_ablation.png through docs/figures/fig5_split_timeline.png at 200 dpi.
# How to run: .venv\Scripts\python.exe scripts\make_figures.py
# Used by: docs/figures.md, the A30/A32 paper figure deliverable, and tests/test_make_figures.py.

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

# Use pyplot for the five concrete paper figures.
import matplotlib.pyplot as plt

# Use patch and arrow primitives for the verified architecture diagram and timeline bars.
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

# Use numpy for bar positions on the categorical axes.
import numpy as np

# Resolve the repository root from this script so defaults work from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Define the two model keys present in the stored Elliptic result file.
MODELS = ("xgboost", "logistic")

# Define the four stored feature-set keys in their report order.
FEATURE_SETS = ("a", "b", "c", "d")

# Define the exact figure 1 title requested for the paper figure.
FIG1_TITLE = "Elliptic test PR-AUC by feature set"

# Map stored model keys to human-readable figure labels without changing any stored value.
MODEL_LABELS = {"xgboost": "XGBoost", "logistic": "Logistic"}

# Map the seven stored audit status keys to figure labels in the documented status-table order.
AUDIT_SPECS = (
    # Audit 1 status is the overall status; its row count uses the Audit 1a estimator list.
    ("Audit 1 (1a)", ("audit_status", "audit1")),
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

# Map only the audits with stored row lists to those stored list paths.
AUDIT_COUNT_SPECS = (
    # Audit 1 row counts come from the stored Audit 1a estimator rows.
    ("Audit 1 (1a)", ("audit_1a", "estimators")),
    # Audit 1b row counts come from the stored Audit 1b estimator rows.
    ("Audit 1b", ("audit_1b", "estimators")),
    # Audit 2 row counts come from the stored Audit 2 estimator rows.
    ("Audit 2", ("audit2", "estimators")),
)

# Store the footnote required inside the Audit 1c grid cell.
AUDIT_1C_FOOTNOTE = "passed on fake-broker evidence only"

# Store the required bottom line beneath the audit status grid.
AUDIT_BOTTOM_LINE = "Thresholds frozen in advance; see docs/audit-interpretation.md"

# Use Okabe-Ito colourblind-safe colours for every figure encoding.
COLOURS = {
    # Blue encodes XGBoost in figure 1, the before segment in figure 2, and train segments in figure 5.
    "blue": "#0072B2",
    # Vermilion encodes logistic in figure 1, the after segment in figure 2, and validation segments in figure 5.
    "vermilion": "#D55E00",
    # Green encodes test segments and open-probe boxes in the A32 figures.
    "green": "#009E73",
    # Grey encodes feature-history-only segments and the separate Kafka side box.
    "grey": "#6E6E6E",
}

# Store the required A32 wording constants so tests can assert the exact labels.
FIG4_KAFKA_SIDE_BOX = "Kafka streaming demo path\n(separate scorer)"

# Store the required figure 5 title exactly as requested.
FIG5_TITLE = "Chronological train/validation/test split"

# Store the required causal-neutral Elliptic marker label exactly as requested.
FIG5_ELLIPTIC_MARKER_LABEL = "consistent with a shift"

# Store the required synthetic ATO footnote with its stored-document source reference.
FIG5_FOOTNOTE = "Model B trains on the generated validation window (docs/model-results.md:41-42)"

# Render at 200 dpi as required for the paper figures.
DPI = 200

# Size every figure at 3.5 inches wide so it remains readable at half-column width.
HALF_COLUMN_WIDTH = 3.5

# Point the default Elliptic input at the stored A19 aggregate JSON file.
DEFAULT_ELLIPTIC = REPO_ROOT / "docs" / "elliptic-raw.json"

# Point the default audit input at the stored declared-amendment v2 raw audit JSON file.
DEFAULT_AUDIT = REPO_ROOT / "docs" / "trust-audit-v2-raw.json"

# Point the default PaySim window source at the stored Model A final results JSON file.
DEFAULT_MODEL_A_RESULTS = REPO_ROOT / "models" / "model_a" / "final_results.json"

# Point the default synthetic ATO training/test window source at the stored Model B final results JSON file.
DEFAULT_MODEL_B_RESULTS = REPO_ROOT / "models" / "model_b" / "final_results.json"

# Point the default synthetic ATO history window source at the stored Model B IF final results JSON file.
DEFAULT_MODEL_B_IF_RESULTS = REPO_ROOT / "models" / "model_b" / "if_final_results.json"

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


# Read one inclusive stored step range as a start/end integer tuple.
def _read_step_range(data, keys, source):
    # Read the stored range list at the requested key path.
    raw_range = _get_required(data, keys, source)
    # Require a two-element stored list before interpreting the bounds.
    if not isinstance(raw_range, list) or len(raw_range) != 2:
        # Name the malformed key path and source instead of guessing bounds.
        location = ".".join(str(key) for key in keys)
        # Raise a clear error so malformed stored windows fail loudly.
        raise ValueError(f"Stored step range {location} must be a two-element list in {source}")
    # Convert the stored start bound to a plain integer without retyping it.
    start = int(raw_range[0])
    # Convert the stored end bound to a plain integer without retyping it.
    end = int(raw_range[1])
    # Require an ordered inclusive range from the stored definition.
    if start > end:
        # Name the malformed key path when stored bounds are inverted.
        location = ".".join(str(key) for key in keys)
        # Raise a clear error instead of drawing an inverted timeline segment.
        raise ValueError(f"Stored step range {location} has start > end in {source}")
    # Return the stored inclusive bounds as a validated tuple.
    return (start, end)


# Load figure 5 window definitions from the listed stored result files only.
def load_split_windows(model_a_results, model_b_results, model_b_if_results, elliptic_path):
    # Parse the read-only PaySim Model A stored result file.
    model_a_data = _load_json(model_a_results)
    # Parse the read-only synthetic ATO Model B stored result file.
    model_b_data = _load_json(model_b_results)
    # Parse the read-only Model B IF stored result file for history and consistency keys.
    model_b_if_data = _load_json(model_b_if_results)
    # Parse the stored Elliptic result file for split and marker definitions.
    elliptic_data = _load_json(elliptic_path)
    # Build the PaySim record directly from the stored Model A result keys.
    paysim = {
        # Read the stored PaySim training range.
        "train": _read_step_range(model_a_data, ("train_steps",), model_a_results),
        # Read the stored PaySim validation range.
        "validation": _read_step_range(model_a_data, ("validation_steps",), model_a_results),
        # Read the stored PaySim test range.
        "test": _read_step_range(model_a_data, ("test_steps",), model_a_results),
        # Record that PaySim has no step-43 style marker in this figure.
        "marker_step": None,
    }
    # Read the stored synthetic ATO history range from the IF metadata file.
    history = _read_step_range(model_b_if_data, ("history_steps",), model_b_if_results)
    # Read the stored synthetic ATO training range from the Model B result file.
    train = _read_step_range(model_b_data, ("train_steps",), model_b_results)
    # Read the stored synthetic ATO validation range from the IF metadata file.
    validation = _read_step_range(model_b_if_data, ("validation_steps",), model_b_if_results)
    # Read the stored synthetic ATO test range from the Model B result file.
    test = _read_step_range(model_b_data, ("test_steps",), model_b_results)
    # Read the IF metadata test range so both stored files must agree.
    if_test = _read_step_range(model_b_if_data, ("test_steps",), model_b_if_results)
    # Refuse inconsistent stored definitions rather than choosing one silently.
    if validation != train or if_test != test:
        # Name both stored result paths so the mismatch is diagnosable.
        raise ValueError(
            f"Stored synthetic ATO window definitions disagree between {model_b_results} and {model_b_if_results}"
        )
    # Build the synthetic ATO record with history, train, and test segments for the figure.
    synthetic_ato = {
        # Store the history range displayed in grey.
        "history": history,
        # Display the stored training range as Train.
        "train": train,
        # Retain the stored validation range for the consistency check and documentation.
        "validation": validation,
        # Display the stored test range as Test.
        "test": test,
        # Record that synthetic ATO has no step-43 style marker in this figure.
        "marker_step": None,
    }
    # Read the stored Elliptic training range from splits.train.steps.
    elliptic_train = _read_step_range(elliptic_data, ("splits", "train", "steps"), elliptic_path)
    # Read the stored Elliptic validation range from splits.validation.steps.
    elliptic_validation = _read_step_range(elliptic_data, ("splits", "validation", "steps"), elliptic_path)
    # Read the stored Elliptic test range from splits.test.steps.
    elliptic_test = _read_step_range(elliptic_data, ("splits", "test", "steps"), elliptic_path)
    # Read the stored post-marker exploratory range to locate the dashed boundary.
    marker_range = _read_step_range(
        elliptic_data,
        ("splits", "exploratory", "steps_43_49", "steps"),
        elliptic_path,
    )
    # Use the first stored post-marker step as the marker boundary without retyping it.
    marker_step = marker_range[0]
    # Require the stored marker boundary to lie inside the stored Elliptic test range.
    if not (elliptic_test[0] <= marker_step <= elliptic_test[1]):
        # Raise a clear error if the stored marker falls outside the stored test window.
        raise ValueError(
            f"Stored Elliptic marker step {marker_step} is outside test window {elliptic_test} in {elliptic_path}"
        )
    # Build the Elliptic record from the stored split ranges and marker.
    elliptic = {
        # Display the stored Elliptic training range.
        "train": elliptic_train,
        # Display the stored Elliptic validation range.
        "validation": elliptic_validation,
        # Display the stored Elliptic test range.
        "test": elliptic_test,
        # Draw the dashed marker at the stored post-marker boundary.
        "marker_step": marker_step,
    }
    # Return all three dataset records keyed by their figure row labels.
    return {"PaySim": paysim, "Synthetic ATO": synthetic_ato, "Elliptic": elliptic}


# Count stored PASS and FAIL statuses from a stored row mapping or row list.
def count_status_rows(rows, source):
    # Treat mappings as their stored row values and keep lists as their stored rows.
    row_values = rows.values() if isinstance(rows, dict) else rows
    # Initialise counters for stored PASS and FAIL statuses.
    pass_count = 0
    # Initialise counters for stored FAIL statuses.
    fail_count = 0
    # Visit every stored row without inventing or recomputing a status.
    for row in row_values:
        # Refuse a row that is not a stored object containing a status key.
        if not isinstance(row, dict) or "status" not in row:
            # Name the source file so incomplete stored rows fail loudly.
            raise KeyError(f"Missing key 'status' in stored result file: {source}")
        # Read the row status exactly as stored in the JSON file.
        status = row["status"]
        # Count only statuses equal to the stored PASS value.
        if status == "PASS":
            # Add one stored passing row.
            pass_count += 1
        # Count only statuses equal to the stored FAIL value.
        elif status == "FAIL":
            # Add one stored failing row.
            fail_count += 1
        # Refuse any row status outside the pass/fail count vocabulary.
        else:
            # Raise a clear error naming the unexpected status and source.
            raise ValueError(f"Unexpected audit row status {status!r} in stored result file: {source}")
    # Return the counts derived solely from stored row statuses.
    return {"pass": pass_count, "fail": fail_count}


# Load stored PASS and FAIL row counts only for audits that have stored row lists.
def load_audit_counts(path):
    # Parse the stored audit JSON file.
    data = _load_json(path)
    # Build row counts keyed by the figure cell label.
    counts = {}
    # Read only the audits whose raw JSON stores a row list.
    for label, keys in AUDIT_COUNT_SPECS:
        # Read the stored row mapping or list for this audit.
        rows = _get_required(data, keys, path)
        # Refuse to iterate anything other than a stored row collection.
        if not isinstance(rows, (dict, list)):
            # Raise a clear error naming the malformed row collection and source.
            raise ValueError(f"Stored audit rows for {label} are not a row list in {path}")
        # Count the stored PASS and FAIL statuses for this audit.
        counts[label] = count_status_rows(rows, path)
    # Return the stored counts for only the audits with row lists.
    return counts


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
        # Capture the bar container so stored values can be printed above each bar.
        bars = ax.bar(
            offsets,
            series,
            width=bar_width,
            label=MODEL_LABELS[model],
            color=COLOURS["blue"] if model == "xgboost" else COLOURS["vermilion"],
        )
        # Print each stored PR-AUC bar value above its bar with three decimal places.
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in series], padding=1.5, fontsize=5.8)
    # Label the four feature-set ticks with their stored keys.
    ax.set_xticks(x_positions)
    # Show the stored feature-set letters on the x axis.
    ax.set_xticklabels(FEATURE_SETS)
    # Start the PR-AUC y axis at zero and leave headroom for bar labels and legend.
    ax.set_ylim(0.0, 1.15)
    # Label the x axis with the stored feature-set descriptions from the report.
    ax.set_xlabel("Feature set (a=local, b=+structural, c=+aggregate, d=all)", fontsize=6.5)
    # Label the y axis with the metric name and its unitless 0-1 range.
    ax.set_ylabel("PR-AUC (0-1, unitless)", fontsize=7)
    # Title the figure with the stored study metric wording requested for the paper.
    ax.set_title(FIG1_TITLE, fontsize=8)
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
    # Capture the before-segment bars so stored values can be printed above each bar.
    before_bars = ax.bar(
        x_positions - bar_width / 2.0,
        before_values,
        width=bar_width,
        label=f"Before (steps {before_start}-{before_end})",
        color=COLOURS["blue"],
    )
    # Print each stored before-segment PR-AUC value above its bar with three decimal places.
    ax.bar_label(
        before_bars,
        labels=[f"{value:.3f}" for value in before_values],
        padding=2.0,
        fontsize=5.0,
        rotation=90,
    )
    # Capture the after-segment bars so stored values can be printed above each bar.
    after_bars = ax.bar(
        x_positions + bar_width / 2.0,
        after_values,
        width=bar_width,
        label=f"After (steps {after_start}-{after_end})",
        color=COLOURS["vermilion"],
    )
    # Print each stored after-segment PR-AUC value above its bar with three decimal places.
    ax.bar_label(
        after_bars,
        labels=[f"{value:.3f}" for value in after_values],
        padding=2.0,
        fontsize=5.0,
        rotation=90,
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
    # Start the PR-AUC axis at zero and leave headroom for rotated bar labels.
    ax.set_ylim(0.0, 1.08)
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


# Draw figure 3: pass/fail grid of stored audit statuses and stored row counts only.
def _plot_audit_status(audits, counts, output_path):
    # Arrange the stored audit tiles in two columns.
    column_count = 2
    # Compute the number of tile rows needed for all stored audits.
    row_count = int(np.ceil(len(audits) / column_count))
    # Create a half-column-width figure tall enough for row counts and the bottom line.
    fig, ax = plt.subplots(figsize=(HALF_COLUMN_WIDTH, 0.70 * row_count + 0.95))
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
            row + 0.68,
            display_label,
            ha="center",
            va="center",
            color="white",
            fontsize=6.3,
        )
        # Write the unmodified stored status in bold white inside the middle tile part.
        ax.text(
            column + 0.5,
            row + 0.40,
            status,
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
        # Show stored pass/fail row counts only for audits with stored row lists.
        if label in counts:
            # Read this audit's stored passing and failing row counts.
            count_record = counts[label]
            # Build the count label solely from code-read stored row counts.
            count_text = f"{count_record['pass']} pass / {count_record['fail']} fail"
            # Write the stored row count in white below the stored status.
            ax.text(
                column + 0.5,
                row + 0.19,
                count_text,
                ha="center",
                va="center",
                color="white",
                fontsize=6.0,
            )
        # Add the mandated Audit 1c footnote inside its own cell only.
        if label == "Audit 1c":
            # Write the required footnote in white below the Audit 1c status.
            ax.text(
                column + 0.5,
                row + 0.18,
                AUDIT_1C_FOOTNOTE,
                ha="center",
                va="center",
                color="white",
                fontsize=4.8,
            )
    # Title the grid with the stored-results basis.
    ax.set_title("Trust audit statuses (stored v2 results)", fontsize=8)
    # Reserve bottom space for the required threshold-freeze note.
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    # Write the required bottom line beneath the audit grid.
    fig.text(0.5, 0.015, AUDIT_BOTTOM_LINE, ha="center", va="bottom", fontsize=5.0)
    # Save the figure at 200 dpi to the requested PNG path.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw one rounded architecture box with centred text using matplotlib patches only.
def _draw_architecture_box(ax, x, y, width, height, text, edge_colour, face_colour, linestyle="-", fontsize=6.4):
    # Add one rounded patch using only matplotlib patch primitives.
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.0,rounding_size=0.8",
        linewidth=0.9,
        edgecolor=edge_colour,
        facecolor=face_colour,
        linestyle=linestyle,
        zorder=2,
    )
    # Attach the box patch to the architecture axis.
    ax.add_patch(patch)
    # Write the verified component text at the centre of its box.
    ax.text(
        x + width / 2.0,
        y + height / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1A1A1A",
        zorder=3,
    )


# Draw one directed arrow between two architecture components using matplotlib patches only.
def _draw_architecture_arrow(ax, start, end, dashed=False):
    # Build one arrow patch with a consistent style for every verified connection.
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=0.9,
        color="#333333",
        linestyle="--" if dashed else "-",
        shrinkA=0,
        shrinkB=0,
        zorder=1,
    )
    # Attach the arrow patch to the architecture axis.
    ax.add_patch(arrow)


# Draw figure 4: verified HTTP /score architecture with separate dashed side boxes.
def _plot_architecture(output_path):
    # Create a wide figure sized for readable component labels and side branches.
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    # Set fixed canvas limits so the diagram layout is deterministic.
    ax.set_xlim(0, 100)
    # Reserve top space for the title and bottom space for the footer note.
    ax.set_ylim(0, 105)
    # Hide axes because the diagram uses only patches, arrows, and labels.
    ax.axis("off")
    # Define the shared main-chain edge colour from the colourblind-safe palette.
    main_edge = COLOURS["blue"]
    # Use a pale fill so dark text stays readable in every box.
    main_face = "#EEF5FB"
    # Use a pale green fill for the open health and readiness boxes.
    open_face = "#E8F5EF"
    # Use a light neutral fill for the monitor and store branch boxes.
    branch_face = "#F4F4F4"
    # Draw the verified HTTP event entry box.
    _draw_architecture_box(
        ax,
        3.0,
        92.0,
        55.0,
        7.0,
        "Event in: POST /score\n(HTTP single-event JSON)",
        main_edge,
        main_face,
    )
    # Draw the optional API key check box for configured deployments.
    _draw_architecture_box(
        ax,
        3.0,
        83.0,
        55.0,
        7.0,
        "API key check\n(when TRUSTFLOW_API_KEY is set)",
        main_edge,
        main_face,
    )
    # Draw the strict six-field event contract validation box.
    _draw_architecture_box(
        ax,
        3.0,
        74.0,
        55.0,
        7.0,
        "Event contract validation\n(strict six-field event)",
        main_edge,
        main_face,
    )
    # Draw the per-model monotonic sequence guard box.
    _draw_architecture_box(
        ax,
        3.0,
        65.0,
        55.0,
        7.0,
        "Per-model sequence guard\n(monotonic event_sequence)",
        main_edge,
        main_face,
    )
    # Draw the optional journal box with its verified HMAC and SQLite summary.
    _draw_architecture_box(
        ax,
        3.0,
        56.0,
        55.0,
        7.0,
        "Optional journal\n(HMAC-SHA256 tokens, SQLite)",
        main_edge,
        main_face,
    )
    # Draw the state engine feature-state box.
    _draw_architecture_box(
        ax,
        3.0,
        47.0,
        55.0,
        7.0,
        "State engine\n(feature state)",
        main_edge,
        main_face,
    )
    # Draw Model A as the frozen XGBoost estimator box.
    _draw_architecture_box(
        ax,
        4.0,
        36.5,
        16.0,
        6.5,
        "Model A\n(XGBoost)",
        main_edge,
        main_face,
        fontsize=6.1,
    )
    # Draw Model B as the frozen logistic estimator box.
    _draw_architecture_box(
        ax,
        21.0,
        36.5,
        17.0,
        6.5,
        "Model B\n(logistic)",
        main_edge,
        main_face,
        fontsize=6.1,
    )
    # Draw the Isolation Forest watchdog as a dashed Model B-only shadow box.
    _draw_architecture_box(
        ax,
        39.5,
        36.5,
        17.0,
        6.5,
        "Isolation Forest\n(Model B shadow\nwatchdog)",
        COLOURS["vermilion"],
        "white",
        linestyle="--",
        fontsize=5.6,
    )
    # Draw the tier and top-3 SHAP reasons box with all three verified tier labels.
    _draw_architecture_box(
        ax,
        3.0,
        26.0,
        34.0,
        7.0,
        "Tier (HOLD / VERIFY / ALLOW)\n+ top-3 SHAP reasons",
        main_edge,
        main_face,
        fontsize=6.0,
    )
    # Draw the score response box including the optional Model B watchdog field.
    _draw_architecture_box(
        ax,
        3.0,
        16.0,
        55.0,
        8.0,
        "Response\nscore, threshold, flagged, tier, top3_reasons\n(+ watchdog for Model B)",
        main_edge,
        main_face,
        fontsize=6.0,
    )
    # Draw the separate Kafka side box with a dashed border and no incoming arrows.
    _draw_architecture_box(
        ax,
        63.0,
        86.0,
        34.0,
        9.0,
        FIG4_KAFKA_SIDE_BOX,
        COLOURS["grey"],
        "white",
        linestyle="--",
        fontsize=6.4,
    )
    # Draw the in-memory monitor branch box fed by /score aggregate fields.
    _draw_architecture_box(
        ax,
        63.0,
        68.0,
        34.0,
        10.0,
        "In-memory monitors\n(per-model + Model B shadow)",
        main_edge,
        branch_face,
        fontsize=6.1,
    )
    # Draw the /monitor endpoint box showing its configured-key access rule.
    _draw_architecture_box(
        ax,
        63.0,
        55.0,
        34.0,
        8.0,
        "GET /monitor\n(API key when configured)",
        main_edge,
        branch_face,
        fontsize=6.0,
    )
    # Draw the aggregate SQLite store branch box.
    _draw_architecture_box(
        ax,
        63.0,
        39.0,
        34.0,
        10.0,
        "Aggregate SQLite store\n(no raw account IDs)",
        main_edge,
        branch_face,
        fontsize=6.1,
    )
    # Draw the /alerts endpoint box limited to flagged stored rows.
    _draw_architecture_box(
        ax,
        63.0,
        26.0,
        34.0,
        8.0,
        "GET /alerts\n(flagged rows only; API key when configured)",
        main_edge,
        branch_face,
        fontsize=5.4,
    )
    # Draw the open /health readiness-independent health endpoint box.
    _draw_architecture_box(
        ax,
        63.0,
        10.0,
        16.5,
        8.0,
        "GET /health\nopen",
        COLOURS["green"],
        open_face,
        fontsize=6.0,
    )
    # Draw the open /ready endpoint box without any API key dependency.
    _draw_architecture_box(
        ax,
        80.5,
        10.0,
        16.5,
        8.0,
        "GET /ready\nopen",
        COLOURS["green"],
        open_face,
        fontsize=6.0,
    )
    # Connect POST /score down to the API key check box.
    _draw_architecture_arrow(ax, (30.5, 92.0), (30.5, 90.0))
    # Connect the API key check down to event contract validation.
    _draw_architecture_arrow(ax, (30.5, 83.0), (30.5, 81.0))
    # Connect event contract validation down to the sequence guard.
    _draw_architecture_arrow(ax, (30.5, 74.0), (30.5, 72.0))
    # Connect the sequence guard down to the optional journal.
    _draw_architecture_arrow(ax, (30.5, 65.0), (30.5, 63.0))
    # Connect the optional journal down to the state engine.
    _draw_architecture_arrow(ax, (30.5, 56.0), (30.5, 54.0))
    # Connect the state engine to Model A scoring.
    _draw_architecture_arrow(ax, (30.5, 47.0), (12.0, 43.0))
    # Connect the state engine to Model B scoring.
    _draw_architecture_arrow(ax, (30.5, 47.0), (29.5, 43.0))
    # Connect the state engine to the Model B shadow watchdog with a dashed arrow.
    _draw_architecture_arrow(ax, (30.5, 47.0), (48.0, 43.0), dashed=True)
    # Connect Model A scoring down to tier and SHAP reasons.
    _draw_architecture_arrow(ax, (12.0, 36.5), (12.0, 33.0))
    # Connect Model B scoring down to tier and SHAP reasons.
    _draw_architecture_arrow(ax, (29.5, 36.5), (29.5, 33.0))
    # Connect tier and SHAP reasons down to the response box.
    _draw_architecture_arrow(ax, (20.0, 26.0), (20.0, 24.0))
    # Connect the shadow watchdog directly to the response box without claiming it sets tier.
    _draw_architecture_arrow(ax, (48.0, 36.5), (48.0, 24.0), dashed=True)
    # Label the dashed watchdog connection to show its Model B-only shadow scope.
    ax.text(48.8, 30.5, "watchdog\n(Model B only)", ha="left", va="center", fontsize=5.2, color="#333333")
    # Connect /score response aggregate fields to the in-memory monitors.
    _draw_architecture_arrow(ax, (58.0, 20.0), (63.0, 73.0))
    # Connect /score response aggregate fields to the aggregate SQLite store.
    _draw_architecture_arrow(ax, (58.0, 20.0), (63.0, 44.0))
    # Connect the in-memory monitors to the /monitor endpoint.
    _draw_architecture_arrow(ax, (80.0, 68.0), (80.0, 63.0))
    # Connect the aggregate SQLite store to the /alerts endpoint.
    _draw_architecture_arrow(ax, (80.0, 39.0), (80.0, 34.0))
    # Write the concise key and open-probe footer note beneath the diagram.
    ax.text(
        50.0,
        3.2,
        "API key when configured: /score, /monitor, /alerts. Open probes: /health, /ready.",
        ha="center",
        va="center",
        fontsize=5.6,
        color="#333333",
    )
    # Write the diagram title inside the reserved top margin.
    ax.text(
        50.0,
        102.4,
        "TrustFlow serving architecture (verified code paths)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
    )
    # Use a tight layout so all boxes and the footer stay inside the figure.
    fig.tight_layout(pad=0.3)
    # Save the architecture figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Draw figure 5: chronological split timelines read from the stored window definitions.
def _plot_split_timeline(windows, output_path):
    # Create one figure with three horizontal timeline rows for the three datasets.
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.5))
    # Define the row order shown from top to bottom.
    row_names = ("PaySim", "Synthetic ATO", "Elliptic")
    # Define the colour for each stored segment kind using the shared palette.
    segment_colours = {
        "train": COLOURS["blue"],
        "validation": COLOURS["vermilion"],
        "test": COLOURS["green"],
        "history": COLOURS["grey"],
    }
    # Walk each dataset row and its matching axis.
    for ax, name in zip(axes, row_names):
        # Read the stored ranges dictionary for this dataset.
        row = windows[name]
        # Build the synthetic ATO segments with a grey feature-history block.
        if name == "Synthetic ATO":
            # Use stored history, train, and test ranges without retyping any number.
            segments = [
                (
                    "History",
                    row["history"],
                    segment_colours["history"],
                    "History\n{start}-{end}\nfeature history only,\nno fraud labels used",
                ),
                ("Train", row["train"], segment_colours["train"], "Train\n{start}-{end}"),
                ("Test", row["test"], segment_colours["test"], "Test\n{start}-{end}"),
            ]
        # Build the train, validation, and test segments for PaySim and Elliptic.
        else:
            # Use stored train, validation, and test ranges without retyping any number.
            segments = [
                ("Train", row["train"], segment_colours["train"], "Train\n{start}-{end}"),
                (
                    "Validation",
                    row["validation"],
                    segment_colours["validation"],
                    "Validation\n{start}-{end}",
                ),
                ("Test", row["test"], segment_colours["test"], "Test\n{start}-{end}"),
            ]
        # Derive the minimum displayed step from the stored segment starts.
        min_step = min(segment[1][0] for segment in segments)
        # Derive the maximum displayed step from the stored segment ends.
        max_step = max(segment[1][1] for segment in segments)
        # Walk each stored segment to draw its timeline block and range label.
        for _, (start, end), colour, label_template in segments:
            # Draw an inclusive-step block with half-step padding so adjacent segments touch.
            ax.add_patch(
                Rectangle(
                    (start - 0.5, 0.18),
                    end - start + 1,
                    0.58,
                    facecolor=colour,
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
            # Format the range label using code-read stored bounds only.
            label = label_template.format(start=start, end=end)
            # Use a slightly smaller font for the multi-line synthetic history note.
            label_size = 5.0 if label.startswith("History") else 5.6
            # Place the range label at the centre of its stored segment.
            ax.text(
                (start + end) / 2.0,
                0.47,
                label,
                ha="center",
                va="center",
                color="white",
                fontsize=label_size,
                linespacing=1.08,
            )
        # Set the axis limits from the stored step bounds with half-step padding.
        ax.set_xlim(min_step - 0.5, max_step + 0.5)
        # Reserve vertical room for segment labels and the Elliptic marker text.
        ax.set_ylim(0.0, 1.24)
        # Hide vertical ticks because each row is one horizontal timeline bar.
        ax.set_yticks([])
        # Label each row with its dataset name to the left of the timeline.
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=8)
        # Derive tick positions from stored segment starts plus the final stored end.
        tick_values = sorted({segment[1][0] for segment in segments} | {max_step})
        # Apply only tick positions derived from stored values.
        ax.set_xticks(tick_values)
        # Format tick labels as plain integers read from the stored bounds.
        ax.set_xticklabels([str(int(value)) for value in tick_values], fontsize=6)
        # Label the per-row time axis because each dataset has its own scale.
        ax.set_xlabel("Time step", fontsize=6, labelpad=1.5)
        # Hide the top, right, and left spines to keep the timeline clean.
        for side in ("top", "right", "left"):
            # Remove each non-baseline spine from this row.
            ax.spines[side].set_visible(False)
        # Add the dashed Elliptic marker only when the row stores a marker step.
        if name == "Elliptic" and row.get("marker_step") is not None:
            # Read the stored Elliptic marker boundary without retyping it.
            marker_step = int(row["marker_step"])
            # Draw the dashed marker inside the stored Elliptic test segment.
            ax.plot(
                [marker_step, marker_step],
                [0.12, 0.92],
                linestyle="--",
                color="#1A1A1A",
                linewidth=0.9,
            )
            # Label the dashed marker with the required causal-neutral wording.
            ax.text(
                marker_step - 0.4,
                0.98,
                FIG5_ELLIPTIC_MARKER_LABEL,
                ha="right",
                va="bottom",
                fontsize=5.8,
                color="#1A1A1A",
            )
    # Add the exact requested figure 5 title above the three rows.
    fig.suptitle(FIG5_TITLE, fontsize=10, y=0.985)
    # Build a compact legend for the four possible stored segment kinds.
    legend_handles = [
        Patch(facecolor=segment_colours["train"], label="Train"),
        Patch(facecolor=segment_colours["validation"], label="Validation"),
        Patch(facecolor=segment_colours["test"], label="Test"),
        Patch(facecolor=segment_colours["history"], label="History"),
    ]
    # Place the legend below the title and above the first timeline row.
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.5, 0.955),
    )
    # Reserve margins for row labels, title, legend, and the required footnote.
    fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.12, hspace=0.95)
    # Write the required synthetic ATO footnote at the bottom of the figure.
    fig.text(0.01, 0.012, FIG5_FOOTNOTE, ha="left", va="bottom", fontsize=5.8)
    # Save the split timeline figure at the paper DPI.
    fig.savefig(output_path, dpi=DPI)
    # Close the figure to release memory after writing.
    plt.close(fig)


# Load all stored inputs and write the five figure PNGs into an output directory.
def write_figures(
    elliptic_path,
    audit_path,
    output_dir,
    model_a_results=DEFAULT_MODEL_A_RESULTS,
    model_b_results=DEFAULT_MODEL_B_RESULTS,
    model_b_if_results=DEFAULT_MODEL_B_IF_RESULTS,
):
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
    # Load the stored pass/fail row counts only for audits with stored row lists.
    audit_counts = load_audit_counts(audit_path)
    # Load the figure 5 split ranges read-only from the listed stored result files.
    split_windows = load_split_windows(
        model_a_results,
        model_b_results,
        model_b_if_results,
        elliptic_path,
    )
    # Resolve the exact figure 1 output path.
    figure1_path = destination / "fig1_elliptic_ablation.png"
    # Resolve the exact figure 2 output path.
    figure2_path = destination / "fig2_elliptic_step43.png"
    # Resolve the exact figure 3 output path.
    figure3_path = destination / "fig3_audit_status.png"
    # Resolve the exact figure 4 output path.
    figure4_path = destination / "fig4_architecture.png"
    # Resolve the exact figure 5 output path.
    figure5_path = destination / "fig5_split_timeline.png"
    # Render and save figure 1 from the stored ablation values.
    _plot_elliptic_ablation(ablation, figure1_path)
    # Render and save figure 2 from the stored segment values.
    _plot_elliptic_step43(step43, figure2_path)
    # Render and save figure 3 from the stored audit statuses and stored row counts.
    _plot_audit_status(audits, audit_counts, figure3_path)
    # Render and save figure 4 from the verified code-path labels only.
    _plot_architecture(figure4_path)
    # Render and save figure 5 from the stored split-window definitions.
    _plot_split_timeline(split_windows, figure5_path)
    # Return the five generated PNG paths for callers and tests.
    return [figure1_path, figure2_path, figure3_path, figure4_path, figure5_path]


# Parse command-line arguments and write the five paper figures.
def main(argv=None):
    # Build a parser documenting the stored-input-only contract.
    parser = argparse.ArgumentParser(description="Generate A30/A32 paper figures from stored result files only.")
    # Allow overriding the stored Elliptic result path while defaulting to docs/elliptic-raw.json.
    parser.add_argument("--elliptic", type=Path, default=DEFAULT_ELLIPTIC)
    # Allow overriding the stored audit result path while defaulting to docs/trust-audit-v2-raw.json.
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    # Allow overriding the stored Model A result path while defaulting to models/model_a/final_results.json.
    parser.add_argument("--model-a-results", type=Path, default=DEFAULT_MODEL_A_RESULTS)
    # Allow overriding the stored Model B result path while defaulting to models/model_b/final_results.json.
    parser.add_argument("--model-b-results", type=Path, default=DEFAULT_MODEL_B_RESULTS)
    # Allow overriding the stored Model B IF result path while defaulting to models/model_b/if_final_results.json.
    parser.add_argument("--model-b-if-results", type=Path, default=DEFAULT_MODEL_B_IF_RESULTS)
    # Allow overriding the output directory while defaulting to docs/figures.
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    # Parse the supplied or process command-line arguments.
    args = parser.parse_args(argv)
    # Generate all five figure PNGs from the resolved stored result files.
    written_paths = write_figures(
        args.elliptic,
        args.audit,
        args.output_dir,
        model_a_results=args.model_a_results,
        model_b_results=args.model_b_results,
        model_b_if_results=args.model_b_if_results,
    )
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
