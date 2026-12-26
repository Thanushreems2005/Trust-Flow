# Purpose: Render the generated A19b Elliptic markdown report from docs/elliptic-raw.json with no hand-typed study numbers.
# Inputs: The committed aggregate-only JSON at docs/elliptic-raw.json and an optional output path.
# Outputs: docs/elliptic.md containing verdict, limits, metrics, bootstrap summaries, and exploratory windows from the JSON.
# How to run: .venv\Scripts\python.exe -m src.elliptic.report
# Used by: The A19b report step, tests.test_elliptic_report, and reviewers of the generated Elliptic record.

# Use json to read aggregate fields from the one-shot raw JSON file.
import json

# Resolve default input and output paths with pathlib.
from pathlib import Path

# Import the pre-registered feature-set keys so report ordering matches the study.
from src.elliptic.study import FEATURE_SET_KEYS

# Import the pre-registered model family names so report ordering matches the study.
from src.elliptic.study import MODEL_NAMES

# Resolve the committed aggregate-only study JSON path.
DEFAULT_RAW_PATH = Path("docs/elliptic-raw.json")

# Resolve the generated markdown report path.
DEFAULT_REPORT_PATH = Path("docs/elliptic.md")

# Describe feature sets in spec order without typing any result numbers.
FEATURE_SET_LABELS = {
    "a": "local only",
    "b": "local + structural",
    "c": "local + dataset aggregate",
    "d": "all features",
}

# Describe paired contrasts in spec order without typing any result numbers.
CONTRAST_LABELS = {
    "b_minus_a": "(b)-(a)",
    "d_minus_c": "(d)-(c)",
}


# Format one JSON number to fixed decimal places while handling missing values.
def _number(value, digits=6):
    # Return an explicit marker for null or missing metric values.
    if value is None:
        # Avoid inventing a numeric value when the raw JSON has null.
        return "null"
    # Format the numeric value using the requested decimal places.
    return f"{float(value):.{digits}f}"


# Format one JSON integer count without hand-typing study results.
def _integer(value):
    # Return an explicit marker for missing counts.
    if value is None:
        # Avoid inventing a count when the raw JSON omits it.
        return "null"
    # Format the count with thousands separators for readability.
    return f"{int(value):,}"


# Render the complete markdown report directly from one parsed aggregate JSON dictionary.
def render_report(raw):
    # Read the verdict block from the raw JSON.
    verdict = raw["verdict"]
    # Read the dataset block from the raw JSON.
    dataset = raw["dataset"]
    # Read the splits block from the raw JSON.
    splits = raw["splits"]
    # Start the markdown lines with the generated file header.
    lines = [
        "# Elliptic Graph-Structure Study Results",
        "",
        f"**Purpose:** Record the generated A19b results for {raw.get('study', 'the study')}.",
        "**Inputs:** `docs/elliptic-raw.json` only; every number in this file is rendered from that JSON.",
        "**Outputs:** This generated markdown file, `docs/elliptic.md`.",
        "**How to run:** `.venv\\Scripts\\python.exe -m src.elliptic.report`",
        "**Used by:** The A19b Elliptic study record, reviewers, and the final A19b report.",
        "",
        "## Verdict",
        "",
        f"**Label:** `{verdict['label']}`",
        "",
        f"**Verdict rule:** {verdict['rule']}",
        "",
        "| Model | (b)-(a) supported | (d)-(c) supported | Model verdict |",
        "|---|---:|---:|---|",
    ]
    # Render one verdict row per pre-registered model family from the raw JSON.
    for model_name in MODEL_NAMES:
        # Read the per-model verdict flags from the raw JSON.
        model_verdict = verdict["per_model"][model_name]
        # Append the model verdict row using only raw JSON values.
        lines.append(
            f"| {model_name} | `{bool(model_verdict['b_minus_a_supported'])}` | "
            f"`{bool(model_verdict['d_minus_c_supported'])}` | "
            f"`{'SUPPORTED' if bool(model_verdict['supported']) else 'NOT SUPPORTED'}` |"
        )
    # Add the dataset summary section from raw JSON fields.
    lines.extend(
        [
            "",
            "## Data and splits",
            "",
            f"- Node rows: {_integer(dataset.get('node_rows'))}",
            f"- Edge rows: {_integer(dataset.get('edge_rows'))}",
            f"- Feature columns: {_integer(dataset.get('feature_columns'))}",
            f"- Time-step bounds: {dataset['time_step_bounds']['min']}-{dataset['time_step_bounds']['max']}",
            "",
            "| Class code | Count |",
            "|---|---:|",
        ]
    )
    # Render every observed class code and count from the raw JSON.
    for class_code in dataset.get("class_codes", []):
        # Read the count for this class code from raw JSON.
        count = dataset.get("class_counts", {}).get(str(class_code))
        # Append the class count row.
        lines.append(f"| `{class_code}` | {_integer(count)} |")
    # Add the split counts table with data read from raw JSON.
    lines.extend(
        [
            "",
            "| Split | Steps | Rows | Labelled rows | Illicit |",
            "|---|---|---:|---:|---:|",
        ]
    )
    # Render train, validation, and test split rows from raw JSON.
    for split_name in ("train", "validation", "test"):
        # Read the split block.
        split = splits[split_name]
        # Read the split aggregate counts.
        counts = split["counts"]
        # Append the split row using raw JSON step bounds and counts.
        lines.append(
            f"| {split_name} | {split['steps'][0]}-{split['steps'][1]} | "
            f"{_integer(counts['rows'])} | {_integer(counts['labelled_rows'])} | "
            f"{_integer(counts['positives'])} |"
        )
    # Compute the test illicit base rate only from raw JSON test counts.
    test_counts = splits["test"]["counts"]
    # Guard the division in case a toy or future input has zero labelled test rows.
    if int(test_counts["labelled_rows"]) > 0:
        # Compute the positive share of labelled test rows as a percentage.
        base_rate = (
            100.0 * float(test_counts["positives"]) / float(test_counts["labelled_rows"])
        )
        # Format the base rate string directly from raw JSON counts.
        base_rate_text = f"{base_rate:.2f}%"
    else:
        # Report an explicit marker when no labelled test rows exist.
        base_rate_text = "n/a"
    # Add the test illicit base rate line computed from raw JSON counts.
    lines.extend(
        [
            "",
            f"**Test illicit base rate:** {base_rate_text} "
            f"({_integer(test_counts['positives'])} / {_integer(test_counts['labelled_rows'])} labelled test rows)",
            "",
            "## Feature sets",
            "",
            "| Key | Description | Width |",
            "|---|---|---:|",
        ]
    )
    # Render the four pre-registered feature-set widths from raw JSON.
    for feature_key in FEATURE_SET_KEYS:
        # Read the feature-set block.
        feature_block = raw["feature_sets"][feature_key]
        # Append the feature-set width row.
        lines.append(
            f"| `{feature_key}` | {FEATURE_SET_LABELS[feature_key]} | "
            f"{_integer(feature_block['width'])} |"
        )
    # Add the validation threshold table from raw JSON.
    lines.extend(
        [
            "",
            "## Validation thresholds",
            "",
            "| Model | Set | Threshold | Rule |",
            "|---|---|---:|---|",
        ]
    )
    # Render each model and feature-set validation threshold.
    for model_name in MODEL_NAMES:
        # Walk every feature-set key.
        for feature_key in FEATURE_SET_KEYS:
            # Read the validation threshold block.
            validation_block = raw["validation"][model_name][feature_key]
            # Append the validation threshold row.
            lines.append(
                f"| {model_name} | `{feature_key}` | "
                f"{_number(validation_block['threshold'])} | {validation_block['rule']} |"
            )
    # Add the test metrics table from raw JSON.
    lines.extend(
        [
            "",
            "## Test metrics (steps 35-49)",
            "",
            "| Model | Set | PR-AUC | ROC-AUC | Validation threshold | Precision | Recall | TP | FP |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    # Render each model and feature-set test metric row from raw JSON.
    for model_name in MODEL_NAMES:
        # Walk every feature-set key.
        for feature_key in FEATURE_SET_KEYS:
            # Read the test block for this model and feature set.
            test_block = raw["test"][model_name][feature_key]
            # Read the aggregate test metrics.
            metrics = test_block["metrics"]
            # Append the test metrics row using only raw JSON values.
            lines.append(
                f"| {model_name} | `{feature_key}` | "
                f"{_number(metrics['pr_auc'])} | {_number(metrics['roc_auc'])} | "
                f"{_number(test_block['threshold'])} | {_number(metrics['precision'])} | "
                f"{_number(metrics['recall'])} | {_integer(metrics['true_positives'])} | "
                f"{_integer(metrics['false_positives'])} |"
            )
    # Add the paired step-bootstrap table from raw JSON.
    bootstrap = raw["bootstrap"]
    # Add bootstrap method parameters and table header from raw JSON fields.
    lines.extend(
        [
            "",
            "## Paired whole-step bootstrap",
            "",
            f"Unit: `{bootstrap['unit']}`; resamples: {_integer(bootstrap['resamples'])}; "
            f"seed: {bootstrap['seed']}.",
            "",
            "| Model | Contrast | Point | 95% CI low | 95% CI high | Valid | Skipped | Supported |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    # Render each model and each pre-registered paired contrast.
    for model_name in MODEL_NAMES:
        # Walk the two paired contrasts in spec order.
        for contrast_key, contrast_label in CONTRAST_LABELS.items():
            # Read the bootstrap summary for this model and contrast.
            summary = bootstrap["paired_differences"][model_name][contrast_key]
            # Read the fixed per-model support flag for this contrast.
            supported = verdict["per_model"][model_name][
                f"{contrast_key}_supported"
            ]
            # Append the paired bootstrap row.
            lines.append(
                f"| {model_name} | {contrast_label} | "
                f"{_number(summary['point_estimate'])} | {_number(summary['ci_low'])} | "
                f"{_number(summary['ci_high'])} | {_integer(summary['valid_resamples'])} | "
                f"{_integer(summary['skipped_resamples'])} | `{bool(supported)}` |"
            )
    # Add the exploratory subwindow PR-AUC table from raw JSON.
    lines.extend(
        [
            "",
            "## Exploratory test windows (labelled exploratory)",
            "",
            "No verdict is attached to these exploratory subwindows.",
            "",
            "| Model | Set | PR-AUC steps 35-42 | PR-AUC steps 43-49 |",
            "|---|---|---:|---:|",
        ]
    )
    # Render exploratory PR-AUC values for every model and feature set.
    for model_name in MODEL_NAMES:
        # Walk every feature-set key.
        for feature_key in FEATURE_SET_KEYS:
            # Read the two exploratory windows for this model and feature set.
            windows = raw["exploratory_test_windows"][model_name][feature_key]
            # Append the exploratory PR-AUC row.
            lines.append(
                f"| {model_name} | `{feature_key}` | "
                f"{_number(windows['steps_35_42']['metrics']['pr_auc'])} | "
                f"{_number(windows['steps_43_49']['metrics']['pr_auc'])} |"
            )
    # Add the pre-registered limits verbatim from the raw JSON list.
    lines.extend(
        [
            "",
            "## Limits",
            "",
        ]
    )
    # Render every limit string from raw JSON without paraphrasing.
    for limit in raw["limits"]:
        # Append one limit as a markdown bullet.
        lines.append(f"- {limit}")
    # Add frozen artifact hash before and after values from raw JSON.
    lines.extend(
        [
            "",
            "## Frozen artifact hashes",
            "",
            "| Artifact | Before | After |",
            "|---|---|---|",
        ]
    )
    # Read the before hash mapping from raw JSON.
    hashes_before = raw["frozen_artifact_hashes_before"]
    # Read the after hash mapping from raw JSON.
    hashes_after = raw.get("frozen_artifact_hashes_after", {})
    # Render each frozen artifact hash pair.
    for artifact_name in hashes_before:
        # Read the before hash for this artifact.
        before_hash = hashes_before[artifact_name]
        # Read the after hash for this artifact.
        after_hash = hashes_after.get(artifact_name)
        # Append the artifact hash row.
        lines.append(
            f"| `{artifact_name}` | `{before_hash}` | `{after_hash}` |"
        )
    # Finish the markdown text with one trailing newline.
    lines.append("")
    # Return the assembled markdown string.
    return "\n".join(lines)


# Read the aggregate JSON file and write the generated markdown report.
def write_report(raw_path=DEFAULT_RAW_PATH, output_path=DEFAULT_REPORT_PATH):
    # Resolve the input raw JSON path.
    source = Path(raw_path)
    # Resolve the output markdown path.
    target = Path(output_path)
    # Read and parse the aggregate JSON file.
    raw = json.loads(source.read_text(encoding="utf-8"))
    # Render markdown exclusively from the parsed JSON payload.
    markdown = render_report(raw)
    # Ensure the output directory exists without touching data or models.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write the generated markdown with explicit LF newlines.
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        # Write the complete generated markdown string.
        handle.write(markdown)
    # Return the created markdown path.
    return target


# Run the generator from the command line with optional paths.
def main(argv=None):
    # Use argparse to keep CLI usage explicit and small.
    import argparse

    # Build a parser with default repository paths.
    parser = argparse.ArgumentParser(
        description="Generate docs/elliptic.md from docs/elliptic-raw.json."
    )
    # Allow overriding the raw JSON input path.
    parser.add_argument("--raw", default=str(DEFAULT_RAW_PATH))
    # Allow overriding the markdown output path.
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH))
    # Parse supplied arguments.
    args = parser.parse_args(argv)
    # Generate the markdown report from the selected JSON file.
    target = write_report(Path(args.raw), Path(args.output))
    # Print only the generated output path.
    print(str(target))
    # Return zero after writing the report.
    return 0


# Execute the generator only when run as a module script.
if __name__ == "__main__":
    # Use the process exit code from main.
    raise SystemExit(main())
