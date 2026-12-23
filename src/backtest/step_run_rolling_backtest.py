# Purpose: Run the A10 validation-only rolling-origin backtest for Model A XGBoost and logistic across the five frozen window ends.
# Inputs: Frozen Model A feature tables and labels via the frozen loader, models/model_a/dev_selection.json features/params/threshold rule, and frozen model artifact hashes; all data/ and models/ paths are read-only.
# Outputs: Committed docs/rolling-backtest-raw.json and docs/rolling-backtest.md generated from that JSON; every rolling model is fit in memory only and no pass/fail rule is applied.
# How to run: .venv\Scripts\python.exe -m src.backtest.step_run_rolling_backtest
# Used by: the A10 rolling-origin backtest record and the final audit report.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Read and write the committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Compute the gate PR-AUC with the same ranking metric as the frozen pipeline.
from sklearn.metrics import average_precision_score

# Import shared output guards, gate checking, and hashing from the frozen A8b runner style.
from src.ablation.step_run_graph_ablation import (
    # Require the frozen 1e-3 gate tolerance.
    GATE_TOLERANCE,
    # Refuse aggregate JSON containing any list longer than this limit.
    MAX_LIST_LENGTH,
    # Reject any oversized aggregate list before writing.
    assert_aggregates_only,
    # Re-hash one artifact and stop if its bytes changed during the run.
    assert_hash_unchanged,
    # Refuse to overwrite an existing raw output so the run stays one-shot.
    assert_output_absent,
    # Compare recomputed and recorded full-feature PR-AUC and stop on mismatch.
    check_gate,
    # Compute the SHA-256 hex digest of one frozen artifact.
    sha256_file,
)

# Import the rolling-origin helpers under test.
from src.backtest.rolling_origin import (
    # Use the frozen Model A test-window range for every guard.
    MODEL_A_TEST_RANGE,
    # Use the five frozen rolling-origin window ends.
    WINDOW_ENDS,
    # Use the frozen 60-step window width.
    WINDOW_WIDTH,
    # Reject any test-window step in loaded data.
    assert_no_test_steps,
    # Run all frozen windows for one estimator.
    run_rolling_backtest,
    # Materialize the frozen gate train/validation windows.
    slice_steps,
    # Compute min/mean/max across the five windows.
    summarize_windows,
)

# Import the frozen Model A loader and feature-matrix builder.
from src.models.step01_load_training_tables import feature_matrix, load_model_a

# Import the frozen estimator factories, fit wrapper, and JSON reader.
from src.models.model_utils import (
    # Read the frozen dev_selection JSON.
    load_json,
    # Build the frozen Model A logistic pipeline.
    logistic_factory,
    # Build the frozen Model A XGBoost estimator.
    xgboost_factory,
)

# Resolve the repository root as three levels above src/backtest/step_run_rolling_backtest.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model A selection and validation evidence here.
DEV_SELECTION_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Hash the frozen Model A XGBoost joblib before and after the run.
XGBOOST_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "rolling-backtest-raw.json"

# Write the committed markdown generated from the raw JSON here.
MD_PATH = REPO_ROOT / "docs" / "rolling-backtest.md"

# Require the frozen-split gate to reproduce this recorded Model A validation PR-AUC.
EXPECTED_GATE_PR_AUC = 0.5433295244093281

# Stop the pre-test evaluation at the last frozen validation step.
DEV_LAST_STEP = MODEL_A_TEST_RANGE[0] - 1

# Require the frozen 27-feature Model A feature list.
EXPECTED_FEATURE_COUNT = 27

# Record the required interpretation limits verbatim.
LIMITS = (
    "5 windows of 60 steps.",
    "only dev data.",
    "simulated data.",
    "windows overlap training history.",
    "not a test of the frozen model.",
)


# Load Model A rows with the frozen TRANSFER/CASH_OUT selection and drop test-window rows.
def _load_model_a_dev_frame():
    # Use the frozen loader so the TRANSFER/CASH_OUT row selection matches the pipeline.
    frame, _feature_names, _manifest = load_model_a()
    # Keep only steps at or below the end of the frozen validation window.
    eligible = frame.loc[frame["step"] <= DEV_LAST_STEP].copy()
    # Assert that no test-window step survived the dev-window cut.
    assert_no_test_steps(eligible["step"], MODEL_A_TEST_RANGE)
    # Return the dev-only frame.
    return eligible


# Build the committed payload from the gate, hash, and result blocks.
def build_payload(gate, hashes, results, features, params):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/rolling-backtest.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "model": "Model A",
        "row_selection": "TRANSFER and CASH_OUT rows only via the frozen Model A loader",
        "feature_count": int(len(features)),
        "features": list(features),
        "params": params,
        "window_ends": list(WINDOW_ENDS),
        "window_width": WINDOW_WIDTH,
        "gate": dict(gate),
        "results": results,
        "hashes": hashes,
        "limits": list(LIMITS),
    }


# Format one optional float value without emitting NaN text.
def _format_value(value):
    # Show an explicit marker when a rate or ratio is undefined.
    if value is None:
        # Return the undefined marker.
        return "undefined"
    # Format finite values to six decimals.
    return f"{float(value):.6f}"


# Render the committed markdown only from values in the payload.
def render_markdown(payload):
    # Prepare the markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# Rolling-Origin Backtest Results")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the A10 validation-only rolling-origin backtest for Model A "
        "with XGBoost as the primary estimator and logistic as the secondary estimator."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Frozen Model A feature tables and labels via the frozen loader "
        "(`TRANSFER`/`CASH_OUT` rows only), `models/model_a/dev_selection.json` features and "
        "hyperparameters, and the frozen XGBoost joblib for hashing; all `data/` and `models/` "
        "paths are read-only."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/rolling-backtest-raw.json` and this markdown, generated from that JSON; "
        "all rolling models are fit in memory only."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.backtest.step_run_rolling_backtest`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The A10 rolling-origin backtest record and the final audit report."
    )
    # Write the descriptive-only note from the payload flag.
    lines.append(
        f"**Descriptive only.** `descriptive_only={payload['descriptive_only']}`; no decision "
        "rule is applied."
    )
    # Write the model/features/window summary line.
    lines.append(
        f"**Setup.** Model {payload['model']}; `{payload['feature_count']}` frozen features; "
        f"window ends `{', '.join(str(T) for T in payload['window_ends'])}`; width "
        f"`{payload['window_width']}` steps."
    )
    # Write the row-selection line.
    lines.append(f"**Row selection.** {payload['row_selection']}.")
    # Add a blank line.
    lines.append("")
    # Write the gate heading.
    lines.append("## Reproduction gate (frozen split)")
    # Add a blank line.
    lines.append("")
    # Write the gate table heading.
    lines.append(
        "| Model | Estimator | Rows | Positives | Recorded PR-AUC | Recomputed PR-AUC "
        "| Abs diff | Tolerance | Passed |"
    )
    # Write the gate table alignment row.
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    # Read the gate block.
    gate = payload["gate"]
    # Append the gate row.
    lines.append(
        f"| Model A | XGBoost | {gate['rows']:,} | {gate['positives']:,} | "
        f"{gate['recorded_pr_auc']:.6f} | {gate['recomputed_pr_auc']:.6f} | "
        f"{gate['abs_diff']:.6f} | {gate['tolerance']:.6f} | `{gate['passed']}` |"
    )
    # Add a blank line.
    lines.append("")
    # Write the results heading.
    lines.append("## Results")
    # Write one subsection per estimator in fixed order.
    for estimator_key in ("xgboost", "logistic"):
        # Read the estimator result block.
        block = payload["results"][estimator_key]
        # Add a blank line.
        lines.append("")
        # Write the estimator heading with role.
        lines.append(f"### {block['estimator']} — {block['role']}")
        # Add a blank line.
        lines.append("")
        # Write the counts/threshold table heading.
        lines.append(
            "| T | Train steps | Train rows | Train positives | Validation steps "
            "| Validation rows | Validation positives | Eval steps | Eval rows "
            "| Eval positives | Threshold | Threshold rule |"
        )
        # Write the counts/threshold table alignment row.
        lines.append("|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---|")
        # Write one row per window.
        for row in block["rows"]:
            # Append the formatted counts and threshold row.
            lines.append(
                f"| {row['T']} | {row['train_steps'][0]}-{row['train_steps'][1]} | "
                f"{row['train_rows']:,} | {row['train_positives']:,} | "
                f"{row['validation_steps'][0]}-{row['validation_steps'][1]} | "
                f"{row['validation_rows']:,} | {row['validation_positives']:,} | "
                f"{row['eval_steps'][0]}-{row['eval_steps'][1]} | {row['eval_rows']:,} | "
                f"{row['eval_positives']:,} | {row['threshold']:.6f} | `{row['threshold_rule']}` |"
            )
        # Add a blank line.
        lines.append("")
        # Write the metrics table heading.
        lines.append(
            "| T | Eval PR-AUC | Eval ROC-AUC | Precision | Recall | Eval alert rate "
            "| Validation alert rate | Alert-rate ratio | Eval base rate |"
        )
        # Write the metrics table alignment row.
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        # Write one metrics row per window.
        for row in block["rows"]:
            # Append the formatted metrics row.
            lines.append(
                f"| {row['T']} | {_format_value(row['eval_pr_auc'])} | "
                f"{_format_value(row['eval_roc_auc'])} | {_format_value(row['eval_precision'])} | "
                f"{_format_value(row['eval_recall'])} | {_format_value(row['eval_alert_rate'])} | "
                f"{_format_value(row['validation_alert_rate'])} | "
                f"{_format_value(row['alert_rate_ratio'])} | "
                f"{_format_value(row['eval_base_rate'])} |"
            )
        # Add a blank line.
        lines.append("")
        # Write the summary table heading.
        lines.append("| Metric | Min | Mean | Max |")
        # Write the summary table alignment row.
        lines.append("|---|---:|---:|---:|")
        # Write one min/mean/max row per summary metric.
        for metric, summary in block["summary"].items():
            # Append the formatted summary row.
            lines.append(
                f"| {metric} | {_format_value(summary['min'])} | "
                f"{_format_value(summary['mean'])} | {_format_value(summary['max'])} |"
            )
    # Add a blank line.
    lines.append("")
    # Write the hashes heading.
    lines.append("## Artifact hashes")
    # Add a blank line.
    lines.append("")
    # Write the hash table heading.
    lines.append("| Artifact | SHA-256 before | SHA-256 after | Unchanged |")
    # Write the hash table alignment row.
    lines.append("|---|---|---|---|")
    # Write one row per hashed artifact.
    for key, block in payload["hashes"].items():
        # Append the formatted hash row.
        lines.append(
            f"| {key} (`{block['path']}`) | `{block['before']}` | `{block['after']}` | "
            f"`{block['unchanged']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the limits heading.
    lines.append("## Limits")
    # Add a blank line.
    lines.append("")
    # Write every interpretation limit from the payload.
    for limit in payload["limits"]:
        # Append one bullet per limit.
        lines.append(f"- {limit}")
    # Join the markdown lines with newline endings.
    return "\n".join(lines) + "\n"


# Write one deterministic JSON file without NaN literals.
def _write_json(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Ensure the parent directory exists.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open the file as UTF-8 text.
    with target.open("w", encoding="utf-8") as handle:
        # Write readable deterministic JSON with no NaN literals.
        json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
        # End the file with a newline.
        handle.write("\n")


# Read one committed JSON file.
def _load_json(path):
    # Open the file as UTF-8 text.
    with Path(path).open("r", encoding="utf-8") as handle:
        # Decode and return the JSON payload.
        return json.load(handle)


# Run the one-shot A10 rolling-origin backtest and write the two committed outputs.
def main():
    # Refuse to overwrite an existing raw output before any work.
    assert_output_absent(RAW_PATH)
    # Hash the frozen Model A XGBoost joblib before any fitting.
    hash_before = sha256_file(XGBOOST_JOBLIB_PATH)
    # Read the frozen Model A dev selection features, params, and threshold rule.
    dev_selection = load_json(DEV_SELECTION_PATH)
    # Copy the frozen 27-feature list.
    features = list(dev_selection["features"])
    # Refuse a changed feature count before fitting.
    if len(features) != EXPECTED_FEATURE_COUNT:
        # Stop on a changed frozen feature contract.
        raise RuntimeError(
            f"expected {EXPECTED_FEATURE_COUNT} frozen Model A features, found {len(features)}"
        )
    # Copy the frozen XGBoost hyperparameters.
    xgboost_params = dict(dev_selection["xgboost"]["params"])
    # Copy the frozen logistic hyperparameters.
    logistic_params = dict(dev_selection["logistic"]["params"])
    # Load the dev-only Model A frame with frozen TRANSFER/CASH_OUT row selection.
    frame = _load_model_a_dev_frame()
    # Materialize the frozen gate training window 1-500.
    gate_train = slice_steps(frame, (1, 500), MODEL_A_TEST_RANGE)
    # Materialize the frozen gate validation window 501-620.
    gate_valid = slice_steps(frame, (501, 620), MODEL_A_TEST_RANGE)
    # Build the gate training matrix from the frozen features.
    x_gate_train = feature_matrix(gate_train, features)
    # Read the gate training labels.
    y_gate_train = gate_train["label"].to_numpy(dtype=int)
    # Build the gate validation matrix from the frozen features.
    x_gate_valid = feature_matrix(gate_valid, features)
    # Read the gate validation labels.
    y_gate_valid = gate_valid["label"].to_numpy(dtype=int)
    # Fit the frozen XGBoost factory and hyperparameters on train 1-500.
    gate_model = xgboost_factory(xgboost_params, y_gate_train)
    # Fit the gate model in memory only.
    gate_model.fit(x_gate_train, y_gate_train)
    # Score validation once for the reproduction gate.
    gate_scores = gate_model.predict_proba(x_gate_valid)[:, 1]
    # Compute validation PR-AUC with the frozen ranking metric.
    gate_recomputed = float(average_precision_score(y_gate_valid, gate_scores))
    # Check the frozen-split gate before any rolling window fit.
    gate = check_gate(EXPECTED_GATE_PR_AUC, gate_recomputed, tolerance=GATE_TOLERANCE)
    # Record the gate validation row count.
    gate["rows"] = int(len(y_gate_valid))
    # Record the gate validation positive count.
    gate["positives"] = int(y_gate_valid.sum())
    # Run the five rolling windows for primary XGBoost.
    xgboost_rows = run_rolling_backtest(
        frame,
        features,
        xgboost_factory,
        xgboost_params,
        window_ends=WINDOW_ENDS,
        width=WINDOW_WIDTH,
        test_range=MODEL_A_TEST_RANGE,
    )
    # Run the five rolling windows for secondary logistic.
    logistic_rows = run_rolling_backtest(
        frame,
        features,
        logistic_factory,
        logistic_params,
        window_ends=WINDOW_ENDS,
        width=WINDOW_WIDTH,
        test_range=MODEL_A_TEST_RANGE,
    )
    # Re-hash the frozen Model A XGBoost joblib and require an unchanged hash.
    hash_after = assert_hash_unchanged(XGBOOST_JOBLIB_PATH, hash_before)
    # Assemble the two estimator result blocks.
    results = {
        "xgboost": {
            "role": "primary",
            "estimator": "XGBoost",
            "rows": xgboost_rows,
            "summary": summarize_windows(xgboost_rows),
        },
        "logistic": {
            "role": "secondary",
            "estimator": "logistic",
            "rows": logistic_rows,
            "summary": summarize_windows(logistic_rows),
        },
    }
    # Assemble the before/after artifact hash block.
    hashes = {
        "model_a_xgboost": {
            "path": XGBOOST_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_before,
            "after": hash_after,
            "unchanged": hash_before == hash_after,
        }
    }
    # Build the committed payload.
    payload = build_payload(
        gate,
        hashes,
        results,
        features=features,
        params={"xgboost": xgboost_params, "logistic": logistic_params},
    )
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(RAW_PATH, payload)
    # Read the JSON back so the markdown is generated from the written file.
    reloaded = _load_json(RAW_PATH)
    # Render the markdown from the reloaded JSON values only.
    markdown = render_markdown(reloaded)
    # Write the committed markdown document.
    MD_PATH.write_text(markdown, encoding="utf-8")
    # Print the gate values for the run log.
    print(
        f"[RollingBacktest] gate recorded={gate['recorded_pr_auc']:.12g} "
        f"recomputed={gate['recomputed_pr_auc']:.12g} diff={gate['abs_diff']:.3g}"
    )
    # Print the window counts for both estimators.
    print(f"[RollingBacktest] xgboost rows={len(xgboost_rows)} logistic rows={len(logistic_rows)}")
    # Print the two committed output paths.
    print(f"[RollingBacktest] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[RollingBacktest] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot rolling-origin backtest.
    main()
