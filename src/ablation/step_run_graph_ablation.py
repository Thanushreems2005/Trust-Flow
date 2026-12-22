# Purpose: Run the A8b validation-only graph-layer ablation for Model A XGBoost, Model A logistic, Model B logistic, and Model B XGBoost.
# Inputs: Frozen feature tables and dev_selection.json settings under data/ and models/ (read-only); frozen joblibs are hashed but never loaded or written.
# Outputs: Committed docs/graph-ablation-raw.json and docs/graph-ablation.md generated from that JSON; models are fit in memory only.
# How to run: .venv\Scripts\python.exe -m src.ablation.step_run_graph_ablation
# Used by: the A8b graph-ablation record and the final A8 audit report.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 hashes before and after the run to prove frozen joblibs are unchanged.
import hashlib

# Read and write the committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for finite masks, labels, and gate metrics.
import numpy as np

# Use scikit-learn ranking metrics for the reproduction gate and the ablation results.
from sklearn.metrics import average_precision_score, roc_auc_score

# Import the A8a graph-ablation helpers and frozen pre-registered constants.
from src.ablation.graph_ablation import (
    # Use the pre-registered bootstrap block width.
    BLOCK_STEPS,
    # Use the pre-registered resample count.
    BOOTSTRAP_RESAMPLES,
    # Use the pre-registered bootstrap seed.
    BOOTSTRAP_SEED,
    # Use the pre-registered interval level.
    CI_LEVEL,
    # Drop exactly these six M4 graph features.
    GRAPH_FEATURES,
    # Use the exact pre-registered not-supported rule string.
    GRAPH_NOT_SUPPORTED,
    # Use the exact pre-registered supported rule string.
    GRAPH_SUPPORTED,
    # Use the exact pre-registered inconclusive rule string.
    INCONCLUSIVE,
    # Use the pre-registered relative-drop threshold.
    RELATIVE_DROP_THRESHOLD,
    # Reject any train or validation step inside the test range.
    assert_no_test_rows,
    # Apply the pre-registered rule to the observed drop and interval.
    classify_graph_support,
    # Resample paired 24-step blocks for the PR-AUC difference.
    paired_block_bootstrap_ci,
    # Fit and score the holdout Model A path.
    run_graph_ablation,
    # Remove exactly the declared graph features.
    select_ablated_features,
)

# Import the frozen Model A and Model B loaders and split helpers.
from src.models.step01_load_training_tables import (
    # Build a float32 feature matrix from named manifest columns.
    feature_matrix,
    # Load the frozen Model A frame and feature list.
    load_model_a,
    # Load the frozen Model B frame and feature list.
    load_model_b,
    # Apply the frozen Model A TRAIN drop rule.
    select_model_a_features,
    # Split Model A into train, validation, and test windows without reading test values here.
    split_model_a,
    # Split Model B into validation-training and test windows without reading test values here.
    split_model_b,
)

# Import the frozen estimator factories and JSON reader from the pipeline.
from src.models.model_utils import (
    # Read the frozen dev_selection JSON files.
    load_json,
    # Build the frozen logistic pipeline with imputer and scaler.
    logistic_factory,
    # Produce time-ordered out-of-fold validation scores.
    out_of_fold_predictions,
    # Build the frozen XGBoost estimator with the protocol settings.
    xgboost_factory,
)

# Resolve the repository root as three levels above src/ablation/step_run_graph_ablation.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model A selection and recorded validation metrics here.
MODEL_A_DEV_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Read the frozen Model B selection and recorded validation metrics here.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Hash the frozen Model A XGBoost joblib before and after the run.
MODEL_A_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Hash the frozen Model B logistic joblib before and after the run.
MODEL_B_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "graph-ablation-raw.json"

# Write the committed markdown generated from the raw JSON here.
MD_PATH = REPO_ROOT / "docs" / "graph-ablation.md"

# Require the full-feature gate to reproduce the recorded PR-AUC within this tolerance.
GATE_TOLERANCE = 1e-3

# Refuse aggregate JSON containing any list longer than this limit.
MAX_LIST_LENGTH = 1000

# Use the frozen Model A test-step range for the no-test-rows guard.
MODEL_A_TEST_RANGE = (621, 743)

# Use the frozen Model B test-step range for the no-test-rows guard.
MODEL_B_TEST_RANGE = (1057, 1560)

# Describe the Model A validation construction without touching test rows.
MODEL_A_VALIDATION_LABEL = "holdout validation steps 501-620"

# Describe the Model B validation construction without touching test rows.
MODEL_B_VALIDATION_LABEL = "3 time-ordered OOF folds via time_ordered_folds"

# Record the required interpretation limits verbatim.
LIMITS = (
    "M2 velocity features may compensate for removed graph features so a small drop is not proof graph is useless.",
    "recipient_* features are a simple graph proxy, not a graph model.",
    "validation only, test never scored.",
    "Model B OOF has 458 positives in 61 accounts so CIs are wide.",
)


# Compute the SHA-256 hex digest of one frozen artifact.
def sha256_file(path):
    # Read the unchanged bytes and hash them.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Refuse to overwrite an existing raw output so the run stays one-shot.
def assert_output_absent(path):
    # Resolve the output path.
    target = Path(path)
    # Detect an existing output from an earlier run.
    if target.exists():
        # Stop before any fitting or writing.
        raise RuntimeError(f"graph ablation already ran; refusing to overwrite {target}")
    # Return None when the output is absent.
    return None


# Compare recomputed and recorded full-feature PR-AUC and stop on mismatch.
def check_gate(recorded_pr_auc, recomputed_pr_auc, tolerance=GATE_TOLERANCE):
    # Read the recorded value as a float.
    recorded = float(recorded_pr_auc)
    # Read the recomputed value as a float.
    recomputed = float(recomputed_pr_auc)
    # Require both gate values to be finite.
    if not np.isfinite(recorded) or not np.isfinite(recomputed):
        # Report the non-finite gate problem.
        raise ValueError("gate values must be finite")
    # Compute the absolute difference.
    abs_diff = abs(recorded - recomputed)
    # Allow a tiny binary float margin so an exact 1e-3 boundary counts as inside.
    passed = abs_diff <= float(tolerance) + 1e-12
    # Build the gate record for JSON and markdown.
    result = {
        "recorded_pr_auc": recorded,
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": float(tolerance),
        "passed": bool(passed),
    }
    # Stop the run when the gate fails.
    if not passed:
        # Report both values, the difference, and the tolerance.
        raise RuntimeError(
            f"reproduction gate failed: recorded={recorded:.12g} recomputed={recomputed:.12g} "
            f"abs_diff={abs_diff:.12g} tolerance={float(tolerance):.12g}"
        )
    # Return the passing gate record.
    return result


# Re-hash one artifact and stop if its bytes changed during the run.
def assert_hash_unchanged(path, before):
    # Compute the after hash.
    after = sha256_file(path)
    # Stop when the frozen artifact changed.
    if after != before:
        # Report both hashes for diagnosis.
        raise RuntimeError(f"{path} changed during graph ablation: {before} -> {after}")
    # Return the matching after hash.
    return after


# Refuse aggregate JSON containing any list longer than the frozen limit.
def assert_aggregates_only(payload, max_list=MAX_LIST_LENGTH):
    # Walk dictionaries and lists recursively without emitting row-level data.
    def _walk(node):
        # Inspect dictionary values at this level.
        if isinstance(node, dict):
            # Visit every child value.
            for value in node.values():
                # Recurse into the child value.
                _walk(value)
        # Inspect list and tuple containers.
        elif isinstance(node, (list, tuple)):
            # Refuse any list that could hold row-level records.
            if len(node) > int(max_list):
                # Report the offending list length.
                raise ValueError(
                    f"aggregate output contains a list of length {len(node)} > {int(max_list)}"
                )
            # Visit every item in the allowed list.
            for item in node:
                # Recurse into the item.
                _walk(item)
    # Start the recursive walk at the payload root.
    _walk(payload)
    # Return None when the payload is aggregate-only.
    return None


# Compute the four reported values for one scored validation path.
def compute_metrics(y_true, scores):
    # Read labels as a flat integer array.
    labels = np.asarray(y_true, dtype=int)
    # Read scores as a flat float array.
    values = np.asarray(scores, dtype=float)
    # Refuse NaN or infinite scores.
    if not np.isfinite(values).all():
        # Report the score problem.
        raise ValueError("scores contain NaN")
    # Refuse empty or single-class labels because ranking metrics are undefined.
    if labels.size == 0 or labels.min() == labels.max():
        # Report the metric problem.
        raise ValueError("metrics need non-empty two-class labels")
    # Return PR-AUC, ROC-AUC, scored rows, and positives.
    return {
        "pr_auc": float(average_precision_score(labels, values)),
        "roc_auc": float(roc_auc_score(labels, values)),
        "rows": int(labels.size),
        "positives": int(labels.sum()),
    }


# Evaluate the Model B out-of-fold path for one estimator.
def evaluate_oof_estimator(
    features,
    estimator_factory,
    params,
    x_train,
    y_train,
    steps,
    test_range,
    graph_features=GRAPH_FEATURES,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    block_steps=BLOCK_STEPS,
    ci_level=CI_LEVEL,
    relative_drop_threshold=RELATIVE_DROP_THRESHOLD,
):
    # Copy the feature order so the caller's list is never mutated.
    feature_list = list(features)
    # Remove exactly the declared graph features.
    kept, removed = select_ablated_features(feature_list, graph_features)
    # Refuse test rows in the OOF window before any fit.
    assert_no_test_rows(steps, test_range)
    # Read labels as floats so NaN is detectable before the integer cast.
    raw_labels = np.asarray(y_train, dtype=float)
    # Read steps as floats for aligned length checks.
    step_values = np.asarray(steps, dtype=float)
    # Require aligned matrix, label, and step lengths.
    if not (len(x_train) == len(raw_labels) == len(step_values)):
        # Report the length mismatch.
        raise ValueError("OOF lengths differ")
    # Require a non-empty window.
    if len(x_train) == 0:
        # Report the empty window.
        raise ValueError("OOF window must be non-empty")
    # Refuse NaN labels.
    if not np.isfinite(raw_labels).all():
        # Report the label problem.
        raise ValueError("OOF labels contain NaN")
    # Require binary labels.
    if not np.isin(raw_labels, (0.0, 1.0)).all():
        # Report the label contract.
        raise ValueError("OOF labels must be binary 0/1")
    # Require both classes so OOF ranking metrics are defined.
    if raw_labels.min() == raw_labels.max():
        # Report the single-class window.
        raise ValueError("OOF labels must contain both classes")
    # Read the available column names.
    available = list(getattr(x_train, "columns", []))
    # Refuse a matrix without named columns.
    if not available:
        # Report the missing-column contract.
        raise ValueError("x_train must be a pandas DataFrame with named columns")
    # Find every requested feature that is absent.
    missing = [name for name in feature_list if name not in available]
    # Refuse missing features before fitting.
    if missing:
        # Report the missing names.
        raise ValueError(f"x_train is missing features: {missing}")
    # Cast labels to integers after the guards.
    labels = raw_labels.astype(int)
    # Compute full-feature OOF scores with the frozen factory and params.
    full_scores = out_of_fold_predictions(
        estimator_factory,
        params,
        x_train.loc[:, feature_list],
        labels,
    )
    # Compute ablated-feature OOF scores on the same time-ordered folds.
    ablated_scores = out_of_fold_predictions(
        estimator_factory,
        params,
        x_train.loc[:, kept],
        labels,
    )
    # Keep rows that received finite scores in both paths.
    keep = np.isfinite(full_scores) & np.isfinite(ablated_scores)
    # Refuse an empty scored set.
    if not keep.any():
        # Report the unscored OOF path.
        raise ValueError("OOF path produced no scored rows")
    # Read the scored labels.
    scored_labels = labels[keep]
    # Read the scored steps.
    scored_steps = step_values[keep]
    # Read the scored full-model probabilities.
    scored_full = full_scores[keep]
    # Read the scored ablated-model probabilities.
    scored_ablated = ablated_scores[keep]
    # Compute the full-model metrics.
    full_metrics = compute_metrics(scored_labels, scored_full)
    # Compute the ablated-model metrics.
    ablated_metrics = compute_metrics(scored_labels, scored_ablated)
    # Resample paired blocks and compute the PR-AUC difference interval.
    bootstrap = paired_block_bootstrap_ci(
        scored_labels,
        scored_full,
        scored_ablated,
        scored_steps,
        n_resamples=n_resamples,
        seed=seed,
        block_steps=block_steps,
        ci_level=ci_level,
    )
    # Apply the pre-registered rule to the observed metrics and interval.
    rule = classify_graph_support(
        full_metrics["pr_auc"],
        ablated_metrics["pr_auc"],
        bootstrap["ci_low"],
        bootstrap["ci_high"],
        relative_drop_threshold=relative_drop_threshold,
    )
    # Compute the observed relative PR-AUC drop.
    relative_drop = (
        (full_metrics["pr_auc"] - ablated_metrics["pr_auc"]) / full_metrics["pr_auc"]
        if full_metrics["pr_auc"] > 0.0
        else float("nan")
    )
    # Return the same result shape as the A8a holdout helper.
    return {
        "graph_features": removed,
        "features_full": feature_list,
        "features_ablated": kept,
        "full": full_metrics,
        "ablated": ablated_metrics,
        "delta_pr_auc": float(full_metrics["pr_auc"] - ablated_metrics["pr_auc"]),
        "relative_drop": float(relative_drop),
        "bootstrap": bootstrap,
        "rule": rule,
    }


# Add the role and compact feature counts to one A8a result.
def _annotate_result(result, role):
    # Record whether this estimator is primary or descriptive only.
    annotated = {
        "role": role,
        "feature_counts": {
            "full": len(result["features_full"]),
            "ablated": len(result["features_ablated"]),
            "dropped": len(result["graph_features"]),
        },
        "full": result["full"],
        "ablated": result["ablated"],
        "delta_pr_auc": result["delta_pr_auc"],
        "relative_drop": result["relative_drop"],
        "bootstrap": result["bootstrap"],
        "rule": result["rule"],
    }
    # Return the aggregate-only result block.
    return annotated


# Build the committed payload from the gate, hash, and result blocks.
def build_payload(gate_a, gate_b, hashes, results):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/graph-ablation.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_estimators": ["model_a/xgboost", "model_b/logistic"],
        "rule": {
            "relative_drop_threshold": RELATIVE_DROP_THRESHOLD,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "block_steps": BLOCK_STEPS,
            "ci_level": CI_LEVEL,
            "supported": GRAPH_SUPPORTED,
            "not_supported": GRAPH_NOT_SUPPORTED,
            "inconclusive": INCONCLUSIVE,
        },
        "graph_features": list(GRAPH_FEATURES),
        "gate": {
            "tolerance": GATE_TOLERANCE,
            "model_a_xgboost": dict(gate_a),
            "model_b_logistic": dict(gate_b),
        },
        "hashes": hashes,
        "results": results,
        "limits": list(LIMITS),
    }


# Render the committed markdown only from values in the payload.
def render_markdown(payload):
    # Prepare the markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# Graph Ablation Results")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the A8b validation-only graph-layer ablation for the "
        "pre-registered Model A XGBoost and Model B logistic estimators, plus the "
        "descriptive secondary estimators."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Frozen feature tables and `dev_selection.json` settings under "
        "`data/` and `models/` (read-only); frozen joblibs are hashed but never written."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/graph-ablation-raw.json` and this markdown, generated from that JSON."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.ablation.step_run_graph_ablation`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The A8b graph-ablation record and the final report."
    )
    # Read the pre-registered rule block.
    rule = payload["rule"]
    # Write the rule as a plain-English sentence from payload values.
    lines.append(
        f"**Rule.** Relative PR-AUC drop >= {rule['relative_drop_threshold']:.2f} and a paired "
        f"{rule['block_steps']}-step-block bootstrap {rule['ci_level'] * 100.0:.0f}% CI "
        f"({rule['bootstrap_resamples']} resamples, seed {rule['bootstrap_seed']}) excludes 0 -> "
        f"`{rule['supported']}`; CI includes 0 -> `{rule['not_supported']}`; else "
        f"`{rule['inconclusive']}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the dropped-features heading.
    lines.append(f"## Dropped graph features ({len(payload['graph_features'])})")
    # Write every dropped feature name.
    for name in payload["graph_features"]:
        # Append one bullet per feature.
        lines.append(f"- `{name}`")
    # Add a blank line.
    lines.append("")
    # Write the gate heading.
    lines.append("## Reproduction gate")
    # Add a blank line.
    lines.append("")
    # Write the gate table heading.
    lines.append(
        "| Model | Estimator | Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed |"
    )
    # Write the gate table alignment row.
    lines.append("|---|---|---:|---:|---:|---:|---|")
    # Map gate keys to display labels.
    gate_rows = (
        ("model_a_xgboost", "Model A", "XGBoost"),
        ("model_b_logistic", "Model B", "logistic"),
    )
    # Write one row per gate entry.
    for key, model_name, estimator_name in gate_rows:
        # Read the gate block.
        block = payload["gate"][key]
        # Append the formatted gate row.
        lines.append(
            f"| {model_name} | {estimator_name} | {block['recorded_pr_auc']:.6f} | "
            f"{block['recomputed_pr_auc']:.6f} | {block['abs_diff']:.6f} | "
            f"{block['tolerance']:.6f} | `{block['passed']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the results heading.
    lines.append("## Results")
    # Write one subsection per model in fixed order.
    for model_key in ("model_a", "model_b"):
        # Read the model block.
        model_block = payload["results"][model_key]
        # Add a blank line.
        lines.append("")
        # Write the model heading with its validation construction.
        lines.append(f"### {model_block['model']} — {model_block['validation']}")
        # Add a blank line.
        lines.append("")
        # Write the ranking table heading.
        lines.append(
            "| Estimator | Role | Rows | Positives | Features full→ablated | Full PR-AUC | "
            "Ablated PR-AUC | Delta PR-AUC | Relative drop | Full ROC-AUC | Ablated ROC-AUC |"
        )
        # Write the ranking table alignment row.
        lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        # Write one ranking row per estimator.
        for estimator_name, result in model_block["estimators"].items():
            # Read the compact feature counts.
            counts = result["feature_counts"]
            # Append the formatted ranking row.
            lines.append(
                f"| {estimator_name} | {result['role']} | {result['full']['rows']:,} | "
                f"{result['full']['positives']:,} | {counts['full']}→{counts['ablated']} | "
                f"{result['full']['pr_auc']:.6f} | {result['ablated']['pr_auc']:.6f} | "
                f"{result['delta_pr_auc']:+.6f} | {result['relative_drop']:.6f} | "
                f"{result['full']['roc_auc']:.6f} | {result['ablated']['roc_auc']:.6f} |"
            )
        # Add a blank line.
        lines.append("")
        # Write the interval and rule table heading.
        lines.append("| Estimator | 95% CI low | 95% CI high | Bootstrap resamples | Seed | Rule |")
        # Write the interval table alignment row.
        lines.append("|---|---:|---:|---:|---:|---|")
        # Write one interval row per estimator.
        for estimator_name, result in model_block["estimators"].items():
            # Read the bootstrap block.
            bootstrap = result["bootstrap"]
            # Append the formatted interval row.
            lines.append(
                f"| {estimator_name} | {bootstrap['ci_low']:.6f} | {bootstrap['ci_high']:.6f} | "
                f"{bootstrap['n_resamples']} | {bootstrap['seed']} | `{result['rule']}` |"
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
    # Map hash keys to display labels.
    hash_rows = (
        ("model_a_xgboost", "Model A XGBoost"),
        ("model_b_logistic", "Model B logistic"),
    )
    # Write one row per artifact.
    for key, label in hash_rows:
        # Read the hash block.
        block = payload["hashes"][key]
        # Append the formatted hash row.
        lines.append(
            f"| {label} (`{block['path']}`) | `{block['before']}` | `{block['after']}` | "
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


# Run the one-shot A8b graph ablation pass and write the two committed outputs.
def main():
    # Refuse to overwrite an existing raw output before any work.
    assert_output_absent(RAW_PATH)
    # Hash the frozen Model A XGBoost joblib before any fitting.
    hash_a_before = sha256_file(MODEL_A_JOBLIB_PATH)
    # Hash the frozen Model B logistic joblib before any fitting.
    hash_b_before = sha256_file(MODEL_B_JOBLIB_PATH)
    # Read the frozen Model A selection and recorded validation metrics.
    dev_a = load_json(MODEL_A_DEV_PATH)
    # Read the frozen Model B selection and recorded validation metrics.
    dev_b = load_json(MODEL_B_DEV_PATH)
    # Load the frozen Model A frame and manifest feature list.
    frame_a, names_a, _ = load_model_a()
    # Split Model A into train and validation windows only; the test window is never read here.
    windows_a = split_model_a(frame_a)
    # Name the Model A training window.
    train_a = windows_a["train"]
    # Name the Model A validation window.
    valid_a = windows_a["validation"]
    # Apply the frozen Model A TRAIN drop rule.
    kept_a, dropped_a = select_model_a_features(train_a, names_a)
    # Build the Model A training matrix with the 27 frozen features.
    x_train_a = feature_matrix(train_a, kept_a)
    # Read the Model A training labels.
    y_train_a = train_a["label"].to_numpy(dtype=int)
    # Build the Model A validation matrix with the same 27 features.
    x_valid_a = feature_matrix(valid_a, kept_a)
    # Read the Model A validation labels.
    y_valid_a = valid_a["label"].to_numpy(dtype=int)
    # Read the Model A training step numbers.
    train_steps_a = train_a["step"].to_numpy()
    # Read the Model A validation step numbers.
    valid_steps_a = valid_a["step"].to_numpy()
    # Fit the frozen Model A XGBoost pipeline for the reproduction gate only.
    gate_model_a = xgboost_factory(dev_a["xgboost"]["params"], y_train_a)
    # Fit on the training window.
    gate_model_a.fit(x_train_a, y_train_a)
    # Score the validation window for the gate.
    gate_scores_a = gate_model_a.predict_proba(x_valid_a)[:, 1]
    # Compare the recomputed PR-AUC with the recorded dev_selection value.
    gate_a = check_gate(
        dev_a["xgboost"]["validation_metrics"]["pr_auc"],
        average_precision_score(y_valid_a, gate_scores_a),
    )
    # Record the Model A validation row count in the gate block.
    gate_a["rows"] = int(len(y_valid_a))
    # Record the Model A validation positive count in the gate block.
    gate_a["positives"] = int(y_valid_a.sum())
    # Load the frozen Model B frame and manifest feature list.
    frame_b, names_b, _ = load_model_b()
    # Split Model B into training and test windows only; the test window is never read here.
    windows_b = split_model_b(frame_b)
    # Name the Model B training window.
    train_b = windows_b["validation"]
    # Build the Model B training matrix with all 35 manifest features.
    x_train_b = feature_matrix(train_b, names_b)
    # Read the Model B training labels.
    y_train_b = train_b["label"].to_numpy(dtype=int)
    # Read the Model B training step numbers.
    steps_b = train_b["step"].to_numpy()
    # Fit the frozen Model B logistic OOF pipeline for the reproduction gate only.
    gate_oof_b = out_of_fold_predictions(
        logistic_factory,
        dev_b["logistic"]["params"],
        x_train_b,
        y_train_b,
    )
    # Keep the scored OOF rows.
    gate_keep_b = np.isfinite(gate_oof_b)
    # Compare the recomputed OOF PR-AUC with the recorded dev_selection value.
    gate_b = check_gate(
        dev_b["logistic"]["validation_metrics"]["pr_auc"],
        average_precision_score(y_train_b[gate_keep_b], gate_oof_b[gate_keep_b]),
    )
    # Record the Model B scored OOF row count in the gate block.
    gate_b["rows"] = int(gate_keep_b.sum())
    # Record the Model B scored OOF positive count in the gate block.
    gate_b["positives"] = int(y_train_b[gate_keep_b].sum())
    # Run the primary Model A XGBoost holdout ablation.
    result_a_xgb = run_graph_ablation(
        kept_a,
        xgboost_factory,
        dev_a["xgboost"]["params"],
        x_train_a,
        y_train_a,
        train_steps_a,
        x_valid_a,
        y_valid_a,
        valid_steps_a,
        MODEL_A_TEST_RANGE,
    )
    # Run the descriptive Model A logistic holdout ablation.
    result_a_log = run_graph_ablation(
        kept_a,
        logistic_factory,
        dev_a["logistic"]["params"],
        x_train_a,
        y_train_a,
        train_steps_a,
        x_valid_a,
        y_valid_a,
        valid_steps_a,
        MODEL_A_TEST_RANGE,
    )
    # Run the primary Model B logistic OOF ablation.
    result_b_log = evaluate_oof_estimator(
        names_b,
        logistic_factory,
        dev_b["logistic"]["params"],
        x_train_b,
        y_train_b,
        steps_b,
        MODEL_B_TEST_RANGE,
    )
    # Run the descriptive Model B XGBoost OOF ablation.
    result_b_xgb = evaluate_oof_estimator(
        names_b,
        xgboost_factory,
        dev_b["xgboost"]["params"],
        x_train_b,
        y_train_b,
        steps_b,
        MODEL_B_TEST_RANGE,
    )
    # Re-hash the frozen Model A XGBoost joblib and require an unchanged hash.
    hash_a_after = assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before)
    # Re-hash the frozen Model B logistic joblib and require an unchanged hash.
    hash_b_after = assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before)
    # Assemble the aggregate results block.
    results = {
        "model_a": {
            "model": "Model A",
            "validation": MODEL_A_VALIDATION_LABEL,
            "estimators": {
                "xgboost": _annotate_result(result_a_xgb, "primary"),
                "logistic": _annotate_result(result_a_log, "secondary"),
            },
        },
        "model_b": {
            "model": "Model B",
            "validation": MODEL_B_VALIDATION_LABEL,
            "estimators": {
                "logistic": _annotate_result(result_b_log, "primary"),
                "xgboost": _annotate_result(result_b_xgb, "secondary"),
            },
        },
    }
    # Assemble the before/after artifact hash block.
    hashes = {
        "model_a_xgboost": {
            "path": MODEL_A_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_a_before,
            "after": hash_a_after,
            "unchanged": hash_a_before == hash_a_after,
        },
        "model_b_logistic": {
            "path": MODEL_B_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_b_before,
            "after": hash_b_after,
            "unchanged": hash_b_before == hash_b_after,
        },
    }
    # Build the committed payload.
    payload = build_payload(gate_a, gate_b, hashes, results)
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
        f"[GraphAblation] gate A xgboost recorded={gate_a['recorded_pr_auc']:.12g} "
        f"recomputed={gate_a['recomputed_pr_auc']:.12g} diff={gate_a['abs_diff']:.3g}"
    )
    # Print the second gate value for the run log.
    print(
        f"[GraphAblation] gate B logistic recorded={gate_b['recorded_pr_auc']:.12g} "
        f"recomputed={gate_b['recomputed_pr_auc']:.12g} diff={gate_b['abs_diff']:.3g}"
    )
    # Print the two committed output paths.
    print(f"[GraphAblation] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[GraphAblation] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot graph-ablation pass.
    main()
