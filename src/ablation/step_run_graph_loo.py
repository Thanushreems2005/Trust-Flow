# Purpose: Run the A9 validation-only leave-one-out ablation over the six M4 graph features for the two primary estimators.
# Inputs: Frozen feature tables and dev_selection.json settings under data/ and models/ (read-only); frozen joblibs are hashed but never loaded or written; docs/graph-ablation-raw.json supplies the drop-all-six comparison row.
# Outputs: Committed docs/graph-loo-raw.json and docs/graph-loo.md generated from that JSON; ablated models are fit in memory only and no pass/fail rule is applied.
# How to run: .venv\Scripts\python.exe -m src.ablation.step_run_graph_loo
# Used by: the A9 graph-LOO record and the final audit report.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Read and write the committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Use numpy for finite masks, labels, and array guards.
import numpy as np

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
    # Remove exactly the six M4 graph features one at a time.
    GRAPH_FEATURES,
    # Reject any train or validation step inside the test range.
    assert_no_test_rows,
    # Resample paired 24-step blocks for each PR-AUC difference.
    paired_block_bootstrap_ci,
    # Remove exactly the declared features while preserving order.
    select_ablated_features,
)

# Import the exact frozen paths, validation labels, and shared guards from the A8b runner.
from src.ablation.step_run_graph_ablation import (
    # Require the full-feature gate to reproduce the recorded PR-AUC within this tolerance.
    GATE_TOLERANCE,
    # Refuse aggregate JSON containing any list longer than this limit.
    MAX_LIST_LENGTH,
    # Read the frozen Model A selection and recorded validation metrics here.
    MODEL_A_DEV_PATH,
    # Hash the frozen Model A XGBoost joblib before and after the run.
    MODEL_A_JOBLIB_PATH,
    # Use the frozen Model A test-step range for the no-test-rows guard.
    MODEL_A_TEST_RANGE,
    # Describe the Model A validation construction without touching test rows.
    MODEL_A_VALIDATION_LABEL,
    # Read the frozen Model B selection and recorded validation metrics here.
    MODEL_B_DEV_PATH,
    # Hash the frozen Model B logistic joblib before and after the run.
    MODEL_B_JOBLIB_PATH,
    # Use the frozen Model B test-step range for the no-test-rows guard.
    MODEL_B_TEST_RANGE,
    # Describe the Model B validation construction without touching test rows.
    MODEL_B_VALIDATION_LABEL,
    # Resolve the repository root through the shared runner constant.
    REPO_ROOT,
    # Refuse aggregate JSON containing any list longer than the frozen limit.
    assert_aggregates_only,
    # Re-hash one artifact and stop if its bytes changed during the run.
    assert_hash_unchanged,
    # Refuse to overwrite an existing raw output so the run stays one-shot.
    assert_output_absent,
    # Compare recomputed and recorded full-feature PR-AUC and stop on mismatch.
    check_gate,
    # Compute PR-AUC, ROC-AUC, scored rows, and positives with the shared helper.
    compute_metrics,
    # Compute the SHA-256 hex digest of one frozen artifact.
    sha256_file,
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
    # Split Model A into train, validation, and test windows without scoring test rows.
    split_model_a,
    # Split Model B into validation-training and test windows without scoring test rows.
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

# Read the committed drop-all-six reference row from the A8b raw JSON.
ABLATION_RAW_PATH = REPO_ROOT / "docs" / "graph-ablation-raw.json"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "graph-loo-raw.json"

# Write the committed markdown generated from the raw JSON here.
MD_PATH = REPO_ROOT / "docs" / "graph-loo.md"

# Record the required interpretation limits verbatim.
LIMITS = (
    "LOO understates features that substitute for each other.",
    "Model A validation has about 5 blocks so CIs are rough.",
    "recipient_age_steps may proxy time.",
    "validation only.",
)


# Refuse a feature list that cannot supply all six graph features.
def _require_feature_layer(features):
    # Copy the caller's feature order.
    feature_list = list(features)
    # Refuse duplicate columns because removal would be ambiguous.
    if len(set(feature_list)) != len(feature_list):
        # Report the duplicate-name problem.
        raise ValueError("features contain duplicates")
    # Find every graph feature missing from the feature list.
    missing = [name for name in GRAPH_FEATURES if name not in feature_list]
    # Refuse a partial graph layer rather than silently skipping a feature.
    if missing:
        # Report exactly which graph features are missing.
        raise ValueError(f"graph features missing from feature list: {missing}")
    # Return the copied feature list.
    return feature_list


# Require named columns on a matrix before selecting full or ablated features.
def _require_columns(x_values, features, name):
    # Read the available column names without requiring a DataFrame subclass.
    available = list(getattr(x_values, "columns", []))
    # Refuse a matrix without named columns.
    if not available:
        # Report the missing-column contract.
        raise ValueError(f"{name} must be a pandas DataFrame with named columns")
    # Find every requested feature that is absent.
    missing = [feature for feature in features if feature not in available]
    # Refuse missing features before any fit.
    if missing:
        # Report exactly which features are missing.
        raise ValueError(f"{name} is missing features: {missing}")


# Require aligned, non-empty, binary, two-class labels for one window.
def _require_labels(y_values, expected_length, name):
    # Read labels as floats so NaN is detectable before the integer cast.
    raw = np.asarray(y_values, dtype=float)
    # Require the label count to align with the matrix.
    if len(raw) != int(expected_length):
        # Report the length mismatch.
        raise ValueError(f"{name} labels do not align with the matrix")
    # Refuse an empty window.
    if raw.size == 0:
        # Report the empty-window problem.
        raise ValueError(f"{name} window must be non-empty")
    # Refuse NaN or infinite labels.
    if not np.isfinite(raw).all():
        # Report the non-finite label problem.
        raise ValueError(f"{name} labels contain NaN")
    # Require binary labels.
    if not np.isin(raw, (0.0, 1.0)).all():
        # Report the label contract.
        raise ValueError(f"{name} labels must be binary 0/1")
    # Require both classes so PR-AUC and ROC-AUC are defined.
    if raw.min() == raw.max():
        # Report the single-class window.
        raise ValueError(f"{name} labels must contain both classes")
    # Return integer labels after the guards.
    return raw.astype(int)


# Compute drops and the paired block bootstrap interval for one ablated score vector.
def _loo_row(feature, kept_count, full_count, full_pr_auc, ablated_metrics, full_scores, ablated_scores, labels, steps, n_resamples, seed, block_steps, ci_level):
    # Compute the absolute PR-AUC drop from the full model.
    absolute_drop = float(full_pr_auc - ablated_metrics["pr_auc"])
    # Compute the relative PR-AUC drop against the positive full-feature PR-AUC.
    relative_drop = float(absolute_drop / full_pr_auc)
    # Resample paired blocks and compute the PR-AUC difference interval.
    bootstrap = paired_block_bootstrap_ci(
        labels,
        full_scores,
        ablated_scores,
        steps,
        n_resamples=n_resamples,
        seed=seed,
        block_steps=block_steps,
        ci_level=ci_level,
    )
    # Return one described-only LOO row with no pass/fail rule field.
    return {
        "removed_feature": feature,
        "feature_count_full": int(full_count),
        "feature_count_ablated": int(kept_count),
        "ablated": ablated_metrics,
        "absolute_drop_pr_auc": absolute_drop,
        "relative_drop": relative_drop,
        "bootstrap": bootstrap,
    }


# Evaluate the Model A holdout leave-one-out path for one estimator.
def evaluate_holdout_loo(
    features,
    estimator_factory,
    params,
    x_train,
    y_train,
    train_steps,
    x_valid,
    y_valid,
    valid_steps,
    test_range,
    full_scores=None,
    graph_features=GRAPH_FEATURES,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    block_steps=BLOCK_STEPS,
    ci_level=CI_LEVEL,
):
    # Require all six graph features in the full feature list.
    feature_list = _require_feature_layer(features)
    # Refuse test rows in the training window before any fit.
    assert_no_test_rows(train_steps, test_range)
    # Refuse test rows in the validation window before any fit.
    assert_no_test_rows(valid_steps, test_range)
    # Require every full-model training column.
    _require_columns(x_train, feature_list, "x_train")
    # Require every full-model validation column.
    _require_columns(x_valid, feature_list, "x_valid")
    # Validate training labels and get integers.
    train_labels = _require_labels(y_train, len(x_train), "train")
    # Validate validation labels and get integers.
    valid_labels = _require_labels(y_valid, len(x_valid), "validation")
    # Read validation steps as floats for length checks and bootstrap grouping.
    step_values = np.asarray(valid_steps, dtype=float)
    # Require validation steps to align with validation labels.
    if len(step_values) != len(valid_labels):
        # Report the step-length mismatch.
        raise ValueError("validation steps do not align with labels")
    # Require training steps to align with training labels.
    if len(np.asarray(train_steps, dtype=float)) != len(train_labels):
        # Report the step-length mismatch.
        raise ValueError("training steps do not align with labels")
    # Use provided full scores or fit the full model once.
    if full_scores is None:
        # Fit the full estimator with the frozen factory and hyperparameters.
        full_model = estimator_factory(params, train_labels)
        # Fit on every declared feature.
        full_model.fit(x_train.loc[:, feature_list], train_labels)
        # Score the validation rows with the full model.
        full_array = np.asarray(full_model.predict_proba(x_valid.loc[:, feature_list])[:, 1], dtype=float)
    # Otherwise reuse the gated full-model scores.
    else:
        # Read the provided full validation scores as floats.
        full_array = np.asarray(full_scores, dtype=float)
        # Require aligned validation scores.
        if len(full_array) != len(valid_labels):
            # Report the score-length mismatch.
            raise ValueError("full_scores do not align with validation labels")
        # Refuse non-finite full scores.
        if not np.isfinite(full_array).all():
            # Report the score problem.
            raise ValueError("full_scores contain NaN")
    # Compute the full-feature metrics.
    full_metrics = compute_metrics(valid_labels, full_array)
    # Read the full-feature PR-AUC as a positive float.
    full_pr_auc = float(full_metrics["pr_auc"])
    # Refuse a non-positive full PR-AUC because relative drop would be undefined.
    if full_pr_auc <= 0.0:
        # Report the undefined relative-drop problem.
        raise ValueError("full PR-AUC must be positive")
    # Collect one LOO row per declared graph feature.
    loo_rows = []
    # Remove each graph feature alone in frozen order.
    for feature in graph_features:
        # Remove exactly this single feature from the full list.
        kept, _removed = select_ablated_features(feature_list, [feature])
        # Fit the ablated estimator with the same factory and hyperparameters.
        ablated_model = estimator_factory(params, train_labels)
        # Fit on the training rows with only this feature removed.
        ablated_model.fit(x_train.loc[:, kept], train_labels)
        # Score the same validation rows without that feature.
        ablated_scores = np.asarray(ablated_model.predict_proba(x_valid.loc[:, kept])[:, 1], dtype=float)
        # Compute the ablated metric block.
        ablated_metrics = compute_metrics(valid_labels, ablated_scores)
        # Append the single-feature LOO row.
        loo_rows.append(
            _loo_row(
                feature,
                len(kept),
                len(feature_list),
                full_pr_auc,
                ablated_metrics,
                full_array,
                ablated_scores,
                valid_labels,
                step_values,
                n_resamples,
                seed,
                block_steps,
                ci_level,
            )
        )
    # Return the full reference, counts, and six LOO rows.
    return {
        "full": full_metrics,
        "feature_counts": {
            "full": int(len(feature_list)),
            "ablated": int(len(feature_list) - 1),
            "dropped": 1,
        },
        "loo": loo_rows,
    }


# Evaluate the Model B out-of-fold leave-one-out path for one estimator.
def evaluate_oof_loo(
    features,
    estimator_factory,
    params,
    x_train,
    y_train,
    steps,
    test_range,
    full_scores=None,
    graph_features=GRAPH_FEATURES,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    block_steps=BLOCK_STEPS,
    ci_level=CI_LEVEL,
):
    # Require all six graph features in the full feature list.
    feature_list = _require_feature_layer(features)
    # Refuse test rows in the OOF window before any fit.
    assert_no_test_rows(steps, test_range)
    # Require every full-model training column.
    _require_columns(x_train, feature_list, "x_train")
    # Validate training labels and get integers.
    labels = _require_labels(y_train, len(x_train), "OOF training")
    # Read steps as floats for length checks and bootstrap grouping.
    step_values = np.asarray(steps, dtype=float)
    # Require steps to align with labels.
    if len(step_values) != len(labels):
        # Report the step-length mismatch.
        raise ValueError("OOF steps do not align with labels")
    # Use provided full OOF scores or compute the full OOF path once.
    if full_scores is None:
        # Compute full-feature OOF scores with the frozen factory and params.
        full_array = np.asarray(
            out_of_fold_predictions(
                estimator_factory,
                params,
                x_train.loc[:, feature_list],
                labels,
            ),
            dtype=float,
        )
    # Otherwise reuse the gated full OOF scores.
    else:
        # Read the provided full OOF scores as floats.
        full_array = np.asarray(full_scores, dtype=float)
        # Require aligned OOF scores.
        if len(full_array) != len(labels):
            # Report the score-length mismatch.
            raise ValueError("full_scores do not align with OOF labels")
    # Keep rows that received finite full-feature OOF scores.
    full_keep = np.isfinite(full_array)
    # Refuse an empty scored set.
    if not full_keep.any():
        # Report the unscored OOF path.
        raise ValueError("OOF path produced no scored rows")
    # Compute the full-feature metrics on the scored rows.
    full_metrics = compute_metrics(labels[full_keep], full_array[full_keep])
    # Read the full-feature PR-AUC as a positive float.
    full_pr_auc = float(full_metrics["pr_auc"])
    # Refuse a non-positive full PR-AUC because relative drop would be undefined.
    if full_pr_auc <= 0.0:
        # Report the undefined relative-drop problem.
        raise ValueError("full PR-AUC must be positive")
    # Collect one LOO row per declared graph feature.
    loo_rows = []
    # Remove each graph feature alone in frozen order.
    for feature in graph_features:
        # Remove exactly this single feature from the full list.
        kept, _removed = select_ablated_features(feature_list, [feature])
        # Compute ablated-feature OOF scores on the same time-ordered folds.
        ablated_array = np.asarray(
            out_of_fold_predictions(
                estimator_factory,
                params,
                x_train.loc[:, kept],
                labels,
            ),
            dtype=float,
        )
        # Keep rows scored in both paths and refuse a changed scored-row set.
        keep = full_keep & np.isfinite(ablated_array)
        # Require the ablated path to score the exact same rows as the full path.
        if not np.array_equal(keep, full_keep):
            # Report the scored-row mismatch.
            raise ValueError("ablated OOF scored rows differ from the full path")
        # Compute the ablated metric block on the shared scored rows.
        ablated_metrics = compute_metrics(labels[keep], ablated_array[keep])
        # Append the single-feature LOO row.
        loo_rows.append(
            _loo_row(
                feature,
                len(kept),
                len(feature_list),
                full_pr_auc,
                ablated_metrics,
                full_array[keep],
                ablated_array[keep],
                labels[keep],
                step_values[keep],
                n_resamples,
                seed,
                block_steps,
                ci_level,
            )
        )
    # Return the full reference, counts, and six LOO rows.
    return {
        "full": full_metrics,
        "feature_counts": {
            "full": int(len(feature_list)),
            "ablated": int(len(feature_list) - 1),
            "dropped": 1,
        },
        "loo": loo_rows,
    }


# Copy the known drop-all-six numeric row from the A8b raw JSON for comparison only.
def copy_drop_all_six(raw_payload, model_key, estimator_key):
    # Read the raw model block.
    raw_model = raw_payload["results"][model_key]
    # Read the raw primary estimator block.
    raw_block = raw_model["estimators"][estimator_key]
    # Return the numeric comparison fields without applying or copying a new rule.
    return {
        "source": "docs/graph-ablation-raw.json",
        "source_model": model_key,
        "source_estimator": estimator_key,
        "dropped_feature_count": int(len(raw_payload["graph_features"])),
        "full": dict(raw_block["full"]),
        "ablated": dict(raw_block["ablated"]),
        "absolute_drop_pr_auc": float(raw_block["delta_pr_auc"]),
        "relative_drop": float(raw_block["relative_drop"]),
        "bootstrap": dict(raw_block["bootstrap"]),
    }


# Build the committed payload from the gate, hash, and result blocks.
def build_payload(gate_a, gate_b, hashes, results, graph_features=GRAPH_FEATURES):
    # Return the aggregate payload in a fixed key order.
    return {
        "spec": "docs/graph-loo.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "primary_estimators": ["model_a/xgboost", "model_b/logistic"],
        "bootstrap": {
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "block_steps": BLOCK_STEPS,
            "ci_level": CI_LEVEL,
        },
        "graph_features": list(graph_features),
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
    lines.append("# Graph Leave-One-Out Ablation Results")
    # Write the Purpose header field.
    lines.append(
        "**Purpose.** Record the A9 validation-only leave-one-out ablation over the six "
        "M4 graph features for the pre-registered primary estimators, Model A XGBoost "
        "and Model B logistic."
    )
    # Write the Inputs header field.
    lines.append(
        "**Inputs.** Frozen feature tables and `dev_selection.json` settings under "
        "`data/` and `models/` (read-only); frozen joblibs are hashed but never written; "
        "`docs/graph-ablation-raw.json` supplies the copied drop-all-six comparison row."
    )
    # Write the Outputs header field.
    lines.append(
        "**Outputs.** `docs/graph-loo-raw.json` and this markdown, generated from that JSON."
    )
    # Write the How to run header field.
    lines.append(
        "**How to run.** `.venv\\Scripts\\python.exe -m src.ablation.step_run_graph_loo`"
    )
    # Write the Used by header field.
    lines.append(
        "**Used by.** The A9 graph-LOO record and the final audit report."
    )
    # Write the descriptive-only note from the payload flag.
    lines.append(
        f"**Descriptive only.** `descriptive_only={payload['descriptive_only']}`; no new "
        "pass/fail rule is applied to the LOO rows."
    )
    # Read the bootstrap settings block.
    bootstrap_settings = payload["bootstrap"]
    # Write the bootstrap settings in plain English from payload values.
    lines.append(
        f"**Bootstrap.** Paired {bootstrap_settings['block_steps']}-step-block bootstrap "
        f"{bootstrap_settings['ci_level'] * 100.0:.0f}% CI "
        f"({bootstrap_settings['n_resamples']} resamples, seed {bootstrap_settings['seed']})."
    )
    # Add a blank line.
    lines.append("")
    # Write the graph-features heading.
    lines.append(f"## Leave-one-out graph features ({len(payload['graph_features'])})")
    # Write every graph feature name.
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
        "| Model | Estimator | Rows | Positives | Recorded PR-AUC | Recomputed PR-AUC "
        "| Abs diff | Tolerance | Passed |"
    )
    # Write the gate table alignment row.
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    # Map gate keys to display labels.
    gate_rows = (
        ("model_a_xgboost", "Model A", "XGBoost"),
        ("model_b_logistic", "Model B", "logistic"),
    )
    # Write one row per gate entry.
    for key, model_name, estimator_name in gate_rows:
        # Read the gate block.
        block = payload["gate"][key]
        # Append the formatted gate row from payload values.
        lines.append(
            f"| {model_name} | {estimator_name} | {block['rows']:,} | "
            f"{block['positives']:,} | {block['recorded_pr_auc']:.6f} | "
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
        lines.append(f"### {model_block['model']} {model_block['estimator']} — {model_block['validation']}")
        # Add a blank line.
        lines.append("")
        # Write the full reference table heading.
        lines.append("| Reference | Role | Features | Rows | Positives | Full PR-AUC | Full ROC-AUC |")
        # Write the full reference table alignment row.
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        # Read the full-feature metric block.
        full = model_block["full"]
        # Read the top-level feature counts.
        feature_counts = model_block["feature_counts"]
        # Append the full reference row.
        lines.append(
            f"| Full model | {model_block['role']} | {feature_counts['full']} | "
            f"{full['rows']:,} | {full['positives']:,} | {full['pr_auc']:.6f} | "
            f"{full['roc_auc']:.6f} |"
        )
        # Add a blank line.
        lines.append("")
        # Write the LOO table heading.
        lines.append(
            "| Removed feature | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC "
            "| Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |"
        )
        # Write the LOO table alignment row.
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        # Write one row per single-feature ablation.
        for row in model_block["loo"]:
            # Read the ablated metric block.
            ablated = row["ablated"]
            # Read the bootstrap interval block.
            row_bootstrap = row["bootstrap"]
            # Append the formatted LOO row.
            lines.append(
                f"| `{row['removed_feature']}` | {row['feature_count_full']}→"
                f"{row['feature_count_ablated']} | {ablated['pr_auc']:.6f} | "
                f"{ablated['roc_auc']:.6f} | {row['absolute_drop_pr_auc']:.6f} | "
                f"{row['relative_drop']:.6f} | {row_bootstrap['ci_low']:.6f} | "
                f"{row_bootstrap['ci_high']:.6f} |"
            )
        # Add a blank line.
        lines.append("")
        # Write the comparison heading.
        lines.append("### Drop-all-six comparison (copied from `docs/graph-ablation-raw.json`)")
        # Add a blank line.
        lines.append("")
        # Write the comparison table heading.
        lines.append(
            "| Comparison | Features full→ablated | Ablated PR-AUC | Ablated ROC-AUC "
            "| Absolute PR-AUC drop | Relative drop | 95% CI low | 95% CI high |"
        )
        # Write the comparison table alignment row.
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        # Read the copied drop-all-six block.
        drop_all_six = model_block["drop_all_six"]
        # Read the copied ablated metric block.
        copied_ablated = drop_all_six["ablated"]
        # Read the copied bootstrap interval block.
        copied_bootstrap = drop_all_six["bootstrap"]
        # Compute the ablated feature count from the copied dropped count.
        copied_ablated_count = int(feature_counts["full"] - drop_all_six["dropped_feature_count"])
        # Append the copied comparison row.
        lines.append(
            f"| drop all 6 | {feature_counts['full']}→{copied_ablated_count} | "
            f"{copied_ablated['pr_auc']:.6f} | {copied_ablated['roc_auc']:.6f} | "
            f"{drop_all_six['absolute_drop_pr_auc']:.6f} | "
            f"{drop_all_six['relative_drop']:.6f} | {copied_bootstrap['ci_low']:.6f} | "
            f"{copied_bootstrap['ci_high']:.6f} |"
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


# Run the one-shot A9 leave-one-out graph ablation pass and write the two committed outputs.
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
    # Split Model A into train and validation windows only; the test window is never scored.
    windows_a = split_model_a(frame_a)
    # Name the Model A training window.
    train_a = windows_a["train"]
    # Name the Model A validation window.
    valid_a = windows_a["validation"]
    # Apply the frozen Model A TRAIN drop rule.
    kept_a, _dropped_a = select_model_a_features(train_a, names_a)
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
    # Fit the frozen Model A XGBoost pipeline once for the reproduction gate.
    gate_model_a = xgboost_factory(dev_a["xgboost"]["params"], y_train_a)
    # Fit on the training window.
    gate_model_a.fit(x_train_a, y_train_a)
    # Score the validation window for the gate.
    gate_scores_a = np.asarray(gate_model_a.predict_proba(x_valid_a)[:, 1], dtype=float)
    # Compare the recomputed PR-AUC with the recorded dev_selection value.
    gate_a = check_gate(
        dev_a["xgboost"]["validation_metrics"]["pr_auc"],
        compute_metrics(y_valid_a, gate_scores_a)["pr_auc"],
    )
    # Record the Model A validation row count in the gate block.
    gate_a["rows"] = int(len(y_valid_a))
    # Record the Model A validation positive count in the gate block.
    gate_a["positives"] = int(y_valid_a.sum())
    # Load the frozen Model B frame and manifest feature list.
    frame_b, names_b, _ = load_model_b()
    # Split Model B into training and test windows only; the test window is never scored.
    windows_b = split_model_b(frame_b)
    # Name the Model B training window.
    train_b = windows_b["validation"]
    # Build the Model B training matrix with all 35 manifest features.
    x_train_b = feature_matrix(train_b, names_b)
    # Read the Model B training labels.
    y_train_b = train_b["label"].to_numpy(dtype=int)
    # Read the Model B training step numbers.
    steps_b = train_b["step"].to_numpy()
    # Fit the frozen Model B logistic OOF pipeline once for the reproduction gate.
    gate_oof_b = np.asarray(
        out_of_fold_predictions(
            logistic_factory,
            dev_b["logistic"]["params"],
            x_train_b,
            y_train_b,
        ),
        dtype=float,
    )
    # Keep the scored OOF rows.
    gate_keep_b = np.isfinite(gate_oof_b)
    # Compare the recomputed OOF PR-AUC with the recorded dev_selection value.
    gate_b = check_gate(
        dev_b["logistic"]["validation_metrics"]["pr_auc"],
        compute_metrics(y_train_b[gate_keep_b], gate_oof_b[gate_keep_b])["pr_auc"],
    )
    # Record the Model B scored OOF row count in the gate block.
    gate_b["rows"] = int(gate_keep_b.sum())
    # Record the Model B scored OOF positive count in the gate block.
    gate_b["positives"] = int(y_train_b[gate_keep_b].sum())
    # Run the primary Model A XGBoost leave-one-out ablation using the gated full scores.
    loo_a = evaluate_holdout_loo(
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
        full_scores=gate_scores_a,
    )
    # Run the primary Model B logistic leave-one-out ablation using the gated full OOF scores.
    loo_b = evaluate_oof_loo(
        names_b,
        logistic_factory,
        dev_b["logistic"]["params"],
        x_train_b,
        y_train_b,
        steps_b,
        MODEL_B_TEST_RANGE,
        full_scores=gate_oof_b,
    )
    # Read the committed A8b raw JSON for the drop-all-six comparison rows.
    raw_ablation = _load_json(ABLATION_RAW_PATH)
    # Assemble the two primary model result blocks.
    results = {
        "model_a": {
            "model": "Model A",
            "estimator": "xgboost",
            "role": "primary",
            "validation": MODEL_A_VALIDATION_LABEL,
            "feature_counts": loo_a["feature_counts"],
            "full": loo_a["full"],
            "loo": loo_a["loo"],
            "drop_all_six": copy_drop_all_six(raw_ablation, "model_a", "xgboost"),
        },
        "model_b": {
            "model": "Model B",
            "estimator": "logistic",
            "role": "primary",
            "validation": MODEL_B_VALIDATION_LABEL,
            "feature_counts": loo_b["feature_counts"],
            "full": loo_b["full"],
            "loo": loo_b["loo"],
            "drop_all_six": copy_drop_all_six(raw_ablation, "model_b", "logistic"),
        },
    }
    # Re-hash the frozen Model A XGBoost joblib and require an unchanged hash.
    hash_a_after = assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before)
    # Re-hash the frozen Model B logistic joblib and require an unchanged hash.
    hash_b_after = assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before)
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
        f"[GraphLOO] gate A xgboost recorded={gate_a['recorded_pr_auc']:.12g} "
        f"recomputed={gate_a['recomputed_pr_auc']:.12g} diff={gate_a['abs_diff']:.3g}"
    )
    # Print the second gate value for the run log.
    print(
        f"[GraphLOO] gate B logistic recorded={gate_b['recorded_pr_auc']:.12g} "
        f"recomputed={gate_b['recomputed_pr_auc']:.12g} diff={gate_b['abs_diff']:.3g}"
    )
    # Print the number of LOO rows produced for each model.
    print(f"[GraphLOO] model_a rows={len(results['model_a']['loo'])} model_b rows={len(results['model_b']['loo'])}")
    # Print the two committed output paths.
    print(f"[GraphLOO] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path too.
    print(f"[GraphLOO] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot leave-one-out graph-ablation pass.
    main()
