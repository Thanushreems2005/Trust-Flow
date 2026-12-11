# Purpose: Train and evaluate the unsupervised Isolation Forest for Model B with a guarded final test.
# Inputs: Frozen Model B feature tables, raw synthetic_ato labels/audit columns, and saved final references.
# Outputs: IF dev selection, IF final results, fitted IF artifact, final-run log, test scores, and console tables.
# How to run: python -m src.models.step05_isolation_forest_model_b --stage dev, then --stage final.
# Used by: the F6 unsupervised stage; labels are used only for validation thresholding and reporting, never for fitting.

# Parse the stage and force flags.
import argparse

# Record UTC timestamps in saved results.
from datetime import datetime, timezone

# Resolve artifact paths from this file location.
from pathlib import Path

# Persist the fitted Isolation Forest under the gitignored models/ directory.
import joblib

# Use numpy for finite masks and formatting.
import numpy as np

# Import the frozen Model B loader and feature-matrix helper.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_model_b,
)

# Import the shared metric and guard helpers.
from src.models.model_utils import (
    binary_metrics,
    choose_threshold,
    final_run_guard,
    save_json,
    load_json,
    print_metric_block,
    print_time_splits,
)

# Import the shared Isolation Forest helpers.
from src.models.isolation_forest_utils import (
    ISOLATION_FOREST_CANDIDATES,
    anomaly_scores,
    fit_isolation_forest,
    lookalike_false_positive_rate,
    median_fill,
    median_fill_recorded,
    per_scenario_metrics,
    save_test_scores,
    select_isolation_forest_candidates,
)

# Resolve the repository root as three levels above src/models/step05_isolation_forest_model_b.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every Model B Isolation Forest artifact under the existing Model B directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "model_b"

# Save the frozen dev-stage selection here.
DEV_SELECTION_PATH = ARTIFACT_DIR / "if_dev_selection.json"

# Save the frozen final-stage results here.
FINAL_RESULTS_PATH = ARTIFACT_DIR / "if_final_results.json"

# Append every Isolation Forest final run to this separate guard log.
FINAL_LOG_PATH = ARTIFACT_DIR / "if_final_runs.jsonl"

# Save the fitted final Isolation Forest here.
FINAL_MODEL_PATH = ARTIFACT_DIR / "if_final.joblib"

# Save the final test scores here for the hardening stage.
TEST_SCORES_PATH = ARTIFACT_DIR / "if_final_test_scores.npz"

# Read the already-saved supervised results for the labelled reference only.
SUPERVISED_RESULTS_PATH = ARTIFACT_DIR / "final_results.json"

# Freeze the all-layer name used by the primary model.
ALL_LAYERS = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Freeze the three-layer comparison name required by the protocol.
THREE_LAYERS = ("m1_transaction", "m2_velocity", "m3_behaviour")


# Return the manifest features for one layer set in manifest order.
def layer_features(manifest, layers):
    # Select the requested manifest rows while preserving manifest order.
    selected = manifest.loc[manifest["layer"].isin(layers), "column"].tolist()
    # Refuse an empty selection.
    if not selected:
        # Report the empty layer set.
        raise RuntimeError(f"layer set {layers} has no manifest features")
    # Return the selected feature names.
    return selected


# Evaluate one feature set on the validation window with the selected IF settings.
def validation_layer_result(best_params, feature_set, history_filled, validation_filled, y_valid):
    # Build the fit matrix for this feature set.
    x_fit = feature_matrix(history_filled, feature_set)
    # Build the validation matrix for this feature set.
    x_valid = feature_matrix(validation_filled, feature_set)
    # Fit the forest on the unlabelled history window.
    model = fit_isolation_forest(best_params, x_fit)
    # Score the validation window.
    scores = anomaly_scores(model, x_valid)
    # Choose the validation threshold with the shared rule.
    threshold, threshold_rule = choose_threshold(y_valid, scores)
    # Compute the validation metrics.
    metrics = binary_metrics(y_valid, scores, threshold)
    # Return the validation evidence.
    return {
        "features": list(feature_set),
        "n_features": len(feature_set),
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": metrics,
    }


# Build the dev-stage selection from history and validation data only.
def run_dev():
    # Load features, labels, and the manifest.
    frame, feature_names, manifest = load_model_b()
    # Refuse forbidden inputs before any fitting.
    assert_no_forbidden_features(feature_names)
    # Select the history fit window.
    history_frame = frame.loc[frame["window"] == "history"].copy()
    # Select the validation thresholding window.
    validation_frame = frame.loc[frame["window"] == "validation"].copy()
    # Select the test window only for row counts.
    test_frame = frame.loc[frame["window"] == "test"].copy()
    # Print the required time-split ranges and positive counts.
    print_time_splits(
        "Model B IF",
        {
            "history": history_frame,
            "validation": validation_frame,
            "test": test_frame,
        },
    )
    # Compute history medians and fill history and validation.
    medians, history_filled, filled_frames = median_fill(
        history_frame,
        feature_names,
        validation_frame,
    )
    # Read the filled validation frame.
    validation_filled = filled_frames[0]
    # Build the unlabelled history matrix.
    x_fit = feature_matrix(history_filled, feature_names)
    # Build the validation matrix.
    x_valid = feature_matrix(validation_filled, feature_names)
    # Read validation labels for selection and thresholding only.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Print the feature and row counts.
    print(
        f"[Model B IF] features={len(feature_names)} history_rows={len(history_frame):,} "
        f"validation_rows={len(validation_frame):,} validation_positives={int(y_valid.sum()):,}"
    )
    # Select the candidate by validation PR-AUC only.
    best, candidates = select_isolation_forest_candidates(
        x_fit,
        y_valid,
        x_valid,
        ISOLATION_FOREST_CANDIDATES,
    )
    # Print the selected configuration.
    print(
        f"[Model B IF] selected {best['params']} "
        f"validation_pr_auc={best['validation_pr_auc']:.4f} "
        f"validation_roc_auc={best['validation_roc_auc']:.4f}"
    )
    # Fit the selected configuration on the unlabelled history window.
    model = fit_isolation_forest(best["params"], x_fit)
    # Score the validation window.
    validation_scores = anomaly_scores(model, x_valid)
    # Choose the validation threshold with the shared precision rule.
    threshold, threshold_rule = choose_threshold(y_valid, validation_scores)
    # Compute the validation metrics at that threshold.
    validation_metrics = binary_metrics(y_valid, validation_scores, threshold)
    # Print the validation metrics.
    print_metric_block("Model B IF", "validation", validation_metrics)
    # Print the selected threshold rule.
    print(f"[Model B IF] threshold_rule={threshold_rule}")
    # Build the all-layer feature list.
    all_features = layer_features(manifest, ALL_LAYERS)
    # Build the three-layer feature list.
    three_features = layer_features(manifest, THREE_LAYERS)
    # Refuse a changed all-layer list.
    if list(all_features) != list(feature_names):
        # Stop rather than compare different feature contracts.
        raise RuntimeError("Model B manifest all-layer features changed")
    # Evaluate the required three-layer validation comparison.
    three_layer = validation_layer_result(
        best["params"],
        three_features,
        history_filled,
        validation_filled,
        y_valid,
    )
    # Evaluate the all-layer validation comparison for a matched pair.
    all_layer = validation_layer_result(
        best["params"],
        all_features,
        history_filled,
        validation_filled,
        y_valid,
    )
    # Print the required layer comparison.
    print("[Model B IF] validation layer comparison")
    # Print the three-layer row.
    print(
        f"[Model B IF]   M1+M2+M3   features={three_layer['n_features']:>2} "
        f"PR-AUC={three_layer['validation_metrics']['pr_auc']:.4f} "
        f"ROC-AUC={three_layer['validation_metrics']['roc_auc']:.4f}"
    )
    # Print the all-layer row.
    print(
        f"[Model B IF]   M1+M2+M3+M4 features={all_layer['n_features']:>2} "
        f"PR-AUC={all_layer['validation_metrics']['pr_auc']:.4f} "
        f"ROC-AUC={all_layer['validation_metrics']['roc_auc']:.4f}"
    )
    # Read the saved supervised reference when it exists.
    supervised_reference = None
    # Load saved final results only when present.
    if SUPERVISED_RESULTS_PATH.exists():
        # Load the saved JSON payload.
        supervised_reference = load_json(SUPERVISED_RESULTS_PATH)
    # Build the saved dev payload.
    payload = {
        "model": "model_b",
        "model_name": "isolation_forest",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "features": feature_names,
        "history_steps": [1, 720],
        "validation_steps": [721, 1056],
        "test_steps": [1057, 1560],
        "history_rows": int(len(history_frame)),
        "history_positives": int(history_frame["label"].sum()),
        "validation_rows": int(len(validation_frame)),
        "validation_positives": int(y_valid.sum()),
        "test_rows": int(len(test_frame)),
        "test_positives": int(test_frame["label"].sum()),
        "fit_uses_labels": False,
        "median_fill": medians,
        "candidates": candidates,
        "selected_params": best["params"],
        "selected_validation_pr_auc": best["validation_pr_auc"],
        "selected_validation_roc_auc": best["validation_roc_auc"],
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": validation_metrics,
        "layer_comparison": {
            "M1+M2+M3": three_layer,
            "M1+M2+M3+M4": all_layer,
        },
        "supervised_reference_loaded": supervised_reference is not None,
    }
    # Save the dev selection.
    save_json(DEV_SELECTION_PATH, payload)
    # Print the artifact location.
    print(f"[Model B IF] dev selection saved to {DEV_SELECTION_PATH}")


# Score the test window once with the frozen dev selection.
def run_final(force):
    # Require the dev selection before touching the test window.
    if not DEV_SELECTION_PATH.exists():
        # Explain how to produce the frozen selection.
        raise RuntimeError("Model B IF final requires a dev run first: --stage dev")
    # Read the frozen dev selection.
    selection = load_json(DEV_SELECTION_PATH)
    # Load features and labels.
    frame, feature_names, _ = load_model_b()
    # Refuse a feature set that changed after dev selection.
    if list(selection["features"]) != list(feature_names):
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model B IF feature list changed since the dev run")
    # Select the history fit window.
    history_frame = frame.loc[frame["window"] == "history"].copy()
    # Select the validation window for the frozen threshold evidence.
    validation_frame = frame.loc[frame["window"] == "validation"].copy()
    # Select the test window.
    test_frame = frame.loc[frame["window"] == "test"].copy()
    # Fill history with the recorded medians.
    history_filled = median_fill_recorded(
        history_frame,
        feature_names,
        selection["median_fill"],
    )
    # Fill validation with the recorded medians.
    validation_filled = median_fill_recorded(
        validation_frame,
        feature_names,
        selection["median_fill"],
    )
    # Fill test with the recorded medians.
    test_filled = median_fill_recorded(
        test_frame,
        feature_names,
        selection["median_fill"],
    )
    # Build the unlabelled history matrix.
    x_fit = feature_matrix(history_filled, feature_names)
    # Build the validation matrix for threshold verification.
    x_valid = feature_matrix(validation_filled, feature_names)
    # Build the test matrix.
    x_test = feature_matrix(test_filled, feature_names)
    # Read validation labels only to verify the frozen threshold evidence.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Read test labels only for reporting.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Fit the frozen Isolation Forest on unlabelled history rows.
    model = fit_isolation_forest(selection["selected_params"], x_fit)
    # Score validation to verify the frozen threshold.
    validation_scores = anomaly_scores(model, x_valid)
    # Read the frozen threshold.
    threshold = float(selection["threshold"])
    # Verify the frozen validation threshold with the same rule.
    rechecked_threshold, rechecked_rule = choose_threshold(y_valid, validation_scores)
    # Refuse a changed threshold decision.
    if not np.isclose(rechecked_threshold, threshold):
        # Stop rather than score with a changed decision.
        raise RuntimeError("Model B IF threshold changed since the dev run")
    # Guard and log the final run before scoring the test window.
    final_run_guard(
        FINAL_LOG_PATH,
        force,
        {
            "model": "model_b",
            "model_name": "isolation_forest",
            "stage": "final",
            "history_steps": [1, 720],
            "validation_steps": [721, 1056],
            "test_steps": [1057, 1560],
            "features": feature_names,
            "selected_params": selection["selected_params"],
            "threshold": threshold,
            "threshold_rule": rechecked_rule,
        },
    )
    # Save the fitted final forest.
    joblib.dump(model, FINAL_MODEL_PATH)
    # Score the test window exactly once.
    test_scores = anomaly_scores(model, x_test)
    # Compute the test metrics at the frozen threshold.
    test_metrics = binary_metrics(y_test, test_scores, threshold)
    # Compute the required per-scenario test table.
    scenario_rows = per_scenario_metrics(test_frame, test_scores, threshold)
    # Compute the required lookalike false-positive rate.
    lookalike = lookalike_false_positive_rate(test_frame, test_scores, threshold)
    # Save the test scores for the hardening stage.
    save_test_scores(TEST_SCORES_PATH, test_frame, test_scores)
    # Read the saved supervised reference when it exists.
    supervised_reference = None
    # Load saved final results only when present.
    if SUPERVISED_RESULTS_PATH.exists():
        # Load the saved JSON payload.
        supervised_reference = load_json(SUPERVISED_RESULTS_PATH)
    # Build the final results payload.
    payload = {
        "model": "model_b",
        "model_name": "isolation_forest",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dev_selection_path": str(DEV_SELECTION_PATH),
        "history_steps": [1, 720],
        "validation_steps": [721, 1056],
        "test_steps": [1057, 1560],
        "history_rows": int(len(history_frame)),
        "validation_rows": int(len(validation_frame)),
        "test_rows": int(len(test_frame)),
        "test_positives": int(y_test.sum()),
        "features": feature_names,
        "median_fill": selection["median_fill"],
        "selected_params": selection["selected_params"],
        "threshold": threshold,
        "threshold_rule": rechecked_rule,
        "validation_metrics": selection["validation_metrics"],
        "test_metrics": test_metrics,
        "per_scenario": scenario_rows,
        "lookalike_fpr": lookalike,
        "test_scores_path": str(TEST_SCORES_PATH),
        "fit_uses_labels": False,
        "supervised_reference_loaded": supervised_reference is not None,
        "layer_comparison": selection["layer_comparison"],
    }
    # Print the test metric block.
    print_metric_block("Model B IF", "test", test_metrics)
    # Print the frozen threshold and rule.
    print(f"[Model B IF] frozen threshold={threshold:.6f} rule={rechecked_rule}")
    # Print the per-scenario table heading.
    print("[Model B IF] per-scenario test results")
    # Print the column headings.
    print("[Model B IF] scenario positives roc_auc recall@threshold")
    # Print every scenario row.
    for row in scenario_rows:
        # Format an undefined AUC.
        auc_text = f"{row['roc_auc']:.4f}" if np.isfinite(row["roc_auc"]) else "NaN"
        # Format an undefined recall.
        recall_text = (
            f"{row['recall_at_threshold']:.4f}"
            if np.isfinite(row["recall_at_threshold"])
            else "NaN"
        )
        # Print one scenario line.
        print(
            f"[Model B IF] {row['scenario']:<32} {row['positives']:>4} "
            f"{auc_text:>8} {recall_text:>8}"
        )
    # Print the lookalike FPR.
    print(
        f"[Model B IF] lookalike FPR={lookalike['fpr']:.4f} "
        f"flagged={lookalike['flagged']:,}/{lookalike['rows']:,}"
    )
    # Save the final results.
    save_json(FINAL_RESULTS_PATH, payload)
    # Print the artifact location.
    print(f"[Model B IF] final results saved to {FINAL_RESULTS_PATH}")
    # Print the saved score location.
    print(f"[Model B IF] test scores saved to {TEST_SCORES_PATH}")


# Parse arguments and dispatch the requested stage.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Train and evaluate the Model B Isolation Forest.")
    # Require the stage.
    parser.add_argument("--stage", choices=("dev", "final"), required=True)
    # Allow a deliberate repeated final run.
    parser.add_argument("--force", action="store_true")
    # Parse arguments.
    args = parser.parse_args()
    # Run the selected stage.
    if args.stage == "dev":
        # Run history/validation only.
        run_dev()
    else:
        # Run the frozen test stage.
        run_final(args.force)


# Guard the CLI entry point.
if __name__ == "__main__":
    # Start the requested stage.
    main()
