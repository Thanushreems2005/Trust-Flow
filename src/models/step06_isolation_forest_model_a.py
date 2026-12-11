# Purpose: Train and evaluate the unsupervised Isolation Forest for Model A with a guarded final test.
# Inputs: Frozen Model A feature tables, raw PaySim labels by row index, and saved XGBoost final results.
# Outputs: IF dev selection, IF final results, fitted IF artifact, final-run log, test scores, and console tables.
# How to run: python -m src.models.step06_isolation_forest_model_a --stage dev, then --stage final.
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

# Import the frozen Model A loader and feature helpers.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_model_a,
    select_model_a_features,
    split_model_a,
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
    median_fill,
    median_fill_recorded,
    save_test_scores,
    select_isolation_forest_candidates,
)

# Resolve the repository root as three levels above src/models/step06_isolation_forest_model_a.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every Model A Isolation Forest artifact under the existing Model A directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "model_a"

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

# Read the already-saved XGBoost results for comparison only.
SUPERVISED_RESULTS_PATH = ARTIFACT_DIR / "final_results.json"


# Build the dev-stage selection from train and validation data only.
def run_dev():
    # Load features and labels.
    frame, feature_names, _ = load_model_a()
    # Split the frozen protocol windows.
    windows = split_model_a(frame)
    # Select the train fit window.
    train_frame = windows["train"]
    # Select the validation thresholding window.
    validation_frame = windows["validation"]
    # Select the test window only for row counts.
    test_frame = windows["test"]
    # Print the required time-split ranges and positive counts.
    print_time_splits("Model A IF", windows)
    # Drop constant and all-NaN TRAIN columns with the shared rule.
    kept_features, dropped = select_model_a_features(train_frame, feature_names)
    # Refuse forbidden inputs after selection.
    assert_no_forbidden_features(kept_features)
    # Compute train medians and fill train and validation.
    medians, train_filled, filled_frames = median_fill(
        train_frame,
        kept_features,
        validation_frame,
    )
    # Read the filled validation frame.
    validation_filled = filled_frames[0]
    # Build the unlabelled train matrix.
    x_fit = feature_matrix(train_filled, kept_features)
    # Build the validation matrix.
    x_valid = feature_matrix(validation_filled, kept_features)
    # Read validation labels for selection and thresholding only.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Print the feature and row counts.
    print(
        f"[Model A IF] features={len(kept_features)} dropped={len(dropped)} "
        f"train_rows={len(train_frame):,} validation_rows={len(validation_frame):,} "
        f"validation_positives={int(y_valid.sum()):,}"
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
        f"[Model A IF] selected {best['params']} "
        f"validation_pr_auc={best['validation_pr_auc']:.4f} "
        f"validation_roc_auc={best['validation_roc_auc']:.4f}"
    )
    # Fit the selected configuration on the unlabelled train window.
    model = fit_isolation_forest(best["params"], x_fit)
    # Score the validation window.
    validation_scores = anomaly_scores(model, x_valid)
    # Choose the validation threshold with the shared precision rule.
    threshold, threshold_rule = choose_threshold(y_valid, validation_scores)
    # Compute the validation metrics at that threshold.
    validation_metrics = binary_metrics(y_valid, validation_scores, threshold)
    # Print the validation metrics.
    print_metric_block("Model A IF", "validation", validation_metrics)
    # Print the selected threshold rule.
    print(f"[Model A IF] threshold_rule={threshold_rule}")
    # Read the saved XGBoost reference when it exists.
    supervised_reference = None
    # Load saved final results only when present.
    if SUPERVISED_RESULTS_PATH.exists():
        # Load the saved JSON payload.
        supervised_reference = load_json(SUPERVISED_RESULTS_PATH)
    # Build the saved dev payload.
    payload = {
        "model": "model_a",
        "model_name": "isolation_forest",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "features": kept_features,
        "manifest_features": feature_names,
        "dropped_columns": dropped,
        "train_steps": [1, 500],
        "validation_steps": [501, 620],
        "test_steps": [621, 743],
        "train_rows": int(len(train_frame)),
        "train_positives": int(train_frame["label"].sum()),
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
        "supervised_reference_loaded": supervised_reference is not None,
    }
    # Save the dev selection.
    save_json(DEV_SELECTION_PATH, payload)
    # Print the artifact location.
    print(f"[Model A IF] dev selection saved to {DEV_SELECTION_PATH}")


# Score the test window once with the frozen dev selection.
def run_final(force):
    # Require the dev selection before touching the test window.
    if not DEV_SELECTION_PATH.exists():
        # Explain how to produce the frozen selection.
        raise RuntimeError("Model A IF final requires a dev run first: --stage dev")
    # Read the frozen dev selection.
    selection = load_json(DEV_SELECTION_PATH)
    # Load features and labels.
    frame, feature_names, _ = load_model_a()
    # Refuse a changed manifest feature set.
    if list(selection["manifest_features"]) != list(feature_names):
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model A IF manifest feature list changed since the dev run")
    # Split the protocol windows.
    windows = split_model_a(frame)
    # Select the train fit window.
    train_frame = windows["train"]
    # Select the validation window for threshold verification.
    validation_frame = windows["validation"]
    # Select the test window.
    test_frame = windows["test"]
    # Recheck the dropped-column decision against TRAIN.
    rechecked_features, dropped = select_model_a_features(train_frame, feature_names)
    # Read the frozen kept feature list.
    kept_features = list(selection["features"])
    # Refuse a changed drop decision.
    if rechecked_features != kept_features:
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model A IF dropped-column decision changed since the dev run")
    # Fill train with the recorded medians.
    train_filled = median_fill_recorded(
        train_frame,
        kept_features,
        selection["median_fill"],
    )
    # Fill validation with the recorded medians.
    validation_filled = median_fill_recorded(
        validation_frame,
        kept_features,
        selection["median_fill"],
    )
    # Fill test with the recorded medians.
    test_filled = median_fill_recorded(
        test_frame,
        kept_features,
        selection["median_fill"],
    )
    # Build the unlabelled train matrix.
    x_fit = feature_matrix(train_filled, kept_features)
    # Build the validation matrix for threshold verification.
    x_valid = feature_matrix(validation_filled, kept_features)
    # Build the test matrix.
    x_test = feature_matrix(test_filled, kept_features)
    # Read validation labels only to verify the frozen threshold evidence.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Read test labels only for reporting.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Fit the frozen Isolation Forest on unlabelled train rows.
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
        raise RuntimeError("Model A IF threshold changed since the dev run")
    # Guard and log the final run before scoring the test window.
    final_run_guard(
        FINAL_LOG_PATH,
        force,
        {
            "model": "model_a",
            "model_name": "isolation_forest",
            "stage": "final",
            "train_steps": [1, 500],
            "validation_steps": [501, 620],
            "test_steps": [621, 743],
            "features": kept_features,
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
    # Save the test scores for the hardening stage.
    save_test_scores(TEST_SCORES_PATH, test_frame, test_scores)
    # Read the saved XGBoost reference when it exists.
    xgboost_reference = None
    # Load saved final results only when present.
    if SUPERVISED_RESULTS_PATH.exists():
        # Load the saved JSON payload.
        supervised = load_json(SUPERVISED_RESULTS_PATH)
        # Keep the XGBoost reference metrics only.
        xgboost_reference = {
            "threshold": supervised["estimators"]["xgboost"]["threshold"],
            "test_metrics": supervised["estimators"]["xgboost"]["test_metrics"],
        }
    # Build the final results payload.
    payload = {
        "model": "model_a",
        "model_name": "isolation_forest",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dev_selection_path": str(DEV_SELECTION_PATH),
        "features": kept_features,
        "dropped_columns": dropped,
        "train_steps": [1, 500],
        "validation_steps": [501, 620],
        "test_steps": [621, 743],
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(validation_frame)),
        "test_rows": int(len(test_frame)),
        "test_positives": int(y_test.sum()),
        "median_fill": selection["median_fill"],
        "selected_params": selection["selected_params"],
        "threshold": threshold,
        "threshold_rule": rechecked_rule,
        "validation_metrics": selection["validation_metrics"],
        "test_metrics": test_metrics,
        "test_scores_path": str(TEST_SCORES_PATH),
        "fit_uses_labels": False,
        "xgboost_reference": xgboost_reference,
    }
    # Print the test metric block.
    print_metric_block("Model A IF", "test", test_metrics)
    # Print the frozen threshold and rule.
    print(f"[Model A IF] frozen threshold={threshold:.6f} rule={rechecked_rule}")
    # Print the XGBoost comparison when the saved reference exists.
    if xgboost_reference is not None:
        # Read the saved XGBoost test metrics.
        xgb = xgboost_reference["test_metrics"]
        # Print the comparison line.
        print(
            f"[Model A IF] XGBoost reference PR-AUC={xgb['pr_auc']:.4f} "
            f"ROC-AUC={xgb['roc_auc']:.4f} "
            f"recall@50%prec={xgb['recall_at_50_precision']:.4f} "
            f"recall@20%prec={xgb['recall_at_20_precision']:.4f}"
        )
    # Save the final results.
    save_json(FINAL_RESULTS_PATH, payload)
    # Print the artifact location.
    print(f"[Model A IF] final results saved to {FINAL_RESULTS_PATH}")
    # Print the saved score location.
    print(f"[Model A IF] test scores saved to {TEST_SCORES_PATH}")


# Parse arguments and dispatch the requested stage.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Train and evaluate the Model A Isolation Forest.")
    # Require the stage.
    parser.add_argument("--stage", choices=("dev", "final"), required=True)
    # Allow a deliberate repeated final run.
    parser.add_argument("--force", action="store_true")
    # Parse arguments.
    args = parser.parse_args()
    # Run the selected stage.
    if args.stage == "dev":
        # Run train/validation only.
        run_dev()
    else:
        # Run the frozen test stage.
        run_final(args.force)


# Guard the CLI entry point.
if __name__ == "__main__":
    # Start the requested stage.
    main()
