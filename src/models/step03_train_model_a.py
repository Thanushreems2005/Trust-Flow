# Purpose: Train and evaluate Model A (PaySim recipient risk) with dev and final stages.
# Inputs: Frozen Model A features plus raw PaySim labels joined by zero-based row index through step01.
# Outputs: Dev selection JSON, final results JSON, fitted artifacts, final-run log, and console tables.
# How to run: python -m src.models.step03_train_model_a --stage dev, then --stage final.
# Used by: the F4/F5 modelling pipeline; the test window is scored only in the final stage.

# Parse the stage and force flags.
import argparse

# Record UTC timestamps in saved results.
from datetime import datetime, timezone

# Resolve artifact paths from this file location.
from pathlib import Path

# Persist fitted estimators under the gitignored models/ directory.
import joblib

# Use numpy for score arrays.
import numpy as np

# Compute PR-AUC during validation candidate selection.
from sklearn.metrics import average_precision_score

# Import the frozen loader and split helpers.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_model_a,
    select_model_a_features,
    split_model_a,
)

# Import the shared protocol helpers.
from src.models.model_utils import (
    binary_metrics,
    choose_threshold,
    final_run_guard,
    fit_final,
    label_shuffle_roc_auc,
    load_json,
    logistic_factory,
    print_metric_block,
    print_single_feature_scan,
    print_time_splits,
    print_top_importances,
    save_json,
    single_feature_scan,
    top_gain_importances,
    xgboost_factory,
)

# Resolve the repository root as three levels above src/models/step03_train_model_a.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every Model A artifact under one gitignored directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "model_a"

# Save the frozen dev-stage selection here.
DEV_SELECTION_PATH = ARTIFACT_DIR / "dev_selection.json"

# Save the frozen final-stage results here.
FINAL_RESULTS_PATH = ARTIFACT_DIR / "final_results.json"

# Append every final run to this guard log.
FINAL_LOG_PATH = ARTIFACT_DIR / "final_runs.jsonl"

# Keep a small fixed logistic C grid.
LOGISTIC_C_CANDIDATES = [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]

# Keep a small fixed XGBoost grid; selection is by validation-window PR-AUC only.
XGBOOST_CANDIDATES = [
    {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    },
    {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    },
    {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.10,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    },
    {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.10,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    },
]


# Select one candidate configuration on the frozen chronological validation window.
def select_on_validation(estimator_factory, candidates, x_train, y_train, x_valid, y_valid):
    # Prepare the candidate results.
    results = []
    # Evaluate every candidate.
    for params in candidates:
        # Fit the candidate on the training window.
        model = fit_final(estimator_factory, params, x_train, y_train)
        # Score the validation window.
        scores = model.predict_proba(x_valid)[:, 1]
        # Compute validation PR-AUC.
        score = float(average_precision_score(y_valid, scores))
        # Record the candidate and its validation score.
        results.append({"params": params, "validation_pr_auc": score})
    # Choose the candidate with the highest validation PR-AUC.
    best = max(results, key=lambda item: item["validation_pr_auc"])
    # Return the best result and every candidate result.
    return best, results


# Build the dev-stage selection from train/validation data only.
def run_dev():
    # Load features and labels.
    frame, feature_names, _ = load_model_a()
    # Split the frozen protocol windows.
    windows = split_model_a(frame)
    # Name the training window.
    train_frame = windows["train"]
    # Name the validation window.
    validation_frame = windows["validation"]
    # Name the test window for the time-split printout only.
    test_frame = windows["test"]
    # Print the required time-split ranges and positive counts.
    print_time_splits("Model A", windows)
    # Drop constant and all-NaN TRAIN columns and print the list.
    kept_features, dropped = select_model_a_features(train_frame, feature_names)
    # Refuse forbidden inputs after selection.
    assert_no_forbidden_features(kept_features)
    # Build the training matrix from kept manifest features only.
    x_train = feature_matrix(train_frame, kept_features)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the validation matrix from the same kept features.
    x_valid = feature_matrix(validation_frame, kept_features)
    # Read validation labels positionally.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Print the feature and row counts.
    print(
        f"[Model A] features={len(kept_features)} dropped={len(dropped)} "
        f"train_rows={len(train_frame):,} validation_rows={len(validation_frame):,}"
    )
    # Select logistic C on the validation window.
    best_logistic, logistic_results = select_on_validation(
        logistic_factory,
        LOGISTIC_C_CANDIDATES,
        x_train,
        y_train,
        x_valid,
        y_valid,
    )
    # Select the XGBoost configuration on the validation window.
    best_xgb, xgb_results = select_on_validation(
        xgboost_factory,
        XGBOOST_CANDIDATES,
        x_train,
        y_train,
        x_valid,
        y_valid,
    )
    # Print the selected configurations.
    print(f"[Model A] logistic selected: {best_logistic['params']} validation_pr_auc={best_logistic['validation_pr_auc']:.4f}")
    print(f"[Model A] xgboost selected: {best_xgb['params']} validation_pr_auc={best_xgb['validation_pr_auc']:.4f}")
    # Prepare the per-estimator record.
    selections = {}
    # Prepare the fitted dev models.
    fitted_models = {}
    # Evaluate both estimators.
    for name, factory, best in (
        ("logistic", logistic_factory, best_logistic),
        ("xgboost", xgboost_factory, best_xgb),
    ):
        # Fit the selected estimator on the training window.
        model = fit_final(factory, best["params"], x_train, y_train)
        # Keep the fitted dev model for artifact saving.
        fitted_models[name] = model
        # Produce validation scores.
        validation_scores = model.predict_proba(x_valid)[:, 1]
        # Choose the threshold on validation scores only.
        threshold, threshold_rule = choose_threshold(y_valid, validation_scores)
        # Compute the required validation metrics.
        validation_metrics = binary_metrics(y_valid, validation_scores, threshold)
        # Save the frozen selection and validation evidence.
        selections[name] = {
            "params": best["params"],
            "validation_pr_auc_selection": best["validation_pr_auc"],
            "candidate_results": logistic_results if name == "logistic" else xgb_results,
            "threshold": float(threshold),
            "threshold_rule": threshold_rule,
            "validation_metrics": validation_metrics,
        }
        # Print the validation metric block.
        print_metric_block("Model A", f"{name} validation", validation_metrics)
        # Print the threshold rule.
        print(f"[Model A/{name}] threshold_rule={threshold_rule}")
    # Save dev estimators for inspection.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    # Persist the logistic dev model.
    joblib.dump(fitted_models["logistic"], ARTIFACT_DIR / "dev_logistic.joblib")
    # Persist the XGBoost dev model.
    joblib.dump(fitted_models["xgboost"], ARTIFACT_DIR / "dev_xgboost.joblib")
    # Run the required XGBoost label-shuffle check against the unchanged validation window.
    shuffle_auc = label_shuffle_roc_auc(
        xgboost_factory,
        best_xgb["params"],
        x_train,
        y_train,
        x_eval=x_valid,
        y_eval=y_valid,
    )
    # Print the shuffle result.
    print(f"[Model A] label-shuffle XGBoost validation ROC-AUC={shuffle_auc:.4f}")
    # Read the XGBoost top gain importances.
    importances = top_gain_importances(fitted_models["xgboost"], kept_features)
    # Print the top importances.
    print_top_importances("Model A", importances)
    # Run the single-feature training scan on kept features.
    scan_rows = single_feature_scan(x_train, y_train, kept_features)
    # Print and flag the scan.
    flags = print_single_feature_scan("Model A", scan_rows)
    # Build the saved dev payload.
    payload = {
        "model": "model_a",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "features": kept_features,
        "manifest_features": feature_names,
        "dropped_columns": dropped,
        "train_steps": [1, 500],
        "validation_steps": [501, 620],
        "test_steps": [621, 743],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "validation_rows": int(len(validation_frame)),
        "validation_positives": int(y_valid.sum()),
        "test_rows": int(len(test_frame)),
        "test_positives": int(test_frame["label"].sum()),
        "logistic": selections["logistic"],
        "xgboost": selections["xgboost"],
        "label_shuffle_xgboost_roc_auc": float(shuffle_auc),
        "top_gain_importances": [[name, float(value)] for name, value in importances],
        "single_feature_scan": [[name, float(value)] for name, value in scan_rows],
        "single_feature_flags": [[name, float(value)] for name, value in flags],
    }
    # Save the dev selection.
    save_json(DEV_SELECTION_PATH, payload)
    # Print the artifact location.
    print(f"[Model A] dev selection saved to {DEV_SELECTION_PATH}")


# Score the test window once with the frozen dev selection.
def run_final(force):
    # Require the dev selection before touching the test window.
    if not DEV_SELECTION_PATH.exists():
        # Explain how to produce the frozen selection.
        raise RuntimeError("Model A final requires a dev run first: --stage dev")
    # Read the frozen dev selection.
    selection = load_json(DEV_SELECTION_PATH)
    # Load features and labels.
    frame, feature_names, _ = load_model_a()
    # Split the protocol windows.
    windows = split_model_a(frame)
    # Name the training window.
    train_frame = windows["train"]
    # Name the test window.
    test_frame = windows["test"]
    # Refread the kept feature list from the frozen selection.
    kept_features = list(selection["features"])
    # Refuse a changed manifest feature set.
    if list(selection["manifest_features"]) != list(feature_names):
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model A manifest feature list changed since the dev run")
    # Recheck the dropped-column audit against TRAIN.
    rechecked_features, dropped = select_model_a_features(train_frame, feature_names)
    # Refuse a changed drop decision.
    if rechecked_features != kept_features:
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model A dropped-column decision changed since the dev run")
    # Build the training matrix.
    x_train = feature_matrix(train_frame, kept_features)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the test matrix.
    x_test = feature_matrix(test_frame, kept_features)
    # Read test labels positionally.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Log and guard the final run before scoring the test window.
    final_run_guard(
        FINAL_LOG_PATH,
        force,
        {
            "model": "model_a",
            "stage": "final",
            "train_steps": [1, 500],
            "validation_steps": [501, 620],
            "test_steps": [621, 743],
            "features": kept_features,
            "dropped_columns": dropped,
        },
    )
    # Prepare the final results payload.
    payload = {
        "model": "model_a",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dev_selection_path": str(DEV_SELECTION_PATH),
        "features": kept_features,
        "dropped_columns": dropped,
        "train_steps": [1, 500],
        "validation_steps": [501, 620],
        "test_steps": [621, 743],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "validation_rows": int(selection["validation_rows"]),
        "validation_positives": int(selection["validation_positives"]),
        "test_rows": int(len(test_frame)),
        "test_positives": int(y_test.sum()),
        "estimators": {},
    }
    # Score both frozen estimators.
    for name, factory in (
        ("logistic", logistic_factory),
        ("xgboost", xgboost_factory),
    ):
        # Read the frozen dev entry.
        chosen = selection[name]
        # Refit the frozen configuration on the full training window.
        model = fit_final(factory, chosen["params"], x_train, y_train)
        # Save the final fitted estimator.
        joblib.dump(model, ARTIFACT_DIR / f"final_{name}.joblib")
        # Produce continuous test scores.
        test_scores = model.predict_proba(x_test)[:, 1]
        # Apply the frozen validation threshold.
        threshold = float(chosen["threshold"])
        # Compute the required test metrics.
        test_metrics = binary_metrics(y_test, test_scores, threshold)
        # Store the estimator result.
        payload["estimators"][name] = {
            "params": chosen["params"],
            "threshold": threshold,
            "threshold_rule": chosen["threshold_rule"],
            "validation_metrics": chosen["validation_metrics"],
            "test_metrics": test_metrics,
        }
        # Print the final metric block.
        print_metric_block("Model A", f"{name} test", test_metrics)
        # Print the frozen threshold and rule.
        print(f"[Model A/{name}] frozen threshold={threshold:.6f} rule={chosen['threshold_rule']}")
    # Save the final results.
    save_json(FINAL_RESULTS_PATH, payload)
    # Print the artifact location.
    print(f"[Model A] final results saved to {FINAL_RESULTS_PATH}")


# Parse arguments and dispatch the requested stage.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Train and evaluate Model A.")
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
