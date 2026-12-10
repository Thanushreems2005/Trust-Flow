# Purpose: Train and evaluate Model B (synthetic_ato account takeover) with dev and final stages.
# Inputs: Frozen Model B features plus raw labels joined by event_sequence through step01.
# Outputs: Dev selection JSON, final results JSON, fitted artifacts, final-run log, and console tables.
# How to run: python -m src.models.step02_train_model_b --stage dev, then --stage final.
# Used by: the F4/F5 modelling pipeline; the test window is scored only in the final stage.

# Parse the stage and force flags.
import argparse

# Record UTC timestamps in saved results.
from datetime import datetime, timezone

# Resolve artifact paths from this file location.
from pathlib import Path

# Persist fitted estimators under the gitignored models/ directory.
import joblib

# Use numpy for score arrays and finite masks.
import numpy as np

# Use pandas frames returned by the loader.
import pandas as pd

# Import the frozen loader and split helpers.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_model_b,
    split_model_b,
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
    out_of_fold_predictions,
    print_metric_block,
    print_single_feature_scan,
    print_time_splits,
    print_top_importances,
    save_json,
    select_with_expanding_folds,
    single_feature_scan,
    top_gain_importances,
    xgboost_factory,
)

# Resolve the repository root as three levels above src/models/step02_train_model_b.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every Model B artifact under one gitignored directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "model_b"

# Save the frozen dev-stage selection here.
DEV_SELECTION_PATH = ARTIFACT_DIR / "dev_selection.json"

# Save the frozen final-stage results here.
FINAL_RESULTS_PATH = ARTIFACT_DIR / "final_results.json"

# Append every final run to this guard log.
FINAL_LOG_PATH = ARTIFACT_DIR / "final_runs.jsonl"

# Keep a small fixed logistic C grid.
LOGISTIC_CANDIDATES = [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]

# Keep a small fixed XGBoost grid; selection is by expanding-fold PR-AUC only.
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

# Map the seven test scenarios to their seed-2026 logistic reference ROC-AUC values.
SCENARIO_REFERENCE = {
    "ato_velocity_burst": 0.8728,
    "ato_amount_deviation": 0.8958,
    "ato_unfamiliar_recipient": 0.9679,
    "ato_transaction_type_deviation": 0.8563,
    "ato_off_hours": 0.7543,
    "ato_low_and_slow": 0.6287,
    "ato_mixed": 0.9321,
}


# Drop the unscored first block of expanding folds before choosing a threshold.
def scored_training_rows(y_train, oof_scores):
    # Keep rows that received an out-of-fold score.
    keep = np.isfinite(oof_scores)
    # Return the scored labels and scores.
    return y_train[keep], oof_scores[keep]


# Build the dev-stage selection from train/validation data only.
def run_dev():
    # Load features and labels.
    frame, feature_names, _ = load_model_b()
    # Split the training and test windows.
    windows = split_model_b(frame)
    # Name the training window explicitly.
    train_frame = windows["validation"]
    # Read the unchanged test frame only for the time-split printout.
    test_frame = windows["test"]
    # Build the ordered split view used by the sanity printout.
    ordered_windows = {
        "history": frame.loc[frame["window"] == "history"],
        "validation/train": train_frame,
        "test": test_frame,
    }
    # Print the required time-split ranges and positive counts.
    print_time_splits("Model B", ordered_windows)
    # Refuse forbidden inputs before any fitting.
    assert_no_forbidden_features(feature_names)
    # Build the training matrix from all 35 manifest features.
    x_train = feature_matrix(train_frame, feature_names)
    # Read the training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Print the feature count and training rows.
    print(f"[Model B] features={len(feature_names)} train_rows={len(train_frame):,}")
    # Select the logistic C by expanding-fold PR-AUC.
    best_logistic, logistic_cv = select_with_expanding_folds(
        logistic_factory,
        LOGISTIC_CANDIDATES,
        x_train,
        y_train,
    )
    # Select the XGBoost configuration by expanding-fold PR-AUC.
    best_xgb, xgb_cv = select_with_expanding_folds(
        xgboost_factory,
        XGBOOST_CANDIDATES,
        x_train,
        y_train,
    )
    # Print the selected configurations.
    print(f"[Model B] logistic selected: {best_logistic['params']} cv_pr_auc={best_logistic['mean_pr_auc']:.4f}")
    print(f"[Model B] xgboost selected: {best_xgb['params']} cv_pr_auc={best_xgb['mean_pr_auc']:.4f}")
    # Prepare the per-estimator selection payload.
    selections = {}
    # Prepare the per-estimator fitted dev models.
    fitted_models = {}
    # Evaluate both estimators with the same protocol.
    for name, factory, best in (
        ("logistic", logistic_factory, best_logistic),
        ("xgboost", xgboost_factory, best_xgb),
    ):
        # Produce time-ordered out-of-fold validation scores inside the training window.
        oof_scores = out_of_fold_predictions(factory, best["params"], x_train, y_train)
        # Drop the unscored initial block before threshold selection.
        validation_labels, validation_scores = scored_training_rows(y_train, oof_scores)
        # Choose the threshold on validation scores only.
        threshold, threshold_rule = choose_threshold(validation_labels, validation_scores)
        # Compute the required validation metrics.
        validation_metrics = binary_metrics(validation_labels, validation_scores, threshold)
        # Fit the dev model on the full training window.
        model = fit_final(factory, best["params"], x_train, y_train)
        # Keep the fitted dev model for artifact saving.
        fitted_models[name] = model
        # Save the frozen selection and validation evidence.
        selections[name] = {
            "params": best["params"],
            "cv_mean_pr_auc": best["mean_pr_auc"],
            "cv_results": next(item for item in (logistic_cv if name == "logistic" else xgb_cv) if item["params"] == best["params"]),
            "threshold": float(threshold),
            "threshold_rule": threshold_rule,
            "validation_metrics": validation_metrics,
            "validation_rows_scored": int(len(validation_labels)),
        }
        # Print the validation metric block.
        print_metric_block("Model B", f"{name} OOF", validation_metrics)
        # Print the threshold rule.
        print(f"[Model B/{name}] threshold_rule={threshold_rule}")
    # Save dev estimators for inspection.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    # Persist the logistic dev model.
    joblib.dump(fitted_models["logistic"], ARTIFACT_DIR / "dev_logistic.joblib")
    # Persist the XGBoost dev model.
    joblib.dump(fitted_models["xgboost"], ARTIFACT_DIR / "dev_xgboost.joblib")
    # Compute the required XGBoost label-shuffle check on out-of-fold scores.
    shuffle_auc = label_shuffle_roc_auc(
        xgboost_factory,
        best_xgb["params"],
        x_train,
        y_train,
    )
    # Print the shuffle result.
    print(f"[Model B] label-shuffle XGBoost OOF ROC-AUC={shuffle_auc:.4f}")
    # Read the XGBoost top gain importances.
    importances = top_gain_importances(fitted_models["xgboost"], feature_names)
    # Print the top importances.
    print_top_importances("Model B", importances)
    # Run the single-feature training scan.
    scan_rows = single_feature_scan(x_train, y_train, feature_names)
    # Print and flag the scan.
    flags = print_single_feature_scan("Model B", scan_rows)
    # Build the saved dev payload.
    payload = {
        "model": "model_b",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "features": feature_names,
        "train_window": "validation",
        "train_steps": [721, 1056],
        "test_steps": [1057, 1560],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "test_rows": int(len(test_frame)),
        "test_positives": int(test_frame["label"].sum()),
        "history_rows": int(len(ordered_windows["history"])),
        "history_positives": int(ordered_windows["history"]["label"].sum()),
        "logistic": selections["logistic"],
        "xgboost": selections["xgboost"],
        "logistic_cv_results": logistic_cv,
        "xgboost_cv_results": xgb_cv,
        "label_shuffle_xgboost_roc_auc": float(shuffle_auc),
        "top_gain_importances": [[name, float(value)] for name, value in importances],
        "single_feature_scan": [[name, float(value)] for name, value in scan_rows],
        "single_feature_flags": [[name, float(value)] for name, value in flags],
    }
    # Save the dev selection.
    save_json(DEV_SELECTION_PATH, payload)
    # Print the artifact location.
    print(f"[Model B] dev selection saved to {DEV_SELECTION_PATH}")


# Score the test window once with the frozen dev selection.
def run_final(force):
    # Require the dev selection before touching the test window.
    if not DEV_SELECTION_PATH.exists():
        # Explain how to produce the frozen selection.
        raise RuntimeError("Model B final requires a dev run first: --stage dev")
    # Read the frozen dev selection.
    selection = load_json(DEV_SELECTION_PATH)
    # Load features and labels.
    frame, feature_names, _ = load_model_b()
    # Refuse a feature set that changed after dev selection.
    if list(selection["features"]) != list(feature_names):
        # Stop rather than score with a different feature contract.
        raise RuntimeError("Model B feature list changed since the dev run")
    # Split the training and test windows.
    windows = split_model_b(frame)
    # Name the frozen training window.
    train_frame = windows["validation"]
    # Name the frozen test window.
    test_frame = windows["test"]
    # Build the training matrix.
    x_train = feature_matrix(train_frame, feature_names)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the test matrix.
    x_test = feature_matrix(test_frame, feature_names)
    # Read test labels positionally.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Log and guard the final run before scoring the test window.
    final_run_guard(
        FINAL_LOG_PATH,
        force,
        {
            "model": "model_b",
            "stage": "final",
            "train_steps": [721, 1056],
            "test_steps": [1057, 1560],
            "features": feature_names,
        },
    )
    # Prepare the final results payload.
    payload = {
        "model": "model_b",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dev_selection_path": str(DEV_SELECTION_PATH),
        "train_steps": [721, 1056],
        "test_steps": [1057, 1560],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "test_rows": int(len(test_frame)),
        "test_positives": int(y_test.sum()),
        "history_rows": int(selection["history_rows"]),
        "history_positives": int(selection["history_positives"]),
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
        print_metric_block("Model B", f"{name} test", test_metrics)
        # Print the frozen threshold and rule.
        print(f"[Model B/{name}] frozen threshold={threshold:.6f} rule={chosen['threshold_rule']}")
    # Compute the per-scenario test table for both estimators.
    scenario_tables = {}
    # Walk the frozen estimators again using the saved test scores.
    for name, factory in (
        ("logistic", logistic_factory),
        ("xgboost", xgboost_factory),
    ):
        # Refit deterministically to reproduce the same estimator.
        model = fit_final(factory, selection[name]["params"], x_train, y_train)
        # Read the frozen threshold.
        threshold = float(selection[name]["threshold"])
        # Produce test scores.
        test_scores = model.predict_proba(x_test)[:, 1]
        # Build the scenario rows.
        rows = []
        # Walk every required scenario.
        for scenario, reference_auc in SCENARIO_REFERENCE.items():
            # Select scenario positives.
            positive_mask = ((test_frame["label"] == 1) & (test_frame["ato_scenario"] == scenario)).to_numpy()
            # Select every test negative.
            negative_mask = (test_frame["label"] == 0).to_numpy()
            # Count scenario positives.
            positive_count = int(positive_mask.sum())
            # Compute the scenario AUC against all negatives when possible.
            if positive_count == 0:
                # Return NaN for a missing scenario.
                auc = float("nan")
            else:
                # Combine labels for the scenario positives and all negatives.
                combined_labels = np.concatenate([np.ones(positive_count, dtype=int), np.zeros(int(negative_mask.sum()), dtype=int)])
                # Combine the matching scores.
                combined_scores = np.concatenate([test_scores[positive_mask], test_scores[negative_mask]])
                # Compute the scene ROC-AUC.
                auc = float(binary_metrics(combined_labels, combined_scores, threshold)["roc_auc"])
            # Compute the scenario recall at the frozen threshold.
            recall = (
                float((test_scores[positive_mask] >= threshold).mean())
                if positive_count
                else float("nan")
            )
            # Record the scenario row.
            rows.append(
                {
                    "scenario": scenario,
                    "positives": positive_count,
                    "roc_auc": auc,
                    "recall_at_threshold": recall,
                    "reference_logistic_roc_auc": reference_auc,
                    "logistic_minus_reference": (
                        float(auc - reference_auc)
                        if name == "logistic" and np.isfinite(auc)
                        else None
                    ),
                }
            )
        # Store the scenario table.
        scenario_tables[name] = rows
    # Save the scenario tables.
    payload["per_scenario"] = scenario_tables
    # Compute lookalike false-positive rates.
    lookalike_mask = (
        (test_frame["label"] == 0)
        & test_frame["ato_scenario"].fillna("").str.startswith("legitimate_")
    ).to_numpy()
    # Count lookalike negatives.
    lookalike_count = int(lookalike_mask.sum())
    # Prepare the lookalike payload.
    lookalike_payload = {"rows": lookalike_count, "estimators": {}}
    # Compute FPR for each estimator.
    for name, factory in (
        ("logistic", logistic_factory),
        ("xgboost", xgboost_factory),
    ):
        # Reproduce the fitted estimator.
        model = fit_final(factory, selection[name]["params"], x_train, y_train)
        # Produce test scores.
        test_scores = model.predict_proba(x_test)[:, 1]
        # Read the frozen threshold.
        threshold = float(selection[name]["threshold"])
        # Compute the lookalike false-positive rate.
        fpr = float((test_scores[lookalike_mask] >= threshold).mean()) if lookalike_count else float("nan")
        # Store the FPR and the flagged count.
        lookalike_payload["estimators"][name] = {
            "threshold": threshold,
            "fpr": fpr,
            "flagged": int((test_scores[lookalike_mask] >= threshold).sum()),
            "rows": lookalike_count,
        }
        # Print the FPR.
        print(f"[Model B/{name}] lookalike FPR={fpr:.4f} flagged={lookalike_payload['estimators'][name]['flagged']:,}/{lookalike_count:,}")
    # Save the lookalike payload.
    payload["lookalike_fpr"] = lookalike_payload
    # Print the per-scenario table.
    print("[Model B] per-scenario test results")
    # Print one row per estimator and scenario.
    for name in ("logistic", "xgboost"):
        # Print the estimator heading.
        print(f"[Model B/{name}] scenario positives roc_auc recall@threshold ref_logistic")
        # Print every scenario row.
        for row in scenario_tables[name]:
            # Format undefined values.
            auc_text = f"{row['roc_auc']:.4f}" if np.isfinite(row["roc_auc"]) else "NaN"
            # Format the recall.
            recall_text = (
                f"{row['recall_at_threshold']:.4f}"
                if np.isfinite(row["recall_at_threshold"])
                else "NaN"
            )
            # Print the table line.
            print(
                f"[Model B/{name}] {row['scenario']:<32} {row['positives']:>4} "
                f"{auc_text:>8} {recall_text:>8} {row['reference_logistic_roc_auc']:.4f}"
            )
    # Save the final results.
    save_json(FINAL_RESULTS_PATH, payload)
    # Print the artifact location.
    print(f"[Model B] final results saved to {FINAL_RESULTS_PATH}")


# Parse arguments and dispatch the requested stage.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Train and evaluate Model B.")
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
