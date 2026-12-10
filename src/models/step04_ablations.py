# Purpose: Run feature-layer ablations and the labelled Model A balance-only diagnostic.
# Inputs: Frozen feature tables, raw PaySim balances for the ablation only, and dev/final selection JSON.
# Outputs: models/ablations/results.json plus console tables with PR-AUC, ROC-AUC, recall, and gaps.
# How to run: python -m src.models.step04_ablations (after both final runs have completed).
# Used by: the F4/F5 modelling pipeline; balance columns appear only inside the labelled ablation.

# Record UTC timestamps in saved results.
from datetime import datetime, timezone

# Resolve artifact paths from this file location.
from pathlib import Path

# Use numpy for finite masks and NaN formatting.
import numpy as np

# Import the frozen loaders and feature helpers.
from src.models.step01_load_training_tables import (
    MODEL_A_BALANCE_COLUMNS,
    assert_no_forbidden_features,
    feature_matrix,
    load_model_a,
    load_model_a_balance_columns,
    load_model_b,
    select_model_a_features,
    split_model_a,
    split_model_b,
)

# Import the shared protocol helpers.
from src.models.model_utils import (
    binary_metrics,
    choose_threshold,
    fit_final,
    load_json,
    logistic_factory,
    out_of_fold_predictions,
    save_json,
    xgboost_factory,
)

# Resolve the repository root as three levels above src/models/step04_ablations.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every ablation artifact under one gitignored directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "ablations"

# Read the frozen Model A final results for parent-model gaps.
MODEL_A_FINAL_PATH = REPO_ROOT / "models" / "model_a" / "final_results.json"

# Read the frozen Model B final results for parent-model gaps.
MODEL_B_FINAL_PATH = REPO_ROOT / "models" / "model_b" / "final_results.json"

# Read the frozen Model A dev selection for estimator settings.
MODEL_A_DEV_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Read the frozen Model B dev selection for estimator settings.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Define the cumulative Model B layer sets in protocol order.
MODEL_B_LAYER_SETS = [
    ("M1", ["m1_transaction"]),
    ("M1+M2", ["m1_transaction", "m2_velocity"]),
    ("M1+M2+M3", ["m1_transaction", "m2_velocity", "m3_behaviour"]),
    ("M1+M2+M3+M4", ["m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"]),
]

# Define the Model A layer sets in protocol order.
MODEL_A_LAYER_SETS = [
    ("M1", ["m1_transaction"]),
    ("M1+M4", ["m1_transaction", "m4_graph"]),
]

# Require the ablation warning text wherever balances appear.
BALANCE_WARNING = "ablation, not a deployable model, balance columns are forbidden inputs"


# Return manifest features for a layer set in manifest order.
def layer_features(manifest, layers):
    # Select the requested layers while preserving manifest row order.
    selected = manifest.loc[manifest["layer"].isin(layers), "column"].tolist()
    # Refuse an empty selection.
    if not selected:
        # Report the empty layer set.
        raise RuntimeError(f"layer set {layers} has no manifest features")
    # Return the feature list.
    return selected


# Evaluate one Model B layer set with the frozen estimator settings and an OOF threshold.
def evaluate_model_b(features, factory, params, train_frame, test_frame):
    # Refuse forbidden inputs for every non-balance ablation.
    assert_no_forbidden_features(features)
    # Build the training matrix.
    x_train = feature_matrix(train_frame, features)
    # Read the training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the test matrix.
    x_test = feature_matrix(test_frame, features)
    # Read the test labels positionally.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Produce time-ordered out-of-fold validation scores.
    oof_scores = out_of_fold_predictions(factory, params, x_train, y_train)
    # Keep only rows that received an out-of-fold score.
    keep = np.isfinite(oof_scores)
    # Read the scored validation labels.
    validation_labels = y_train[keep]
    # Read the scored validation scores.
    validation_scores = oof_scores[keep]
    # Choose the threshold on the scored validation rows.
    threshold, threshold_rule = choose_threshold(validation_labels, validation_scores)
    # Compute validation metrics.
    validation_metrics = binary_metrics(validation_labels, validation_scores, threshold)
    # Fit the frozen estimator on the full training window.
    model = fit_final(factory, params, x_train, y_train)
    # Score the test window.
    test_scores = model.predict_proba(x_test)[:, 1]
    # Compute test metrics with the validation threshold.
    test_metrics = binary_metrics(y_test, test_scores, threshold)
    # Return the layer result.
    return {
        "features": features,
        "n_features": len(features),
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }


# Evaluate one Model A layer or balance set with the frozen estimator settings and a validation threshold.
def evaluate_model_a(features, factory, params, train_frame, validation_frame, test_frame, allow_forbidden=False):
    # Refuse forbidden inputs unless the caller is the labelled balance ablation.
    if not allow_forbidden:
        # Enforce the deployable-input contract.
        assert_no_forbidden_features(features)
    # Build the training matrix.
    x_train = feature_matrix(train_frame, features, allow_forbidden=allow_forbidden)
    # Read the training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the validation matrix.
    x_valid = feature_matrix(validation_frame, features, allow_forbidden=allow_forbidden)
    # Read the validation labels positionally.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Build the test matrix.
    x_test = feature_matrix(test_frame, features, allow_forbidden=allow_forbidden)
    # Read the test labels positionally.
    y_test = test_frame["label"].to_numpy(dtype=int)
    # Fit the frozen estimator on the training window.
    model = fit_final(factory, params, x_train, y_train)
    # Score the validation window.
    validation_scores = model.predict_proba(x_valid)[:, 1]
    # Choose the threshold on validation scores only.
    threshold, threshold_rule = choose_threshold(y_valid, validation_scores)
    # Compute validation metrics.
    validation_metrics = binary_metrics(y_valid, validation_scores, threshold)
    # Score the test window.
    test_scores = model.predict_proba(x_test)[:, 1]
    # Compute test metrics with the validation threshold.
    test_metrics = binary_metrics(y_test, test_scores, threshold)
    # Return the ablation result.
    return {
        "features": features,
        "n_features": len(features),
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }


# Compute metric deltas against a parent result.
def test_delta(metrics, parent_metrics):
    # Return finite metric differences.
    return {
        "pr_auc": float(metrics["pr_auc"] - parent_metrics["pr_auc"]),
        "roc_auc": float(metrics["roc_auc"] - parent_metrics["roc_auc"]),
    }


# Print one ablation table.
def print_ablation_rows(title, rows, parent_metrics):
    # Print the heading.
    print(f"[Ablation] {title}")
    # Print the column headings.
    print("[Ablation]   set estimator features pr_auc roc_auc recall@50pr d_pr_auc d_roc_auc")
    # Print every row.
    for row in rows:
        # Read the test metrics.
        metrics = row["test_metrics"]
        # Compute deltas.
        delta = test_delta(metrics, parent_metrics[row["estimator"]])
        # Format PR-AUC.
        pr_text = f"{metrics['pr_auc']:.4f}" if np.isfinite(metrics["pr_auc"]) else "NaN"
        # Format ROC-AUC.
        roc_text = f"{metrics['roc_auc']:.4f}" if np.isfinite(metrics["roc_auc"]) else "NaN"
        # Format recall at fifty percent precision.
        recall_text = (
            f"{metrics['recall_at_50_precision']:.4f}"
            if np.isfinite(metrics["recall_at_50_precision"])
            else "NaN"
        )
        # Print the row.
        print(
            f"[Ablation]   {row['set']:<10} {row['estimator']:<8} "
            f"{row['n_features']:>3} {pr_text:>7} {roc_text:>7} "
            f"{recall_text:>11} {delta['pr_auc']:>+9.4f} {delta['roc_auc']:>+9.4f}"
        )


# Run every Model B layer ablation.
def run_model_b_ablations(results):
    # Load the frozen final and dev selection.
    final_results = load_json(MODEL_B_FINAL_PATH)
    # Load the dev selection for frozen estimator settings.
    dev_selection = load_json(MODEL_B_DEV_PATH)
    # Load Model B features and labels.
    frame, _, manifest = load_model_b()
    # Split the training and test windows.
    windows = split_model_b(frame)
    # Name the training window.
    train_frame = windows["validation"]
    # Name the test window.
    test_frame = windows["test"]
    # Extract the parent test metrics for both estimators.
    parent_metrics = {
        name: final_results["estimators"][name]["test_metrics"]
        for name in ("logistic", "xgboost")
    }
    # Prepare the saved layer results.
    layer_results = {}
    # Prepare the printed rows.
    rows = []
    # Walk the cumulative layer sets.
    for set_name, layers in MODEL_B_LAYER_SETS:
        # Read the features declared for this layer set.
        features = layer_features(manifest, layers)
        # Prepare the per-estimator result for this set.
        estimator_results = {}
        # Evaluate both frozen estimators.
        for estimator_name, factory in (("logistic", logistic_factory), ("xgboost", xgboost_factory)):
            # Read the frozen dev settings.
            params = dev_selection[estimator_name]["params"]
            # Evaluate the layer set.
            result = evaluate_model_b(features, factory, params, train_frame, test_frame)
            # Store the estimator result.
            estimator_results[estimator_name] = result
            # Add a printable row.
            rows.append(
                {
                    "set": set_name,
                    "estimator": estimator_name,
                    "n_features": result["n_features"],
                    "test_metrics": result["test_metrics"],
                }
            )
        # Store the layer result.
        layer_results[set_name] = estimator_results
    # Print the table.
    print_ablation_rows("Model B feature layers", rows, parent_metrics)
    # Store the ablation block.
    results["model_b"] = {
        "parent_test_metrics": parent_metrics,
        "layers": layer_results,
    }


# Run every Model A layer ablation and the labelled balance-only diagnostic.
def run_model_a_ablations(results):
    # Load the frozen final and dev selection.
    final_results = load_json(MODEL_A_FINAL_PATH)
    # Load the dev selection for frozen estimator settings.
    dev_selection = load_json(MODEL_A_DEV_PATH)
    # Load Model A features and labels.
    frame, _, manifest = load_model_a()
    # Split the frozen protocol windows.
    windows = split_model_a(frame)
    # Name the windows.
    train_frame = windows["train"]
    validation_frame = windows["validation"]
    test_frame = windows["test"]
    # Extract the parent test metrics for both estimators.
    parent_metrics = {
        name: final_results["estimators"][name]["test_metrics"]
        for name in ("logistic", "xgboost")
    }
    # Prepare the saved layer results.
    layer_results = {}
    # Prepare the printed rows.
    rows = []
    # Walk the layer sets.
    for set_name, layers in MODEL_A_LAYER_SETS:
        # Read the features declared for this layer set.
        candidate_features = layer_features(manifest, layers)
        # Apply the same TRAIN drop rule inside the layer subset.
        kept_features, dropped = select_model_a_features(train_frame, candidate_features)
        # Prepare the per-estimator result for this set.
        estimator_results = {}
        # Evaluate both frozen estimators.
        for estimator_name, factory in (("logistic", logistic_factory), ("xgboost", xgboost_factory)):
            # Read the frozen dev settings.
            params = dev_selection[estimator_name]["params"]
            # Evaluate the layer set.
            result = evaluate_model_a(
                kept_features,
                factory,
                params,
                train_frame,
                validation_frame,
                test_frame,
            )
            # Store the dropped details with the result.
            result["dropped_columns"] = dropped
            # Store the estimator result.
            estimator_results[estimator_name] = result
            # Add a printable row.
            rows.append(
                {
                    "set": set_name,
                    "estimator": estimator_name,
                    "n_features": result["n_features"],
                    "test_metrics": result["test_metrics"],
                }
            )
        # Store the layer result.
        layer_results[set_name] = estimator_results
    # Print the layer table.
    print_ablation_rows("Model A feature layers", rows, parent_metrics)
    # Print the balance-ablation warning prominently.
    print(f"[Ablation] {BALANCE_WARNING}")
    # Load the raw balance columns by raw row index.
    balances = load_model_a_balance_columns()
    # Attach balances to train only for the labelled ablation.
    train_balance = train_frame.merge(balances, on="event_sequence", how="left", validate="one_to_one")
    # Attach balances to validation only for the labelled ablation.
    validation_balance = validation_frame.merge(balances, on="event_sequence", how="left", validate="one_to_one")
    # Attach balances to test only for the labelled ablation.
    test_balance = test_frame.merge(balances, on="event_sequence", how="left", validate="one_to_one")
    # Start from the frozen no-balance feature list.
    augmented_features = list(final_results["features"]) + list(MODEL_A_BALANCE_COLUMNS)
    # Apply the same TRAIN drop rule to the augmented set.
    kept_balance_features, dropped_balance = select_model_a_features(train_balance, augmented_features)
    # Prepare the balance result block.
    balance_results = {"warning": BALANCE_WARNING, "dropped_columns": dropped_balance, "estimators": {}}
    # Prepare the balance rows.
    balance_rows = []
    # Evaluate both frozen estimators with balances.
    for estimator_name, factory in (("logistic", logistic_factory), ("xgboost", xgboost_factory)):
        # Read the frozen dev settings.
        params = dev_selection[estimator_name]["params"]
        # Evaluate the labelled balance ablation.
        result = evaluate_model_a(
            kept_balance_features,
            factory,
            params,
            train_balance,
            validation_balance,
            test_balance,
            allow_forbidden=True,
        )
        # Add the gap versus the no-balance parent.
        result["gap_vs_no_balance"] = test_delta(result["test_metrics"], parent_metrics[estimator_name])
        # Store the estimator result.
        balance_results["estimators"][estimator_name] = result
        # Add a printable row.
        balance_rows.append(
            {
                "set": "M1-M4+bal",
                "estimator": estimator_name,
                "n_features": result["n_features"],
                "test_metrics": result["test_metrics"],
            }
        )
        # Print the explicit gap for this estimator.
        gap = result["gap_vs_no_balance"]
        print(
            f"[Ablation] balance/{estimator_name} {BALANCE_WARNING}: "
            f"test_pr_auc={result['test_metrics']['pr_auc']:.4f} "
            f"test_roc_auc={result['test_metrics']['roc_auc']:.4f} "
            f"gap_pr_auc={gap['pr_auc']:+.4f} gap_roc_auc={gap['roc_auc']:+.4f}"
        )
    # Print the balance table.
    print_ablation_rows("Model A balance-only diagnostic (not deployable)", balance_rows, parent_metrics)
    # Store both layer and balance results.
    results["model_a"] = {
        "parent_test_metrics": parent_metrics,
        "layers": layer_results,
        "balance_ablation": balance_results,
    }


# Run all ablations and save one JSON payload.
def main():
    # Refuse to run before both final runs exist.
    for path in (MODEL_A_FINAL_PATH, MODEL_B_FINAL_PATH, MODEL_A_DEV_PATH, MODEL_B_DEV_PATH):
        # Stop on a missing prerequisite.
        if not path.exists():
            # Report the missing file.
            raise RuntimeError(f"missing prerequisite for ablations: {path}")
    # Prepare the saved payload.
    results = {"generated_utc": datetime.now(timezone.utc).isoformat()}
    # Run Model B ablations.
    run_model_b_ablations(results)
    # Run Model A ablations.
    run_model_a_ablations(results)
    # Save the results.
    save_json(ARTIFACT_DIR / "results.json", results)
    # Print the artifact location.
    print(f"[Ablation] results saved to {ARTIFACT_DIR / 'results.json'}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Run every ablation.
    main()
