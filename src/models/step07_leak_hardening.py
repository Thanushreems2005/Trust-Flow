# Purpose: Run F6 leak hardening on validation data and time-slice only already-saved final test scores.
# Inputs: Frozen feature tables, raw entity columns, saved dev selections, saved final results, and saved final models.
# Outputs: models/hardening/results.json plus console tables for shuffle, drop-top, overlap, and time-slice checks.
# How to run: python -m src.models.step07_leak_hardening (after both Isolation Forest final runs).
# Used by: the F6 hardening stage; existing supervised final stages are never invoked or refitted.

# Record UTC timestamps in saved results.
from datetime import datetime, timezone

# Resolve artifact paths from this file location.
from pathlib import Path

# Persist only for loading already-saved final supervised estimators.
import joblib

# Use numpy for shuffles, means, standard deviations, and finite masks.
import numpy as np

# Use pandas for raw entity address and compact score frames.
import pandas as pd

# Use ROC-AUC for the label-shuffle checks.
from sklearn.metrics import roc_auc_score

# Import the frozen loaders and split helpers.
from src.models.step01_load_training_tables import (
    feature_matrix,
    load_model_a,
    load_model_b,
    split_model_a,
    split_model_b,
)

# Import the shared metric and JSON helpers.
from src.models.model_utils import (
    binary_metrics,
    load_json,
    out_of_fold_predictions,
    save_json,
    xgboost_factory,
)

# Import the shared Isolation Forest and audit helpers.
from src.models.isolation_forest_utils import (
    MODEL_A_TYPES,
    load_model_a_entities,
    load_model_b_entities,
    load_test_scores,
    save_test_scores,
    time_slice_metrics,
)

# Resolve the repository root as three levels above src/models/step07_leak_hardening.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep every hardening artifact under one gitignored directory.
ARTIFACT_DIR = REPO_ROOT / "models" / "hardening"

# Read the saved Model A dev selection.
MODEL_A_DEV_PATH = REPO_ROOT / "models" / "model_a" / "dev_selection.json"

# Read the saved Model A final results.
MODEL_A_FINAL_PATH = REPO_ROOT / "models" / "model_a" / "final_results.json"

# Read the saved Model A Isolation Forest final results.
MODEL_A_IF_FINAL_PATH = REPO_ROOT / "models" / "model_a" / "if_final_results.json"

# Read the saved Model B dev selection.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Read the saved Model B final results.
MODEL_B_FINAL_PATH = REPO_ROOT / "models" / "model_b" / "final_results.json"

# Read the saved Model B Isolation Forest final results.
MODEL_B_IF_FINAL_PATH = REPO_ROOT / "models" / "model_b" / "if_final_results.json"

# Use ten deterministic shuffle seeds as required.
SHUFFLE_SEEDS = tuple(range(10))

# Freeze the number of top gain features removed in the ablation.
TOP_GAIN_DROP_COUNT = 3

# Freeze the two Model A transaction-type features removed together.
MODEL_A_TYPE_PAIR = ("type_CASH_OUT", "type_TRANSFER")


# Return the top feature names from a saved importance list.
def top_feature_names(selection, count=TOP_GAIN_DROP_COUNT):
    # Read the saved top-gain list.
    importances = selection["top_gain_importances"]
    # Return the requested number of leading names.
    return [name for name, _ in importances[:count]]


# Compute the ROC-AUC from finite scores and unchanged labels.
def finite_roc_auc(labels, scores):
    # Keep rows that received a finite score.
    keep = np.isfinite(scores)
    # Read the matching unchanged labels.
    kept_labels = np.asarray(labels, dtype=int)[keep]
    # Return NaN when only one class remains.
    if len(kept_labels) == 0 or int(kept_labels.sum()) in (0, len(kept_labels)):
        # Signal an undefined ROC-AUC.
        return float("nan")
    # Return the ROC-AUC.
    return float(roc_auc_score(kept_labels, scores[keep]))


# Run the ten-seed label-shuffle check for Model A on the validation window.
def model_a_label_shuffle(selection, windows, kept_features):
    # Build the training matrix.
    x_train = feature_matrix(windows["train"], kept_features)
    # Read training labels.
    y_train = windows["train"]["label"].to_numpy(dtype=int)
    # Build the validation matrix.
    x_valid = feature_matrix(windows["validation"], kept_features)
    # Read validation labels.
    y_valid = windows["validation"]["label"].to_numpy(dtype=int)
    # Read the saved XGBoost settings.
    params = selection["xgboost"]["params"]
    # Prepare the per-seed scores.
    scores = []
    # Walk every required seed.
    for seed in SHUFFLE_SEEDS:
        # Seed the shuffle deterministically.
        rng = np.random.default_rng(seed)
        # Copy the training labels.
        shuffled = y_train.copy()
        # Shuffle the training labels.
        rng.shuffle(shuffled)
        # Build the XGBoost model with shuffled-label scale weights.
        model = xgboost_factory(params, shuffled)
        # Fit on the train features and shuffled labels.
        model.fit(x_train, shuffled)
        # Score the unchanged validation window.
        validation_scores = model.predict_proba(x_valid)[:, 1]
        # Record the ROC-AUC against unchanged validation labels.
        scores.append(float(roc_auc_score(y_valid, validation_scores)))
    # Return the per-seed scores and their summary.
    return {
        "seeds": list(SHUFFLE_SEEDS),
        "roc_auc": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=0)),
        "std_ddof": 0,
    }


# Run the ten-seed label-shuffle check for Model B on out-of-fold validation rows.
def model_b_label_shuffle(selection, windows, features):
    # Build the validation training matrix.
    x_train = feature_matrix(windows["validation"], features)
    # Read validation labels.
    y_train = windows["validation"]["label"].to_numpy(dtype=int)
    # Read the saved XGBoost settings.
    params = selection["xgboost"]["params"]
    # Prepare the per-seed scores.
    scores = []
    # Walk every required seed.
    for seed in SHUFFLE_SEEDS:
        # Seed the shuffle deterministically.
        rng = np.random.default_rng(seed)
        # Copy the training labels.
        shuffled = y_train.copy()
        # Shuffle the training labels.
        rng.shuffle(shuffled)
        # Produce time-ordered out-of-fold scores with the shuffled labels.
        oof_scores = out_of_fold_predictions(xgboost_factory, params, x_train, shuffled)
        # Record the ROC-AUC against unchanged validation labels.
        scores.append(finite_roc_auc(y_train, oof_scores))
    # Return the per-seed scores and their summary.
    return {
        "seeds": list(SHUFFLE_SEEDS),
        "roc_auc": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=0)),
        "std_ddof": 0,
    }


# Run the drop-top-feature validation ablation for Model A.
def model_a_drop_top(selection, windows, kept_features):
    # Read the baseline validation metrics.
    baseline = selection["xgboost"]["validation_metrics"]
    # Read the frozen threshold.
    threshold = float(selection["xgboost"]["threshold"])
    # Read the saved XGBoost settings.
    params = selection["xgboost"]["params"]
    # Read training labels.
    y_train = windows["train"]["label"].to_numpy(dtype=int)
    # Read validation labels.
    y_valid = windows["validation"]["label"].to_numpy(dtype=int)
    # Read the top features by gain.
    top_features = top_feature_names(selection)
    # Prepare the drop sets.
    drop_sets = [(name, [name]) for name in top_features]
    # Add the required transaction-type pair.
    drop_sets.append(("type_CASH_OUT+type_TRANSFER", list(MODEL_A_TYPE_PAIR)))
    # Prepare the rows.
    rows = []
    # Walk every drop set.
    for label, dropped in drop_sets:
        # Keep features outside the drop set.
        reduced = [name for name in kept_features if name not in set(dropped)]
        # Build the reduced training matrix.
        x_train_reduced = feature_matrix(windows["train"], reduced)
        # Build the reduced validation matrix.
        x_valid_reduced = feature_matrix(windows["validation"], reduced)
        # Build the reduced-feature model.
        model = xgboost_factory(params, y_train)
        # Fit on the training window.
        model.fit(x_train_reduced, y_train)
        # Score the validation window.
        scores = model.predict_proba(x_valid_reduced)[:, 1]
        # Compute validation metrics at the frozen threshold.
        metrics = binary_metrics(y_valid, scores, threshold)
        # Record the ablation row.
        rows.append(
            {
                "drop": label,
                "dropped_columns": dropped,
                "n_features": len(reduced),
                "validation_pr_auc": metrics["pr_auc"],
                "validation_roc_auc": metrics["roc_auc"],
                "delta_pr_auc": float(metrics["pr_auc"] - baseline["pr_auc"]),
                "delta_roc_auc": float(metrics["roc_auc"] - baseline["roc_auc"]),
            }
        )
    # Return the baseline and rows.
    return {"baseline": baseline, "rows": rows}


# Run the drop-top-feature validation ablation for Model B.
def model_b_drop_top(selection, windows, features):
    # Read the baseline validation metrics.
    baseline = selection["xgboost"]["validation_metrics"]
    # Read the frozen threshold.
    threshold = float(selection["xgboost"]["threshold"])
    # Read the saved XGBoost settings.
    params = selection["xgboost"]["params"]
    # Build the full validation training matrix.
    x_train = feature_matrix(windows["validation"], features)
    # Read validation labels.
    y_train = windows["validation"]["label"].to_numpy(dtype=int)
    # Read the top features by gain.
    top_features = top_feature_names(selection)
    # Prepare the drop sets.
    drop_sets = [(name, [name]) for name in top_features]
    # Prepare the rows.
    rows = []
    # Walk every drop set.
    for label, dropped in drop_sets:
        # Keep features outside the drop set.
        reduced = [name for name in features if name not in set(dropped)]
        # Build the reduced validation training matrix.
        x_train_reduced = feature_matrix(windows["validation"], reduced)
        # Produce time-ordered out-of-fold scores.
        oof_scores = out_of_fold_predictions(xgboost_factory, params, x_train_reduced, y_train)
        # Keep rows that received an out-of-fold score.
        keep = np.isfinite(oof_scores)
        # Read the scored validation labels.
        validation_labels = y_train[keep]
        # Read the scored validation scores.
        validation_scores = oof_scores[keep]
        # Compute validation metrics at the frozen threshold.
        metrics = binary_metrics(validation_labels, validation_scores, threshold)
        # Record the ablation row.
        rows.append(
            {
                "drop": label,
                "dropped_columns": dropped,
                "n_features": len(reduced),
                "validation_pr_auc": metrics["pr_auc"],
                "validation_roc_auc": metrics["roc_auc"],
                "delta_pr_auc": float(metrics["pr_auc"] - baseline["pr_auc"]),
                "delta_roc_auc": float(metrics["roc_auc"] - baseline["roc_auc"]),
            }
        )
    # Return the baseline and rows.
    return {"baseline": baseline, "rows": rows}


# Compute one share safely.
def share(numerator, denominator):
    # Return NaN for an empty denominator.
    if not denominator:
        # Signal an undefined share.
        return float("nan")
    # Return the ratio.
    return float(numerator / denominator)


# Run the Model A recipient-overlap audit.
def model_a_overlap_audit():
    # Load raw PaySim entity rows.
    frame = load_model_a_entities()
    # Keep only the two protocol transaction types.
    frame = frame.loc[frame["type"].isin(MODEL_A_TYPES)].copy()
    # Select the train window rows.
    train = frame.loc[frame["step"].between(1, 500)]
    # Select the validation window rows.
    validation = frame.loc[frame["step"].between(501, 620)]
    # Select the test window rows.
    test = frame.loc[frame["step"].between(621, 743)]
    # Build the train recipient set.
    train_recipients = set(train["nameDest"])
    # Build the train fraud recipient set.
    train_fraud_recipients = set(train.loc[train["isFraud"] == 1, "nameDest"])
    # Select validation fraud rows.
    validation_fraud = validation.loc[validation["isFraud"] == 1]
    # Select test fraud rows.
    test_fraud = test.loc[test["isFraud"] == 1]
    # Count validation fraud rows with a train fraud recipient.
    validation_fraud_overlap = int(validation_fraud["nameDest"].isin(train_fraud_recipients).sum())
    # Count all validation rows with any train recipient.
    validation_all_overlap = int(validation["nameDest"].isin(train_recipients).sum())
    # Count test fraud rows with a train fraud recipient.
    test_fraud_overlap = int(test_fraud["nameDest"].isin(train_fraud_recipients).sum())
    # Count all test rows with any train recipient.
    test_all_overlap = int(test["nameDest"].isin(train_recipients).sum())
    # Return the required audit shares.
    return {
        "train_fraud_recipients": int(len(train_fraud_recipients)),
        "train_recipients": int(len(train_recipients)),
        "validation_fraud_rows": int(len(validation_fraud)),
        "validation_fraud_recipient_in_train_fraud": share(validation_fraud_overlap, len(validation_fraud)),
        "validation_fraud_overlap_rows": validation_fraud_overlap,
        "validation_all_rows": int(len(validation)),
        "validation_recipient_in_train": share(validation_all_overlap, len(validation)),
        "validation_all_overlap_rows": validation_all_overlap,
        "test_fraud_rows": int(len(test_fraud)),
        "test_fraud_recipient_in_train_fraud": share(test_fraud_overlap, len(test_fraud)),
        "test_fraud_overlap_rows": test_fraud_overlap,
        "test_all_rows": int(len(test)),
        "test_recipient_in_train": share(test_all_overlap, len(test)),
        "test_all_overlap_rows": test_all_overlap,
    }


# Run the Model B sender-overlap audit.
def model_b_overlap_audit():
    # Load raw synthetic_ato entity rows.
    frame = load_model_b_entities()
    # Select validation ATO positives that define the 40% validation cohort.
    validation_positives = frame.loc[(frame["window"] == "validation") & (frame["isATO"] == 1)]
    # Build the validation ATO cohort sender set.
    validation_senders = set(validation_positives["nameOrig"])
    # Select test positives.
    test_positives = frame.loc[(frame["window"] == "test") & (frame["isATO"] == 1)]
    # Count test positives whose sender appeared in the validation ATO cohort.
    overlap = int(test_positives["nameOrig"].isin(validation_senders).sum())
    # Return the required audit share and counts.
    return {
        "validation_ato_positives": int(len(validation_positives)),
        "validation_cohort_senders": int(len(validation_senders)),
        "test_positives": int(len(test_positives)),
        "test_positive_sender_in_validation": share(overlap, len(test_positives)),
        "test_positive_overlap_rows": overlap,
    }


# Load a saved score file or materialise one from an already-saved final estimator without refitting.
def load_or_materialise_scores(model_name, estimator_name, final_payload):
    # Build the expected saved-score path.
    path = REPO_ROOT / "models" / model_name / f"final_{estimator_name}_test_scores.npz"
    # Reuse the saved score file when it exists.
    if path.exists():
        # Return the saved arrays.
        return load_test_scores(path)
    # Resolve the saved final estimator path.
    model_path = REPO_ROOT / "models" / model_name / f"final_{estimator_name}.joblib"
    # Require the saved final estimator.
    if not model_path.exists():
        # Stop rather than retrain.
        raise RuntimeError(f"missing saved final estimator: {model_path}")
    # Load the saved final estimator without refitting.
    model = joblib.load(model_path)
    # Load Model A through its frozen loader.
    if model_name == "model_a":
        # Load the Model A frame.
        frame, feature_names, _ = load_model_a()
        # Split the Model A windows.
        windows = split_model_a(frame)
        # Select the test frame.
        test_frame = windows["test"]
    # Load Model B through its frozen loader.
    else:
        # Load the Model B frame.
        frame, feature_names, _ = load_model_b()
        # Split the Model B windows.
        windows = split_model_b(frame)
        # Select the test frame.
        test_frame = windows["test"]
    # Read the frozen feature list from the final payload when present.
    features = (
        list(final_payload["features"])
        if "features" in final_payload
        else list(feature_names)
    )
    # Build the test matrix with frozen features only.
    x_test = feature_matrix(test_frame, features)
    # Score the test matrix with the saved final estimator.
    scores = model.predict_proba(x_test)[:, 1]
    # Save the materialised scores for later reuse.
    save_test_scores(path, test_frame, scores)
    # Return the saved score arrays.
    return load_test_scores(path)


# Build the model comparison rows from saved final results only.
def comparison_rows(model_a_final, model_b_final, model_a_if, model_b_if):
    # Prepare the rows.
    rows = []
    # Walk the required Model A order.
    for name, payload in (
        ("XGBoost", model_a_final["estimators"]["xgboost"]),
        ("Isolation Forest", model_a_if),
        ("logistic", model_a_final["estimators"]["logistic"]),
    ):
        # Read the test metrics.
        metrics = payload["test_metrics"]
        # Add the comparison row.
        rows.append(
            {
                "model": "Model A",
                "estimator": name,
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "recall_at_50_precision": metrics["recall_at_50_precision"],
                "recall_at_20_precision": metrics["recall_at_20_precision"],
                "labels_needed_in_training": "yes" if name != "Isolation Forest" else "no",
            }
        )
    # Walk the required Model B order.
    for name, payload in (
        ("Isolation Forest", model_b_if),
        ("logistic", model_b_final["estimators"]["logistic"]),
        ("XGBoost", model_b_final["estimators"]["xgboost"]),
    ):
        # Read the test metrics.
        metrics = payload["test_metrics"]
        # Add the comparison row.
        rows.append(
            {
                "model": "Model B",
                "estimator": name,
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "recall_at_50_precision": metrics["recall_at_50_precision"],
                "recall_at_20_precision": metrics["recall_at_20_precision"],
                "labels_needed_in_training": "yes" if name != "Isolation Forest" else "no",
            }
        )
    # Return the comparison rows.
    return rows


# Run every hardening check and save one JSON payload.
def main():
    # Require every prerequisite file before starting any work.
    for path in (
        MODEL_A_DEV_PATH,
        MODEL_A_FINAL_PATH,
        MODEL_A_IF_FINAL_PATH,
        MODEL_B_DEV_PATH,
        MODEL_B_FINAL_PATH,
        MODEL_B_IF_FINAL_PATH,
    ):
        # Stop on a missing prerequisite.
        if not path.exists():
            # Report the missing file.
            raise RuntimeError(f"missing hardening prerequisite: {path}")
    # Load every saved JSON payload.
    model_a_dev = load_json(MODEL_A_DEV_PATH)
    # Load the saved Model A final results.
    model_a_final = load_json(MODEL_A_FINAL_PATH)
    # Load the saved Model A IF results.
    model_a_if = load_json(MODEL_A_IF_FINAL_PATH)
    # Load the saved Model B dev selection.
    model_b_dev = load_json(MODEL_B_DEV_PATH)
    # Load the saved Model B final results.
    model_b_final = load_json(MODEL_B_FINAL_PATH)
    # Load the saved Model B IF results.
    model_b_if = load_json(MODEL_B_IF_FINAL_PATH)
    # Load Model A features and split windows.
    model_a_frame, _, _ = load_model_a()
    # Split the Model A windows.
    model_a_windows = split_model_a(model_a_frame)
    # Load Model B features and split windows.
    model_b_frame, model_b_features, _ = load_model_b()
    # Split the Model B windows.
    model_b_windows = split_model_b(model_b_frame)
    # Run the Model A shuffle check.
    shuffle_a = model_a_label_shuffle(model_a_dev, model_a_windows, model_a_final["features"])
    # Run the Model B shuffle check.
    shuffle_b = model_b_label_shuffle(model_b_dev, model_b_windows, model_b_features)
    # Print the Model A shuffle summary.
    print(
        f"[Hardening] Model A XGBoost label-shuffle validation ROC-AUC "
        f"mean={shuffle_a['mean']:.4f} std={shuffle_a['std']:.4f}"
    )
    # Print the Model B shuffle summary.
    print(
        f"[Hardening] Model B XGBoost label-shuffle validation ROC-AUC "
        f"mean={shuffle_b['mean']:.4f} std={shuffle_b['std']:.4f}"
    )
    # Run the Model A drop-top check.
    drop_a = model_a_drop_top(model_a_dev, model_a_windows, model_a_final["features"])
    # Run the Model B drop-top check.
    drop_b = model_b_drop_top(model_b_dev, model_b_windows, model_b_features)
    # Print the Model A drop table heading.
    print("[Hardening] Model A drop-top validation")
    # Print the column headings.
    print("[Hardening]   drop pr_auc roc_auc d_pr_auc d_roc_auc")
    # Print every Model A drop row.
    for row in drop_a["rows"]:
        # Print one row.
        print(
            f"[Hardening]   {row['drop']:<38} {row['validation_pr_auc']:.4f} "
            f"{row['validation_roc_auc']:.4f} {row['delta_pr_auc']:+.4f} {row['delta_roc_auc']:+.4f}"
        )
    # Print the Model B drop table heading.
    print("[Hardening] Model B drop-top validation")
    # Print the column headings.
    print("[Hardening]   drop pr_auc roc_auc d_pr_auc d_roc_auc")
    # Print every Model B drop row.
    for row in drop_b["rows"]:
        # Print one row.
        print(
            f"[Hardening]   {row['drop']:<38} {row['validation_pr_auc']:.4f} "
            f"{row['validation_roc_auc']:.4f} {row['delta_pr_auc']:+.4f} {row['delta_roc_auc']:+.4f}"
        )
    # Run the Model A overlap audit.
    overlap_a = model_a_overlap_audit()
    # Run the Model B overlap audit.
    overlap_b = model_b_overlap_audit()
    # Print the Model A overlap audit.
    print(
        f"[Hardening] Model A test fraud recipient in train fraud recipients="
        f"{overlap_a['test_fraud_recipient_in_train_fraud']:.6f}"
    )
    # Print the Model A all-row overlap.
    print(
        f"[Hardening] Model A test recipient in train recipients="
        f"{overlap_a['test_recipient_in_train']:.6f}"
    )
    # Print the Model A validation fraud overlap.
    print(
        f"[Hardening] Model A validation fraud recipient in train fraud recipients="
        f"{overlap_a['validation_fraud_recipient_in_train_fraud']:.6f}"
    )
    # Print the Model A validation all-row overlap.
    print(
        f"[Hardening] Model A validation recipient in train recipients="
        f"{overlap_a['validation_recipient_in_train']:.6f}"
    )
    # Print the Model B overlap audit.
    print(
        f"[Hardening] Model B test positive sender in validation cohort="
        f"{overlap_b['test_positive_sender_in_validation']:.6f}"
    )
    # Prepare the score sets for the time-slice check.
    score_sets = [
        ("model_a", "logistic", model_a_final),
        ("model_a", "xgboost", model_a_final),
        ("model_b", "logistic", model_b_final),
        ("model_b", "xgboost", model_b_final),
    ]
    # Prepare the time-slice rows.
    time_slices = {}
    # Walk the saved supervised score sets.
    for model_name, estimator_name, final_payload in score_sets:
        # Load or materialise the saved final test scores without refitting.
        saved = load_or_materialise_scores(model_name, estimator_name, final_payload)
        # Build a compact frame for the time-slice helper.
        frame = pd.DataFrame({"step": saved["step"], "label": saved["label"]})
        # Read the frozen threshold.
        threshold = float(final_payload["estimators"][estimator_name]["threshold"])
        # Compute the three slices.
        rows = time_slice_metrics(frame, saved["score"], threshold)
        # Store the slice rows.
        time_slices[f"{model_name}/{estimator_name}"] = rows
    # Walk the two saved Isolation Forest score sets.
    for model_name, payload in (("model_a", model_a_if), ("model_b", model_b_if)):
        # Load the saved IF scores.
        saved = load_test_scores(payload["test_scores_path"])
        # Build a compact frame for the time-slice helper.
        frame = pd.DataFrame({"step": saved["step"], "label": saved["label"]})
        # Read the frozen IF threshold.
        threshold = float(payload["threshold"])
        # Compute the three slices.
        rows = time_slice_metrics(frame, saved["score"], threshold)
        # Store the slice rows.
        time_slices[f"{model_name}/isolation_forest"] = rows
    # Print the time-slice table heading.
    print("[Hardening] three equal test time slices")
    # Print the column headings.
    print("[Hardening]   model estimator slice steps rows positives pr_auc roc_auc recall@threshold")
    # Print every model and slice.
    for key, rows in time_slices.items():
        # Split the key into model and estimator.
        model_name, estimator_name = key.split("/", 1)
        # Print every slice row.
        for row in rows:
            # Read the slice metrics.
            metrics = row["metrics"]
            # Print one slice line.
            print(
                f"[Hardening]   {model_name:<8} {estimator_name:<17} {row['slice']} "
                f"{row['step_min']}-{row['step_max']} {metrics['rows']:>6} "
                f"{metrics['positives']:>6} {metrics['pr_auc']:.4f} "
                f"{metrics['roc_auc']:.4f} {metrics['recall_at_threshold']:.4f}"
            )
    # Build the comparison table from saved final results only.
    comparison = comparison_rows(model_a_final, model_b_final, model_a_if, model_b_if)
    # Print the comparison table heading.
    print("[Hardening] model comparison from saved final test results")
    # Print the column headings.
    print("[Hardening]   model estimator pr_auc roc_auc recall@50pr recall@20pr labels")
    # Print every comparison row.
    for row in comparison:
        # Print one row.
        print(
            f"[Hardening]   {row['model']:<8} {row['estimator']:<17} "
            f"{row['pr_auc']:.4f} {row['roc_auc']:.4f} "
            f"{row['recall_at_50_precision']:.4f} {row['recall_at_20_precision']:.4f} "
            f"{row['labels_needed_in_training']}"
        )
    # Build the saved payload.
    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "label_shuffle": {
            "model_a_xgboost": shuffle_a,
            "model_b_xgboost": shuffle_b,
        },
        "drop_top": {
            "model_a_xgboost": drop_a,
            "model_b_xgboost": drop_b,
        },
        "entity_overlap": {
            "model_a": overlap_a,
            "model_b": overlap_b,
        },
        "time_slices": time_slices,
        "model_comparison": comparison,
    }
    # Save the hardening results.
    save_json(ARTIFACT_DIR / "results.json", results)
    # Print the artifact location.
    print(f"[Hardening] results saved to {ARTIFACT_DIR / 'results.json'}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Run every hardening check.
    main()
