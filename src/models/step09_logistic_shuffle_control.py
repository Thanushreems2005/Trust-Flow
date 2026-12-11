# Purpose: Run the ten-seed logistic label-shuffle control for Model A and Model B.
# Inputs: Frozen feature tables, saved final selections, and unchanged labels; no final estimator is loaded or refit.
# Outputs: models/hardening/logistic_shuffle.json plus a printed mean/std comparison with XGBoost.
# How to run: python -m src.models.step09_logistic_shuffle_control
# Used by: F7; this is a negative control, not a final-model run.
from datetime import datetime, timezone  # Record a UTC timestamp in the saved payload.
from pathlib import Path  # Resolve repository and artifact paths.
import numpy as np  # Use deterministic shuffles and summary statistics.
from sklearn.metrics import roc_auc_score  # Score the Model A holdout control.
from src.models.f7_utils import finite_roc_auc  # Score finite Model B out-of-fold controls.
from src.models.model_utils import load_json, logistic_factory, out_of_fold_predictions, save_json  # Reuse the frozen logistic pipeline and JSON helpers.
from src.models.step01_load_training_tables import feature_matrix, load_model_a, load_model_b, split_model_a, split_model_b  # Reuse the frozen loaders and splits.
REPO_ROOT = Path(__file__).resolve().parents[2]  # Resolve the repository root.
ARTIFACT_DIR = REPO_ROOT / "models" / "hardening"  # Keep F7 artifacts under the hardening directory.
OUTPUT_PATH = ARTIFACT_DIR / "logistic_shuffle.json"  # Save the logistic shuffle payload here.
MODEL_A_FINAL_PATH = REPO_ROOT / "models" / "model_a" / "final_results.json"  # Read the frozen Model A selection.
MODEL_B_FINAL_PATH = REPO_ROOT / "models" / "model_b" / "final_results.json"  # Read the frozen Model B selection.
SHUFFLE_SEEDS = tuple(range(10))  # Use the required seeds 0 through 9.
XGBOOST_SHUFFLE_REFERENCE = {"model_a": {"mean": 0.4388, "std": 0.0527}, "model_b": {"mean": 0.3652, "std": 0.0314}}  # Keep the required XGBoost comparison values.
def summarize(values):  # Summarise one model's per-seed validation ROC-AUC.
    return {  # Return the per-seed values and required summaries.
        "seeds": list(SHUFFLE_SEEDS),  # Store the seed order.
        "roc_auc": [float(value) for value in values],  # Store every per-seed ROC-AUC.
        "mean": float(np.mean(values)),  # Store the mean ROC-AUC.
        "std": float(np.std(values, ddof=0)),  # Store the population standard deviation.
        "std_ddof": 0,  # State the population-standard-deviation convention.
    }  # Finish the summary dictionary.
def model_a_shuffle(final_payload, windows):  # Run the Model A train-fit validation-score control.
    features = list(final_payload["features"])  # Read the exact final Model A feature list.
    params = dict(final_payload["estimators"]["logistic"]["params"])  # Read the selected logistic C.
    x_train = feature_matrix(windows["train"], features)  # Build the training matrix.
    y_train = windows["train"]["label"].to_numpy(dtype=int)  # Read training labels.
    x_valid = feature_matrix(windows["validation"], features)  # Build the validation matrix.
    y_valid = windows["validation"]["label"].to_numpy(dtype=int)  # Read unchanged validation labels.
    values = []  # Collect per-seed validation ROC-AUC.
    for seed in SHUFFLE_SEEDS:  # Walk every required seed.
        rng = np.random.default_rng(seed)  # Seed the label shuffle deterministically.
        shuffled = y_train.copy()  # Copy the training labels.
        rng.shuffle(shuffled)  # Shuffle training labels only.
        model = logistic_factory(params, shuffled)  # Build the frozen logistic pipeline.
        model.fit(x_train, shuffled)  # Fit on shuffled training labels.
        validation_scores = model.predict_proba(x_valid)[:, 1]  # Score the unchanged validation window.
        values.append(float(roc_auc_score(y_valid, validation_scores)))  # Record ROC-AUC against unchanged labels.
    return summarize(values)  # Return the summary.
def model_b_shuffle(final_payload, windows, features):  # Run the Model B out-of-fold validation-score control.
    params = dict(final_payload["estimators"]["logistic"]["params"])  # Read the selected logistic C.
    x_train = feature_matrix(windows["validation"], features)  # Build the validation training matrix.
    y_train = windows["validation"]["label"].to_numpy(dtype=int)  # Read validation training labels.
    values = []  # Collect per-seed out-of-fold ROC-AUC.
    for seed in SHUFFLE_SEEDS:  # Walk every required seed.
        rng = np.random.default_rng(seed)  # Seed the label shuffle deterministically.
        shuffled = y_train.copy()  # Copy the training labels.
        rng.shuffle(shuffled)  # Shuffle training labels only.
        oof_scores = out_of_fold_predictions(logistic_factory, params, x_train, shuffled)  # Use the same expanding folds as the XGBoost shuffle.
        values.append(finite_roc_auc(y_train, oof_scores))  # Record ROC-AUC against unchanged labels.
    return summarize(values)  # Return the summary.
def main():  # Run both logistic shuffle controls.
    model_a_final = load_json(MODEL_A_FINAL_PATH)  # Load the frozen Model A selection.
    model_b_final = load_json(MODEL_B_FINAL_PATH)  # Load the frozen Model B selection.
    model_a_frame, _, _ = load_model_a()  # Load Model A through the frozen loader.
    model_a_windows = split_model_a(model_a_frame)  # Split the Model A windows.
    model_b_frame, model_b_features, _ = load_model_b()  # Load Model B through the frozen loader.
    model_b_windows = split_model_b(model_b_frame)  # Split the Model B windows.
    model_a = model_a_shuffle(model_a_final, model_a_windows)  # Run the Model A control.
    model_b = model_b_shuffle(model_b_final, model_b_windows, model_b_features)  # Run the Model B control.
    payload = {  # Build the saved payload.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the generation time.
        "seeds": list(SHUFFLE_SEEDS),  # Record the seed order.
        "model_a": {"logistic_params": model_a_final["estimators"]["logistic"]["params"], "result": model_a},  # Save the Model A control.
        "model_b": {"logistic_params": model_b_final["estimators"]["logistic"]["params"], "result": model_b},  # Save the Model B control.
        "xgboost_reference": XGBOOST_SHUFFLE_REFERENCE,  # Save the XGBoost comparison values.
    }  # Finish the payload.
    print(f"[shuffle] Model A logistic mean={model_a['mean']:.4f} std={model_a['std']:.4f} xgboost_mean={XGBOOST_SHUFFLE_REFERENCE['model_a']['mean']:.4f} xgboost_std={XGBOOST_SHUFFLE_REFERENCE['model_a']['std']:.4f}")  # Print the Model A comparison.
    print(f"[shuffle] Model B logistic mean={model_b['mean']:.4f} std={model_b['std']:.4f} xgboost_mean={XGBOOST_SHUFFLE_REFERENCE['model_b']['mean']:.4f} xgboost_std={XGBOOST_SHUFFLE_REFERENCE['model_b']['std']:.4f}")  # Print the Model B comparison.
    save_json(OUTPUT_PATH, payload)  # Save the logistic shuffle payload.
    print(f"[shuffle] saved to {OUTPUT_PATH}")  # Print the artifact location.
if __name__ == "__main__":  # Run the control when executed directly.
    main()  # Start the logistic shuffle control.
