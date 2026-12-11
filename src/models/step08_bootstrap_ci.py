# Purpose: Compute whole-block bootstrap confidence intervals from saved final test scores only.
# Inputs: Saved test-score NPZ files and frozen thresholds from the saved final-results JSON files.
# Outputs: models/hardening/bootstrap_ci.json plus a printed table for 24-step and 12-step blocks.
# How to run: python -m src.models.step08_bootstrap_ci
# Used by: F7; this script never refits a model, rescales scores, or recomputes a threshold.
from datetime import datetime, timezone  # Record a UTC timestamp in the saved payload.
from pathlib import Path  # Resolve repository and artifact paths.
import numpy as np  # Use arrays and NaN checks.
from src.models.f7_utils import (  # Import the F7 helper contract.
    METRIC_NAMES,  # Use the frozen four-metric order.
    assign_blocks,  # Build whole-block ids from test steps.
    block_summary,  # Record block counts and the last partial block.
    bootstrap_metric_ci,  # Compute point metrics and percentile intervals.
    metric_at_threshold,  # Compute the full-test point estimate.
)  # Finish the helper import.
from src.models.isolation_forest_utils import load_test_scores  # Load saved score arrays only.
from src.models.model_utils import load_json, save_json  # Load frozen JSON and save the F7 payload.
REPO_ROOT = Path(__file__).resolve().parents[2]  # Resolve the repository root.
ARTIFACT_DIR = REPO_ROOT / "models" / "hardening"  # Keep F7 artifacts under the hardening directory.
OUTPUT_PATH = ARTIFACT_DIR / "bootstrap_ci.json"  # Save the confidence-interval payload here.
TEST_WINDOW_STARTS = {"Model A": 621, "Model B": 1057}  # Freeze the protocol test starts.
BLOCK_SIZES = (24, 12)  # Run the primary 24-step blocks and the 12-step sensitivity check.
N_RESAMPLES = 1000  # Use the required bootstrap resample count.
SEED = 0  # Use the required deterministic seed.
XGBOOST_SHUFFLE_REFERENCE = {"Model A": {"mean": 0.4388, "std": 0.0527}, "Model B": {"mean": 0.3652, "std": 0.0314}}  # Keep the required XGBoost comparison values.
EXPECTED_DOCS = {  # Freeze the point estimates already reported in docs/model-results.md.
    ("Model A", "logistic"): {"pr_auc": 0.3745, "roc_auc": 0.8447, "precision": 0.5941, "recall": 0.1318},  # Model A logistic values.
    ("Model A", "XGBoost"): {"pr_auc": 0.6067, "roc_auc": 0.9350, "precision": 0.5753, "recall": 0.4612},  # Model A XGBoost values.
    ("Model A", "Isolation Forest"): {"pr_auc": 0.0971, "roc_auc": 0.7072, "precision": float("nan"), "recall": 0.0000},  # Model A IF values.
    ("Model B", "logistic"): {"pr_auc": 0.3503, "roc_auc": 0.9008, "precision": 0.8151, "recall": 0.2040},  # Model B logistic values.
    ("Model B", "XGBoost"): {"pr_auc": 0.1524, "roc_auc": 0.8267, "precision": 0.9000, "recall": 0.0095},  # Model B XGBoost values.
    ("Model B", "Isolation Forest"): {"pr_auc": 0.0718, "roc_auc": 0.7505, "precision": 0.4865, "recall": 0.0379},  # Model B IF values.
}  # Finish the documented point estimates.
METRIC_LABELS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "precision", "recall": "recall"}  # Use readable metric labels.
def build_specs():  # Build the six saved-score specifications.
    model_a_final = load_json(REPO_ROOT / "models" / "model_a" / "final_results.json")  # Load saved Model A supervised results.
    model_b_final = load_json(REPO_ROOT / "models" / "model_b" / "final_results.json")  # Load saved Model B supervised results.
    model_a_if = load_json(REPO_ROOT / "models" / "model_a" / "if_final_results.json")  # Load saved Model A IF results.
    model_b_if = load_json(REPO_ROOT / "models" / "model_b" / "if_final_results.json")  # Load saved Model B IF results.
    return [  # Return the six score specifications in reporting order.
        {"model": "Model A", "model_key": "model_a", "estimator": "XGBoost", "threshold": float(model_a_final["estimators"]["xgboost"]["threshold"]), "score_path": REPO_ROOT / "models" / "model_a" / "final_xgboost_test_scores.npz"},  # Model A XGBoost.
        {"model": "Model A", "model_key": "model_a", "estimator": "logistic", "threshold": float(model_a_final["estimators"]["logistic"]["threshold"]), "score_path": REPO_ROOT / "models" / "model_a" / "final_logistic_test_scores.npz"},  # Model A logistic.
        {"model": "Model A", "model_key": "model_a", "estimator": "Isolation Forest", "threshold": float(model_a_if["threshold"]), "score_path": REPO_ROOT / "models" / "model_a" / "if_final_test_scores.npz"},  # Model A IF.
        {"model": "Model B", "model_key": "model_b", "estimator": "logistic", "threshold": float(model_b_final["estimators"]["logistic"]["threshold"]), "score_path": REPO_ROOT / "models" / "model_b" / "final_logistic_test_scores.npz"},  # Model B logistic.
        {"model": "Model B", "model_key": "model_b", "estimator": "XGBoost", "threshold": float(model_b_final["estimators"]["xgboost"]["threshold"]), "score_path": REPO_ROOT / "models" / "model_b" / "final_xgboost_test_scores.npz"},  # Model B XGBoost.
        {"model": "Model B", "model_key": "model_b", "estimator": "Isolation Forest", "threshold": float(model_b_if["threshold"]), "score_path": REPO_ROOT / "models" / "model_b" / "if_final_test_scores.npz"},  # Model B IF.
    ]  # Finish the specification list.
def assert_docs_match(model, estimator, point):  # Stop when a full-test point estimate differs from the docs.
    expected = EXPECTED_DOCS[(model, estimator)]  # Read the frozen documented values.
    for metric in METRIC_NAMES:  # Walk the four required metrics.
        actual = float(point[metric])  # Read the full-test point estimate.
        target = float(expected[metric])  # Read the documented target.
        matches = np.isnan(actual) and np.isnan(target) if np.isnan(target) else round(actual, 4) == round(target, 4)  # Compare NaNs and four-decimal values.
        print(f"[docs-check] {model}/{estimator} {metric} actual={actual:.10f} docs={target:.4f} match={matches}")  # Print the assertion evidence.
        if not matches:  # Stop immediately on a documented-value mismatch.
            raise RuntimeError(f"{model}/{estimator} {metric} point estimate {actual} does not match docs {target}")  # Report the mismatch.
def metric_key(model, estimator):  # Build one stable JSON key.
    return f"{model.lower().replace(' ', '_')}/{estimator.lower().replace(' ', '_')}"  # Normalise spaces for a JSON key.
def main():  # Compute every confidence interval from saved scores.
    payload = {  # Start the saved payload.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the generation time.
        "resamples": N_RESAMPLES,  # Record the resample count.
        "seed": SEED,  # Record the deterministic seed.
        "block_sizes": list(BLOCK_SIZES),  # Record both block widths.
        "xgboost_shuffle_reference": XGBOOST_SHUFFLE_REFERENCE,  # Record the required XGBoost comparison.
        "point_estimates": {},  # Prepare the full-test point estimates.
        "block_results": {str(size): {} for size in BLOCK_SIZES},  # Prepare per-block-size results.
    }  # Finish the payload skeleton.
    for spec in build_specs():  # Walk all six saved-score specifications.
        model = spec["model"]  # Read the display model name.
        estimator = spec["estimator"]  # Read the display estimator name.
        saved = load_test_scores(spec["score_path"])  # Load the saved test arrays without refitting.
        steps = saved["step"].astype(np.int64)  # Read the saved test steps.
        labels = saved["label"].astype(int)  # Read the saved test labels.
        scores = saved["score"].astype(float)  # Read the saved test scores.
        point = metric_at_threshold(labels, scores, spec["threshold"])  # Compute the full-test point estimate.
        assert_docs_match(model, estimator, point)  # Stop if any point estimate differs from the docs.
        key = metric_key(model, estimator)  # Build the stable JSON key.
        payload["point_estimates"][key] = {"model": model, "estimator": estimator, "threshold": spec["threshold"], "metrics": {name: point[name] for name in METRIC_NAMES}}  # Save the point estimates.
        for block_size in BLOCK_SIZES:  # Walk the primary and sensitivity block sizes.
            block_ids = assign_blocks(steps, TEST_WINDOW_STARTS[model], block_size)  # Assign whole blocks from the frozen test start.
            summary = block_summary(block_ids, block_size, TEST_WINDOW_STARTS[model], steps)  # Summarise the block layout.
            result = bootstrap_metric_ci(labels, scores, spec["threshold"], block_ids, N_RESAMPLES, SEED)  # Compute the bootstrap result.
            payload["block_results"][str(block_size)][key] = {"model": model, "estimator": estimator, "threshold": spec["threshold"], "blocks": summary, "bootstrap": result}  # Save the block result.
            print(f"[bootstrap] {model}/{estimator} block_size={block_size} blocks={summary['blocks']} last_steps={summary['last_block_step_min']}-{summary['last_block_step_max']} last_partial_steps={summary['last_partial_block_size']} last_block_rows={summary['last_block_rows']} last_partial_rows={summary['last_partial_block_rows']}")  # Print the block layout.
            for metric in METRIC_NAMES:  # Walk every required metric.
                low, high = result["ci"][metric]  # Read the percentile interval.
                value = result["point"][metric]  # Read the full-test point estimate.
                defined = result["resamples_defined"][metric]  # Read the defined resample count.
                print(f"[bootstrap] {model:<7} {estimator:<17} block={block_size:<2} {METRIC_LABELS[metric]:<9} value={value:.4f} ci=[{low:.4f}, {high:.4f}] blocks={summary['blocks']} defined={defined}/{N_RESAMPLES}")  # Print one table row.
    save_json(OUTPUT_PATH, payload)  # Save the complete F7 payload.
    print(f"[bootstrap] saved to {OUTPUT_PATH}")  # Print the artifact location.
if __name__ == "__main__":  # Run the confidence-interval stage when executed directly.
    main()  # Start the saved-score bootstrap.
