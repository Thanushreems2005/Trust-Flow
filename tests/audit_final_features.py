# Purpose: Audit the saved final Model A and Model B feature contracts without training or changing data.
# Inputs: Saved final joblib estimators, frozen feature manifests, and raw labels joined through step01.
# Outputs: Exact feature lists, forbidden-name checks, single-feature ROC-AUC tables, and label-join proof.
# How to run: .venv\Scripts\python.exe tests\audit_final_features.py
# Used by: the F7a read-only audit; this script never fits a model or writes an artifact.
import sys  # Adjust the import path before project imports.
from pathlib import Path  # Resolve repository paths from this file location.
import joblib  # Load the saved final estimators without refitting.
import numpy as np  # Use numpy for label arrays and finite checks.
REPO_ROOT = Path(__file__).resolve().parents[1]  # Resolve the repository root as one level above tests/.
if str(REPO_ROOT) not in sys.path:  # Add the repository root when this file is run directly.
    sys.path.insert(0, str(REPO_ROOT))  # Put the project root first so src imports resolve.
from src.models.step01_load_training_tables import (  # Import the frozen loader helpers.
    FORBIDDEN_FEATURE_COLUMNS,  # Read the exact forbidden set maintained by the loader.
    feature_matrix,  # Build a float32 matrix from declared features only.
    load_model_a,  # Load Model A features and labels.
    load_model_b,  # Load Model B features and labels.
    split_model_a,  # Split Model A into protocol windows.
    split_model_b,  # Split Model B into protocol windows.
)  # Finish the loader import.
from src.models.model_utils import single_feature_scan  # Import the best-direction single-feature scan.
AUDIT_FORBIDDEN = ("isFraud", "isFlaggedFraud", "isATO", "ato_scenario", "account_compromised", "dataset_source", "window", "recipient_kind", "ato_signals", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "event_sequence", "step", "label")  # Re-state every exact forbidden name from the request.
TARGET_TOKENS = ("label", "fraud", "ato", "target")  # Re-state every blocked feature-name substring.
APPROVED_TARGET_LIKE_NAMES = frozenset()  # List substring exceptions explicitly; none are approved.
ESTIMATOR_FILES = {  # Point at every saved final estimator for each model.
    "Model A": (  # Audit every saved final Model A algorithm.
        ("logistic", REPO_ROOT / "models" / "model_a" / "final_logistic.joblib"),  # Load the final logistic pipeline.
        ("xgboost", REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"),  # Load the final XGBoost estimator.
        ("isolation_forest", REPO_ROOT / "models" / "model_a" / "if_final.joblib"),  # Load the final Isolation Forest.
    ),  # Finish the Model A estimator tuple.
    "Model B": (  # Audit every saved final Model B algorithm.
        ("logistic", REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"),  # Load the final logistic pipeline.
        ("xgboost", REPO_ROOT / "models" / "model_b" / "final_xgboost.joblib"),  # Load the final XGBoost estimator.
        ("isolation_forest", REPO_ROOT / "models" / "model_b" / "if_final.joblib"),  # Load the final Isolation Forest.
    ),  # Finish the Model B estimator tuple.
}  # Finish the estimator path map.
LOADER_PATH = REPO_ROOT / "src" / "models" / "step01_load_training_tables.py"  # Point at the loader source used for proof.
JOIN_PROOF = (  # Record the exact loader lines that prove the join order.
    (189, "features, manifest, feature_columns = load_feature_tables(feature_dir)"),  # Quote the Model A feature load.
    (191, 'raw = pd.read_csv(raw_path, usecols=["step", "type", "isFraud"])'),  # Quote the Model A raw-label read.
    (197, "merged = features.merge("),  # Quote the Model A feature-label merge.
    (211, 'merged = merged.rename(columns={"isFraud": "label"})'),  # Quote the Model A target rename.
    (237, "features, manifest, feature_columns = load_feature_tables(feature_dir)"),  # Quote the Model B feature load.
    (239, "raw = pd.read_csv("),  # Quote the Model B raw-label read.
    (254, "merged = features.merge("),  # Quote the Model B feature-label merge.
    (268, 'merged = merged.rename(columns={"isATO": "label"})'),  # Quote the Model B target rename.
)  # Finish the label-join proof records.
FAILURES = []  # Collect audit failures so the script can exit non-zero.
AUC_FLAGS = []  # Track high single-feature AUCs separately from hard failures.
def saved_feature_names(model):  # Read feature names from a saved estimator or its final pipeline step.
    names = getattr(model, "feature_names_in_", None)  # Prefer the estimator's sklearn feature-name contract.
    if names is None and hasattr(model, "named_steps"):  # Fall back to the final pipeline step when needed.
        final_step = list(model.named_steps.values())[-1]  # Read the final fitted pipeline step.
        names = getattr(final_step, "feature_names_in_", None)  # Read that step's feature-name contract.
    if names is None:  # Refuse an estimator that did not record its feature names.
        raise RuntimeError(f"saved estimator has no feature_names_in_: {type(model)}")  # Stop the audit.
    return [str(name) for name in names]  # Return the names as plain strings in fitted order.
def fail(message):  # Record one visible audit failure.
    print(f"FAIL: {message}")  # Print the failure reason.
    FAILURES.append(message)  # Keep it for the final summary.
def print_feature_list(model_label, algorithm, feature_names):  # Print one exact feature list.
    print(f"[{model_label}/{algorithm}] feature_count={len(feature_names)}")  # Print the exact count.
    for index, name in enumerate(feature_names, start=1):  # Walk every saved feature in fitted order.
        print(f"[{model_label}/{algorithm}] {index:>2}. {name}")  # Print one indexed feature name.
def audit_feature_names(model_label, source, feature_names):  # Check one feature list for names that must not appear.
    exact_hits = sorted(set(feature_names).intersection(AUDIT_FORBIDDEN))  # Find exact forbidden names.
    token_hits = sorted(name for name in feature_names if any(token in name.lower() for token in TARGET_TOKENS) and name not in APPROVED_TARGET_LIKE_NAMES)  # Find non-approved target-like names.
    print(f"[{model_label}/{source}] exact_forbidden_hits={exact_hits}")  # Print exact forbidden matches.
    print(f"[{model_label}/{source}] target_like_hits={token_hits}")  # Print target-like matches.
    print(f"[{model_label}/{source}] approved_target_like_exceptions={sorted(APPROVED_TARGET_LIKE_NAMES)}")  # List approved exceptions explicitly.
    if exact_hits:  # Fail when an exact forbidden name appears.
        fail(f"{model_label}/{source} has exact forbidden names: {exact_hits}")  # Report every forbidden feature.
    if token_hits:  # Fail when a non-approved target-like name appears.
        fail(f"{model_label}/{source} has target-like names: {token_hits}")  # Report every target-like feature.
def audit_shared_features(model_label, feature_lists):  # Check that all final algorithms share one feature order.
    unique_lists = []  # Collect the distinct ordered feature lists.
    for algorithm, feature_names in feature_lists.items():  # Walk each algorithm's fitted feature list.
        if feature_names not in unique_lists:  # Add the list when this order is new.
            unique_lists.append(feature_names)  # Keep the new order for comparison.
    print(f"[{model_label}] distinct_final_feature_lists={len(unique_lists)}")  # Print the distinct list count.
    if len(unique_lists) != 1:  # Fail when algorithms disagree on the feature contract.
        fail(f"{model_label} final algorithms do not share one exact feature list")  # Report the mismatch.
    return unique_lists[0] if unique_lists else []  # Return the shared list when available.
def print_single_feature_auc(model_label, window_label, feature_names, x_values, y_values):  # Print all single-feature AUCs.
    rows = single_feature_scan(x_values, y_values, feature_names)  # Compute best-direction AUCs with the protocol helper.
    print(f"[{model_label}] single-feature {window_label} ROC-AUC (best direction)")  # Print the table heading.
    for rank, (name, auc) in enumerate(rows, start=1):  # Walk every feature in descending AUC order.
        auc_text = f"{auc:.4f}" if np.isfinite(auc) else "NaN"  # Format undefined AUCs explicitly.
        status = "FLAG>0.90" if np.isfinite(auc) and auc > 0.90 else "ok"  # Mark features above the flag threshold.
        print(f"[{model_label}] {rank:>2}. {name:<38} {auc_text:>8} {status}")  # Print one ranked feature row.
        if status.startswith("FLAG"):  # Record a high single-feature value.
            AUC_FLAGS.append((model_label, window_label, name, float(auc)))  # Keep the model, window, feature, and AUC.
    print(f"[{model_label}] top_10_single_feature_{window_label}_roc_auc")  # Print the top-ten heading.
    for rank, (name, auc) in enumerate(rows[:10], start=1):  # Walk the first ten sorted rows.
        auc_text = f"{auc:.4f}" if np.isfinite(auc) else "NaN"  # Format the AUC for display.
        print(f"[{model_label}] {rank:>2}. {name:<38} {auc_text:>8}")  # Print one top-ten row.
    return rows  # Return the full sorted rows.
def print_join_proof():  # Print quoted loader lines that prove the join order.
    source_lines = LOADER_PATH.read_text(encoding="utf-8").splitlines()  # Read the loader source as lines.
    print("[label-join] feature construction precedes the label join")  # Print the proof heading.
    for line_number, expected in JOIN_PROOF:  # Walk every recorded proof line.
        actual = source_lines[line_number - 1].strip()  # Read the exact quoted source line.
        matches = expected in actual  # Verify that the expected statement is still present.
        print(f"[label-join] {LOADER_PATH.relative_to(REPO_ROOT)}:{line_number}: {actual}")  # Quote the file and line.
        print(f"[label-join] expected_present={matches}")  # Mark the quote as confirmed or changed.
        if not matches:  # Fail when the quoted source line no longer matches.
            fail(f"label-join proof changed at {LOADER_PATH.name}:{line_number}")  # Report the stale proof line.
def main():  # Run the complete read-only audit.
    frame_a, manifest_a, _ = load_model_a()  # Load Model A features and labels through the frozen loader.
    windows_a = split_model_a(frame_a)  # Split Model A into train, validation, and test windows.
    frame_b, manifest_b, _ = load_model_b()  # Load Model B features and labels through the frozen loader.
    windows_b = split_model_b(frame_b)  # Split Model B into its validation training window and test window.
    y_train_a = windows_a["train"]["label"].to_numpy(dtype=int)  # Read the Model A training labels once.
    y_valid_b = windows_b["validation"]["label"].to_numpy(dtype=int)  # Read the Model B validation labels once.
    model_feature_lists = {}  # Store the final feature lists per model for later checks.
    for model_label in ("Model A", "Model B"):  # Audit both models.
        feature_lists = {}  # Start the per-algorithm feature-list record.
        print(f"=== {model_label} final feature audit ===")  # Print the model heading.
        for algorithm, path in ESTIMATOR_FILES[model_label]:  # Load and audit every saved final algorithm.
            model = joblib.load(path)  # Load the estimator without refitting.
            feature_names = saved_feature_names(model)  # Read the exact fitted feature names.
            print(f"[{model_label}/{algorithm}] source={path.relative_to(REPO_ROOT)}")  # Print the estimator source path.
            print_feature_list(model_label, algorithm, feature_names)  # Print the exact count and list.
            audit_feature_names(model_label, algorithm, feature_names)  # Check forbidden and target-like names.
            feature_lists[algorithm] = feature_names  # Keep the fitted order for the shared-contract test.
        shared_features = audit_shared_features(model_label, feature_lists)  # Verify one exact feature order.
        model_feature_lists[model_label] = shared_features  # Store the shared list for the per-model checks.
        manifest_features = manifest_a if model_label == "Model A" else manifest_b  # Choose the model manifest.
        audit_feature_names(model_label, "manifest", list(manifest_features))  # Audit the manifest feature list.
        missing = sorted(set(shared_features).difference(set(manifest_features)))  # Find undeclared final features.
        print(f"[{model_label}] final_features_missing_from_manifest={missing}")  # Print the manifest-membership result.
        if missing:  # Fail when a final feature is not declared by the frozen manifest.
            fail(f"{model_label} final features missing from manifest: {missing}")  # Report undeclared final features.
    x_train_a = feature_matrix(windows_a["train"], model_feature_lists["Model A"])  # Build the exact Model A train matrix.
    print_single_feature_auc("Model A", "train", model_feature_lists["Model A"], x_train_a, y_train_a)  # Print Model A train AUCs.
    x_valid_b = feature_matrix(windows_b["validation"], model_feature_lists["Model B"])  # Build the exact Model B validation matrix.
    print_single_feature_auc("Model B", "validation", model_feature_lists["Model B"], x_valid_b, y_valid_b)  # Print Model B validation AUCs.
    print_join_proof()  # Print the loader source proof for the label-join ordering.
    print(f"[audit] loader_forbidden_columns={sorted(FORBIDDEN_FEATURE_COLUMNS)}")  # Print the loader forbidden set.
    print(f"[audit] requested_forbidden_columns={sorted(AUDIT_FORBIDDEN)}")  # Print the requested forbidden set.
    print(f"[audit] single_feature_flags_above_0.90={AUC_FLAGS}")  # Print all high single-feature AUC flags.
    if FAILURES:  # Stop with a non-zero status when any hard check failed.
        print(f"AUDIT FAILED: {FAILURES}")  # Print every failure before exiting.
        raise SystemExit(1)  # Exit non-zero so automation notices the failure.
    print("AUDIT PASSED")  # Print the success marker.
if __name__ == "__main__":  # Run the audit when this file is executed directly.
    main()  # Start the read-only audit.
