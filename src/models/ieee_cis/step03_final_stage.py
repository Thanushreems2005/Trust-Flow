# Purpose: Run the IEEE-CIS Round I3b guarded final test stage with the nine frozen estimators.
# Inputs: Frozen train/validation/test frames, raw labels, and the nine saved joblib estimators from Round I3a.
# Outputs: Guard logs, per-row test scores, test metrics, block-bootstrap intervals, time slices, and feature scans.
# How to run: python -m src.models.ieee_cis.step03_final_stage --stage final --configs primary
# Used by: The IEEE-CIS final results table and docs/ieee-cis-results.md; no model is refit or retuned.
import argparse  # Parse the final-stage command line.
import gc  # Release large frames between configurations.
from datetime import datetime, timezone  # Record UTC evidence.
from pathlib import Path  # Resolve input and artifact paths.
import joblib  # Reload frozen estimators without refitting.
import numpy as np  # Build score arrays and baseline values.
from src.models.ieee_cis.config import (  # Import frozen paths and names.
    ARTIFACT_ROOT,  # Use the gitignored IEEE-CIS artifact root.
    CONFIG_NAMES,  # Restrict the command to the three frozen configurations.
    ESTIMATOR_NAMES,  # Use the three frozen estimator names.
    FEATURE_ROOT,  # Use the frozen feature-table root.
    INPUT_PATH,  # Use the raw IEEE-CIS label source.
)  # Finish the frozen-config import.
from src.models.ieee_cis.development import predict_scores, sha256_file  # Reuse the frozen scoring and hash helpers.
from src.models.ieee_cis.final_stage import (  # Import the pure final-stage helpers.
    FINAL_BLOCK_SIZES,  # Use the frozen block sizes.
    FINAL_BOOTSTRAP_RESAMPLES,  # Use the spec's resample count.
    FINAL_BOOTSTRAP_SEED,  # Use the spec's seed.
    FINAL_SLICE_STEPS,  # Use the seven-day slice width.
    assert_bootstrap_point_matches,  # Assert bootstrap points equal direct metrics.
    bootstrap_scores,  # Compute block-bootstrap intervals.
    final_bootstrap_path,  # Resolve the bootstrap output path.
    final_metrics_path,  # Resolve the metrics output path.
    final_runs_path,  # Resolve the guard log path.
    final_single_feature_path,  # Resolve the feature-scan output path.
    final_time_slices_path,  # Resolve the time-slice output path.
    save_test_scores,  # Save per-row test scores.
    single_feature_scan,  # Scan train and validation features.
    test_scores_path,  # Resolve the per-estimator score path.
    time_slice_metrics,  # Compute validation and test slices.
)  # Finish the final-stage helper import.
from src.models.ieee_cis.step01_load_tables import (  # Import the guarded loaders.
    feature_matrix,  # Build named feature matrices.
    load_ieee_cis_frame,  # Load guarded windows and labels.
    split_ieee_cis,  # Split loaded windows.
)  # Finish the guarded-loader import.
from src.models.model_utils import (  # Import shared evidence helpers.
    binary_metrics,  # Compute test metrics at the frozen threshold.
    final_run_guard,  # Enforce one final run per configuration.
    print_metric_block,  # Print metric blocks in the repository style.
    print_time_splits,  # Print window ranges and counts.
    save_json,  # Save JSON evidence.
)  # Finish the shared-helper import.
# Load one configuration's frozen records and models without touching any test row.
def load_frozen_bundle(config_name, artifact_root):  # Build the frozen bundle.
    directory = Path(artifact_root) / str(config_name)  # Resolve the configuration directory.
    records = {}  # Prepare the freeze records.
    models = {}  # Prepare the fitted estimators.
    for estimator_name in ESTIMATOR_NAMES:  # Walk every frozen estimator.
        record_path = directory / f"frozen_{estimator_name}.json"  # Resolve the freeze record.
        model_path = directory / f"frozen_{estimator_name}.joblib"  # Resolve the saved estimator.
        if not record_path.is_file() or not model_path.is_file():  # Require both frozen files.
            raise FileNotFoundError(f"missing frozen artifact for {config_name}/{estimator_name}")  # Report the missing file.
        record = __import__("json").loads(record_path.read_text())  # Read the JSON record.
        actual_sha = sha256_file(model_path)  # Recompute the estimator SHA-256.
        if actual_sha != record.get("estimator_sha256"):  # Verify the recorded fingerprint.
            raise RuntimeError(f"SHA-256 mismatch for {config_name}/{estimator_name}")  # Refuse a changed estimator.
        if record.get("test_labels_loaded") is not False:  # Require the pre-final test-label flag.
            raise RuntimeError(f"{config_name}/{estimator_name} does not record test_labels_loaded=false")  # Refuse an unsafe record.
        records[estimator_name] = record  # Keep the record.
        models[estimator_name] = joblib.load(model_path)  # Load the frozen estimator.
    features = [str(name) for name in records["logistic"]["features"]]  # Read the frozen feature order.
    for estimator_name, record in records.items():  # Verify a shared contract.
        if [str(name) for name in record["features"]] != features:  # Compare the feature order.
            raise RuntimeError(f"{config_name}/{estimator_name} feature order differs")  # Refuse a mixed contract.
    return directory, records, models, features  # Return the verified bundle.
# Build one validation or test feature matrix for a frozen estimator.
def estimator_matrix(frame, features, estimator_name, record):  # Build the estimator-specific matrix.
    matrix = feature_matrix(frame, features)  # Build the named matrix in frozen order.
    if estimator_name == "isolation_forest":  # Fill only for the unsupervised baseline.
        matrix = matrix.fillna(record["imputation_medians"])  # Apply the recorded train-only medians.
        if bool(matrix.isna().any().any()):  # Require a complete fill.
            raise RuntimeError("isolation forest matrix still has NaN after recorded median fill")  # Refuse an invalid matrix.
    return matrix  # Return the matrix.
# Verify every frozen estimator against its recorded validation metrics.
def verify_frozen_validation(config_name, records, models, features, validation_frame):  # Run the G3-style check.
    y_valid = validation_frame["label"].to_numpy(dtype=int)  # Read validation labels.
    rows = []  # Prepare the verification rows.
    scores_by_estimator = {}  # Prepare validation scores for time slices.
    for estimator_name in ESTIMATOR_NAMES:  # Walk every frozen estimator.
        record = records[estimator_name]  # Read the freeze record.
        matrix = estimator_matrix(validation_frame, features, estimator_name, record)  # Build the validation matrix.
        scores = predict_scores(models[estimator_name], matrix)  # Rescore validation without refitting.
        metrics = binary_metrics(y_valid, scores, record["threshold"])  # Compute validation metrics.
        recorded = record["validation_metrics"]  # Read the recorded metrics.
        pr_delta = abs(float(metrics["pr_auc"]) - float(recorded["pr_auc"]))  # Compute the PR-AUC gap.
        roc_delta = abs(float(metrics["roc_auc"]) - float(recorded["roc_auc"]))  # Compute the ROC-AUC gap.
        if pr_delta > 1e-9 or roc_delta > 1e-9:  # Require the gate tolerance.
            raise RuntimeError(f"validation mismatch for {config_name}/{estimator_name}: PR={pr_delta} ROC={roc_delta}")  # Refuse scoring.
        scores_by_estimator[estimator_name] = scores  # Keep the validation scores.
        rows.append(  # Record one verification row.
            {  # Start the verification dictionary.
                "estimator": estimator_name,  # Store the estimator name.
                "pr_auc_recorded": float(recorded["pr_auc"]),  # Store the recorded PR-AUC.
                "pr_auc_recomputed": float(metrics["pr_auc"]),  # Store the recomputed PR-AUC.
                "pr_auc_delta": float(pr_delta),  # Store the PR-AUC gap.
                "roc_auc_recorded": float(recorded["roc_auc"]),  # Store the recorded ROC-AUC.
                "roc_auc_recomputed": float(metrics["roc_auc"]),  # Store the recomputed ROC-AUC.
                "roc_auc_delta": float(roc_delta),  # Store the ROC-AUC gap.
            }  # Finish the verification dictionary.
        )  # Finish the row append.
        print(f"[IEEE-CIS {config_name}] validation check {estimator_name} PR={metrics['pr_auc']:.9f} ROC={metrics['roc_auc']:.9f}")  # Print the check line.
    return rows, scores_by_estimator  # Return the check table and validation scores.
# Score the guarded test window once with one configuration's frozen estimators.
def score_frozen_test(config_name, records, models, features, test_frame, artifact_root):  # Build the test score evidence.
    y_test = test_frame["label"].to_numpy(dtype=int)  # Read test labels.
    metrics_by_estimator = {}  # Prepare test metrics.
    scores_by_estimator = {}  # Prepare test scores.
    for estimator_name in ESTIMATOR_NAMES:  # Walk every frozen estimator.
        record = records[estimator_name]  # Read the freeze record.
        matrix = estimator_matrix(test_frame, features, estimator_name, record)  # Build the test matrix.
        scores = predict_scores(models[estimator_name], matrix)  # Score test rows without refitting.
        save_test_scores(  # Save the per-row scores.
            test_scores_path(artifact_root, config_name, estimator_name),  # Resolve the score path from the final artifact root.
            test_frame,  # Store the aligned test frame.
            scores,  # Store the per-row scores.
            config_name,  # Store the configuration name.
            estimator_name,  # Store the estimator name.
        )  # Finish the score-file write.
        metrics = binary_metrics(y_test, scores, record["threshold"])  # Compute test metrics at the frozen threshold.
        metrics_by_estimator[estimator_name] = {  # Record the test evidence.
            "threshold": float(record["threshold"]),  # Store the frozen threshold.
            "threshold_rule": record["threshold_rule"],  # Store the frozen threshold rule.
            "selected_params": record["selected_params"],  # Store the frozen selected settings.
            "n_features": len(features),  # Store the feature count.
            "estimator_sha256": record["estimator_sha256"],  # Store the estimator fingerprint.
            "metrics": metrics,  # Store the full metric dictionary.
        }  # Finish the metric record.
        scores_by_estimator[estimator_name] = scores  # Keep the test scores.
        print_metric_block(f"IEEE-CIS {config_name}", f"{estimator_name} test", metrics)  # Print the metric block.
    return metrics_by_estimator, scores_by_estimator  # Return test metrics and scores.
# Save the final test metrics and baselines for one configuration.
def save_final_metrics(config_name, test_frame, metrics_by_estimator, bootstrap_by_estimator, artifact_root, context):  # Build the metrics payload.
    y_test = test_frame["label"].to_numpy(dtype=int)  # Read test labels.
    positives = int(y_test.sum())  # Count test positives.
    rows = int(y_test.size)  # Count test rows.
    payload = {  # Build the final metrics document.
        "stage": "final",  # Record the final stage.
        "config": config_name,  # Record the configuration.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the write time.
        "test_rows": rows,  # Record the test row count.
        "test_positives": positives,  # Record the test positive count.
        "test_fraud_rate": float(positives / rows) if rows else float("nan"),  # Record the test random baseline.
        "do_nothing_accuracy": float(1.0 - positives / rows) if rows else float("nan"),  # Record the do-nothing baseline.
        "block_size": int(FINAL_BLOCK_SIZES[config_name]),  # Record the block width.
        "bootstrap_n_resamples": int(FINAL_BOOTSTRAP_RESAMPLES),  # Record the resample count.
        "bootstrap_seed": int(FINAL_BOOTSTRAP_SEED),  # Record the bootstrap seed.
        "metrics": metrics_by_estimator,  # Store every estimator metric.
        "bootstrap": bootstrap_by_estimator,  # Store every estimator interval payload.
        "test_labels_loaded": True,  # Record that the guarded final stage opened test labels.
        "final_run_context": context,  # Store the guard context.
    }  # Finish the metrics document.
    save_json(final_metrics_path(artifact_root, config_name), payload)  # Save the metrics document.
    return payload  # Return the metrics document.
# Save bootstrap intervals for one configuration.
def save_bootstrap(config_name, bootstrap_by_estimator, artifact_root):  # Build the interval document.
    payload = {  # Build the bootstrap document.
        "stage": "final",  # Record the final stage.
        "config": config_name,  # Record the configuration.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the write time.
        "block_size": int(FINAL_BLOCK_SIZES[config_name]),  # Record the block width.
        "n_resamples": int(FINAL_BOOTSTRAP_RESAMPLES),  # Record the resample count.
        "seed": int(FINAL_BOOTSTRAP_SEED),  # Record the bootstrap seed.
        "intervals": bootstrap_by_estimator,  # Store every interval payload.
    }  # Finish the bootstrap document.
    save_json(final_bootstrap_path(artifact_root, config_name), payload)  # Save the bootstrap document.
    return payload  # Return the bootstrap document.
# Save seven-day time-slice metrics for validation and test.
def save_time_slices(config_name, first_step, validation_frame, validation_scores, test_frame, test_scores, artifact_root):  # Build the slice document.
    y_validation = validation_frame["label"].to_numpy(dtype=int)  # Read validation labels.
    y_test = test_frame["label"].to_numpy(dtype=int)  # Read test labels.
    validation_steps = validation_frame["step"].to_numpy(dtype=np.int64)  # Read validation steps.
    test_steps = test_frame["step"].to_numpy(dtype=np.int64)  # Read test steps.
    validation_rows = {}  # Prepare validation slice rows.
    test_rows = {}  # Prepare test slice rows.
    for estimator_name in ESTIMATOR_NAMES:  # Walk every frozen estimator.
        validation_rows[estimator_name] = time_slice_metrics(  # Compute validation slices.
            validation_steps,  # Pass validation steps.
            y_validation,  # Pass validation labels.
            validation_scores[estimator_name],  # Pass validation scores.
            first_step,  # Use the global first TransactionDT step.
            FINAL_SLICE_STEPS,  # Use seven-day slices.
        )  # Finish validation slices.
        test_rows[estimator_name] = time_slice_metrics(  # Compute test slices.
            test_steps,  # Pass test steps.
            y_test,  # Pass test labels.
            test_scores[estimator_name],  # Pass test scores.
            first_step,  # Use the same global first step.
            FINAL_SLICE_STEPS,  # Use seven-day slices.
        )  # Finish test slices.
    payload = {  # Build the time-slice document.
        "stage": "final",  # Record the final stage.
        "config": config_name,  # Record the configuration.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the write time.
        "first_step": int(first_step),  # Record the global first step.
        "slice_steps": int(FINAL_SLICE_STEPS),  # Record the slice width.
        "validation": validation_rows,  # Store validation slices.
        "test": test_rows,  # Store test slices.
    }  # Finish the slice document.
    save_json(final_time_slices_path(artifact_root, config_name), payload)  # Save the slice document.
    return payload  # Return the slice document.
# Save the train and validation single-feature AUC scan.
def save_single_feature_scan(config_name, train_frame, validation_frame, features, artifact_root):  # Build the scan document.
    train_rows = single_feature_scan(train_frame, features, "train")  # Scan the training window.
    validation_rows = single_feature_scan(validation_frame, features, "validation")  # Scan the validation window.
    payload = {  # Build the scan document.
        "stage": "final",  # Record the final stage.
        "config": config_name,  # Record the configuration.
        "generated_utc": datetime.now(timezone.utc).isoformat(),  # Record the write time.
        "train": train_rows,  # Store training scan rows.
        "validation": validation_rows,  # Store validation scan rows.
    }  # Finish the scan document.
    save_json(final_single_feature_path(artifact_root, config_name), payload)  # Save the scan document.
    return payload  # Return the scan document.
# Run one configuration's guarded final stage.
def run_final_config(config_name, input_csv, feature_root, artifact_root, force):  # Run one configuration.
    print(f"[IEEE-CIS {config_name}] final stage (guarded test, frozen estimators only)")  # Print the heading.
    directory, records, models, features = load_frozen_bundle(config_name, artifact_root)  # Load the frozen bundle.
    frame, manifest_features, manifest = load_ieee_cis_frame(  # Load train and validation only.
        config_name,  # Pass the configuration.
        windows=("train", "validation"),  # Keep the pre-final windows.
        allow_test=False,  # Keep the test guard closed.
        input_csv=input_csv,  # Pass the raw label input.
        feature_root=feature_root,  # Pass the feature root.
    )  # Finish the development-frame load.
    windows = split_ieee_cis(frame)  # Split the loaded windows.
    train_frame = windows["train"]  # Name the training window.
    validation_frame = windows["validation"]  # Name the validation window.
    print_time_splits(f"IEEE-CIS {config_name}", {"train": train_frame, "validation": validation_frame})  # Print pre-final ranges.
    verification_rows, validation_scores = verify_frozen_validation(  # Verify every frozen estimator before test access.
        config_name,  # Pass the configuration.
        records,  # Pass the freeze records.
        models,  # Pass the frozen estimators.
        features,  # Pass the frozen feature order.
        validation_frame,  # Pass the validation window.
    )  # Finish the validation verification.
    context = {  # Build the guard context.
        "stage": "final",  # Record the stage.
        "config": config_name,  # Record the configuration.
        "estimators": list(ESTIMATOR_NAMES),  # Record every scored estimator.
        "train_rows": int(len(train_frame)),  # Record the train rows.
        "validation_rows": int(len(validation_frame)),  # Record the validation rows.
        "validation_verified": True,  # Record the G3-style check.
        "validation_checks": verification_rows,  # Store the check table.
        "test_window_access": "after this guard entry only",  # Record the guard boundary.
    }  # Finish the guard context.
    log_path = final_run_guard(final_runs_path(artifact_root, config_name), force, context)  # Open the guarded final stage.
    print(f"[IEEE-CIS {config_name}] final-run guard logged to {log_path}")  # Print the guard location.
    test_frame_all, test_manifest_features, test_manifest = load_ieee_cis_frame(  # Load the test window behind the guard.
        config_name,  # Pass the configuration.
        windows=("test",),  # Request only the guarded test window.
        allow_test=True,  # Open the explicit final-stage guard.
        input_csv=input_csv,  # Pass the raw label input.
        feature_root=feature_root,  # Pass the feature root.
    )  # Finish the guarded test load.
    test_windows = split_ieee_cis(test_frame_all)  # Split the guarded test frame.
    test_frame = test_windows["test"]  # Name the test window.
    print_time_splits(f"IEEE-CIS {config_name}", {"test": test_frame})  # Print the test range.
    metrics_by_estimator, test_scores = score_frozen_test(  # Score test once per estimator.
        config_name,  # Pass the configuration.
        records,  # Pass the freeze records.
        models,  # Pass the frozen estimators.
        features,  # Pass the frozen feature order.
        test_frame,  # Pass the test window.
        artifact_root,  # Pass the artifact root for score-file paths.
    )  # Finish the test scoring.
    bootstrap_by_estimator = {}  # Prepare bootstrap payloads.
    y_test = test_frame["label"].to_numpy(dtype=int)  # Read test labels for the direct check.
    for estimator_name in ESTIMATOR_NAMES:  # Walk every frozen estimator.
        test_steps = test_frame["step"].to_numpy(dtype=np.int64)  # Read test steps.
        payload = bootstrap_scores(  # Compute whole-block intervals.
            y_test,  # Pass test labels.
            test_scores[estimator_name],  # Pass test scores.
            metrics_by_estimator[estimator_name]["threshold"],  # Pass the frozen threshold.
            test_steps,  # Pass test steps.
            FINAL_BLOCK_SIZES[config_name],  # Use the configuration block size.
            FINAL_BOOTSTRAP_RESAMPLES,  # Use the spec resample count.
            FINAL_BOOTSTRAP_SEED,  # Use the spec seed.
        )  # Finish the bootstrap.
        assert_bootstrap_point_matches(  # Require point estimates to equal the direct metrics.
            payload["bootstrap"],  # Pass the bootstrap point payload.
            metrics_by_estimator[estimator_name]["metrics"],  # Pass the direct test metrics.
        )  # Finish the point-equality assertion.
        bootstrap_by_estimator[estimator_name] = payload  # Keep the interval payload.
        print(f"[IEEE-CIS {config_name}] bootstrap {estimator_name} blocks={payload['block_summary']['blocks']}")  # Print the block count.
    first_step = int(train_frame["step"].min())  # Use the frozen first TransactionDT step.
    metrics_payload = save_final_metrics(  # Save test metrics and baselines.
        config_name,  # Pass the configuration.
        test_frame,  # Pass the test frame.
        metrics_by_estimator,  # Pass test metrics.
        bootstrap_by_estimator,  # Pass interval payloads.
        artifact_root,  # Pass the artifact root.
        context,  # Pass the guard context.
    )  # Finish the metrics save.
    bootstrap_payload = save_bootstrap(config_name, bootstrap_by_estimator, artifact_root)  # Save interval evidence.
    time_slices_payload = save_time_slices(  # Save validation and test slices.
        config_name,  # Pass the configuration.
        first_step,  # Pass the global first step.
        validation_frame,  # Pass validation rows.
        validation_scores,  # Pass validation scores.
        test_frame,  # Pass test rows.
        test_scores,  # Pass test scores.
        artifact_root,  # Pass the artifact root.
    )  # Finish the slice save.
    single_feature_payload = save_single_feature_scan(  # Save the train and validation feature scan.
        config_name,  # Pass the configuration.
        train_frame,  # Pass training rows.
        validation_frame,  # Pass validation rows.
        features,  # Pass frozen features.
        artifact_root,  # Pass the artifact root.
    )  # Finish the feature-scan save.
    print(f"[IEEE-CIS {config_name}] final metrics saved to {final_metrics_path(artifact_root, config_name)}")  # Print the metrics path.
    print(f"[IEEE-CIS {config_name}] test scores saved under {Path(artifact_root) / config_name}")  # Print the score directory.
    del frame, windows, train_frame, validation_frame, test_frame_all, test_windows, test_frame, models  # Release large objects.
    gc.collect()  # Run garbage collection.
    return {  # Return the configuration summary.
        "metrics": metrics_payload,  # Store the metrics payload.
        "bootstrap": bootstrap_payload,  # Store the interval payload.
        "time_slices": time_slices_payload,  # Store the slice payload.
        "single_feature_auc": single_feature_payload,  # Store the feature-scan payload.
    }  # Finish the summary.
# Run the guarded final stage for every requested configuration.
def run_final(config_names, input_csv, feature_root, artifact_root, force):  # Run the requested configurations.
    if not config_names:  # Require at least one configuration.
        raise ValueError("at least one IEEE-CIS configuration is required")  # Report the empty request.
    results = {}  # Prepare the per-configuration summaries.
    for config_name in config_names:  # Walk the requested configurations in order.
        results[config_name] = run_final_config(config_name, input_csv, feature_root, artifact_root, force)  # Run one configuration.
        gc.collect()  # Release the configuration frames.
    return results  # Return the summaries.
# Parse arguments and dispatch the guarded final stage.
def main():  # Start the command line.
    parser = argparse.ArgumentParser(description="Run the IEEE-CIS guarded final test stage.")  # Build the parser.
    parser.add_argument("--stage", choices=("final",), required=True)  # Require the final stage.
    parser.add_argument("--configs", nargs="+", choices=CONFIG_NAMES, default=list(CONFIG_NAMES))  # Allow one or more configurations.
    parser.add_argument("--input", default=str(INPUT_PATH))  # Allow an explicit raw label path.
    parser.add_argument("--feature-root", default=str(FEATURE_ROOT))  # Allow an explicit feature root.
    parser.add_argument("--artifact-root", default=str(ARTIFACT_ROOT))  # Allow an explicit artifact root.
    parser.add_argument("--force", action="store_true")  # Allow a deliberate repeat final run.
    args = parser.parse_args()  # Parse the arguments.
    run_final(  # Run the requested configurations.
        list(dict.fromkeys(args.configs)),  # Deduplicate the configuration order.
        Path(args.input),  # Pass the input path.
        Path(args.feature_root),  # Pass the feature root.
        Path(args.artifact_root),  # Pass the artifact root.
        bool(args.force),  # Pass the force flag.
    )  # Finish the final-stage call.
# Guard the command-line entry point.
if __name__ == "__main__":  # Check direct execution.
    main()  # Run the final stage.
