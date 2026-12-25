# Purpose: Run the A15b one-shot matched-volume logistic control for Study B with an exact LOSO count gate and guarded outputs.
# Inputs: Required Model B logistic OOF npz, frozen Model B feature tables, selections, raw validation identities, frozen joblib hashes, and docs/ato-hybrid-raw.json only; never test steps 1057-1560.
# Outputs: Committed docs/ato-hybrid-control-raw.json and docs/ato-hybrid-control.md generated from that JSON; every row-level array stays in memory.
# How to run: .venv\Scripts\python.exe -m src.audits.step_run_ato_hybrid_control
# Used by: the A15b ato-hybrid-control one-shot run; all results are descriptive and frozen joblibs are hashed but never loaded or written.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Read and write committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Measure the single study runtime.
import time

# Use numpy for artifact arrays, fold assignment, and alert masks.
import numpy as np

# Import the pure A15b control helpers and limits.
from src.audits.ato_hybrid_control import (
    # Use the required A15b interpretation limits.
    CONTROL_LIMITS,
    # Refuse an existing one-shot control output.
    assert_control_output_absent,
    # Compute one scenario's matched-volume control counts.
    matched_volume_control_row,
    # Render markdown from JSON values only.
    render_control_markdown,
    # Sum per-scenario control rows.
    summarize_control_totals,
    # Verify exact reproduction of recorded LOSO counts.
    verify_loso_counts_gate,
)

# Import the frozen A15 guards, constants, and LOSO count helper.
from src.audits.ato_hybrid import (
    # Use the frozen scored ATO account count.
    EXPECTED_ATO_ACCOUNTS,
    # Use the frozen scored row count.
    EXPECTED_OOF_ROWS,
    # Use the frozen positive row count.
    EXPECTED_OOF_POSITIVES,
    # Use the frozen logistic threshold.
    FROZEN_THRESHOLD,
    # Use the frozen top-one-percent IF fraction.
    IF_TOP_FRACTION,
    # Verify aggregate-only output lists.
    assert_aggregates_only,
    # Validate and reproduce gate 1 on the OOF artifact.
    check_gate1,
    # Produce the exact A15 per-scenario LOSO counts.
    loso_scenario_counts,
    # Compute the per-fold q99 IF threshold.
    top_fraction_threshold,
    # Reject grouping columns from model features.
    assert_scenario_not_feature,
)

# Import the frozen Model B loader, splitter, and feature matrix builder.
from src.models.step01_load_training_tables import (
    # Build the float32 feature matrix from manifest columns.
    feature_matrix,
    # Load the frozen Model B frame and manifest order.
    load_model_b,
    # Split Model B windows without touching the test window object.
    split_model_b,
)

# Import the frozen IF helpers and recorded median application.
from src.models.isolation_forest_utils import (
    # Use the frozen seven Model B scenario names.
    MODEL_B_SCENARIOS,
    # Convert score_samples into anomaly scores.
    anomaly_scores,
    # Fit one unlabelled forest with frozen params.
    fit_isolation_forest,
    # Fill validation rows with recorded history medians.
    median_fill_recorded,
)

# Import frozen time folds and the frozen logistic pipeline factory.
from src.models.model_utils import (
    # Build the frozen C=0.1 logistic pipeline.
    logistic_factory,
    # Read a committed JSON file.
    load_json,
    # Reconstruct the frozen three expanding folds.
    time_ordered_folds,
)

# Import shared A15 artifact paths, hash guards, loader, and alignment helper.
from src.audits.step_run_ato_hybrid import (
    # Use the expected IF parameters.
    EXPECTED_IF_PARAMS,
    # Use the expected manifest feature count.
    EXPECTED_FEATURES,
    # Use the expected fold count.
    EXPECTED_FOLDS,
    # Use the expected Model A joblib hash.
    EXPECTED_MODEL_A_HASH,
    # Use the expected Model B IF joblib hash.
    EXPECTED_MODEL_B_IF_HASH,
    # Use the expected Model B logistic joblib hash.
    EXPECTED_MODEL_B_HASH,
    # Read the frozen Model B logistic selection path.
    MODEL_B_DEV_PATH,
    # Read the frozen Model B IF selection path.
    MODEL_B_IF_DEV_PATH,
    # Hash the frozen Model A joblib.
    MODEL_A_JOBLIB_PATH,
    # Hash the frozen Model B IF joblib.
    MODEL_B_IF_JOBLIB_PATH,
    # Hash the frozen Model B logistic joblib.
    MODEL_B_JOBLIB_PATH,
    # Read the required logistic OOF artifact path.
    OOF_SCORES_PATH,
    # Align validation rows with the OOF artifact and raw identities.
    align_validation_and_oof,
    # Require frozen hashes before work.
    assert_expected_hash,
    # Require frozen hashes unchanged after work.
    assert_hash_unchanged,
    # Load the required logistic OOF artifact.
    load_oof_artifact,
    # Resolve repository root paths.
    REPO_ROOT,
)

# Read the committed A15 aggregate raw JSON as the gate reference.
RECORDED_A15_RAW_PATH = REPO_ROOT / "docs" / "ato-hybrid-raw.json"

# Write the committed A15b aggregate JSON here.
CONTROL_RAW_PATH = REPO_ROOT / "docs" / "ato-hybrid-control-raw.json"

# Write the committed A15b markdown generated from that JSON here.
CONTROL_MD_PATH = REPO_ROOT / "docs" / "ato-hybrid-control.md"


# Re-run the exact A15 LOSO logic while retaining logistic scores and IF alerts for control rows.
def run_loso_with_control(
    validation_frame,
    x_logistic,
    x_if,
    alignment,
    artifact,
    logistic_params,
    if_params,
):
    # Read the scored-row mask.
    scored_mask = alignment["scored_mask"]
    # Read full labels for training-fold exclusions and scenario selection.
    frame_labels = alignment["frame_labels"]
    # Read full scenario strings for grouping only.
    scenarios_full = alignment["scenarios_full"]
    # Slice scored scenario strings for counts and control rows.
    scored_scenarios = scenarios_full[scored_mask]
    # Find unique positive-scenario names among scored labels.
    positive_scenarios = sorted(
        set(scored_scenarios[artifact["label"] == 1].tolist())
    )
    # Require the exact frozen seven scenarios.
    if set(positive_scenarios) != set(MODEL_B_SCENARIOS):
        # Report the scenario mismatch.
        raise RuntimeError(
            f"unexpected scored ATO scenarios: {positive_scenarios} vs {list(MODEL_B_SCENARIOS)}"
        )
    # Prepare recomputed A15 baseline count rows for the gate.
    baseline_rows = []
    # Prepare matched-volume control rows for the output.
    control_rows = []
    # Walk every held-out scenario once in deterministic order.
    for scenario in positive_scenarios:
        # Select all positive validation rows whose scenario is held out.
        held_out_positive = (frame_labels == 1) & (scenarios_full == scenario)
        # Allocate full LOSO logistic predictions for this held-out scenario.
        loso_logistic_full = np.full(len(validation_frame), np.nan, dtype=np.float64)
        # Allocate full LOSO IF alert flags for this held-out scenario.
        loso_if_alert_full = np.zeros(len(validation_frame), dtype=bool)
        # Walk the frozen expanding folds.
        for fold_number, (train_index, valid_index) in enumerate(
            time_ordered_folds(len(validation_frame)),
            start=1,
        ):
            # Read this fold's training indices as an integer array.
            train_array = np.asarray(train_index, dtype=np.int64)
            # Remove held-out positive scenario rows from this fold's training set.
            kept_train = train_array[~held_out_positive[train_array]]
            # Require a non-empty training fold.
            if len(kept_train) == 0:
                # Report the empty fold.
                raise RuntimeError(f"empty LOSO training fold {fold_number} for {scenario}")
            # Build training labels after scenario removal.
            y_train = frame_labels[kept_train]
            # Require both classes remain in the logistic training fold.
            if int(y_train.sum()) == 0 or int(y_train.sum()) == len(y_train):
                # Report the single-class fold.
                raise RuntimeError(f"single-class LOSO training fold {fold_number} for {scenario}")
            # Fit a fresh frozen logistic pipeline on kept training rows only.
            logistic_model = logistic_factory(logistic_params, y_train)
            # Train on raw-feature rows after exclusion.
            logistic_model.fit(x_logistic.iloc[kept_train], y_train)
            # Score this fold's validation rows.
            loso_logistic_full[np.asarray(valid_index, dtype=np.int64)] = logistic_model.predict_proba(
                x_logistic.iloc[valid_index]
            )[:, 1]
            # Fit a fresh unlabelled IF on kept training rows only.
            if_model = fit_isolation_forest(if_params, x_if.iloc[kept_train])
            # Score kept training rows for the per-fold q99 threshold.
            loso_train_if_scores = np.asarray(
                anomaly_scores(if_model, x_if.iloc[kept_train]),
                dtype=np.float64,
            )
            # Compute the inclusive fold q99 threshold.
            loso_threshold = top_fraction_threshold(
                loso_train_if_scores,
                fraction=IF_TOP_FRACTION,
            )
            # Score this fold's validation rows out-of-fold.
            loso_valid_if_scores = np.asarray(
                anomaly_scores(if_model, x_if.iloc[valid_index]),
                dtype=np.float64,
            )
            # Apply the inclusive training-derived threshold to validation rows.
            loso_if_alert_full[np.asarray(valid_index, dtype=np.int64)] = (
                loso_valid_if_scores >= loso_threshold
            )
        # Align LOSO logistic scores to scored OOF rows and require finite values.
        loso_logistic_scored = loso_logistic_full[scored_mask]
        # Require finite logistic predictions on all scored rows.
        if not np.isfinite(loso_logistic_scored).all():
            # Report the non-finite predictions.
            raise RuntimeError(f"non-finite LOSO logistic scores for {scenario}")
        # Build frozen-threshold logistic alert flags.
        loso_logistic_alerts = loso_logistic_scored >= FROZEN_THRESHOLD
        # Slice IF alert flags to scored rows.
        loso_if_alerts = loso_if_alert_full[scored_mask]
        # Recompute the exact A15 counts-only scenario row.
        baseline_rows.append(
            loso_scenario_counts(
                artifact["label"],
                artifact["account_id"],
                scored_scenarios,
                loso_logistic_alerts,
                loso_if_alerts,
                scenario,
            )
        )
        # Compute this scenario's matched-volume logistic control row.
        control_rows.append(
            matched_volume_control_row(
                artifact["label"],
                artifact["account_id"],
                scored_scenarios,
                loso_logistic_scored,
                loso_if_alerts,
                scenario,
                threshold=FROZEN_THRESHOLD,
            )
        )
    # Return recomputed baseline rows and matched-volume control rows.
    return baseline_rows, control_rows


# Build the committed aggregate control payload from computed blocks.
def build_control_payload(
    gate,
    control_rows,
    totals,
    hashes,
    runtime_seconds,
):
    # Return the aggregate payload in a fixed schema matching render_control_markdown.
    return {
        "spec": "docs/ato-hybrid-control.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "runtime_seconds": float(runtime_seconds),
        "method": {
            "oof_rows": EXPECTED_OOF_ROWS,
            "positives": EXPECTED_OOF_POSITIVES,
            "ato_accounts": EXPECTED_ATO_ACCOUNTS,
            "folds": EXPECTED_FOLDS,
            "logistic_threshold": float(FROZEN_THRESHOLD),
            "if_alert_rule": "score >= q99 of each fold's training-fold anomaly scores",
            "control_rule": "lowered logistic threshold matched to IF pooled alert volume per held-out scenario",
            "scenario_usage": "grouping only; never a model input",
        },
        "gate_loso_reproduction": dict(gate),
        "control_rows": list(control_rows),
        "totals": dict(totals),
        "hashes": dict(hashes),
        "limits": list(CONTROL_LIMITS),
    }


# Write one deterministic aggregate JSON file without NaN literals.
def _write_json(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Ensure the docs parent directory exists.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open the file as UTF-8 text.
    with target.open("w", encoding="utf-8") as handle:
        # Write readable deterministic JSON with no NaN literals.
        json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
        # End the file with a newline.
        handle.write("\n")


# Run the one-shot A15b matched-volume control and write the two committed outputs.
def main():
    # Start the runtime clock before any study work.
    started = time.perf_counter()
    # Refuse to overwrite an existing raw JSON before any work.
    assert_control_output_absent(CONTROL_RAW_PATH)
    # Refuse to overwrite an existing markdown file before any work.
    assert_control_output_absent(CONTROL_MD_PATH)
    # Require the committed A15 raw JSON gate reference before any fitting.
    if not RECORDED_A15_RAW_PATH.exists():
        # Report the missing gate reference.
        raise RuntimeError(f"required A15 gate reference is missing: {RECORDED_A15_RAW_PATH}")
    # Read the committed A15 aggregate payload.
    recorded_payload = load_json(RECORDED_A15_RAW_PATH)
    # Require the earlier logistic OOF artifact before any loading or fitting.
    if not OOF_SCORES_PATH.exists():
        # Report the missing required input artifact.
        raise RuntimeError(f"required input artifact is missing: {OOF_SCORES_PATH}")
    # Verify the frozen artifact hashes before any loading or fitting.
    hash_a_before = assert_expected_hash(MODEL_A_JOBLIB_PATH, EXPECTED_MODEL_A_HASH)
    # Verify the frozen logistic joblib hash.
    hash_b_before = assert_expected_hash(MODEL_B_JOBLIB_PATH, EXPECTED_MODEL_B_HASH)
    # Verify the frozen IF joblib hash.
    hash_if_before = assert_expected_hash(MODEL_B_IF_JOBLIB_PATH, EXPECTED_MODEL_B_IF_HASH)
    # Load the frozen logistic OOF artifact into memory.
    artifact = load_oof_artifact(OOF_SCORES_PATH)
    # Re-verify the frozen logistic OOF artifact before any LOSO refit.
    check_gate1(artifact["label"], artifact["score"], artifact["step"])
    # Read the frozen logistic selection JSON.
    logistic_selection = load_json(MODEL_B_DEV_PATH)
    # Read the frozen logistic params and require C=0.1.
    logistic_params = dict(logistic_selection["logistic"]["params"])
    # Refuse an unexpected penalty strength.
    if abs(float(logistic_params.get("C", 1.0)) - 0.1) > 1e-12:
        # Report the unexpected params.
        raise RuntimeError(f"unexpected Model B logistic params: {logistic_params}")
    # Read the frozen IF dev selection JSON.
    if_selection = load_json(MODEL_B_IF_DEV_PATH)
    # Read the frozen IF params.
    if_params = dict(if_selection["selected_params"])
    # Require the exact frozen IF params.
    if if_params != EXPECTED_IF_PARAMS:
        # Report the unexpected IF params.
        raise RuntimeError(f"unexpected Model B IF params: {if_params}")
    # Require IF fit to be unsupervised as recorded.
    if bool(if_selection.get("fit_uses_labels", True)):
        # Report the violated contract.
        raise RuntimeError("Model B IF dev selection unexpectedly uses labels for fitting")
    # Read the frozen median-fill values.
    median_fill_values = dict(if_selection["median_fill"])
    # Load the frozen Model B frame, manifest feature order, and manifest.
    frame, feature_columns, _manifest = load_model_b()
    # Split Model B windows without retaining or using the test window object.
    windows = split_model_b(frame)
    # Use only validation-window rows in frozen order.
    validation_frame = windows["validation"]
    # Read the manifest feature order.
    features = list(feature_columns)
    # Refuse scenario and label columns in the feature list.
    assert_scenario_not_feature(features)
    # Require the exact manifest feature count.
    if len(features) != EXPECTED_FEATURES:
        # Report the unexpected feature count.
        raise RuntimeError(f"unexpected Model B feature count: {len(features)}")
    # Require the IF selection features to match the manifest order.
    if list(if_selection.get("features", [])) != features:
        # Report the feature-list mismatch.
        raise RuntimeError("if_dev_selection features do not match loaded manifest")
    # Refuse scenario and label columns in the IF feature list too.
    assert_scenario_not_feature(if_selection.get("features", []))
    # Require the logistic selection features to match the manifest when recorded.
    if "features" in logistic_selection and list(logistic_selection["features"]) != features:
        # Report the feature-list mismatch.
        raise RuntimeError("dev_selection features do not match loaded manifest")
    # Require recorded medians for every feature.
    if set(median_fill_values) != set(features):
        # Report the median key mismatch.
        raise RuntimeError("recorded median_fill keys do not match manifest features")
    # Align validation rows, raw identities, fold ids, and artifact arrays.
    alignment = align_validation_and_oof(validation_frame, artifact)
    # Read the scored-row mask from alignment.
    scored_mask = alignment["scored_mask"]
    # Read scored labels from the validated artifact.
    scored_labels = artifact["label"]
    # Read scored account ids from the validated artifact.
    scored_accounts = artifact["account_id"]
    # Require the exact frozen scored ATO account count.
    scored_ato_accounts = int(len(set(scored_accounts[scored_labels == 1].tolist())))
    # Stop if the scored account denominator changed.
    if scored_ato_accounts != EXPECTED_ATO_ACCOUNTS:
        # Report the mismatch.
        raise RuntimeError(
            f"scored ATO account count mismatch: expected={EXPECTED_ATO_ACCOUNTS} actual={scored_ato_accounts}"
        )
    # Read scored scenario strings for grouping only.
    scored_scenarios = alignment["scenarios_full"][scored_mask]
    # Refuse blank scenario labels on scored positive rows.
    if bool((scored_scenarios[scored_labels == 1] == "").any()):
        # Report the missing scenario label.
        raise RuntimeError("scored positive rows are missing ato_scenario labels")
    # Refuse unexpected scenario labels on scored positives.
    if not set(scored_scenarios[scored_labels == 1].tolist()).issubset(set(MODEL_B_SCENARIOS)):
        # Report the unexpected labels.
        raise RuntimeError("scored positive rows contain unexpected ato_scenario labels")
    # Build the raw float32 logistic feature matrix from the manifest columns.
    x_logistic = feature_matrix(validation_frame, features)
    # Fill validation features with recorded history medians for IF only.
    validation_filled = median_fill_recorded(validation_frame, features, median_fill_values)
    # Build the float32 IF feature matrix from filled manifest columns.
    x_if = feature_matrix(validation_filled, features)
    # Re-run LOSO once and retain baseline counts plus matched-volume control rows.
    baseline_rows, control_rows = run_loso_with_control(
        validation_frame,
        x_logistic,
        x_if,
        alignment,
        artifact,
        logistic_params,
        if_params,
    )
    # GATE: require exact reproduction of all recorded A15 LOSO scenario counts.
    gate = verify_loso_counts_gate(baseline_rows, recorded_payload)
    # Record the committed gate reference path.
    gate["source"] = RECORDED_A15_RAW_PATH.relative_to(REPO_ROOT).as_posix()
    # Require exactly the frozen seven scenarios to have been checked.
    if int(gate["scenarios_checked"]) != int(len(MODEL_B_SCENARIOS)):
        # Report the scenario-count mismatch.
        raise RuntimeError(
            f"LOSO gate scenario count mismatch: expected={len(MODEL_B_SCENARIOS)} actual={gate['scenarios_checked']}"
        )
    # Sum the seven control rows into the totals block.
    totals = summarize_control_totals(control_rows)
    # Re-hash frozen artifacts after fitting and require unchanged bytes.
    hash_a_after = assert_hash_unchanged(MODEL_A_JOBLIB_PATH, hash_a_before)
    # Re-hash the logistic joblib.
    hash_b_after = assert_hash_unchanged(MODEL_B_JOBLIB_PATH, hash_b_before)
    # Re-hash the IF joblib.
    hash_if_after = assert_hash_unchanged(MODEL_B_IF_JOBLIB_PATH, hash_if_before)
    # Build before/after/expected hash blocks.
    hashes = {
        "model_a_xgboost": {
            "path": MODEL_A_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_a_before,
            "after": hash_a_after,
            "expected": EXPECTED_MODEL_A_HASH,
            "unchanged": bool(hash_a_before == hash_a_after and hash_a_after == EXPECTED_MODEL_A_HASH),
        },
        "model_b_logistic": {
            "path": MODEL_B_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_b_before,
            "after": hash_b_after,
            "expected": EXPECTED_MODEL_B_HASH,
            "unchanged": bool(hash_b_before == hash_b_after and hash_b_after == EXPECTED_MODEL_B_HASH),
        },
        "model_b_isolation_forest": {
            "path": MODEL_B_IF_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_if_before,
            "after": hash_if_after,
            "expected": EXPECTED_MODEL_B_IF_HASH,
            "unchanged": bool(hash_if_before == hash_if_after and hash_if_after == EXPECTED_MODEL_B_IF_HASH),
        },
    }
    # Compute final runtime seconds.
    runtime_seconds = float(time.perf_counter() - started)
    # Build the committed aggregate payload.
    payload = build_control_payload(
        gate,
        control_rows,
        totals,
        hashes,
        runtime_seconds,
    )
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(CONTROL_RAW_PATH, payload)
    # Read the JSON back so markdown is generated from the written file.
    reloaded = load_json(CONTROL_RAW_PATH)
    # Render markdown from the reloaded JSON values only.
    markdown = render_control_markdown(reloaded)
    # Write the committed markdown document.
    CONTROL_MD_PATH.write_text(markdown, encoding="utf-8")
    # Print the gate result for the run log.
    print(
        f"[AtoHybridControl] gate passed={gate['passed']} exact_match={gate['exact_match']} "
        f"scenarios_checked={gate['scenarios_checked']}"
    )
    # Print the totals for the run log.
    print(
        f"[AtoHybridControl] totals scored={totals['scored_ato_accounts']} "
        f"logistic={totals['logistic_caught']} if={totals['isolation_forest_caught']} "
        f"control={totals['control_caught']} volume={totals['volume_used']}"
    )
    # Print the committed output paths and runtime.
    print(f"[AtoHybridControl] wrote {CONTROL_RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path.
    print(f"[AtoHybridControl] wrote {CONTROL_MD_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the runtime seconds.
    print(f"[AtoHybridControl] runtime_seconds={runtime_seconds:.3f}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot A15b control pass.
    main()
