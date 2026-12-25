# Purpose: Run the A16 one-shot volume-capped Isolation Forest watchdog study with q99 gates, preregistered grid, and guarded outputs.
# Inputs: Required Model B logistic OOF npz, frozen Model B feature tables, selections, raw validation identities, frozen joblib hashes, and docs/ato-hybrid-raw.json only; never test steps 1057-1560.
# Outputs: Committed docs/ato-watchdog-raw.json and docs/ato-watchdog.md generated from that JSON; every row-level array stays in memory.
# How to run: .venv\Scripts\python.exe -m src.audits.step_run_watchdog
# Used by: the A16 ato-watchdog one-shot run; all results are descriptive and frozen joblibs are hashed but never loaded or written.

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

# Import the pure A16 watchdog helpers and fixed grid controls.
from src.audits.ato_watchdog import (
    # Use the frozen q99/q99.5/q99.8/q99.9 grid in order.
    WATCHDOG_GRID,
    # Use the required interpretation limits.
    WATCHDOG_LIMITS,
    # Use the frozen q99 reference level label.
    WATCHDOG_REFERENCE_LEVEL,
    # Use the frozen 0.30% target IF actual alert rate.
    WATCHDOG_TARGET_IF_RATE,
    # Refuse an existing one-shot watchdog output.
    assert_watchdog_output_absent,
    # Build one flat aggregate grid-level record.
    build_level_record,
    # Compute all per-fold training cut scores for the fixed grid.
    compute_grid_thresholds,
    # Compute LOSO scenario rows for one grid level.
    loso_rows_for_level,
    # Render markdown from JSON values only.
    render_watchdog_markdown,
    # Choose the grid level closest to 0.30% by pooled IF volume only.
    select_if_alert_level,
    # Require exact q99 reproduction of Study A and LOSO counts.
    verify_q99_reference_gate,
)

# Import the frozen A15 guards, constants, and pure Study A summary helper.
from src.audits.ato_hybrid import (
    # Use the frozen scored ATO account count.
    EXPECTED_ATO_ACCOUNTS,
    # Use the frozen scored row count.
    EXPECTED_OOF_ROWS,
    # Use the frozen positive row count.
    EXPECTED_OOF_POSITIVES,
    # Use the frozen logistic threshold.
    FROZEN_THRESHOLD,
    # Verify aggregate-only output lists.
    assert_aggregates_only,
    # Reject any forbidden test step.
    assert_no_test_steps,
    # Reject grouping columns from model features.
    assert_scenario_not_feature,
    # Validate and reproduce gate 1 on the OOF artifact.
    check_gate1,
    # Compute Study A logistic/IF/union/R2 counts for each grid level.
    study_a_summary,
)

# Import the frozen Model B loader, splitter, and feature matrix builder.
from src.models.step01_load_training_tables import (
    # Build the float32 feature matrix from manifest columns.
    feature_matrix,
    # Load the frozen Model B frame and manifest order.
    load_model_b,
    # Split Model B windows without using the test window object.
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

# Write the committed A16 aggregate JSON here.
WATCHDOG_RAW_PATH = REPO_ROOT / "docs" / "ato-watchdog-raw.json"

# Write the committed A16 markdown generated from that JSON here.
WATCHDOG_MD_PATH = REPO_ROOT / "docs" / "ato-watchdog.md"


# Fit the three pooled Study A IF folds and compute all fixed-grid cut scores.
def run_study_a_if_grid(x_if, if_params):
    # Allocate full NaN IF scores for all validation rows.
    if_scores_full = np.full(len(x_if), np.nan, dtype=np.float64)
    # Store training-fold anomaly scores by fold id for grid quantiles.
    train_scores_by_fold = {}
    # Walk the frozen expanding folds in order.
    for fold_number, (train_index, valid_index) in enumerate(
        time_ordered_folds(len(x_if)),
        start=1,
    ):
        # Slice this fold's training feature rows only.
        x_train = x_if.iloc[train_index]
        # Slice this fold's validation feature rows only.
        x_valid = x_if.iloc[valid_index]
        # Fit a fresh unlabelled forest on training-fold rows only.
        model = fit_isolation_forest(if_params, x_train)
        # Score training-fold rows with the fitted forest.
        train_scores = np.asarray(anomaly_scores(model, x_train), dtype=np.float64)
        # Require finite training scores before quantile thresholds.
        if not np.isfinite(train_scores).all():
            # Report the non-finite training scores.
            raise RuntimeError(f"non-finite training IF scores in fold {fold_number}")
        # Score validation-fold rows out-of-fold.
        valid_scores = np.asarray(anomaly_scores(model, x_valid), dtype=np.float64)
        # Require finite validation scores before storing.
        if not np.isfinite(valid_scores).all():
            # Report the non-finite validation scores.
            raise RuntimeError(f"non-finite validation IF scores in fold {fold_number}")
        # Store validation-fold scores at their row positions.
        if_scores_full[np.asarray(valid_index, dtype=np.int64)] = valid_scores
        # Keep training-fold scores for every preregistered grid cut score.
        train_scores_by_fold[int(fold_number)] = train_scores
    # Compute all grid thresholds from the three training folds.
    thresholds_by_level = compute_grid_thresholds(train_scores_by_fold)
    # Return scores and thresholds for Study A and gate checks.
    return {
        "scores_full": if_scores_full,
        "thresholds_by_level": thresholds_by_level,
    }


# Run all seven LOSO scenario refits once and compute rows for every grid level.
def run_loso_watchdog(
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
    # Slice scored scenario strings for grouping counts.
    scored_scenarios = scenarios_full[scored_mask]
    # Read scored fold ids for applying per-fold IF thresholds.
    scored_folds = artifact["fold_id"]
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
    # Require scored folds to cover all frozen folds.
    if set(scored_folds.tolist()) != set(range(1, EXPECTED_FOLDS + 1)):
        # Report the unexpected scored fold ids.
        raise RuntimeError(
            f"unexpected scored fold ids: {sorted(set(scored_folds.tolist()))}"
        )
    # Preserve the fixed grid level order.
    level_labels = [str(level) for level, _fraction in WATCHDOG_GRID]
    # Prepare one scenario-row list per grid level.
    rows_by_level = {level: [] for level in level_labels}
    # Walk every held-out scenario once in deterministic order.
    for scenario in positive_scenarios:
        # Select all positive validation rows whose scenario is held out.
        held_out_positive = (frame_labels == 1) & (scenarios_full == scenario)
        # Allocate full LOSO logistic predictions for this held-out scenario.
        loso_logistic_full = np.full(len(validation_frame), np.nan, dtype=np.float64)
        # Allocate full LOSO IF scores for this held-out scenario.
        loso_if_full = np.full(len(validation_frame), np.nan, dtype=np.float64)
        # Store this scenario fold's training IF scores for grid thresholds.
        train_if_by_fold = {}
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
                raise RuntimeError(
                    f"empty LOSO training fold {fold_number} for {scenario}"
                )
            # Build training labels after scenario removal.
            y_train = frame_labels[kept_train]
            # Require both classes remain in the logistic training fold.
            if int(y_train.sum()) == 0 or int(y_train.sum()) == len(y_train):
                # Report the single-class fold.
                raise RuntimeError(
                    f"single-class LOSO training fold {fold_number} for {scenario}"
                )
            # Fit a fresh frozen logistic pipeline on kept training rows only.
            logistic_model = logistic_factory(logistic_params, y_train)
            # Train on raw-feature rows after exclusion.
            logistic_model.fit(x_logistic.iloc[kept_train], y_train)
            # Score this fold's validation rows.
            loso_logistic_full[np.asarray(valid_index, dtype=np.int64)] = (
                logistic_model.predict_proba(x_logistic.iloc[valid_index])[:, 1]
            )
            # Fit a fresh unlabelled IF on kept training rows only.
            if_model = fit_isolation_forest(if_params, x_if.iloc[kept_train])
            # Score kept training rows for this fold's grid thresholds.
            train_if_scores = np.asarray(
                anomaly_scores(if_model, x_if.iloc[kept_train]),
                dtype=np.float64,
            )
            # Require finite training-fold IF scores.
            if not np.isfinite(train_if_scores).all():
                # Report the non-finite scores.
                raise RuntimeError(
                    f"non-finite LOSO training IF scores for {scenario} fold {fold_number}"
                )
            # Score this fold's validation rows out-of-fold.
            valid_if_scores = np.asarray(
                anomaly_scores(if_model, x_if.iloc[valid_index]),
                dtype=np.float64,
            )
            # Require finite validation-fold IF scores.
            if not np.isfinite(valid_if_scores).all():
                # Report the non-finite scores.
                raise RuntimeError(
                    f"non-finite LOSO validation IF scores for {scenario} fold {fold_number}"
                )
            # Store validation-fold IF scores at their row positions.
            loso_if_full[np.asarray(valid_index, dtype=np.int64)] = valid_if_scores
            # Keep training-fold scores for every preregistered grid cut score.
            train_if_by_fold[int(fold_number)] = train_if_scores
        # Align LOSO logistic predictions to scored OOF rows.
        loso_logistic_scored = loso_logistic_full[scored_mask]
        # Require finite logistic predictions on all scored rows.
        if not np.isfinite(loso_logistic_scored).all():
            # Report the non-finite predictions.
            raise RuntimeError(f"non-finite LOSO logistic scores for {scenario}")
        # Align LOSO IF scores to scored OOF rows.
        loso_if_scored = loso_if_full[scored_mask]
        # Require finite IF scores on all scored rows.
        if not np.isfinite(loso_if_scored).all():
            # Report the non-finite scores.
            raise RuntimeError(f"non-finite LOSO IF scores for {scenario}")
        # Compute all grid thresholds for this scenario's three refits.
        scenario_thresholds = compute_grid_thresholds(train_if_by_fold)
        # Compute this scenario's row for every fixed grid level.
        for level in level_labels:
            # Read this level's per-fold cut scores for the scenario run.
            fold_thresholds = scenario_thresholds[level]
            # Build one scenario row using the shared helpers.
            scenario_rows = loso_rows_for_level(
                artifact["label"],
                artifact["account_id"],
                scored_scenarios,
                loso_logistic_scored,
                loso_if_scored,
                scored_folds,
                fold_thresholds,
                [scenario],
                threshold=FROZEN_THRESHOLD,
            )
            # Append the single scenario row to this level's ordered list.
            rows_by_level[level].extend(scenario_rows)
    # Require every level to contain all seven scenarios.
    for level in level_labels:
        # Check the scenario row count.
        if len(rows_by_level[level]) != len(MODEL_B_SCENARIOS):
            # Report the incomplete scenario rows.
            raise RuntimeError(
                f"incomplete LOSO rows for level {level}: "
                f"expected={len(MODEL_B_SCENARIOS)} actual={len(rows_by_level[level])}"
            )
    # Return rows keyed by grid level.
    return rows_by_level


# Build the committed aggregate selection record for the chosen level.
def build_selection_record(chosen_level, levels_by_name):
    # Require the chosen level to exist in the built grid records.
    if chosen_level not in levels_by_name:
        # Report the missing chosen level.
        raise RuntimeError(f"chosen level is missing from built records: {chosen_level}")
    # Read the chosen record once.
    chosen = levels_by_name[chosen_level]
    # Read its pooled IF actual alert rate.
    rate = float(chosen["pooled_if_alert_rate"])
    # Read its pooled IF actual alert volume.
    volume = int(chosen["pooled_if_alert_volume"])
    # Return the volume-only selection summary.
    return {
        "level": str(chosen_level),
        "pooled_if_alert_rate": rate,
        "pooled_if_alert_volume": volume,
        "target_if_alert_rate": float(WATCHDOG_TARGET_IF_RATE),
        "abs_diff": abs(rate - float(WATCHDOG_TARGET_IF_RATE)),
        "rule": "closest pooled IF actual alert rate to 0.30% of events; volume only",
    }


# Build the committed aggregate watchdog payload from computed blocks.
def build_watchdog_payload(
    gate1,
    gate2,
    chosen_level,
    selection,
    grid_levels,
    hashes,
    if_params,
    features_count,
    runtime_seconds,
):
    # Return the aggregate payload in a fixed schema matching render_watchdog_markdown.
    return {
        "spec": "docs/ato-watchdog.md",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "descriptive_only": True,
        "runtime_seconds": float(runtime_seconds),
        "method": {
            "oof_rows": EXPECTED_OOF_ROWS,
            "positives": EXPECTED_OOF_POSITIVES,
            "ato_accounts": EXPECTED_ATO_ACCOUNTS,
            "folds": EXPECTED_FOLDS,
            "logistic_threshold": float(FROZEN_THRESHOLD),
            "if_params": dict(if_params),
            "if_features": int(features_count),
            "if_alert_grid": "q99, q99.5, q99.8, q99.9 on each fold's training-fold anomaly scores",
            "target_if_alert_rate": float(WATCHDOG_TARGET_IF_RATE),
            "selection_rule": "closest pooled IF actual alert rate over the 3 scored folds to 0.30% of events; chosen by volume only, never by accounts caught",
            "matched_volume_control_rule": "lowered logistic threshold matched to union pooled alert volume",
            "scenario_usage": "grouping only; never a model input",
        },
        "gate_1_logistic_oof": dict(gate1),
        "gate_2_q99_reference": dict(gate2),
        "chosen_level": str(chosen_level),
        "selection": dict(selection),
        "grid_levels": list(grid_levels),
        "hashes": dict(hashes),
        "limits": list(WATCHDOG_LIMITS),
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


# Run the one-shot A16 watchdog study and write the two committed outputs.
def main():
    # Start the runtime clock before any study work.
    started = time.perf_counter()
    # Refuse to overwrite an existing raw JSON before any work.
    assert_watchdog_output_absent(WATCHDOG_RAW_PATH)
    # Refuse to overwrite an existing markdown file before any work.
    assert_watchdog_output_absent(WATCHDOG_MD_PATH)
    # Require the committed A15 raw JSON gate reference before any fitting.
    if not RECORDED_A15_RAW_PATH.exists():
        # Report the missing gate reference.
        raise RuntimeError(
            f"required A15 gate reference is missing: {RECORDED_A15_RAW_PATH}"
        )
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
    # GATE 1: validate the logistic OOF artifact before any IF fitting or metrics.
    gate1 = check_gate1(
        artifact["label"],
        artifact["score"],
        artifact["step"],
    )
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
    # Split Model B windows without using the test window object.
    windows = split_model_b(frame)
    # Use only validation-window rows in frozen order.
    validation_frame = windows["validation"]
    # Explicitly refuse any Model B test-window step before feature building.
    assert_no_test_steps(validation_frame["step"].to_numpy(dtype=np.int64))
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
    # Read scored fold ids from the validated artifact.
    scored_folds = artifact["fold_id"]
    # Require the exact frozen scored ATO account count.
    scored_ato_accounts = int(
        len(set(scored_accounts[scored_labels == 1].tolist()))
    )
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
    if not set(scored_scenarios[scored_labels == 1].tolist()).issubset(
        set(MODEL_B_SCENARIOS)
    ):
        # Report the unexpected labels.
        raise RuntimeError(
            "scored positive rows contain unexpected ato_scenario labels"
        )
    # Build the raw float32 logistic feature matrix from the manifest columns.
    x_logistic = feature_matrix(validation_frame, features)
    # Fill validation features with recorded history medians for IF only.
    validation_filled = median_fill_recorded(
        validation_frame,
        features,
        median_fill_values,
    )
    # Build the float32 IF feature matrix from filled manifest columns.
    x_if = feature_matrix(validation_filled, features)
    # Fit the pooled Study A IF folds and compute every grid cut score.
    study_a_if = run_study_a_if_grid(x_if, if_params)
    # Slice IF scores to the scored OOF rows.
    if_scores_scored = study_a_if["scores_full"][scored_mask]
    # Require finite IF scores for every scored row.
    if not np.isfinite(if_scores_scored).all():
        # Report the non-finite scored IF scores.
        raise RuntimeError("non-finite regenerated IF OOF scores")
    # Read all training-fold grid thresholds.
    thresholds_by_level = study_a_if["thresholds_by_level"]
    # Prepare Study A records keyed by level label.
    study_a_by_level = {}
    # Compute Study A pooled rules and matched-volume controls for every level.
    for level, _fraction in WATCHDOG_GRID:
        # Use the exact grid level label.
        label = str(level)
        # Compute Study A with the frozen pure helper.
        study_a_by_level[label] = study_a_summary(
            scored_labels,
            scored_accounts,
            scored_folds,
            artifact["score"],
            if_scores_scored,
            threshold=FROZEN_THRESHOLD,
            if_fold_thresholds=thresholds_by_level[label],
        )
    # Run the seven LOSO refits once and compute rows for every grid level.
    loso_rows_by_level = run_loso_watchdog(
        validation_frame,
        x_logistic,
        x_if,
        alignment,
        artifact,
        logistic_params,
        if_params,
    )
    # Build volume-only selection candidates from Study A pooled IF rates.
    selection_candidates = []
    # Walk each fixed grid level in order.
    for level, _fraction in WATCHDOG_GRID:
        # Read the level label.
        label = str(level)
        # Read the IF rule block.
        if_rule = study_a_by_level[label]["rules"]["isolation_forest"]
        # Append only the pooled rate and volume fields used for selection.
        selection_candidates.append(
            {
                "level": label,
                "pooled_if_alert_rate": float(if_rule["alert_rate"]),
                "pooled_if_alert_volume": int(if_rule["alert_volume"]),
            }
        )
    # Choose the closest pooled IF actual alert rate to 0.30%.
    chosen_level = select_if_alert_level(selection_candidates)
    # Build flat aggregate output records for every grid level.
    grid_levels = []
    # Index records by level for gates and selection.
    levels_by_name = {}
    # Walk each fixed grid level in order.
    for level, fraction in WATCHDOG_GRID:
        # Read the level label.
        label = str(level)
        # Build one flat level record from Study A, thresholds, and LOSO rows.
        record = build_level_record(
            label,
            float(fraction),
            thresholds_by_level[label],
            study_a_by_level[label],
            loso_rows_by_level[label],
        )
        # Append the record in preregistered order.
        grid_levels.append(record)
        # Index the record by its label.
        levels_by_name[label] = record
    # GATE 2: require q99 exact reproduction of A15 Study A and LOSO counts.
    q99_record = levels_by_name[WATCHDOG_REFERENCE_LEVEL]
    # Validate the reference level and stop immediately on any mismatch.
    gate2 = verify_q99_reference_gate(q99_record, recorded_payload)
    # Require the exact seven scenarios to have been checked.
    if int(gate2["loso_scenarios_checked"]) != int(len(MODEL_B_SCENARIOS)):
        # Report the scenario-count mismatch.
        raise RuntimeError(
            f"q99 gate scenario count mismatch: expected={len(MODEL_B_SCENARIOS)} "
            f"actual={gate2['loso_scenarios_checked']}"
        )
    # Build the chosen-level selection record.
    selection = build_selection_record(chosen_level, levels_by_name)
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
            "unchanged": bool(
                hash_a_before == hash_a_after
                and hash_a_after == EXPECTED_MODEL_A_HASH
            ),
        },
        "model_b_logistic": {
            "path": MODEL_B_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_b_before,
            "after": hash_b_after,
            "expected": EXPECTED_MODEL_B_HASH,
            "unchanged": bool(
                hash_b_before == hash_b_after
                and hash_b_after == EXPECTED_MODEL_B_HASH
            ),
        },
        "model_b_isolation_forest": {
            "path": MODEL_B_IF_JOBLIB_PATH.relative_to(REPO_ROOT).as_posix(),
            "before": hash_if_before,
            "after": hash_if_after,
            "expected": EXPECTED_MODEL_B_IF_HASH,
            "unchanged": bool(
                hash_if_before == hash_if_after
                and hash_if_after == EXPECTED_MODEL_B_IF_HASH
            ),
        },
    }
    # Compute final runtime seconds.
    runtime_seconds = float(time.perf_counter() - started)
    # Build the committed aggregate payload.
    payload = build_watchdog_payload(
        gate1,
        gate2,
        chosen_level,
        selection,
        grid_levels,
        hashes,
        if_params,
        len(features),
        runtime_seconds,
    )
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(WATCHDOG_RAW_PATH, payload)
    # Read the JSON back so markdown is generated from the written file.
    reloaded = load_json(WATCHDOG_RAW_PATH)
    # Render markdown from the reloaded JSON values only.
    markdown = render_watchdog_markdown(reloaded)
    # Write the committed markdown document.
    WATCHDOG_MD_PATH.write_text(markdown, encoding="utf-8")
    # Print gate 1 result for the run log.
    print(
        f"[AtoWatchdog] gate1 passed={gate1['passed']} "
        f"pr_auc={gate1['recomputed_pr_auc']:.12g} tp={gate1['threshold_tp']} "
        f"fp={gate1['threshold_fp']}"
    )
    # Print gate 2 result for the run log.
    print(
        f"[AtoWatchdog] gate2 passed={gate2['passed']} exact_match={gate2['exact_match']} "
        f"scenarios_checked={gate2['loso_scenarios_checked']} "
        f"if_accounts={gate2['if_accounts_caught']} if_alerts={gate2['if_alert_volume']} "
        f"union_accounts={gate2['union_accounts_caught']} union_alerts={gate2['union_alert_volume']}"
    )
    # Print the chosen level and fold cut scores for the run log.
    print(
        f"[AtoWatchdog] chosen_level={chosen_level} "
        f"pooled_if_rate={selection['pooled_if_alert_rate']:.6f} "
        f"pooled_if_volume={selection['pooled_if_alert_volume']} "
        f"abs_diff={selection['abs_diff']:.6f}"
    )
    # Print each chosen fold training cut score.
    for fold in levels_by_name[chosen_level]["fold_training_thresholds"]:
        # Print the fold id and cut score.
        print(
            f"[AtoWatchdog] chosen_fold={fold['fold_id']} "
            f"cut_score={fold['threshold']:.12g}"
        )
    # Print each grid level summary for the run log.
    for record in grid_levels:
        # Print compact counts for this level.
        print(
            f"[AtoWatchdog] level={record['level']} "
            f"if_rate={record['pooled_if_alert_rate']:.6f} "
            f"if_volume={record['pooled_if_alert_volume']} "
            f"if_caught={record['if_accounts_caught']} "
            f"extras={record['if_only_extra_accounts']} "
            f"union_caught={record['union_accounts_caught']} "
            f"union_alerts={record['union_alert_volume']} "
            f"control_caught={record['matched_volume_control_accounts_caught']} "
            f"loso_if={record['loso_totals']['isolation_forest_caught']} "
            f"loso_control={record['loso_totals']['control_caught']} "
            f"loso_union={record['loso_totals']['union_caught']}"
        )
    # Print the committed output paths.
    print(
        f"[AtoWatchdog] wrote {WATCHDOG_RAW_PATH.relative_to(REPO_ROOT).as_posix()}"
    )
    # Print the markdown path.
    print(
        f"[AtoWatchdog] wrote {WATCHDOG_MD_PATH.relative_to(REPO_ROOT).as_posix()}"
    )
    # Print the runtime seconds.
    print(f"[AtoWatchdog] runtime_seconds={runtime_seconds:.3f}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot A16 watchdog pass.
    main()
