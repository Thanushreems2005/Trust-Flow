# Purpose: Run the A15 one-shot hybrid logistic + Isolation Forest study with gates, Study A/R2, Study B LOSO, and guarded outputs.
# Inputs: Required Model B logistic OOF npz, frozen Model B feature tables, if/dev selections, raw validation identities, and frozen joblib hashes only; never test steps 1057-1560.
# Outputs: Committed docs/ato-hybrid-raw.json and docs/ato-hybrid.md generated from that JSON; every row-level array stays in memory.
# How to run: .venv\Scripts\python.exe -m src.audits.step_run_ato_hybrid
# Used by: the A15 ato-hybrid one-shot run; all results are descriptive and frozen joblibs are hashed but never loaded or written.

# Record UTC timestamps in the aggregate JSON.
from datetime import datetime, timezone

# Compute SHA-256 digests for frozen artifact guards.
import hashlib

# Read and write committed aggregate JSON deterministically.
import json

# Resolve repository paths from this file location.
from pathlib import Path

# Measure the single study runtime.
import time

# Use numpy for artifact arrays, fold assignment, and alert masks.
import numpy as np

# Compute the IF OOF PR-AUC for gate 2 reporting.
from sklearn.metrics import average_precision_score

# Import the pure A15 helpers and frozen study controls.
from src.audits.ato_hybrid import (
    # Use the frozen ato-account count guard.
    EXPECTED_ATO_ACCOUNTS,
    # Use the frozen FP gate.
    EXPECTED_OOF_FP,
    # Use the frozen positives gate.
    EXPECTED_OOF_POSITIVES,
    # Use the frozen rows gate.
    EXPECTED_OOF_ROWS,
    # Use the frozen step range gate.
    EXPECTED_OOF_STEPS,
    # Use the frozen TP gate.
    EXPECTED_OOF_TP,
    # Use the frozen logistic threshold.
    FROZEN_THRESHOLD,
    # Use the frozen top-one-percent IF fraction.
    IF_TOP_FRACTION,
    # Use the required interpretation limits.
    LIMITS,
    # Use the frozen recorded logistic PR-AUC.
    RECORDED_OOF_PR_AUC,
    # Use the frozen test-window guard bounds.
    MODEL_B_TEST_RANGE,
    # Verify aggregate-only output lists.
    assert_aggregates_only,
    # Reject any forbidden test step.
    assert_no_test_steps,
    # Refuse an existing one-shot output.
    assert_output_absent,
    # Reject grouping columns from model features.
    assert_scenario_not_feature,
    # Validate and summarize gate 1.
    check_gate1,
    # Validate/report gate 2 scheme.
    check_if_gate,
    # Produce per-scenario Study B counts.
    loso_scenario_counts,
    # Render markdown from JSON values only.
    render_markdown,
    # Compute Study A rules and the R2 control.
    study_a_summary,
    # Compute the per-fold q99 IF threshold.
    top_fraction_threshold,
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

# Import the frozen IF helpers and recorded medians application.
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

# Import raw validation identity helpers for deterministic account-id alignment.
from src.policy.step_run_ato_policy import (
    # Encode raw nameOrig values into sorted integer ids.
    encode_account_ids,
    # Read bounded raw validation rows only.
    _load_raw_validation_rows,
)

# Resolve the repository root as two levels above src/audits/step_run_ato_hybrid.py.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Read the frozen Model B logistic selection and params here.
MODEL_B_DEV_PATH = REPO_ROOT / "models" / "model_b" / "dev_selection.json"

# Read the frozen Model B IF selection, medians, params, and recorded PR-AUC here.
MODEL_B_IF_DEV_PATH = REPO_ROOT / "models" / "model_b" / "if_dev_selection.json"

# Hash the frozen Model A XGBoost joblib before and after.
MODEL_A_JOBLIB_PATH = REPO_ROOT / "models" / "model_a" / "final_xgboost.joblib"

# Hash the frozen Model B logistic joblib before and after.
MODEL_B_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "final_logistic.joblib"

# Hash the frozen Model B Isolation Forest joblib before and after.
MODEL_B_IF_JOBLIB_PATH = REPO_ROOT / "models" / "model_b" / "if_final.joblib"

# Require the earlier A11 OOF artifact as a read-only input.
OOF_SCORES_PATH = REPO_ROOT / "artifacts" / "ato_policy" / "oof_scores_model_b_logistic.npz"

# Write the committed aggregate JSON here.
RAW_PATH = REPO_ROOT / "docs" / "ato-hybrid-raw.json"

# Write the committed markdown generated from that JSON here.
MD_PATH = REPO_ROOT / "docs" / "ato-hybrid.md"

# Freeze the expected Model A joblib SHA-256 digest from earlier phases.
EXPECTED_MODEL_A_HASH = "cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09"

# Freeze the expected Model B logistic joblib SHA-256 digest from earlier phases.
EXPECTED_MODEL_B_HASH = "617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2"

# Freeze the expected Model B IF joblib SHA-256 digest from earlier phases.
EXPECTED_MODEL_B_IF_HASH = "d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d"

# Freeze the expected IF parameters from if_dev_selection.json.
EXPECTED_IF_PARAMS = {"n_estimators": 300, "max_samples": 2048}

# Freeze the expected number of manifest features.
EXPECTED_FEATURES = 35

# Freeze the expected number of scored time folds.
EXPECTED_FOLDS = 3

# Freeze the expected scored rows per fold.
EXPECTED_ROWS_PER_FOLD = 36672


# Compute the SHA-256 hex digest of one artifact.
def sha256_file(path):
    # Hash the unchanged file bytes.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Require an artifact to match its preregistered frozen digest before work.
def assert_expected_hash(path, expected):
    # Compute the observed digest.
    observed = sha256_file(path)
    # Stop on any mismatch before loading or fitting.
    if observed.lower() != str(expected).lower():
        # Report the path and both digests.
        raise RuntimeError(
            f"frozen hash mismatch for {path}: expected={expected.lower()} actual={observed}"
        )
    # Return the verified digest.
    return observed


# Re-hash one artifact after work and require unchanged bytes.
def assert_hash_unchanged(path, before):
    # Compute the after digest.
    after = sha256_file(path)
    # Stop when the artifact bytes changed during the study.
    if after != before:
        # Report both digests.
        raise RuntimeError(f"{path} changed during ato hybrid: {before} -> {after}")
    # Return the matching after digest.
    return after


# Load the required logistic OOF artifact into memory without writing anything.
def load_oof_artifact(path=OOF_SCORES_PATH):
    # Require the input artifact to exist before opening it.
    if not Path(path).exists():
        # Report the missing required artifact.
        raise RuntimeError(f"required input artifact is missing: {path}")
    # Open the npz archive without object payloads.
    with np.load(Path(path), allow_pickle=False) as archive:
        # Read the available array names.
        available = set(archive.files)
        # Freeze the exact required keys for alignment and guards.
        required = {"score", "label", "step", "event_sequence", "account_id", "fold_id"}
        # Stop when any required array is absent.
        if not required.issubset(available):
            # Report the missing arrays.
            raise RuntimeError(f"OOF artifact is missing keys: {sorted(required - available)}")
        # Read finite floats as float64.
        scores = np.asarray(archive["score"], dtype=np.float64)
        # Read binary labels as int64.
        labels = np.asarray(archive["label"], dtype=np.int64)
        # Read step numbers as int64.
        steps = np.asarray(archive["step"], dtype=np.int64)
        # Read event keys as int64.
        events = np.asarray(archive["event_sequence"], dtype=np.int64)
        # Read integer account ids as int64.
        accounts = np.asarray(archive["account_id"], dtype=np.int64)
        # Read fold ids as int64.
        folds = np.asarray(archive["fold_id"], dtype=np.int64)
    # Require every array to be one-dimensional.
    if not (scores.ndim == labels.ndim == steps.ndim == events.ndim == accounts.ndim == folds.ndim == 1):
        # Report the shape problem.
        raise RuntimeError("OOF artifact arrays must be one-dimensional")
    # Require equal row counts across every array.
    if not (len(scores) == len(labels) == len(steps) == len(events) == len(accounts) == len(folds)):
        # Report the alignment mismatch.
        raise RuntimeError("OOF artifact arrays are not aligned")
    # Refuse non-finite scores before any gate or metric uses them.
    if not np.isfinite(scores).all():
        # Report the non-finite score problem.
        raise RuntimeError("OOF artifact scores contain non-finite values")
    # Return the six aligned arrays in memory.
    return {
        "score": scores,
        "label": labels,
        "step": steps,
        "event_sequence": events,
        "account_id": accounts,
        "fold_id": folds,
    }


# Build fold ids for every validation row from the frozen expanding folds.
def validation_fold_ids(row_count):
    # Allocate zero fold ids for all validation rows.
    fold_ids = np.zeros(int(row_count), dtype=np.int64)
    # Walk the frozen folds in order.
    for fold_number, (_train_index, valid_index) in enumerate(
        time_ordered_folds(int(row_count)),
        start=1,
    ):
        # Assign this fold number to validation rows.
        fold_ids[np.asarray(valid_index, dtype=np.int64)] = int(fold_number)
    # Return the full fold id vector.
    return fold_ids


# Validate and align all study arrays against the frozen validation rows.
def align_validation_and_oof(validation_frame, artifact):
    # Read validation steps before any fitting.
    validation_steps = validation_frame["step"].to_numpy(dtype=np.int64)
    # Refuse any forbidden Model B test-window step before scoring.
    assert_no_test_steps(validation_steps)
    # Require validation rows to cover only the dev validation steps.
    if int(validation_steps.min()) < 721 or int(validation_steps.max()) > 1056:
        # Report the unexpected validation range.
        raise RuntimeError(
            f"validation frame steps escaped dev range: {int(validation_steps.min())}-{int(validation_steps.max())}"
        )
    # Require validation window labels only.
    if not (validation_frame["window"] == "validation").all():
        # Report the non-validation rows.
        raise RuntimeError("validation frame contains non-validation window rows")
    # Build all row events for alignment to raw identities and OOF rows.
    frame_events = validation_frame["event_sequence"].to_numpy(dtype=np.int64)
    # Build all row labels from the frozen loader.
    frame_labels = validation_frame["label"].to_numpy(dtype=np.int64)
    # Require binary labels.
    if not np.isin(frame_labels, (0, 1)).all():
        # Report invalid labels.
        raise ValueError("Model B validation labels must be binary 0/1")
    # Rebuild all fold ids from the exact frozen expanding fold scheme.
    fold_ids_full = validation_fold_ids(len(validation_frame))
    # Select rows that are scored out-of-fold (fold assignment present).
    scored_mask = fold_ids_full > 0
    # Require the exact expected scored row count.
    if int(scored_mask.sum()) != EXPECTED_OOF_ROWS:
        # Report the mismatch.
        raise RuntimeError(
            f"OOF scored row count mismatch: expected={EXPECTED_OOF_ROWS} actual={int(scored_mask.sum())}"
        )
    # Require exactly the expected folds and per-fold scored counts.
    for fold_number in range(1, EXPECTED_FOLDS + 1):
        # Count rows in this fold.
        fold_count = int(np.sum(fold_ids_full == fold_number))
        # Require the exact frozen fold size.
        if fold_count != EXPECTED_ROWS_PER_FOLD:
            # Report the mismatch.
            raise RuntimeError(
                f"fold {fold_number} row count mismatch: expected={EXPECTED_ROWS_PER_FOLD} actual={fold_count}"
            )
    # Require the artifact row count to match scored rows.
    if len(artifact["label"]) != int(scored_mask.sum()):
        # Report the mismatch.
        raise RuntimeError("OOF artifact rows do not match scored validation rows")
    # Require event keys aligned in row order.
    if not np.array_equal(artifact["event_sequence"], frame_events[scored_mask]):
        # Report the event alignment failure.
        raise RuntimeError("OOF artifact event_sequence does not align with validation rows")
    # Require labels aligned in row order.
    if not np.array_equal(artifact["label"], frame_labels[scored_mask]):
        # Report the label alignment failure.
        raise RuntimeError("OOF artifact labels do not align with validation rows")
    # Require steps aligned in row order.
    if not np.array_equal(artifact["step"], validation_steps[scored_mask]):
        # Report the step alignment failure.
        raise RuntimeError("OOF artifact steps do not align with validation rows")
    # Require fold ids aligned in row order.
    if not np.array_equal(artifact["fold_id"], fold_ids_full[scored_mask]):
        # Report the fold alignment failure.
        raise RuntimeError("OOF artifact fold ids do not align with validation rows")
    # Load raw validation-window identities only.
    raw_validation = _load_raw_validation_rows()
    # Require raw row count to match validation frame rows.
    if len(raw_validation) != len(validation_frame):
        # Report the raw/frame count mismatch.
        raise RuntimeError(
            "raw validation rows do not align with validation frame: "
            f"raw={len(raw_validation):,} frame={len(validation_frame):,}"
        )
    # Require raw event keys aligned with frame event keys.
    if not np.array_equal(
        raw_validation["event_sequence"].to_numpy(dtype=np.int64),
        frame_events,
    ):
        # Report the raw event mismatch.
        raise RuntimeError("raw validation event_sequence does not align with validation frame")
    # Require raw steps aligned with frame steps.
    if not np.array_equal(raw_validation["step"].to_numpy(dtype=np.int64), validation_steps):
        # Report the raw step mismatch.
        raise RuntimeError("raw validation steps do not align with validation frame")
    # Require raw labels aligned with frame labels.
    if not np.array_equal(raw_validation["isATO"].to_numpy(dtype=np.int64), frame_labels):
        # Report the raw label mismatch.
        raise RuntimeError("raw validation labels do not align with validation frame")
    # Encode raw account names into deterministic sorted integer ids.
    account_ids_full = encode_account_ids(raw_validation["nameOrig"].tolist())
    # Require account ids aligned with the OOF artifact.
    if not np.array_equal(artifact["account_id"], account_ids_full[scored_mask]):
        # Report the account id mismatch.
        raise RuntimeError("OOF artifact account_id does not align with raw validation names")
    # Read scenario strings for grouping only, never for model input.
    scenarios_full = validation_frame["ato_scenario"].fillna("").astype(str).to_numpy()
    # Return aligned full arrays and the scored mask.
    return {
        "validation_steps": validation_steps,
        "frame_events": frame_events,
        "frame_labels": frame_labels,
        "fold_ids_full": fold_ids_full,
        "scored_mask": scored_mask,
        "account_ids_full": account_ids_full,
        "scenarios_full": scenarios_full,
    }


# Regenerate IF OOF scores in memory on the frozen validation folds using training-fold q99 thresholds.
def generate_if_oof_scores(x_if, if_params):
    # Allocate full NaN OOF score array for all validation rows.
    if_scores_full = np.full(len(x_if), np.nan, dtype=np.float64)
    # Store each fold's training-derived q99 threshold by fold id.
    fold_thresholds = {}
    # Store per-fold descriptive alert-rate records.
    fold_alert_rates = []
    # Walk the frozen expanding folds in order.
    for fold_number, (train_index, valid_index) in enumerate(
        time_ordered_folds(len(x_if)),
        start=1,
    ):
        # Slice the training-fold feature matrix only.
        x_train = x_if.iloc[train_index]
        # Fit a fresh unlabelled forest on training-fold rows only.
        model = fit_isolation_forest(if_params, x_train)
        # Score training-fold rows with the fitted forest.
        train_scores = np.asarray(anomaly_scores(model, x_train), dtype=np.float64)
        # Compute the inclusive q99 threshold from training-fold scores only.
        threshold = top_fraction_threshold(train_scores, fraction=IF_TOP_FRACTION)
        # Slice the validation-fold feature matrix.
        x_valid = x_if.iloc[valid_index]
        # Score validation-fold rows out-of-fold.
        valid_scores = np.asarray(anomaly_scores(model, x_valid), dtype=np.float64)
        # Require finite validation scores before storing.
        if not np.isfinite(valid_scores).all():
            # Report the non-finite fold scores.
            raise RuntimeError(f"non-finite IF scores in fold {fold_number}")
        # Store validation-fold scores at their row positions.
        if_scores_full[np.asarray(valid_index, dtype=np.int64)] = valid_scores
        # Record the fold threshold.
        fold_thresholds[int(fold_number)] = float(threshold)
        # Count inclusive training-fold alerts at q99 for the training alert rate.
        train_alerts = int(np.sum(train_scores >= threshold))
        # Count inclusive validation-fold alerts at q99 for the actual alert rate.
        valid_alerts = int(np.sum(valid_scores >= threshold))
        # Record aggregate fold alert-rate details.
        fold_alert_rates.append(
            {
                "fold_id": int(fold_number),
                "threshold": float(threshold),
                "training_rows": int(len(train_index)),
                "training_alerts": train_alerts,
                "training_alert_rate": float(train_alerts / len(train_index)),
                "validation_rows": int(len(valid_index)),
                "validation_alerts": valid_alerts,
                "validation_alert_rate": float(valid_alerts / len(valid_index)),
            }
        )
    # Return full OOF scores, fold thresholds, and per-fold rates.
    return {
        "scores_full": if_scores_full,
        "fold_thresholds": fold_thresholds,
        "fold_alert_rates": fold_alert_rates,
    }


# Run all seven leave-one-scenario-out refits and return counts-only scenario rows.
def run_loso_study(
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
    # Read fold ids for applying per-fold IF thresholds on scored rows.
    scored_folds = artifact["fold_id"]
    # Find the scored positive scenario names.
    scored_scenarios = scenarios_full[scored_mask]
    # Extract unique positive-scenario names among scored labels.
    positive_scenarios = sorted(
        set(scored_scenarios[artifact["label"] == 1].tolist())
    )
    # Require the exact frozen seven scenarios.
    if set(positive_scenarios) != set(MODEL_B_SCENARIOS):
        # Report the scenario mismatch.
        raise RuntimeError(
            f"unexpected scored ATO scenarios: {positive_scenarios} vs {list(MODEL_B_SCENARIOS)}"
        )
    # Prepare the counts-only scenario result rows.
    rows = []
    # Walk every held-out scenario once.
    for scenario in positive_scenarios:
        # Select all positive validation rows whose scenario is held out.
        held_out_positive = (frame_labels == 1) & (scenarios_full == scenario)
        # Allocate full LOSO logistic predictions for this held-out scenario.
        loso_logistic_full = np.full(len(validation_frame), np.nan, dtype=np.float64)
        # Allocate full LOSO IF scores for this held-out scenario.
        loso_if_full = np.full(len(validation_frame), np.nan, dtype=np.float64)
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
            # Store validation-fold IF scores at their row positions.
            loso_if_full[np.asarray(valid_index, dtype=np.int64)] = loso_valid_if_scores
            # Apply the inclusive training-derived threshold to validation rows.
            loso_if_alert_full[np.asarray(valid_index, dtype=np.int64)] = (
                loso_valid_if_scores >= loso_threshold
            )
        # Align LOSO predictions to the scored OOF rows and require finite values.
        loso_logistic_scored = loso_logistic_full[scored_mask]
        # Require finite logistic predictions on all scored rows.
        if not np.isfinite(loso_logistic_scored).all():
            # Report the non-finite predictions.
            raise RuntimeError(f"non-finite LOSO logistic scores for {scenario}")
        # Build logistic alert flags at the frozen threshold.
        loso_logistic_alerts = loso_logistic_scored >= FROZEN_THRESHOLD
        # Slice IF alert flags to scored rows.
        loso_if_alerts = loso_if_alert_full[scored_mask]
        # Compute counts-only scenario metrics with the pure helper.
        rows.append(
            loso_scenario_counts(
                artifact["label"],
                artifact["account_id"],
                scored_scenarios,
                loso_logistic_alerts,
                loso_if_alerts,
                scenario,
            )
        )
        # Confirm scored folds were available for every scored row.
        if set(scored_folds.tolist()) != set(range(1, EXPECTED_FOLDS + 1)):
            # Report the unexpected fold set.
            raise RuntimeError(f"unexpected scored fold ids: {sorted(set(scored_folds.tolist()))}")
    # Return counts-only rows in deterministic scenario order.
    return rows


# Build the committed aggregate payload from computed blocks.
def build_payload(
    gate1,
    gate2,
    study_a,
    study_b,
    hashes,
    if_params,
    features_count,
    runtime_seconds,
):
    # Return the aggregate payload in a fixed schema matching render_markdown.
    return {
        "spec": "docs/ato-hybrid.md",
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
            "if_alert_rule": "score >= q99 of each fold's training-fold anomaly scores",
            "r2_rule": "lowered logistic threshold matched to union pooled alert volume",
            "scenario_usage": "grouping only; never a model input",
        },
        "gate_1_logistic_oof": dict(gate1),
        "gate_2_if_oof": dict(gate2),
        "study_a": dict(study_a),
        "study_b_loso": list(study_b),
        "hashes": dict(hashes),
        "limits": list(LIMITS),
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


# Run the one-shot A15 hybrid study and write the two committed outputs.
def main():
    # Start the runtime clock before any study work.
    started = time.perf_counter()
    # Refuse to overwrite an existing raw JSON before any work.
    assert_output_absent(RAW_PATH)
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
        recorded_pr_auc=RECORDED_OOF_PR_AUC,
        expected_rows=EXPECTED_OOF_ROWS,
        expected_positives=EXPECTED_OOF_POSITIVES,
        expected_steps=EXPECTED_OOF_STEPS,
        expected_tp=EXPECTED_OOF_TP,
        expected_fp=EXPECTED_OOF_FP,
        threshold=FROZEN_THRESHOLD,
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
    # Read scored fold ids from the validated artifact.
    scored_fold_ids = artifact["fold_id"]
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
    # Regenerate IF OOF scores in memory with per-fold training q99 thresholds.
    if_oof = generate_if_oof_scores(x_if, if_params)
    # Slice IF scores to the scored OOF rows.
    if_scores_scored = if_oof["scores_full"][scored_mask]
    # Require finite IF scores for every scored row.
    if not np.isfinite(if_scores_scored).all():
        # Report the non-finite scored IF scores.
        raise RuntimeError("non-finite regenerated IF OOF scores")
    # Compute the regenerated IF OOF PR-AUC for gate 2 reporting.
    if_pr_auc = float(average_precision_score(scored_labels, if_scores_scored))
    # GATE 2: report both IF PR-AUC values and apply tolerance only for the same scheme.
    gate2 = check_if_gate(
        if_selection,
        recomputed_pr_auc=if_pr_auc,
        recomputed_rows=int(len(scored_labels)),
        recomputed_steps=(int(artifact["step"].min()), int(artifact["step"].max())),
    )
    # Run Study A pooled rules and R2 control on scored OOF rows.
    study_a = study_a_summary(
        scored_labels,
        scored_accounts,
        scored_fold_ids,
        artifact["score"],
        if_scores_scored,
        threshold=FROZEN_THRESHOLD,
        if_fold_thresholds=if_oof["fold_thresholds"],
    )
    # Attach the actual per-fold IF alert rates to Study A.
    study_a["if_alert_rate_per_fold"] = list(if_oof["fold_alert_rates"])
    # Run Study B leave-one-scenario-out counts for all seven scenarios.
    study_b = run_loso_study(
        validation_frame,
        x_logistic,
        x_if,
        alignment,
        artifact,
        logistic_params,
        if_params,
    )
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
    payload = build_payload(
        gate1,
        gate2,
        study_a,
        study_b,
        hashes,
        if_params,
        len(features),
        runtime_seconds,
    )
    # Reject any row-level-sized list before writing.
    assert_aggregates_only(payload)
    # Write the committed raw aggregate JSON.
    _write_json(RAW_PATH, payload)
    # Read the JSON back so markdown is generated from the written file.
    reloaded = load_json(RAW_PATH)
    # Render markdown from the reloaded JSON values only.
    markdown = render_markdown(reloaded)
    # Write the committed markdown document.
    MD_PATH.write_text(markdown, encoding="utf-8")
    # Print gate 1 summary for the run log.
    print(
        f"[AtoHybrid] gate1 logistic recorded={gate1['recorded_pr_auc']:.12g} "
        f"recomputed={gate1['recomputed_pr_auc']:.12g} diff={gate1['abs_diff']:.3g} passed={gate1['passed']}"
    )
    # Print gate 2 summary for the run log.
    print(
        f"[AtoHybrid] gate2 IF recorded={gate2['recorded_pr_auc']:.12g} "
        f"recomputed={gate2['recomputed_pr_auc']:.12g} same_scheme={gate2['same_scheme']} "
        f"applied={gate2['applied']} passed={gate2['passed']}"
    )
    # Print the committed output paths and runtime.
    print(f"[AtoHybrid] wrote {RAW_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the markdown path.
    print(f"[AtoHybrid] wrote {MD_PATH.relative_to(REPO_ROOT).as_posix()}")
    # Print the runtime seconds.
    print(f"[AtoHybrid] runtime_seconds={runtime_seconds:.3f}")


# Guard the CLI entry point.
if __name__ == "__main__":
    # Execute the one-shot ato-hybrid pass.
    main()
