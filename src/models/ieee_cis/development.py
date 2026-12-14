# Purpose: Hold the IEEE-CIS validation-only estimator factories, selection, freeze, and diagnostic helpers.
# Inputs: Train and validation feature matrices, labels, frozen candidate grids, and artifact paths.
# Outputs: Selected settings, validation metrics, label-shuffle statistics, frozen JSON/estimator files, and logs.
# How to run: Imported by src/models/ieee_cis/step02_develop_models.py; never imports test labels.
# Used by: the Round I3a development stage and tests/test_ieee_cis_models.py.

# Use hashlib for the frozen-estimator fingerprint.
import hashlib

# Use JSON for the append-only development run log.
import json

# Record UTC timestamps in saved evidence.
from datetime import datetime, timezone

# Resolve artifact paths with pathlib.
from pathlib import Path

# Persist estimators beside their freeze records.
import joblib

# Use numpy for score arrays and statistics.
import numpy as np

# Use pandas for manifest layer selection.
import pandas as pd

# Use the canonical ranking metrics for validation-only selection and diagnostics.
from sklearn.metrics import average_precision_score, roc_auc_score

# Build the logistic pipeline with training-only imputation and scaling.
from sklearn.pipeline import Pipeline

# Impute missing feature values with the training-window median.
from sklearn.impute import SimpleImputer

# Standardise features using training-window statistics.
from sklearn.preprocessing import StandardScaler

# Fit the frozen logistic regression with the spec's class weighting.
from sklearn.linear_model import LogisticRegression

# Build the unsupervised Isolation Forest baseline.
from sklearn.ensemble import IsolationForest

# Fit the frozen gradient-boosted tree model with native NaN handling.
from xgboost import XGBClassifier

# Import the shared threshold and metric helpers.
from src.models.model_utils import binary_metrics, choose_threshold, save_json

# Import the frozen constants needed by the helpers.
from src.models.ieee_cis.config import (
    ISOLATION_FOREST_MAX_FEATURES,
    LAYER_ABLATION_NAMES,
    LAYER_NAMES,
    LABEL_SHUFFLE_SEEDS,
    RANDOM_STATE,
    TARGET_LIKE_SUBSTRINGS,
    XGBOOST_SCALE_POS_WEIGHT,
)

# Import the frozen forbidden-name contract from the guarded loader.
from src.models.ieee_cis.step01_load_tables import assert_no_forbidden_features

# Define the cumulative layer membership for the layer ablation.
LAYER_ABLATION_MEMBERSHIP = {
    "M1": ("m1_transaction",),
    "M1+M2": ("m1_transaction", "m2_velocity"),
    "M1+M2+M3": ("m1_transaction", "m2_velocity", "m3_behaviour"),
    "M1+M2+M3+M4": ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"),
}


# Build the frozen logistic pipeline with no class weighting and max_iter 2000.
def ieee_logistic_factory(params, y_train):
    # Build a fresh pipeline so every candidate has independent fitted preprocessing.
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=float(params.get("C", 1.0)),
                    class_weight=None,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


# Build the frozen XGBoost model with the spec's fixed positive weight of one.
def ieee_xgboost_factory(params, y_train, n_jobs=-1):
    # Copy the selected grid settings.
    settings = dict(params)
    # Return a deterministic histogram tree with native NaN handling.
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=float(XGBOOST_SCALE_POS_WEIGHT),
        random_state=RANDOM_STATE,
        n_jobs=int(n_jobs),
        **settings,
    )


# Build the frozen Isolation Forest with the spec's fixed max_features.
def ieee_isolation_forest_factory(params):
    # Return a deterministic forest with all cores.
    return IsolationForest(
        n_estimators=int(params["n_estimators"]),
        max_samples=float(params["max_samples"]),
        max_features=float(ISOLATION_FOREST_MAX_FEATURES),
        contamination=float(params["contamination"]),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# Convert score_samples into an anomaly score where larger means more anomalous.
def anomaly_scores(model, x_values):
    # Negate score_samples as required by section 10.
    return -model.score_samples(x_values)


# Produce positive-class scores for supervised estimators or anomaly scores otherwise.
def predict_scores(model, x_values):
    # Prefer the supervised positive-class probability.
    if hasattr(model, "predict_proba"):
        # Return the positive-class column.
        return model.predict_proba(x_values)[:, 1]
    # Fall back to the Isolation Forest anomaly score.
    return anomaly_scores(model, x_values)


# Return a finite ROC-AUC or NaN, including a chance value for constant scores.
def safe_roc_auc(y_true, scores):
    # Read labels and scores as arrays.
    y = np.asarray(y_true, dtype=int)
    # Read scores as floats.
    s = np.asarray(scores, dtype=float)
    # Return NaN when only one class exists.
    if len(y) == 0 or int(y.sum()) in (0, len(y)):
        # Signal an undefined AUC.
        return float("nan")
    # Return chance when the score cannot rank rows.
    if np.unique(s).size < 2:
        # Use the expected ROC-AUC of a constant score.
        return 0.5
    # Return the finite ROC-AUC.
    return float(roc_auc_score(y, s))


# Score one supervised candidate inside either the serial or threaded loop.
def score_supervised_candidate(factory, params, x_train, y_train, x_valid, y_valid):
    # Fit the candidate on the training window.
    model = factory(params, y_train)
    # Fit the model.
    model.fit(x_train, y_train)
    # Score the validation window.
    scores = predict_scores(model, x_valid)
    # Compute validation PR-AUC.
    pr_auc = float(average_precision_score(y_valid, scores))
    # Compute validation ROC-AUC.
    roc_auc = safe_roc_auc(y_valid, scores)
    # Return the candidate result.
    return {
        "params": dict(params),
        "validation_pr_auc": pr_auc,
        "validation_roc_auc": roc_auc,
    }


# Select one supervised candidate by validation PR-AUC only.
def select_supervised_on_validation(
    factory,
    candidates,
    x_train,
    y_train,
    x_valid,
    y_valid,
    parallel_n_jobs=1,
):
    # Use a bounded thread pool for the large frozen XGBoost grid when requested.
    if int(parallel_n_jobs) > 1:
        # Import the parallel primitives only when needed.
        from joblib import Parallel, delayed
        # Score every candidate in an independent thread so XGBoost can use one core each.
        results = Parallel(n_jobs=int(parallel_n_jobs), prefer="threads")(
            delayed(score_supervised_candidate)(
                factory,
                params,
                x_train,
                y_train,
                x_valid,
                y_valid,
            )
            for params in candidates
        )
        # Print one concise completion line for the threaded grid.
        print(f"[IEEE-CIS] scored {len(results)} candidates with {int(parallel_n_jobs)} threads")
    # Otherwise score candidates serially with per-candidate progress.
    else:
        # Prepare the candidate results.
        results = []
        # Evaluate every candidate in the frozen grid.
        for index, params in enumerate(candidates, start=1):
            # Score the candidate.
            result = score_supervised_candidate(
                factory,
                params,
                x_train,
                y_train,
                x_valid,
                y_valid,
            )
            # Print bounded progress for the large frozen grid.
            print(
                f"[IEEE-CIS] candidate {index}/{len(candidates)} {params} "
                f"validation_pr_auc={result['validation_pr_auc']:.4f}"
            )
            # Record the candidate and its validation score.
            results.append(result)
    # Choose the candidate with the highest validation PR-AUC, then ROC-AUC.
    best = max(
        results,
        key=lambda item: (
            item["validation_pr_auc"] if np.isfinite(item["validation_pr_auc"]) else -1.0,
            item["validation_roc_auc"] if np.isfinite(item["validation_roc_auc"]) else -1.0,
        ),
    )
    # Return the selected candidate and every result.
    return best, results


# Select one Isolation Forest candidate by validation PR-AUC only.
def select_isolation_forest_on_validation(candidates, x_fit, y_valid, x_valid):
    # Prepare the candidate results.
    results = []
    # Evaluate every candidate in the frozen grid.
    for index, params in enumerate(candidates, start=1):
        # Fit the forest on the unlabelled training window.
        model = ieee_isolation_forest_factory(params)
        # Fit the model without labels.
        model.fit(x_fit)
        # Score the validation window.
        scores = anomaly_scores(model, x_valid)
        # Compute validation PR-AUC.
        pr_auc = float(average_precision_score(y_valid, scores))
        # Compute validation ROC-AUC.
        roc_auc = safe_roc_auc(y_valid, scores)
        # Print bounded progress for the large frozen grid.
        print(
            f"[IEEE-CIS] candidate {index}/{len(candidates)} {params} "
            f"validation_pr_auc={pr_auc:.4f}"
        )
        # Record the candidate and its validation score.
        results.append(
            {
                "params": dict(params),
                "validation_pr_auc": pr_auc,
                "validation_roc_auc": roc_auc,
            }
        )
    # Choose the candidate with the highest validation PR-AUC, then ROC-AUC.
    best = max(
        results,
        key=lambda item: (
            item["validation_pr_auc"] if np.isfinite(item["validation_pr_auc"]) else -1.0,
            item["validation_roc_auc"] if np.isfinite(item["validation_roc_auc"]) else -1.0,
        ),
    )
    # Return the selected candidate and every result.
    return best, results


# Run the required ten seeded label shuffles and return validation ROC-AUC statistics.
def label_shuffle_validation_roc_auc(
    factory,
    params,
    x_train,
    y_train,
    x_valid,
    y_valid,
    seeds=LABEL_SHUFFLE_SEEDS,
):
    # Read the true training labels.
    y = np.asarray(y_train, dtype=int)
    # Read the unchanged validation labels.
    validation_labels = np.asarray(y_valid, dtype=int)
    # Prepare the per-seed scores.
    scores = []
    # Walk every requested seed.
    for seed in seeds:
        # Seed the shuffle deterministically.
        rng = np.random.default_rng(int(seed))
        # Copy the training labels before shuffling.
        shuffled = y.copy()
        # Shuffle the training labels in place.
        rng.shuffle(shuffled)
        # Build a fresh estimator from the frozen settings.
        model = factory(params, shuffled)
        # Fit on the shuffled training labels.
        model.fit(x_train, shuffled)
        # Score the unchanged validation window.
        validation_scores = predict_scores(model, x_valid)
        # Compute the validation ROC-AUC against the unchanged labels.
        scores.append(safe_roc_auc(validation_labels, validation_scores))
    # Convert the scores to a finite array.
    finite = np.asarray([value for value in scores if np.isfinite(value)], dtype=float)
    # Compute the mean only when a finite score exists.
    mean = float(finite.mean()) if finite.size else float("nan")
    # Compute the population standard deviation.
    std = float(finite.std(ddof=0)) if finite.size else float("nan")
    # Return the per-seed scores and the required statistics.
    return {
        "seeds": [int(seed) for seed in seeds],
        "scores": [float(value) for value in scores],
        "mean": mean,
        "std": std,
    }


# Flag selected grid values that sit at a lower or upper edge of the frozen grid.
def grid_edge_flags(params, candidates):
    # Collect every grid value per parameter.
    grids = {}
    # Walk the candidate grid.
    for candidate in candidates:
        # Walk every parameter in this candidate.
        for name, value in candidate.items():
            # Keep the values in insertion order.
            grids.setdefault(name, [])
            # Add the value only once.
            if value not in grids[name]:
                # Store the new grid value.
                grids[name].append(value)
    # Prepare the selected-value flags.
    flags = {}
    # Walk every selected parameter.
    for name, value in params.items():
        # Read the ordered grid values.
        values = sorted(grids.get(name, []))
        # Flag a single-value grid separately.
        if len(values) <= 1:
            # Record that this grid has no edge choice.
            flags[name] = "single"
        # Flag the lower edge.
        elif value == values[0]:
            # Record the lower edge.
            flags[name] = "lower"
        # Flag the upper edge.
        elif value == values[-1]:
            # Record the upper edge.
            flags[name] = "upper"
        # Mark every other value as interior.
        else:
            # Record the interior value.
            flags[name] = "interior"
    # Return the per-parameter flags.
    return flags


# Build the four cumulative layer feature sets in manifest order.
def layer_feature_sets(manifest, feature_columns):
    # Read the manifest name-to-layer mapping.
    layer_by_name = dict(zip(manifest["column"], manifest["layer"]))
    # Prepare the cumulative sets.
    sets = {}
    # Walk the required ablation labels in order.
    for label in LAYER_ABLATION_NAMES:
        # Read the layer membership for this label.
        layers = set(LAYER_ABLATION_MEMBERSHIP[label])
        # Select the kept features that belong to the layer subset.
        sets[label] = [
            name
            for name in feature_columns
            if layer_by_name.get(name) in layers
        ]
    # Return the cumulative sets.
    return sets


# Compute the SHA-256 fingerprint of one artifact file.
def sha256_file(path):
    # Start a new hash object.
    digest = hashlib.sha256()
    # Read the file in bounded blocks.
    with Path(path).open("rb") as handle:
        # Read the first block.
        block = handle.read(1024 * 1024)
        # Keep reading until the file ends.
        while block:
            # Add the block to the hash.
            digest.update(block)
            # Read the next block.
            block = handle.read(1024 * 1024)
    # Return the hex digest.
    return digest.hexdigest()


# Save one fitted estimator and its freeze record under the config artifact directory.
def save_frozen_artifact(artifact_root, config_name, estimator_name, model, record):
    # Resolve the configuration directory.
    directory = Path(artifact_root) / str(config_name)
    # Create the directory when needed.
    directory.mkdir(parents=True, exist_ok=True)
    # Resolve the estimator file path.
    estimator_path = directory / f"frozen_{estimator_name}.joblib"
    # Persist the fitted estimator.
    joblib.dump(model, estimator_path)
    # Copy the freeze record so the caller payload is not mutated.
    payload = dict(record)
    # Record the saved estimator location.
    payload["estimator_path"] = str(estimator_path)
    # Record the saved estimator fingerprint.
    payload["estimator_sha256"] = sha256_file(estimator_path)
    # Resolve the JSON freeze path.
    json_path = directory / f"frozen_{estimator_name}.json"
    # Save the freeze record.
    save_json(json_path, payload)
    # Return the saved record and path for reporting.
    return payload, json_path


# Extract the logistic imputation and scaler parameters for the freeze record.
def logistic_preprocessing_record(model, feature_names):
    # Require the expected pipeline.
    if not isinstance(model, Pipeline):
        # Refuse a different estimator shape.
        raise TypeError("logistic freeze expects a scikit-learn Pipeline")
    # Read the fitted imputer.
    imputer = model.named_steps["imputer"]
    # Read the fitted scaler.
    scaler = model.named_steps["scaler"]
    # Build the feature-to-median mapping.
    medians = {
        name: float(value)
        for name, value in zip(feature_names, imputer.statistics_)
    }
    # Build the scaler mean list.
    means = [float(value) for value in scaler.mean_]
    # Build the scaler scale list.
    scales = [float(value) for value in scaler.scale_]
    # Return the preprocessing evidence.
    return {
        "imputation_medians": medians,
        "scaler": {"mean": means, "scale": scales},
    }


# Audit one feature set against forbidden exact names and target-like substrings.
def feature_audit(feature_names):
    # Refuse any forbidden exact name or target-like substring.
    assert_no_forbidden_features(feature_names)
    # Collect target-like names separately for the report.
    target_like = sorted(
        str(name)
        for name in feature_names
        if any(substring in str(name).lower() for substring in TARGET_LIKE_SUBSTRINGS)
    )
    # Return the audit evidence.
    return {"forbidden_exact": [], "target_like": target_like}


# Append one JSON line to an append-only development log.
def append_jsonl(path, payload):
    # Resolve the target path.
    target = Path(path)
    # Create the parent directory when needed.
    target.parent.mkdir(parents=True, exist_ok=True)
    # Copy the payload and add a UTC timestamp when absent.
    entry = dict(payload)
    # Record the write time.
    entry.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    # Append exactly one JSON line.
    with target.open("a", encoding="utf-8") as handle:
        # Write the serialised entry.
        handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    # Return the resolved path.
    return target


# Fit one selected estimator and return its validation scores and threshold evidence.
def fit_selected_validation(factory, params, x_train, y_train, x_valid, y_valid):
    # Fit the selected settings on the training window.
    model = factory(params, y_train)
    # Fit the model.
    model.fit(x_train, y_train)
    # Score the validation window.
    scores = predict_scores(model, x_valid)
    # Choose the validation threshold with the shared precision rule.
    threshold, threshold_rule = choose_threshold(y_valid, scores)
    # Compute the validation metrics at that threshold.
    metrics = binary_metrics(y_valid, scores, threshold)
    # Return the fitted model and validation evidence.
    return {
        "model": model,
        "scores": scores,
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": metrics,
    }


# Fit one selected Isolation Forest and return its validation scores and threshold evidence.
def fit_selected_isolation_forest(params, x_fit, y_valid, x_valid):
    # Fit the selected settings on the unlabelled training window.
    model = ieee_isolation_forest_factory(params)
    # Fit the model without labels.
    model.fit(x_fit)
    # Score the validation window.
    scores = anomaly_scores(model, x_valid)
    # Choose the validation threshold with the shared precision rule.
    threshold, threshold_rule = choose_threshold(y_valid, scores)
    # Compute the validation metrics at that threshold.
    metrics = binary_metrics(y_valid, scores, threshold)
    # Return the fitted model and validation evidence.
    return {
        "model": model,
        "scores": scores,
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "validation_metrics": metrics,
    }
