# Purpose: Run the IEEE-CIS validation-only development stage for all three frozen configurations.
# Inputs: Guarded train and validation rows from the frozen feature tables and raw labels only.
# Outputs: Frozen estimator JSON/joblib files, dev_results.json, dev_runs.jsonl, and console tables.
# How to run: python -m src.models.ieee_cis.step02_develop_models --stage dev
# Used by: the Round I3a development run and docs/ieee-cis-results.md; the test window is never loaded.

# Parse the stage, configuration, and path options.
import argparse

# Release large frames between configurations.
import gc

# Load frozen estimators for the diagnostics-only recovery path.
import joblib

# Bind the one-thread XGBoost factory used by the threaded candidate grid.
from functools import partial

# Record UTC timestamps in saved evidence.
from datetime import datetime, timezone

# Resolve artifact and input paths.
from pathlib import Path

# Build the logistic pipeline type check for preprocessing extraction.
from sklearn.pipeline import Pipeline

# Import the frozen configuration constants.
from src.models.ieee_cis.config import (
    ARTIFACT_ROOT,
    CONFIG_NAMES,
    FEATURE_ROOT,
    INPUT_PATH,
    ISOLATION_FOREST_CANDIDATES,
    LAYER_ABLATION_NAMES,
    LOGISTIC_CANDIDATES,
    XGBOOST_CANDIDATES,
)

# Import the development helpers.
from src.models.ieee_cis.development import (
    append_jsonl,
    feature_audit,
    fit_selected_isolation_forest,
    fit_selected_validation,
    grid_edge_flags,
    ieee_logistic_factory,
    ieee_xgboost_factory,
    label_shuffle_validation_roc_auc,
    layer_feature_sets,
    logistic_preprocessing_record,
    save_frozen_artifact,
    select_isolation_forest_on_validation,
    select_supervised_on_validation,
)

# Import the guarded loader and feature-contract helpers.
from src.models.ieee_cis.step01_load_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_ieee_cis_frame,
    select_ieee_cis_features,
    split_ieee_cis,
)

# Import the shared console and importance helpers.
from src.models.model_utils import (
    load_json,
    print_metric_block,
    print_time_splits,
    save_json,
    top_gain_importances,
)

# Import the training-only median fill used by the unsupervised baseline.
from src.models.isolation_forest_utils import median_fill


# Return the real feature names recorded by a fitted estimator.
def estimator_feature_names(model):
    # Read the logistic pipeline feature names from the pipeline itself.
    if isinstance(model, Pipeline):
        # Read the fitted input order kept by the pipeline.
        names = getattr(model, "feature_names_in_", None)
        # Return it when present.
        if names is not None:
            # Return a plain list.
            return [str(name) for name in names]
        # Fall back to the final estimator's fitted input order.
        names = getattr(model.named_steps["model"], "feature_names_in_", None)
        # Return the fallback when present.
        if names is not None:
            # Return a plain list.
            return [str(name) for name in names]
        # Stop rather than guessing the feature order.
        raise RuntimeError("logistic pipeline did not record its feature names")
    # Read the fitted input names kept by scikit-learn estimators.
    names = getattr(model, "feature_names_in_", None)
    # Return them when present.
    if names is not None:
        # Return a plain list.
        return [str(name) for name in names]
    # Read the XGBoost booster feature names as a fallback.
    booster = model.get_booster()
    # Return the booster names.
    return [str(name) for name in booster.feature_names]


# Compute the required validation layer ablation for one supervised estimator.
def run_layer_ablation(estimator_name, factory, params, manifest, features, x_train, y_train, x_valid, y_valid):
    # Build the four cumulative layer sets in manifest order.
    sets = layer_feature_sets(manifest, features)
    # Prepare the ablation rows.
    rows = {}
    # Walk every required cumulative set.
    for label in LAYER_ABLATION_NAMES:
        # Read the features for this layer set.
        subset = sets[label]
        # Skip an empty layer set rather than fitting nothing.
        if not subset:
            # Record the empty set.
            rows[label] = {"features": [], "n_features": 0, "metrics": None}
            # Continue to the next set.
            continue
        # Fit the selected settings on the layer subset.
        result = fit_selected_validation(
            factory,
            params,
            x_train.loc[:, subset],
            y_train,
            x_valid.loc[:, subset],
            y_valid,
        )
        # Record the validation evidence.
        rows[label] = {
            "features": list(subset),
            "n_features": len(subset),
            "threshold": result["threshold"],
            "threshold_rule": result["threshold_rule"],
            "validation_metrics": result["validation_metrics"],
        }
    # Print the ablation table.
    print(f"[IEEE-CIS] layer ablation ({estimator_name})")
    # Walk every row in required order.
    for label in LAYER_ABLATION_NAMES:
        # Read the row.
        row = rows[label]
        # Read the PR-AUC or NaN for an empty set.
        pr_auc = row["validation_metrics"]["pr_auc"] if row["validation_metrics"] else float("nan")
        # Read the ROC-AUC or NaN for an empty set.
        roc_auc = row["validation_metrics"]["roc_auc"] if row["validation_metrics"] else float("nan")
        # Print one aligned row.
        print(
            f"[IEEE-CIS]   {label:<12} features={row['n_features']:>3} "
            f"PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f}"
        )
    # Return the ablation evidence.
    return rows


# Run the required drop-top-feature check for the primary XGBoost model.
def run_drop_top_feature(model, params, features, x_train, y_train, x_valid, y_valid, baseline_metrics):
    # Read the top gain feature.
    importances = top_gain_importances(model, features, top_n=1)
    # Refuse an empty gain table because the check cannot proceed.
    if not importances:
        # Record that no feature could be dropped.
        return {"top_feature": None, "removed": False}
    # Read the top feature name.
    top_feature = importances[0][0]
    # Refuse a name outside the kept feature contract.
    if top_feature not in features:
        # Stop rather than silently skipping the required check.
        raise RuntimeError(f"top XGBoost gain feature is not in the kept feature list: {top_feature}")
    # Build the reduced feature list.
    reduced = [name for name in features if name != top_feature]
    # Fit the same selected settings without the top feature.
    result = fit_selected_validation(
        ieee_xgboost_factory,
        params,
        x_train.loc[:, reduced],
        y_train,
        x_valid.loc[:, reduced],
        y_valid,
    )
    # Read the reduced validation metrics.
    metrics = result["validation_metrics"]
    # Build the comparison record.
    record = {
        "top_feature": top_feature,
        "top_gain": float(importances[0][1]),
        "removed": True,
        "n_features": len(reduced),
        "threshold": result["threshold"],
        "threshold_rule": result["threshold_rule"],
        "validation_metrics": metrics,
        "pr_auc_delta": metrics["pr_auc"] - baseline_metrics["pr_auc"],
        "roc_auc_delta": metrics["roc_auc"] - baseline_metrics["roc_auc"],
    }
    # Print the comparison.
    print(
        f"[IEEE-CIS] drop-top XGBoost feature={top_feature} "
        f"PR-AUC={metrics['pr_auc']:.4f} (delta={record['pr_auc_delta']:+.4f}) "
        f"ROC-AUC={metrics['roc_auc']:.4f} (delta={record['roc_auc_delta']:+.4f})"
    )
    # Return the comparison.
    return record


# Audit every saved estimator's real feature names.
def run_saved_estimator_audit(models, features):
    # Prepare the audit rows.
    audits = {}
    # Walk every fitted estimator.
    for name, model in models.items():
        # Read the estimator's recorded feature names.
        names = estimator_feature_names(model)
        # Refuse a changed feature contract.
        if names != list(features):
            # Report the mismatch.
            raise RuntimeError(f"{name} fitted feature order differs from the frozen feature list")
        # Audit the names.
        audits[name] = feature_audit(names)
    # Print the audit result.
    print("[IEEE-CIS] saved-estimator feature-name audit: no forbidden or target-like names")
    # Return the evidence.
    return audits


# Build and save one frozen estimator record.
def freeze_estimator(config_name, estimator_name, model, payload, artifact_root):
    # Save the fitted estimator and its freeze record.
    saved, json_path = save_frozen_artifact(
        artifact_root,
        config_name,
        estimator_name,
        model,
        payload,
    )
    # Print the artifact location.
    print(f"[IEEE-CIS {config_name}/{estimator_name}] frozen record saved to {json_path}")
    # Return the saved record.
    return saved


# Run the required validation diagnostics for one configuration.
def run_validation_diagnostics(
    config_name,
    kept_features,
    manifest,
    x_train,
    y_train,
    x_valid,
    y_valid,
    models,
    selected_params,
    validation_metrics,
):
    # Run the saved-estimator feature-name audit.
    audits = run_saved_estimator_audit(models, kept_features)
    # Prepare the label-shuffle evidence.
    shuffle = {}
    # Run the required ten shuffles for both supervised estimators.
    for name, factory in (
        ("logistic", ieee_logistic_factory),
        ("xgboost", ieee_xgboost_factory),
    ):
        # Run the seeded shuffles against the unchanged validation window.
        shuffle[name] = label_shuffle_validation_roc_auc(
            factory,
            selected_params[name],
            x_train,
            y_train,
            x_valid,
            y_valid,
        )
        # Print the shuffle summary.
        print(
            f"[IEEE-CIS {config_name}] label-shuffle {name} validation ROC-AUC "
            f"mean={shuffle[name]['mean']:.4f} std={shuffle[name]['std']:.4f}"
        )
    # Prepare the layer ablation evidence.
    layer_ablation = {}
    # Run the layer ablation only for the primary configuration.
    if config_name == "primary":
        # Run the required logistic ablation.
        layer_ablation["logistic"] = run_layer_ablation(
            "logistic",
            ieee_logistic_factory,
            selected_params["logistic"],
            manifest,
            kept_features,
            x_train,
            y_train,
            x_valid,
            y_valid,
        )
        # Run the required XGBoost ablation.
        layer_ablation["xgboost"] = run_layer_ablation(
            "xgboost",
            ieee_xgboost_factory,
            selected_params["xgboost"],
            manifest,
            kept_features,
            x_train,
            y_train,
            x_valid,
            y_valid,
        )
    # Prepare the drop-top evidence.
    drop_top = None
    # Run the drop-top check only for the primary XGBoost model.
    if config_name == "primary":
        # Remove the top gain feature and refit the selected settings.
        drop_top = run_drop_top_feature(
            models["xgboost"],
            selected_params["xgboost"],
            kept_features,
            x_train,
            y_train,
            x_valid,
            y_valid,
            validation_metrics["xgboost"],
        )
    # Return the diagnostics evidence.
    return audits, shuffle, layer_ablation, drop_top


# Run the validation-only development stage for one configuration.
def run_config(config_name, input_csv, feature_root, artifact_root):
    # Print the configuration heading.
    print(f"[IEEE-CIS {config_name}] development stage (train/validation only)")
    # Load only the train and validation windows.
    frame, manifest_features, manifest = load_ieee_cis_frame(
        config_name,
        windows=("train", "validation"),
        allow_test=False,
        input_csv=input_csv,
        feature_root=feature_root,
    )
    # Split the two loaded windows.
    windows = split_ieee_cis(frame)
    # Require both development windows to exist.
    if "train" not in windows or "validation" not in windows:
        # Stop rather than fit an incomplete protocol.
        raise RuntimeError(f"{config_name} development requires train and validation windows")
    # Name the training window.
    train_frame = windows["train"]
    # Name the validation window.
    validation_frame = windows["validation"]
    # Print the required time-split ranges and counts.
    print_time_splits(f"IEEE-CIS {config_name}", windows)
    # Drop constant and all-NaN TRAIN columns only.
    kept_features, dropped = select_ieee_cis_features(train_frame, manifest_features)
    # Refuse forbidden inputs after selection.
    assert_no_forbidden_features(kept_features)
    # Build the training matrix.
    x_train = feature_matrix(train_frame, kept_features)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Build the validation matrix.
    x_valid = feature_matrix(validation_frame, kept_features)
    # Read validation labels positionally.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Print the feature and row counts.
    print(
        f"[IEEE-CIS {config_name}] features={len(kept_features)} dropped={len(dropped)} "
        f"train_rows={len(train_frame):,} train_positives={int(y_train.sum()):,} "
        f"validation_rows={len(validation_frame):,} validation_positives={int(y_valid.sum()):,}"
    )
    # Select the logistic C on the validation window.
    print(f"[IEEE-CIS {config_name}] selecting logistic on validation PR-AUC")
    best_logistic, logistic_results = select_supervised_on_validation(
        ieee_logistic_factory,
        LOGISTIC_CANDIDATES,
        x_train,
        y_train,
        x_valid,
        y_valid,
    )
    # Print the selected logistic setting.
    print(
        f"[IEEE-CIS {config_name}] logistic selected {best_logistic['params']} "
        f"validation_pr_auc={best_logistic['validation_pr_auc']:.4f}"
    )
    # Select the XGBoost settings on the validation window.
    print(f"[IEEE-CIS {config_name}] selecting xgboost on validation PR-AUC")
    best_xgboost, xgboost_results = select_supervised_on_validation(
        partial(ieee_xgboost_factory, n_jobs=1),
        XGBOOST_CANDIDATES,
        x_train,
        y_train,
        x_valid,
        y_valid,
        parallel_n_jobs=6,
    )
    # Print the selected XGBoost setting.
    print(
        f"[IEEE-CIS {config_name}] xgboost selected {best_xgboost['params']} "
        f"validation_pr_auc={best_xgboost['validation_pr_auc']:.4f}"
    )
    # Fit the selected logistic settings and choose its validation threshold.
    logistic_result = fit_selected_validation(
        ieee_logistic_factory,
        best_logistic["params"],
        x_train,
        y_train,
        x_valid,
        y_valid,
    )
    # Print the logistic validation metrics.
    print_metric_block(f"IEEE-CIS {config_name}", "logistic validation", logistic_result["validation_metrics"])
    # Fit the selected XGBoost settings and choose its validation threshold.
    xgboost_result = fit_selected_validation(
        ieee_xgboost_factory,
        best_xgboost["params"],
        x_train,
        y_train,
        x_valid,
        y_valid,
    )
    # Print the XGBoost validation metrics.
    print_metric_block(f"IEEE-CIS {config_name}", "xgboost validation", xgboost_result["validation_metrics"])
    # Compute training-only medians and fill the train and validation frames for the IF baseline.
    median_values, train_filled, filled = median_fill(
        train_frame,
        kept_features,
        validation_frame,
    )
    # Read the filled validation frame.
    validation_filled = filled[0]
    # Build the unlabelled IF training matrix.
    x_if_train = feature_matrix(train_filled, kept_features)
    # Build the IF validation matrix from the same recorded fill.
    x_if_valid = feature_matrix(validation_filled, kept_features)
    # Select the IF settings on the validation window only.
    print(f"[IEEE-CIS {config_name}] selecting isolation forest on validation PR-AUC")
    best_if, if_results = select_isolation_forest_on_validation(
        ISOLATION_FOREST_CANDIDATES,
        x_if_train,
        y_valid,
        x_if_valid,
    )
    # Print the selected IF setting.
    print(
        f"[IEEE-CIS {config_name}] isolation_forest selected {best_if['params']} "
        f"validation_pr_auc={best_if['validation_pr_auc']:.4f}"
    )
    # Fit the selected IF settings and choose its validation threshold.
    if_result = fit_selected_isolation_forest(
        best_if["params"],
        x_if_train,
        y_valid,
        x_if_valid,
    )
    # Print the IF validation metrics.
    print_metric_block(f"IEEE-CIS {config_name}", "isolation_forest validation", if_result["validation_metrics"])
    # Prepare the common evidence fields.
    common = {
        "config": config_name,
        "stage": "dev",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "train_steps": [int(train_frame["step"].min()), int(train_frame["step"].max())],
        "validation_steps": [int(validation_frame["step"].min()), int(validation_frame["step"].max())],
        "train_rows": int(len(train_frame)),
        "train_positives": int(y_train.sum()),
        "validation_rows": int(len(validation_frame)),
        "validation_positives": int(y_valid.sum()),
        "features": list(kept_features),
        "manifest_features": list(manifest_features),
        "dropped_columns": dropped,
        "test_labels_loaded": False,
    }
    # Build the logistic freeze payload.
    logistic_payload = {
        **common,
        "estimator": "logistic",
        "selected_params": best_logistic["params"],
        "selection_validation_pr_auc": best_logistic["validation_pr_auc"],
        "selection_validation_roc_auc": best_logistic["validation_roc_auc"],
        "candidate_results": logistic_results,
        "threshold": logistic_result["threshold"],
        "threshold_rule": logistic_result["threshold_rule"],
        "validation_metrics": logistic_result["validation_metrics"],
        "grid_edges": grid_edge_flags(best_logistic["params"], LOGISTIC_CANDIDATES),
        "fit_uses_labels": True,
        **logistic_preprocessing_record(logistic_result["model"], kept_features),
    }
    # Build the XGBoost freeze payload.
    xgboost_payload = {
        **common,
        "estimator": "xgboost",
        "selected_params": best_xgboost["params"],
        "selection_validation_pr_auc": best_xgboost["validation_pr_auc"],
        "selection_validation_roc_auc": best_xgboost["validation_roc_auc"],
        "candidate_results": xgboost_results,
        "threshold": xgboost_result["threshold"],
        "threshold_rule": xgboost_result["threshold_rule"],
        "validation_metrics": xgboost_result["validation_metrics"],
        "grid_edges": grid_edge_flags(best_xgboost["params"], XGBOOST_CANDIDATES),
        "fit_uses_labels": True,
        "imputation_medians": None,
        "scaler": None,
    }
    # Build the Isolation Forest freeze payload.
    if_payload = {
        **common,
        "estimator": "isolation_forest",
        "selected_params": best_if["params"],
        "selection_validation_pr_auc": best_if["validation_pr_auc"],
        "selection_validation_roc_auc": best_if["validation_roc_auc"],
        "candidate_results": if_results,
        "threshold": if_result["threshold"],
        "threshold_rule": if_result["threshold_rule"],
        "validation_metrics": if_result["validation_metrics"],
        "grid_edges": grid_edge_flags(best_if["params"], ISOLATION_FOREST_CANDIDATES),
        "fit_uses_labels": False,
        "imputation_medians": median_values,
        "scaler": None,
    }
    # Keep the fitted models for diagnostics.
    models = {
        "logistic": logistic_result["model"],
        "xgboost": xgboost_result["model"],
        "isolation_forest": if_result["model"],
    }
    # Save every frozen estimator record.
    frozen = {
        "logistic": freeze_estimator(config_name, "logistic", models["logistic"], logistic_payload, artifact_root),
        "xgboost": freeze_estimator(config_name, "xgboost", models["xgboost"], xgboost_payload, artifact_root),
        "isolation_forest": freeze_estimator(
            config_name,
            "isolation_forest",
            models["isolation_forest"],
            if_payload,
            artifact_root,
        ),
    }
    # Run the required saved-estimator, shuffle, ablation, and drop-top diagnostics.
    audits, shuffle, layer_ablation, drop_top = run_validation_diagnostics(
        config_name,
        kept_features,
        manifest,
        x_train,
        y_train,
        x_valid,
        y_valid,
        models,
        {
            "logistic": best_logistic["params"],
            "xgboost": best_xgboost["params"],
        },
        {
            "logistic": logistic_result["validation_metrics"],
            "xgboost": xgboost_result["validation_metrics"],
        },
    )
    # Build the development record for this configuration.
    result = {
        "config": config_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "train_steps": common["train_steps"],
        "validation_steps": common["validation_steps"],
        "train_rows": common["train_rows"],
        "train_positives": common["train_positives"],
        "validation_rows": common["validation_rows"],
        "validation_positives": common["validation_positives"],
        "features": list(kept_features),
        "manifest_features": list(manifest_features),
        "dropped_columns": dropped,
        "frozen": frozen,
        "feature_audit": audits,
        "label_shuffle": shuffle,
        "layer_ablation": layer_ablation,
        "drop_top_feature": drop_top,
        "test_labels_loaded": False,
    }
    # Save a per-configuration result so concurrent or repeated runs cannot erase it.
    save_json(Path(artifact_root) / config_name / "dev_result.json", result)
    # Append one completion entry to the development run log.
    append_jsonl(
        Path(artifact_root) / "dev_runs.jsonl",
        {
            "stage": "dev",
            "config": config_name,
            "train_rows": common["train_rows"],
            "validation_rows": common["validation_rows"],
            "logistic": frozen["logistic"]["selected_params"],
            "xgboost": frozen["xgboost"]["selected_params"],
            "isolation_forest": frozen["isolation_forest"]["selected_params"],
            "test_labels_loaded": False,
        },
    )
    # Return the completed configuration result.
    return result


# Reuse frozen estimators to finish diagnostics after a selection run was interrupted.
def run_existing_config_diagnostics(config_name, input_csv, feature_root, artifact_root):
    # Print the recovery heading.
    print(f"[IEEE-CIS {config_name}] diagnostics-only recovery (train/validation only)")
    # Resolve the configuration artifact directory.
    directory = Path(artifact_root) / str(config_name)
    # Prepare the frozen records and fitted estimators.
    frozen = {}
    # Prepare the fitted estimators.
    models = {}
    # Walk every required estimator in the frozen order.
    for estimator_name in ("logistic", "xgboost", "isolation_forest"):
        # Resolve the freeze record path.
        record_path = directory / f"frozen_{estimator_name}.json"
        # Refuse a missing record rather than rerunning selection silently.
        if not record_path.is_file():
            # Explain the missing input.
            raise FileNotFoundError(f"missing frozen record for recovery: {record_path}")
        # Read the freeze record.
        record = load_json(record_path)
        # Load the fitted estimator.
        model = joblib.load(directory / f"frozen_{estimator_name}.joblib")
        # Keep the record and model.
        frozen[estimator_name] = record
        models[estimator_name] = model
    # Read the frozen feature contract from the logistic record.
    kept_features = [str(name) for name in frozen["logistic"]["features"]]
    # Require every frozen estimator to share the same feature order.
    for estimator_name, record in frozen.items():
        # Compare the recorded feature order.
        if [str(name) for name in record["features"]] != kept_features:
            # Stop rather than mixing contracts.
            raise RuntimeError(f"{config_name}/{estimator_name} frozen feature order differs")
    # Load only the train and validation windows.
    frame, manifest_features, manifest = load_ieee_cis_frame(
        config_name,
        windows=("train", "validation"),
        allow_test=False,
        input_csv=input_csv,
        feature_root=feature_root,
    )
    # Split the two loaded windows.
    windows = split_ieee_cis(frame)
    # Require both development windows to exist.
    if "train" not in windows or "validation" not in windows:
        # Stop rather than diagnose an incomplete protocol.
        raise RuntimeError(f"{config_name} recovery requires train and validation windows")
    # Name the training window.
    train_frame = windows["train"]
    # Name the validation window.
    validation_frame = windows["validation"]
    # Print the required time-split ranges and counts.
    print_time_splits(f"IEEE-CIS {config_name}", windows)
    # Rebuild the frozen training matrix.
    x_train = feature_matrix(train_frame, kept_features)
    # Read training labels positionally.
    y_train = train_frame["label"].to_numpy(dtype=int)
    # Rebuild the frozen validation matrix.
    x_valid = feature_matrix(validation_frame, kept_features)
    # Read validation labels positionally.
    y_valid = validation_frame["label"].to_numpy(dtype=int)
    # Print the recovered feature and row counts.
    print(
        f"[IEEE-CIS {config_name}] recovered features={len(kept_features)} "
        f"train_rows={len(train_frame):,} validation_rows={len(validation_frame):,}"
    )
    # Build the selected-settings mapping.
    selected_params = {
        name: record["selected_params"]
        for name, record in frozen.items()
    }
    # Build the validation-metrics mapping.
    validation_metrics = {
        name: record["validation_metrics"]
        for name, record in frozen.items()
    }
    # Run the required diagnostics against the frozen estimators.
    audits, shuffle, layer_ablation, drop_top = run_validation_diagnostics(
        config_name,
        kept_features,
        manifest,
        x_train,
        y_train,
        x_valid,
        y_valid,
        models,
        selected_params,
        validation_metrics,
    )
    # Read the shared common fields from the logistic freeze record.
    source = frozen["logistic"]
    # Build the recovered development record.
    result = {
        "config": config_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "train_steps": source["train_steps"],
        "validation_steps": source["validation_steps"],
        "train_rows": source["train_rows"],
        "train_positives": source["train_positives"],
        "validation_rows": source["validation_rows"],
        "validation_positives": source["validation_positives"],
        "features": kept_features,
        "manifest_features": source["manifest_features"],
        "dropped_columns": source["dropped_columns"],
        "frozen": frozen,
        "feature_audit": audits,
        "label_shuffle": shuffle,
        "layer_ablation": layer_ablation,
        "drop_top_feature": drop_top,
        "test_labels_loaded": False,
        "diagnostics_recovered": True,
    }
    # Save a per-configuration result so concurrent or repeated runs cannot erase it.
    save_json(directory / "dev_result.json", result)
    # Append one completion entry to the development run log.
    append_jsonl(
        Path(artifact_root) / "dev_runs.jsonl",
        {
            "stage": "dev",
            "config": config_name,
            "train_rows": source["train_rows"],
            "validation_rows": source["validation_rows"],
            "logistic": selected_params["logistic"],
            "xgboost": selected_params["xgboost"],
            "isolation_forest": selected_params["isolation_forest"],
            "test_labels_loaded": False,
            "diagnostics_recovered": True,
        },
    )
    # Return the completed configuration result.
    return result


# Run the development stage for every requested configuration.
def run_dev(config_names, input_csv, feature_root, artifact_root, diagnostics_only=False):
    # Refuse an empty configuration list.
    if not config_names:
        # Explain the requirement.
        raise ValueError("at least one IEEE-CIS configuration is required")
    # Prepare the per-configuration results.
    results = {}
    # Walk every requested configuration in the frozen order.
    for config_name in config_names:
        # Reuse frozen estimators when only diagnostics are requested.
        if diagnostics_only:
            # Finish diagnostics for the existing frozen artifacts.
            results[config_name] = run_existing_config_diagnostics(
                config_name,
                input_csv,
                feature_root,
                artifact_root,
            )
        # Otherwise run the full validation-only development stage.
        else:
            # Run the configuration with train and validation data only.
            results[config_name] = run_config(config_name, input_csv, feature_root, artifact_root)
        # Release the configuration frames before the next one.
        gc.collect()
    # Build the combined development payload.
    payload = {
        "stage": "dev",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(input_csv),
        "feature_root": str(feature_root),
        "artifact_root": str(artifact_root),
        "test_labels_loaded": False,
        "configs": results,
    }
    # Save the combined development results.
    results_path = Path(artifact_root) / "dev_results.json"
    # Save the combined payload.
    save_json(results_path, payload)
    # Print the combined artifact location.
    print(f"[IEEE-CIS] development results saved to {results_path}")
    # Return the combined payload.
    return payload


# Parse arguments and dispatch the development stage.
def main():
    # Build the CLI.
    parser = argparse.ArgumentParser(description="Run the IEEE-CIS validation-only development stage.")
    # Require the development stage; no final stage exists in this round.
    parser.add_argument("--stage", choices=("dev",), required=True)
    # Allow one or more frozen configurations.
    parser.add_argument("--configs", nargs="+", choices=CONFIG_NAMES, default=list(CONFIG_NAMES))
    # Allow an explicit raw input path.
    parser.add_argument("--input", default=str(INPUT_PATH))
    # Allow an explicit frozen feature root.
    parser.add_argument("--feature-root", default=str(FEATURE_ROOT))
    # Allow an explicit gitignored artifact root.
    parser.add_argument("--artifact-root", default=str(ARTIFACT_ROOT))
    # Allow diagnostics to reuse frozen estimators after a selection-only run.
    parser.add_argument("--diagnostics-only", action="store_true")
    # Parse the arguments.
    args = parser.parse_args()
    # Run the requested development configurations.
    run_dev(
        list(dict.fromkeys(args.configs)),
        Path(args.input),
        Path(args.feature_root),
        Path(args.artifact_root),
        diagnostics_only=args.diagnostics_only,
    )


# Guard the CLI entry point.
if __name__ == "__main__":
    # Start the development stage.
    main()
