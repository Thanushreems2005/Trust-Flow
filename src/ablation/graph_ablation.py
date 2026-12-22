# Purpose: Measure whether the six M4 graph features add validation PR-AUC over the same estimator without them.
# Inputs: In-memory pandas feature matrices, binary labels, step numbers, a frozen estimator factory/params, and a test-step range.
# Outputs: Full and ablated PR-AUC/ROC-AUC, row/positive counts, a paired 24-step-block bootstrap CI, and a pre-registered rule.
# How to run: Imported by tests/test_graph_ablation.py; a later round may call it from a labelled runner.
# Used by: the A8a graph-layer ablation tests; this module never reads data files, writes models, or scores test-window rows.

# Use numpy for array guards, block grouping, and percentile intervals.
import numpy as np

# Use scikit-learn for the same ranking metrics as the frozen pipeline.
from sklearn.metrics import average_precision_score, roc_auc_score

# Name the six frozen M4 graph features in manifest order.
GRAPH_FEATURES = (
    # Count prior incoming events in the last 24 steps.
    "recipient_in_degree_24h",
    # Count every prior incoming event.
    "recipient_in_degree_total",
    # Count earlier same-step incoming events.
    "recipient_in_degree_this_step",
    # Count distinct prior incoming senders.
    "recipient_distinct_senders_total",
    # Record the age since the recipient was first seen.
    "recipient_age_steps",
    # Compare the day window with the week window.
    "recipient_burst_ratio",
)

# Use the pre-registered bootstrap resample count.
BOOTSTRAP_RESAMPLES = 2000

# Use the pre-registered bootstrap seed.
BOOTSTRAP_SEED = 2026

# Resample contiguous 24-step blocks so time order is partly preserved.
BLOCK_STEPS = 24

# Report a two-sided ninety-five percent interval.
CI_LEVEL = 0.95

# Require at least a five percent relative PR-AUC drop for support.
RELATIVE_DROP_THRESHOLD = 0.05

# Use the exact pre-registered supported rule string.
GRAPH_SUPPORTED = "graph supported"

# Use the exact pre-registered not-supported rule string.
GRAPH_NOT_SUPPORTED = "graph not supported"

# Use the exact pre-registered inconclusive rule string.
INCONCLUSIVE = "INCONCLUSIVE"


# Remove exactly the declared graph features while preserving the caller's feature order.
def select_ablated_features(features, graph_features=GRAPH_FEATURES):
    # Copy the caller's feature order so the ablated matrix stays deterministic.
    feature_list = list(features)
    # Copy the graph list so callers cannot mutate the module constant.
    graph_list = list(graph_features)
    # Refuse duplicate feature names because removal would be ambiguous.
    if len(set(feature_list)) != len(feature_list):
        # Report the duplicate-name problem.
        raise ValueError("features contain duplicates")
    # Refuse an empty graph list because the ablation would be a no-op.
    if not graph_list:
        # Report the empty-list problem.
        raise ValueError("graph_features must not be empty")
    # Find every declared graph feature that is absent from the input list.
    missing = [name for name in graph_list if name not in feature_list]
    # Refuse a partial graph layer rather than silently ablating a different set.
    if missing:
        # Report exactly which graph features are missing.
        raise ValueError(f"graph features missing from feature list: {missing}")
    # Materialise the graph names as a set for fast membership checks.
    graph_set = set(graph_list)
    # Keep every non-graph feature in its original order.
    kept = [name for name in feature_list if name not in graph_set]
    # Refuse an ablation that leaves no features to fit.
    if not kept:
        # Report the empty-ablated-matrix problem.
        raise ValueError("ablation leaves no features")
    # Return the kept features and the removed graph features.
    return kept, graph_list


# Refuse any step that falls inside the forbidden test window.
def assert_no_test_rows(steps, test_range):
    # Read the step numbers as finite floats.
    values = np.asarray(steps, dtype=float)
    # Require a two-value inclusive range.
    low, high = test_range
    # Refuse a malformed range before comparing steps.
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        # Report the malformed range.
        raise ValueError("test_range must be a finite (low, high) pair")
    # Refuse non-finite step values because they cannot be placed in a window.
    if not np.isfinite(values).all():
        # Report the non-finite steps.
        raise ValueError("steps contain non-finite values")
    # Detect any step inside the forbidden test window.
    if np.any((values >= low) & (values <= high)):
        # Report the test-row violation with the frozen audit message.
        raise ValueError("test rows are forbidden in graph ablations")
    # Return None explicitly so the guard reads as a check.
    return None


# Require named columns so the helper can select the full and ablated matrices.
def _validate_columns(x_values, features, name):
    # Read the available column names without requiring a DataFrame subclass.
    available = list(getattr(x_values, "columns", []))
    # Refuse a matrix without named columns.
    if not available:
        # Report the missing-column contract.
        raise ValueError(f"{name} must be a pandas DataFrame with named columns")
    # Find every requested feature that is absent.
    missing = [feature for feature in features if feature not in available]
    # Refuse missing features before any fit.
    if missing:
        # Report exactly which features are missing.
        raise ValueError(f"{name} is missing features: {missing}")


# Require aligned, non-empty, binary, two-class windows before fitting.
def _validate_windows(x_train, y_train, train_steps, x_valid, y_valid, valid_steps):
    # Require equal training lengths across matrix, labels, and steps.
    if not (len(x_train) == len(y_train) == len(train_steps)):
        # Report the training-length mismatch.
        raise ValueError("training lengths differ")
    # Require equal validation lengths across matrix, labels, and steps.
    if not (len(x_valid) == len(y_valid) == len(valid_steps)):
        # Report the validation-length mismatch.
        raise ValueError("validation lengths differ")
    # Refuse empty windows because PR-AUC would be undefined.
    if len(x_train) == 0 or len(x_valid) == 0:
        # Report the empty-window problem.
        raise ValueError("train and validation windows must be non-empty")
    # Read training labels as floats so NaN is detectable.
    train_labels = np.asarray(y_train, dtype=float)
    # Read validation labels as floats so NaN is detectable.
    valid_labels = np.asarray(y_valid, dtype=float)
    # Refuse NaN training labels.
    if not np.isfinite(train_labels).all():
        # Report the training-label problem.
        raise ValueError("training labels contain NaN")
    # Refuse NaN validation labels.
    if not np.isfinite(valid_labels).all():
        # Report the validation-label problem.
        raise ValueError("validation labels contain NaN")
    # Require binary training labels.
    if not np.isin(train_labels, (0.0, 1.0)).all():
        # Report the training-label contract.
        raise ValueError("training labels must be binary 0/1")
    # Require binary validation labels.
    if not np.isin(valid_labels, (0.0, 1.0)).all():
        # Report the validation-label contract.
        raise ValueError("validation labels must be binary 0/1")
    # Require both training classes so the estimator can fit.
    if train_labels.min() == train_labels.max():
        # Report the single-class training window.
        raise ValueError("training labels must contain both classes")
    # Require both validation classes so PR-AUC and ROC-AUC are defined.
    if valid_labels.min() == valid_labels.max():
        # Report the single-class validation window.
        raise ValueError("validation labels must contain both classes")


# Compute the four reported values for one fitted model.
def _metric_block(y_true, scores):
    # Read labels as a flat integer array.
    labels = np.asarray(y_true, dtype=int)
    # Read scores as a flat float array.
    values = np.asarray(scores, dtype=float)
    # Refuse NaN or infinite scores instead of reporting a misleading metric.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError("scores contain NaN")
    # Return PR-AUC, ROC-AUC, scored rows, and positives.
    return {
        # Use average precision to match the frozen pipeline's PR-AUC.
        "pr_auc": float(average_precision_score(labels, values)),
        # Use the standard ROC-AUC.
        "roc_auc": float(roc_auc_score(labels, values)),
        # Record the number of scored validation rows.
        "rows": int(labels.size),
        # Record the number of scored positives.
        "positives": int(labels.sum()),
    }


# Resample paired 24-step blocks and return a percentile interval for the PR-AUC difference.
def paired_block_bootstrap_ci(
    y_true,
    full_scores,
    ablated_scores,
    steps,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    block_steps=BLOCK_STEPS,
    ci_level=CI_LEVEL,
):
    # Read labels as floats so NaN is detectable before the integer cast.
    labels = np.asarray(y_true, dtype=float)
    # Read full-model scores as floats.
    full = np.asarray(full_scores, dtype=float)
    # Read ablated-model scores as floats.
    ablated = np.asarray(ablated_scores, dtype=float)
    # Read step numbers as floats.
    step_values = np.asarray(steps, dtype=float)
    # Require every paired array to have the same length.
    if not (len(labels) == len(full) == len(ablated) == len(step_values)):
        # Report the paired-length mismatch.
        raise ValueError("bootstrap lengths differ")
    # Refuse NaN labels.
    if not np.isfinite(labels).all():
        # Report the label problem.
        raise ValueError("bootstrap labels contain NaN")
    # Require binary labels.
    if not np.isin(labels, (0.0, 1.0)).all():
        # Report the label contract.
        raise ValueError("bootstrap labels must be binary 0/1")
    # Refuse NaN full-model scores.
    if not np.isfinite(full).all():
        # Report the full-score problem.
        raise ValueError("full scores contain NaN")
    # Refuse NaN ablated-model scores.
    if not np.isfinite(ablated).all():
        # Report the ablated-score problem.
        raise ValueError("ablated scores contain NaN")
    # Refuse NaN steps.
    if not np.isfinite(step_values).all():
        # Report the step problem.
        raise ValueError("bootstrap steps contain NaN")
    # Require a positive resample count.
    if int(n_resamples) < 1:
        # Report the resample-count problem.
        raise ValueError("n_resamples must be positive")
    # Require a positive block width.
    if int(block_steps) < 1:
        # Report the block-width problem.
        raise ValueError("block_steps must be positive")
    # Require a valid two-sided interval level.
    if not (0.0 < float(ci_level) < 1.0):
        # Report the interval-level problem.
        raise ValueError("ci_level must be between 0 and 1")
    # Cast labels to integers only after the finite and binary checks.
    labels = labels.astype(int)
    # Compute the observed PR-AUC difference on the full validation window.
    point_estimate = float(
        average_precision_score(labels, full) - average_precision_score(labels, ablated)
    )
    # Anchor block boundaries at the first observed step.
    origin = float(step_values.min())
    # Group contiguous 24-step ranges into block identifiers.
    block_ids = np.floor((step_values - origin) / float(block_steps)).astype(int)
    # Materialise one row-index array per block in ascending block order.
    groups = [np.flatnonzero(block_ids == value) for value in np.unique(block_ids)]
    # Require at least two blocks so resampling can actually vary the sample.
    if len(groups) < 2:
        # Report the insufficient-block problem.
        raise ValueError("bootstrap needs at least two step blocks")
    # Seed the generator so the interval is reproducible.
    rng = np.random.default_rng(seed)
    # Collect one defined difference per resample.
    differences = []
    # Draw the pre-registered number of block resamples.
    for _ in range(int(n_resamples)):
        # Choose whole blocks with replacement, preserving order inside each block.
        chosen = rng.integers(0, len(groups), size=len(groups))
        # Concatenate the chosen block row indices.
        index = np.concatenate([groups[position] for position in chosen])
        # Read the resampled labels.
        resampled_labels = labels[index]
        # Skip a resample that lost one class because PR-AUC is undefined.
        if resampled_labels.min() == resampled_labels.max():
            # Move to the next resample.
            continue
        # Compute the resampled full-model PR-AUC.
        resampled_full = average_precision_score(resampled_labels, full[index])
        # Compute the resampled ablated-model PR-AUC.
        resampled_ablated = average_precision_score(resampled_labels, ablated[index])
        # Store the paired difference.
        differences.append(float(resampled_full - resampled_ablated))
    # Require at least two defined resamples for a percentile interval.
    if len(differences) < 2:
        # Report the degenerate-bootstrap problem.
        raise ValueError("bootstrap produced fewer than two defined resamples")
    # Split the tail probability evenly for a two-sided interval.
    tail = (1.0 - float(ci_level)) / 2.0
    # Compute the lower and upper percentile endpoints.
    ci_low, ci_high = np.percentile(differences, [tail * 100.0, (1.0 - tail) * 100.0])
    # Return the interval and the pre-registered settings used.
    return {
        # Store the observed difference.
        "point_estimate": point_estimate,
        # Store the lower endpoint.
        "ci_low": float(ci_low),
        # Store the upper endpoint.
        "ci_high": float(ci_high),
        # Record the requested resample count.
        "n_resamples": int(n_resamples),
        # Record how many resamples were defined.
        "valid_resamples": int(len(differences)),
        # Record the seed for reproducibility.
        "seed": int(seed),
        # Record the block width.
        "block_steps": int(block_steps),
        # Record the interval level.
        "ci_level": float(ci_level),
    }


# Apply the pre-registered graph-support rule to a point estimate and interval.
def classify_graph_support(
    full_pr_auc,
    ablated_pr_auc,
    ci_low,
    ci_high,
    relative_drop_threshold=RELATIVE_DROP_THRESHOLD,
):
    # Read the full PR-AUC as a float.
    full_value = float(full_pr_auc)
    # Read the ablated PR-AUC as a float.
    ablated_value = float(ablated_pr_auc)
    # Read the lower interval endpoint as a float.
    low = float(ci_low)
    # Read the upper interval endpoint as a float.
    high = float(ci_high)
    # Require finite inputs.
    if not all(np.isfinite(value) for value in (full_value, ablated_value, low, high)):
        # Report the non-finite input problem.
        raise ValueError("rule inputs must be finite")
    # Require a positive full PR-AUC so the relative drop is defined.
    if full_value <= 0.0:
        # Report the undefined-relative-drop problem.
        raise ValueError("full PR-AUC must be positive")
    # Require an ordered interval.
    if low > high:
        # Report the inverted-interval problem.
        raise ValueError("ci_low must not exceed ci_high")
    # Compute the relative PR-AUC drop from the full model to the ablated model.
    relative_drop = (full_value - ablated_value) / full_value
    # Support the graph layer only for a large enough drop with a strictly positive lower bound.
    if relative_drop >= float(relative_drop_threshold) and low > 0.0:
        # Return the pre-registered supported string.
        return GRAPH_SUPPORTED
    # Reject the graph layer whenever the interval includes zero.
    if low <= 0.0 <= high:
        # Return the pre-registered not-supported string.
        return GRAPH_NOT_SUPPORTED
    # Otherwise the evidence is too weak or points the wrong way.
    return INCONCLUSIVE


# Fit the full and ablated estimators, score validation, and apply the pre-registered rule.
def run_graph_ablation(
    features,
    estimator_factory,
    params,
    x_train,
    y_train,
    train_steps,
    x_valid,
    y_valid,
    valid_steps,
    test_range,
    graph_features=GRAPH_FEATURES,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    block_steps=BLOCK_STEPS,
    ci_level=CI_LEVEL,
    relative_drop_threshold=RELATIVE_DROP_THRESHOLD,
):
    # Copy the feature order so the caller's list is never mutated.
    feature_list = list(features)
    # Remove exactly the declared graph features.
    kept, removed = select_ablated_features(feature_list, graph_features)
    # Refuse test rows in the training window before any fit.
    assert_no_test_rows(train_steps, test_range)
    # Refuse test rows in the validation window before any fit.
    assert_no_test_rows(valid_steps, test_range)
    # Require aligned, non-empty, binary, two-class windows.
    _validate_windows(x_train, y_train, train_steps, x_valid, y_valid, valid_steps)
    # Require every full-model training column.
    _validate_columns(x_train, feature_list, "x_train")
    # Require every full-model validation column.
    _validate_columns(x_valid, feature_list, "x_valid")
    # Build the full training matrix in caller order.
    x_train_full = x_train.loc[:, feature_list]
    # Build the full validation matrix in caller order.
    x_valid_full = x_valid.loc[:, feature_list]
    # Build the ablated training matrix in the same order.
    x_train_ablated = x_train.loc[:, kept]
    # Build the ablated validation matrix in the same order.
    x_valid_ablated = x_valid.loc[:, kept]
    # Read training labels as integers after the guards.
    train_labels = np.asarray(y_train, dtype=int)
    # Read validation labels as integers after the guards.
    valid_labels = np.asarray(y_valid, dtype=int)
    # Fit the full estimator with the frozen factory and hyperparameters.
    full_model = estimator_factory(params, train_labels)
    # Fit on every declared feature.
    full_model.fit(x_train_full, train_labels)
    # Score the validation rows with the full model.
    full_scores = np.asarray(full_model.predict_proba(x_valid_full)[:, 1], dtype=float)
    # Fit the ablated estimator with the same factory and hyperparameters.
    ablated_model = estimator_factory(params, train_labels)
    # Fit on the training rows with the graph features removed.
    ablated_model.fit(x_train_ablated, train_labels)
    # Score the same validation rows with the ablated model.
    ablated_scores = np.asarray(ablated_model.predict_proba(x_valid_ablated)[:, 1], dtype=float)
    # Compute the full-model metric block.
    full_metrics = _metric_block(valid_labels, full_scores)
    # Compute the ablated-model metric block.
    ablated_metrics = _metric_block(valid_labels, ablated_scores)
    # Resample paired blocks and compute the PR-AUC difference interval.
    bootstrap = paired_block_bootstrap_ci(
        valid_labels,
        full_scores,
        ablated_scores,
        valid_steps,
        n_resamples=n_resamples,
        seed=seed,
        block_steps=block_steps,
        ci_level=ci_level,
    )
    # Apply the pre-registered rule to the observed metrics and interval.
    rule = classify_graph_support(
        full_metrics["pr_auc"],
        ablated_metrics["pr_auc"],
        bootstrap["ci_low"],
        bootstrap["ci_high"],
        relative_drop_threshold=relative_drop_threshold,
    )
    # Compute the observed relative drop for the report.
    relative_drop = (
        (full_metrics["pr_auc"] - ablated_metrics["pr_auc"]) / full_metrics["pr_auc"]
        if full_metrics["pr_auc"] > 0.0
        else float("nan")
    )
    # Return every reported value in one dictionary.
    return {
        # Record the six removed graph features.
        "graph_features": removed,
        # Record the full feature order.
        "features_full": feature_list,
        # Record the ablated feature order.
        "features_ablated": kept,
        # Record the full-model metrics.
        "full": full_metrics,
        # Record the ablated-model metrics.
        "ablated": ablated_metrics,
        # Record the observed PR-AUC difference.
        "delta_pr_auc": float(full_metrics["pr_auc"] - ablated_metrics["pr_auc"]),
        # Record the observed relative drop.
        "relative_drop": float(relative_drop),
        # Record the bootstrap interval details.
        "bootstrap": bootstrap,
        # Record the pre-registered rule outcome.
        "rule": rule,
    }
