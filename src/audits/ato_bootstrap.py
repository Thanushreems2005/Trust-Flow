# Purpose: Hold the pure account-clustered bootstrap helpers for the A14 Model B OOF study.
# Inputs: In-memory score, label, step, and account-id arrays plus frozen bootstrap settings only; no file, model, or artifact I/O.
# Outputs: Account-cluster resamples, descriptive point metrics with percentile 95% CIs, and a paired PR-AUC difference bootstrap.
# How to run: Imported by tests/test_ato_bootstrap.py and src/audits/step_run_ato_bootstrap.py.
# Used by: the A14 ato-bootstrap one-shot run; every helper is descriptive only with no pass/fail rule.

# Use numpy for array validation, deterministic sampling, and percentile intervals.
import numpy as np

# Use scikit-learn for the same ranking metrics as the frozen pipeline.
from sklearn.metrics import average_precision_score, roc_auc_score

# Freeze the Model B test-window steps so no helper can score steps 1057-1560.
MODEL_B_TEST_RANGE = (1057, 1560)

# Freeze the Model B logistic threshold recorded in models/model_b/dev_selection.json.
FROZEN_THRESHOLD = 0.9896317955829664

# Freeze the recorded Model B logistic OOF PR-AUC used by gate 1.
RECORDED_OOF_PR_AUC = 0.3417558006479408

# Freeze the recorded number of finite full OOF scored rows.
EXPECTED_OOF_ROWS = 110016

# Freeze the recorded number of positive labels in the full OOF rows.
EXPECTED_OOF_POSITIVES = 458

# Freeze the recorded inclusive step range of the full OOF rows.
EXPECTED_OOF_STEPS = (803, 1056)

# Freeze the recorded true-positive count at the frozen threshold.
EXPECTED_OOF_TP = 150

# Freeze the recorded false-positive count at the frozen threshold.
EXPECTED_OOF_FP = 150

# Freeze the recorded ablated Model B logistic OOF PR-AUC from docs/graph-ablation-raw.json.
RECORDED_ABLATED_PR_AUC = 0.317517

# Use the pre-registered bootstrap resample count.
BOOTSTRAP_RESAMPLES = 2000

# Use the pre-registered bootstrap seed.
BOOTSTRAP_SEED = 2026

# Report a two-sided ninety-five percent percentile interval.
CI_LEVEL = 0.95

# List the five descriptive metrics reported by the full bootstrap.
DESCRIPTIVE_METRICS = (
    # Report ranking average precision.
    "pr_auc",
    # Report ranking ROC-AUC.
    "roc_auc",
    # Report precision at the frozen decision threshold.
    "precision_at_threshold",
    # Report recall at the frozen decision threshold.
    "recall_at_threshold",
    # Report the share of ATO accounts with at least one threshold alert.
    "accounts_caught_share",
)


# Refuse any step that falls inside the forbidden Model B test window.
def assert_no_test_steps(steps, test_range=MODEL_B_TEST_RANGE):
    # Read step values as floats so finite checks are explicit.
    values = np.asarray(steps, dtype=float)
    # Unpack the forbidden inclusive range endpoints.
    low, high = test_range
    # Refuse a malformed forbidden range before comparing values.
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        # Report the malformed range.
        raise ValueError("test_range must be a finite (low, high) pair")
    # Refuse non-finite step values because they cannot be placed in time.
    if not np.isfinite(values).all():
        # Report the non-finite step problem.
        raise ValueError("steps contain non-finite values")
    # Detect any step inside the inclusive Model B test window.
    if np.any((values >= low) & (values <= high)):
        # Stop before any bootstrap or metric can use test-window rows.
        raise ValueError(f"Model B test-window steps {int(low)}-{int(high)} are forbidden")
    # Return None so the guard reads as a check.
    return None


# Read one one-dimensional float score vector and refuse non-finite values.
def _scores_array(scores, name="scores"):
    # Convert scores to float64 for deterministic comparisons and metrics.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError(f"{name} must be one-dimensional")
    # Refuse non-finite scores because metrics need defined values.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError(f"{name} contain non-finite values")
    # Return the validated scores.
    return values


# Read one one-dimensional int64 label vector and require binary labels.
def _labels_array(labels, require_two_classes=False):
    # Convert labels to int64 so arithmetic stays exact.
    values = np.asarray(labels, dtype=np.int64)
    # Require a one-dimensional label vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("labels must be one-dimensional")
    # Refuse empty labels because metrics are undefined.
    if values.size == 0:
        # Report the empty-label problem.
        raise ValueError("labels must be non-empty")
    # Refuse labels outside the frozen binary contract.
    if not np.isin(values, (0, 1)).all():
        # Report the invalid label values.
        raise ValueError("labels must be binary 0/1")
    # Require both classes when the caller is about to compute ranking metrics.
    if require_two_classes and values.min() == values.max():
        # Report the single-class window problem.
        raise ValueError("labels must contain both classes")
    # Return the validated labels.
    return values


# Read one one-dimensional int64 account-id vector.
def _accounts_array(account_ids):
    # Convert account ids to int64 so grouping stays deterministic.
    values = np.asarray(account_ids, dtype=np.int64)
    # Require a one-dimensional account-id vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("account_ids must be one-dimensional")
    # Refuse empty account ids because resampling needs at least one cluster.
    if values.size == 0:
        # Report the empty-account problem.
        raise ValueError("account_ids must be non-empty")
    # Return the validated account ids.
    return values


# Require every aligned array to have the same number of rows.
def _require_aligned(*arrays):
    # Read the first length as the reference.
    expected = len(arrays[0])
    # Compare every other length with the reference.
    for array in arrays[1:]:
        # Refuse any misaligned pair before indexing.
        if len(array) != expected:
            # Report the observed lengths.
            raise ValueError(f"array lengths differ: {[len(item) for item in arrays]}")
    # Return None so the guard reads as a check.
    return None


# Validate bootstrap controls once before any resampling loop.
def _validate_controls(n_resamples, seed, threshold, ci_level):
    # Require a positive resample count.
    if int(n_resamples) < 1:
        # Report the resample-count problem.
        raise ValueError("n_resamples must be positive")
    # Require an integer seed so numpy can build a deterministic generator.
    if int(seed) != seed:
        # Report the seed problem.
        raise ValueError("seed must be an integer")
    # Require a finite threshold for the binary alert rule.
    if not np.isfinite(float(threshold)):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Require a valid two-sided interval level.
    if not (0.0 < float(ci_level) < 1.0):
        # Report the interval-level problem.
        raise ValueError("ci_level must be between 0 and 1")
    # Return None so the guard reads as a check.
    return None


# Compute the two-sided percentile interval from at least two defined resamples.
def _percentile_interval(values, ci_level):
    # Require at least two defined resamples for a percentile interval.
    if len(values) < 2:
        # Report the degenerate-bootstrap problem.
        raise ValueError("bootstrap produced fewer than two defined resamples")
    # Split the tail probability evenly for a two-sided interval.
    tail = (1.0 - float(ci_level)) / 2.0
    # Compute the lower and upper percentile endpoints.
    low, high = np.percentile(np.asarray(values, dtype=float), [tail * 100.0, (1.0 - tail) * 100.0])
    # Return plain floats for JSON safety.
    return float(low), float(high)


# Iterate account-clustered resamples keeping every row of each chosen account.
def generate_account_resamples(account_ids, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    # Validate account ids before grouping.
    accounts = _accounts_array(account_ids)
    # Require a positive resample count.
    if int(n_resamples) < 1:
        # Report the resample-count problem.
        raise ValueError("n_resamples must be positive")
    # Require an integer seed so numpy can build a deterministic generator.
    if int(seed) != seed:
        # Report the seed problem.
        raise ValueError("seed must be an integer")
    # Sort unique account ids so the draw order is deterministic across runs.
    unique_accounts, inverse = np.unique(accounts, return_inverse=True)
    # Keep the original row positions so repeated draws can gather row indices quickly.
    row_numbers = np.arange(len(accounts), dtype=np.int64)
    # Seed the generator so repeated runs with the same seed draw identical clusters.
    rng = np.random.default_rng(int(seed))
    # Materialise the requested number of draws deterministically.
    for _ in range(int(n_resamples)):
        # Choose whole account clusters with replacement.
        chosen_positions = rng.integers(0, len(unique_accounts), size=len(unique_accounts))
        # Map chosen positions back to account ids, preserving draw multiplicity.
        chosen_accounts = unique_accounts[chosen_positions]
        # Count how many times each unique account cluster was drawn.
        multiplicity = np.bincount(chosen_positions, minlength=len(unique_accounts))
        # Give every original row the draw multiplicity of its account cluster.
        row_take_counts = multiplicity[inverse]
        # Repeat each original row index once per chosen copy of its account cluster.
        row_indices = np.repeat(row_numbers, row_take_counts)
        # Yield the sampled account instances and aligned row indices together.
        yield chosen_accounts, row_indices


# Compute descriptive point metrics including counts and accounts-caught share.
def compute_point_metrics(labels, scores, account_ids, threshold=FROZEN_THRESHOLD):
    # Validate labels and require both classes for ranking metrics.
    labels_int = _labels_array(labels, require_two_classes=True)
    # Validate scores.
    scores_float = _scores_array(scores)
    # Validate account ids.
    accounts = _accounts_array(account_ids)
    # Require aligned labels, scores, and account ids.
    _require_aligned(labels_int, scores_float, accounts)
    # Require a finite threshold.
    if not np.isfinite(float(threshold)):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Apply the frozen threshold to build threshold alerts.
    predicted = scores_float >= float(threshold)
    # Count true positives at the threshold.
    tp = int(np.sum(predicted & (labels_int == 1)))
    # Count false positives at the threshold.
    fp = int(np.sum(predicted & (labels_int == 0)))
    # Count false negatives at the threshold.
    fn = int(np.sum((~predicted) & (labels_int == 1)))
    # Compute precision at the threshold with a zero fallback when no rows alert.
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    # Compute recall at the threshold.
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    # Find every account that has at least one positive row.
    positive_accounts = np.unique(accounts[labels_int == 1])
    # Find every account that has at least one threshold alert.
    alert_accounts = np.unique(accounts[predicted])
    # Count unique ATO accounts.
    ato_accounts = int(len(positive_accounts))
    # Count ATO accounts with at least one alert.
    caught_accounts = int(np.intersect1d(positive_accounts, alert_accounts).size)
    # Compute the share of ATO accounts caught by at least one alert.
    accounts_caught_share = float(caught_accounts / ato_accounts) if ato_accounts > 0 else 0.0
    # Compute PR-AUC and ROC-AUC on the full rows.
    pr_auc = float(average_precision_score(labels_int, scores_float))
    # Compute ROC-AUC on the full rows.
    roc_auc = float(roc_auc_score(labels_int, scores_float))
    # Return every descriptive point value and supporting count.
    return {
        # Record the ranking PR-AUC.
        "pr_auc": pr_auc,
        # Record the ranking ROC-AUC.
        "roc_auc": roc_auc,
        # Record precision at the frozen threshold.
        "precision_at_threshold": precision,
        # Record recall at the frozen threshold.
        "recall_at_threshold": recall,
        # Record the ATO account caught share.
        "accounts_caught_share": accounts_caught_share,
        # Record the scored row count.
        "scored_rows": int(len(labels_int)),
        # Record the positive row count.
        "positives": int(labels_int.sum()),
        # Record the number of distinct scored accounts.
        "scored_accounts": int(len(np.unique(accounts))),
        # Record the number of distinct ATO accounts.
        "ato_accounts": ato_accounts,
        # Record the number of ATO accounts caught by an alert.
        "caught_ato_accounts": caught_accounts,
        # Record the true-positive count at the threshold.
        "threshold_tp": tp,
        # Record the false-positive count at the threshold.
        "threshold_fp": fp,
        # Record the false-negative count at the threshold.
        "threshold_fn": fn,
        # Record the frozen threshold used for alerts.
        "threshold": float(threshold),
    }


# Run the account-clustered bootstrap for all five descriptive metrics.
def account_cluster_bootstrap_ci(
    labels,
    scores,
    account_ids,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    threshold=FROZEN_THRESHOLD,
    ci_level=CI_LEVEL,
):
    # Validate labels and require both classes on the original rows.
    labels_int = _labels_array(labels, require_two_classes=True)
    # Validate scores.
    scores_float = _scores_array(scores)
    # Validate account ids.
    accounts = _accounts_array(account_ids)
    # Require aligned labels, scores, and account ids.
    _require_aligned(labels_int, scores_float, accounts)
    # Validate bootstrap controls before any resampling.
    _validate_controls(n_resamples, seed, threshold, ci_level)
    # Compute point estimates and counts on the original rows first.
    point = compute_point_metrics(labels_int, scores_float, accounts, threshold=threshold)
    # Precompute ATO accounts so account-caught status stays constant across resamples.
    positive_accounts = np.unique(accounts[labels_int == 1])
    # Precompute alerting accounts from the full OOF scores at the frozen threshold.
    alert_accounts = np.unique(accounts[scores_float >= float(threshold)])
    # Keep only ATO accounts that were caught in the full OOF rows.
    caught_accounts = np.intersect1d(positive_accounts, alert_accounts)
    # Collect one value per valid resample for each descriptive metric.
    samples = {name: [] for name in DESCRIPTIVE_METRICS}
    # Count resamples skipped because they lost one class.
    skipped = 0
    # Walk the shared account-clustered resamples in deterministic order.
    for chosen_accounts, row_indices in generate_account_resamples(
        accounts,
        n_resamples=n_resamples,
        seed=seed,
    ):
        # Read labels on the resampled rows.
        resampled_labels = labels_int[row_indices]
        # Skip a single-class resample because PR-AUC and ROC-AUC are undefined.
        if resampled_labels.min() == resampled_labels.max():
            # Count the skipped single-class draw.
            skipped += 1
            # Continue to the next resample.
            continue
        # Read scores on the resampled rows.
        resampled_scores = scores_float[row_indices]
        # Compute resampled PR-AUC.
        samples["pr_auc"].append(float(average_precision_score(resampled_labels, resampled_scores)))
        # Compute resampled ROC-AUC.
        samples["roc_auc"].append(float(roc_auc_score(resampled_labels, resampled_scores)))
        # Apply the frozen threshold to the resampled scores.
        resampled_predicted = resampled_scores >= float(threshold)
        # Count resampled true positives.
        resampled_tp = int(np.sum(resampled_predicted & (resampled_labels == 1)))
        # Count resampled false positives.
        resampled_fp = int(np.sum(resampled_predicted & (resampled_labels == 0)))
        # Count resampled false negatives.
        resampled_fn = int(np.sum((~resampled_predicted) & (resampled_labels == 1)))
        # Compute resampled precision with the same zero fallback for no alerts.
        resampled_precision = (
            float(resampled_tp / (resampled_tp + resampled_fp))
            if (resampled_tp + resampled_fp) > 0
            else 0.0
        )
        # Compute resampled recall.
        resampled_recall = (
            float(resampled_tp / (resampled_tp + resampled_fn))
            if (resampled_tp + resampled_fn) > 0
            else 0.0
        )
        # Count the sampled ATO account instances with replacement multiplicity.
        sampled_ato = int(np.sum(np.isin(chosen_accounts, positive_accounts)))
        # Count the sampled ATO account instances that have at least one alert.
        sampled_caught = int(np.sum(np.isin(chosen_accounts, caught_accounts)))
        # Compute the resampled ATO account caught share.
        resampled_share = float(sampled_caught / sampled_ato) if sampled_ato > 0 else 0.0
        # Store the three threshold and account metrics for this valid resample.
        samples["precision_at_threshold"].append(resampled_precision)
        # Store resampled recall.
        samples["recall_at_threshold"].append(resampled_recall)
        # Store resampled ATO account caught share.
        samples["accounts_caught_share"].append(resampled_share)
    # Count valid resamples from the shared PR-AUC sample length.
    valid = len(samples["pr_auc"])
    # Require at least two valid resamples before computing intervals.
    if valid < 2:
        # Report the degenerate-bootstrap problem.
        raise ValueError("bootstrap produced fewer than two defined resamples")
    # Build one point-plus-interval block per descriptive metric.
    metric_blocks = {}
    # Walk every declared descriptive metric in fixed order.
    for name in DESCRIPTIVE_METRICS:
        # Compute the percentile interval for this metric.
        low, high = _percentile_interval(samples[name], ci_level)
        # Store the point estimate and interval endpoints.
        metric_blocks[name] = {
            # Record the original-data point estimate.
            "point_estimate": float(point[name]),
            # Record the lower percentile endpoint.
            "ci_low": low,
            # Record the upper percentile endpoint.
            "ci_high": high,
        }
    # Return the aggregate-only bootstrap block in fixed key order.
    return {
        # Record the requested resample count.
        "n_resamples": int(n_resamples),
        # Record how many resamples were valid and defined.
        "valid_resamples": int(valid),
        # Record how many resamples were skipped as single-class.
        "skipped_single_class": int(skipped),
        # Record the deterministic seed.
        "seed": int(seed),
        # Record the percentile interval level.
        "ci_level": float(ci_level),
        # Record the frozen threshold used for binary metrics.
        "threshold": float(threshold),
        # Record one point-plus-interval block per metric.
        "metrics": metric_blocks,
    }


# Run the paired account-clustered bootstrap for the PR-AUC difference.
def paired_account_cluster_bootstrap_ci(
    labels,
    full_scores,
    ablated_scores,
    account_ids,
    n_resamples=BOOTSTRAP_RESAMPLES,
    seed=BOOTSTRAP_SEED,
    threshold=FROZEN_THRESHOLD,
    ci_level=CI_LEVEL,
):
    # Validate labels and require both classes on the original rows.
    labels_int = _labels_array(labels, require_two_classes=True)
    # Validate full-model scores.
    full = _scores_array(full_scores, name="full_scores")
    # Validate ablated-model scores.
    ablated = _scores_array(ablated_scores, name="ablated_scores")
    # Validate account ids.
    accounts = _accounts_array(account_ids)
    # Require every paired array to share the same row length.
    _require_aligned(labels_int, full, ablated, accounts)
    # Validate bootstrap controls before any resampling.
    _validate_controls(n_resamples, seed, threshold, ci_level)
    # Compute the observed full-minus-ablated PR-AUC difference.
    point_estimate = float(
        average_precision_score(labels_int, full) - average_precision_score(labels_int, ablated)
    )
    # Collect one paired PR-AUC difference per valid resample.
    differences = []
    # Count resamples skipped because they lost one class.
    skipped = 0
    # Walk the shared account-clustered resamples once so both models use identical accounts.
    for _chosen_accounts, row_indices in generate_account_resamples(
        accounts,
        n_resamples=n_resamples,
        seed=seed,
    ):
        # Read labels on the shared resampled rows.
        resampled_labels = labels_int[row_indices]
        # Skip a single-class resample because both PR-AUC values are undefined.
        if resampled_labels.min() == resampled_labels.max():
            # Count the skipped single-class draw.
            skipped += 1
            # Continue to the next shared resample.
            continue
        # Compute full-model PR-AUC on the shared resampled rows.
        full_pr_auc = float(average_precision_score(resampled_labels, full[row_indices]))
        # Compute ablated-model PR-AUC on the identical resampled rows.
        ablated_pr_auc = float(average_precision_score(resampled_labels, ablated[row_indices]))
        # Store the paired difference for this resample.
        differences.append(float(full_pr_auc - ablated_pr_auc))
    # Count valid paired resamples.
    valid = len(differences)
    # Compute the percentile interval for the paired difference.
    low, high = _percentile_interval(differences, ci_level)
    # Return the descriptive paired block with no pass/fail rule.
    return {
        # Name the paired difference metric.
        "metric": "pr_auc_difference_full_minus_ablated",
        # Record the observed full-minus-ablated point estimate.
        "point_estimate": point_estimate,
        # Record the lower percentile endpoint.
        "ci_low": low,
        # Record the upper percentile endpoint.
        "ci_high": high,
        # Record whether the interval includes zero.
        "ci_includes_zero": bool(low <= 0.0 <= high),
        # Record the requested resample count.
        "n_resamples": int(n_resamples),
        # Record how many paired resamples were valid.
        "valid_resamples": int(valid),
        # Record how many resamples were skipped as single-class.
        "skipped_single_class": int(skipped),
        # Record the deterministic seed.
        "seed": int(seed),
        # Record the percentile interval level.
        "ci_level": float(ci_level),
        # Record the frozen threshold carried with the settings.
        "threshold": float(threshold),
    }
