# Purpose: Hold the pure Model B ATO account-policy rules, fold-1/2 tuning, fold-3 metrics, and frozen test-window guards.
# Inputs: In-memory score, label, step, account-id, and fold-id arrays plus declared candidate grids only; no file, model, or artifact I/O.
# Outputs: Boolean alert vectors, candidate tuning rows, selected P1/P2 settings, and descriptive fold-3 metrics with no pass/fail rule.
# How to run: Imported by tests/test_ato_account_policy.py and src/policy/step_run_ato_policy.py.
# Used by: the A11 ato-policy one-shot run; every decision uses only current and prior rows.

# Use numpy for array validation, quantiles, and metric calculations.
import numpy as np

# Freeze the Model B test-window steps so no helper can use steps 1057-1560.
MODEL_B_TEST_RANGE = (1057, 1560)

# Freeze the Model B logistic threshold recorded in models/model_b/dev_selection.json.
FROZEN_THRESHOLD = 0.9896317955829664

# Freeze the P1 account-hold candidate steps in declared order.
HOLD_STEPS = (6, 12, 24)

# Freeze the P2 (m, k) accumulation candidates in declared order.
ACCUMULATION_CONFIGS = ((2, 3), (2, 5))

# Freeze the P2 score-quantile levels in declared order.
QUANTILE_LEVELS = (0.90, 0.95, 0.99)

# Freeze the OOF folds used only for choosing P1 and P2 settings.
TUNING_FOLDS = (1, 2)

# Freeze the single OOF fold used once for descriptive evaluation.
EVALUATION_FOLD = 3

# Freeze the P1/P2 alert-volume cap multiplier relative to P0 on folds 1-2.
MAX_VOLUME_MULTIPLIER = 3

# Freeze the recorded Model B logistic OOF PR-AUC used by the regeneration gate.
RECORDED_OOF_PR_AUC = 0.3417558006479408

# Freeze the recorded number of finite OOF scored rows.
EXPECTED_OOF_ROWS = 110016

# Freeze the recorded number of positive labels in the finite OOF rows.
EXPECTED_OOF_POSITIVES = 458

# Freeze the recorded inclusive step range of the finite OOF rows.
EXPECTED_OOF_STEPS = (803, 1056)

# Freeze the recorded true-positive count at the frozen threshold.
EXPECTED_OOF_TP = 150

# Freeze the recorded false-positive count at the frozen threshold.
EXPECTED_OOF_FP = 150


# Refuse any step that falls inside the forbidden Model B test range.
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
        # Report the non-finite steps.
        raise ValueError("steps contain non-finite values")
    # Detect any step inside the inclusive Model B test window.
    if np.any((values >= low) & (values <= high)):
        # Stop before any policy or metric can use test-window rows.
        raise ValueError(
            f"Model B test-window steps {int(low)}-{int(high)} are forbidden"
        )
    # Return None so the guard reads as a check.
    return None


# Read one one-dimensional float score vector and refuse non-finite values.
def _scores_array(scores):
    # Convert scores to float64 for deterministic comparisons and quantiles.
    values = np.asarray(scores, dtype=np.float64)
    # Require a one-dimensional score vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("scores must be one-dimensional")
    # Refuse non-finite scores because threshold comparisons need finite values.
    if not np.isfinite(values).all():
        # Report the non-finite score problem.
        raise ValueError("scores contain non-finite values")
    # Return the validated scores.
    return values


# Read one one-dimensional int64 step vector.
def _steps_array(steps):
    # Convert steps to int64 without dropping time ordering.
    values = np.asarray(steps, dtype=np.int64)
    # Require a one-dimensional step vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("steps must be one-dimensional")
    # Return the validated steps.
    return values


# Read one one-dimensional int64 label vector and require binary labels.
def _labels_array(labels):
    # Convert labels to int64 so arithmetic stays exact.
    values = np.asarray(labels, dtype=np.int64)
    # Require a one-dimensional label vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("labels must be one-dimensional")
    # Refuse labels outside the frozen binary contract.
    if not np.isin(values, (0, 1)).all():
        # Report the invalid label values.
        raise ValueError("labels must be binary 0/1")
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
    # Return the validated account ids.
    return values


# Read one one-dimensional int64 fold-id vector.
def _folds_array(fold_ids):
    # Convert fold ids to int64 for exact fold masking.
    values = np.asarray(fold_ids, dtype=np.int64)
    # Require a one-dimensional fold-id vector.
    if values.ndim != 1:
        # Refuse a shaped input that cannot align with rows.
        raise ValueError("fold_ids must be one-dimensional")
    # Refuse non-positive fold ids because stored OOF rows are scored.
    if np.any(values <= 0):
        # Report the invalid fold id.
        raise ValueError("fold_ids must be positive integers")
    # Return the validated fold ids.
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


# Convert an alerts array to a flat boolean vector.
def _alerts_array(alerts, expected_length):
    # Convert the input to a flat boolean array.
    values = np.asarray(alerts, dtype=bool)
    # Require one alert flag per row.
    if values.ndim != 1 or len(values) != int(expected_length):
        # Report the alert alignment problem.
        raise ValueError("alerts must be one-dimensional and aligned with rows")
    # Return the validated alert flags.
    return values


# Compute P0 per-event alerts at the frozen threshold or a supplied threshold.
def policy_alerts_p0(scores, threshold=FROZEN_THRESHOLD):
    # Validate the score vector.
    values = _scores_array(scores)
    # Require a finite numeric threshold.
    limit = float(threshold)
    # Refuse an unusable threshold before comparing.
    if not np.isfinite(limit):
        # Report the non-finite threshold.
        raise ValueError("threshold must be finite")
    # Flag every row at or above the threshold.
    return values >= limit


# Compute P1 account-hold alerts using only current and prior rows in input order.
def policy_alerts_p1(steps, scores, account_ids, hold_steps, threshold=FROZEN_THRESHOLD):
    # Validate the aligned step, score, and account arrays.
    step_values = _steps_array(steps)
    # Validate scores as finite float64.
    score_values = _scores_array(scores)
    # Validate account ids.
    account_values = _accounts_array(account_ids)
    # Require one score and account id per step.
    _require_aligned(step_values, score_values, account_values)
    # Refuse any forbidden test step before making decisions.
    assert_no_test_steps(step_values)
    # Require a finite threshold.
    limit = float(threshold)
    # Refuse an unusable threshold.
    if not np.isfinite(limit):
        # Report the non-finite threshold.
        raise ValueError("threshold must be finite")
    # Require a non-negative finite hold length.
    hold = int(hold_steps)
    # Refuse a hold that differs from its integer form or is negative.
    if float(hold_steps) != float(hold) or hold < 0:
        # Report the invalid hold length.
        raise ValueError("hold_steps must be a non-negative integer")
    # Allocate one alert flag per row.
    alerts = np.zeros(step_values.size, dtype=bool)
    # Track each account's inclusive hold-until step from prior trigger alerts.
    hold_until = {}
    # Walk rows in causal input order.
    for index in range(step_values.size):
        # Read the current row values.
        step = int(step_values[index])
        # Read the current score.
        score = float(score_values[index])
        # Read the current account id.
        account = int(account_values[index])
        # Read whether this row is a new P0 threshold trigger.
        is_trigger = score >= limit
        # Read whether this row falls inside a prior inclusive hold window.
        in_hold = (account in hold_until) and (step <= hold_until[account])
        # Alert when this row triggers or is held from a prior trigger.
        if is_trigger or in_hold:
            # Mark this row as alerted.
            alerts[index] = True
        # Extend the hold only on a new threshold trigger, not on held low-score events.
        if is_trigger:
            # Set the inclusive hold-until step to trigger step plus H.
            hold_until[account] = max(int(hold_until.get(account, step)), step + hold)
    # Return the causal P1 alert vector.
    return alerts


# Compute P2 account-accumulation alerts from the last k events of each account.
def policy_alerts_p2(scores, account_ids, m, k, q):
    # Validate the aligned score and account arrays.
    score_values = _scores_array(scores)
    # Validate account ids.
    account_values = _accounts_array(account_ids)
    # Require one score per account id.
    _require_aligned(score_values, account_values)
    # Require positive integer m and k with m not exceeding k.
    m_int = int(m)
    # Read k as an integer.
    k_int = int(k)
    # Refuse non-integer or impossible window settings.
    if float(m) != float(m_int) or float(k) != float(k_int) or m_int <= 0 or k_int <= 0 or m_int > k_int:
        # Report the invalid accumulation settings.
        raise ValueError("m and k must be positive integers with m <= k")
    # Require a finite score quantile.
    quantile = float(q)
    # Refuse an unusable quantile.
    if not np.isfinite(quantile):
        # Report the non-finite quantile.
        raise ValueError("q must be finite")
    # Allocate one alert flag per row.
    alerts = np.zeros(score_values.size, dtype=bool)
    # Track the last k scores for each account in causal row order.
    histories = {}
    # Walk rows in causal input order.
    for index in range(score_values.size):
        # Read the current account id.
        account = int(account_values[index])
        # Read or create this account's score history.
        history = histories.setdefault(account, [])
        # Append the current event score so current and prior events are used.
        history.append(float(score_values[index]))
        # Keep only the last k events for this account.
        if len(history) > k_int:
            # Drop the oldest score outside the last-k window.
            del history[0]
        # Count scores in the last-k window that reach or exceed q.
        qualifying = sum(1 for value in history if value >= quantile)
        # Alert when at least m of the last-k events score at or above q.
        if qualifying >= m_int:
            # Mark this row as alerted.
            alerts[index] = True
    # Return the causal P2 alert vector.
    return alerts


# Compute the required descriptive account and event metrics for one alert vector.
def policy_metrics(labels, account_ids, steps, alerts):
    # Validate the aligned label, account, and step arrays.
    label_values = _labels_array(labels)
    # Validate account ids.
    account_values = _accounts_array(account_ids)
    # Validate steps.
    step_values = _steps_array(steps)
    # Require one label, account, and step per row.
    _require_aligned(label_values, account_values, step_values)
    # Refuse any forbidden test step before computing metrics.
    assert_no_test_steps(step_values)
    # Validate the alert flags against the row count.
    alert_values = _alerts_array(alerts, len(label_values))
    # Find every account with at least one ATO-labelled event.
    ato_accounts = set(account_values[label_values == 1].tolist())
    # Find every account with at least one alert event.
    alert_accounts = set(account_values[alert_values].tolist())
    # Count distinct ATO accounts caught by at least one alert.
    accounts_caught = len(ato_accounts.intersection(alert_accounts))
    # Count ATO-labelled events that are alerted or held.
    ato_events_caught = int(np.sum((label_values == 1) & alert_values))
    # Count every alert row as alert volume.
    alert_volume = int(alert_values.sum())
    # Compute event precision only when at least one alert exists.
    event_precision = float(ato_events_caught / alert_volume) if alert_volume > 0 else None
    # Collect first-ATO-to-first-alert step differences for caught ATO accounts.
    delays = []
    # Walk every ATO account in sorted order for deterministic results.
    for account in sorted(ato_accounts):
        # Select that account's rows.
        account_mask = account_values == account
        # Select that account's ATO rows.
        ato_mask = account_mask & (label_values == 1)
        # Read the first ATO event step in the evaluation window.
        first_ato_step = int(step_values[ato_mask].min())
        # Select that account's alerted rows.
        alerted_mask = account_mask & alert_values
        # Skip the delay when the account was not caught.
        if not bool(alerted_mask.any()):
            # Continue to the next ATO account.
            continue
        # Read the first alert step for the account.
        first_alert_step = int(step_values[alerted_mask].min())
        # Record the raw step difference from first ATO event to first alert.
        delays.append(float(first_alert_step - first_ato_step))
    # Compute the median delay only when at least one ATO account was caught.
    median_delay = float(np.median(delays)) if delays else None
    # Return the required descriptive metrics without any pass/fail field.
    return {
        "distinct_ato_accounts": int(len(ato_accounts)),
        "accounts_caught": int(accounts_caught),
        "ato_events_caught_or_held": int(ato_events_caught),
        "event_precision": event_precision,
        "alert_volume": int(alert_volume),
        "median_steps_from_first_ato_event_to_first_alert": median_delay,
    }


# Slice aligned arrays to one selected fold mask while keeping event order.
def _select_folds(steps, scores, labels, account_ids, fold_ids, selected_folds):
    # Validate every input array before masking.
    step_values = _steps_array(steps)
    # Validate scores.
    score_values = _scores_array(scores)
    # Validate labels.
    label_values = _labels_array(labels)
    # Validate account ids.
    account_values = _accounts_array(account_ids)
    # Validate fold ids.
    fold_values = _folds_array(fold_ids)
    # Require one value per row across every array.
    _require_aligned(step_values, score_values, label_values, account_values, fold_values)
    # Build the fold selection mask from the declared fold numbers.
    mask = np.isin(fold_values, np.asarray(selected_folds, dtype=np.int64))
    # Require at least one selected row so tuning or evaluation is defined.
    if not bool(mask.any()):
        # Report the empty fold subset.
        raise ValueError(f"no rows selected for folds {list(selected_folds)}")
    # Select the subset without reordering rows.
    subset_steps = step_values[mask]
    # Refuse any test step inside the selected subset.
    assert_no_test_steps(subset_steps)
    # Return all selected aligned arrays.
    return (
        subset_steps,
        score_values[mask],
        label_values[mask],
        account_values[mask],
        fold_values[mask],
    )


# Tune P1 hold lengths on folds 1-2 using the frozen 3x P0 volume rule.
def tune_p1(
    steps,
    scores,
    labels,
    account_ids,
    fold_ids,
    hold_steps=HOLD_STEPS,
    threshold=FROZEN_THRESHOLD,
):
    # Slice to folds 1-2 only so fold-3 values cannot influence selection.
    tune_steps, tune_scores, tune_labels, tune_accounts, _tune_folds = _select_folds(
        steps,
        scores,
        labels,
        account_ids,
        fold_ids,
        TUNING_FOLDS,
    )
    # Compute P0 alerts on the same tuning rows.
    p0_alerts = policy_alerts_p0(tune_scores, threshold=threshold)
    # Count P0 volume on folds 1-2.
    p0_volume = int(p0_alerts.sum())
    # Allow P1 and P2 volume up to three times P0 volume.
    max_volume = int(MAX_VOLUME_MULTIPLIER * p0_volume)
    # Prepare all declared candidate rows in order.
    tuning_rows = []
    # Track the best eligible candidate with first-declared tie retention.
    best_row = None
    # Walk declared hold lengths in order.
    for hold in hold_steps:
        # Compute P1 alerts for this hold length on folds 1-2 only.
        alerts = policy_alerts_p1(
            tune_steps,
            tune_scores,
            tune_accounts,
            hold,
            threshold=threshold,
        )
        # Compute the same descriptive metrics on the tuning rows.
        metrics = policy_metrics(tune_labels, tune_accounts, tune_steps, alerts)
        # Mark this candidate eligible only when it obeys the 3x P0 volume cap.
        eligible = bool(metrics["alert_volume"] <= max_volume)
        # Build the candidate row for reporting and selection.
        row = {"H": int(hold), "eligible": eligible, "metrics": metrics}
        # Append the candidate row in declared order.
        tuning_rows.append(row)
        # Track the eligible row maximizing ATO accounts caught.
        if eligible and (best_row is None or metrics["accounts_caught"] > best_row["metrics"]["accounts_caught"]):
            # Store the improved eligible candidate.
            best_row = row
    # Stop if no P1 candidate satisfies the volume cap.
    if best_row is None:
        # Report the empty eligible set.
        raise RuntimeError("no P1 candidate satisfies the 3x P0 volume cap on folds 1-2")
    # Build the selected P1 settings block.
    selected = {"H": int(best_row["H"]), "threshold": float(threshold)}
    # Return selection, candidate rows, and the tuning-volume context.
    return {
        "selected": selected,
        "p0_alert_volume": int(p0_volume),
        "max_alert_volume": int(max_volume),
        "tuning_rows": tuning_rows,
    }


# Tune P2 accumulation settings on folds 1-2 using the frozen 3x P0 volume rule.
def tune_p2(
    steps,
    scores,
    labels,
    account_ids,
    fold_ids,
    accumulation_configs=ACCUMULATION_CONFIGS,
    quantile_levels=QUANTILE_LEVELS,
    threshold=FROZEN_THRESHOLD,
):
    # Slice to folds 1-2 only so fold-3 values cannot influence selection or quantiles.
    tune_steps, tune_scores, tune_labels, tune_accounts, _tune_folds = _select_folds(
        steps,
        scores,
        labels,
        account_ids,
        fold_ids,
        TUNING_FOLDS,
    )
    # Compute P0 alerts on the same tuning rows for the volume cap.
    p0_alerts = policy_alerts_p0(tune_scores, threshold=threshold)
    # Count P0 volume on folds 1-2.
    p0_volume = int(p0_alerts.sum())
    # Allow P2 volume up to three times P0 volume.
    max_volume = int(MAX_VOLUME_MULTIPLIER * p0_volume)
    # Compute each declared score quantile from folds 1-2 scores only.
    quantiles = [
        {"q_level": float(level), "q": float(np.quantile(tune_scores, float(level)))}
        for level in quantile_levels
    ]
    # Prepare all declared candidate rows in order.
    tuning_rows = []
    # Track the best eligible candidate with first-declared tie retention.
    best_row = None
    # Walk declared (m, k) configurations in order.
    for m, k in accumulation_configs:
        # Walk declared quantile levels in order.
        for quantile_row in quantiles:
            # Read the quantile level and its folds-1/2 threshold value.
            q_level = float(quantile_row["q_level"])
            # Read the folds-1/2 quantile value.
            q_value = float(quantile_row["q"])
            # Compute P2 alerts for this candidate on folds 1-2 only.
            alerts = policy_alerts_p2(
                tune_scores,
                tune_accounts,
                m,
                k,
                q_value,
            )
            # Compute the same descriptive metrics on the tuning rows.
            metrics = policy_metrics(tune_labels, tune_accounts, tune_steps, alerts)
            # Mark this candidate eligible only when it obeys the 3x P0 volume cap.
            eligible = bool(metrics["alert_volume"] <= max_volume)
            # Build the candidate row for reporting and selection.
            row = {
                "m": int(m),
                "k": int(k),
                "q_level": q_level,
                "q": q_value,
                "eligible": eligible,
                "metrics": metrics,
            }
            # Append the candidate row in declared order.
            tuning_rows.append(row)
            # Track the eligible row maximizing ATO accounts caught.
            if eligible and (best_row is None or metrics["accounts_caught"] > best_row["metrics"]["accounts_caught"]):
                # Store the improved eligible candidate.
                best_row = row
    # Stop if no P2 candidate satisfies the volume cap.
    if best_row is None:
        # Report the empty eligible set.
        raise RuntimeError("no P2 candidate satisfies the 3x P0 volume cap on folds 1-2")
    # Build the selected P2 settings block.
    selected = {
        "m": int(best_row["m"]),
        "k": int(best_row["k"]),
        "q_level": float(best_row["q_level"]),
        "q": float(best_row["q"]),
    }
    # Return selection, quantiles, candidate rows, and the tuning-volume context.
    return {
        "selected": selected,
        "p0_alert_volume": int(p0_volume),
        "max_alert_volume": int(max_volume),
        "quantiles": quantiles,
        "tuning_rows": tuning_rows,
    }


# Evaluate P0, selected P1, and selected P2 once on fold 3 only.
def evaluate_fold3_policies(
    steps,
    scores,
    labels,
    account_ids,
    fold_ids,
    p1_hold_steps,
    p2_m,
    p2_k,
    p2_q,
    threshold=FROZEN_THRESHOLD,
):
    # Slice to fold 3 only so evaluation is performed once on held-out OOF rows.
    eval_steps, eval_scores, eval_labels, eval_accounts, _eval_folds = _select_folds(
        steps,
        scores,
        labels,
        account_ids,
        fold_ids,
        (EVALUATION_FOLD,),
    )
    # Compute P0 alerts on fold 3.
    p0_alerts = policy_alerts_p0(eval_scores, threshold=threshold)
    # Compute P1 alerts with the folds-1/2 selected hold length on fold 3.
    p1_alerts = policy_alerts_p1(
        eval_steps,
        eval_scores,
        eval_accounts,
        p1_hold_steps,
        threshold=threshold,
    )
    # Compute P2 alerts with the folds-1/2 selected accumulation setting on fold 3.
    p2_alerts = policy_alerts_p2(
        eval_scores,
        eval_accounts,
        p2_m,
        p2_k,
        p2_q,
    )
    # Return one descriptive block per policy with its settings and metrics.
    return {
        "p0": {
            "settings": {"threshold": float(threshold)},
            "metrics": policy_metrics(eval_labels, eval_accounts, eval_steps, p0_alerts),
        },
        "p1": {
            "settings": {"threshold": float(threshold), "H": int(p1_hold_steps)},
            "metrics": policy_metrics(eval_labels, eval_accounts, eval_steps, p1_alerts),
        },
        "p2": {
            "settings": {"m": int(p2_m), "k": int(p2_k), "q": float(p2_q)},
            "metrics": policy_metrics(eval_labels, eval_accounts, eval_steps, p2_alerts),
        },
    }
