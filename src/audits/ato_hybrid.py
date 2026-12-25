# Purpose: Hold the pure A15 hybrid study helpers for gates, IF thresholds, union/R2 metrics, LOSO counts, guards, and markdown.
# Inputs: In-memory arrays, recorded JSON dictionaries, and aggregate payloads only; no file writes or model fitting occur here.
# Outputs: Validated gate records, descriptive rule counts, scenario counts, and markdown generated from payload values.
# How to run: Imported by tests/test_ato_hybrid.py and src/audits/step_run_ato_hybrid.py.
# Used by: the A15 ato-hybrid one-shot run; all study results are descriptive only.

# Resolve output paths for the one-shot guard without writing files here.
from pathlib import Path

# Use numpy for aligned arrays, thresholds, quantiles, and deterministic metrics.
import numpy as np

# Use the frozen average precision metric for the logistic and IF OOF gates.
from sklearn.metrics import average_precision_score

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

# Freeze the recorded true-positive count at the frozen logistic threshold.
EXPECTED_OOF_TP = 150

# Freeze the recorded false-positive count at the frozen logistic threshold.
EXPECTED_OOF_FP = 150

# Freeze the number of scored ATO accounts expected in the OOF rows.
EXPECTED_ATO_ACCOUNTS = 61

# Require gate values to reproduce recorded values within this tolerance.
GATE_TOLERANCE = 1e-3

# Refuse aggregate JSON containing any list longer than this limit.
MAX_LIST_LENGTH = 1000

# Freeze the IF top-one-percent alert fraction applied to training-fold scores.
IF_TOP_FRACTION = 0.01

# Forbid audit/grouping columns from entering any model feature list.
GROUPING_ONLY_COLUMNS = (
    # Use scenario labels only to split held-out groups.
    "ato_scenario",
    # Never use labels as model features.
    "isATO",
    # Never use account-level compromise metadata as a feature.
    "account_compromised",
    # Never use scenario signal labels as features.
    "ato_signals",
    # Never use window labels as features.
    "window",
)

# Record all required interpretation limits verbatim for JSON and markdown.
LIMITS = (
    # State that the dataset is synthetic.
    "simulated data",
    # Restrict claims to the dev OOF window.
    "dev OOF only; Model B test steps 1057-1560 are never scored",
    # State the small per-scenario account counts.
    "6-11 attacked accounts per scenario so counts are unstable",
    # State that the study is descriptive only.
    "descriptive only; no pass/fail rule",
    # State that no hyperparameter or threshold tuning is allowed.
    "no tuning",
    # State that no test-set claim is made.
    "no test claim",
    # State the limitation of removing scenario rows from training.
    "scenario rows are removed from training but features may carry shared history",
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
        # Stop before any fitting, scoring, or metric uses test-window rows.
        raise ValueError(f"Model B test-window steps {int(low)}-{int(high)} are forbidden")
    # Return None so the guard reads as a check.
    return None


# Refuse scenario and label metadata in the feature list used for model fitting.
def assert_scenario_not_feature(feature_names):
    # Materialise the supplied feature names as strings.
    names = [str(name) for name in feature_names]
    # Find any grouping/label columns that slipped into the feature list.
    forbidden = sorted(set(names).intersection(GROUPING_ONLY_COLUMNS))
    # Stop if any grouping-only column is present.
    if forbidden:
        # Report the forbidden column names.
        raise ValueError(f"grouping-only columns cannot be model features: {forbidden}")
    # Return None when the feature list is clean.
    return None


# Refuse to overwrite an existing raw output so the study stays one-shot.
def assert_output_absent(path):
    # Resolve the output path.
    target = Path(path)
    # Detect an existing output from an earlier run.
    if target.exists():
        # Stop before any loading, fitting, or writing.
        raise RuntimeError(f"ato hybrid already ran; refusing to overwrite {target}")
    # Return None when the output is absent.
    return None


# Refuse aggregate JSON containing any list longer than the frozen limit.
def assert_aggregates_only(payload, max_list=MAX_LIST_LENGTH):
    # Walk dictionaries and lists recursively without emitting row-level data.
    def _walk(node):
        # Inspect dictionary values at this level.
        if isinstance(node, dict):
            # Visit every child value.
            for value in node.values():
                # Recurse into the child value.
                _walk(value)
        # Inspect list and tuple containers.
        elif isinstance(node, (list, tuple)):
            # Refuse any list that could hold row-level records.
            if len(node) > int(max_list):
                # Report the offending list length.
                raise ValueError(
                    f"aggregate output contains a list of length {len(node)} > {int(max_list)}"
                )
            # Visit every item in the allowed list.
            for item in node:
                # Recurse into the item.
                _walk(item)
    # Start the recursive walk at the payload root.
    _walk(payload)
    # Return None when the payload is aggregate-only.
    return None


# Validate one one-dimensional finite float array.
def _float_array(values, name):
    # Convert the input to float64 for deterministic numeric work.
    array = np.asarray(values, dtype=np.float64)
    # Require a one-dimensional vector.
    if array.ndim != 1:
        # Report the shape problem.
        raise ValueError(f"{name} must be one-dimensional")
    # Refuse empty vectors because metrics and quantiles need rows.
    if array.size == 0:
        # Report the empty input.
        raise ValueError(f"{name} must be non-empty")
    # Refuse non-finite values.
    if not np.isfinite(array).all():
        # Report the non-finite problem.
        raise ValueError(f"{name} contain non-finite values")
    # Return the validated vector.
    return array


# Validate one one-dimensional int64 array.
def _int_array(values, name):
    # Convert the input to int64 for exact indexing.
    array = np.asarray(values, dtype=np.int64)
    # Require a one-dimensional vector.
    if array.ndim != 1:
        # Report the shape problem.
        raise ValueError(f"{name} must be one-dimensional")
    # Refuse empty vectors because aligned study arrays need rows.
    if array.size == 0:
        # Report the empty input.
        raise ValueError(f"{name} must be non-empty")
    # Return the validated vector.
    return array


# Validate one one-dimensional boolean alert vector.
def _bool_array(values, name):
    # Convert the input to bool.
    array = np.asarray(values, dtype=bool)
    # Require a one-dimensional vector.
    if array.ndim != 1:
        # Report the shape problem.
        raise ValueError(f"{name} must be one-dimensional")
    # Return the validated vector.
    return array


# Require every aligned array to have the same row count.
def _require_aligned(*arrays):
    # Read the first length as the reference.
    expected = len(arrays[0])
    # Compare every other length with the reference.
    for array in arrays[1:]:
        # Refuse any misaligned pair before indexing.
        if len(array) != expected:
            # Report the observed lengths.
            raise ValueError(f"array lengths differ: {[len(item) for item in arrays]}")
    # Return None so the call reads as a check.
    return None


# Validate one one-dimensional binary label vector.
def _binary_labels(labels):
    # Convert labels to int64 so arithmetic stays exact.
    values = _int_array(labels, "labels")
    # Refuse labels outside the frozen binary contract.
    if not np.isin(values, (0, 1)).all():
        # Report the invalid label values.
        raise ValueError("labels must be binary 0/1")
    # Return the validated labels.
    return values


# Compute the threshold at the top fraction of training-fold anomaly scores.
def top_fraction_threshold(scores, fraction=IF_TOP_FRACTION):
    # Validate finite one-dimensional training-fold scores.
    values = _float_array(scores, "scores")
    # Read the requested top fraction as a finite probability.
    share = float(fraction)
    # Require a fraction strictly between zero and one.
    if not np.isfinite(share) or not (0.0 < share < 1.0):
        # Report the invalid fraction.
        raise ValueError("fraction must be strictly between 0 and 1")
    # Compute the quantile for the top score share, e.g. q99 for top 1%.
    threshold = float(np.quantile(values, 1.0 - share))
    # Return the exact numpy linear-interpolation quantile.
    return threshold


# Choose the highest logistic threshold that yields the requested pooled alert volume.
def match_pooled_volume_threshold(scores, target_volume):
    # Validate finite logistic scores.
    values = _float_array(scores, "scores")
    # Read the target volume as an integer.
    target = int(target_volume)
    # Require the target to lie in the valid row-count range.
    if target < 0 or target > len(values):
        # Report the impossible target volume.
        raise ValueError(f"target_volume must be between 0 and {len(values)}")
    # Return a threshold just above the maximum when zero alerts are requested.
    if target == 0:
        # Move one float step above the maximum score.
        return float(np.nextafter(np.max(values), np.inf))
    # Sort scores descending so the target-th score is the boundary.
    ordered = np.sort(values)[::-1]
    # Read the target-th highest score as the candidate threshold.
    threshold = float(ordered[target - 1])
    # Count alerts using the inclusive frozen threshold convention.
    observed = int(np.sum(values >= threshold))
    # Stop if ties make an exact volume target unattainable.
    if observed != target:
        # Report the tie-related volume mismatch.
        raise RuntimeError(
            f"cannot match pooled alert volume exactly due to score ties: "
            f"target={target} observed={observed}"
        )
    # Return the exact threshold.
    return threshold


# Compute the gate 1 logistic OOF reproduction record and stop on mismatch.
def check_gate1(
    labels,
    scores,
    steps,
    recorded_pr_auc=RECORDED_OOF_PR_AUC,
    expected_rows=EXPECTED_OOF_ROWS,
    expected_positives=EXPECTED_OOF_POSITIVES,
    expected_steps=EXPECTED_OOF_STEPS,
    expected_tp=EXPECTED_OOF_TP,
    expected_fp=EXPECTED_OOF_FP,
    threshold=FROZEN_THRESHOLD,
    tolerance=GATE_TOLERANCE,
):
    # Read labels, scores, and steps as validated arrays.
    label_values = _binary_labels(labels)
    # Validate finite float scores.
    score_values = _float_array(scores, "scores")
    # Validate finite integer step values.
    step_values = _int_array(steps, "steps")
    # Require every array to align.
    _require_aligned(label_values, score_values, step_values)
    # Refuse any forbidden Model B test-window step before scoring metrics.
    assert_no_test_steps(step_values)
    # Count rows, positives, and the observed inclusive step range.
    rows = int(len(label_values))
    # Count positive event labels.
    positives = int(label_values.sum())
    # Read the inclusive step endpoints.
    observed_steps = (int(step_values.min()), int(step_values.max()))
    # Require the exact expected row count.
    if rows != int(expected_rows):
        # Report the row mismatch.
        raise RuntimeError(f"gate 1 rows mismatch: expected={int(expected_rows)} actual={rows}")
    # Require the exact expected positives count.
    if positives != int(expected_positives):
        # Report the positive-count mismatch.
        raise RuntimeError(
            f"gate 1 positives mismatch: expected={int(expected_positives)} actual={positives}"
        )
    # Require the exact expected step range.
    if observed_steps != (int(expected_steps[0]), int(expected_steps[1])):
        # Report the step mismatch.
        raise RuntimeError(
            f"gate 1 steps mismatch: expected={list(expected_steps)} actual={list(observed_steps)}"
        )
    # Read gate controls as finite floats.
    recorded = float(recorded_pr_auc)
    # Read the allowed tolerance.
    tolerance_value = float(tolerance)
    # Refuse invalid gate controls.
    if not np.isfinite(recorded) or not np.isfinite(tolerance_value):
        # Report invalid controls.
        raise ValueError("gate 1 recorded value and tolerance must be finite")
    # Compute the OOF average precision from labels and scores.
    recomputed = float(average_precision_score(label_values, score_values))
    # Compute the absolute difference from the recorded PR-AUC.
    abs_diff = abs(recorded - recomputed)
    # Allow a tiny binary float margin at the tolerance boundary.
    passed = bool(abs_diff <= tolerance_value + 1e-12)
    # Stop immediately when gate 1 fails.
    if not passed:
        # Report both values and the allowed tolerance.
        raise RuntimeError(
            f"gate 1 failed: recorded={recorded:.12g} recomputed={recomputed:.12g} "
            f"abs_diff={abs_diff:.12g} tolerance={tolerance_value:.12g}"
        )
    # Validate the frozen threshold before counting alerts.
    threshold_value = float(threshold)
    # Refuse a non-finite threshold.
    if not np.isfinite(threshold_value):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Apply the inclusive frozen threshold to scores.
    alerts = score_values >= threshold_value
    # Count threshold true positives and false positives.
    tp = int(np.sum(alerts & (label_values == 1)))
    # Count false positives.
    fp = int(np.sum(alerts & (label_values == 0)))
    # Require the exact recorded true-positive count.
    if tp != int(expected_tp):
        # Report the true-positive mismatch.
        raise RuntimeError(f"gate 1 threshold TP mismatch: expected={int(expected_tp)} actual={tp}")
    # Require the exact recorded false-positive count.
    if fp != int(expected_fp):
        # Report the false-positive mismatch.
        raise RuntimeError(f"gate 1 threshold FP mismatch: expected={int(expected_fp)} actual={fp}")
    # Return the aggregate-safe gate record.
    return {
        "recorded_pr_auc": recorded,
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": tolerance_value,
        "passed": passed,
        "rows": rows,
        "positives": positives,
        "steps": [int(observed_steps[0]), int(observed_steps[1])],
        "threshold": threshold_value,
        "threshold_tp": tp,
        "threshold_fp": fp,
    }


# Evaluate gate 2 only when the recorded IF validation PR-AUC uses the same OOF scheme.
def check_if_gate(
    dev_selection,
    recomputed_pr_auc,
    recomputed_rows,
    recomputed_steps,
    tolerance=GATE_TOLERANCE,
):
    # Read the recorded validation PR-AUC from the dev-selection JSON.
    recorded_value = dev_selection.get(
        "selected_validation_pr_auc",
        dev_selection.get("validation_metrics", {}).get("pr_auc"),
    )
    # Require a recorded finite validation PR-AUC.
    if recorded_value is None or not np.isfinite(float(recorded_value)):
        # Report the missing recorded metric.
        raise ValueError("if dev selection is missing a finite validation PR-AUC")
    # Read the recorded validation row count and step range.
    recorded_rows = int(dev_selection.get("validation_rows", -1))
    # Read the recorded step range as a two-tuple when present.
    raw_steps = dev_selection.get("validation_steps", [])
    # Validate the recorded step pair.
    if not isinstance(raw_steps, (list, tuple)) or len(raw_steps) != 2:
        # Report the malformed recorded steps.
        raise ValueError("if dev selection validation_steps must contain two endpoints")
    # Convert recorded steps to plain integers.
    recorded_steps = (int(raw_steps[0]), int(raw_steps[1]))
    # Read the recomputed PR-AUC and require it finite.
    recomputed = float(recomputed_pr_auc)
    # Refuse a non-finite recomputed metric.
    if not np.isfinite(recomputed):
        # Report the invalid recomputed metric.
        raise ValueError("recomputed IF PR-AUC must be finite")
    # Read the recomputed OOF row count.
    actual_rows = int(recomputed_rows)
    # Validate the recomputed step pair length.
    if len(tuple(recomputed_steps)) != 2:
        # Report the malformed recomputed steps.
        raise ValueError("recomputed OOF steps must contain two endpoints")
    # Convert recomputed steps to plain integers.
    actual_steps = (int(recomputed_steps[0]), int(recomputed_steps[1]))
    # Read the tolerance as a finite float.
    tolerance_value = float(tolerance)
    # Refuse an invalid tolerance.
    if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
        # Report the invalid tolerance.
        raise ValueError("tolerance must be a finite non-negative value")
    # Compare rows and steps to detect whether the validation scheme matches.
    same_scheme = (recorded_rows == actual_rows) and (recorded_steps == actual_steps)
    # Compute the absolute difference for reporting in both cases.
    abs_diff = abs(float(recorded_value) - recomputed)
    # Apply the gate only when the recorded scheme matches the OOF scheme.
    if same_scheme:
        # Require the same-scheme PR-AUC to reproduce within tolerance.
        passed = bool(abs_diff <= tolerance_value + 1e-12)
        # Stop the run on a same-scheme gate failure.
        if not passed:
            # Report both values and the mismatch.
            raise RuntimeError(
                f"gate 2 IF OOF failed: recorded={float(recorded_value):.12g} "
                f"recomputed={recomputed:.12g} abs_diff={abs_diff:.12g} "
                f"tolerance={tolerance_value:.12g}"
            )
        # Record that the gate applied and passed.
        applied = True
        # Set the note for a matching scheme.
        note = "same OOF scheme; tolerance gate applied and passed"
    # Report both values without failing when the recorded scheme differs.
    else:
        # Leave passed undefined because no same-scheme gate exists.
        passed = None
        # Record that no gate was applied.
        applied = False
        # Explain why no gate was applied.
        note = (
            "recorded validation PR-AUC was computed on a different scheme; "
            "both values are reported and no gate is applied"
        )
    # Return the gate 2 reporting block.
    return {
        "recorded_pr_auc": float(recorded_value),
        "recomputed_pr_auc": recomputed,
        "abs_diff": abs_diff,
        "tolerance": tolerance_value,
        "same_scheme": bool(same_scheme),
        "applied": bool(applied),
        "passed": passed,
        "recorded_rows": recorded_rows,
        "recorded_steps": [int(recorded_steps[0]), int(recorded_steps[1])],
        "recomputed_rows": actual_rows,
        "recomputed_steps": [int(actual_steps[0]), int(actual_steps[1])],
        "note": note,
    }


# Return the set of scored ATO accounts with at least one alert event.
def _caught_account_set(labels, accounts, alerts):
    # Find every account with at least one positive event label.
    ato_accounts = set(accounts[labels == 1].tolist())
    # Find every account with at least one alerted event.
    alert_accounts = set(accounts[alerts].tolist())
    # Return the intersection of ATO accounts and alerted accounts.
    return ato_accounts.intersection(alert_accounts)


# Compute descriptive event metrics and caught accounts for one alert rule.
def _rule_metrics(labels, accounts, alerts):
    # Count all alert events.
    volume = int(alerts.sum())
    # Count alert events that have positive labels.
    true_positives = int(np.sum(alerts & (labels == 1)))
    # Use None precision when no event alerts under the rule.
    precision = None if volume == 0 else float(true_positives / volume)
    # Compute the pooled alert rate over scored rows.
    rate = float(volume / len(labels))
    # Return the aggregate-safe rule block.
    return {
        "accounts_caught": int(len(_caught_account_set(labels, accounts, alerts))),
        "event_precision": precision,
        "alert_volume": volume,
        "alert_rate": rate,
    }


# Compute Study A union rules, IF-only extra catches, and the R2 volume control.
def study_a_summary(
    labels,
    accounts,
    fold_ids,
    logistic_scores,
    if_scores,
    threshold=FROZEN_THRESHOLD,
    if_fold_thresholds=None,
):
    # Validate labels, accounts, fold ids, and both score vectors.
    label_values = _binary_labels(labels)
    # Validate integer account ids.
    account_values = _int_array(accounts, "accounts")
    # Validate fold ids as positive integer labels.
    fold_values = _int_array(fold_ids, "fold_ids")
    # Validate finite logistic scores.
    logistic_values = _float_array(logistic_scores, "logistic_scores")
    # Validate finite IF scores.
    if_values = _float_array(if_scores, "if_scores")
    # Require every array to align.
    _require_aligned(
        label_values,
        account_values,
        fold_values,
        logistic_values,
        if_values,
    )
    # Require positive fold ids because zero marks unscored rows in the pipeline.
    if np.any(fold_values <= 0):
        # Report invalid fold ids.
        raise ValueError("fold_ids must be positive integers")
    # Require an explicit per-fold IF threshold mapping.
    if if_fold_thresholds is None:
        # Report the missing mapping.
        raise ValueError("if_fold_thresholds is required")
    # Validate the frozen logistic threshold.
    threshold_value = float(threshold)
    # Refuse non-finite logistic thresholds.
    if not np.isfinite(threshold_value):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Apply the frozen logistic threshold inclusively.
    logistic_alerts = logistic_values >= threshold_value
    # Allocate IF alerts across scored rows.
    if_alerts = np.zeros(len(label_values), dtype=bool)
    # Apply each fold's q99 threshold to that fold's OOF rows only.
    for fold_number in sorted(set(fold_values.tolist())):
        # Read and validate the q99 threshold for this fold.
        fold_threshold = float(if_fold_thresholds[int(fold_number)])
        # Refuse non-finite per-fold thresholds.
        if not np.isfinite(fold_threshold):
            # Report the invalid fold threshold.
            raise ValueError(f"non-finite IF threshold for fold {fold_number}")
        # Select scored rows belonging to this fold.
        fold_mask = fold_values == int(fold_number)
        # Apply the inclusive IF threshold on this fold.
        if_alerts[fold_mask] = if_values[fold_mask] >= fold_threshold
    # Build the union alert flag.
    union_alerts = np.logical_or(logistic_alerts, if_alerts)
    # Compute rule metrics for logistic, IF, and union rules.
    logistic_rule = _rule_metrics(label_values, account_values, logistic_alerts)
    # Compute the IF rule metrics.
    if_rule = _rule_metrics(label_values, account_values, if_alerts)
    # Compute the union rule metrics.
    union_rule = _rule_metrics(label_values, account_values, union_alerts)
    # Find ATO accounts caught by logistic alone.
    logistic_caught = _caught_account_set(label_values, account_values, logistic_alerts)
    # Find ATO accounts caught by IF alone.
    if_caught = _caught_account_set(label_values, account_values, if_alerts)
    # Count ATO accounts caught by IF but not by logistic.
    if_only_extra = int(len(if_caught.difference(logistic_caught)))
    # Lower the logistic threshold until its pooled volume equals the union volume.
    r2_threshold = match_pooled_volume_threshold(
        logistic_values,
        union_rule["alert_volume"],
    )
    # Require the R2 adjustment to lower rather than raise the logistic threshold.
    if r2_threshold > threshold_value + 1e-12:
        # Stop because R2 must be a volume-matched lowering control.
        raise RuntimeError("R2 threshold was not lower than the frozen logistic threshold")
    # Apply the R2 threshold inclusively to logistic scores.
    r2_alerts = logistic_values >= r2_threshold
    # Compute R2 descriptive metrics.
    r2_rule = _rule_metrics(label_values, account_values, r2_alerts)
    # Add the chosen R2 threshold to its rule block.
    r2_rule["threshold"] = float(r2_threshold)
    # Return the complete Study A aggregate block.
    return {
        "scored_rows": int(len(label_values)),
        "positives": int(label_values.sum()),
        "ato_accounts": int(len(set(account_values[label_values == 1].tolist()))),
        "rules": {
            "logistic": logistic_rule,
            "isolation_forest": if_rule,
            "union": union_rule,
            "control_r2": r2_rule,
        },
        "if_only_extra_accounts": if_only_extra,
    }


# Compute aggregate counts for one held-out LOSO scenario.
def loso_scenario_counts(labels, accounts, scenarios, logistic_alerts, if_alerts, scenario):
    # Validate labels, accounts, alert flags, and scenario labels.
    label_values = _binary_labels(labels)
    # Validate account ids.
    account_values = _int_array(accounts, "accounts")
    # Validate boolean logistic alerts.
    logistic_flags = _bool_array(logistic_alerts, "logistic_alerts")
    # Validate boolean IF alerts.
    if_flags = _bool_array(if_alerts, "if_alerts")
    # Convert scenario labels to a string array.
    scenario_values = np.asarray(scenarios, dtype=str)
    # Require scenario labels to be one-dimensional.
    if scenario_values.ndim != 1:
        # Report the malformed scenario vector.
        raise ValueError("scenarios must be one-dimensional")
    # Require all arrays to align.
    _require_aligned(
        label_values,
        account_values,
        scenario_values,
        logistic_flags,
        if_flags,
    )
    # Select scored positive rows for the requested held-out scenario.
    scenario_mask = (label_values == 1) & (scenario_values == str(scenario))
    # Collect distinct scored ATO accounts for that scenario.
    scenario_accounts = set(account_values[scenario_mask].tolist())
    # Build the union alert flag across all scored rows.
    union_flags = np.logical_or(logistic_flags, if_flags)
    # Count scenario ATO accounts caught by logistic across their scored events.
    logistic_caught = len(scenario_accounts.intersection(set(account_values[logistic_flags].tolist())))
    # Count scenario ATO accounts caught by IF across their scored events.
    if_caught = len(scenario_accounts.intersection(set(account_values[if_flags].tolist())))
    # Count scenario ATO accounts caught by the union across their scored events.
    union_caught = len(scenario_accounts.intersection(set(account_values[union_flags].tolist())))
    # Return counts only as required for Study B.
    return {
        "scenario": str(scenario),
        "scored_ato_accounts": int(len(scenario_accounts)),
        "logistic_caught": int(logistic_caught),
        "isolation_forest_caught": int(if_caught),
        "union_caught": int(union_caught),
    }


# Format an optional metric value for markdown tables.
def _format_optional(value, digits=6):
    # Render missing metrics as not applicable.
    if value is None:
        # Use a compact text marker.
        return "n/a"
    # Render numeric values with fixed decimal precision.
    return f"{float(value):.{digits}f}"


# Generate markdown only from the committed aggregate JSON payload values.
def render_markdown(payload):
    # Read method settings once for headings and context.
    method = payload["method"]
    # Read gate records once.
    gate1 = payload["gate_1_logistic_oof"]
    # Read gate 2 record.
    gate2 = payload["gate_2_if_oof"]
    # Read Study A record.
    study_a = payload["study_a"]
    # Read Study B rows.
    study_b_rows = payload["study_b_loso"]
    # Initialize markdown lines.
    lines = []
    # Write the document title.
    lines.append("# A15 Hybrid Logistic + Isolation Forest Study")
    # Add a blank line.
    lines.append("")
    # Write the purpose line.
    lines.append(
        "**Purpose.** Record the A15 descriptive Study A pooled hybrid rules and "
        "Study B leave-one-scenario-out counts on Model B dev OOF rows."
    )
    # Write the method line.
    lines.append(
        f"**Method.** `{method['folds']}` time-ordered folds; logistic threshold "
        f"`{method['logistic_threshold']}`; IF params `{method['if_params']}` on "
        f"`{method['if_features']}` features; IF alert rule `{method['if_alert_rule']}`; "
        f"R2 `{method['r2_rule']}`; scenario use `{method['scenario_usage']}`."
    )
    # Write the counts line.
    lines.append(
        f"**Counts.** Scored rows `{method['oof_rows']:,}`; positives "
        f"`{method['positives']:,}`; scored ATO accounts `{method['ato_accounts']}`; "
        "`descriptive_only=True`."
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 1 heading.
    lines.append("## Gate 1: logistic OOF reproduction")
    # Add a blank line.
    lines.append("")
    # Write the gate 1 table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed "
        "| Rows | Positives | Steps | Threshold | TP | FP |"
    )
    # Write the gate 1 alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    # Write the gate 1 values from payload.
    lines.append(
        f"| {gate1['recorded_pr_auc']:.12g} | {gate1['recomputed_pr_auc']:.12g} | "
        f"{gate1['abs_diff']:.3g} | {gate1['tolerance']:.3g} | `{gate1['passed']}` | "
        f"{gate1['rows']:,} | {gate1['positives']:,} | "
        f"{gate1['steps'][0]}-{gate1['steps'][1]} | {gate1['threshold']:.12g} | "
        f"{gate1['threshold_tp']} | {gate1['threshold_fp']} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 2 heading.
    lines.append("## Gate 2: regenerated IF OOF PR-AUC report")
    # Add a blank line.
    lines.append("")
    # Write the gate 2 table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Same scheme "
        "| Applied | Passed | Recorded rows/steps | Recomputed rows/steps |"
    )
    # Write the gate 2 alignment row.
    lines.append("|---:|---:|---:|---:|---|---|---|---|---|")
    # Write the gate 2 values from payload.
    lines.append(
        f"| {gate2['recorded_pr_auc']:.12g} | {gate2['recomputed_pr_auc']:.12g} | "
        f"{gate2['abs_diff']:.6g} | {gate2['tolerance']:.3g} | "
        f"`{gate2['same_scheme']}` | `{gate2['applied']}` | `{gate2['passed']}` | "
        f"{gate2['recorded_rows']:,} / {gate2['recorded_steps'][0]}-"
        f"{gate2['recorded_steps'][1]} | {gate2['recomputed_rows']:,} / "
        f"{gate2['recomputed_steps'][0]}-{gate2['recomputed_steps'][1]} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 2 interpretation note.
    lines.append(f"Gate 2 note: {gate2['note']}.")
    # Add a blank line.
    lines.append("")
    # Write the Study A heading.
    lines.append("## Study A: pooled hybrid rules and R2 control")
    # Add a blank line.
    lines.append("")
    # Write the Study A table heading.
    lines.append("| Rule | Accounts caught (of 61) | Event precision | Alert volume | Alert rate |")
    # Write the Study A alignment row.
    lines.append("|---|---:|---:|---:|---:|")
    # Define display labels and payload keys in report order.
    rule_rows = (
        ("Logistic frozen threshold", "logistic"),
        ("Isolation Forest q99", "isolation_forest"),
        ("Union", "union"),
        ("R2 lowered logistic control", "control_r2"),
    )
    # Write one row per rule from payload values.
    for label, key in rule_rows:
        # Read the rule block.
        block = study_a["rules"][key]
        # Append the compact markdown row.
        lines.append(
            f"| {label} | {block['accounts_caught']} | "
            f"{_format_optional(block['event_precision'])} | {block['alert_volume']:,} | "
            f"{block['alert_rate']:.6f} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the union/IF-only summary line.
    lines.append(
        f"IF-only extra ATO accounts caught: `{study_a['if_only_extra_accounts']}`. "
        f"R2 threshold: `{study_a['rules']['control_r2']['threshold']:.12g}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the actual IF per-fold alert-rate heading.
    lines.append("### Actual IF alert rate per fold")
    # Add a blank line.
    lines.append("")
    # Write the per-fold table heading.
    lines.append(
        "| Fold | q99 threshold | Training rows | Training alert rate "
        "| Validation rows | Validation alerts | Actual validation alert rate |"
    )
    # Write the per-fold alignment row.
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    # Write one row per fold from payload.
    for fold in study_a["if_alert_rate_per_fold"]:
        # Append the fold values.
        lines.append(
            f"| {fold['fold_id']} | {fold['threshold']:.12g} | "
            f"{fold['training_rows']:,} | {fold['training_alert_rate']:.6f} | "
            f"{fold['validation_rows']:,} | {fold['validation_alerts']:,} | "
            f"{fold['validation_alert_rate']:.6f} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the Study B heading.
    lines.append("## Study B: leave-one-scenario-out counts")
    # Add a blank line.
    lines.append("")
    # Write the Study B table heading.
    lines.append(
        "| Held-out scenario | Scored ATO accounts | Logistic caught | IF caught | Union caught |"
    )
    # Write the Study B alignment row.
    lines.append("|---|---:|---:|---:|---:|")
    # Write one row per held-out scenario from payload.
    for row in study_b_rows:
        # Append counts only as required.
        lines.append(
            f"| `{row['scenario']}` | {row['scored_ato_accounts']} | "
            f"{row['logistic_caught']} | {row['isolation_forest_caught']} | "
            f"{row['union_caught']} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the hashes heading.
    lines.append("## Frozen artifact hashes")
    # Add a blank line.
    lines.append("")
    # Write the hash table heading.
    lines.append("| Artifact | Path | SHA-256 before | SHA-256 after | Expected | Unchanged |")
    # Write the hash alignment row.
    lines.append("|---|---|---|---|---|---|")
    # Define display labels and payload keys in fixed order.
    hash_rows = (
        ("Model A XGBoost", "model_a_xgboost"),
        ("Model B logistic", "model_b_logistic"),
        ("Model B Isolation Forest", "model_b_isolation_forest"),
    )
    # Write one hash row per frozen artifact.
    for label, key in hash_rows:
        # Read the hash block.
        block = payload["hashes"][key]
        # Append the hash row.
        lines.append(
            f"| {label} | `{block['path']}` | `{block['before']}` | `{block['after']}` | "
            f"`{block['expected']}` | `{block['unchanged']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the limits heading.
    lines.append("## Limits")
    # Add a blank line.
    lines.append("")
    # Write every required limit bullet from payload.
    for limit in payload["limits"]:
        # Append one bullet per limit.
        lines.append(f"- {limit}")
    # Return the markdown with a trailing newline.
    return "\n".join(lines) + "\n"
