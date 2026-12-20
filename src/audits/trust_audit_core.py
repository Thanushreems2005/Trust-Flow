# Purpose: Implement pure toy-number status helpers for the frozen trust-audit protocol (sections 1, 2, 3, 4, 8, and 11) plus A6 v2 multi-seed interpretation and positives-per-account diagnostic helpers.
# Inputs: In-memory toy scalars, count tuples, status lists, feature-name strings, fraction values, and account/label sequences only; no file, data, model, artifact, or .npz I/O.
# Outputs: Status strings PASS/FAIL/INCONCLUSIVE, a drift dict with precision_difference/alert_rate_ratio/status, sorted forbidden-name hits, multi-seed rule outcomes, and account-concentration summaries.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_core -v
# Used by: A3's trust-audit data runner after the A2a toy tests pass; A3 still owns all real-input loading, fitting, and the single run.
# Open item: forbidden-name matching uses a documented A2a case choice (exact case-sensitive; substrings and id_ prefix case-insensitive) pending confirmation.

# Use math for finite/NaN checks so undefined operands follow section 1 without any I/O dependency.
import math  # Standard-library numeric predicate helper.
# Use numpy for array conversions when computing the positives-per-account diagnostic.
import numpy as np  # Standard repository numeric dependency.

# Freeze the three allowed section 1 status strings in one place for spelling consistency.
_PASS = "PASS"  # Status when every required check completed and passed.
_FAIL = "FAIL"  # Status when at least one evaluable required check failed.
_INCONCLUSIVE = "INCONCLUSIVE"  # Status when no check failed but an operand is missing or undefined.

# Use 1e-12 slack so binary floating-point rounding cannot flip an inclusive boundary either way.
_FLOAT_SLACK = 1e-12  # The tolerance applies only to comparisons, never to reported raw values.


# Aggregate component statuses exactly as section 1 requires.
def aggregate_status(statuses):  # Return one of PASS, FAIL, or INCONCLUSIVE.
    # Materialize the iterable once so emptiness and every status can be inspected safely.
    values = list(statuses)  # Preserve caller order while allowing repeated scans.
    # Section 1 makes any FAIL dominate every other status.
    if any(value == _FAIL for value in values):  # Check for any failing component.
        return _FAIL  # Report FAIL immediately.
    # Section 1 requires PASS only when components exist and every component is PASS.
    if values and all(value == _PASS for value in values):  # Require a non-empty all-PASS list.
        return _PASS  # Report PASS for a complete passing list.
    # An empty list or any INCONCLUSIVE/unknown entry cannot establish PASS.
    return _INCONCLUSIVE  # Report INCONCLUSIVE as the safe remaining status.


# Apply the section 3 Audit 2 drift inequalities to toy confusion counts.
def drift_status(val_tp, val_fp, val_rows, test_tp, test_fp, test_rows):  # Return raw criteria plus status dict.
    # Sum validation alerts so precision and alert rate share one denominator.
    val_alerts = val_tp + val_fp  # Validation TP plus FP.
    # Sum test alerts so precision and alert rate share one denominator.
    test_alerts = test_tp + test_fp  # Test TP plus FP.
    # Leave validation precision as NaN when there are no validation alerts.
    val_precision = val_tp / val_alerts if val_alerts > 0 else math.nan  # Undefined precision rule.
    # Leave test precision as NaN when there are no test alerts.
    test_precision = test_tp / test_alerts if test_alerts > 0 else math.nan  # Undefined precision rule.
    # Compute the absolute precision difference only when both precisions are finite.
    precision_difference = abs(test_precision - val_precision) if math.isfinite(val_precision) and math.isfinite(test_precision) else math.nan  # Report NaN for an undefined criterion.
    # Leave validation alert rate as NaN when validation rows are not positive.
    val_rate = val_alerts / val_rows if val_rows > 0 else math.nan  # Guard the row denominator.
    # Leave test alert rate as NaN when test rows are not positive.
    test_rate = test_alerts / test_rows if test_rows > 0 else math.nan  # Guard the row denominator.
    # Leave the ratio as NaN when validation alert rate is zero or non-finite, or the test rate is non-finite.
    alert_rate_ratio = test_rate / val_rate if math.isfinite(val_rate) and val_rate > 0 and math.isfinite(test_rate) else math.nan  # Undefined ratio rule.
    # Track whether any evaluable criterion violated its pre-set boundary.
    violated = False  # Section 3 gives FAIL priority over undefined operands.
    # Track whether any criterion lacked a finite operand needed for evaluation.
    undefined = False  # Section 3 falls back to INCONCLUSIVE only when nothing failed.
    # Evaluate the precision criterion only when its difference is finite.
    if math.isfinite(precision_difference):  # Precision criterion must be evaluable.
        # Violate when the difference exceeds 0.10 beyond float slack.
        if precision_difference > 0.10 + _FLOAT_SLACK:  # Inclusive 0.10 boundary with float slack.
            violated = True  # Record a precision violation.
    else:  # Non-finite difference cannot establish PASS or FAIL.
        undefined = True  # Record an undefined precision criterion.
    # Evaluate the alert-rate ratio criterion only when the ratio is finite.
    if math.isfinite(alert_rate_ratio):  # Ratio criterion must be evaluable.
        # Violate when the finite ratio falls outside the inclusive [0.5, 2.0] band.
        if alert_rate_ratio < 0.5 - _FLOAT_SLACK or alert_rate_ratio > 2.0 + _FLOAT_SLACK:  # Inclusive ratio boundaries with float slack.
            violated = True  # Record an alert-rate ratio violation.
    else:  # Non-finite ratio cannot establish PASS or FAIL.
        undefined = True  # Record an undefined ratio criterion.
    # Any violated evaluable criterion is FAIL even if the other operand is undefined.
    if violated:  # Apply section 3 failure precedence.
        status = _FAIL  # Report FAIL for a violated criterion.
    # Without a violation, any undefined operand blocks PASS and yields INCONCLUSIVE.
    elif undefined:  # Apply section 1/3 incomplete-result precedence.
        status = _INCONCLUSIVE  # Report INCONCLUSIVE when operands are missing.
    # Otherwise both criteria were finite and within their inclusive limits.
    else:  # Both criteria passed.
        status = _PASS  # Report PASS only when both criteria pass.
    # Return the required keys so callers can report every raw value and the final status.
    return {"precision_difference": precision_difference, "alert_rate_ratio": alert_rate_ratio, "status": status}  # Section 3 report shape.


# Apply the section 2 Audit 1a label-shuffle PR-AUC limit to toy metrics.
def shuffle_status(pr_auc, positives, rows, factor=1.5):  # Return PASS, FAIL, or INCONCLUSIVE.
    # Treat non-finite PR-AUC or invalid rate inputs as undefined per sections 1 and 2.
    if not math.isfinite(pr_auc) or rows <= 0 or not math.isfinite(positives) or not math.isfinite(factor):  # Guard undefined operands.
        return _INCONCLUSIVE  # Missing or non-finite values cannot establish a pass or fail.
    # Compute the frozen violation limit from the validation fraud rate.
    limit = factor * positives / rows  # Section 2 uses 1.5 times the validation fraud rate.
    # Treat a non-finite limit as undefined rather than returning a misleading status.
    if not math.isfinite(limit):  # Guard overflow or invalid arithmetic.
        return _INCONCLUSIVE  # An undefined limit cannot establish PASS or FAIL.
    # Pass when PR-AUC is at or below the limit, keeping the boundary inclusive with float slack.
    if pr_auc <= limit + _FLOAT_SLACK:  # Inclusive upper bound with float slack.
        return _PASS  # Shuffled PR-AUC stayed within the one-sided limit.
    # A finite PR-AUC strictly above the limit violates the shuffle rule.
    return _FAIL  # Shuffled PR-AUC exceeded the limit.


# Apply section 4 and amendment 11.2 to the Audit 3 no-time check.
def no_time_status(reference, no_time, control, drop_limit=0.20, control_tol=0.05):  # Return PASS, FAIL, or INCONCLUSIVE.
    # Require a positive finite reference and finite no-time, control, and parameter operands.
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(no_time) or not math.isfinite(control) or not math.isfinite(drop_limit) or not math.isfinite(control_tol):  # Section 4 and section 1 operand rules.
        return _INCONCLUSIVE  # Undefined or non-positive reference cannot be judged.
    # Compute the amendment 11.2 relative gap between the fresh control and saved reference.
    control_gap = abs(control - reference) / reference  # 11.2 control gap formula.
    # Amendment 11.2 makes a control gap above 0.05 override the drop judgment as INCONCLUSIVE.
    if control_gap > control_tol + _FLOAT_SLACK:  # Strict > keeps the 0.05 boundary inclusive with float slack.
        return _INCONCLUSIVE  # Retrain noise makes the no-time check inconclusive.
    # Compute the section 4 relative drop of the no-time model from the reference.
    relative_drop = (reference - no_time) / reference  # Section 4 relative drop formula.
    # Pass when the relative drop is at most 0.20, keeping the boundary inclusive with float slack.
    if relative_drop <= drop_limit + _FLOAT_SLACK:  # Inclusive upper bound with float slack.
        return _PASS  # No-time model did not exceed the allowed drop.
    # A finite relative drop beyond the limit fails the required no-time check.
    return _FAIL  # No-time model dropped more than the allowed limit.


# Apply the section 4 time-only shortcut rule to a toy PR-AUC.
def time_only_status(pr_auc, positives, rows):  # Return PASS, FAIL, or INCONCLUSIVE.
    # Treat non-finite PR-AUC or invalid rate inputs as undefined per sections 1 and 4.
    if not math.isfinite(pr_auc) or rows <= 0 or not math.isfinite(positives):  # Guard undefined operands.
        return _INCONCLUSIVE  # Missing or non-finite values cannot establish a pass or fail.
    # Compute the frozen 2x validation fraud-rate limit.
    limit = 2.0 * positives / rows  # Section 4 uses 2 times the validation fraud rate.
    # Treat a non-finite limit as undefined rather than returning a misleading status.
    if not math.isfinite(limit):  # Guard overflow or invalid arithmetic.
        return _INCONCLUSIVE  # An undefined limit cannot establish PASS or FAIL.
    # Pass when PR-AUC is at or below the limit, keeping the boundary inclusive with float slack.
    if pr_auc <= limit + _FLOAT_SLACK:  # Inclusive upper bound with float slack.
        return _PASS  # Time-only model stayed within the 2x rate limit.
    # A finite PR-AUC strictly above the limit violates the time-only shortcut rule.
    return _FAIL  # Time-only model exceeded the 2x rate limit.


# Apply the section 2 Audit 1b forbidden-name rules to an in-memory name list.
def forbidden_hits(names, exact, substrings, id_prefix=None):  # Return sorted unique offending names.
    # Build an exact-name set for case-sensitive membership checks.
    exact_set = set(exact)  # Exact forbidden names keep their recorded case.
    # Lowercase the target-like substrings once for case-insensitive matching.
    lowered_substrings = tuple(token.lower() for token in substrings)  # Substring checks ignore case by A2a choice.
    # Lowercase the optional id prefix once when a prefix rule is supplied.
    lowered_prefix = id_prefix.lower() if id_prefix is not None else None  # Prefix checks ignore case by A2a choice.
    # Collect offending names in a set so duplicates are reported once.
    hits = set()  # Deduplicate matches for deterministic output.
    # Evaluate every candidate feature name against all three section 1b rules.
    for name in names:  # Scan caller-provided names without reading any file.
        # Match exact forbidden names case-sensitively as the documented A2a choice.
        if name in exact_set:  # Exact-name rule.
            hits.add(name)  # Record the offending name.
            continue  # No need to apply remaining rules to an already-recorded name.
        # Match target-like substrings case-insensitively so case variants cannot evade the rule.
        if any(token in name.lower() for token in lowered_substrings):  # Substring rule.
            hits.add(name)  # Record the offending name.
            continue  # No need to apply the prefix rule to an already-recorded name.
        # Match the optional id_ prefix case-insensitively when configured.
        if lowered_prefix is not None and name.lower().startswith(lowered_prefix):  # Prefix rule.
            hits.add(name)  # Record the offending name.
    # Return sorted unique hits so tests and reports see deterministic order.
    return sorted(hits)  # Deterministic sorted list of offending names.


# Apply the A6 v2 declared multi-seed fraction-above-limit interpretation rule.
def interpret_multiseed(fraction):  # Return the frozen interpretation outcome for a fraction above limit.
    # Reject non-numeric, boolean, non-finite, or out-of-range fractions as undefined.
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not math.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:  # Validate a finite in-range fraction.
        # Undefined fractions cannot support either interpretation.
        return _INCONCLUSIVE  # Ambiguous or invalid fraction.
    # Fractions at or below 0.25 are consistent with variance rather than leakage.
    if fraction <= 0.25:  # Inclusive variance boundary.
        # Report the declared variance interpretation.
        return "variance, leakage not supported"  # Declared <=0.25 rule outcome.
    # Fractions at or above 0.50 indicate persistent excess across seeds.
    if fraction >= 0.50:  # Inclusive persistent boundary.
        # Report the declared persistent-excess interpretation.
        return "persistent, investigate features"  # Declared >=0.50 rule outcome.
    # Fractions strictly between the two thresholds are inconclusive.
    return _INCONCLUSIVE  # Middle band has no frozen interpretation.


# Summarise positives concentrated per account without changing any status rule.
def positives_per_account(accounts, labels):  # Return aggregate account-concentration diagnostic counts and statistics.
    # Materialise account ids once in row order.
    account_list = list(accounts)  # Account ids in input order.
    # Materialise labels once so length and values align by position.
    label_list = list(labels)  # Labels in the same row order.
    # Require one label per account id before computing any statistic.
    if len(account_list) != len(label_list):  # Length mismatch guard.
        # Refuse silently truncating mismatched inputs.
        raise ValueError("accounts and labels must have the same length")  # Invalid aligned inputs.
    # Start an accumulator for positives per distinct account.
    counts = {}  # Account id to positive-row count.
    # Count total positive rows across all accounts.
    positives = 0  # Positive-row counter.
    # Walk every aligned account and label pair.
    for account, label in zip(account_list, label_list):  # Cover every row.
        # Ensure an account id is present in the accumulator even with zero positives.
        counts.setdefault(account, 0)  # Preserve distinct account coverage.
        # Treat any nonzero integer label as one positive row.
        if int(label) != 0:  # Positive-row check.
            # Increment the account's positive concentration.
            counts[account] += 1  # Account positive count.
            # Increment the total positive row count.
            positives += 1  # Total positive rows.
    # Keep only accounts that contributed at least one positive row.
    per_positive_account = [count for count in counts.values() if count > 0]  # Positive-account positive counts.
    # Count positive accounts without dividing by zero later.
    distinct_positive = len(per_positive_account)  # Number of distinct positive accounts.
    # Compute undefined mean/median and zero extrema when no account has positives.
    if distinct_positive == 0:  # No-positive branch.
        # Zero maximum is the documented empty convention.
        maximum = 0  # No positive accounts.
        # Zero minimum is the documented empty convention.
        minimum = 0  # No positive accounts.
        # Undefined mean stays NaN.
        mean = float("nan")  # Undefined arithmetic mean.
        # Undefined median stays NaN.
        median = float("nan")  # Undefined median statistic.
    # Compute per-account statistics when positive accounts exist.
    else:  # Positive-account branch.
        # Maximum positives on one positive account.
        maximum = int(max(per_positive_account))  # Most concentrated account.
        # Minimum positives on one positive account.
        minimum = int(min(per_positive_account))  # Least concentrated positive account.
        # Mean positives per positive account.
        mean = float(sum(per_positive_account) / distinct_positive)  # Average concentration.
        # Median positives per positive account.
        median = float(np.median(per_positive_account))  # Middle concentration value.
    # Return plain Python aggregate scalars only.
    return {  # Diagnostic summary dictionary.
        "rows": int(len(label_list)),  # Total aligned rows.
        "positives": int(positives),  # Total positive rows.
        "distinct_accounts": int(len(counts)),  # Distinct account count.
        "distinct_positive_accounts": int(distinct_positive),  # Distinct accounts with positives.
        "max_positives_per_positive_account": maximum,  # Maximum positives on one positive account.
        "min_positives_per_positive_account": minimum,  # Minimum positives on one positive account.
        "mean_positives_per_positive_account": mean,  # Mean positives per positive account.
        "median_positives_per_positive_account": median,  # Median positives per positive account.
    }  # Finish diagnostic summary.
