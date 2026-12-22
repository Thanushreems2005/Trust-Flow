# Purpose: Derive corrected post-hoc Model B Audit 2 and Audit 3 values from an already-loaded trust-audit raw dictionary without mutating or rewriting the recorded raw JSON.
# Inputs: An in-memory raw dictionary containing recorded Audit 2 estimator rows and the exploratory Audit 3 Model B row; no file, data, model, artifact, runner, or provider access.
# Outputs: Pure derived row dictionaries for Model B logistic/XGBoost, one derived exploratory row with the section 4 line 129 reference, and recorded-vs-derived Audit 2 status counts.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_derive -v
# Used by: A4 post-hoc results derivation after the recorded raw JSON is treated as read-only evidence.

# Use copy to clone nested input dictionaries so callers' raw evidence is never mutated.
import copy  # Standard-library deep-copy helper.
# Use math for finite checks and NaN reporting when a recorded count is missing.
import math  # Standard-library numeric predicate helper.
# Import the frozen status helpers so the derivation reuses the tested section 1, 3, and 4 rules.
from src.audits.trust_audit_core import aggregate_status, drift_status, no_time_status  # Frozen status rules.

# Freeze the recorded Model B OOF validation row count from section 11.3.
MODEL_B_OOF_ROWS = 110016  # Recorded Model B OOF rows.
# Freeze the recorded Model B OOF positive count from section 11.3.
MODEL_B_OOF_POSITIVES = 458  # Recorded Model B OOF positives.
# Freeze the section 4 line 129 Model B XGBoost validation PR-AUC.
MODEL_B_REFERENCE_PR_AUC = 0.16230866641023795  # Spec line 129 reference PR-AUC.
# Freeze the two Model B Audit 2 estimator ids in report order.
MODEL_B_AUDIT2_IDS = ("model_b_logistic", "model_b_xgboost")  # Derived Audit 2 row order.
# Freeze the count fields needed before calling the core drift rule.
_REQUIRED_COUNTS = ("val_tp", "val_fp", "val_rows", "test_tp", "test_fp", "test_rows")  # Required count fields.
# Freeze the three statuses so totals always include zero-count keys.
_STATUSES = ("PASS", "FAIL", "INCONCLUSIVE")  # Frozen status vocabulary.


# Return True only for a finite real number so None and non-numeric values cannot reach core arithmetic.
def _finite(value):  # Return a boolean finite-number predicate.
    # Exclude booleans because Python treats them as integers but JSON counts should be numeric.
    if isinstance(value, bool):  # Boolean guard.
        # A boolean is not a valid count or metric operand.
        return False  # Reject booleans.
    # Require an integer or float and a finite numeric value.
    return isinstance(value, (int, float)) and math.isfinite(value)  # Finite numeric predicate.


# Compute a descriptive ratio or None when an operand is missing or the denominator is zero.
def _ratio(numerator, denominator):  # Return a finite ratio or None.
    # Require both operands to be finite numbers.
    if not _finite(numerator) or not _finite(denominator):  # Missing/non-numeric guard.
        # Report an undefined ratio without raising.
        return None  # Undefined ratio.
    # A zero denominator cannot produce a finite ratio.
    if denominator == 0:  # Zero-denominator guard.
        # Report an undefined ratio without raising.
        return None  # Undefined ratio.
    # Compute the descriptive ratio from finite operands.
    return numerator / denominator  # Finite ratio.


# Return the Audit 2 estimator mapping or an empty mapping when the raw shape is absent.
def _audit2_estimators(raw):  # Return the recorded Audit 2 estimator mapping.
    # Require the outer raw object to be a dictionary.
    if not isinstance(raw, dict):  # Raw-type guard.
        # An absent raw object has no estimator rows.
        return {}  # Empty estimator mapping.
    # Read the Audit 2 block safely.
    audit2 = raw.get("audit2")  # Recorded Audit 2 block.
    # Require the Audit 2 block to be a dictionary.
    if not isinstance(audit2, dict):  # Audit 2 type guard.
        # An absent Audit 2 block has no estimator rows.
        return {}  # Empty estimator mapping.
    # Read the per-estimator mapping safely.
    estimators = audit2.get("estimators")  # Recorded per-estimator rows.
    # Require the estimator container to be a dictionary.
    if not isinstance(estimators, dict):  # Estimator-container guard.
        # A malformed estimator container has no usable rows.
        return {}  # Empty estimator mapping.
    # Return the recorded estimator mapping without copying it here.
    return estimators  # Caller will copy rows before derivation.


# List every required count field that is missing or non-finite in one row.
def _missing_counts(row):  # Return the missing required count names.
    # Return the field names whose values cannot be used by drift_status.
    return [name for name in _REQUIRED_COUNTS if not _finite(row.get(name))]  # Missing count names.


# Build one derived Model B Audit 2 row from recorded counts while ignoring recorded val_positives.
def _derive_model_b_row(row):  # Return one derived Audit 2 row.
    # Clone the recorded row so the raw evidence is not mutated.
    derived = copy.deepcopy(row)  # Independent row copy.
    # Replace the missing recorded val_positives with the frozen OOF positive count.
    derived["val_positives"] = MODEL_B_OOF_POSITIVES  # Derived OOF positives.
    # Compute the descriptive validation prevalence from the frozen OOF counts.
    validation_prevalence = _ratio(MODEL_B_OOF_POSITIVES, derived.get("val_rows"))  # Derived validation rate.
    # Compute the descriptive test prevalence from the recorded test counts.
    test_prevalence = _ratio(derived.get("test_positives"), derived.get("test_rows"))  # Derived test rate.
    # Store the derived validation prevalence.
    derived["validation_prevalence"] = validation_prevalence  # Section 11.3 validation rate.
    # Store the derived test prevalence.
    derived["test_prevalence"] = test_prevalence  # Section 11.3 test rate.
    # Store the descriptive prevalence ratio only when both rates are defined.
    derived["prevalence_ratio"] = _ratio(test_prevalence, validation_prevalence)  # Section 11.3 rate ratio.
    # Identify any count field that prevents the core drift rule from running.
    missing = _missing_counts(derived)  # Missing count names.
    # Return an INCONCLUSIVE row when a required count is missing.
    if missing:  # Missing-count branch.
        # Leave the drift criteria undefined.
        derived["precision_difference"] = math.nan  # Undefined precision criterion.
        # Leave the ratio criterion undefined.
        derived["alert_rate_ratio"] = math.nan  # Undefined alert-rate criterion.
        # Report INCONCLUSIVE because the status rules cannot be evaluated.
        derived["status"] = "INCONCLUSIVE"  # Missing-count status.
        # Name every missing count in the reason.
        derived["reason"] = "missing required count(s): " + ", ".join(missing)  # Missing-count reason.
    # Otherwise recompute the section 3 status from the recorded counts only.
    else:  # Complete-count branch.
        # Call the frozen core drift rule with the six recorded counts.
        drift = drift_status(derived["val_tp"], derived["val_fp"], derived["val_rows"], derived["test_tp"], derived["test_fp"], derived["test_rows"])  # Recomputed drift result.
        # Copy the recomputed criteria and status into the derived row.
        derived.update(drift)  # Recomputed precision, ratio, and status.
        # Clear the recorded reason because the status now comes from the recomputed counts.
        derived["reason"] = None  # No stale missing-positives reason.
    # Mark the row as derived rather than recorded.
    derived["derived"] = True  # Derived-row marker.
    # Return the independent derived row.
    return derived  # Derived Audit 2 row.


# Build a placeholder row when the recorded Model B row is absent.
def _missing_model_b_row(estimator_id):  # Return one INCONCLUSIVE placeholder row.
    # Return a row that cannot establish PASS without recorded counts.
    return {"estimator_id": estimator_id, "val_positives": MODEL_B_OOF_POSITIVES, "validation_prevalence": None, "test_prevalence": None, "prevalence_ratio": None, "precision_difference": math.nan, "alert_rate_ratio": math.nan, "status": "INCONCLUSIVE", "reason": "missing recorded row", "derived": True}  # Missing-row placeholder.


# Derive the two Model B Audit 2 rows from an already-loaded raw dictionary.
def derive_audit2_model_b(raw):  # Return derived Model B Audit 2 rows.
    # Read the recorded Audit 2 estimator rows without mutating them.
    estimators = _audit2_estimators(raw)  # Recorded estimator mapping.
    # Prepare the derived row mapping in the frozen report order.
    derived_rows = {}  # Estimator id to derived row.
    # Walk the two Model B estimator ids in order.
    for estimator_id in MODEL_B_AUDIT2_IDS:  # Cover both Model B rows.
        # Read the recorded row for this estimator.
        row = estimators.get(estimator_id)  # Recorded row or None.
        # Derive the row when the recorded shape is usable.
        if isinstance(row, dict):  # Usable-row branch.
            # Store the recomputed row.
            derived_rows[estimator_id] = _derive_model_b_row(row)  # Derived row.
        # Otherwise store an explicit INCONCLUSIVE placeholder.
        else:  # Missing-row branch.
            # Store the placeholder row.
            derived_rows[estimator_id] = _missing_model_b_row(estimator_id)  # Missing-row placeholder.
    # Return the derived rows plus a container marker.
    return {"estimators": derived_rows, "derived": True}  # Derived Audit 2 Model B block.


# Derive the exploratory Model B Audit 3 row with the section 4 line 129 reference.
def derive_audit3_model_b(raw):  # Return the derived exploratory row.
    # Read the recorded exploratory row safely.
    source = raw.get("audit3_model_b_exploratory") if isinstance(raw, dict) else None  # Recorded exploratory row.
    # Return an explicit placeholder when the recorded row is absent.
    if not isinstance(source, dict):  # Missing-row branch.
        # Return a row that cannot establish PASS without recorded metrics.
        return {"status": "INCONCLUSIVE", "reference_pr_auc": MODEL_B_REFERENCE_PR_AUC, "relative_drop": math.nan, "no_time_status": "INCONCLUSIVE", "derived": True, "exploratory": True, "reason": "missing recorded exploratory row"}  # Missing exploratory row.
    # Clone the recorded exploratory row so the raw evidence is not mutated.
    derived = copy.deepcopy(source)  # Independent exploratory row copy.
    # Read the recorded no-time PR-AUC.
    no_time = derived.get("no_time_pr_auc")  # Recorded no-time PR-AUC.
    # Recompute the no-time status only when the no-time PR-AUC is finite.
    if _finite(no_time):  # Finite no-time branch.
        # Use the corrected Model B reference as both reference and no separate control.
        no_time_check = no_time_status(MODEL_B_REFERENCE_PR_AUC, no_time, MODEL_B_REFERENCE_PR_AUC)  # Recomputed no-time status.
        # Compute the corrected relative drop for reporting.
        relative_drop = (MODEL_B_REFERENCE_PR_AUC - no_time) / MODEL_B_REFERENCE_PR_AUC  # Corrected relative drop.
    # Otherwise report an undefined no-time check.
    else:  # Missing/non-finite no-time branch.
        # A non-finite no-time PR-AUC cannot establish PASS or FAIL.
        no_time_check = "INCONCLUSIVE"  # Undefined no-time status.
        # Report an undefined relative drop.
        relative_drop = math.nan  # Undefined relative drop.
    # Replace the recorded Model A reference with the section 4 line 129 Model B reference.
    derived["reference_pr_auc"] = MODEL_B_REFERENCE_PR_AUC  # Corrected Model B reference.
    # Store the recomputed no-time status.
    derived["no_time_status"] = no_time_check  # Derived no-time status.
    # Store the recomputed relative drop.
    derived["relative_drop"] = relative_drop  # Derived relative drop.
    # Keep the recorded time-only status unchanged as required.
    time_only_check = derived.get("time_only_status")  # Unchanged time-only status.
    # Recompute the exploratory overall status from the derived no-time and unchanged time-only checks.
    derived["status"] = aggregate_status([no_time_check, time_only_check])  # Derived overall status.
    # Mark the row as derived.
    derived["derived"] = True  # Derived-row marker.
    # Mark the row as exploratory.
    derived["exploratory"] = True  # Exploratory marker.
    # Clear stale failure reasons when the derived status is PASS.
    if derived["status"] == "PASS":  # Derived-pass branch.
        # Remove any recorded failure reason that no longer applies.
        derived["reason"] = None  # No stale reason.
        # Remove any recorded failure reason list that no longer applies.
        derived["reasons"] = []  # No stale reasons.
    # Return the independent derived row.
    return derived  # Derived exploratory row.


# Count statuses in one estimator mapping.
def _count_statuses(rows):  # Return PASS/FAIL/INCONCLUSIVE counts.
    # Start every status count at zero so the result shape is stable.
    counts = {status: 0 for status in _STATUSES}  # Zeroed status counts.
    # Walk every recorded estimator row.
    for row in rows.values():  # Cover every estimator.
        # Ignore malformed rows that are not dictionaries.
        if not isinstance(row, dict):  # Row-type guard.
            # Move to the next row.
            continue  # Ignore malformed row.
        # Read the row status.
        status = row.get("status")  # Recorded or derived status.
        # Count only the three frozen status strings.
        if status in counts:  # Known-status guard.
            # Increment the matching status count.
            counts[status] += 1  # One more row with this status.
    # Return the stable counts mapping.
    return counts  # Status counts.


# Derive recorded and derived Audit 2 status totals from an already-loaded raw dictionary.
def derive_audit2_totals(raw):  # Return recorded and derived status counts.
    # Read the recorded Audit 2 estimator rows without mutating them.
    recorded_rows = _audit2_estimators(raw)  # Recorded estimator mapping.
    # Count the recorded statuses.
    recorded_counts = _count_statuses(recorded_rows)  # Recorded status counts.
    # Clone the recorded rows so the derived update cannot mutate the raw evidence.
    derived_rows = copy.deepcopy(recorded_rows)  # Independent row mapping.
    # Replace the two Model B rows with their derived versions.
    derived_rows.update(derive_audit2_model_b(raw)["estimators"])  # Derived Model B replacements.
    # Count the derived statuses across the full Audit 2 scope.
    derived_counts = _count_statuses(derived_rows)  # Derived status counts.
    # Return both count mappings for post-hoc comparison.
    return {"recorded": recorded_counts, "derived": derived_counts}  # Recorded-vs-derived totals.
