# Purpose: Implement Audit 2 drift plumbing for the frozen trust-audit protocol (sections 3, 5, 6, 7, and 11.3) with A6 v2 nested positives-path and optional-prevalence fixes.
# Inputs: A relative-path spec_table, recorded aggregate JSON fields, in-memory drift records, and one permitted aggregate output path; no test rows, score arrays, models, or refits.
# Outputs: Per-estimator drift records, 15 report rows plus an overall status, and a sanitized permitted aggregate JSON writer.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_drift -v
# Used by: A3b-1 red/green verification and the A3 trust-audit runner.

# Use json for reading recorded JSON and writing the aggregate raw JSON.
import json  # Standard-library JSON encoder/decoder.
# Use math for finite checks on drift and prevalence values.
import math  # Standard-library numeric predicates.
# Use Path for relative input and output paths.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy to reject ndarrays in aggregate output.
import numpy as np  # Standard repository numeric dependency.
# Import the pure section 1 and 3 helpers already frozen by A2a.
from src.audits.trust_audit_core import aggregate_status, drift_status  # Reuse the tested status rules.
# Import the section 7 output-path guard already frozen by A2b.
from src.audits.trust_audit_guards import assert_output_allowed  # Refuse non-permitted outputs.

# List the recorded fields that section 3 and section 11.3 require in each estimator record.
_REQUIRED_FIELDS = (  # Missing or null any of these makes the estimator INCONCLUSIVE.
    "val_tp",  # Validation true positives.
    "val_fp",  # Validation false positives.
    "val_rows",  # Validation row count.
    "test_tp",  # Test true positives.
    "test_fp",  # Test false positives.
    "test_rows",  # Test row count.
    "threshold",  # Frozen validation threshold.
    "threshold_rule",  # Threshold-selection rule text.
)  # Finish the required-field list; descriptive prevalence fields are optional per A6 v2.
# Freeze the aggregate-only list limit from the A3b-1 contract.
_MAX_AGGREGATE_LIST = 1000  # Longer lists are treated as row-level data.


# Build one spec entry for a Model A/B supervised final_results.json record.
def _supervised_spec(dataset, configuration, results_path, estimator):  # Return one estimator spec.
    # Build the validation-side key map using the recorded estimator record.
    validation_keys = {  # Every section 3 validation field.
        "tp": ("estimators", estimator, "validation_metrics", "tp"),  # Validation TP key.
        "fp": ("estimators", estimator, "validation_metrics", "fp"),  # Validation FP key.
        "rows": ("estimators", estimator, "validation_metrics", "rows"),  # Validation rows key.
        "positives": ("estimators", estimator, "validation_metrics", "positives"),  # Validation positives nested under the estimator record for A6 v2 Model A/B.
        "threshold": ("estimators", estimator, "threshold"),  # Validation threshold key.
        "threshold_rule": ("estimators", estimator, "threshold_rule"),  # Validation threshold-rule key.
    }  # Finish the validation key map.
    # Build the test-side key map using the same recorded estimator record.
    test_keys = {  # Every section 3 test field.
        "tp": ("estimators", estimator, "test_metrics", "tp"),  # Test TP key.
        "fp": ("estimators", estimator, "test_metrics", "fp"),  # Test FP key.
        "rows": ("estimators", estimator, "test_metrics", "rows"),  # Test rows key.
        "positives": ("test_positives",),  # Test positives key.
        "threshold": ("estimators", estimator, "threshold"),  # Frozen threshold key.
        "threshold_rule": ("estimators", estimator, "threshold_rule"),  # Threshold-rule key.
    }  # Finish the test key map.
    # Return the complete spec entry.
    return {  # One estimator entry.
        "dataset": dataset,  # Dataset label for reporting.
        "configuration": configuration,  # Configuration label for reporting.
        "estimator": estimator,  # Estimator label for reporting.
        "validation": {"path": results_path, "keys": validation_keys},  # Validation side.
        "test": {"path": results_path, "keys": test_keys},  # Test side.
    }  # Finish the spec entry.


# Build one spec entry for a Model A/B isolation-forest if_final_results.json record.
def _if_spec(dataset, configuration, results_path):  # Return one isolation-forest spec.
    # Freeze the estimator label used in reporting.
    estimator = "isolation_forest"  # The isolation-forest record name.
    # Build the validation-side key map for the top-level IF payload.
    validation_keys = {  # Every section 3 validation field.
        "tp": ("validation_metrics", "tp"),  # Validation TP key.
        "fp": ("validation_metrics", "fp"),  # Validation FP key.
        "rows": ("validation_metrics", "rows"),  # Validation rows key.
        "positives": ("validation_metrics", "positives"),  # Validation positives key.
        "threshold": ("threshold",),  # Validation threshold key.
        "threshold_rule": ("threshold_rule",),  # Validation threshold-rule key.
    }  # Finish the validation key map.
    # Build the test-side key map for the top-level IF payload.
    test_keys = {  # Every section 3 test field.
        "tp": ("test_metrics", "tp"),  # Test TP key.
        "fp": ("test_metrics", "fp"),  # Test FP key.
        "rows": ("test_metrics", "rows"),  # Test rows key.
        "positives": ("test_positives",),  # Test positives key.
        "threshold": ("threshold",),  # Frozen threshold key.
        "threshold_rule": ("threshold_rule",),  # Threshold-rule key.
    }  # Finish the test key map.
    # Return the complete spec entry.
    return {  # One estimator entry.
        "dataset": dataset,  # Dataset label for reporting.
        "configuration": configuration,  # Configuration label for reporting.
        "estimator": estimator,  # Estimator label for reporting.
        "validation": {"path": results_path, "keys": validation_keys},  # Validation side.
        "test": {"path": results_path, "keys": test_keys},  # Test side.
    }  # Finish the spec entry.


# Build one spec entry for an IEEE-CIS configuration and estimator.
def _ieee_spec(configuration, estimator):  # Return one IEEE-CIS spec.
    # Build the validation-side key map under the combined dev_results.json record.
    validation_keys = {  # Every section 3 validation field.
        "tp": ("configs", configuration, "frozen", estimator, "validation_metrics", "tp"),  # Validation TP key.
        "fp": ("configs", configuration, "frozen", estimator, "validation_metrics", "fp"),  # Validation FP key.
        "rows": ("configs", configuration, "frozen", estimator, "validation_metrics", "rows"),  # Validation rows key.
        "positives": ("configs", configuration, "frozen", estimator, "validation_metrics", "positives"),  # Validation positives key.
        "threshold": ("configs", configuration, "frozen", estimator, "threshold"),  # Validation threshold key.
        "threshold_rule": ("configs", configuration, "frozen", estimator, "threshold_rule"),  # Validation threshold-rule key.
    }  # Finish the validation key map.
    # Build the test-side key map under the per-configuration final_metrics.json record.
    test_keys = {  # Every section 3 test field.
        "tp": ("metrics", estimator, "metrics", "tp"),  # Test TP key.
        "fp": ("metrics", estimator, "metrics", "fp"),  # Test FP key.
        "rows": ("metrics", estimator, "metrics", "rows"),  # Test rows key.
        "positives": ("test_positives",),  # Test positives key.
        "threshold": ("metrics", estimator, "threshold"),  # Frozen threshold key.
        "threshold_rule": ("metrics", estimator, "threshold_rule"),  # Threshold-rule key.
    }  # Finish the test key map.
    # Return the complete spec entry with the two recorded paths.
    return {  # One estimator entry.
        "dataset": "IEEE-CIS",  # Dataset label for reporting.
        "configuration": configuration,  # Configuration label for reporting.
        "estimator": estimator,  # Estimator label for reporting.
        "validation": {  # Validation side.
            "path": "models/ieee_cis/dev_results.json",  # Combined development record.
            "keys": validation_keys,  # Validation key map.
        },  # Finish the validation side.
        "test": {  # Test side.
            "path": f"models/ieee_cis/{configuration}/final_metrics.json",  # Per-configuration final record.
            "keys": test_keys,  # Test key map.
        },  # Finish the test side.
    }  # Finish the spec entry.


# Map every frozen estimator to its recorded JSON path and keys.
DRIFT_SPEC = {  # 15 estimator entries in report order.
    "model_a_logistic": _supervised_spec("Model A", "model_a", "models/model_a/final_results.json", "logistic"),  # Model A logistic.
    "model_a_xgboost": _supervised_spec("Model A", "model_a", "models/model_a/final_results.json", "xgboost"),  # Model A XGBoost.
    "model_a_isolation_forest": _if_spec("Model A", "model_a", "models/model_a/if_final_results.json"),  # Model A isolation forest.
    "model_b_logistic": _supervised_spec("Model B", "model_b", "models/model_b/final_results.json", "logistic"),  # Model B logistic.
    "model_b_xgboost": _supervised_spec("Model B", "model_b", "models/model_b/final_results.json", "xgboost"),  # Model B XGBoost.
    "model_b_isolation_forest": _if_spec("Model B", "model_b", "models/model_b/if_final_results.json"),  # Model B isolation forest.
    "ieee_primary_logistic": _ieee_spec("primary", "logistic"),  # IEEE-CIS primary logistic.
    "ieee_primary_xgboost": _ieee_spec("primary", "xgboost"),  # IEEE-CIS primary XGBoost.
    "ieee_primary_isolation_forest": _ieee_spec("primary", "isolation_forest"),  # IEEE-CIS primary isolation forest.
    "ieee_sensitivity_c_logistic": _ieee_spec("sensitivity_c", "logistic"),  # IEEE-CIS sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost": _ieee_spec("sensitivity_c", "xgboost"),  # IEEE-CIS sensitivity_c XGBoost.
    "ieee_sensitivity_c_isolation_forest": _ieee_spec("sensitivity_c", "isolation_forest"),  # IEEE-CIS sensitivity_c isolation forest.
    "ieee_secondary_vendor_logistic": _ieee_spec("secondary_vendor", "logistic"),  # IEEE-CIS secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost": _ieee_spec("secondary_vendor", "xgboost"),  # IEEE-CIS secondary_vendor XGBoost.
    "ieee_secondary_vendor_isolation_forest": _ieee_spec("secondary_vendor", "isolation_forest"),  # IEEE-CIS secondary_vendor isolation forest.
}  # Finish the drift spec table.


# Resolve one relative input path under the caller's repo root.
def _resolve_relative(repo_root, rel_path):  # Return a safe relative path under repo_root.
    # Normalise separators so the guard is host-independent.
    text = str(rel_path).replace("\\", "/")  # Convert Windows separators to POSIX form.
    # Reject absolute POSIX, UNC, and Windows drive paths.
    if text.startswith("/") or (len(text) >= 2 and text[1] == ":"):  # Absolute-path check.
        raise ValueError(f"drift input path must be relative: {rel_path}")  # Reject absolute paths.
    # Split into components while dropping empty separators.
    parts = [part for part in text.split("/") if part]  # Component list without empty pieces.
    # Reject any parent traversal segment.
    if any(part == ".." for part in parts):  # Traversal check.
        raise ValueError(f"drift input path must not traverse: {rel_path}")  # Reject traversal.
    # Reject an empty path that names no file.
    if not parts:  # Empty-path check.
        raise ValueError(f"drift input path is empty: {rel_path}")  # Reject non-file paths.
    # Join the relative components under the caller's repo root.
    return Path(repo_root).joinpath(*parts)  # Keep every read under repo_root.


# Decode one recorded JSON file as UTF-8 text.
def _load_json(path):  # Return the decoded JSON object.
    # Read the file as UTF-8 text.
    text = Path(path).read_text(encoding="utf-8")  # Recorded JSON is stored as text.
    # Decode with the standard library, which accepts recorded NaN tokens.
    return json.loads(text)  # Return the parsed object.


# Read one nested value from a decoded JSON object.
def _get_path(payload, keys):  # Return the leaf value or None when absent.
    # Start at the root object.
    node = payload  # Current object while walking the path.
    # Walk every recorded key.
    for key in keys:  # Cover each level of the declared path.
        # A missing key or a non-mapping parent cannot provide a value.
        if not isinstance(node, dict) or key not in node:  # Missing-key check.
            return None  # Missing fields stay None as required.
        # Descend into the next level.
        node = node[key]  # Move to the child value.
    # Return the leaf value, including None when the JSON stored null.
    return node  # Caller receives None for missing and null fields.


# Load every estimator record from the declared relative JSON paths.
def load_drift_records(repo_root, spec_table):  # Return per-estimator drift records.
    # Cache decoded JSON by resolved path so shared files are read once.
    cache = {}  # Resolved path to decoded JSON object.
    # Prepare the per-estimator records in spec order.
    records = {}  # Estimator id to drift record.
    # Walk every estimator entry.
    for estimator_id, spec in spec_table.items():  # Cover the full frozen scope.
        # Start the record with the spec metadata.
        record = {  # One estimator record.
            "estimator_id": estimator_id,  # Stable report id.
            "dataset": spec.get("dataset"),  # Dataset label when supplied.
            "configuration": spec.get("configuration"),  # Configuration label when supplied.
            "estimator": spec.get("estimator"),  # Estimator label when supplied.
        }  # Finish the metadata block.
        # Load both windows from their declared relative paths.
        for window, prefix in (("validation", "val"), ("test", "test")):  # Validation and test sides.
            # Read the window specification.
            side = spec[window]  # The path and keys for this window.
            # Resolve the relative path under the caller's repo root.
            path = _resolve_relative(repo_root, side["path"])  # Reject absolute or traversing paths.
            # Decode the file once and reuse it for every estimator that shares it.
            if path not in cache:  # Cache-miss check.
                cache[path] = _load_json(path)  # Read the recorded JSON.
            # Read every declared key from the decoded JSON.
            for field, keys in side["keys"].items():  # Cover every section 3 field.
                record[f"{prefix}_{field}"] = _get_path(cache[path], keys)  # Missing or null stays None.
        # Expose the validation threshold and rule under the short names used by run_audit2.
        record["threshold"] = record.get("val_threshold")  # The frozen validation threshold.
        record["threshold_rule"] = record.get("val_threshold_rule")  # The recorded threshold-rule text.
        # Store the completed record.
        records[estimator_id] = record  # Preserve spec order.
    # Return the records in spec order.
    return records  # Caller passes these to run_audit2.


# Compute a finite descriptive ratio or None when it is undefined.
def _ratio(numerator, denominator):  # Return a finite ratio or None.
    # A missing operand cannot produce a ratio.
    if numerator is None or denominator is None:  # Missing-operand check.
        return None  # Report an undefined ratio as None.
    # A zero denominator cannot produce a ratio.
    if denominator == 0:  # Zero-denominator check.
        return None  # Report an undefined ratio as None.
    # Compute the ratio with float operands.
    value = float(numerator) / float(denominator)  # Section 11.3 prevalence ratio arithmetic.
    # Treat non-finite arithmetic as undefined.
    return value if math.isfinite(value) else None  # Keep only finite descriptive values.


# Apply the section 3 drift rules and section 11.3 descriptive prevalence reporting.
def run_audit2(records):  # Return 15 per-estimator rows plus one overall status.
    # Prepare the per-estimator rows in input order.
    rows = {}  # Estimator id to result row.
    # Collect statuses for the section 1 overall aggregation.
    statuses = []  # One status per estimator.
    # Walk every estimator record.
    for estimator_id, record in records.items():  # Cover the full frozen scope.
        # Identify any missing required drift or reporting field.
        missing = [field for field in _REQUIRED_FIELDS if record.get(field) is None]  # Missing-field check.
        # A missing required operand makes this estimator INCONCLUSIVE with a reason.
        if missing:  # Missing-operand branch.
            status = "INCONCLUSIVE"  # Missing operands cannot establish PASS or FAIL.
            reason = "missing required field(s): " + ", ".join(missing)  # Name every missing field.
            drift = {"precision_difference": None, "alert_rate_ratio": None, "status": status}  # Report undefined criteria.
        # Complete counts go through the frozen section 3 inequality helper.
        else:  # Complete-count branch.
            drift = drift_status(  # Reuse the A2a section 3 rule.
                record["val_tp"],  # Validation true positives.
                record["val_fp"],  # Validation false positives.
                record["val_rows"],  # Validation rows.
                record["test_tp"],  # Test true positives.
                record["test_fp"],  # Test false positives.
                record["test_rows"],  # Test rows.
            )  # Finish the drift_status call.
            status = drift["status"]  # Read the section 3 status.
            reason = None  # PASS and FAIL need no missing-field reason.
            # Explain an undefined criterion when no evaluable check failed.
            if status == "INCONCLUSIVE":  # Undefined-operand branch.
                reasons = []  # Collect every undefined criterion.
                if drift["precision_difference"] is None or not math.isfinite(drift["precision_difference"]):  # Precision check.
                    reasons.append("precision difference undefined")  # Name the undefined precision criterion.
                if drift["alert_rate_ratio"] is None or not math.isfinite(drift["alert_rate_ratio"]):  # Ratio check.
                    reasons.append("alert-rate ratio undefined")  # Name the undefined ratio criterion.
                reason = "; ".join(reasons) if reasons else "undefined drift operand"  # Keep a non-empty reason.
        # Compute the descriptive section 11.3 prevalence values.
        val_prevalence = _ratio(record.get("val_positives"), record.get("val_rows"))  # Validation fraud rate.
        test_prevalence = _ratio(record.get("test_positives"), record.get("test_rows"))  # Test fraud rate.
        prevalence_ratio = _ratio(test_prevalence, val_prevalence)  # Test-to-validation prevalence ratio.
        # Build the required row with every raw value and the status.
        rows[estimator_id] = {  # One report row.
            "estimator_id": estimator_id,  # Stable report id.
            "dataset": record.get("dataset"),  # Dataset label.
            "configuration": record.get("configuration"),  # Configuration label.
            "estimator": record.get("estimator"),  # Estimator label.
            "val_tp": record.get("val_tp"),  # Validation TP.
            "val_fp": record.get("val_fp"),  # Validation FP.
            "val_rows": record.get("val_rows"),  # Validation rows.
            "val_positives": record.get("val_positives"),  # Validation positives.
            "test_tp": record.get("test_tp"),  # Test TP.
            "test_fp": record.get("test_fp"),  # Test FP.
            "test_rows": record.get("test_rows"),  # Test rows.
            "test_positives": record.get("test_positives"),  # Test positives.
            "threshold": record.get("threshold"),  # Frozen validation threshold.
            "threshold_rule": record.get("threshold_rule"),  # Threshold-rule text.
            "validation_prevalence": val_prevalence,  # Section 11.3 validation rate.
            "test_prevalence": test_prevalence,  # Section 11.3 test rate.
            "prevalence_ratio": prevalence_ratio,  # Section 11.3 rate ratio.
            "precision_difference": drift["precision_difference"],  # Section 3 precision criterion.
            "alert_rate_ratio": drift["alert_rate_ratio"],  # Section 3 ratio criterion.
            "status": status,  # Section 1 status.
            "reason": reason,  # Missing or undefined reason when applicable.
        }  # Finish the report row.
        # Keep the status for overall aggregation.
        statuses.append(status)  # Preserve report order.
    # Return all rows plus the section 1 overall status.
    return {"estimators": rows, "overall": aggregate_status(statuses)}  # Overall is FAIL if any row fails.


# Sanitize one aggregate value and reject row-level containers.
def _sanitize(value, path="$"):  # Return a JSON-safe value or raise.
    # Reject any numpy array because aggregate output must not contain row arrays.
    if isinstance(value, np.ndarray):  # ndarray check.
        raise ValueError(f"ndarray is not permitted in aggregate output at {path}")  # Refuse row arrays.
    # Reject lists and tuples longer than the aggregate limit.
    if isinstance(value, (list, tuple)):  # Sequence check.
        # Enforce the aggregate-only length limit.
        if len(value) > _MAX_AGGREGATE_LIST:  # Length check.
            raise ValueError(f"list longer than {_MAX_AGGREGATE_LIST} is not permitted at {path}")  # Refuse long lists.
        # Sanitize every sequence element.
        return [_sanitize(item, f"{path}[{index}]") for index, item in enumerate(value)]  # Return a JSON list.
    # Recurse into dictionaries.
    if isinstance(value, dict):  # Mapping check.
        # Sanitize every key and value.
        return {str(key): _sanitize(item, f"{path}.{key}") for key, item in value.items()}  # Return a JSON object.
    # Convert numpy scalars to their Python equivalents.
    if isinstance(value, np.generic):  # Numpy scalar check.
        return _sanitize(value.item(), path)  # Recurse on the Python value.
    # Convert non-finite floats to null.
    if isinstance(value, float):  # Float check.
        return value if math.isfinite(value) else None  # NaN and infinity become null.
    # Allow the remaining JSON scalar types.
    if value is None or isinstance(value, (str, int, bool)):  # JSON scalar check.
        return value  # Return the scalar unchanged.
    # Reject any other object because it is not aggregate JSON.
    raise TypeError(f"unsupported aggregate value at {path}: {type(value).__name__}")  # Refuse unsupported objects.


# Write the aggregate raw JSON to the single permitted section 7 path.
def write_raw_json(rel_path, obj, repo_root):  # Return the written path.
    # Refuse any path outside the two section 7 outputs.
    assert_output_allowed(rel_path)  # Use the frozen A2b output guard.
    # Sanitize first so a rejected object cannot leave a partial file.
    sanitized = _sanitize(obj)  # Convert non-finite values and reject row containers.
    # Resolve the allowed relative output under the caller's repo root.
    target = Path(repo_root) / str(rel_path).replace("\\", "/")  # Keep the output relative to repo_root.
    # Create the parent directory for the allowed docs path.
    target.parent.mkdir(parents=True, exist_ok=True)  # Ensure the docs directory exists.
    # Encode with allow_nan=False so no NaN or Infinity token can be written.
    text = json.dumps(sanitized, indent=2, allow_nan=False)  # Serialize the sanitized aggregate.
    # Write UTF-8 text with a trailing newline.
    target.write_text(text + "\n", encoding="utf-8")  # Write the aggregate file.
    # Return the written path for caller reporting.
    return target  # Caller can report the output location.
