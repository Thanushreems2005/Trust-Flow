# Purpose: Implement the A3c-3a trust-audit runner with provider wiring, resume support, isolated checks, aggregate JSON writes, toy dry run, whitelisted preflight metadata, guarded single-run CLI checks, per-estimator Audit 1a persistence, A6 v2 multi-seed/diagnostic reporting, A7b guarded one-shot null run, and status-free progress lines.
# Inputs: A caller-supplied provider (feature lists, estimator paths, hash paths, Model A/B and IEEE splits, estimator builder, recorded constants), a repo_root, and the section 7 raw JSON relative path, A6 v2 raw path, or A7b null raw path; the real provider is used only by --preflight or guarded --run/--null, never by toy tests here.
# Outputs: Per-check aggregate results in a permitted docs raw JSON path, per-audit statuses via aggregate_status, ISO run_log entries, hash-guard results, a printed dry-run summary, one whitelisted preflight JSON line, or the A7b null raw aggregate; preflight writes no file.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_runner tests.test_trust_audit_provider -v
# Used by: A3c-2 red/green verification and the later single real audit run; this module never pushes or stages README.md.
#
# Provider interface (plain duck-typed class; no base class required):
#   feature_lists() -> {estimator_id: [feature_name, ...]} for Audit 1b.
#   estimator_paths() -> {estimator_id: path relative to repo_root or absolute toy path} for Audit 1b.
#   hash_paths() -> {label: path relative to repo_root or absolute toy path} for pre/post SHA-256 hashing.
#   model_a_split() -> (X_train, y_train, X_val, y_val, val_event_sequence, window_labels) with no test rows.
#   model_b_train() -> (X, y, window_labels, history_excluded) with no test rows.
#   model_b_accounts() -> train-row account ids aligned with model_b_train rows for the diagnostic.
#   ieee_split(config) -> (X_train, y_train, X_val, y_val, val_event_sequence, window_labels) with no test rows.
#   build_estimator(model, config, estimator) -> callable(y_fit) returning a fresh diagnostic estimator.
#   drift_spec_table() -> recorded-JSON path/key specification passed to load_drift_records.
#   existing_tests() -> (commands, expected_counts) for Audit 1c subprocess checks.
#   reference_npz() -> the single section 5 allowlisted validation-only reference .npz relative path.
#   recorded_counts() -> {split_key: {"rows": int, "positives": int}} for section 12.1b count checks.
#   recorded_history_excluded() -> recorded integer Model B excluded-history count.
#   recorded_fraud_rates() -> recorded aggregate fraud-rate constants for the raw JSON record.
#   recorded_references() -> recorded aggregate reference constants (for example model_a_pr_auc).
# All provider split/window labels are checked by the existing helpers; any "test" label raises before fitting.

# Use argparse for the small dry-run/run CLI.
import argparse  # Standard-library command-line parser.
# Use json to load an existing aggregate raw JSON for resume.
import json  # Standard-library JSON decoder.
# Use sys to build the toy existing-test command in the dry-run provider.
import sys  # Standard-library interpreter path lookup.
# Use subprocess for the guarded git cleanliness and HEAD checks before a real run.
import subprocess  # Standard-library git command runner.
# Use time to report non-negative preflight elapsed seconds.
import time  # Standard-library monotonic timer.
# Use tempfile to build the dry-run toy repository root under a disposable directory.
import tempfile  # Standard-library temporary directory helper.
# Use datetime and timezone for ISO run-log start and end timestamps.
from datetime import datetime, timezone  # Standard-library ISO timestamp helpers.
# Use Path for relative provider and output paths under repo_root.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy for count checks and toy dry-run arrays.
import numpy as np  # Standard repository numeric dependency.
# Use pandas for the toy dry-run split frame.
import pandas as pd  # Standard repository dataframe dependency.
# Use joblib to save one toy dry-run estimator for Audit 1b.
import joblib  # Repository estimator serialization dependency.
# Use LogisticRegression to create the toy dry-run fitted estimator.
from sklearn.linear_model import LogisticRegression  # Small toy fitted estimator.
# Use XGBClassifier for the toy dry-run diagnostic fits.
from xgboost import XGBClassifier  # Repository gradient-boosting dependency.
# Import status aggregation and the A6 v2 positives-per-account diagnostic from the frozen core.
from src.audits.trust_audit_core import aggregate_status, positives_per_account  # Section 1 status aggregation and v2 diagnostic.
# Import Audit 2 recorded drift loading/classification and the single aggregate writer.
from src.audits.trust_audit_drift import load_drift_records, run_audit2, write_raw_json  # Audit 2 and section 7 writer.
# Import frozen path/output/hash/no-test guards from A2b.
from src.audits.trust_audit_guards import assert_no_test_rows, assert_npz_allowed, assert_output_allowed, hash_guard, sha256_file  # Output, no-test, npz, and hash guards.
# Import the A3c-2 real provider for CLI preflight and guarded single-run modes.
from src.audits.trust_audit_provider import RealProvider  # Frozen-input provider implementation.
# Import Audit 1b, 1c split/test, and recorded K3 helpers from A3b-2.
from src.audits.trust_audit_leak import check_split_contract, recorded_k3_evidence, run_audit_1b, run_existing_tests  # Audit 1 helpers.
# Import Audit 3 helpers from A3b-4.
from src.audits.trust_audit_shortcut import audit3_model_a, audit3_model_b_exploratory, check_reference_alignment, reference_from_npz  # Audit 3 helpers.
# Import Audit 1a shuffle helpers, the A6 v2 multi-seed helper, and the section 12.4 isolation wrapper.
from src.audits.trust_audit_shuffle import multiseed_oof_check, run_isolated, shuffle_fit_check  # Holdout, multi-seed OOF, and isolation.
# Import the A7b Model B OOF null-scorer helper for the guarded one-shot null run.
from src.audits.trust_audit_nullscorer import null_oof_distribution  # A7b null-scorer helper.
# Import the frozen time-ordered fold helper to align the Model B account diagnostic with scored rows.
from src.models.model_utils import time_ordered_folds  # Frozen TimeSeriesSplit fold protocol.

# Freeze the single allowed reference npz relative path for the dry-run toy provider.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Section 5 allowed reference path.
# Freeze the repository root used by the CLI preflight and guarded single-run modes.
REPO_ROOT = Path(__file__).resolve().parents[2]  # Repository root containing src/.
# Freeze the single permitted v1 raw JSON relative path for the preflight existence flag and default HEAD record.
_RAW_JSON_REL = "docs/trust-audit-raw.json"  # Section 7 aggregate raw output path.
# Freeze the A6 v2 declared raw JSON relative path selected by the CLI --v2 flag.
_V2_RAW_JSON_REL = "docs/trust-audit-v2-raw.json"  # A6 v2 aggregate raw output path.
# Freeze the A7b declared raw JSON relative path selected by the CLI --null flag.
_NULL_RAW_JSON_REL = "docs/trust-audit-null-raw.json"  # A7b null-scorer aggregate raw output path.
# Freeze the top-level preflight output whitelist.
_PREFLIGHT_TOP_KEYS = frozenset({  # Allowed top-level preflight report keys.
    "json_key_present",  # JSON required-key presence booleans.
    "json_exists",  # JSON file existence booleans.
    "loader_counts",  # Loader row/positive counts and equality flags.
    "feature_counts",  # Frozen feature-count equality booleans.
    "npz",  # Allowed reference archive metadata without metrics.
    "estimator_files_exist",  # Estimator file existence booleans.
    "X_nbytes",  # Sum of loaded feature-matrix bytes.
    "seconds",  # Preflight elapsed seconds.
    "raw_json_exists",  # Whether the aggregate raw JSON already exists.
})  # Finish preflight top-level whitelist.
# Freeze the forbidden key names that must never appear in preflight output at any depth.
_PREFLIGHT_FORBIDDEN_KEYS = frozenset({"pr_auc", "roc_auc", "status", "score"})  # Forbidden metric/status key names.
# Freeze the exact allowed nested keys for each loader-count entry.
_PREFLIGHT_LOADER_KEYS = frozenset({"rows", "positives", "equals_recorded"})  # Allowed loader-count entry keys.
# Freeze the exact allowed nested keys for the reference npz metadata block.
_PREFLIGHT_NPZ_KEYS = frozenset({"exists", "arrays_present", "rows", "positives", "steps_within_501_620", "alignment"})  # Allowed npz metadata keys.
# Freeze the required reference npz array names for read-only metadata checks.
_NPZ_REQUIRED_ARRAYS = ("event_sequence", "step", "label", "score")  # Section 4 reference arrays.
# Freeze the Model A validation step bounds for the npz step check.
_NPZ_FIRST_STEP = 501  # Inclusive validation step start.
# Freeze the Model A validation last step for the npz step check.
_NPZ_LAST_STEP = 620  # Inclusive validation step end.
# Freeze the expected feature counts for the five dataset/configuration scopes.
_PREFLIGHT_FEATURE_EXPECTATIONS = {  # Feature-count scope to expected count.
    "model_a": 27,  # Model A frozen feature count.
    "model_b": 35,  # Model B frozen feature count.
    "ieee_primary": 66,  # IEEE primary frozen feature count.
    "ieee_sensitivity_c": 66,  # IEEE sensitivity_c frozen feature count.
    "ieee_secondary_vendor": 441,  # IEEE secondary_vendor frozen feature count.
}  # Finish feature count expectations.
# Freeze the checked runner key order for full-run logs and resume behavior.
_CHECK_KEYS = (  # Required aggregate raw JSON check keys in execution order.
    "hash_before",  # Pre-run frozen-input SHA-256 hashes.
    "audit2",  # Audit 2 recorded drift check.
    "audit_1b",  # Audit 1b forbidden-name check.
    "audit_1c",  # Audit 1c split/order/existing-test check.
    "audit_1a",  # Audit 1a seed-2026 label-shuffle check.
    "audit3_model_a",  # Required Audit 3 Model A shortcut check.
    "audit3_model_b_exploratory",  # Exploratory Audit 3 Model B mirror.
    "hash_after",  # Post-run frozen-input SHA-256 hashes.
    "hash_guard",  # Before/after preservation status.
)  # Finish the ordered check-key tuple.
# Freeze the Audit 1a supervised estimator order with IEEE secondary_vendor last.
_AUDIT1A_ORDER = (  # Ten supervised estimators in required report order.
    "model_a_logistic",  # Model A logistic.
    "model_a_xgboost",  # Model A XGBoost.
    "model_b_logistic",  # Model B logistic.
    "model_b_xgboost",  # Model B XGBoost.
    "ieee_primary_logistic",  # IEEE-CIS primary logistic.
    "ieee_primary_xgboost",  # IEEE-CIS primary XGBoost.
    "ieee_sensitivity_c_logistic",  # IEEE-CIS sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost",  # IEEE-CIS sensitivity_c XGBoost.
    "ieee_secondary_vendor_logistic",  # IEEE-CIS secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost",  # IEEE-CIS secondary_vendor XGBoost last.
)  # Finish Audit 1a order.
# Freeze the three IEEE configuration names for parsing estimator ids.
_IEEE_CONFIGS = ("primary", "sensitivity_c", "secondary_vendor")  # Frozen IEEE configurations.
# Freeze the three status strings in one place.
_PASS = "PASS"  # All required checks passed.
# Freeze the FAIL status spelling.
_FAIL = "FAIL"  # At least one required check failed.
# Freeze the INCONCLUSIVE status spelling.
_INCONCLUSIVE = "INCONCLUSIVE"  # Missing/undefined/isolated execution failure.


# Resolve a provider-supplied path under repo_root unless it is already absolute.
def _resolve_provider_path(repo_root, value):  # Return a resolved Path for a provider path.
    # Convert the supplied value to a Path.
    path = Path(str(value))  # Provider path or relative path.
    # Keep absolute paths unchanged for toy temporary files.
    if path.is_absolute():  # Absolute-path branch.
        # Return the absolute path as supplied by the provider.
        return path  # Absolute toy or caller path.
    # Normalize Windows separators before joining under repo_root.
    relative = str(value).replace("\\", "/")  # POSIX-style relative path.
    # Join the relative path under repo_root.
    return Path(repo_root) / relative  # Relative path under caller root.


# Return the current UTC time as an ISO string for run_log entries.
def _iso_now():  # Return one ISO-8601 UTC timestamp.
    # Use timezone-aware UTC to avoid host local-time ambiguity.
    return datetime.now(timezone.utc).isoformat()  # ISO timestamp string.


# Print one progress line containing only an ISO timestamp and the check or estimator key.
def _print_progress(key):  # Write one status-free progress line to stdout.
    # Print the ISO timestamp and key only, flushing immediately for live progress.
    print(f"{_iso_now()} {key}", flush=True)  # One progress line with no status or metric words.


# Return a standard INCONCLUSIVE result dict for a check.
def _inconclusive_result(reason):  # Return the minimal isolated-inconclusive shape.
    # Include status and explicit reason.
    return {"status": _INCONCLUSIVE, "reason": reason}  # Inconclusive result dict.


# Normalize a run_isolated failure dict by adding an explicit reason when absent.
def _normalise_result(result):  # Return a dict with status and reason where applicable.
    # Wrap non-dict check results as INCONCLUSIVE.
    if not isinstance(result, dict):  # Non-dict guard.
        # Report the unexpected return type.
        return _inconclusive_result(f"check returned {type(result).__name__}, not a dict")  # Non-dict result.
    # Copy the result so caller objects are not mutated.
    normalised = dict(result)  # Shallow copy for reporting fields.
    # Add a reason for run_isolated exception dictionaries.
    if normalised.get("status") == _INCONCLUSIVE and "error_class" in normalised and not normalised.get("reason"):  # Isolated error branch.
        # Build a clear exception-class and message reason.
        normalised["reason"] = f"{normalised.get('error_class')}: {normalised.get('error', '')}"  # Section 12.4 reason.
    # Return the normalized dict.
    return normalised  # Normalized check result.


# Extract the status of one stored check result.
def _result_status(result):  # Return PASS, FAIL, or INCONCLUSIVE.
    # Only mappings can carry a status in this runner.
    if not isinstance(result, dict):  # Non-dict guard.
        # Missing result cannot establish PASS.
        return _INCONCLUSIVE  # Safe fallback status.
    # Prefer status and fall back to the overall alias.
    value = result.get("status", result.get("overall"))  # Stored status or overall alias.
    # Accept only the three frozen status strings.
    if value in (_PASS, _FAIL, _INCONCLUSIVE):  # Known-status check.
        # Return the recognized status.
        return value  # Frozen status string.
    # Unknown or missing status is INCONCLUSIVE.
    return _INCONCLUSIVE  # Cannot establish PASS.


# Compare a split label vector's rows and positives to the provider's recorded counts.
def _count_mismatch_reason(recorded_counts, key, labels):  # Return None or a section 12.1b reason.
    # Convert labels for row and positive counting.
    try:  # Count-conversion boundary.
        # Read labels as a flat integer array.
        values = np.asarray(labels, dtype=int)  # Split labels.
    # Treat malformed labels as a count-check failure.
    except (TypeError, ValueError) as exc:  # Bad label input.
        # Report the conversion failure.
        return f"cannot count {key}: {type(exc).__name__}: {exc}"  # Count conversion reason.
    # Count rows in the supplied split.
    rows = int(values.size)  # Observed row count.
    # Count positives in the supplied split.
    positives = int(values.sum())  # Observed positive count.
    # Read the recorded entry for this split key.
    recorded = recorded_counts.get(key) if isinstance(recorded_counts, dict) else None  # Recorded count entry.
    # Missing recorded counts cannot establish a match.
    if not isinstance(recorded, dict) or "rows" not in recorded or "positives" not in recorded:  # Missing entry branch.
        # Name the split key without fabricating counts.
        return f"missing recorded counts for {key}"  # Missing-count reason.
    # Compare recorded and observed rows without catching malformed recorded values silently.
    try:  # Recorded-value conversion boundary.
        # Read the recorded row count.
        expected_rows = int(recorded["rows"])  # Recorded rows.
        # Read the recorded positive count.
        expected_positives = int(recorded["positives"])  # Recorded positives.
    # Treat malformed recorded counts as a mismatch.
    except (TypeError, ValueError) as exc:  # Bad recorded counts.
        # Report the malformed recorded entry.
        return f"malformed recorded counts for {key}: {type(exc).__name__}: {exc}"  # Malformed-record reason.
    # Require exact row equality.
    if rows != expected_rows:  # Row mismatch branch.
        # Cite expected and observed rows exactly.
        return f"row count mismatch for {key}: expected {expected_rows}, got {rows}"  # Row mismatch reason.
    # Require exact positive equality.
    if positives != expected_positives:  # Positive mismatch branch.
        # Cite expected and observed positives exactly.
        return f"positive count mismatch for {key}: expected {expected_positives}, got {positives}"  # Positive mismatch reason.
    # Both counts matched.
    return None  # Count check passed.


# Compare Model B history_excluded to the provider's recorded value.
def _history_mismatch_reason(recorded_value, actual_value):  # Return None or an explicit reason.
    # Convert both values to integers for exact comparison.
    try:  # Integer-conversion boundary.
        # Read the recorded excluded-history count.
        expected = int(recorded_value)  # Recorded history_excluded.
        # Read the actual excluded-history count.
        actual = int(actual_value)  # Reported history_excluded.
    # Treat malformed values as an inconclusive mismatch.
    except (TypeError, ValueError) as exc:  # Bad history value.
        # Report the malformed history value.
        return f"history_excluded is not an integer: {type(exc).__name__}: {exc}"  # Malformed history reason.
    # Require exact equality with the recorded value.
    if expected != actual:  # History mismatch branch.
        # Cite expected and reported history_excluded values exactly.
        return f"history_excluded mismatch: expected {expected}, got {actual}"  # History mismatch reason.
    # Counts matched.
    return None  # History check passed.


# Return a concise INCONCLUSIVE row for a failed count check before any fit.
def _inconclusive_row(reason, labels):  # Return a row-shaped INCONCLUSIVE result.
    # Count labels safely for reporting shape.
    try:  # Count boundary.
        # Read labels as an integer array.
        values = np.asarray(labels, dtype=int)  # Row labels.
        # Count rows.
        rows = int(values.size)  # Observed rows.
        # Count positives.
        positives = int(values.sum())  # Observed positives.
    # Leave counts None when labels are malformed.
    except (TypeError, ValueError):  # Malformed labels branch.
        # No usable counts are reported.
        rows = None  # Unknown rows.
        # No usable positives are reported.
        positives = None  # Unknown positives.
    # Return status, reason, and observed counts only.
    return {"status": _INCONCLUSIVE, "reason": reason, "rows": rows, "positives": positives}  # Inconclusive row.


# Parse one supervised estimator id into model, configuration, and estimator tokens.
def _parse_estimator_id(estimator_id):  # Return (model, config, estimator) or None.
    # Model A estimator ids start with model_a_.
    if estimator_id.startswith("model_a_"):  # Model A branch.
        # Return model token, no configuration, and estimator suffix.
        return "model_a", None, estimator_id[len("model_a_"):]  # Model A parse result.
    # Model B estimator ids start with model_b_.
    if estimator_id.startswith("model_b_"):  # Model B branch.
        # Return model token, no configuration, and estimator suffix.
        return "model_b", None, estimator_id[len("model_b_"):]  # Model B parse result.
    # IEEE estimator ids start with ieee_.
    if estimator_id.startswith("ieee_"):  # IEEE branch.
        # Remove the ieee_ prefix.
        rest = estimator_id[len("ieee_"):]  # Remaining configuration and estimator text.
        # Walk the frozen configurations in a fixed order.
        for config in _IEEE_CONFIGS:  # Find the configuration prefix.
            # Check for config followed by an underscore.
            prefix = config + "_"  # Configuration prefix.
            # Return the parsed tokens when the prefix matches.
            if rest.startswith(prefix):  # Prefix-match branch.
                # Return IEEE model token, configuration, and estimator suffix.
                return "ieee", config, rest[len(prefix):]  # IEEE parse result.
    # Unknown ids are not part of the 1a scope.
    return None  # Unrecognized or non-supervised id.


# Flatten train/validation window labels into one iterable for assert_no_test_rows.
def _flatten_window_labels(windows):  # Return a flat list of window label strings.
    # Expand mapping values when the provider supplies train/validation lists.
    if isinstance(windows, dict):  # Mapping branch.
        # Prepare a flat list.
        labels = []  # Accumulated labels.
        # Walk every mapping value in insertion order.
        for value in windows.values():  # Cover train and validation windows.
            # Add every label from this window.
            labels.extend(list(value))  # Extend flat labels.
        # Return flattened labels.
        return labels  # Flat label list.
    # Otherwise materialize the supplied iterable.
    return list(windows)  # Flat label list.


# Compute SHA-256 hashes for every provider hash path.
def _check_hashes(provider, repo_root):  # Return label-to-SHA-256 mapping.
    # Read the provider hash path mapping.
    paths = provider.hash_paths()  # Label to path mapping.
    # Require a mapping so hashes can be keyed.
    if not isinstance(paths, dict):  # Mapping guard.
        # Report invalid hash_paths output.
        raise TypeError("hash_paths() must return a dict")  # Invalid provider output.
    # Prepare the hash mapping.
    hashes = {}  # Label to lowercase SHA-256 hex.
    # Hash every supplied path in insertion order.
    for label, value in paths.items():  # Walk provider hash paths.
        # Resolve the path under repo_root.
        path = _resolve_provider_path(repo_root, value)  # Resolved hash target.
        # Compute the SHA-256 digest with the frozen guard helper.
        hashes[str(label)] = sha256_file(path)  # Recorded digest.
    # Return the completed hash mapping.
    return hashes  # Pre/post hash map.


# Compare stored pre/post hashes with the frozen hash_guard helper.
def _check_hash_guard(raw):  # Return hash-guard status and reason.
    # Read the recorded pre-run hashes.
    before = raw.get("hash_before")  # Pre-run hash map.
    # Read the recorded post-run hashes.
    after = raw.get("hash_after")  # Post-run hash map.
    # Missing hash maps cannot establish preservation.
    if not isinstance(before, dict) or not isinstance(after, dict):  # Missing-hash guard.
        # Return INCONCLUSIVE with an explicit reason.
        return {"status": _INCONCLUSIVE, "reason": "hash_before or hash_after is missing"}  # Missing hashes.
    # Apply the frozen section 6 hash comparison.
    status = hash_guard(before, after)  # PASS, FAIL, or INCONCLUSIVE.
    # Build a reason only for non-PASS outcomes.
    if status == _PASS:  # PASS branch.
        # No reason is needed for PASS.
        reason = None  # Clean pass.
    # A FAIL means a common hash changed.
    elif status == _FAIL:  # FAIL branch.
        # State that a frozen artifact hash changed.
        reason = "frozen artifact hash changed between hash_before and hash_after"  # Hash-change reason.
    # Remaining outcomes are missing/extra key coverage.
    else:  # INCONCLUSIVE branch.
        # State that hash key coverage was incomplete.
        reason = "hash maps are empty or have different key sets"  # Incomplete coverage reason.
    # Return the hash-guard result.
    return {"status": status, "reason": reason}  # Hash-guard result dict.


# Run Audit 2 from recorded JSON through the provider's drift spec table.
def _check_audit2(provider, repo_root):  # Return Audit 2 report with status.
    # Read the provider's recorded drift spec table.
    spec_table = provider.drift_spec_table()  # Path/key spec for recorded JSON.
    # Load recorded aggregate drift records read-only from the temporary root.
    records = load_drift_records(repo_root, spec_table)  # Recorded drift records.
    # Apply the frozen section 3 drift rules.
    result = run_audit2(records)  # Per-estimator rows plus overall status.
    # Copy the result so adding a status alias does not mutate caller state.
    report = dict(result)  # Audit 2 report.
    # Expose the overall status under the common status key.
    report["status"] = report.get("overall")  # Status alias.
    # Return the Audit 2 report.
    return report  # Audit 2 result.


# Resolve provider estimator paths for Audit 1b without changing the provider mapping.
def _resolved_estimator_paths(provider, repo_root):  # Return estimator id to resolved path.
    # Read the provider estimator path mapping.
    paths = provider.estimator_paths()  # Estimator id to path.
    # Leave non-mapping values unchanged so run_audit_1b can report them.
    if not isinstance(paths, dict):  # Non-mapping guard.
        # Return the original value for run_audit_1b's own error handling.
        return paths  # Invalid mapping reported by run_audit_1b.
    # Prepare resolved paths.
    resolved = {}  # Estimator id to usable path.
    # Resolve every mapping value that is a path.
    for estimator_id, value in paths.items():  # Walk provider estimator paths.
        # Leave None or wrapper dicts to run_audit_1b's validation.
        if value is None or isinstance(value, dict):  # Non-path branch.
            # Preserve value unchanged.
            resolved[estimator_id] = value  # Pass through for reporting.
        # Resolve string and Path values under repo_root.
        else:  # Path branch.
            # Resolve the path under repo_root.
            resolved[estimator_id] = str(_resolve_provider_path(repo_root, value))  # Resolved path string.
    # Return the resolved mapping.
    return resolved  # Audit 1b estimator paths.


# Run Audit 1b forbidden-name checks through the provider.
def _check_audit1b(provider, repo_root):  # Return Audit 1b report.
    # Read the provider feature lists.
    feature_lists = provider.feature_lists()  # Estimator id to feature names.
    # Resolve provider estimator paths.
    estimator_paths = _resolved_estimator_paths(provider, repo_root)  # Estimator id to path.
    # Run the existing Audit 1b helper.
    return run_audit_1b(feature_lists, estimator_paths)  # Audit 1b result.


# Run Audit 1c split checks, provider-supplied existing tests, and recorded K3 evidence.
def _check_audit1c(provider, repo_root):  # Return Audit 1c report.
    # Run the frozen split-contract checks without reading data rows.
    split_result = check_split_contract()  # Split/order contract result.
    # Read the provider existing-test commands and expected counts.
    commands, expected_counts = provider.existing_tests()  # Toy or real test commands.
    # Run the existing-test commands through the frozen helper.
    tests_result = run_existing_tests(commands, expected_counts)  # Subprocess test result.
    # Read the descriptive recorded K3 evidence without rerunning the replay.
    k3_result = recorded_k3_evidence()  # Recorded descriptive evidence.
    # Aggregate split-contract and existing-test statuses via section 1.
    status = aggregate_status([split_result.get("status"), tests_result.get("status")])  # Audit 1c status.
    # Collect non-empty reasons for reporting.
    reasons = []  # Combined non-PASS reasons.
    # Include the split-contract reason when present.
    if split_result.get("reason"):  # Split-contract failure reason.
        # Label the split-contract reason.
        reasons.append(f"split_contract: {split_result['reason']}")  # Split reason.
    # Include the existing-test reason when present.
    if tests_result.get("reason"):  # Existing-test failure reason.
        # Label the existing-test reason.
        reasons.append(f"existing_tests: {tests_result['reason']}")  # Existing-test reason.
    # Return the full Audit 1c result.
    return {  # Audit 1c report.
        "status": status,  # Aggregate 1c status.
        "reason": "; ".join(reasons) if reasons else None,  # Combined reason or None.
        "split_contract": split_result,  # Split-contract details.
        "existing_tests": tests_result,  # Existing-test details.
        "recorded_k3_evidence": k3_result,  # Recorded K3 evidence.
    }  # Finish Audit 1c report.


# Get a cached split or re-raise the cached ordinary exception inside the per-estimator isolation.
def _cached_split(cache, key, loader):  # Return the cached split or raise its cached exception.
    # Load the split only on the first request for this key.
    if key not in cache:  # Cache-miss branch.
        # Catch ordinary exceptions so only estimators sharing this split fail.
        try:  # Per-split error capture.
            # Load the split from the provider.
            cache[key] = loader()  # Successful split tuple.
        # Cache ordinary exceptions for each estimator using this split.
        except Exception as exc:  # Ordinary split-load failure.
            # Store the exception object so the per-estimator isolation records it.
            cache[key] = exc  # Cached split error.
    # Read the cached value.
    value = cache[key]  # Split tuple or exception.
    # Re-raise cached exceptions inside the per-estimator check.
    if isinstance(value, Exception):  # Error cache branch.
        # Raise the original exception for run_isolated to record.
        raise value  # Per-estimator isolation will convert to INCONCLUSIVE.
    # Return the successful split.
    return value  # Split tuple.


# Return the split key and loader for one parsed estimator model/config pair.
def _split_loader(provider, model, config):  # Return (cache_key, loader callable).
    # Model A uses the Model A split method.
    if model == "model_a":  # Model A branch.
        # Use a stable cache key and the provider model_a_split method.
        return ("model_a",), provider.model_a_split  # Model A split.
    # Model B uses the Model B train split method.
    if model == "model_b":  # Model B branch.
        # Use a stable cache key and the provider model_b_train method.
        return ("model_b",), provider.model_b_train  # Model B split.
    # IEEE configurations call ieee_split with the configuration token.
    return ("ieee", config), (lambda: provider.ieee_split(config))  # IEEE configuration split.


# Run one Audit 1a estimator check with count validation before any fit.
def _run_one_1a(provider, estimator_id, model, config, estimator, cache, recorded_counts):  # Return one 1a row.
    # Resolve the cache key and split loader for this estimator.
    key, loader = _split_loader(provider, model, config)  # Split cache key and loader.
    # Load or reuse the provider split.
    split = _cached_split(cache, key, loader)  # Provider split tuple.
    # Model B uses the expanding-fold OOF shuffle check.
    if model == "model_b":  # Model B branch.
        # Unpack the four Model B train items.
        X, y, windows, history_excluded = split  # Model B split items.
        # Compare reported history_excluded with the provider recorded value.
        history_reason = _history_mismatch_reason(provider.recorded_history_excluded(), history_excluded)  # History check.
        # Stop before fitting when history_excluded differs.
        if history_reason:  # History mismatch branch.
            # Return an INCONCLUSIVE row without calling the builder.
            return _inconclusive_row(history_reason, y)  # No-fit history mismatch row.
        # Compare Model B rows and positives with recorded counts.
        count_reason = _count_mismatch_reason(recorded_counts, "model_b_train", y)  # Count check.
        # Stop before fitting when counts differ.
        if count_reason:  # Count mismatch branch.
            # Return an INCONCLUSIVE row without calling the builder.
            return _inconclusive_row(count_reason, y)  # No-fit count mismatch row.
        # Build a fresh Model B toy estimator callable from the provider.
        builder = provider.build_estimator(model, config, estimator)  # Estimator factory.
        # Run the A6 v2 ten-seed Model B OOF shuffle summary on the frozen folds.
        result = multiseed_oof_check(builder, X, y, window_labels=windows)  # Multi-seed Model B 1a row.
        # Read train-window account ids aligned with the Model B train rows.
        accounts = provider.model_b_accounts()  # Provider account id sequence.
        # Convert labels to a flat integer array for scored-row selection.
        y_array = np.asarray(y, dtype=int)  # Model B train labels.
        # Convert account ids to an object array so positional selection works uniformly.
        account_array = np.asarray(accounts, dtype=object)  # Model B train account ids.
        # Require one account id per Model B train label before diagnostic aggregation.
        if account_array.shape[0] != y_array.shape[0]:  # Length alignment guard.
            # Refuse misaligned account ids rather than truncating or guessing.
            raise ValueError("Model B account ids must align with Model B train labels")  # Invalid provider alignment.
        # Compute the frozen expanding folds used for OOF scoring.
        folds = time_ordered_folds(int(y_array.size))  # Frozen three expanding folds.
        # Collect the row positions scored out of fold across all frozen folds.
        scored_indices = np.concatenate([valid_index for _train_index, valid_index in folds])  # OOF-scored rows.
        # Attach the diagnostic summary on scored rows only without changing any status.
        result["positives_per_account"] = positives_per_account(account_array[scored_indices], y_array[scored_indices])  # A6 v2 diagnostic only.
        # Return the completed Model B Audit 1a row.
        return result  # Model B 1a row with multi-seed and diagnostic fields.
    # Model A and IEEE use the validation holdout shuffle check.
    X_train, y_train, X_val, y_val, val_events, windows = split  # Holdout split items.
    # Choose count keys for Model A or the IEEE configuration.
    prefix = "model_a" if model == "model_a" else f"ieee_{config}"  # Split count key prefix.
    # Compare train rows and positives with recorded counts.
    train_reason = _count_mismatch_reason(recorded_counts, f"{prefix}_train", y_train)  # Train count check.
    # Compare validation rows and positives with recorded counts.
    val_reason = _count_mismatch_reason(recorded_counts, f"{prefix}_validation", y_val)  # Validation count check.
    # Stop before fitting on either count mismatch.
    if train_reason or val_reason:  # Count mismatch branch.
        # Prefer the train reason when both mismatch.
        reason = train_reason or val_reason  # First mismatch reason.
        # Return an INCONCLUSIVE row without calling the builder.
        return _inconclusive_row(reason, y_val)  # No-fit count mismatch row.
    # Flatten train/validation window labels for the frozen no-test guard.
    label_sequence = _flatten_window_labels(windows)  # All split window labels.
    # Build a fresh holdout estimator callable from the provider.
    builder = provider.build_estimator(model, config, estimator)  # Estimator factory.
    # Run the frozen seed-2026 holdout label-shuffle check.
    return shuffle_fit_check(builder, X_train, y_train, X_val, y_val, window_labels=label_sequence)  # Holdout 1a row.


# Run Audit 1a for every provider-supervised estimator with secondary_vendor last.
def _check_audit1a(provider, raw, repo_root, raw_rel_path):  # Return Audit 1a report after per-estimator persistence.
    # Read provider estimator paths to determine which supervised estimators exist.
    paths = provider.estimator_paths()  # Estimator id to path.
    # Require a mapping so supervised ids can be filtered.
    if not isinstance(paths, dict):  # Mapping guard.
        # Report invalid estimator_paths output.
        raise TypeError("estimator_paths() must return a dict")  # Invalid provider output.
    # Keep only supervised ids in the frozen required order.
    ordered_ids = [estimator_id for estimator_id in _AUDIT1A_ORDER if estimator_id in paths]  # Ordered supervised ids.
    # Read recorded counts once for all estimators.
    recorded_counts = provider.recorded_counts()  # Provider recorded counts.
    # Read existing persisted Audit 1a parts for resume.
    parts = raw.get("audit_1a_parts")  # Existing estimator-id result mapping.
    # Initialise an empty parts mapping when absent or malformed.
    if not isinstance(parts, dict):  # Missing/malformed parts guard.
        # Create a fresh mapping on the raw aggregate object.
        parts = {}  # Fresh estimator-id result mapping.
        # Attach the mapping so persisted writes include it.
        raw["audit_1a_parts"] = parts  # Store parts mapping.
    # Prepare a per-check split cache for estimators that still need fitting.
    cache = {}  # Split key to split tuple or exception.
    # Walk every supervised estimator id in frozen order.
    for estimator_id in ordered_ids:  # Run or skip one isolated check per estimator.
        # Skip every estimator result already persisted on disk.
        if estimator_id in parts and parts[estimator_id] is not None:  # Resume skip branch.
            # Leave finished estimator results untouched.
            continue  # Next estimator id.
        # Parse the estimator id into model, configuration, and estimator tokens.
        parsed = _parse_estimator_id(estimator_id)  # Parsed id tokens or None.
        # Skip unrecognized ids that are not in the frozen supervised list.
        if parsed is None:  # Unrecognized id branch.
            # Move to the next estimator.
            continue  # Not part of Audit 1a scope.
        # Unpack parsed tokens.
        model, config, estimator = parsed  # Parsed model/configuration/estimator.
        # Print one status-free start progress line for this estimator key.
        _print_progress(estimator_id)  # Estimator start progress line.
        # Isolate this estimator's check so ordinary failures become its INCONCLUSIVE row.
        result = run_isolated(_run_one_1a, provider, estimator_id, model, config, estimator, cache, recorded_counts)  # Isolated 1a row.
        # Normalize isolated failures with an explicit reason.
        result = _normalise_result(result)  # Normalized 1a row.
        # Print one status-free end progress line for this estimator key.
        _print_progress(estimator_id)  # Estimator end progress line.
        # Store the finished estimator result in the persisted parts mapping.
        parts[estimator_id] = result  # Record finished estimator part.
        # Persist the partial aggregate immediately after this estimator finishes.
        write_raw_json(raw_rel_path, raw, repo_root)  # Checkpoint one estimator result.
    # Build ordered rows and statuses from the persisted parts.
    rows = {}  # Estimator id to 1a row.
    # Collect each row status for section 1 aggregation.
    statuses = []  # Row statuses in order.
    # Walk every supervised estimator id in frozen order.
    for estimator_id in ordered_ids:  # Build deterministic report order.
        # Read the persisted result for this estimator.
        result = parts.get(estimator_id)  # Persisted estimator result.
        # Stop before reporting completion when any required estimator part is absent.
        if result is None:  # Missing part guard.
            # Raise so the caller does not record a partial audit_1a completion.
            raise RuntimeError(f"Audit 1a incomplete: missing persisted part {estimator_id}")  # Incomplete part refusal.
        # Store the row under its estimator id.
        rows[estimator_id] = result  # Record row.
        # Collect its status for aggregate_status.
        statuses.append(_result_status(result))  # Collect row status.
    # Aggregate every 1a row status via section 1.
    overall = aggregate_status(statuses)  # Audit 1a overall status.
    # Return the per-estimator rows plus status aliases only when every part exists.
    return {"estimators": rows, "overall": overall, "status": overall}  # Audit 1a report.


# Return only aggregate reference fields, stripping row-level arrays before JSON writing.
def _reference_summary(ref):  # Return an array-free reference summary.
    # Keep only aggregate scalar fields required for reporting.
    keys = ("status", "reason", "pr_auc", "rows", "positives")  # Allowed reference summary keys.
    # Build the summary from present keys only.
    return {key: ref.get(key) for key in keys if key in ref}  # Array-free reference summary.


# Validate a Model A split's counts before any reference read or fit.
def _model_a_split_for_audit3(provider):  # Return (split, reason).
    # Load the Model A split from the provider.
    split = provider.model_a_split()  # Model A split tuple.
    # Unpack the six Model A split items.
    X_train, y_train, X_val, y_val, val_events, windows = split  # Split items.
    # Read recorded split counts.
    recorded_counts = provider.recorded_counts()  # Recorded counts.
    # Check Model A train counts.
    train_reason = _count_mismatch_reason(recorded_counts, "model_a_train", y_train)  # Train count check.
    # Check Model A validation counts.
    val_reason = _count_mismatch_reason(recorded_counts, "model_a_validation", y_val)  # Validation count check.
    # Return the first mismatch reason or None.
    return split, train_reason or val_reason  # Split and count reason.


# Run the required Audit 3 Model A check with count validation, reference alignment, and isolation.
def _check_audit3_model_a(provider, repo_root):  # Return Audit 3 Model A report.
    # Load the Model A split and validate counts before any reference read or fit.
    split, count_reason = _model_a_split_for_audit3(provider)  # Model A split and count check.
    # Unpack the six Model A split items.
    X_train, y_train, X_val, y_val, val_events, windows = split  # Split items.
    # Return NO-FIT INCONCLUSIVE on a count mismatch.
    if count_reason:  # Count mismatch branch.
        # Build the inconclusive result without loading the reference or fitting.
        return _inconclusive_row(count_reason, y_val)  # No-fit count mismatch result.
    # Read the single allowlisted reference npz path from the provider.
    reference_path = provider.reference_npz()  # Allowlisted reference path.
    # Load and score the validation-only reference archive read-only.
    reference = reference_from_npz(repo_root, reference_path)  # Reference metrics or INCONCLUSIVE.
    # Build an array-free reference summary for JSON output.
    summary = _reference_summary(reference)  # Array-free reference fields.
    # Stop before any fit when the reference archive is not usable.
    if reference.get("status") != _PASS:  # Reference failure branch.
        # Return an INCONCLUSIVE result with the array-free reference summary.
        return {"status": _INCONCLUSIVE, "reason": "reference load failed: " + str(reference.get("reason")), "reference": summary}  # Reference failure result.
    # Read provider recorded references for the descriptive cross-check.
    recorded_references = provider.recorded_references()  # Recorded reference constants.
    # Use the recorded Model A PR-AUC when supplied, otherwise the loaded reference value.
    recorded_pr = recorded_references.get("model_a_pr_auc", reference.get("pr_auc"))  # Cross-check operand.
    # Align the reference event sequence and labels with the validation split.
    alignment = check_reference_alignment(reference, val_events, y_val, recorded_pr)  # Alignment result.
    # Stop before any fit when alignment fails.
    if alignment.get("status") != _PASS:  # Alignment failure branch.
        # Return an INCONCLUSIVE result with the alignment reason and array-free summary.
        return {"status": _INCONCLUSIVE, "reason": "reference alignment failed: " + str(alignment.get("reason")), "reference": summary, "alignment": alignment}  # Alignment failure result.
    # Build the required Model A XGBoost factory from the provider.
    builder = provider.build_estimator("model_a", None, "xgboost")  # Required Model A XGBoost factory.
    # Run the frozen section 4 and 11.2 Model A shortcut checks.
    result = audit3_model_a(builder, X_train, y_train, X_val, y_val, reference.get("pr_auc"))  # Required Audit 3 Model A result.
    # Copy the result so reporting fields can be attached safely.
    report = dict(result)  # Copy of required Audit 3 result.
    # Attach the array-free reference summary.
    report["reference"] = summary  # Reference summary.
    # Attach the alignment cross-check result.
    report["alignment"] = alignment  # Alignment result.
    # Return the completed required Audit 3 report.
    return report  # Required Audit 3 Model A result.


# Validate a Model B split's history_excluded and counts before any reference read or fit.
def _model_b_split_for_audit3(provider):  # Return (split, reason).
    # Load the Model B split from the provider.
    split = provider.model_b_train()  # Model B train tuple.
    # Unpack the four Model B train items.
    X, y, windows, history_excluded = split  # Model B split items.
    # Compare reported history_excluded with the provider recorded value.
    history_reason = _history_mismatch_reason(provider.recorded_history_excluded(), history_excluded)  # History check.
    # Compare Model B rows and positives with recorded counts.
    count_reason = _count_mismatch_reason(provider.recorded_counts(), "model_b_train", y)  # Count check.
    # Return the first mismatch reason or None.
    return split, history_reason or count_reason  # Split and validation reason.


# Run the exploratory Audit 3 Model B mirror with count validation and reference loading.
def _check_audit3_model_b(provider, repo_root):  # Return exploratory Audit 3 Model B report.
    # Load the Model B split and validate history_excluded/counts before any read or fit.
    split, mismatch_reason = _model_b_split_for_audit3(provider)  # Model B split and validation reason.
    # Unpack the four Model B train items.
    X, y, windows, history_excluded = split  # Model B split items.
    # Return NO-FIT INCONCLUSIVE on any split validation mismatch.
    if mismatch_reason:  # Mismatch branch.
        # Mark the inconclusive result as exploratory as well.
        result = _inconclusive_row(mismatch_reason, y)  # No-fit mismatch result.
        # Add the explicit exploratory flag.
        result["exploratory"] = True  # Exploratory marker.
        # Return the no-fit result without loading the reference or fitting.
        return result  # Model B mismatch result.
    # Read the single allowlisted reference npz path from the provider.
    reference_path = provider.reference_npz()  # Allowlisted reference path.
    # Load and score the validation-only reference archive read-only.
    reference = reference_from_npz(repo_root, reference_path)  # Reference metrics or INCONCLUSIVE.
    # Build an array-free reference summary for JSON output.
    summary = _reference_summary(reference)  # Array-free reference fields.
    # Stop before any fit when the reference archive is not usable.
    if reference.get("status") != _PASS:  # Reference failure branch.
        # Return an exploratory INCONCLUSIVE result with the array-free summary.
        return {"status": _INCONCLUSIVE, "exploratory": True, "reason": "reference load failed: " + str(reference.get("reason")), "reference": summary}  # Reference failure result.
    # Read provider recorded references for the exploratory Model B reference operand.
    recorded_references = provider.recorded_references()  # Recorded reference constants.
    # Use the recorded Model B reference constant rather than the loaded Model A npz value.
    reference_pr = recorded_references.get("model_b_pr_auc")  # A6 v2 recorded Model B reference operand.
    # Build the exploratory Model B XGBoost factory from the provider.
    builder = provider.build_estimator("model_b", None, "xgboost")  # Exploratory Model B XGBoost factory.
    # Run the frozen exploratory Model B OOF mirror without shuffling using the recorded reference.
    result = audit3_model_b_exploratory(builder, X, y, reference_pr)  # Exploratory Model B result.
    # Copy the result so reporting fields can be attached safely.
    report = dict(result)  # Copy of exploratory result.
    # Mark the report explicitly exploratory.
    report["exploratory"] = True  # Exploratory marker.
    # Attach the array-free reference summary.
    report["reference"] = summary  # Reference summary.
    # Return the completed exploratory Model B report.
    return report  # Exploratory Audit 3 Model B result.


# Execute one not-yet-recorded check, update raw JSON, and append a run-log entry.
def _run_check(raw, key, fn, repo_root, raw_rel_path):  # Return True when the check ran.
    # Skip every key already recorded so recorded results are never recomputed.
    if key in raw and raw[key] is not None:  # Already-recorded branch.
        # Report that the check was skipped.
        return False  # Resume skip.
    # Print one status-free start progress line for the check key.
    _print_progress(key)  # Check start progress line.
    # Record the ISO start timestamp before invoking the isolated check.
    start = _iso_now()  # Check start time.
    # Run the check inside the frozen section 12.4 isolation wrapper.
    result = run_isolated(fn)  # Ordinary exceptions become INCONCLUSIVE.
    # Normalize isolated failures to include an explicit reason.
    result = _normalise_result(result)  # Normalized check result.
    # Print one status-free end progress line for the check key.
    _print_progress(key)  # Check end progress line.
    # Record the ISO end timestamp after the check returns.
    end = _iso_now()  # Check end time.
    # Store the check result under its key.
    raw[key] = result  # Aggregate check result.
    # Ensure a run_log list exists.
    if not isinstance(raw.get("run_log"), list):  # Malformed run log guard.
        # Replace a malformed run log with a fresh list.
        raw["run_log"] = []  # Fresh run log.
    # Append the check key and ISO start/end timestamps.
    raw["run_log"].append({"key": key, "start": start, "end": end})  # One run-log entry.
    # Persist the aggregate raw JSON after this check completes.
    write_raw_json(raw_rel_path, raw, repo_root)  # Only allowed aggregate output write.
    # Report that the check ran.
    return True  # Check executed.


# Compute per-audit aggregate statuses from recorded check results.
def _audit_statuses(raw):  # Return per-audit status mapping.
    # Audit 1 aggregates its three required component checks.
    audit1 = aggregate_status([_result_status(raw.get("audit_1a")), _result_status(raw.get("audit_1b")), _result_status(raw.get("audit_1c"))])  # Audit 1 status.
    # Audit 2 reports its own recorded overall status.
    audit2 = _result_status(raw.get("audit2"))  # Audit 2 status.
    # Required Audit 3 uses only the required Model A check status.
    audit3 = aggregate_status([_result_status(raw.get("audit3_model_a"))])  # Required Audit 3 status.
    # Exploratory Model B keeps its own separate status.
    exploratory = _result_status(raw.get("audit3_model_b_exploratory"))  # Exploratory-only status.
    # Return all statuses in a stable mapping.
    return {  # Per-audit status mapping.
        "audit1": audit1,  # Audit 1 aggregate status.
        "audit2": audit2,  # Audit 2 overall status.
        "audit3": audit3,  # Required Audit 3 aggregate status.
        "audit3_exploratory": exploratory,  # Exploratory Model B status.
    }  # Finish status mapping.


# Load an existing aggregate raw JSON when present, otherwise start a fresh dict.
def _load_or_init_raw(path):  # Return the raw JSON dict.
    # Start from a fresh dict when no aggregate file exists.
    if not path.exists():  # Missing-file branch.
        # Return an empty aggregate record.
        return {}  # Fresh raw JSON object.
    # Read the existing UTF-8 JSON file.
    loaded = json.loads(path.read_text(encoding="utf-8"))  # Existing aggregate object.
    # Require a JSON object so check keys can be addressed.
    if not isinstance(loaded, dict):  # Non-object guard.
        # Refuse to overwrite a non-object aggregate file silently.
        raise ValueError("existing trust-audit raw JSON must be an object")  # Invalid existing file.
    # Return the existing aggregate object.
    return loaded  # Resume object.


# Run all trust-audit checks in the required order with resume and per-check persistence.
def run_all(provider, repo_root, raw_rel_path="docs/trust-audit-raw.json"):  # Return the aggregate raw JSON dict.
    # Refuse any non-permitted output path before reading or writing anything.
    assert_output_allowed(raw_rel_path)  # Section 7 output guard.
    # Resolve the output path under repo_root.
    root = Path(repo_root)  # Caller repository root.
    # Build the aggregate raw JSON path under repo_root.
    target = _resolve_provider_path(root, raw_rel_path)  # Aggregate output path.
    # Load an existing aggregate record for resume or start fresh.
    raw = _load_or_init_raw(target)  # Aggregate record.
    # Ensure the run_log list exists even after hand-edited or partial loads.
    if not isinstance(raw.get("run_log"), list):  # Malformed run-log guard.
        # Initialise a fresh run log.
        raw["run_log"] = []  # Fresh run log.
    # Record provider fraud-rate constants once without treating them as checks.
    if "recorded_fraud_rates" not in raw:  # Missing-rate branch.
        # Isolate provider metadata errors without crashing the run.
        try:  # Metadata boundary.
            # Store the provider's recorded fraud rates.
            raw["recorded_fraud_rates"] = provider.recorded_fraud_rates()  # Recorded rates.
        # Store an explicit error marker if the provider metadata is unavailable.
        except Exception as exc:  # Metadata failure branch.
            # Record the exception class and message as metadata only.
            raw["recorded_fraud_rates"] = {"error": f"{type(exc).__name__}: {exc}"}  # Metadata error.
    # Record provider reference constants once without treating them as checks.
    if "recorded_references" not in raw:  # Missing-reference branch.
        # Isolate provider metadata errors without crashing the run.
        try:  # Metadata boundary.
            # Store the provider's recorded references.
            raw["recorded_references"] = provider.recorded_references()  # Recorded references.
        # Store an explicit error marker if the provider metadata is unavailable.
        except Exception as exc:  # Metadata failure branch.
            # Record the exception class and message as metadata only.
            raw["recorded_references"] = {"error": f"{type(exc).__name__}: {exc}"}  # Metadata error.
    # Build the ordered check list with repo_root closed over.
    checks = (  # Ordered runner checks.
        ("hash_before", lambda: _check_hashes(provider, root)),  # Pre-run hashes first.
        ("audit2", lambda: _check_audit2(provider, root)),  # Audit 2 next.
        ("audit_1b", lambda: _check_audit1b(provider, root)),  # Audit 1b next.
        ("audit_1c", lambda: _check_audit1c(provider, root)),  # Audit 1c next.
        ("audit_1a", lambda: _check_audit1a(provider, raw, root, raw_rel_path)),  # Audit 1a next with per-estimator persistence.
        ("audit3_model_a", lambda: _check_audit3_model_a(provider, root)),  # Required Audit 3.
        ("audit3_model_b_exploratory", lambda: _check_audit3_model_b(provider, root)),  # Exploratory mirror.
        ("hash_after", lambda: _check_hashes(provider, root)),  # Post-run hashes.
        ("hash_guard", lambda: _check_hash_guard(raw)),  # Hash preservation status last.
    )  # Finish ordered check tuple.
    # Execute every not-yet-recorded check in order.
    for key, fn in checks:  # Walk the required order.
        # Run or skip this check and persist after each execution.
        _run_check(raw, key, fn, root, raw_rel_path)  # Isolated check with persistence.
    # Compute per-audit statuses from recorded check results.
    raw["audit_status"] = _audit_statuses(raw)  # Per-audit status mapping.
    # Persist the final status mapping through the single allowed writer.
    write_raw_json(raw_rel_path, raw, root)  # Only allowed aggregate output write.
    # Return the completed aggregate raw JSON object.
    return raw  # Aggregate raw JSON dict.


# Build a fresh toy five-tree XGBoost classifier for the dry-run provider only.
def _dry_run_xgb(y_fit):  # Return one fresh toy XGBoost classifier.
    # Read labels as integers for a simple toy positive weight.
    values = np.asarray(y_fit, dtype=int)  # Toy fit labels.
    # Count positives safely.
    positives = int(values.sum())  # Toy positives.
    # Count negatives safely.
    negatives = int(len(values) - positives)  # Toy negatives.
    # Compute the toy positive weight.
    scale = (negatives / positives) if positives else 1.0  # Toy scale_pos_weight.
    # Return a deterministic five-tree toy classifier.
    return XGBClassifier(  # Toy XGBoost classifier.
        n_estimators=5,  # Required small toy tree count.
        max_depth=2,  # Shallow toy trees.
        learning_rate=0.1,  # Fixed toy learning rate.
        subsample=1.0,  # Deterministic row sampling.
        colsample_bytree=1.0,  # Deterministic column sampling.
        min_child_weight=1,  # Fixed toy leaf weight.
        reg_lambda=1.0,  # Fixed toy L2 penalty.
        scale_pos_weight=float(scale),  # Label-derived toy weight.
        objective="binary:logistic",  # Binary probability objective.
        eval_metric="aucpr",  # Recorded ranking metric.
        tree_method="hist",  # Deterministic histogram trees.
        random_state=0,  # Frozen estimator seed.
        n_jobs=1,  # Single-thread determinism.
    )  # Finish toy classifier.


# Build a minimal self-contained toy provider for CLI --dry-run in a TemporaryDirectory only.
class _DryRunProvider:  # Toy provider used only by main(["--dry-run"]).
    # Create all toy files under the supplied temporary repo_root.
    def __init__(self, repo_root):  # Store the temporary root and build toy fixtures.
        # Keep the temporary repository root.
        self.repo_root = Path(repo_root)  # Temporary dry-run root.
        # Use a fixed generator for deterministic toy data.
        rng = np.random.default_rng(23)  # Fixed dry-run generator.
        # Build a small balanced signal-driven toy frame.
        frame = pd.DataFrame(  # Toy dry-run feature frame.
            {  # Toy columns.
                "hour_of_day": rng.integers(0, 24, 100).astype(float),  # Toy hour column.
                "day_of_week": rng.integers(0, 7, 100).astype(float),  # Toy day column.
                "signal": rng.normal(size=100),  # Informative non-time signal.
                "noise": rng.normal(size=100),  # Noise column.
            }  # Finish toy columns.
        )  # Finish toy frame.
        # Balance labels by the median signal.
        labels = (frame["signal"].to_numpy() > np.median(frame["signal"])).astype(int)  # Balanced toy labels.
        # Keep the toy Model A train frame.
        self.X_train = frame.iloc[:60].reset_index(drop=True)  # Model A train frame.
        # Keep the toy Model A train labels.
        self.y_train = labels[:60].copy()  # Model A train labels.
        # Keep the toy Model A validation frame.
        self.X_val = frame.iloc[60:].reset_index(drop=True)  # Model A validation frame.
        # Keep the toy Model A validation labels.
        self.y_val = labels[60:].copy()  # Model A validation labels.
        # Store the toy validation event sequence.
        self.val_events = np.arange(100, 140, dtype=int)  # Validation event sequence.
        # Store toy train/validation window labels.
        self.windows = {"train": ["train"] * 60, "validation": ["validation"] * 40}  # Window labels.
        # Store the toy Model B frame.
        self.X_model_b = frame.copy()  # Model B frame.
        # Store the toy Model B labels.
        self.y_model_b = labels.copy()  # Model B labels.
        # Store toy Model B train-window account ids aligned with labels.
        self.model_b_accounts_values = np.array([f"acct_{index % 7}" for index in range(len(labels))], dtype=object)  # Toy account ids.
        # Store the toy Model B window labels.
        self.model_b_windows = ["train"] * 100  # Model B window labels.
        # Store recorded split counts.
        self.counts = {  # Recorded dry-run split counts.
            "model_a_train": {"rows": 60, "positives": int(self.y_train.sum())},  # Model A train counts.
            "model_a_validation": {"rows": 40, "positives": int(self.y_val.sum())},  # Model A validation counts.
            "model_b_train": {"rows": 100, "positives": int(self.y_model_b.sum())},  # Model B train counts.
        }  # Finish count map.
        # Write the allowlisted toy reference archive.
        self._write_reference()  # Reference npz fixture.
        # Write a toy recorded drift JSON.
        self._write_drift()  # Drift JSON fixture.
        # Write one toy fitted estimator for Audit 1b.
        self._write_estimator()  # Estimator fixture.
        # Write one toy hash target.
        self._write_hash_target()  # Hash fixture.

    # Write the allowlisted toy reference npz under the temporary root.
    def _write_reference(self):  # Create the dry-run reference npz.
        # Resolve the allowed reference path.
        target = self.repo_root / _ALLOWED_NPZ  # Allowed reference path.
        # Create parent directories.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure artifacts/policy_study exists in temp.
        # Save validation-only arrays.
        np.savez(target, event_sequence=self.val_events, step=np.arange(501, 541, dtype=int), label=self.y_val, score=self.X_val["signal"].to_numpy(dtype=float))  # Save toy reference.

    # Write one toy recorded drift JSON under the temporary root.
    def _write_drift(self):  # Create the dry-run drift JSON.
        # Resolve the toy drift JSON path.
        target = self.repo_root / "toy/drift_results.json"  # Toy drift JSON path.
        # Create the toy directory.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy directory exists.
        # Build identical validation/test metrics so drift passes.
        payload = {  # Toy drift payload.
            "validation_positives": 20,  # Toy top-level validation positives retained.
            "test_positives": 20,  # Toy test positives.
            "estimators": {  # Toy estimator block.
                "logistic": {  # Toy estimator record.
                    "validation_metrics": {"tp": 15, "fp": 10, "rows": 40, "positives": 20},  # Toy validation metrics including nested positives.
                    "test_metrics": {"tp": 15, "fp": 10, "rows": 40},  # Toy test metrics.
                    "threshold": 0.5,  # Toy threshold.
                    "threshold_rule": "toy fixed threshold",  # Toy threshold rule.
                },  # Finish toy record.
            },  # Finish estimator block.
        }  # Finish toy payload.
        # Save the toy JSON.
        target.write_text(json.dumps(payload), encoding="utf-8")  # Write toy drift JSON.

    # Write one toy fitted estimator with 27 clean feature names for Audit 1b.
    def _write_estimator(self):  # Create the dry-run toy estimator file.
        # Use clean toy feature names matching the Model A count.
        self.feature_names = [f"feature_{index}" for index in range(27)]  # 27 clean names.
        # Build a tiny design frame with the exact column names.
        toy_x = pd.DataFrame(np.arange(27 * 8, dtype=float).reshape(8, 27), columns=self.feature_names)  # Toy design frame.
        # Balance toy labels for two-class fitting.
        toy_y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int)  # Toy labels.
        # Fit a toy logistic estimator so feature_names_in_ exists.
        fitted = LogisticRegression(max_iter=100, solver="liblinear", random_state=0).fit(toy_x, toy_y)  # Toy fitted estimator.
        # Resolve the toy estimator path.
        self.estimator_rel = "toy/estimators/model_a_xgboost.joblib"  # Toy estimator relative path.
        # Build the target path under the temporary root.
        target = self.repo_root / self.estimator_rel  # Toy estimator target.
        # Create the toy estimator directory.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy directory exists.
        # Save the toy fitted estimator.
        joblib.dump(fitted, target)  # Save toy estimator.

    # Write one toy hash target under the temporary root.
    def _write_hash_target(self):  # Create the dry-run hash target.
        # Resolve the toy hash target path.
        target = self.repo_root / "toy/hash_target.bin"  # Toy hash target.
        # Create the toy directory.
        target.parent.mkdir(parents=True, exist_ok=True)  # Ensure toy directory exists.
        # Write fixed toy bytes.
        target.write_bytes(b"dry-run-toy-target")  # Save toy bytes.

    # Return toy feature lists for Audit 1b.
    def feature_lists(self):  # Provider contract: feature names.
        # Return one clean 27-name list for Model A XGBoost.
        return {"model_a_xgboost": list(self.feature_names)}  # Toy feature lists.

    # Return toy estimator paths for Audit 1b.
    def estimator_paths(self):  # Provider contract: estimator paths.
        # Return one relative toy estimator path.
        return {"model_a_xgboost": self.estimator_rel}  # Toy estimator path.

    # Return toy hash target paths.
    def hash_paths(self):  # Provider contract: hash paths.
        # Return one toy hash target.
        return {"toy_artifact": "toy/hash_target.bin"}  # Toy hash target.

    # Return the toy Model A split.
    def model_a_split(self):  # Provider contract: Model A split.
        # Return the six required split items.
        return (self.X_train, self.y_train, self.X_val, self.y_val, self.val_events, self.windows)  # Toy Model A split.

    # Return the toy Model B train items.
    def model_b_train(self):  # Provider contract: Model B train split.
        # Return the four required Model B items.
        return (self.X_model_b, self.y_model_b, self.model_b_windows, 0)  # Toy Model B split.

    # Return toy Model B train-row account ids for the diagnostic.
    def model_b_accounts(self):  # Provider contract: aligned train-row account ids.
        # Return a copy so callers cannot mutate dry-run state.
        return self.model_b_accounts_values.copy()  # Toy account ids.

    # Return the toy IEEE split for any configuration.
    def ieee_split(self, config):  # Provider contract: IEEE configuration split.
        # Reuse the toy Model A split.
        return self.model_a_split()  # Toy IEEE split.

    # Build a fresh toy estimator callable for the dry-run provider.
    def build_estimator(self, model, config, estimator):  # Provider contract: estimator factory.
        # Return the toy XGBoost closure for xgboost requests.
        if estimator == "xgboost":  # Toy XGBoost branch.
            # Return the toy XGBoost callable.
            return _dry_run_xgb  # Callable(y) -> fresh estimator.
        # Return a toy logistic closure for logistic requests.
        if estimator == "logistic":  # Toy logistic branch.
            # Return a fresh toy logistic callable.
            return lambda y_fit: LogisticRegression(max_iter=200, solver="liblinear", random_state=0)  # Callable(y) -> fresh estimator.
        # Reject unsupported estimator names.
        raise ValueError(f"unsupported toy estimator: {estimator}")  # Unsupported request.

    # Return the toy drift spec table for Audit 2.
    def drift_spec_table(self):  # Provider contract: recorded drift spec.
        # Return one toy estimator spec.
        return {  # Toy drift spec table.
            "model_a_logistic": {  # Toy estimator spec.
                "dataset": "Model A",  # Toy dataset label.
                "configuration": "model_a",  # Toy configuration label.
                "estimator": "logistic",  # Toy estimator label.
                "validation": {  # Validation side.
                    "path": "toy/drift_results.json",  # Toy JSON path.
                    "keys": {  # Validation field paths.
                        "tp": ("estimators", "logistic", "validation_metrics", "tp"),  # Validation TP.
                        "fp": ("estimators", "logistic", "validation_metrics", "fp"),  # Validation FP.
                        "rows": ("estimators", "logistic", "validation_metrics", "rows"),  # Validation rows.
                        "positives": ("estimators", "logistic", "validation_metrics", "positives"),  # Nested validation positives path.
                        "threshold": ("estimators", "logistic", "threshold"),  # Threshold.
                        "threshold_rule": ("estimators", "logistic", "threshold_rule"),  # Threshold rule.
                    },  # Finish validation keys.
                },  # Finish validation side.
                "test": {  # Test side read only from recorded JSON.
                    "path": "toy/drift_results.json",  # Toy JSON path.
                    "keys": {  # Test field paths.
                        "tp": ("estimators", "logistic", "test_metrics", "tp"),  # Test TP.
                        "fp": ("estimators", "logistic", "test_metrics", "fp"),  # Test FP.
                        "rows": ("estimators", "logistic", "test_metrics", "rows"),  # Test rows.
                        "positives": ("test_positives",),  # Test positives.
                        "threshold": ("estimators", "logistic", "threshold"),  # Threshold.
                        "threshold_rule": ("estimators", "logistic", "threshold_rule"),  # Threshold rule.
                    },  # Finish test keys.
                },  # Finish test side.
            },  # Finish toy estimator spec.
        }  # Finish toy drift spec table.

    # Return one toy unittest-shaped command and expected count.
    def existing_tests(self):  # Provider contract: existing test commands.
        # Build a toy command that prints one test count and OK.
        command = [sys.executable, "-c", "print('Ran 1 test in 0.001s'); print('OK')"]  # Toy command.
        # Return the command list and matching expected count.
        return [command], [1]  # One toy command expecting one test.

    # Return the single allowlisted reference npz path.
    def reference_npz(self):  # Provider contract: reference npz path.
        # Return the section 5 allowlisted path.
        return _ALLOWED_NPZ  # Allowed reference path.

    # Return recorded split counts.
    def recorded_counts(self):  # Provider contract: recorded counts.
        # Return the prepared count mapping.
        return self.counts  # Recorded counts.

    # Return recorded Model B excluded-history count.
    def recorded_history_excluded(self):  # Provider contract: history_excluded.
        # Return zero for the toy Model B frame.
        return 0  # Recorded history count.

    # Return recorded toy fraud rates.
    def recorded_fraud_rates(self):  # Provider contract: recorded rates.
        # Return aggregate toy rates.
        return {"model_a_validation": float(self.y_val.mean())}  # Toy recorded rate.

    # Return recorded toy reference constants.
    def recorded_references(self):  # Provider contract: recorded references.
        # Return the recorded Model A and A6 v2 Model B reference PR-AUC values.
        return {"model_a_pr_auc": 0.5433, "model_b_pr_auc": 0.16230866641023795}  # Toy recorded references.


# Check whether a nested JSON key path exists without raising on malformed input.
def _json_has_path(payload, key_path):  # Return True only when every path component is present.
    # Start at the decoded JSON root.
    current = payload  # Current JSON container.
    # Normalise a single string key or component sequence into a tuple.
    parts = tuple(key_path) if isinstance(key_path, (tuple, list)) else (key_path,)  # Key path components.
    # Walk each component in order.
    for part in parts:  # Nested key traversal.
        # Require a mapping containing the requested key at every step.
        if not isinstance(current, dict) or part not in current:  # Missing or non-mapping guard.
            # Report absence without crashing preflight.
            return False  # Missing nested key.
        # Move into the next nested value.
        current = current[part]  # Continue traversal.
    # Report full path presence.
    return True  # Every component exists.


# Check one recorded JSON file for existence and all frozen required key paths.
def _preflight_json_key_present(path, spec):  # Return True only for readable JSON with all keys present.
    # Require the file to exist before reading.
    if not path.is_file():  # Missing-file guard.
        # Missing files cannot satisfy key presence.
        return False  # Missing JSON file.
    # Isolate unreadable or malformed JSON as False rather than crashing preflight.
    try:  # JSON decode boundary.
        # Decode the recorded JSON read-only.
        payload = json.loads(path.read_text(encoding="utf-8"))  # Recorded JSON object.
    # Treat parse/OS errors as absent metadata.
    except (OSError, ValueError):  # Malformed JSON boundary.
        # Report key presence false without crashing preflight.
        return False  # Unreadable or invalid JSON.
    # Require every configured key path to be present.
    try:  # Key-path shape boundary.
        # Walk each required key path.
        for key_path in spec:  # Cover the frozen keys for this file.
            # Stop when any required path is missing.
            if not _json_has_path(payload, key_path):  # Missing key path.
                # Report incomplete recorded metadata.
                return False  # Required key absent.
    # Treat malformed specs as absent metadata rather than crashing.
    except TypeError:  # Malformed spec boundary.
        # Report key presence false for non-iterable specs.
        return False  # Invalid spec shape.
    # Report complete recorded metadata.
    return True  # All required keys present.


# Return an approximate byte size for one loaded feature matrix without computing any metrics.
def _matrix_nbytes(matrix):  # Return integer bytes for a DataFrame or ndarray feature matrix.
    # Use pandas memory_usage when available to avoid unnecessary copies.
    if hasattr(matrix, "memory_usage") and callable(matrix.memory_usage):  # DataFrame branch.
        # Sum shallow per-column storage bytes.
        return int(matrix.memory_usage(deep=False).sum())  # DataFrame shallow byte count.
    # Read numpy nbytes directly when available.
    nbytes = getattr(matrix, "nbytes", None)  # ndarray byte count attribute.
    # Return integer bytes when the attribute is numeric.
    if isinstance(nbytes, (int, np.integer)):  # ndarray branch.
        # Convert to plain Python integer.
        return int(nbytes)  # ndarray byte count.
    # Fall back to array conversion for other matrix-like objects.
    return int(np.asarray(matrix).nbytes)  # Generic byte count.


# Record one observed split row/positive count and whether it matches the provider's recorded count.
def _preflight_record_loader_count(loader_counts, recorded_counts, key, labels):  # Add one loader count entry.
    # Read labels as a flat integer array.
    y = np.asarray(labels)  # Label array.
    # Count retained rows.
    rows = int(y.size)  # Observed row count.
    # Count positive labels without assuming any non-binary encoding.
    positives = int(np.count_nonzero(y == 1))  # Observed positive count.
    # Read the recorded counts for this split key when available.
    recorded = recorded_counts.get(key) if isinstance(recorded_counts, dict) else None  # Recorded split entry.
    # Compare both rows and positives only when the recorded entry is a mapping.
    equals = bool(  # Equality flag is always a plain boolean.
        isinstance(recorded, dict)  # Recorded entry shape.
        and recorded.get("rows") == rows  # Row count equality.
        and recorded.get("positives") == positives  # Positive count equality.
    )  # Finish equality comparison.
    # Store the observed counts and equality flag in the report.
    loader_counts[str(key)] = {"rows": rows, "positives": positives, "equals_recorded": equals}  # One loader count entry.
    # Return the observed counts for callers that need them.
    return rows, positives  # Observed row/positive counts.


# Check one scope's frozen feature lists against its expected feature count.
def _preflight_feature_scope_ok(feature_lists, estimator_ids, expected_count):  # Return boolean feature-count equality.
    # Require a mapping of estimator feature lists.
    if not isinstance(feature_lists, dict):  # Feature-list mapping guard.
        # Cannot establish feature counts without the mapping.
        return False  # Invalid feature-list mapping.
    # Require at least one estimator id for this scope.
    checked = False  # Track whether any estimator was checked.
    # Walk every frozen estimator id in this scope.
    for estimator_id in estimator_ids:  # Cover all scope estimators.
        # Read the feature names for this estimator.
        features = feature_lists.get(estimator_id)  # Feature list or None.
        # Require a concrete list/tuple of feature names.
        if not isinstance(features, (list, tuple)):  # Missing feature-list guard.
            # Missing estimator features fail the scope count check.
            return False  # Missing estimator feature list.
        # Require the exact expected frozen count.
        if len(features) != expected_count:  # Count mismatch guard.
            # Report mismatch as a boolean without crashing.
            return False  # Wrong feature count.
        # Mark this estimator as checked.
        checked = True  # At least one estimator was validated.
    # Require at least one checked estimator for a meaningful scope.
    return checked  # All checked estimators matched.


# Read only metadata arrays from the allowlisted reference npz without computing any metric.
def _preflight_npz_info(repo_root, rel_path, val_events, val_labels):  # Return whitelisted npz metadata booleans/counts.
    # Refuse every path except the single section 5 allowed validation reference.
    assert_npz_allowed(rel_path)  # Frozen npz allowlist guard.
    # Build default missing-file metadata using only whitelisted keys.
    info = {"exists": False, "arrays_present": False, "rows": 0, "positives": 0, "steps_within_501_620": False, "alignment": False}  # Missing-file defaults.
    # Resolve the allowlisted relative path under the caller root.
    path = _resolve_provider_path(repo_root, rel_path)  # Reference archive path.
    # Return missing defaults when the archive is absent.
    if not path.is_file():  # Missing-file branch.
        # Report absence without opening any file.
        return info  # Missing npz metadata.
    # Mark the archive as present before reading its arrays.
    info["exists"] = True  # Reference archive exists.
    # Isolate malformed archive errors so preflight still reports metadata only.
    try:  # Reference-read metadata boundary.
        # Open the npz read-only without pickle support and close it promptly.
        with np.load(path, allow_pickle=False) as data:  # Section 5 read-only npz.
            # Check every required array name is present.
            arrays_present = all(name in data.files for name in _NPZ_REQUIRED_ARRAYS)  # Required array presence.
            # Store boolean presence before reading arrays.
            info["arrays_present"] = bool(arrays_present)  # Arrays present flag.
            # Stop before reading arrays when any required name is missing.
            if not arrays_present:  # Missing-array branch.
                # Return partial metadata with false defaults for unavailable fields.
                return info  # Missing-array metadata.
            # Read the event sequence, step, and label arrays only; never compute a score metric.
            event = np.asarray(data["event_sequence"])  # Reference event keys.
            # Read validation step values for the 501-620 check.
            step = np.asarray(data["step"])  # Reference step values.
            # Read labels for row/positive counts and alignment.
            label = np.asarray(data["label"])  # Reference labels.
            # Report label row count.
            info["rows"] = int(label.size)  # Reference row count.
            # Report positive label count.
            info["positives"] = int(np.count_nonzero(label == 1))  # Reference positives.
            # Require one-dimensional non-empty steps entirely inside 501-620.
            info["steps_within_501_620"] = bool(step.ndim == 1 and step.size > 0 and np.all((step >= _NPZ_FIRST_STEP) & (step <= _NPZ_LAST_STEP)))  # Frozen step-window flag.
            # Compare reference events and labels exactly with the loaded Model A validation split.
            info["alignment"] = bool(  # Alignment flag is a plain boolean.
                event.ndim == 1  # Event shape.
                and label.ndim == 1  # Label shape.
                and val_events is not None  # Validation events available.
                and val_labels is not None  # Validation labels available.
                and np.array_equal(event, np.asarray(val_events))  # Event sequence alignment.
                and np.array_equal(label, np.asarray(val_labels))  # Label alignment.
            )  # Finish alignment comparison.
    # Collapse malformed archive reads into partial metadata without crashing preflight.
    except Exception:  # Malformed npz read boundary.
        # Keep exists true and any metadata already populated.
        return info  # Partial npz metadata.
    # Return completed metadata for the reference archive.
    return info  # Reference npz metadata.


# Validate the preflight output key whitelist recursively and reject metric/status keys.
def validate_preflight_output(payload):  # Raise ValueError on forbidden or unknown keys.
    # Require a JSON-object top-level payload.
    if not isinstance(payload, dict):  # Top-level shape guard.
        # Reject non-mapping preflight payloads.
        raise ValueError("preflight output must be a JSON object")  # Invalid payload type.
    # Walk every nested mapping/sequence to forbid metric/status keys anywhere.
    def _walk_keys(value):  # Raise ValueError if any forbidden key appears at any depth.
        # Inspect mapping keys and values.
        if isinstance(value, dict):  # Mapping branch.
            # Walk every key/value pair.
            for key, item in value.items():  # Cover all mapping entries.
                # Require string keys for JSON output.
                if not isinstance(key, str):  # Key type guard.
                    # Reject non-string keys before JSON serialization.
                    raise ValueError("preflight output keys must be strings")  # Invalid key type.
                # Reject any forbidden metric/status key name.
                if key in _PREFLIGHT_FORBIDDEN_KEYS:  # Forbidden key guard.
                    # Report the forbidden key without echoing values.
                    raise ValueError(f"forbidden preflight output key: {key}")  # Forbidden key.
                # Recurse into the nested value.
                _walk_keys(item)  # Nested key inspection.
        # Inspect sequence items.
        elif isinstance(value, (list, tuple)):  # Sequence branch.
            # Walk every sequence item.
            for item in value:  # Cover all nested items.
                # Recurse into the nested item.
                _walk_keys(item)  # Nested sequence key inspection.
    # Reject forbidden keys at every depth first.
    _walk_keys(payload)  # Forbidden key inspection.
    # Reject any top-level key outside the frozen whitelist.
    unknown_top = set(payload) - _PREFLIGHT_TOP_KEYS  # Unknown top-level keys.
    # Raise when any top-level key is not whitelisted.
    if unknown_top:  # Unknown top-level key branch.
        # Report unknown keys in stable order.
        raise ValueError("unknown preflight output key(s): " + ", ".join(sorted(unknown_top)))  # Unknown top-level keys.
    # Validate the npz metadata nested key whitelist when present.
    if "npz" in payload:  # Npz section branch.
        # Require the npz section to be a mapping.
        if not isinstance(payload["npz"], dict):  # Npz shape guard.
            # Reject non-mapping npz metadata.
            raise ValueError("preflight npz section must be an object")  # Invalid npz section type.
        # Reject unknown npz nested keys.
        unknown_npz = set(payload["npz"]) - _PREFLIGHT_NPZ_KEYS  # Unknown npz keys.
        # Raise on unknown npz keys.
        if unknown_npz:  # Unknown npz key branch.
            # Report unknown npz keys.
            raise ValueError("unknown preflight npz key(s): " + ", ".join(sorted(unknown_npz)))  # Unknown npz keys.
    # Validate each loader-count entry nested key whitelist when present.
    if "loader_counts" in payload:  # Loader-count section branch.
        # Require a mapping of split keys to entries.
        if not isinstance(payload["loader_counts"], dict):  # Loader counts shape guard.
            # Reject non-mapping loader counts.
            raise ValueError("preflight loader_counts section must be an object")  # Invalid loader section type.
        # Walk every split entry.
        for split_key, entry in payload["loader_counts"].items():  # Cover all loader count entries.
            # Require each loader-count entry to be a mapping.
            if not isinstance(entry, dict):  # Entry shape guard.
                # Reject non-mapping entries.
                raise ValueError(f"preflight loader count entry must be an object: {split_key}")  # Invalid loader entry.
            # Reject unknown keys inside one loader entry.
            unknown_entry = set(entry) - _PREFLIGHT_LOADER_KEYS  # Unknown loader-entry keys.
            # Raise on unknown loader-entry keys.
            if unknown_entry:  # Unknown entry key branch.
                # Report unknown entry keys.
                raise ValueError("unknown preflight loader count key(s): " + ", ".join(sorted(unknown_entry)))  # Unknown loader entry keys.
    # Validate simple map sections are mappings when present.
    for section in ("json_key_present", "json_exists", "feature_counts", "estimator_files_exist"):  # Simple map sections.
        # Check only sections supplied by the caller.
        if section in payload and not isinstance(payload[section], dict):  # Map shape guard.
            # Reject non-mapping sections.
            raise ValueError(f"preflight {section} section must be an object")  # Invalid map section type.
    # Validate scalar field types when present.
    if "X_nbytes" in payload and (isinstance(payload["X_nbytes"], bool) or not isinstance(payload["X_nbytes"], int) or payload["X_nbytes"] < 0):  # X_nbytes guard.
        # Reject negative or non-integer byte counts.
        raise ValueError("preflight X_nbytes must be a non-negative integer")  # Invalid X_nbytes.
    # Validate the elapsed-seconds scalar.
    if "seconds" in payload and (isinstance(payload["seconds"], bool) or not isinstance(payload["seconds"], (int, float)) or payload["seconds"] < 0):  # Seconds guard.
        # Reject negative or non-numeric durations.
        raise ValueError("preflight seconds must be a non-negative number")  # Invalid seconds.
    # Validate boolean scalar flags.
    for flag in ("raw_json_exists",):  # Boolean scalar fields.
        # Check supplied flags only.
        if flag in payload and not isinstance(payload[flag], bool):  # Boolean guard.
            # Reject non-boolean flags.
            raise ValueError(f"preflight {flag} must be a boolean")  # Invalid boolean flag.
    # Return None when the payload passes all whitelist checks.
    return None  # Valid preflight payload.


# Collect a whitelisted preflight report without fitting, loading estimators, or writing files.
def run_preflight(provider, repo_root):  # Return one JSON-serialisable preflight report dict.
    # Start the elapsed timer at the very beginning of collection.
    start = time.perf_counter()  # Monotonic start seconds.
    # Resolve the caller repository root once.
    root = Path(repo_root)  # Repository root for all paths.
    # Collect JSON existence and required key-presence booleans.
    json_specs = provider.json_specs()  # Relative path to required key paths.
    # Initialise the two JSON maps in spec order.
    json_exists = {}  # Relative path to file existence boolean.
    # Initialise required-key presence map.
    json_key_present = {}  # Relative path to all required keys present boolean.
    # Walk every configured JSON path.
    for rel_path, spec in json_specs.items():  # Cover all recorded JSON files.
        # Normalise the relative path text for stable report keys.
        key = str(rel_path).replace("\\", "/")  # POSIX-style relative path.
        # Resolve the file under the repository root.
        path = _resolve_provider_path(root, rel_path)  # Recorded JSON path.
        # Record plain file existence boolean.
        json_exists[key] = bool(path.is_file())  # JSON file exists.
        # Record plain required-key presence boolean without raising.
        json_key_present[key] = bool(_preflight_json_key_present(path, spec))  # JSON keys present.
    # Read recorded split counts for equality flags.
    recorded_counts = provider.recorded_counts()  # Recorded row/positive counts.
    # Initialise loader count map.
    loader_counts = {}  # Split key to observed counts and equality flag.
    # Initialise total feature-matrix byte count.
    x_nbytes = 0  # Sum of loaded X bytes across all splits.
    # Load the Model A split through the provider to record loader counts and alignment data.
    X_a_train, y_a_train, X_a_val, y_a_val, a_val_events, _a_windows = provider.model_a_split()  # Model A frozen split.
    # Record Model A train counts.
    _preflight_record_loader_count(loader_counts, recorded_counts, "model_a_train", y_a_train)  # Model A train count.
    # Record Model A validation counts.
    _preflight_record_loader_count(loader_counts, recorded_counts, "model_a_validation", y_a_val)  # Model A validation count.
    # Add Model A feature-matrix bytes.
    x_nbytes += _matrix_nbytes(X_a_train) + _matrix_nbytes(X_a_val)  # Model A X bytes.
    # Keep validation event/label arrays for the reference alignment flag.
    val_events = np.asarray(a_val_events)  # Model A validation event keys.
    # Keep integer validation labels for alignment.
    val_labels = np.asarray(y_a_val)  # Model A validation labels.
    # Load the Model B train split through the provider.
    X_b, y_b, _b_windows, _b_history = provider.model_b_train()  # Model B frozen train split.
    # Record Model B train counts.
    _preflight_record_loader_count(loader_counts, recorded_counts, "model_b_train", y_b)  # Model B train count.
    # Add Model B feature-matrix bytes.
    x_nbytes += _matrix_nbytes(X_b)  # Model B X bytes.
    # Load each IEEE-CIS configuration split in frozen order without retaining earlier configs.
    for config in _IEEE_CONFIGS:  # Cover all three IEEE configurations.
        # Load one configuration split through the provider.
        X_i_train, y_i_train, X_i_val, y_i_val, _i_events, _i_windows = provider.ieee_split(config)  # IEEE frozen split.
        # Record IEEE train counts under the configuration key.
        _preflight_record_loader_count(loader_counts, recorded_counts, f"ieee_{config}_train", y_i_train)  # IEEE train count.
        # Record IEEE validation counts under the configuration key.
        _preflight_record_loader_count(loader_counts, recorded_counts, f"ieee_{config}_validation", y_i_val)  # IEEE validation count.
        # Add IEEE feature-matrix bytes.
        x_nbytes += _matrix_nbytes(X_i_train) + _matrix_nbytes(X_i_val)  # IEEE X bytes.
        # Drop local IEEE references before loading the next configuration.
        del X_i_train, y_i_train, X_i_val, y_i_val, _i_events, _i_windows  # Release current config locals.
    # Read all frozen feature lists from the provider.
    feature_lists = provider.feature_lists()  # Estimator id to frozen feature list.
    # Build feature-count booleans for all five dataset/configuration scopes.
    feature_counts = {  # Scope to boolean feature-count equality.
        "model_a": bool(_preflight_feature_scope_ok(feature_lists, ("model_a_logistic", "model_a_xgboost", "model_a_isolation_forest"), _PREFLIGHT_FEATURE_EXPECTATIONS["model_a"])),  # Model A count.
        "model_b": bool(_preflight_feature_scope_ok(feature_lists, ("model_b_logistic", "model_b_xgboost", "model_b_isolation_forest"), _PREFLIGHT_FEATURE_EXPECTATIONS["model_b"])),  # Model B count.
    }  # Finish Model A/B feature booleans.
    # Add IEEE feature-count booleans per configuration.
    for config in _IEEE_CONFIGS:  # Cover all IEEE configurations.
        # Build the three estimator ids for this configuration.
        estimator_ids = tuple(f"ieee_{config}_{estimator}" for estimator in ("logistic", "xgboost", "isolation_forest"))  # Frozen IEEE ids.
        # Store the boolean feature-count check under the configuration scope key.
        feature_counts[f"ieee_{config}"] = bool(_preflight_feature_scope_ok(feature_lists, estimator_ids, _PREFLIGHT_FEATURE_EXPECTATIONS[f"ieee_{config}"]))  # IEEE config count.
    # Collect read-only metadata for the single allowed reference npz.
    npz_info = _preflight_npz_info(root, provider.reference_npz(), val_events, val_labels)  # Npz metadata only.
    # Check estimator file existence only, never loading saved estimators.
    estimator_paths = provider.estimator_paths()  # Estimator id to relative path.
    # Initialise estimator existence map in frozen estimator order.
    estimator_files_exist = {}  # Estimator id to file-existence boolean.
    # Walk every estimator path.
    for estimator_id, rel_path in estimator_paths.items():  # Cover all frozen estimator files.
        # Resolve the path under the repository root.
        path = _resolve_provider_path(root, rel_path)  # Estimator file path.
        # Record plain file-existence boolean without joblib.load.
        estimator_files_exist[str(estimator_id)] = bool(path.is_file())  # Estimator exists.
    # Record whether the aggregate raw JSON already exists without writing it.
    raw_json_exists = bool((root / _RAW_JSON_REL).is_file())  # Preflight writes no raw JSON.
    # Compute non-negative elapsed seconds as a plain float.
    seconds = float(max(0.0, time.perf_counter() - start))  # Elapsed collection time.
    # Assemble the whitelisted preflight report.
    report = {  # Preflight report with whitelisted keys only.
        "json_key_present": json_key_present,  # JSON key presence map.
        "json_exists": json_exists,  # JSON existence map.
        "loader_counts": loader_counts,  # Loader row/positive counts and equality flags.
        "feature_counts": feature_counts,  # Feature-count booleans.
        "npz": npz_info,  # Npz metadata without PR-AUC.
        "estimator_files_exist": estimator_files_exist,  # Estimator existence map.
        "X_nbytes": int(x_nbytes),  # Total loaded X bytes.
        "seconds": seconds,  # Elapsed seconds.
        "raw_json_exists": raw_json_exists,  # Existing raw JSON flag.
    }  # Finish preflight report.
    # Validate the report before returning so forbidden keys cannot escape.
    validate_preflight_output(report)  # Whitelist self-check.
    # Return the completed preflight report.
    return report  # JSON-serialisable preflight report.


# Capture git status and reject a dirty working tree except for README.md.
def _assert_clean_tree_except_readme(root):  # Raise RuntimeError when any non-README path is dirty.
    # Run git status porcelain in the supplied repository root.
    completed = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, check=False)  # Git status command.
    # Require a successful git status invocation.
    if completed.returncode != 0:  # Git failure guard.
        # Report the failed status command without continuing to a real run.
        raise RuntimeError("git status failed: " + str(completed.stderr or "").strip())  # Git status failure.
    # Read porcelain status lines.
    status_text = completed.stdout or ""  # Porcelain output text.
    # Collect every dirty line that is not README.md.
    dirty_lines = []  # Non-README dirty status entries.
    # Walk each non-empty status line.
    for line in status_text.splitlines():  # Cover every dirty entry.
        # Skip blank lines.
        if not line.strip():  # Blank line guard.
            # Ignore blank lines.
            continue  # Next status line.
        # Allow exactly modified README.md and untracked/modified v1, v2, or A7b raw/null docs outputs.
        if line == " M README.md":  # Permitted README-only modification.
            # Ignore the exact README.md dirty line.
            continue  # Next status line.
        # Allow v1, v2, and A7b aggregate/documentation outputs in untracked or modified state.
        if line in ("?? docs/trust-audit-raw.json", " M docs/trust-audit-raw.json", "?? docs/trust-audit-v2-raw.json", " M docs/trust-audit-v2-raw.json", "?? docs/trust-audit-null-raw.json", " M docs/trust-audit-null-raw.json", "?? docs/trust-audit-null.md", " M docs/trust-audit-null.md"):  # Permitted output states.
            # Ignore pre-run aggregate raw JSON or null-document dirtiness.
            continue  # Next status line.
        # Record every other dirty path.
        dirty_lines.append(line)  # Non-whitelisted dirty entry.
    # Refuse the real run when any non-whitelisted line is dirty.
    if dirty_lines:  # Dirty-tree guard.
        # Report the dirty entries without running git or provider work.
        raise RuntimeError("working tree must be clean except README.md and permitted raw JSON outputs: " + "; ".join(dirty_lines))  # Dirty tree refusal.


# Read the current git HEAD commit in the supplied repository root.
def _git_head(root):  # Return the trimmed HEAD commit string.
    # Run git rev-parse HEAD in the supplied repository root.
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, check=False)  # Git HEAD command.
    # Require a successful HEAD lookup.
    if completed.returncode != 0:  # Git failure guard.
        # Report the failed HEAD command without continuing.
        raise RuntimeError("git rev-parse HEAD failed: " + str(completed.stderr or "").strip())  # HEAD lookup failure.
    # Trim the commit hash text.
    head = (completed.stdout or "").strip()  # Current git HEAD.
    # Require a non-empty commit hash.
    if not head:  # Empty HEAD guard.
        # Refuse to record an empty HEAD.
        raise RuntimeError("git rev-parse HEAD returned an empty commit")  # Missing HEAD.
    # Return the trimmed commit hash.
    return head  # Current HEAD string.


# Record the current git HEAD in a permitted aggregate raw JSON path before running checks.
def _record_git_head(root, head, raw_rel_path=_RAW_JSON_REL):  # Write only a permitted aggregate raw JSON path.
    # Resolve the permitted raw JSON path under the caller root.
    target = Path(root) / str(raw_rel_path).replace("\\", "/")  # Aggregate raw JSON path.
    # Start from an existing aggregate object when present, otherwise a fresh dict.
    raw = _load_or_init_raw(target) if target.exists() else {}  # Resume or fresh raw object.
    # Store the frozen HEAD commit string.
    raw["git_head"] = str(head)  # Git HEAD record.
    # Persist through the permitted output writer so the v1 or v2 path is validated.
    write_raw_json(raw_rel_path, raw, root)  # Write pre-run HEAD record to the selected raw path.


# Run the guarded A7b one-shot null scorer on the same Model B OOF input as Audit 1a.
def _check_null(provider):  # Return the extended null distribution or an INCONCLUSIVE mismatch row.
    # Load and validate the Model B split through the same helper used by the Model B OOF checks.
    split, mismatch_reason = _model_b_split_for_audit3(provider)  # Model B split and validation reason.
    # Stop without scoring when recorded history or count fields do not match.
    if mismatch_reason:  # Mismatch branch.
        # Return an INCONCLUSIVE record without invoking the null scorer.
        return {"status": _INCONCLUSIVE, "reason": mismatch_reason}  # No-score mismatch record.
    # Unpack the four Model B train items exactly as Audit 1a does.
    X, y, windows, history_excluded = split  # Model B split items.
    # Refuse any test-window label before null scoring.
    assert_no_test_rows(windows)  # Section 5 no-test guard.
    # Run the single 200-draw null distribution on the unchanged Model B input.
    return null_oof_distribution(X, y)  # Extended A7b null result.


# Run the guarded one-shot A7b null aggregate and write the permitted null raw JSON.
def _run_null_once(provider, repo_root, raw_rel_path=_NULL_RAW_JSON_REL):  # Return the written raw aggregate dict.
    # Refuse any non-permitted output path before reading or writing anything.
    assert_output_allowed(raw_rel_path)  # Permitted output guard.
    # Resolve the caller repository root once.
    root = Path(repo_root)  # Repository root for output resolution.
    # Build the aggregate target path under the caller root.
    target = _resolve_provider_path(root, raw_rel_path)  # Null raw output path.
    # Load an existing raw record so a pre-recorded git_head is preserved.
    raw = _load_or_init_raw(target)  # Resume or fresh raw object.
    # Record frozen-file and model SHA-256 hashes before null scoring.
    raw["hash_before"] = _check_hashes(provider, root)  # Pre-run hashes.
    # Run the A7b null check exactly once.
    raw["null"] = _check_null(provider)  # Extended null result.
    # Record frozen-file and model SHA-256 hashes after null scoring.
    raw["hash_after"] = _check_hashes(provider, root)  # Post-run hashes.
    # Compare before/after hashes through the frozen hash guard.
    raw["hash_guard"] = _check_hash_guard(raw)  # Hash preservation status.
    # Persist the aggregate raw JSON through the single allowed writer.
    write_raw_json(raw_rel_path, raw, root)  # Only allowed aggregate output write.
    # Return the completed null raw aggregate object.
    return raw  # Null raw aggregate dict.


# Run the guarded one-shot null scorer after clean-tree, HEAD, and provider wiring.
def _run_guarded_null_run():  # Return 0 after writing the null raw aggregate.
    # Read the repository root at call time so tests can patch REPO_ROOT.
    root = Path(REPO_ROOT)  # Current repository root.
    # Require a clean tree except permitted outputs before any provider work.
    _assert_clean_tree_except_readme(root)  # Clean-tree guard.
    # Capture the current commit hash before running null scoring.
    head = _git_head(root)  # Current git HEAD.
    # Record the commit hash in the null raw JSON path before the one-shot run.
    _record_git_head(root, head, raw_rel_path=_NULL_RAW_JSON_REL)  # Pre-run HEAD record.
    # Build the real provider bound to the repository root.
    provider = RealProvider(root)  # A3c-2 real provider.
    # Run the one-shot null aggregate on the permitted null raw path.
    _run_null_once(provider, root, raw_rel_path=_NULL_RAW_JSON_REL)  # Single real null run.
    # Return a successful CLI exit code.
    return 0  # Guarded null run completed.


# Run the guarded single real audit after git clean checks and HEAD recording.
def _run_guarded_real_run(raw_rel_path=_RAW_JSON_REL):  # Return 0 after run_all completes on the selected raw path.
    # Read the repository root at call time so tests can patch REPO_ROOT.
    root = Path(REPO_ROOT)  # Current repository root.
    # Require a clean tree except permitted raw outputs before any provider work.
    _assert_clean_tree_except_readme(root)  # Clean-tree guard.
    # Capture the current commit hash before running checks.
    head = _git_head(root)  # Current git HEAD.
    # Record the commit hash in the selected raw JSON path before run_all starts.
    _record_git_head(root, head, raw_rel_path=raw_rel_path)  # Pre-run HEAD record.
    # Build the real provider bound to the repository root.
    provider = RealProvider(root)  # A3c-2 real provider.
    # Keep the default v1 call shape for existing callers and record the selected path for v2.
    if raw_rel_path == _RAW_JSON_REL:  # Default v1 branch.
        # Run all checks through the existing resume-aware runner with its default path.
        run_all(provider, root)  # Single real v1 audit run.
    # Handle the declared v2 output path explicitly.
    else:  # A6 v2 branch.
        # Run all checks with the selected permitted v2 raw aggregate path.
        run_all(provider, root, raw_rel_path=raw_rel_path)  # Single real v2 audit run.
    # Return a successful CLI exit code.
    return 0  # Guarded run completed.


# Run the preflight mode and print exactly one JSON object without writing any file.
def _run_preflight_cli():  # Return 0 after printing one whitelisted JSON line.
    # Build the real provider bound to the repository root.
    provider = RealProvider(REPO_ROOT)  # A3c-2 real provider.
    # Collect the whitelisted preflight report.
    report = run_preflight(provider, REPO_ROOT)  # Preflight collection only.
    # Re-validate before printing so forbidden keys cannot reach stdout.
    validate_preflight_output(report)  # Whitelist output check.
    # Print exactly one JSON line to stdout.
    print(json.dumps(report, allow_nan=False))  # Single preflight JSON line.
    # Return a successful CLI exit code.
    return 0  # Preflight completed.


# Run the dry-run mode in a TemporaryDirectory and print a compact status summary.
def _run_dry_run():  # Return 0 after printing the summary.
    # Create a temporary repository root for the toy provider.
    with tempfile.TemporaryDirectory() as tmp:  # Disposable dry-run root.
        # Build the self-contained dry-run toy provider.
        provider = _DryRunProvider(tmp)  # Toy provider for dry run.
        # Run all checks in the temporary root.
        raw = run_all(provider, tmp)  # Full toy dry run.
        # Print a summary line for the operator.
        print("trust audit dry-run summary:")  # Summary header.
        # Print each per-audit status.
        for audit_name, status in raw["audit_status"].items():  # Walk per-audit statuses.
            # Print one audit status line.
            print(f"  {audit_name}: {status}")  # Audit status line.
    # Return zero for a completed dry run.
    return 0  # Successful dry run.


# Parse CLI arguments and dispatch to preflight, dry-run, or the guarded real run.
def main(argv=None):  # Return main exit code or raise for invalid guarded invocations.
    # Build the CLI parser.
    parser = argparse.ArgumentParser(description="Trust audit runner (A3c-2 provider and preflight)")  # CLI parser.
    # Add the preflight metadata flag.
    parser.add_argument("--preflight", action="store_true", help="print one whitelisted metadata JSON without fitting or writing files")  # Preflight flag.
    # Add the dry-run flag.
    parser.add_argument("--dry-run", action="store_true", help="build a toy provider in a temp repo_root and print a summary")  # Dry-run flag.
    # Add the run flag.
    parser.add_argument("--run", action="store_true", help="run the single real audit after clean-tree and confirmation guards")  # Run flag.
    # Add the required confirmation flag for --run.
    parser.add_argument("--confirm-single-run", action="store_true", help="confirm the single A3 run")  # Run confirmation flag.
    # Add the A6 v2 raw-output selection flag for --run.
    parser.add_argument("--v2", action="store_true", help="record the run in docs/trust-audit-v2-raw.json")  # A6 v2 output flag.
    # Add the A7b one-shot null-scorer flag.
    parser.add_argument("--null", action="store_true", help="run the one-shot Model B OOF null scorer after confirmation and clean-tree guards")  # A7b null-scorer flag.
    # Parse the supplied argv list.
    args = parser.parse_args(argv)  # Parsed CLI options.
    # Handle explicit preflight mode first so it writes nothing.
    if args.preflight:  # Preflight branch.
        # Collect and print one whitelisted JSON object.
        return _run_preflight_cli()  # Preflight exit code.
    # Handle explicit dry-run mode next.
    if args.dry_run:  # Dry-run branch.
        # Run the toy dry run and return its exit code.
        return _run_dry_run()  # Toy dry-run result.
    # Handle explicit null-scorer mode with its own confirmation guard.
    if args.null:  # Null-scorer branch.
        # Require --confirm-single-run before any git or provider work.
        if not args.confirm_single_run:  # Missing-confirmation branch.
            # Raise an explicit ValueError for the missing confirmation.
            raise ValueError("--null requires --confirm-single-run")  # Missing confirmation.
        # Reject ambiguous combinations with the other real-run flags.
        if args.run or args.v2:  # Conflicting-mode branch.
            # Raise an explicit ValueError for the conflicting flags.
            raise ValueError("--null cannot be combined with --run or --v2")  # Conflicting flags.
        # Run the guarded one-shot null-scorer path.
        return _run_guarded_null_run()  # Guarded null run exit code.
    # Handle explicit run mode.
    if args.run:  # Run branch.
        # Require --confirm-single-run before any git or provider work.
        if not args.confirm_single_run:  # Missing-confirmation branch.
            # Raise an explicit ValueError for the missing confirmation.
            raise ValueError("--run requires --confirm-single-run")  # Missing confirmation.
        # Select the A6 v2 raw output path when the --v2 flag is supplied.
        raw_rel_path = _V2_RAW_JSON_REL if args.v2 else _RAW_JSON_REL  # Selected permitted raw path.
        # Run the guarded single real audit on the selected raw path.
        return _run_guarded_real_run(raw_rel_path=raw_rel_path)  # Guarded run exit code.
    # Reject an invocation with neither mode.
    parser.error("choose --preflight, --dry-run, or --run")  # No-mode usage error.


# Run the CLI only when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the CLI entry point.
    main()  # CLI invocation.
