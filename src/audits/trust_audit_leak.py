# Purpose: Implement Audit 1b forbidden-name/estimator plumbing and Audit 1c split/existing-test plumbing for the frozen trust-audit protocol (sections 2, 5, 6, 11.4, 12).
# Inputs: Caller-supplied feature-name lists, toy/frozen estimator joblib paths, frozen split constants from existing config modules, and explicit unittest argv lists only; no test rows or score arrays are opened.
# Outputs: Per-check status dicts, 15-estimator Audit 1b results with aggregate overall status, split-contract results, existing-test subprocess results, and recorded K3 descriptive evidence.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_leak -v
# Used by: A3b-2 red/green verification and the A3 trust-audit runner; A3b-2 tests use toy tempfile estimators and fake commands only.

# Use copy to return a fresh copy of the descriptive K3 constant without caller mutation.
import copy  # Standard-library deep-copy helper.
# Use re to parse unittest Ran N tests and OK lines.
import re  # Standard-library regular-expression parser.
# Use subprocess to run caller-supplied unittest commands and capture output.
import subprocess  # Standard-library subprocess runner.
# Use sys to resolve the current interpreter for the A3-0 test commands.
import sys  # Standard-library interpreter path lookup.
# Use joblib to load saved estimators for read-only feature_names_in_ inspection.
import joblib  # Repository estimator serialization dependency.
# Import the pure section 1 status aggregator and forbidden-name matcher from A2a.
from src.audits.trust_audit_core import aggregate_status, forbidden_hits  # Reuse the tested pure helpers.
# Import the section 2 window guards from A2b.
from src.audits.trust_audit_guards import ieee_window, model_window  # Reuse the tested split guards.

# Freeze the three allowed status strings from section 1.
_PASS = "PASS"  # Every required check completed and passed.
# Freeze the failure status string.
_FAIL = "FAIL"  # At least one evaluable required check failed.
# Freeze the inconclusive status string.
_INCONCLUSIVE = "INCONCLUSIVE"  # No check failed but an operand or check is missing/undefined.

# Freeze the 18 Model A/B exact forbidden names copied from docs/trust-audit-spec.md:77 (section 2 1b).
MODEL_AB_EXACT_NAMES = frozenset(  # Exact case-sensitive forbidden names for Model A and Model B.
    {  # Start the Model A/B exact-name set.
        "event_sequence",  # Join key is not a model feature.
        "label",  # Target label column.
        "step",  # Time-step column.
        "window",  # Split-window column.
        "isFraud",  # Target indicator column.
        "isFlaggedFraud",  # Fraud-flag indicator column.
        "isATO",  # ATO indicator column.
        "ato_scenario",  # ATO scenario audit column.
        "dataset_source",  # Dataset provenance column.
        "account_compromised",  # Compromise audit column.
        "ato_signals",  # ATO signal audit column.
        "nameOrig",  # Raw sender identifier column.
        "nameDest",  # Raw recipient identifier column.
        "oldbalanceOrg",  # Pre-transaction origin balance column.
        "newbalanceOrig",  # Post-transaction origin balance column.
        "oldbalanceDest",  # Pre-transaction destination balance column.
        "newbalanceDest",  # Post-transaction destination balance column.
        "recipient_kind",  # F7a audit recipient-kind column.
    }  # Finish the Model A/B exact-name set.
)  # Finish the Model A/B exact forbidden names.

# Freeze the four Model A/B target-like substrings copied from docs/trust-audit-spec.md:78 (section 2 1b).
MODEL_AB_SUBSTRINGS = ("label", "fraud", "ato", "target")  # Case-insensitive target-like tokens.

# Freeze the 20 IEEE-CIS exact forbidden names copied from docs/trust-audit-spec.md:79 (section 2 1b).
IEEE_CIS_EXACT_NAMES = frozenset(  # Exact case-sensitive forbidden names for IEEE-CIS.
    {  # Start the IEEE-CIS exact-name set.
        "isFraud",  # Target label column.
        "isFlaggedFraud",  # Fraud-flag column.
        "TransactionID",  # Transaction identifier column.
        "TransactionDT",  # Raw timestamp column used for splitting.
        "event_sequence",  # Ordering/join key column.
        "card1",  # Raw card field.
        "card2",  # Raw card field.
        "card3",  # Raw card field.
        "card4",  # Raw card field.
        "card5",  # Raw card field.
        "card6",  # Raw card field.
        "addr1",  # Raw address field.
        "DeviceInfo",  # Raw device field.
        "DeviceType",  # Raw device type field.
        "id_30",  # Raw id-prefixed field.
        "id_31",  # Raw id-prefixed field.
        "id_33",  # Raw id-prefixed field.
        "label",  # Target label column.
        "window",  # Split-window column.
        "step",  # Derived hour-bucket column.
    }  # Finish the IEEE-CIS exact-name set.
)  # Finish the IEEE-CIS exact forbidden names.

# Freeze the six IEEE-CIS target-like substrings copied from docs/trust-audit-spec.md:79 (section 2 1b).
IEEE_CIS_SUBSTRINGS = ("fraud", "target", "label", "is_", "ground_truth", "outcome")  # Case-insensitive tokens.

# Freeze the IEEE-CIS id_ prefix copied from docs/trust-audit-spec.md:79 (section 2 1b).
IEEE_CIS_ID_PREFIX = "id_"  # Reject any id_* feature name.

# Map all 15 frozen estimator ids to their forbidden-set kind and feature count from docs/trust-audit-spec.md:25-33,232.
ESTIMATOR_SPECS = {  # Canonical estimator scope for Audit 1b.
    "model_a_logistic": {"kind": "model_ab", "expected_count": 27},  # Model A logistic.
    "model_a_xgboost": {"kind": "model_ab", "expected_count": 27},  # Model A XGBoost.
    "model_a_isolation_forest": {"kind": "model_ab", "expected_count": 27},  # Model A isolation forest.
    "model_b_logistic": {"kind": "model_ab", "expected_count": 35},  # Model B logistic.
    "model_b_xgboost": {"kind": "model_ab", "expected_count": 35},  # Model B XGBoost.
    "model_b_isolation_forest": {"kind": "model_ab", "expected_count": 35},  # Model B isolation forest.
    "ieee_primary_logistic": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS primary logistic.
    "ieee_primary_xgboost": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS primary XGBoost.
    "ieee_primary_isolation_forest": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS primary isolation forest.
    "ieee_sensitivity_c_logistic": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS sensitivity_c XGBoost.
    "ieee_sensitivity_c_isolation_forest": {"kind": "ieee_cis", "expected_count": 66},  # IEEE-CIS sensitivity_c isolation forest.
    "ieee_secondary_vendor_logistic": {"kind": "ieee_cis", "expected_count": 441},  # IEEE-CIS secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost": {"kind": "ieee_cis", "expected_count": 441},  # IEEE-CIS secondary_vendor XGBoost.
    "ieee_secondary_vendor_isolation_forest": {"kind": "ieee_cis", "expected_count": 441},  # IEEE-CIS secondary_vendor isolation forest.
}  # Finish the 15-estimator scope map.

# Expose the expected count table by estimator id for callers and reports.
ESTIMATOR_FEATURE_COUNTS = {  # Estimator id to expected feature count.
    estimator_id: spec["expected_count"] for estimator_id, spec in ESTIMATOR_SPECS.items()  # Extract frozen counts.
}  # Finish the estimator feature-count map.

# Freeze the five exact T1-T5 unittest targets named in docs/trust-audit-spec.md:89.
_T1_T5_TESTS = (  # Five required features-engine tests.
    "tests.test_features_engine.FeatureEngineTests.test_t1_append_future_does_not_change_earlier_rows",  # T1.
    "tests.test_features_engine.FeatureEngineTests.test_t2_batch_equals_stream",  # T2.
    "tests.test_features_engine.FeatureEngineTests.test_t3_hand_computed_fixture",  # T3.
    "tests.test_features_engine.FeatureEngineTests.test_t4_no_label_or_audit_columns",  # T4.
    "tests.test_features_engine.FeatureEngineTests.test_t5_same_step_order",  # T5.
)  # Finish the T1-T5 target list.

# Freeze the four IEEE-CIS append-future and same-step/order tests named in docs/trust-audit-spec.md:89.
_IEEE_SUBSET_TESTS = (  # Four required IEEE-CIS fixture/order tests.
    "tests.test_ieee_cis_features.StateEngineTests.test_t1_append_future",  # Append-future fixture.
    "tests.test_ieee_cis_features.StateEngineTests.test_t2_same_step_shuffle",  # Same-step shuffle fixture.
    "tests.test_ieee_cis_features.StateEngineTests.test_t6_unsorted_input_raises",  # Unsorted-order guard.
    "tests.test_ieee_cis_features.EventOrderTests.test_assign_event_order_is_order_stable",  # Order-stability helper.
)  # Finish the IEEE-CIS subset list.

# Freeze the three A3-0 existing-test commands with exact expected test counts.
A3_0_COMMANDS = (  # Commands run only by the A3 runner after A3b-2 toy tests pass.
    (sys.executable, "-m", "unittest", *_T1_T5_TESTS, "-v"),  # T1-T5 expects five tests.
    (sys.executable, "-m", "unittest", *_IEEE_SUBSET_TESTS, "-v"),  # IEEE subset expects four tests.
    (sys.executable, "-m", "unittest", "tests.test_streaming_equivalence", "-v"),  # Streaming expects five tests.
)  # Finish the three existing-test commands.

# Freeze the expected test counts matching A3_0_COMMANDS order.
A3_0_EXPECTED_COUNTS = (5, 4, 5)  # T1-T5, IEEE subset, streaming counts.

# Regex for unittest's Ran N test(s) in X.XXXs summary line.
_TEST_COUNT_RE = re.compile(r"Ran (\d+) tests? in [0-9.]+s")  # Parse the reported test count.
# Regex for a standalone unittest OK status line, including OK (skipped=...).
_OK_LINE_RE = re.compile(r"(?m)^OK(?:\s*\(.*\))?\s*$")  # Require the OK token line.
# Regex for a standalone unittest FAILED status line.
_FAILED_LINE_RE = re.compile(r"(?m)^FAILED(?:\s*\(.*\))?\s*$")  # Detect explicit failure status.

# Freeze the descriptive recorded K3 fake-broker evidence from docs/kafka-equivalence-results.md.
RECORDED_K3_EVIDENCE = {  # Descriptive recorded evidence only; never rerun the fake-broker replay.
    "source": "docs/kafka-equivalence-results.md",  # Recorded source document.
    "citations": {  # Exact source line ranges for each recorded claim.
        "coverage": "docs/kafka-equivalence-results.md:13-18",  # Steps 1-200 coverage record.
        "feature_diffs": "docs/kafka-equivalence-results.md:22-94",  # Zero max-abs-diff tables.
        "nan_flag_checks": "docs/kafka-equivalence-results.md:98-105",  # Zero NaN/flag mismatch table.
        "sha256": "docs/kafka-equivalence-results.md:122-123",  # Before/after model SHA-256 table.
        "limits": "docs/kafka-equivalence-results.md:127-130",  # Fake-broker and scope limits.
    },  # Finish line citations.
    "steps": "1-200",  # Recorded replay coverage only.
    "all_feature_max_abs_diff": 0.0,  # Recorded every-feature max abs difference.
    "model_a_feature_max_abs_diff": 0.0,  # Recorded Model A feature max abs difference.
    "model_b_feature_max_abs_diff": 0.0,  # Recorded Model B feature max abs difference.
    "nan_mismatches": 0,  # Recorded zero NaN-position mismatches for both models.
    "flag_mismatches": 0,  # Recorded zero flag mismatches for both models.
    "per_event_flag_mismatches": 0,  # Recorded zero per-event flag mismatches.
    "sha256_before_after": {  # Recorded unchanged model SHA-256 values from lines 122-123.
        "models/model_a/final_xgboost.joblib": "CDD16FEDEF2E7B9E076F8DD43949B35060650598877A5B0A6163B22490973C09",  # Model A hash.
        "models/model_b/final_logistic.joblib": "617E70BFEFC00608F0CEEF8362CBD78B7842EBE22077D65C82AE2623D59175F2",  # Model B hash.
    },  # Finish recorded model hashes.
    "sha256_unchanged": True,  # Recorded hashes matched before and after.
    "descriptive_only": True,  # Evidence is reported only, not produced by this audit.
    "fake_broker_only": True,  # Recorded K3 used the in-memory fake broker.
    "real_kafka_broker": False,  # No real Kafka-broker run is claimed.
    "replay_rerun": False,  # Audit 1c must not rerun the replay.
}  # Finish the recorded K3 evidence constant.


# Normalize caller-supplied dataset/configuration kind names to the two frozen forbidden sets.
def _normalise_kind(kind):  # Return "model_ab" or "ieee_cis" or raise ValueError.
    # Normalize case, separators, and spaces for tolerant caller labels.
    text = str(kind).strip().lower().replace("-", "_").replace("/", "_").replace(" ", "_")  # Canonical token.
    # Collapse repeated underscores caused by mixed separators.
    while "__" in text:  # Loop until no doubled separator remains.
        text = text.replace("__", "_")  # Collapse one double underscore.
    # Treat Model A/B and generic model labels as the Model A/B forbidden set.
    if text in {"model", "models", "model_a", "model_b", "model_ab", "model_a_b", "model_a_and_b"} or text.startswith("model_a") or text.startswith("model_b"):  # Model A/B alias check.
        return "model_ab"  # Model A/B forbidden set.
    # Treat IEEE-CIS labels and configuration names as the IEEE-CIS forbidden set.
    if text in {"ieee", "ieee_cis", "primary", "sensitivity_c", "secondary_vendor"} or text.startswith("ieee"):  # IEEE-CIS alias check.
        return "ieee_cis"  # IEEE-CIS forbidden set.
    # Reject unknown kinds rather than silently skipping a forbidden-name check.
    raise ValueError(f"unknown forbidden-name kind: {kind}")  # Unknown kind error.


# Apply section 2 1b forbidden-name rules to a caller-supplied list of feature names.
def check_feature_names(names, kind):  # Return forbidden hits and PASS/FAIL status.
    # Resolve which frozen forbidden set applies to this caller kind.
    kind_key = _normalise_kind(kind)  # "model_ab" or "ieee_cis".
    # Materialize names once so any iterable can be matched safely.
    name_list = list(names)  # Preserve caller order for matching.
    # Apply the Model A/B rules when that kind was selected.
    if kind_key == "model_ab":  # Model A/B branch.
        # Reuse the A2a matcher with the section 2 1b exact names and substrings.
        hits = forbidden_hits(name_list, MODEL_AB_EXACT_NAMES, MODEL_AB_SUBSTRINGS)  # No id_ prefix rule.
    # Apply the IEEE-CIS rules for the other normalized kind.
    else:  # IEEE-CIS branch.
        # Reuse the A2a matcher with IEEE exact names, substrings, and id_ prefix.
        hits = forbidden_hits(name_list, IEEE_CIS_EXACT_NAMES, IEEE_CIS_SUBSTRINGS, id_prefix=IEEE_CIS_ID_PREFIX)  # Include prefix rule.
    # Any hit fails the zero-forbidden-columns requirement.
    status = _PASS if not hits else _FAIL  # PASS only when hits is empty.
    # Return the specified hits and status keys.
    return {"hits": hits, "status": status}  # Section 2 1b result shape.


# Load a saved estimator read-only and return its fitted feature_names_in_ without fitting or scoring.
def estimator_feature_names(path):  # Return status/names/reason dict.
    # Load the caller-supplied joblib path read-only and isolate load errors per section 12.4.
    try:  # Catch load/read errors for this check only.
        # Read the saved estimator exactly once.
        estimator = joblib.load(path)  # No fit, predict, decision_function, or score call.
    # Record any load failure as INCONCLUSIVE with exception class and message.
    except Exception as exc:  # Isolate load errors.
        # Return no names and the section 12.4 reason.
        return {  # Failure result.
            "feature_names": None,  # No names could be read.
            "names": None,  # Alias key for callers using names.
            "status": _INCONCLUSIVE,  # Load failure cannot establish PASS.
            "reason": f"{type(exc).__name__}: {exc}",  # Exception class and message.
        }  # Finish the load-failure result.
    # Read the fitted feature-name attribute without invoking any estimator method.
    raw_names = getattr(estimator, "feature_names_in_", None)  # Missing attribute becomes None.
    # A missing attribute cannot establish PASS under section 2 1b.
    if raw_names is None:  # Missing-feature_names_in_ branch.
        # Return INCONCLUSIVE with an explicit reason naming the missing attribute.
        return {  # Missing-attribute result.
            "feature_names": None,  # No names to inspect.
            "names": None,  # Alias key for callers using names.
            "status": _INCONCLUSIVE,  # Missing attribute is inconclusive.
            "reason": "estimator feature_names_in_ is missing",  # Explicit reason.
        }  # Finish the missing-attribute result.
    # Convert recorded names to plain strings for stable matching and reporting.
    try:  # Catch unreadable/non-iterable attribute edge cases.
        # Preserve the fitted order while normalizing numpy strings to Python strings.
        feature_names = [str(name) for name in raw_names]  # Read-only conversion.
    # Record a non-iterable attribute as INCONCLUSIVE rather than crashing.
    except Exception as exc:  # Isolate conversion error.
        # Return INCONCLUSIVE with exception details.
        return {  # Conversion-failure result.
            "feature_names": None,  # No usable names.
            "names": None,  # Alias key for callers using names.
            "status": _INCONCLUSIVE,  # Unreadable attribute cannot PASS.
            "reason": f"feature_names_in_ unreadable: {type(exc).__name__}: {exc}",  # Exception details.
        }  # Finish the conversion-failure result.
    # Return the recorded names with PASS because the read-only attribute read completed.
    return {  # Successful read result.
        "feature_names": feature_names,  # Ordered string names.
        "names": feature_names,  # Alias matching check_feature_names wording.
        "status": _PASS,  # Attribute read completed.
        "reason": None,  # No failure reason.
    }  # Finish the successful result.


# Evaluate forbidden names and count for one manifest/feature list or estimator name side.
def _evaluate_names_side(names, spec, side_label):  # Return per-side status dict.
    # Run the forbidden-name check using the estimator's frozen kind.
    name_check = check_feature_names(names, spec["kind"])  # Hits and status before count check.
    # Count the supplied names for the frozen feature-count assertion.
    count = len(list(names))  # Materialize once; caller values are already small lists.
    # Collect every evaluable failure reason for this side.
    reasons = []  # Failure reasons for this side.
    # Record forbidden-name hits when present.
    if name_check["hits"]:  # Any forbidden hit fails.
        reasons.append(f"{side_label} forbidden feature name hits: {name_check['hits']}")  # Name the hits.
    # Record a feature-count mismatch as a failure with both counts.
    if count != spec["expected_count"]:  # Frozen count assertion.
        reasons.append(f"{side_label} count mismatch: expected {spec['expected_count']}, got {count}")  # Cite counts.
    # A count mismatch or forbidden hit is FAIL; otherwise this side passes.
    status = _PASS if not reasons else _FAIL  # Both side checks must pass.
    # Return the side result for row reporting.
    return {  # Side result dict.
        "status": status,  # PASS or FAIL for this side.
        "hits": name_check["hits"],  # Forbidden hits found on this side.
        "count": count,  # Observed name count.
        "reason": "; ".join(reasons) if reasons else None,  # Combined failure reason or None.
    }  # Finish the side result.


# Read and check the manifest/feature list for one estimator id.
def _feature_list_side(feature_lists, estimator_id, spec):  # Return status dict for the list side.
    # A missing feature-list entry cannot establish PASS.
    if not isinstance(feature_lists, dict) or estimator_id not in feature_lists:  # Missing-side check.
        return {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "feature list missing"}  # Missing list.
    # Read the caller-supplied list or record value.
    value = feature_lists[estimator_id]  # List or optional dict wrapper.
    # Support an optional {"names": ...} or {"feature_names": ...} wrapper.
    if isinstance(value, dict):  # Wrapper branch.
        value = value.get("feature_names", value.get("names"))  # Extract names when wrapped.
    # A None value cannot establish PASS.
    if value is None:  # None-value check.
        return {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "feature list is null"}  # Null list.
    # Isolate invalid/non-list values as INCONCLUSIVE per section 12.4.
    try:  # Catch conversion errors.
        # Materialize the list before evaluation.
        names = list(value)  # Keep caller order.
    # Record invalid list values with their exception details.
    except Exception as exc:  # Conversion-error branch.
        return {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": f"{type(exc).__name__}: {exc}"}  # Unreadable list.
    # Evaluate both forbidden names and the frozen count.
    return _evaluate_names_side(names, spec, "feature list")  # Feature-list side result.


# Load and check the estimator feature_names_in_ side for one estimator id.
def _estimator_side(estimator_paths, estimator_id, spec):  # Return status dict for the estimator side.
    # A missing estimator path cannot establish PASS.
    if not isinstance(estimator_paths, dict) or estimator_id not in estimator_paths:  # Missing-path check.
        return {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "estimator path missing"}  # Missing path.
    # Read the caller-supplied path or optional record wrapper.
    value = estimator_paths[estimator_id]  # Path string, Path, or wrapper dict.
    # Support an optional {"path": ...} or {"estimator_path": ...} wrapper.
    if isinstance(value, dict):  # Wrapper branch.
        value = value.get("path", value.get("estimator_path"))  # Extract path when wrapped.
    # A None path cannot establish PASS.
    if value is None:  # None-path check.
        return {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "estimator path is null"}  # Null path.
    # Read the estimator's recorded feature names read-only.
    info = estimator_feature_names(value)  # No fit or score call.
    # A missing feature_names_in_ or load failure is INCONCLUSIVE with the reader's reason.
    if info["status"] != _PASS:  # Reader did not produce names.
        return {  # Inconclusive estimator side.
            "status": _INCONCLUSIVE,  # No names to evaluate.
            "hits": [],  # No forbidden hits evaluable.
            "count": None,  # No count evaluable.
            "reason": info["reason"],  # Preserve missing-attribute/load reason.
        }  # Finish the inconclusive side.
    # Evaluate the estimator names using the same forbidden set and frozen count.
    return _evaluate_names_side(info["feature_names"], spec, "estimator feature_names_in_")  # Estimator side result.


# Run Audit 1b across supplied estimator ids and aggregate statuses.
def run_audit_1b(feature_lists, estimator_paths):  # Return per-estimator rows plus overall status.
    # Prepare per-estimator rows in canonical frozen order.
    rows = {}  # Estimator id to Audit 1b row.
    # Collect component statuses for aggregate_status.
    statuses = []  # One status per reported estimator.
    # Collect every estimator id supplied on either side so neither side is silently omitted.
    provided_ids = set()  # Union of supplied map keys.
    # Add feature-list map keys when a mapping was supplied.
    if isinstance(feature_lists, dict):  # Feature-list mapping check.
        provided_ids.update(feature_lists.keys())  # Include feature-list estimator ids.
    # Add estimator-path map keys when a mapping was supplied.
    if isinstance(estimator_paths, dict):  # Estimator-path mapping check.
        provided_ids.update(estimator_paths.keys())  # Include estimator-path estimator ids.
    # Keep canonical frozen ids in scope order, then append any unknown supplied ids deterministically.
    ordered_ids = [item for item in ESTIMATOR_SPECS if item in provided_ids]  # Known ids in frozen order.
    # Add unknown supplied ids so no supplied key is silently dropped.
    ordered_ids.extend(sorted(item for item in provided_ids if item not in ESTIMATOR_SPECS))  # Unknown ids.
    # Walk every estimator id to report.
    for estimator_id in ordered_ids:  # Cover supplied estimators.
        # Resolve the frozen spec for unknown supplied ids so they report INCONCLUSIVE rather than crash.
        spec = ESTIMATOR_SPECS.get(estimator_id, {"kind": None, "expected_count": None})  # Known or placeholder spec.
        # Unknown ids cannot establish PASS because their frozen kind/count are undefined.
        if estimator_id not in ESTIMATOR_SPECS:  # Unknown-id branch.
            # Build an INCONCLUSIVE row with a clear unknown-id reason.
            row = {  # Unknown estimator row.
                "estimator_id": estimator_id,  # Supplied id.
                "kind": None,  # No frozen kind.
                "expected_count": None,  # No frozen count.
                "feature_list": {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "unknown estimator id"},  # Placeholder side.
                "estimator": {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": "unknown estimator id"},  # Placeholder side.
                "hits": [],  # No evaluable hits.
                "status": _INCONCLUSIVE,  # Unknown id cannot PASS.
                "reason": "unknown estimator id",  # Explicit unknown-id reason.
            }  # Finish unknown row.
            # Store and status-record the unknown row.
            rows[estimator_id] = row  # Preserve deterministic order.
            # Record INCONCLUSIVE for overall aggregation.
            statuses.append(_INCONCLUSIVE)  # Append inconclusive status.
            # Continue without a forbidden-name check for an unknown id.
            continue  # Unknown id has no frozen forbidden-set kind.
        # Isolate each estimator check per section 12.4.
        try:  # Catch unexpected per-estimator errors.
            # Check the manifest/feature list side.
            feature_side = _feature_list_side(feature_lists, estimator_id, spec)  # Manifest/list result.
            # Check the saved estimator feature_names_in_ side.
            estimator_side_result = _estimator_side(estimator_paths, estimator_id, spec)  # Estimator result.
            # Aggregate both side statuses with FAIL precedence.
            row_status = aggregate_status([feature_side["status"], estimator_side_result["status"]])  # Row status.
            # Combine any side reasons for reporting.
            reasons = []  # Row-level reasons.
            # Add the feature-list reason when present.
            if feature_side["reason"]:  # Feature-list failure/inconclusive reason.
                reasons.append(f"feature list: {feature_side['reason']}")  # Label the side.
            # Add the estimator reason when present.
            if estimator_side_result["reason"]:  # Estimator failure/inconclusive reason.
                reasons.append(f"estimator: {estimator_side_result['reason']}")  # Label the side.
            # Combine both side hits into a sorted unique list.
            hits = sorted(set(feature_side["hits"]) | set(estimator_side_result["hits"]))  # Union of hits.
            # Build the required row with raw checks and status.
            row = {  # One estimator report row.
                "estimator_id": estimator_id,  # Stable estimator id.
                "kind": spec["kind"],  # Forbidden-set kind.
                "expected_count": spec["expected_count"],  # Frozen feature count.
                "feature_list": feature_side,  # Manifest/feature-list side result.
                "estimator": estimator_side_result,  # Estimator feature_names_in_ side result.
                "hits": hits,  # Combined forbidden-name hits.
                "status": row_status,  # PASS/FAIL/INCONCLUSIVE for this estimator.
                "reason": "; ".join(reasons) if reasons else None,  # Combined reason or None.
            }  # Finish the row.
            # Store the row in canonical order.
            rows[estimator_id] = row  # Preserve order.
            # Record the row status for overall aggregation.
            statuses.append(row_status)  # Append status.
        # Record an unexpected exception as only this estimator's INCONCLUSIVE result.
        except Exception as exc:  # Section 12.4 isolation branch.
            # Build a minimal INCONCLUSIVE row with exception details.
            row = {  # Exception row.
                "estimator_id": estimator_id,  # Stable estimator id.
                "kind": spec["kind"],  # Forbidden-set kind.
                "expected_count": spec["expected_count"],  # Frozen feature count.
                "feature_list": {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": f"{type(exc).__name__}: {exc}"},  # Failure detail.
                "estimator": {"status": _INCONCLUSIVE, "hits": [], "count": None, "reason": f"{type(exc).__name__}: {exc}"},  # Failure detail.
                "hits": [],  # No evaluable hits.
                "status": _INCONCLUSIVE,  # Isolated exception is inconclusive.
                "reason": f"{type(exc).__name__}: {exc}",  # Exception class and message.
            }  # Finish exception row.
            # Store and status-record the isolated row.
            rows[estimator_id] = row  # Preserve order.
            # Record INCONCLUSIVE for overall aggregation.
            statuses.append(_INCONCLUSIVE)  # Append inconclusive status.
    # Aggregate all reported estimator statuses per section 1.
    overall = aggregate_status(statuses)  # FAIL dominates; PASS only all PASS.
    # Return all rows with overall and a status alias for convenience.
    return {"estimators": rows, "overall": overall, "status": overall}  # Section 2 1b result shape.


# Compare frozen IEEE-CIS/Model A split edges and shared hours to the recorded constants.
def check_split_contract():  # Return checks dict plus PASS/FAIL/INCONCLUSIVE.
    # Prepare the per-check boolean map.
    checks = {}  # Check name to boolean outcome.
    # Isolate any import/constant/check exception per section 12.4.
    try:  # Catch split-contract errors.
        # Import only the frozen IEEE-CIS timestamp-end constants (no data read at import).
        from src.models.ieee_cis.config import TRAIN_END_TRANSACTION_DT, VALIDATION_END_TRANSACTION_DT  # Frozen ends.
        # Import only the frozen Model A window dict (module top level reads no data).
        from src.models.step01_load_training_tables import MODEL_A_WINDOWS  # Frozen Model A windows.
        # Check the frozen IEEE train-start edge without reading rows.
        checks["ieee_train_start"] = ieee_window(86399) == "unassigned" and ieee_window(86400) == "train"  # Train starts at 86400.
        # Check the configured train end matches the guard edges.
        checks["ieee_train_end"] = ieee_window(TRAIN_END_TRANSACTION_DT) == "train" and ieee_window(TRAIN_END_TRANSACTION_DT + 1) == "validation"  # Train end/validation start.
        # Check the configured validation end matches the guard edges.
        checks["ieee_validation_end"] = ieee_window(VALIDATION_END_TRANSACTION_DT) == "validation" and ieee_window(VALIDATION_END_TRANSACTION_DT + 1) == "test"  # Validation end/test start.
        # Cross-check the config constants against the spec literals (spec section 2 line 87).
        checks["ieee_constants"] = TRAIN_END_TRANSACTION_DT == 11093712 and VALIDATION_END_TRANSACTION_DT == 13452421  # Frozen literal check.
        # Check hour 3081 is shared but resolves to different windows at the train boundary.
        checks["hour_3081"] = TRAIN_END_TRANSACTION_DT // 3600 == 3081 and (TRAIN_END_TRANSACTION_DT + 1) // 3600 == 3081 and ieee_window(TRAIN_END_TRANSACTION_DT) != ieee_window(TRAIN_END_TRANSACTION_DT + 1)  # Shared-hour guard.
        # Check hour 3736 is shared but resolves to different windows at the validation boundary.
        checks["hour_3736"] = VALIDATION_END_TRANSACTION_DT // 3600 == 3736 and (VALIDATION_END_TRANSACTION_DT + 1) // 3600 == 3736 and ieee_window(VALIDATION_END_TRANSACTION_DT) != ieee_window(VALIDATION_END_TRANSACTION_DT + 1)  # Shared-hour guard.
        # Normalize MODEL_A_WINDOWS values for tuple comparison.
        normalized_model_a = {name: tuple(bounds) for name, bounds in MODEL_A_WINDOWS.items()}  # Normalize values.
        # Check the config windows equal the frozen spec windows (spec section 2 line 86).
        expected_model_a = {"train": (1, 500), "validation": (501, 620), "test": (621, 743)}  # Frozen Model A windows.
        # Compare the imported config windows to the frozen spec windows.
        checks["model_a_windows_constants"] = normalized_model_a == expected_model_a  # Exact window match.
        # Check every Model A window start/end against model_window.
        for name, (start, end) in expected_model_a.items():  # Walk train/validation/test windows.
            # Require both inclusive edges resolve to the same window name.
            checks[f"model_a_{name}_edges"] = model_window("Model A", start) == name and model_window("Model A", end) == name  # Edge check.
        # Check Model A unassigned edges outside 1-743.
        checks["model_a_unassigned_edges"] = model_window("Model A", 0) == "unassigned" and model_window("Model A", 744) == "unassigned"  # Outside-window check.
        # Check the frozen Model B history/train/test boundaries.
        checks["model_b_edges"] = model_window("Model B", 720) == "history" and model_window("Model B", 721) == "train" and model_window("Model B", 1056) == "train" and model_window("Model B", 1057) == "test" and model_window("Model B", 1560) == "test"  # Model B edge check.
        # Collect every failed check name.
        failures = [name for name, passed in checks.items() if not passed]  # Failed check list.
        # PASS only when every split/edge/hour check passed.
        status = _PASS if not failures else _FAIL  # Determine contract status.
        # Provide a failure reason naming every failed check.
        reason = None if not failures else "split contract checks failed: " + ", ".join(failures)  # Failure reason.
        # Return all checks, status, and reason.
        return {"checks": checks, "status": status, "reason": reason}  # Split-contract result.
    # Record any import/check exception as INCONCLUSIVE per section 12.4.
    except Exception as exc:  # Split-contract exception branch.
        # Return partial checks plus exception class/message.
        return {"checks": checks, "status": _INCONCLUSIVE, "reason": f"{type(exc).__name__}: {exc}"}  # Failure isolation.


# Reject the fake-broker replay script before any subprocess can run it.
def _reject_replay_command(command):  # Raise ValueError for the forbidden replay command.
    # Join argv tokens into one lowercase string for guard inspection.
    text = " ".join(str(token) for token in command).lower()  # Case-insensitive command text.
    # Section 2 1c and section 5 forbid rerunning the fake-broker replay in this audit.
    if "step01_verify_equivalence" in text:  # Detect the replay script name or module path.
        # Stop before executing any forbidden replay command.
        raise ValueError("fake-broker replay must never be run by the trust audit")  # Replay refusal.


# Normalize command_list into a list of argv lists.
def _normalise_commands(command_list):  # Return list of argv token lists.
    # A missing command list has no commands.
    if command_list is None:  # None check.
        return []  # No commands.
    # A mapping supplies named commands in insertion order.
    if isinstance(command_list, dict):  # Mapping branch.
        command_list = list(command_list.values())  # Use command argv values.
    # Materialize the outer iterable once.
    raw = list(command_list)  # Preserve caller order.
    # An empty outer list has no commands.
    if not raw:  # Empty check.
        return []  # No commands.
    # A single argv of string tokens is wrapped as one command.
    if all(isinstance(token, str) for token in raw):  # Single-command branch.
        return [raw]  # One argv list.
    # Otherwise treat each entry as one argv sequence.
    return [list(command) for command in raw]  # Multiple argv lists.


# Run the A3-0 existing-test commands with subprocess and parse expected test counts.
def run_existing_tests(command_list, expected_counts):  # Return per-command results plus overall status.
    # Normalize commands into argv lists.
    commands = _normalise_commands(command_list)  # List of argv lists.
    # Normalize expected counts into a list, allowing a single int for one command.
    if isinstance(expected_counts, int):  # Single-expected-count convenience branch.
        counts = [expected_counts]  # Wrap one int.
    # A mapping supplies expected counts in insertion order.
    elif isinstance(expected_counts, dict):  # Mapping branch.
        counts = list(expected_counts.values())  # Use count values.
    # Materialize an expected-count iterable otherwise.
    else:  # Multiple-expected-count branch.
        counts = list(expected_counts)  # Expected count per command.
    # An empty command list cannot establish PASS.
    if not commands:  # Empty-command check.
        return {"commands": [], "status": _INCONCLUSIVE, "overall": _INCONCLUSIVE, "reason": "no commands supplied"}  # Empty result.
    # Mismatched command/count lengths cannot establish PASS.
    if len(commands) != len(counts):  # Length check.
        reason = f"command/expected-count length mismatch: {len(commands)} commands, {len(counts)} counts"  # Length reason.
        return {"commands": [], "status": _INCONCLUSIVE, "overall": _INCONCLUSIVE, "reason": reason}  # Mismatch result.
    # Validate every command before executing any subprocess so the replay is never run.
    for command in commands:  # Pre-execution guard loop.
        # Reject the fake-broker replay command immediately.
        _reject_replay_command(command)  # Raises ValueError if forbidden.
    # Prepare per-command results.
    results = []  # One result row per command.
    # Collect per-command statuses for aggregate_status.
    statuses = []  # One status per command.
    # Execute each command and parse its output.
    for command, expected in zip(commands, counts):  # Pair each argv with its expected test count.
        # Convert tokens to strings for subprocess compatibility.
        argv = [str(token) for token in command]  # Subprocess argv list.
        # Run the caller-supplied command and isolate execution errors.
        try:  # Catch subprocess start/execution errors.
            # Capture stdout and stderr text without raising on non-zero exit.
            completed = subprocess.run(argv, capture_output=True, text=True, check=False)  # Run one test command.
        # Record a failed subprocess launch as INCONCLUSIVE per section 12.4.
        except Exception as exc:  # Subprocess exception branch.
            # Build an inconclusive command row.
            result = {  # Subprocess failure row.
                "command": argv,  # Command that failed to start.
                "expected_tests": expected,  # Expected test count.
                "ran_tests": None,  # No parsed count.
                "returncode": None,  # No process exit code.
                "output": "",  # No output captured.
                "status": _INCONCLUSIVE,  # Launch failure is inconclusive.
                "reason": f"{type(exc).__name__}: {exc}",  # Exception class and message.
            }  # Finish failure row.
            # Store and record the inconclusive status.
            results.append(result)  # Append row.
            # Record status for aggregation.
            statuses.append(_INCONCLUSIVE)  # Append inconclusive.
            # Move to the next command without retrying.
            continue  # Section 6/12.4 no-retry rule.
        # Combine stdout and stderr because unittest may write either stream.
        output = (completed.stdout or "") + (completed.stderr or "")  # Combined output text.
        # Record the process exit code.
        returncode = completed.returncode  # Integer return code.
        # Parse the unittest Ran N test(s) line when present.
        count_match = _TEST_COUNT_RE.search(output)  # Count regex match or None.
        # Convert the parsed count to int when available.
        ran_tests = int(count_match.group(1)) if count_match else None  # Parsed count or None.
        # Apply failure first, then unparseable/count-mismatch, then PASS.
        if returncode != 0:  # Non-zero exit is FAIL.
            # Default failure reason cites the return code.
            reason = f"command exited with returncode {returncode}"  # Base reason.
            # Find the unittest FAILED summary line when present.
            failed_match = _FAILED_LINE_RE.search(output)  # FAILED line regex match.
            # Append the explicit failure summary when available.
            if failed_match:  # Explicit failure line found.
                # Include the failure summary in the reason.
                reason = f"{reason}: {failed_match.group(0).strip()}"  # Add FAILED text.
            # Record FAIL status.
            status = _FAIL  # Non-zero exit with failures.
        # A process that exited zero but has no Ran line is unparseable.
        elif ran_tests is None:  # Missing count line.
            # Record unparseable reason.
            reason = "unparseable unittest output: no Ran N tests line"  # Parse failure.
            # Unparseable output is INCONCLUSIVE.
            status = _INCONCLUSIVE  # Cannot establish PASS.
        # A parsed count that differs from the frozen expectation is INCONCLUSIVE.
        elif ran_tests != expected:  # Count mismatch.
            # Cite both expected and observed counts.
            reason = f"test count mismatch: expected {expected}, got {ran_tests}"  # Count mismatch reason.
            # Count mismatch cannot establish PASS.
            status = _INCONCLUSIVE  # Frozen count not met.
        # A parsed matching count without an OK line cannot establish PASS.
        elif not _OK_LINE_RE.search(output):  # Missing OK status.
            # Record unparseable/missing status reason.
            reason = "unparseable unittest output: missing OK status"  # Missing OK line.
            # Missing OK cannot establish PASS.
            status = _INCONCLUSIVE  # Status not confirmed.
        # Return code zero, OK, and matching count all passed.
        else:  # Full PASS branch.
            # PASS needs no reason.
            reason = None  # No failure.
            # All required conditions were met.
            status = _PASS  # Existing-test command passed.
        # Build one command result row.
        result = {  # Command result row.
            "command": argv,  # Recorded argv.
            "expected_tests": expected,  # Frozen expected count.
            "ran_tests": ran_tests,  # Parsed count or None.
            "returncode": returncode,  # Process exit code.
            "output": output,  # Captured combined output.
            "status": status,  # PASS/FAIL/INCONCLUSIVE.
            "reason": reason,  # Failure/inconclusive reason or None.
        }  # Finish command result row.
        # Append the row and status.
        results.append(result)  # Store row.
        # Collect status for overall aggregation.
        statuses.append(status)  # Append status.
    # Aggregate every command status with section 1 precedence.
    overall = aggregate_status(statuses)  # FAIL dominates; PASS only all PASS.
    # Build an overall reason from failed/inconclusive command reasons.
    if overall == _PASS:  # PASS needs no overall reason.
        overall_reason = None  # No reason.
    # Otherwise combine each non-empty command reason with its index.
    else:  # Non-PASS branch.
        reasons = [f"command {index}: {row['reason']}" for index, row in enumerate(results) if row["reason"]]  # Per-command reasons.
        # Fallback reason if no per-command reason was recorded.
        overall_reason = "; ".join(reasons) if reasons else "one or more commands did not pass"  # Overall reason.
    # Return all command rows plus status and overall alias.
    return {"commands": results, "status": overall, "overall": overall, "reason": overall_reason}  # Existing-test result.


# Return a fresh copy of the descriptive recorded K3 evidence constant.
def recorded_k3_evidence():  # Return the constant dict citing docs/kafka-equivalence-results.md lines.
    # Deep-copy so callers cannot mutate the module constant.
    return copy.deepcopy(RECORDED_K3_EVIDENCE)  # Fresh constant copy.
