# Purpose: Specify the A3b-2 toy contracts for Audit 1b forbidden-name/estimator checks and Audit 1c split/test plumbing before implementation.
# Inputs: Toy sklearn estimators saved to temporary joblib files, toy clean/forbidden feature-name lists, fake python -c commands, and frozen split constants only; no real data, model, or artifact file is opened.
# Outputs: Unittest pass/fail outcomes for check_feature_names, estimator_feature_names, run_audit_1b, check_split_contract, recorded_k3_evidence, and run_existing_tests.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_leak -v
# Used by: A3b-2 red/green verification and the A3 trust-audit runner.

# Use sys to resolve the current interpreter for fake subprocess commands and A3-0 command checks.
import sys  # Standard-library interpreter path lookup.
# Use tempfile so every toy joblib estimator lives in a disposable directory.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use Path for temporary joblib file paths.
from pathlib import Path  # Standard-library path wrapper.
# Use joblib to dump and load toy sklearn estimators as the audit module does.
import joblib  # Repository estimator serialization dependency.
# Use numpy to build tiny toy feature matrices and labels.
import numpy as np  # Standard repository numeric dependency.
# Use pandas to fit toy sklearn estimators with stable string feature names.
import pandas as pd  # Standard repository data-frame dependency.
# Use a tiny sklearn classifier that records DataFrame feature_names_in_ without model overhead.
from sklearn.dummy import DummyClassifier  # Toy sklearn estimator with feature_names_in_ support.
# Import the A3b-2 helpers under test; this missing module is the intended RED state before implementation.
from src.audits.trust_audit_leak import (  # Load the new leakage-plumbing module only.
    A3_0_COMMANDS,  # Verify the exact existing-test command list.
    A3_0_EXPECTED_COUNTS,  # Verify the expected test-count tuple.
    check_feature_names,  # Test forbidden-name checks on both datasets.
    check_split_contract,  # Test IEEE-CIS and Model A split-edge comparisons.
    estimator_feature_names,  # Test toy joblib estimator attribute reading.
    recorded_k3_evidence,  # Test the descriptive recorded K3 constant.
    run_audit_1b,  # Test per-estimator feature-list and estimator checks.
    run_existing_tests,  # Test subprocess status parsing and guards.
)  # Finish importing the leakage helpers.

# Freeze the 15 frozen estimator ids and expected feature counts from spec lines 25-33 and 232.
_EXPECTED_COUNTS = {  # Estimator id to expected feature count.
    "model_a_logistic": 27,  # Model A logistic final feature count.
    "model_a_xgboost": 27,  # Model A XGBoost final feature count.
    "model_a_isolation_forest": 27,  # Model A Isolation Forest final feature count.
    "model_b_logistic": 35,  # Model B logistic final feature count.
    "model_b_xgboost": 35,  # Model B XGBoost final feature count.
    "model_b_isolation_forest": 35,  # Model B Isolation Forest final feature count.
    "ieee_primary_logistic": 66,  # IEEE-CIS primary logistic final feature count.
    "ieee_primary_xgboost": 66,  # IEEE-CIS primary XGBoost final feature count.
    "ieee_primary_isolation_forest": 66,  # IEEE-CIS primary Isolation Forest final feature count.
    "ieee_sensitivity_c_logistic": 66,  # IEEE-CIS sensitivity_c logistic final feature count.
    "ieee_sensitivity_c_xgboost": 66,  # IEEE-CIS sensitivity_c XGBoost final feature count.
    "ieee_sensitivity_c_isolation_forest": 66,  # IEEE-CIS sensitivity_c Isolation Forest final feature count.
    "ieee_secondary_vendor_logistic": 441,  # IEEE-CIS secondary_vendor logistic final feature count.
    "ieee_secondary_vendor_xgboost": 441,  # IEEE-CIS secondary_vendor XGBoost final feature count.
    "ieee_secondary_vendor_isolation_forest": 441,  # IEEE-CIS secondary_vendor Isolation Forest final feature count.
}  # Finish the expected estimator-count map.

# Freeze the 18 Model A/B exact forbidden names from spec section 2 line 77.
_MODEL_AB_EXACT = (  # Exact case-sensitive Model A/B names.
    "event_sequence",  # Key column that is not a model feature.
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
)  # Finish the Model A/B exact-name list.

# Freeze the Model A/B target-like substrings from spec section 2 line 78.
_MODEL_AB_SUBSTRINGS = ("label", "fraud", "ato", "target")  # Four target-like tokens.

# Freeze the 20 IEEE-CIS exact forbidden names from spec section 2 line 79.
_IEEE_EXACT = (  # Exact case-sensitive IEEE-CIS names.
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
)  # Finish the IEEE-CIS exact-name list.

# Freeze the IEEE-CIS target-like substrings from spec section 2 line 79.
_IEEE_SUBSTRINGS = ("fraud", "target", "label", "is_", "ground_truth", "outcome")  # Six tokens.


# Build deterministic clean feature names that contain none of the forbidden names or substrings.
def _feature_names(count):  # Return a list of clean string feature names.
    # Use clean_feature_ prefix so no forbidden substring or id_ prefix can match.
    return [f"clean_feature_{index}" for index in range(count)]  # Deterministic clean names.


# Fit a toy sklearn estimator on a DataFrame so it records feature_names_in_.
def _fit_toy_estimator(names):  # Return a fitted DummyClassifier with feature_names_in_.
    # Build a tiny all-zero frame with stable string columns.
    frame = pd.DataFrame(np.zeros((4, len(names)), dtype=float), columns=list(names))  # Toy feature frame.
    # Fit on two classes so the classifier is valid.
    model = DummyClassifier(strategy="prior")  # Tiny sklearn estimator.
    # Fit with the DataFrame so sklearn stores feature_names_in_ from the column labels.
    return model.fit(frame, np.array([0, 0, 1, 1]))  # Return fitted toy estimator.


# Fit a toy sklearn estimator without feature_names_in_ by using a numpy array.
def _fit_no_names_estimator():  # Return a fitted classifier with no feature_names_in_ attribute.
    # Fit on a plain numpy array so sklearn has no column names to record.
    return DummyClassifier(strategy="prior").fit(np.zeros((4, 2)), np.array([0, 0, 1, 1]))  # Missing names fixture.


# Write one toy joblib estimator file under a temporary root.
def _dump_toy(root, filename, model):  # Return the written toy joblib path.
    # Resolve the disposable toy output path.
    path = Path(root) / filename  # Temporary joblib path.
    # Serialize the toy estimator exactly as the audit reader expects.
    joblib.dump(model, path)  # Write toy joblib estimator.
    # Return the path for estimator_paths mappings.
    return path  # Caller can pass this path to the audit helper.


# Write a complete 15-estimator toy map under a temporary root.
def _write_toy_estimators(root):  # Return estimator id to toy joblib path.
    # Prepare the per-estimator path map.
    paths = {}  # Estimator id to temporary joblib file.
    # Create one toy estimator for each frozen estimator id.
    for estimator_id, count in _EXPECTED_COUNTS.items():  # Walk the full frozen scope.
        # Fit with the expected number of clean feature names.
        model = _fit_toy_estimator(_feature_names(count))  # Toy estimator with expected count.
        # Save to a unique temporary joblib file.
        paths[estimator_id] = _dump_toy(root, f"{estimator_id}.joblib", model)  # Store path.
    # Return all 15 temporary estimator paths.
    return paths  # Caller runs the audit against these toys.


# Build a complete map of clean feature lists matching the expected counts.
def _clean_feature_lists():  # Return estimator id to clean feature-name list.
    # Build one clean list per estimator from the expected count table.
    return {estimator_id: _feature_names(count) for estimator_id, count in _EXPECTED_COUNTS.items()}  # Clean lists.


# Build a fake python -c command list for run_existing_tests parsing checks.
def _fake_command(code):  # Return one argv list that runs inline Python.
    # Use the current interpreter so no PATH assumptions are needed.
    return [sys.executable, "-c", code]  # One fake unittest command.


# Hold the Audit 1b forbidden-name checks on toy feature-name lists.
class FeatureNameCheckTests(unittest.TestCase):  # Forbidden-name tests.
    # Verify every forbidden exact name and substring fails and clean names pass.
    def test_forbidden_sets_and_clean_names(self):  # Check both dataset kinds.
        # Clean Model A/B names must pass with no hits.
        clean_model = check_feature_names(_feature_names(27), "model_ab")  # Clean Model A/B check.
        # Assert the PASS status and empty hits list.
        self.assertEqual(clean_model, {"hits": [], "status": "PASS"})  # Clean model result.
        # Clean IEEE-CIS names must also pass.
        clean_ieee = check_feature_names(_feature_names(66), "ieee_cis")  # Clean IEEE-CIS check.
        # Assert the PASS status and empty hits list.
        self.assertEqual(clean_ieee, {"hits": [], "status": "PASS"})  # Clean IEEE result.
        # Walk every exact Model A/B forbidden name.
        for name in _MODEL_AB_EXACT:  # Check exact matches from spec line 77.
            # Check one forbidden name in isolation.
            result = check_feature_names([name], "model_ab")  # One-name check.
            # Require the hit to be reported and status FAIL.
            self.assertEqual(result, {"hits": [name], "status": "FAIL"})  # Exact-name failure.
        # Walk every Model A/B target-like substring.
        for token in _MODEL_AB_SUBSTRINGS:  # Check substring matches from spec line 78.
            # Embed the token in a mixed-case candidate name to exercise case-insensitive matching.
            candidate = f"prefix_{token.upper()}_suffix"  # Case-varied substring candidate.
            # Check the candidate against the Model A/B rule set.
            result = check_feature_names([candidate], "model_b")  # Model B uses Model A/B sets.
            # Require the candidate to be reported as a hit.
            self.assertEqual(result, {"hits": [candidate], "status": "FAIL"})  # Substring failure.
        # Walk every exact IEEE-CIS forbidden name.
        for name in _IEEE_EXACT:  # Check exact matches from spec line 79.
            # Check one forbidden IEEE name in isolation.
            result = check_feature_names([name], "ieee")  # IEEE kind alias check.
            # Require the hit to be reported and status FAIL.
            self.assertEqual(result, {"hits": [name], "status": "FAIL"})  # Exact IEEE failure.
        # Walk every IEEE-CIS target-like substring.
        for token in _IEEE_SUBSTRINGS:  # Check substring matches from spec line 79.
            # Embed the token in a mixed-case candidate name.
            candidate = f"prefix_{token.upper()}_suffix"  # Case-varied substring candidate.
            # Check the candidate against the IEEE-CIS rule set.
            result = check_feature_names([candidate], "primary")  # IEEE config alias uses IEEE sets.
            # Require the candidate to be reported as a hit.
            self.assertEqual(result, {"hits": [candidate], "status": "FAIL"})  # Substring failure.
        # Check the id_ prefix rule catches a name not in the exact list.
        result = check_feature_names(["ID_99"], "ieee_cis")  # Prefix match with mixed case.
        # Require the id_ prefixed name to be reported as a hit.
        self.assertEqual(result, {"hits": ["ID_99"], "status": "FAIL"})  # Prefix failure.


# Hold the toy estimator attribute-reader tests.
class EstimatorFeatureNamesTests(unittest.TestCase):  # Toy joblib reader tests.
    # Verify a toy sklearn estimator saved to tmp via joblib is read back with its feature names.
    def test_reads_feature_names_in_from_tmp_joblib(self):  # Normal reader path.
        # Create an isolated temporary directory.
        with tempfile.TemporaryDirectory() as temp_dir:  # Disposable toy directory.
            # Use familiar clean feature names for the toy classifier.
            names = ["amount", "log_amount", "sender_prior_count"]  # Toy feature names.
            # Fit the toy classifier on a DataFrame with those names.
            model = _fit_toy_estimator(names)  # Fitted toy sklearn estimator.
            # Save the fitted classifier to a temporary joblib file.
            path = _dump_toy(temp_dir, "toy_estimator.joblib", model)  # Temporary joblib path.
            # Read the saved estimator's feature names through the audit helper.
            result = estimator_feature_names(path)  # Reader under test.
            # Require PASS and the exact recorded feature-name order.
            self.assertEqual(result["status"], "PASS")  # Successful read status.
            # Require the returned names to match in order.
            self.assertEqual(result["feature_names"], names)  # Preserve fitted order.
            # Require the alias list to match for callers using that key.
            self.assertEqual(result["names"], names)  # Alias matches.
            # Require no failure reason on PASS.
            self.assertIsNone(result["reason"])  # No reason on success.

    # Verify an estimator without feature_names_in_ returns INCONCLUSIVE with a reason.
    def test_missing_feature_names_in_is_inconclusive(self):  # Missing attribute path.
        # Create an isolated temporary directory.
        with tempfile.TemporaryDirectory() as temp_dir:  # Disposable toy directory.
            # Fit the toy classifier without DataFrame column names.
            model = _fit_no_names_estimator()  # No feature_names_in_ attribute.
            # Save it to a temporary joblib file.
            path = _dump_toy(temp_dir, "no_names.joblib", model)  # Temporary joblib path.
            # Read through the audit helper.
            result = estimator_feature_names(path)  # Missing-names reader path.
            # Require the frozen INCONCLUSIVE status.
            self.assertEqual(result["status"], "INCONCLUSIVE")  # Missing attribute cannot PASS.
            # Require no fabricated feature list.
            self.assertIsNone(result["feature_names"])  # No names to report.
            # Require the reason to name the missing attribute.
            self.assertIn("feature_names_in_", result["reason"])  # Explicit missing attribute reason.

    # Verify an unreadable temp path is recorded INCONCLUSIVE rather than silently passing.
    def test_unreadable_toy_path_is_inconclusive(self):  # Missing-file path.
        # Create an isolated temporary directory.
        with tempfile.TemporaryDirectory() as temp_dir:  # Disposable toy directory.
            # Point at a path that was never written.
            path = Path(temp_dir) / "missing.joblib"  # Missing toy path.
            # Read through the audit helper.
            result = estimator_feature_names(path)  # Failure-isolated reader path.
            # Require INCONCLUSIVE per section 12.4 isolation.
            self.assertEqual(result["status"], "INCONCLUSIVE")  # Load failure cannot PASS.
            # Require the reason to identify the exception class.
            self.assertIn("FileNotFoundError", result["reason"])  # Exception class reported.


# Hold the per-estimator Audit 1b runner tests on toy estimators and lists.
class RunAudit1bTests(unittest.TestCase):  # Runner tests.
    # Create fresh toy inputs for each test method.
    def setUp(self):  # Per-test toy fixture setup.
        # Create a temporary directory that is cleaned after each test.
        self._temp_dir = tempfile.TemporaryDirectory()  # Disposable toy directory.
        # Resolve the temporary root path.
        self.root = Path(self._temp_dir.name)  # Toy directory path.
        # Build clean feature lists for all 15 estimators.
        self.feature_lists = _clean_feature_lists()  # Clean manifest/feature lists.
        # Write toy estimators for all 15 ids.
        self.estimator_paths = _write_toy_estimators(self.root)  # Toy joblib path map.

    # Clean all temporary toy files after each test.
    def tearDown(self):  # Per-test toy fixture cleanup.
        # Delete the temporary directory and toy estimators.
        self._temp_dir.cleanup()  # Remove toy files.

    # Verify all 15 clean toy estimators and feature lists pass with overall PASS.
    def test_all_15_clean_toy_estimators_pass(self):  # Full-scope happy path.
        # Run Audit 1b against all 15 toy estimators.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require the established overall key to be PASS.
        self.assertEqual(result["overall"], "PASS")  # All components pass.
        # Require all 15 estimator ids to be reported.
        self.assertEqual(set(result["estimators"]), set(_EXPECTED_COUNTS))  # Full frozen scope.
        # Walk every report row.
        for estimator_id, row in result["estimators"].items():  # Verify each estimator row.
            # Require each row to pass.
            self.assertEqual(row["status"], "PASS", msg=estimator_id)  # Clean row status.
            # Require the expected count to be exposed.
            self.assertEqual(row["expected_count"], _EXPECTED_COUNTS[estimator_id])  # Count metadata.
            # Require no forbidden hits on either side.
            self.assertEqual(row["hits"], [], msg=estimator_id)  # No forbidden hits.
            # Require no failure reason for clean rows.
            self.assertIsNone(row["reason"], msg=estimator_id)  # No reason on PASS.

    # Verify a forbidden name in a manifest/feature list makes that row and overall FAIL.
    def test_forbidden_feature_list_name_fails(self):  # Manifest-name failure path.
        # Replace one Model A feature name with the forbidden recipient_kind name.
        self.feature_lists["model_a_logistic"] = [  # Mutated Model A feature list.
            "recipient_kind",  # Forbidden exact Model A/B name from spec line 77.
            *_feature_names(26),  # Remaining clean names keep the count at 27.
        ]  # Finish the mutated feature list.
        # Run Audit 1b against the mutated toy inputs.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require overall FAIL because any required failure dominates.
        self.assertEqual(result["overall"], "FAIL")  # Overall failure propagates.
        # Read the affected estimator row.
        row = result["estimators"]["model_a_logistic"]  # Affected row.
        # Require the row to be FAIL.
        self.assertEqual(row["status"], "FAIL")  # Row failure.
        # Require the forbidden name to appear in reported hits.
        self.assertIn("recipient_kind", row["hits"])  # Forbidden hit reported.
        # Require the reason to mention forbidden names.
        self.assertIn("forbidden", row["reason"].lower())  # Reason explains forbidden hit.

    # Verify a feature-list count mismatch makes that row and overall FAIL with a reason.
    def test_feature_list_count_mismatch_fails_with_reason(self):  # Manifest-count failure path.
        # Shorten one Model B feature list to 34 clean names.
        self.feature_lists["model_b_xgboost"] = _feature_names(34)  # Wrong count fixture.
        # Run Audit 1b against the shortened toy list.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require overall FAIL.
        self.assertEqual(result["overall"], "FAIL")  # Count mismatch fails.
        # Read the affected estimator row.
        row = result["estimators"]["model_b_xgboost"]  # Affected row.
        # Require the row to be FAIL.
        self.assertEqual(row["status"], "FAIL")  # Row failure.
        # Require both expected and observed counts in the reason.
        self.assertIn("expected 35", row["reason"])  # Expected count cited.
        # Require the observed count to be cited too.
        self.assertIn("got 34", row["reason"])  # Actual count cited.

    # Verify an estimator without feature_names_in_ gives that row INCONCLUSIVE and overall INCONCLUSIVE.
    def test_missing_estimator_feature_names_in_is_inconclusive(self):  # Estimator-missing path.
        # Save a toy estimator lacking feature_names_in_ for one IEEE-CIS id.
        missing_model = _fit_no_names_estimator()  # No feature_names_in_ attribute.
        # Write the no-names toy estimator under a distinct temporary name.
        self.estimator_paths["ieee_primary_logistic"] = _dump_toy(  # Replace one estimator path.
            self.root,  # Temporary directory root.
            "ieee_primary_logistic_no_names.joblib",  # Distinct file name.
            missing_model,  # Toy model without feature_names_in_.
        )  # Finish path replacement.
        # Run Audit 1b with the missing-attribute estimator.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require overall INCONCLUSIVE because no required check fails.
        self.assertEqual(result["overall"], "INCONCLUSIVE")  # Missing operand cannot PASS.
        # Read the affected estimator row.
        row = result["estimators"]["ieee_primary_logistic"]  # Affected row.
        # Require the row status INCONCLUSIVE.
        self.assertEqual(row["status"], "INCONCLUSIVE")  # Missing attribute cannot PASS.
        # Require the reason to mention feature_names_in_.
        self.assertIn("feature_names_in_", row["reason"])  # Missing attribute cited.
        # Require every unaffected row to remain PASS.
        for estimator_id, other_row in result["estimators"].items():  # Walk other rows.
            # Skip the intentionally affected estimator.
            if estimator_id == "ieee_primary_logistic":  # Affected row already checked.
                continue  # Move to next estimator.
            # Require unaffected rows to remain PASS.
            self.assertEqual(other_row["status"], "PASS", msg=estimator_id)  # Unaffected pass.

    # Verify a forbidden estimator feature name makes that row and overall FAIL.
    def test_estimator_forbidden_feature_name_fails(self):  # Estimator-name failure path.
        # Build a 27-column toy estimator whose last name matches the fraud substring.
        names = [*_feature_names(26), "fraud_score"]  # Forbidden substring in estimator names.
        # Fit and save the bad toy estimator.
        self.estimator_paths["model_a_isolation_forest"] = _dump_toy(  # Replace one estimator path.
            self.root,  # Temporary directory root.
            "model_a_isolation_forest_bad_name.joblib",  # Distinct file name.
            _fit_toy_estimator(names),  # Fitted toy estimator with bad name.
        )  # Finish path replacement.
        # Run Audit 1b against the bad estimator.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require overall FAIL.
        self.assertEqual(result["overall"], "FAIL")  # Estimator hit fails.
        # Read the affected row.
        row = result["estimators"]["model_a_isolation_forest"]  # Affected row.
        # Require the row FAIL status.
        self.assertEqual(row["status"], "FAIL")  # Row failure.
        # Require the forbidden name to appear in hits.
        self.assertIn("fraud_score", row["hits"])  # Estimator hit reported.
        # Require the estimator side to be the failing component.
        self.assertEqual(row["estimator"]["status"], "FAIL")  # Estimator component failed.

    # Verify an estimator feature count mismatch makes that row and overall FAIL with a reason.
    def test_estimator_count_mismatch_fails_with_reason(self):  # Estimator-count failure path.
        # Fit a 26-feature toy estimator for a Model A id that expects 27.
        bad_model = _fit_toy_estimator(_feature_names(26))  # Wrong-count toy estimator.
        # Save the wrong-count estimator.
        self.estimator_paths["model_a_xgboost"] = _dump_toy(  # Replace one estimator path.
            self.root,  # Temporary directory root.
            "model_a_xgboost_wrong_count.joblib",  # Distinct file name.
            bad_model,  # Wrong-count toy estimator.
        )  # Finish path replacement.
        # Run Audit 1b against the wrong-count estimator.
        result = run_audit_1b(self.feature_lists, self.estimator_paths)  # Runner under test.
        # Require overall FAIL.
        self.assertEqual(result["overall"], "FAIL")  # Count mismatch fails.
        # Read the affected row.
        row = result["estimators"]["model_a_xgboost"]  # Affected row.
        # Require the row FAIL status.
        self.assertEqual(row["status"], "FAIL")  # Row failure.
        # Require both expected and observed counts in the reason.
        self.assertIn("expected 27", row["reason"])  # Expected count cited.
        # Require the observed count to be cited too.
        self.assertIn("got 26", row["reason"])  # Actual count cited.


# Hold the Audit 1c split-contract checks.
class SplitContractTests(unittest.TestCase):  # Split-constant tests.
    # Verify the frozen IEEE-CIS/Model A boundaries and shared-hour traps all pass.
    def test_split_contract_matches_constants_and_shared_hours(self):  # Split guard test.
        # Run the split-contract check.
        result = check_split_contract()  # Contract function under test.
        # Require the overall contract check to pass.
        self.assertEqual(result["status"], "PASS")  # No split mismatch.
        # Require the shared-hour 3081 check to be present and true.
        self.assertIs(result["checks"]["hour_3081"], True)  # Hour 3081 boundary checked.
        # Require the shared-hour 3736 check to be present and true.
        self.assertIs(result["checks"]["hour_3736"], True)  # Hour 3736 boundary checked.
        # Require no failure reason when the contract passes.
        self.assertIsNone(result["reason"])  # No reason on PASS.


# Hold the recorded K3 evidence constant tests.
class RecordedK3EvidenceTests(unittest.TestCase):  # Recorded evidence tests.
    # Verify the K3 dict is descriptive, fake-broker-only, and cites the recorded source lines.
    def test_recorded_k3_evidence_is_descriptive_and_cited(self):  # Evidence content test.
        # Fetch the recorded evidence constant through the function.
        evidence = recorded_k3_evidence()  # Evidence function under test.
        # Require the fake-broker replay to be marked descriptive only.
        self.assertIs(evidence["descriptive_only"], True)  # Descriptive-only flag.
        # Require the fake-broker scope to be explicit and not a real Kafka claim.
        self.assertIs(evidence["fake_broker_only"], True)  # Fake-broker scope.
        # Require the replay not to be rerun by this audit.
        self.assertIs(evidence["replay_rerun"], False)  # No rerun flag.
        # Require the source doc to be named.
        self.assertEqual(evidence["source"], "docs/kafka-equivalence-results.md")  # Source path.
        # Require line citations to reference feature, score, and hash sections.
        self.assertIn("22-94", evidence["citations"]["feature_diffs"])  # Feature-diff lines cited.
        # Require score/NaN/flag line citation.
        self.assertIn("98-105", evidence["citations"]["nan_flag_checks"])  # Score/flag lines cited.
        # Require SHA-256 line citation.
        self.assertIn("122-123", evidence["citations"]["sha256"])  # Hash lines cited.
        # Require zero feature max-diff and zero NaN/flag mismatches as recorded.
        self.assertEqual(evidence["all_feature_max_abs_diff"], 0.0)  # Recorded zero feature diff.
        # Require zero NaN mismatches.
        self.assertEqual(evidence["nan_mismatches"], 0)  # Recorded zero NaN mismatches.
        # Require zero flag mismatches.
        self.assertEqual(evidence["flag_mismatches"], 0)  # Recorded zero flag mismatches.
        # Require unchanged model SHA-256 hashes to be recorded as matching.
        self.assertIs(evidence["sha256_unchanged"], True)  # Recorded unchanged hashes.


# Hold the A3-0 command metadata tests.
class A30CommandTests(unittest.TestCase):  # Existing-test command tests.
    # Verify the three A3-0 commands and expected counts without executing them here.
    def test_a3_0_commands_have_required_counts_and_no_replay(self):  # Command metadata test.
        # Require the three required existing-test commands.
        self.assertEqual(len(A3_0_COMMANDS), 3)  # T1-T5, IEEE subset, streaming.
        # Require the expected test counts (5, 4, 5).
        self.assertEqual(tuple(A3_0_EXPECTED_COUNTS), (5, 4, 5))  # Exact frozen counts.
        # Flatten every command token for guard inspection.
        joined = [" ".join(command) for command in A3_0_COMMANDS]  # One string per command.
        # Require T1-T5 command to include all five required test methods.
        self.assertEqual(joined[0].count("FeatureEngineTests."), 5)  # Five T1-T5 methods.
        # Require IEEE subset to include four required fixture/order tests.
        self.assertEqual(joined[1].count("tests.test_ieee_cis_features."), 4)  # Four IEEE methods.
        # Require streaming command to target the streaming equivalence unit tests.
        self.assertIn("tests.test_streaming_equivalence", joined[2])  # Streaming test module.
        # Require no command to invoke the forbidden fake-broker replay.
        for text in joined:  # Check every command string.
            # Require the script path not to appear.
            self.assertNotIn("step01_verify_equivalence", text)  # Never run the replay.


# Hold the run_existing_tests subprocess parsing tests with fake inline Python commands.
class RunExistingTestsTests(unittest.TestCase):  # Subprocess parser tests.
    # Verify returncode 0, OK, and matching Ran N tests yields PASS.
    def test_pass_command_returns_pass(self):  # Pass parsing test.
        # Build a fake command that prints unittest-like output to stderr and exits 0.
        code = "import sys; print('Ran 5 tests in 0.001s', file=sys.stderr); print('OK', file=sys.stderr)"  # Pass output.
        # Run the helper against one fake command expecting five tests.
        result = run_existing_tests([_fake_command(code)], [5])  # Runner under test.
        # Require the command status and overall status to be PASS.
        self.assertEqual(result["status"], "PASS")  # Overall PASS.
        # Require the parsed count of five tests.
        self.assertEqual(result["commands"][0]["ran_tests"], 5)  # Parsed Ran count.
        # Require the per-command status to be PASS.
        self.assertEqual(result["commands"][0]["status"], "PASS")  # Per-command PASS.

    # Verify a non-zero exit with failure output yields FAIL.
    def test_nonzero_exit_with_failure_returns_fail(self):  # Failure parsing test.
        # Build a fake command that reports a failing unittest run and exits 1.
        code = "import sys; print('Ran 5 tests in 0.001s'); print('FAILED (failures=1)'); sys.exit(1)"  # Failure output.
        # Run the helper against the failing fake command.
        result = run_existing_tests([_fake_command(code)], [5])  # Runner under test.
        # Require FAIL status.
        self.assertEqual(result["status"], "FAIL")  # Non-zero exit fails.
        # Require the failure line in the recorded reason.
        self.assertIn("FAILED", result["commands"][0]["reason"])  # Failure line cited.
        # Require the returncode to be captured.
        self.assertEqual(result["commands"][0]["returncode"], 1)  # Non-zero code recorded.

    # Verify a matching OK output with the wrong Ran count yields INCONCLUSIVE.
    def test_wrong_count_returns_inconclusive(self):  # Wrong-count parsing test.
        # Build a fake command that reports six tests even though five are expected.
        code = "print('Ran 6 tests in 0.001s'); print('OK')"  # Wrong-count output.
        # Run the helper expecting five tests.
        result = run_existing_tests([_fake_command(code)], [5])  # Runner under test.
        # Require INCONCLUSIVE status.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Count mismatch is inconclusive.
        # Require both counts to be cited in the reason.
        self.assertIn("expected 5", result["commands"][0]["reason"])  # Expected count cited.
        # Require the observed count in the reason.
        self.assertIn("got 6", result["commands"][0]["reason"])  # Observed count cited.

    # Verify garbage output without a parseable Ran line yields INCONCLUSIVE.
    def test_garbage_output_returns_inconclusive(self):  # Garbage parsing test.
        # Build a fake command with no unittest-style status output.
        code = "print('not unittest output')"  # Garbage output.
        # Run the helper expecting five tests.
        result = run_existing_tests([_fake_command(code)], [5])  # Runner under test.
        # Require INCONCLUSIVE status.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Unparseable output is inconclusive.
        # Require the reason to identify unparseable output.
        self.assertIn("unparseable", result["commands"][0]["reason"].lower())  # Explicit parse reason.

    # Verify the fake-broker replay command is rejected before any subprocess starts.
    def test_fake_broker_replay_command_is_rejected(self):  # Replay guard test.
        # Build a command naming the forbidden fake-broker replay script.
        command = [sys.executable, "-m", "src.streaming.step01_verify_equivalence"]  # Forbidden replay.
        # Require a ValueError before subprocess execution.
        with self.assertRaises(ValueError):  # Guard must raise.
            # Attempt to run the forbidden replay through the audit helper.
            run_existing_tests([command], [1])  # Must be refused.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run all toy contract tests.
