# Purpose: Specify the A3b-1 toy contracts for Audit 2 drift record loading, status calculation, aggregate JSON writing, and A6 v2 optional prevalence and Model B positives-key fixes.
# Inputs: Toy JSON files under a temporary repo_root mirroring the recorded model/JSON key layout; no real data, model, artifact, or .npz file is opened.
# Outputs: Unittest pass/fail outcomes for load_drift_records, run_audit2, and write_raw_json.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_drift -v
# Used by: A3b-1 red/green verification and the A3 trust-audit runner.

# Use json to write and read toy JSON fixtures.
import json  # Standard-library JSON encoder/decoder.
# Use math to assert non-finite descriptive values.
import math  # Standard-library finite check.
# Use tempfile to create an isolated toy repo_root.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use Path for relative toy paths.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy to verify the ndarray refusal rule.
import numpy as np  # Standard repository numeric dependency.
# Import the drift helpers under test; this missing module is the intended RED state before A3b-1 implementation.
from src.audits.trust_audit_drift import (  # Load the new drift module only.
    DRIFT_SPEC,  # Verify the real 15-estimator spec table.
    load_drift_records,  # Test JSON loading with relative paths.
    run_audit2,  # Test per-estimator drift status and overall aggregation.
    write_raw_json,  # Test aggregate JSON sanitization and guards.
)  # Finish importing the drift helpers.

# Freeze the 15 estimator ids required by the frozen scope table.
EXPECTED_IDS = {  # Build the exact expected id set.
    "model_a_logistic",  # Model A supervised logistic.
    "model_a_xgboost",  # Model A supervised XGBoost.
    "model_a_isolation_forest",  # Model A unsupervised isolation forest.
    "model_b_logistic",  # Model B supervised logistic.
    "model_b_xgboost",  # Model B supervised XGBoost.
    "model_b_isolation_forest",  # Model B unsupervised isolation forest.
    "ieee_primary_logistic",  # IEEE-CIS primary logistic.
    "ieee_primary_xgboost",  # IEEE-CIS primary XGBoost.
    "ieee_primary_isolation_forest",  # IEEE-CIS primary isolation forest.
    "ieee_sensitivity_c_logistic",  # IEEE-CIS sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost",  # IEEE-CIS sensitivity_c XGBoost.
    "ieee_sensitivity_c_isolation_forest",  # IEEE-CIS sensitivity_c isolation forest.
    "ieee_secondary_vendor_logistic",  # IEEE-CIS secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost",  # IEEE-CIS secondary_vendor XGBoost.
    "ieee_secondary_vendor_isolation_forest",  # IEEE-CIS secondary_vendor isolation forest.
}  # Finish the expected id set.


# Return one PASS-shaped toy value dictionary for every estimator in the real spec table.
def _default_values():  # Build default counts that satisfy both section 3 inequalities.
    # Use a dict comprehension so every spec entry gets the same toy shape.
    return {  # Start the per-estimator value map.
        estimator_id: {  # Start one estimator's toy values.
            "val_tp": 10,  # Validation true positives.
            "val_fp": 10,  # Validation false positives.
            "val_rows": 1000,  # Validation row count.
            "val_positives": 20,  # Validation positive count for prevalence.
            "val_threshold": 0.5,  # Validation frozen threshold.
            "val_threshold_rule": "toy threshold rule",  # Validation threshold-rule text.
            "test_tp": 10,  # Test true positives.
            "test_fp": 10,  # Test false positives.
            "test_rows": 1000,  # Test row count.
            "test_positives": 20,  # Test positive count for prevalence.
            "test_threshold": 0.5,  # Test frozen threshold.
            "test_threshold_rule": "toy threshold rule",  # Test threshold-rule text.
        }  # Finish one estimator's toy values.
        for estimator_id in DRIFT_SPEC  # Cover every estimator in the spec table.
    }  # Finish the per-estimator value map.


# Set one value at a nested key path, creating parent dictionaries as needed.
def _set_path(payload, keys, value):  # Mutate the toy payload in place.
    # Start at the payload root.
    node = payload  # Current dictionary while walking the path.
    # Walk every parent key.
    for key in keys[:-1]:  # Stop before the leaf key.
        # Create a child dictionary when the parent is absent.
        node = node.setdefault(key, {})  # Keep existing siblings intact.
    # Set the leaf value, including None for a JSON null.
    node[keys[-1]] = value  # Store the toy value at the declared key.


# Write toy JSON at every relative path declared by the real drift spec table.
def _write_toy_repo(root, overrides=None, drop=None):  # Return the final toy value map.
    # Start from the PASS-shaped defaults.
    values = _default_values()  # Copy defaults so tests can override selectively.
    # Apply every caller override.
    for estimator_id, changes in (overrides or {}).items():  # Walk the requested estimator overrides.
        # Update only the requested fields.
        values[estimator_id].update(changes)  # Keep all other fields at their defaults.
    # Normalise the optional missing-field set.
    dropped = set(drop or ())  # Missing keys are identified by estimator, window, and field.
    # Accumulate payloads by relative path so shared files are merged.
    payloads = {}  # Relative path to toy JSON object.
    # Walk every estimator in the real spec table.
    for estimator_id, spec in DRIFT_SPEC.items():  # Cover all 15 estimators.
        # Walk both declared windows.
        for window, prefix in (("validation", "val"), ("test", "test")):  # Validation and test sides.
            # Read the window path from the spec.
            rel_path = spec[window]["path"]  # The toy file that holds this window.
            # Create the shared payload object when needed.
            payload = payloads.setdefault(rel_path, {})  # Merge estimators that share a file.
            # Walk every declared key for this window.
            for field, keys in spec[window]["keys"].items():  # Cover all recorded fields.
                # Skip a key that the test wants to be absent.
                if (estimator_id, window, field) in dropped:  # Missing-field test case.
                    continue  # Leave the key absent from the toy JSON.
                # Read the toy value for this window and field.
                value = values[estimator_id][f"{prefix}_{field}"]  # Prefix selects validation or test values.
                # Write the value at the spec's exact key path.
                _set_path(payload, keys, value)  # Mirror the recorded JSON layout.
    # Write every accumulated payload under the temporary repo root.
    for rel_path, payload in payloads.items():  # Walk the shared toy files.
        # Resolve the target path under the caller's root.
        target = Path(root) / rel_path  # Keep every toy path relative.
        # Create the parent directories.
        target.parent.mkdir(parents=True, exist_ok=True)  # Mirror the real directory layout.
        # Write the toy JSON as UTF-8 text.
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")  # Keep the fixture readable.
    # Return the final values so tests can assert against the same numbers.
    return values  # Caller can reuse the exact toy values.


# Hold the real spec-table completeness checks.
class RealSpecTests(unittest.TestCase):  # Group spec-table cases.
    # The spec table must cover exactly the frozen 15 estimators.
    def test_real_spec_has_all_15_estimators(self):  # Completeness case.
        self.assertEqual(set(DRIFT_SPEC), EXPECTED_IDS)  # Require every frozen estimator id.
        self.assertEqual(len(DRIFT_SPEC), 15)  # Require exactly 15 entries.

    # Every spec path must remain relative so no real artifact can be addressed absolutely.
    def test_real_spec_paths_are_relative(self):  # Relative-path case.
        # Walk every estimator entry.
        for estimator_id, spec in DRIFT_SPEC.items():  # Cover all 15 estimators.
            # Walk both declared windows.
            for window in ("validation", "test"):  # Validation and test sides.
                # Read the declared relative path.
                rel_path = spec[window]["path"]  # The path under test.
                # Reject absolute paths.
                self.assertFalse(Path(rel_path).is_absolute(), estimator_id)  # Absolute paths are forbidden.
                # Reject parent traversal.
                self.assertNotIn("..", Path(rel_path).parts, estimator_id)  # Traversal is forbidden.

    # Supervised validation positives must come from per-estimator validation_metrics for both models.
    def test_supervised_validation_positives_use_estimator_metrics(self):  # A6 v2 key-path case.
        # Walk both supervised models and both supervised estimators.
        for model in ("model_a", "model_b"):  # Both Model A and Model B.
            # Cover logistic and XGBoost records.
            for estimator in ("logistic", "xgboost"):  # Both supervised estimators.
                # Read the positive-count key path from the real spec table.
                keys = DRIFT_SPEC[f"{model}_{estimator}"]["validation"]["keys"]["positives"]  # Declared path.
                # Require the recorded estimator validation_metrics positives path.
                self.assertEqual(keys, ("estimators", estimator, "validation_metrics", "positives"))  # A6 v2 fix.


# Hold the load_drift_records tests.
class LoadDriftRecordsTests(unittest.TestCase):  # Group JSON-loading cases.
    # Loading the toy repo must return all 15 records with the expected raw values.
    def test_loads_all_15_estimators(self):  # Complete-load case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write the toy JSON at the real spec paths.
            _write_toy_repo(root)  # Populate every estimator.
            # Load the records through the function under test.
            records = load_drift_records(root, DRIFT_SPEC)  # Read every relative JSON file.
            # Require all 15 records.
            self.assertEqual(set(records), EXPECTED_IDS)  # Match the frozen estimator scope.
            # Check one Model A supervised record.
            row = records["model_a_logistic"]  # Read the toy Model A logistic record.
            self.assertEqual(row["val_tp"], 10)  # Validation TP key.
            self.assertEqual(row["val_fp"], 10)  # Validation FP key.
            self.assertEqual(row["val_rows"], 1000)  # Validation rows key.
            self.assertEqual(row["val_positives"], 20)  # Validation positives key.
            self.assertEqual(row["test_tp"], 10)  # Test TP key.
            self.assertEqual(row["test_fp"], 10)  # Test FP key.
            self.assertEqual(row["test_rows"], 1000)  # Test rows key.
            self.assertEqual(row["test_positives"], 20)  # Test positives key.
            self.assertEqual(row["threshold"], 0.5)  # Validation threshold key.
            self.assertEqual(row["threshold_rule"], "toy threshold rule")  # Validation threshold-rule key.

    # A JSON null must stay None rather than becoming a default number.
    def test_none_field_stays_none(self):  # Null-field case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write a null validation TP for one estimator.
            _write_toy_repo(root, overrides={"model_a_logistic": {"val_tp": None}})  # Store a JSON null.
            # Load the records through the function under test.
            records = load_drift_records(root, DRIFT_SPEC)  # Read every relative JSON file.
            # Require the null to survive loading.
            self.assertIsNone(records["model_a_logistic"]["val_tp"])  # None must stay None.

    # An absent JSON key must also stay None.
    def test_missing_field_stays_none(self):  # Missing-key case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Omit the validation FP key for one estimator.
            _write_toy_repo(root, drop={("model_a_logistic", "validation", "fp")})  # Leave the key absent.
            # Load the records through the function under test.
            records = load_drift_records(root, DRIFT_SPEC)  # Read every relative JSON file.
            # Require the missing key to load as None.
            self.assertIsNone(records["model_a_logistic"]["val_fp"])  # Missing must stay None.

    # An absolute input path must be rejected before any read.
    def test_absolute_path_is_rejected(self):  # Relative-only case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Build a one-estimator spec with an absolute validation path.
            bad_spec = {  # Minimal invalid spec table.
                "toy": {  # One toy estimator.
                    "dataset": "toy",  # Metadata placeholder.
                    "configuration": "toy",  # Metadata placeholder.
                    "estimator": "toy",  # Metadata placeholder.
                    "validation": {  # Validation side.
                        "path": str(Path(root) / "toy.json"),  # Absolute path is forbidden.
                        "keys": {},  # No fields needed for this guard test.
                    },  # Finish the validation side.
                    "test": {  # Test side.
                        "path": "toy.json",  # Relative path is fine.
                        "keys": {},  # No fields needed for this guard test.
                    },  # Finish the test side.
                },  # Finish the toy estimator.
            }  # Finish the invalid spec table.
            # Require the absolute path to raise before reading.
            with self.assertRaises(ValueError):  # Absolute paths are forbidden.
                load_drift_records(root, bad_spec)  # The guard must reject the path.

    # A Model B final_results layout without top-level validation_positives must load estimator positives.
    def test_model_b_recorded_layout_loads_validation_positives(self):  # A6 v2 Model B layout case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Build the Model B recorded final_results path under the toy root.
            target = Path(root) / "models/model_b/final_results.json"  # Recorded Model B results file.
            # Create parent directories for the toy model record.
            target.parent.mkdir(parents=True, exist_ok=True)  # Mirror real directory layout.
            # Write the Model B-shaped payload without any top-level validation_positives key.
            target.write_text(json.dumps({  # Toy Model B final_results object.
                "estimators": {  # Recorded per-estimator block.
                    "logistic": {  # Toy logistic estimator record.
                        "validation_metrics": {"tp": 15, "fp": 10, "rows": 40, "positives": 20},  # Nested validation positives.
                        "test_metrics": {"tp": 15, "fp": 10, "rows": 40},  # Test counts.
                        "threshold": 0.5,  # Toy threshold.
                        "threshold_rule": "toy fixed threshold",  # Toy threshold rule.
                    },  # Finish logistic record.
                },  # Finish estimator block.
                "test_positives": 20,  # Recorded top-level test positives.
            }), encoding="utf-8")  # Save toy recorded Model B JSON.
            # Load the two supervised Model B records through their real spec entries.
            toy_spec = {key: DRIFT_SPEC[key] for key in ("model_b_logistic", "model_b_xgboost")}  # Model B-only spec subset.
            records = load_drift_records(root, toy_spec)  # Read only the shared toy Model B file.
            # Require the nested validation positives to be loaded for logistic.
            self.assertEqual(records["model_b_logistic"]["val_positives"], 20)  # A6 v2 nested positives.
            # Require the top-level test positives to remain loaded.
            self.assertEqual(records["model_b_logistic"]["test_positives"], 20)  # Recorded test positives.
            # Require the absent XGBoost estimator record to stay None rather than inventing a count.
            self.assertIsNone(records["model_b_xgboost"]["val_positives"])  # Absent estimator remains None.


# Hold the run_audit2 tests.
class RunAudit2Tests(unittest.TestCase):  # Group drift-status cases.
    # The default toy repo must produce 15 PASS rows and an overall PASS.
    def test_all_15_default_rows_pass(self):  # All-PASS case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write the default PASS-shaped toy JSON.
            _write_toy_repo(root)  # Populate every estimator.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Require all 15 rows.
            self.assertEqual(len(result["estimators"]), 15)  # Every estimator is reported.
            # Require every row to pass.
            self.assertTrue(all(row["status"] == "PASS" for row in result["estimators"].values()))  # No failures.
            # Require the overall status to pass.
            self.assertEqual(result["overall"], "PASS")  # Overall follows section 1.

    # Model A Isolation Forest with zero test alerts must fail the alert-rate ratio rule.
    def test_model_a_if_zero_test_alerts_is_fail(self):  # Zero-alert case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Remove every test alert from the Model A isolation forest.
            _write_toy_repo(root, overrides={"model_a_isolation_forest": {"test_tp": 0, "test_fp": 0}})  # Zero test alerts.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_a_isolation_forest"]  # Model A isolation forest result.
            # Require FAIL because the test alert rate is zero.
            self.assertEqual(row["status"], "FAIL")  # The ratio is outside [0.5, 2.0].
            # Require the undefined precision to be reported as NaN.
            self.assertTrue(math.isnan(row["precision_difference"]))  # Zero test alerts make precision undefined.
            # Require the zero ratio to be reported.
            self.assertEqual(row["alert_rate_ratio"], 0.0)  # Zero test alerts produce a zero ratio.

    # Model B XGBoost with the recorded 0.0438 alert-rate ratio must fail.
    def test_model_b_xgboost_ratio_0_0438_is_fail(self):  # Low-ratio case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Set counts that produce a 0.0438 test/validation alert-rate ratio.
            _write_toy_repo(  # Write the low-ratio toy counts.
                root,  # Temporary repo_root.
                overrides={  # Estimator overrides.
                    "model_b_xgboost": {  # Model B XGBoost.
                        "val_tp": 500,  # Validation TP.
                        "val_fp": 500,  # Validation FP.
                        "val_rows": 100000,  # Validation rows.
                        "test_tp": 219,  # Test TP.
                        "test_fp": 219,  # Test FP.
                        "test_rows": 1000000,  # Test rows.
                    },  # Finish the estimator override.
                },  # Finish the overrides.
            )  # Finish writing the toy repo.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_b_xgboost"]  # Model B XGBoost result.
            # Require the exact toy ratio.
            self.assertAlmostEqual(row["alert_rate_ratio"], 0.0438, places=12)  # The ratio is far below 0.5.
            # Require FAIL because the ratio is outside the inclusive band.
            self.assertEqual(row["status"], "FAIL")  # The low ratio violates the rule.

    # IEEE-CIS primary logistic with unchanged rates must pass.
    def test_ieee_primary_logistic_passes(self):  # Headline-pass case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write the default PASS-shaped toy JSON.
            _write_toy_repo(root)  # Populate every estimator.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["ieee_primary_logistic"]  # IEEE-CIS primary logistic result.
            # Require PASS.
            self.assertEqual(row["status"], "PASS")  # Both inequalities are satisfied.
            # Require the descriptive values.
            self.assertEqual(row["precision_difference"], 0.0)  # Identical precisions.
            self.assertEqual(row["alert_rate_ratio"], 1.0)  # Identical alert rates.
            self.assertEqual(row["validation_prevalence"], 0.02)  # Validation positives / rows.
            self.assertEqual(row["test_prevalence"], 0.02)  # Test positives / rows.
            self.assertEqual(row["prevalence_ratio"], 1.0)  # Test prevalence / validation prevalence.
            self.assertEqual(row["threshold_rule"], "toy threshold rule")  # Threshold-rule text is reported.

    # A missing required field must produce INCONCLUSIVE with a reason.
    def test_missing_field_is_inconclusive_with_reason(self):  # Missing-operand case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Remove the validation TP for one estimator.
            _write_toy_repo(root, overrides={"model_a_logistic": {"val_tp": None}})  # Store a JSON null.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_a_logistic"]  # Model A logistic result.
            # Require INCONCLUSIVE.
            self.assertEqual(row["status"], "INCONCLUSIVE")  # A missing operand blocks PASS and FAIL.
            # Require a reason naming the missing field.
            self.assertIn("val_tp", row["reason"])  # The reason must identify the missing operand.

    # A missing descriptive field must remain optional and not block a PASS status.
    def test_missing_descriptive_field_remains_optional_pass(self):  # A6 v2 optional-descriptive case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Remove the validation positives for the Model A isolation forest.
            _write_toy_repo(root, overrides={"model_a_isolation_forest": {"val_positives": None}})  # Store a JSON null.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_a_isolation_forest"]  # Model A isolation forest result.
            # Descriptive prevalence absence must not block PASS when both drift rules pass.
            self.assertEqual(row["status"], "PASS")  # A6 v2 optional prevalence.
            # Require the missing descriptive count to be reported as None.
            self.assertIsNone(row["val_positives"])  # Optional field absent.
            # Require validation prevalence to stay undefined rather than guessed.
            self.assertIsNone(row["validation_prevalence"])  # Undefined prevalence.
            # Require the prevalence ratio involving the missing value to stay undefined.
            self.assertIsNone(row["prevalence_ratio"])  # Undefined ratio.
            # Require no missing-field reason for a completed PASS row.
            self.assertIsNone(row["reason"])  # No reason on PASS.

    # A missing test_positives field must also remain descriptive-only and optional.
    def test_missing_test_positives_field_remains_optional_pass(self):  # A6 v2 test prevalence optional case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Remove the test positives for the Model A isolation forest.
            _write_toy_repo(root, overrides={"model_a_isolation_forest": {"test_positives": None}})  # Store a JSON null.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_a_isolation_forest"]  # Model A isolation forest result.
            # Descriptive test prevalence absence must not block PASS.
            self.assertEqual(row["status"], "PASS")  # A6 v2 optional test positives.
            # Require validation prevalence to remain computed from present data.
            self.assertAlmostEqual(row["validation_prevalence"], 20 / 1000)  # Validation prevalence present.
            # Require test prevalence and prevalence ratio to stay undefined.
            self.assertIsNone(row["test_prevalence"])  # Undefined test prevalence.
            # Require the prevalence ratio involving the missing value to stay undefined.
            self.assertIsNone(row["prevalence_ratio"])  # Undefined ratio.
            # Require no reason on the PASS row.
            self.assertIsNone(row["reason"])  # No reason on PASS.

    # Undefined precision and ratio with no violation must produce INCONCLUSIVE with a reason.
    def test_undefined_operands_are_inconclusive_with_reason(self):  # Undefined-operand case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Remove every validation alert so both criteria become undefined.
            _write_toy_repo(root, overrides={"model_a_logistic": {"val_tp": 0, "val_fp": 0}})  # Zero validation alerts.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Read the affected row.
            row = result["estimators"]["model_a_logistic"]  # Model A logistic result.
            # Require INCONCLUSIVE because no criterion is evaluable.
            self.assertEqual(row["status"], "INCONCLUSIVE")  # Undefined operands cannot establish PASS or FAIL.
            # Require a reason string.
            self.assertTrue(row["reason"])  # The reason must be non-empty.
            # Require the reason to mention an undefined criterion.
            self.assertIn("undefined", row["reason"])  # The reason explains the undefined operand.

    # Any FAIL must dominate the overall status.
    def test_overall_fail_when_any_fail(self):  # Overall-FAIL case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Force one estimator to fail while the rest pass.
            _write_toy_repo(root, overrides={"model_a_isolation_forest": {"test_tp": 0, "test_fp": 0}})  # One failure.
            # Load and run the audit.
            result = run_audit2(load_drift_records(root, DRIFT_SPEC))  # Apply the section 3 rules.
            # Require the overall status to fail.
            self.assertEqual(result["overall"], "FAIL")  # Section 1 gives FAIL priority.
            # Require all 15 rows to remain present.
            self.assertEqual(len(result["estimators"]), 15)  # No estimator is omitted.


# Hold the write_raw_json tests.
class WriteRawJsonTests(unittest.TestCase):  # Group aggregate-output cases.
    # NaN and both infinities must become JSON null.
    def test_nan_and_inf_become_null(self):  # Non-finite case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write an object containing every non-finite form.
            target = write_raw_json(  # Write the sanitized aggregate.
                "docs/trust-audit-raw.json",  # The only permitted raw JSON path.
                {  # Toy aggregate payload.
                    "nan": float("nan"),  # NaN value.
                    "inf": float("inf"),  # Positive infinity.
                    "neg_inf": float("-inf"),  # Negative infinity.
                    "nested": {"nan": float("nan")},  # Nested NaN.
                },  # Finish the toy aggregate payload.
                root,  # Temporary repo_root.
            )  # Finish the write.
            # Read the written text.
            text = target.read_text(encoding="utf-8")  # Inspect the serialized JSON.
            # Reject the JavaScript NaN token.
            self.assertNotIn("NaN", text)  # NaN must not be written.
            # Reject the JavaScript Infinity token.
            self.assertNotIn("Infinity", text)  # Infinity must not be written.
            # Parse the written JSON.
            parsed = json.loads(text)  # Read the sanitized object.
            # Require every non-finite value to be null.
            self.assertIsNone(parsed["nan"])  # NaN becomes null.
            self.assertIsNone(parsed["inf"])  # Positive infinity becomes null.
            self.assertIsNone(parsed["neg_inf"])  # Negative infinity becomes null.
            self.assertIsNone(parsed["nested"]["nan"])  # Nested NaN becomes null.

    # A path outside the two section 7 outputs must be refused.
    def test_disallowed_path_raises(self):  # Output-path guard case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Require the guard to reject a models path.
            with self.assertRaises(ValueError):  # Models paths are forbidden outputs.
                write_raw_json("models/x.json", {}, root)  # Attempt a forbidden write.

    # A list longer than 1000 entries must be refused.
    def test_long_list_refused(self):  # Aggregate-only case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Require the guard to reject a 1001-entry list.
            with self.assertRaises(ValueError):  # Long lists are row-level data.
                write_raw_json("docs/trust-audit-raw.json", {"rows": list(range(1001))}, root)  # Attempt a long list.

    # A numpy ndarray must be refused even when it is short.
    def test_ndarray_refused(self):  # Row-array case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Require the guard to reject an ndarray.
            with self.assertRaises(ValueError):  # ndarrays are row-level data.
                write_raw_json("docs/trust-audit-raw.json", {"array": np.array([1, 2])}, root)  # Attempt an ndarray.

    # The permitted raw JSON path must write successfully.
    def test_allowed_path_writes(self):  # Allowed-output case.
        # Create an isolated toy repo.
        with tempfile.TemporaryDirectory() as root:  # Use a temporary repo_root.
            # Write a small aggregate.
            target = write_raw_json("docs/trust-audit-raw.json", {"overall": "FAIL"}, root)  # Use the allowed path.
            # Require the file to exist.
            self.assertTrue(target.exists())  # The write must create the file.
            # Require the parsed contents to match.
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"overall": "FAIL"})  # Round-trip the value.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Match the repository's test entry style.
    # Start the unittest runner.
    unittest.main()  # Execute every test case.
