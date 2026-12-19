# Purpose: Specify A4a RED/GREEN contracts for post-hoc derivation of the two Model B Audit 2 rows, the Model B exploratory Audit 3 reference, and recorded-vs-derived Audit 2 totals.
# Inputs: Inline toy raw dictionaries only; no real raw JSON, data, models, artifacts, runner, provider, or drift module is read.
# Outputs: Unittest pass/fail outcomes for drift recomputation, descriptive prevalence, exploratory reference replacement, input purity, missing-count handling, and status totals.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_derive -v
# Used by: A4a red/green verification and the later post-hoc results derivation without changing the recorded raw JSON.

# Use copy to prove the derivation helpers do not mutate their input dictionaries.
import copy  # Standard-library deep-copy helper.
# Use unittest to match the repository test framework.
import unittest  # Standard-library test framework.
# Import the derivation helpers under test; this missing module is the intended RED state.
from src.audits.trust_audit_derive import derive_audit2_model_b, derive_audit2_totals, derive_audit3_model_b  # New derivation module.

# Freeze the recorded Model B OOF row count used by section 11.3.
_MODEL_B_OOF_ROWS = 110016  # Recorded Model B OOF validation rows.
# Freeze the recorded Model B OOF positive count used by section 11.3.
_MODEL_B_OOF_POSITIVES = 458  # Recorded Model B OOF validation positives.
# Freeze the section 4 line 129 Model B exploratory reference PR-AUC.
_MODEL_B_REFERENCE = 0.16230866641023795  # Recorded Model B XGBoost validation PR-AUC.
# Freeze the recorded no-time exploratory PR-AUC from the real run.
_NO_TIME_PR_AUC = 0.1913532956889903  # Recorded no-time exploratory OOF PR-AUC.
# Freeze the tolerance required by the A4a task.
_TOLERANCE = 1e-3  # Absolute comparison tolerance.


# Build one inline Audit 2 row with only the fields needed by the derivation helper.
def _row(val_tp, val_fp, val_rows, test_tp, test_fp, test_rows, test_positives, status, val_positives=None):  # Return one toy Audit 2 row.
    # Return the complete inline row mapping.
    return {  # Start the toy row.
        "val_tp": val_tp,  # Validation true positives.
        "val_fp": val_fp,  # Validation false positives.
        "val_rows": val_rows,  # Validation rows.
        "val_positives": val_positives,  # Recorded validation positives, intentionally missing for Model B.
        "test_tp": test_tp,  # Test true positives.
        "test_fp": test_fp,  # Test false positives.
        "test_rows": test_rows,  # Test rows.
        "test_positives": test_positives,  # Test positives.
        "status": status,  # Recorded status before derivation.
        "reason": "recorded reason",  # Recorded reason before derivation.
    }  # Finish the toy row.


# Build one inline exploratory Audit 3 row with the recorded wrong reference.
def _exploratory():  # Return one toy exploratory record.
    # Return the complete inline exploratory mapping.
    return {  # Start the toy exploratory row.
        "status": "FAIL",  # Recorded status before derivation.
        "reference_pr_auc": 0.5433,  # Recorded Model A reference wrongly used by the run.
        "no_time_pr_auc": _NO_TIME_PR_AUC,  # Recorded no-time exploratory PR-AUC.
        "time_only_pr_auc": 0.001,  # Recorded time-only PR-AUC.
        "relative_drop": 0.0,  # Recorded placeholder relative drop.
        "no_time_status": "FAIL",  # Recorded no-time status before derivation.
        "time_only_status": "PASS",  # Time-only status that must remain unchanged.
        "scored_rows": _MODEL_B_OOF_ROWS,  # Recorded OOF scored rows.
        "positives": _MODEL_B_OOF_POSITIVES,  # Recorded OOF positives.
    }  # Finish the toy exploratory row.


# Build one inline raw dictionary containing the two Model B Audit 2 rows and one other row.
def _raw():  # Return one toy raw dictionary.
    # Return the complete inline raw mapping.
    return {  # Start the toy raw dictionary.
        "audit2": {  # Audit 2 block.
            "estimators": {  # Per-estimator rows.
                "model_b_logistic": _row(150, 150, _MODEL_B_OOF_ROWS, 194, 44, 209446, 44, "INCONCLUSIVE"),  # Recorded Model B logistic row.
                "model_b_xgboost": _row(60, 60, _MODEL_B_OOF_ROWS, 9, 1, 209446, 1, "INCONCLUSIVE"),  # Recorded Model B XGBoost row.
                "model_a_logistic": _row(10, 10, 1000, 10, 10, 1000, 20, "PASS", 20),  # Unrelated passing row.
            },  # Finish per-estimator rows.
            "overall": "INCONCLUSIVE",  # Recorded overall status.
        },  # Finish Audit 2 block.
        "audit3_model_b_exploratory": _exploratory(),  # Exploratory Audit 3 block.
    }  # Finish the toy raw dictionary.


# Hold the Model B Audit 2 derivation tests.
class DeriveAudit2ModelBTests(unittest.TestCase):  # A4a Audit 2 derivation tests.
    # Verify the recorded logistic counts produce FAIL and the frozen raw criteria.
    def test_logistic_recomputed_status_and_criteria(self):  # Logistic recomputation case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Derive the two Model B rows.
        derived = derive_audit2_model_b(raw)  # Derived Model B rows.
        # Read the logistic row.
        row = derived["estimators"]["model_b_logistic"]  # Derived logistic row.
        # Require FAIL from the precision and alert-rate criteria.
        self.assertEqual(row["status"], "FAIL")  # Both criteria violate their limits.
        # Require the expected precision difference.
        self.assertAlmostEqual(row["precision_difference"], 0.3151, delta=_TOLERANCE)  # Frozen expected difference.
        # Require the expected alert-rate ratio.
        self.assertAlmostEqual(row["alert_rate_ratio"], 0.4167, delta=_TOLERANCE)  # Frozen expected ratio.
        # Require the derived marker.
        self.assertTrue(row["derived"])  # Derived row marker.

    # Verify the recorded XGBoost counts produce FAIL and the frozen raw criteria.
    def test_xgboost_recomputed_status_and_criteria(self):  # XGBoost recomputation case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Derive the two Model B rows.
        derived = derive_audit2_model_b(raw)  # Derived Model B rows.
        # Read the XGBoost row.
        row = derived["estimators"]["model_b_xgboost"]  # Derived XGBoost row.
        # Require FAIL from the precision and alert-rate criteria.
        self.assertEqual(row["status"], "FAIL")  # Both criteria violate their limits.
        # Require the expected precision difference.
        self.assertAlmostEqual(row["precision_difference"], 0.4000, delta=_TOLERANCE)  # Frozen expected difference.
        # Require the expected alert-rate ratio.
        self.assertAlmostEqual(row["alert_rate_ratio"], 0.0438, delta=_TOLERANCE)  # Frozen expected ratio.
        # Require the derived marker.
        self.assertTrue(row["derived"])  # Derived row marker.

    # Verify the derived validation prevalence uses 458 / 110016 rather than a missing recorded value.
    def test_derived_validation_prevalence(self):  # Prevalence derivation case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Derive the two Model B rows.
        derived = derive_audit2_model_b(raw)  # Derived Model B rows.
        # Read the logistic row.
        row = derived["estimators"]["model_b_logistic"]  # Derived logistic row.
        # Require the frozen OOF positive count.
        self.assertEqual(row["val_positives"], _MODEL_B_OOF_POSITIVES)  # Derived positives.
        # Require the frozen OOF prevalence.
        self.assertAlmostEqual(row["validation_prevalence"], _MODEL_B_OOF_POSITIVES / _MODEL_B_OOF_ROWS, delta=_TOLERANCE)  # Derived prevalence.
        # Require the test prevalence from the recorded test counts.
        self.assertAlmostEqual(row["test_prevalence"], 44 / 209446, delta=_TOLERANCE)  # Derived test prevalence.
        # Require the prevalence ratio from the derived rates.
        self.assertAlmostEqual(row["prevalence_ratio"], (44 / 209446) / (_MODEL_B_OOF_POSITIVES / _MODEL_B_OOF_ROWS), delta=_TOLERANCE)  # Derived ratio.

    # Verify a missing count remains INCONCLUSIVE rather than crashing or passing.
    def test_missing_val_tp_stays_inconclusive(self):  # Missing-count case.
        # Build an inline raw dictionary with a missing validation TP.
        raw = {"audit2": {"estimators": {"model_b_logistic": _row(None, 150, _MODEL_B_OOF_ROWS, 194, 44, 209446, 44, "INCONCLUSIVE")}}}  # Missing val_tp.
        # Derive the Model B rows.
        derived = derive_audit2_model_b(raw)  # Derived rows.
        # Read the logistic row.
        row = derived["estimators"]["model_b_logistic"]  # Derived logistic row.
        # Require INCONCLUSIVE for the missing operand.
        self.assertEqual(row["status"], "INCONCLUSIVE")  # Missing counts cannot pass.
        # Require the reason to name the missing field.
        self.assertIn("val_tp", row["reason"])  # Missing field is reported.

    # Verify the input dictionary is not mutated.
    def test_input_dict_not_mutated(self):  # Input-purity case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Keep a deep copy for comparison.
        before = copy.deepcopy(raw)  # Snapshot before derivation.
        # Derive the two Model B rows.
        derive_audit2_model_b(raw)  # Derivation call.
        # Require the input to remain unchanged.
        self.assertEqual(raw, before)  # No input mutation.


# Hold the exploratory Audit 3 derivation tests.
class DeriveAudit3ModelBTests(unittest.TestCase):  # A4a Audit 3 derivation tests.
    # Verify the Model B reference is replaced and the no-time check is recomputed.
    def test_exploratory_reference_and_status(self):  # Exploratory recomputation case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Derive the exploratory row.
        derived = derive_audit3_model_b(raw)  # Derived exploratory row.
        # Require the section 4 line 129 reference.
        self.assertAlmostEqual(derived["reference_pr_auc"], _MODEL_B_REFERENCE, delta=_TOLERANCE)  # Corrected reference.
        # Require the derived relative drop.
        self.assertAlmostEqual(derived["relative_drop"], -0.179, delta=_TOLERANCE)  # Expected negative drop.
        # Require the derived no-time status.
        self.assertEqual(derived["no_time_status"], "PASS")  # No-time check passes.
        # Require the unchanged time-only status.
        self.assertEqual(derived["time_only_status"], "PASS")  # Time-only remains unchanged.
        # Require the derived overall status.
        self.assertEqual(derived["status"], "PASS")  # Overall exploratory status.
        # Require the derived marker.
        self.assertTrue(derived["derived"])  # Derived marker.
        # Require the exploratory marker.
        self.assertTrue(derived["exploratory"])  # Exploratory marker.

    # Verify the exploratory input dictionary is not mutated.
    def test_exploratory_input_dict_not_mutated(self):  # Exploratory input-purity case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Keep a deep copy for comparison.
        before = copy.deepcopy(raw)  # Snapshot before derivation.
        # Derive the exploratory row.
        derive_audit3_model_b(raw)  # Derivation call.
        # Require the input to remain unchanged.
        self.assertEqual(raw, before)  # No input mutation.


# Hold the recorded-vs-derived totals tests.
class DeriveAudit2TotalsTests(unittest.TestCase):  # A4a totals tests.
    # Verify recorded and derived status counts differ only for the two Model B rows.
    def test_recorded_and_derived_counts(self):  # Totals case.
        # Build the inline raw dictionary.
        raw = _raw()  # Toy raw input.
        # Derive the totals.
        totals = derive_audit2_totals(raw)  # Recorded and derived counts.
        # Require the recorded counts.
        self.assertEqual(totals["recorded"], {"PASS": 1, "FAIL": 0, "INCONCLUSIVE": 2})  # Recorded statuses.
        # Require the derived counts.
        self.assertEqual(totals["derived"], {"PASS": 1, "FAIL": 2, "INCONCLUSIVE": 0})  # Derived statuses.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run this test module.
