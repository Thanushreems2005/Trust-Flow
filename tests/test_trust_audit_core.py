# Purpose: Specify the toy-number contracts for the pure trust-audit helpers before A2a implementation.
# Inputs: Inline toy counts, rates, status lists, and feature names only; no file, data, model, artifact, or .npz input is opened.
# Outputs: Unittest pass/fail outcomes for aggregate, drift, shuffle, Audit 3, and forbidden-name rules.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_core -v
# Used by: A2a red/green verification and the A3 trust-audit runner.
# Open item: forbidden-name matching uses a documented A2a case choice (exact case-sensitive; substrings and id_ prefix case-insensitive) pending confirmation.

# Use math to assert exact NaN reporting for undefined drift criteria.
import math  # Standard-library NaN check avoids any data or Numpy I/O.
# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Import the pure helpers under test; this missing module is the intended RED state before A2a implementation.
from src.audits.trust_audit_core import (  # Load the new pure module only.
    aggregate_status,  # Test section 1 status aggregation.
    drift_status,  # Test section 3 drift inequalities.
    forbidden_hits,  # Test section 2 forbidden-name matching.
    no_time_status,  # Test section 4 and 11.2 Audit 3 no-time rules.
    shuffle_status,  # Test section 2 Audit 1a shuffle rule.
    time_only_status,  # Test section 4 time-only rule.
)  # Finish importing the pure helpers.


# Hold the aggregate_status tests from section 1.
class AggregateStatusTests(unittest.TestCase):  # Group status aggregation cases.
    # An empty component list cannot establish PASS.
    def test_empty_list_is_inconclusive(self):  # Empty list case.
        self.assertEqual(aggregate_status([]), "INCONCLUSIVE")  # Require INCONCLUSIVE for no components.

    # Every component passing yields PASS.
    def test_all_pass_is_pass(self):  # All-PASS list case.
        self.assertEqual(aggregate_status(["PASS", "PASS"]), "PASS")  # Require PASS when every component passes.

    # A mix of PASS and INCONCLUSIVE cannot establish PASS.
    def test_pass_plus_inconclusive_is_inconclusive(self):  # Mixed incomplete list case.
        self.assertEqual(aggregate_status(["PASS", "INCONCLUSIVE"]), "INCONCLUSIVE")  # Require INCONCLUSIVE without any FAIL.

    # Any FAIL dominates INCONCLUSIVE per section 1.
    def test_fail_plus_inconclusive_is_fail(self):  # FAIL dominance case.
        self.assertEqual(aggregate_status(["FAIL", "INCONCLUSIVE"]), "FAIL")  # Require FAIL to override INCONCLUSIVE.

    # Any FAIL dominates PASS per section 1.
    def test_fail_plus_pass_is_fail(self):  # FAIL over PASS case.
        self.assertEqual(aggregate_status(["PASS", "FAIL"]), "FAIL")  # Require FAIL when any component fails.


# Hold the drift_status tests from section 3.
class DriftStatusTests(unittest.TestCase):  # Group section 3 drift cases.
    # A precision difference of exactly 0.10 is inclusive and passes.
    def test_precision_difference_exactly_point_ten_passes(self):  # Inclusive precision boundary case.
        result = drift_status(8, 2, 100, 9, 1, 100)  # Use precisions 0.8 and 0.9 with equal alert rates.
        self.assertAlmostEqual(result["precision_difference"], 0.10)  # Confirm the exact boundary difference.
        self.assertAlmostEqual(result["alert_rate_ratio"], 1.0)  # Confirm the equal alert-rate ratio.
        self.assertEqual(result["status"], "PASS")  # Require PASS at the inclusive boundary.

    # An alert-rate ratio of exactly 2.0 is inclusive and passes.
    def test_ratio_exactly_two_passes(self):  # Inclusive upper ratio boundary case.
        result = drift_status(5, 5, 200, 10, 10, 200)  # Use rates 0.05 and 0.10 with equal precision 0.5.
        self.assertAlmostEqual(result["precision_difference"], 0.0)  # Confirm zero precision drift.
        self.assertAlmostEqual(result["alert_rate_ratio"], 2.0)  # Confirm the exact upper ratio.
        self.assertEqual(result["status"], "PASS")  # Require PASS at the inclusive boundary.

    # An alert-rate ratio of exactly 0.5 is inclusive and passes.
    def test_ratio_exactly_zero_point_five_passes(self):  # Inclusive lower ratio boundary case.
        result = drift_status(10, 10, 200, 5, 5, 200)  # Use rates 0.10 and 0.05 with equal precision 0.5.
        self.assertAlmostEqual(result["precision_difference"], 0.0)  # Confirm zero precision drift.
        self.assertAlmostEqual(result["alert_rate_ratio"], 0.5)  # Confirm the exact lower ratio.
        self.assertEqual(result["status"], "PASS")  # Require PASS at the inclusive boundary.

    # A ratio above 2.0 fails even when precision drift is zero.
    def test_ratio_two_point_zero_one_three_fails(self):  # Ratio violation case.
        result = drift_status(75, 75, 1000, 151, 151, 1000)  # Use rates 0.150 and 0.302 with precision 0.5.
        self.assertAlmostEqual(result["precision_difference"], 0.0)  # Confirm precision does not trigger failure.
        self.assertAlmostEqual(result["alert_rate_ratio"], 151 / 75)  # Confirm the ratio is about 2.0133.
        self.assertEqual(result["status"], "FAIL")  # Require FAIL above the upper ratio limit.

    # Zero test alerts with positive validation alerts produce a zero ratio and fail.
    def test_zero_test_alerts_with_positive_val_alerts_fails(self):  # Zero test alert case.
        result = drift_status(8, 2, 100, 0, 0, 100)  # Give validation alerts and no test alerts.
        self.assertTrue(math.isnan(result["precision_difference"]))  # Test precision is undefined with no alerts.
        self.assertEqual(result["alert_rate_ratio"], 0.0)  # Ratio is zero because test alert rate is zero.
        self.assertEqual(result["status"], "FAIL")  # Require FAIL because ratio 0 violates the lower bound.

    # Zero validation alerts leave the ratio undefined and make the check inconclusive.
    def test_zero_val_alerts_is_inconclusive(self):  # Zero denominator case.
        result = drift_status(0, 0, 100, 5, 5, 100)  # Give no validation alerts and some test alerts.
        self.assertTrue(math.isnan(result["precision_difference"]))  # Validation precision is undefined.
        self.assertTrue(math.isnan(result["alert_rate_ratio"]))  # Ratio is undefined with a zero denominator.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Require INCONCLUSIVE when neither criterion is violated.

    # A precision difference of 0.40 fails even when the ratio is exactly 1.0.
    def test_precision_difference_point_forty_fails(self):  # Precision violation case.
        result = drift_status(50, 50, 1000, 90, 10, 1000)  # Use precisions 0.5 and 0.9 with equal alert rates.
        self.assertAlmostEqual(result["precision_difference"], 0.40)  # Confirm the violating difference.
        self.assertAlmostEqual(result["alert_rate_ratio"], 1.0)  # Confirm ratio alone would pass.
        self.assertEqual(result["status"], "FAIL")  # Require FAIL above the precision difference limit.

    # The return dictionary must expose both raw criteria and the final status.
    def test_returns_required_dict_keys(self):  # Return-contract case.
        result = drift_status(5, 5, 200, 10, 10, 200)  # Compute any drift result.
        self.assertEqual(set(result.keys()), {"precision_difference", "alert_rate_ratio", "status"})  # Require exact keys.


# Hold the shuffle_status tests from section 2 Audit 1a.
class ShuffleStatusTests(unittest.TestCase):  # Group shuffle threshold cases.
    # The frozen Model A limit from 1286 positives over 86155 rows is inclusive.
    def test_frozen_model_a_limit_passes(self):  # Inclusive shuffle boundary case.
        limit = 0.0223898787069816  # Use the frozen spec section 2 limit string.
        self.assertEqual(shuffle_status(limit, 1286, 86155), "PASS")  # Require PASS at the exact limit.

    # A PR-AUC below the frozen limit passes.
    def test_below_limit_passes(self):  # Below-limit case.
        self.assertEqual(shuffle_status(0.01, 1286, 86155), "PASS")  # Require PASS below the limit.

    # A PR-AUC above the frozen limit fails.
    def test_above_limit_fails(self):  # Above-limit case.
        self.assertEqual(shuffle_status(0.03, 1286, 86155), "FAIL")  # Require FAIL above the limit.

    # A NaN PR-AUC is undefined and inconclusive.
    def test_nan_is_inconclusive(self):  # Undefined shuffle metric case.
        self.assertEqual(shuffle_status(float("nan"), 1286, 86155), "INCONCLUSIVE")  # Require INCONCLUSIVE for NaN.


# Hold the no_time_status tests from section 4 and amendment 11.2.
class NoTimeStatusTests(unittest.TestCase):  # Group Audit 3 no-time cases.
    # A relative drop of exactly 0.20 is inclusive and passes.
    def test_drop_exactly_point_twenty_passes(self):  # Inclusive drop boundary case.
        self.assertEqual(no_time_status(1.0, 0.8, 1.0), "PASS")  # Require PASS at a 20% drop.

    # A relative drop of 0.21 fails.
    def test_drop_point_twenty_one_fails(self):  # Drop violation case.
        self.assertEqual(no_time_status(1.0, 0.79, 1.0), "FAIL")  # Require FAIL above a 20% drop.

    # A control gap of 0.06 makes the check inconclusive even with zero drop.
    def test_control_gap_point_zero_six_overrides_with_inconclusive(self):  # Control override case.
        self.assertEqual(no_time_status(1.0, 1.0, 1.06), "INCONCLUSIVE")  # Require INCONCLUSIVE from control noise.

    # A control gap of 0.06 overrides an otherwise failing drop as inconclusive.
    def test_control_gap_overrides_failing_drop(self):  # Control override over FAIL case.
        self.assertEqual(no_time_status(1.0, 0.5, 1.06), "INCONCLUSIVE")  # Require INCONCLUSIVE before judging the drop.

    # A control gap of exactly 0.05 is inclusive and does not block the drop result.
    def test_control_gap_exactly_point_zero_five_does_not_block(self):  # Inclusive control boundary case.
        self.assertEqual(no_time_status(1.0, 0.8, 1.05), "PASS")  # Require PASS when gap and drop are both inclusive.

    # A non-positive reference PR-AUC is undefined and inconclusive.
    def test_non_positive_reference_is_inconclusive(self):  # Invalid reference case.
        self.assertEqual(no_time_status(0.0, 0.0, 0.0), "INCONCLUSIVE")  # Require INCONCLUSIVE for zero reference.

    # A non-finite reference PR-AUC is undefined and inconclusive.
    def test_non_finite_reference_is_inconclusive(self):  # Non-finite reference case.
        self.assertEqual(no_time_status(float("nan"), 0.5, 1.0), "INCONCLUSIVE")  # Require INCONCLUSIVE for NaN reference.


# Hold the time_only_status tests from section 4.
class TimeOnlyStatusTests(unittest.TestCase):  # Group time-only shortcut cases.
    # Validation PR-AUC exactly at 2x the fraud rate passes.
    def test_inclusive_two_times_rate_passes(self):  # Inclusive time-only boundary case.
        self.assertEqual(time_only_status(0.2, 10, 100), "PASS")  # Require PASS at limit 0.20.

    # Validation PR-AUC below 2x the fraud rate passes.
    def test_below_two_times_rate_passes(self):  # Below-limit case.
        self.assertEqual(time_only_status(0.19, 10, 100), "PASS")  # Require PASS below limit 0.20.

    # Validation PR-AUC above 2x the fraud rate fails.
    def test_above_two_times_rate_fails(self):  # Above-limit case.
        self.assertEqual(time_only_status(0.200000001, 10, 100), "FAIL")  # Require FAIL above limit 0.20.

    # A NaN validation PR-AUC is undefined and inconclusive.
    def test_nan_is_inconclusive(self):  # Undefined time-only metric case.
        self.assertEqual(time_only_status(float("nan"), 10, 100), "INCONCLUSIVE")  # Require INCONCLUSIVE for NaN.


# Hold the forbidden_hits tests from section 2 Audit 1b.
class ForbiddenHitsTests(unittest.TestCase):  # Group forbidden-name cases.
    # Exact, prefix, and target-like substring matches are all reported sorted.
    def test_frauds_and_id_prefix_are_sorted_hits(self):  # Mixed-hit case.
        names = ["amount_log", "isFraud", "id_05", "fraud_score"]  # Include one clean and three forbidden names.
        hits = forbidden_hits(names, ["isFraud"], ["fraud"], id_prefix="id_")  # Apply all three 1b rules.
        self.assertEqual(hits, ["fraud_score", "id_05", "isFraud"])  # Require sorted offending names.

    # A clean feature name produces no hits.
    def test_amount_log_is_clean(self):  # Clean-name case.
        self.assertEqual(forbidden_hits(["amount_log"], ["isFraud"], ["fraud"], id_prefix="id_"), [])  # Require no hits.

    # An empty input list produces no hits.
    def test_clean_empty_list_returns_empty(self):  # Empty-input case.
        self.assertEqual(forbidden_hits([], ["isFraud"], ["fraud"], id_prefix="id_"), [])  # Require an empty result.

    # Exact names are matched case-sensitively as the documented A2a choice.
    def test_exact_match_is_case_sensitive(self):  # Exact-case case.
        self.assertEqual(forbidden_hits(["isfraud"], ["isFraud"], []), [])  # Require no hit for lowercase isfraud.

    # Substring matching is case-insensitive as the documented A2a choice.
    def test_substring_match_is_case_insensitive(self):  # Substring-case case.
        self.assertEqual(forbidden_hits(["FRAUD_SCORE"], [], ["fraud"]), ["FRAUD_SCORE"])  # Require a case-insensitive hit.

    # Prefix matching is case-insensitive as the documented A2a choice.
    def test_prefix_match_is_case_insensitive(self):  # Prefix-case case.
        self.assertEqual(forbidden_hits(["ID_99"], [], [], id_prefix="id_"), ["ID_99"])  # Require a case-insensitive prefix hit.

    # Duplicate offending names are reported once for deterministic output.
    def test_duplicate_hits_are_unique(self):  # Duplicate-hit case.
        self.assertEqual(forbidden_hits(["fraud_score", "fraud_score"], [], ["fraud"]), ["fraud_score"])  # Require one hit.


# Run the tests directly when this module is executed as a script.
if __name__ == "__main__":  # Support direct script execution.
    unittest.main()  # Start unittest discovery.
