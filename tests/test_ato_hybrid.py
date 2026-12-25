# Purpose: Define the A15 hybrid study contract for gates, IF thresholds, union/R2 controls, LOSO counts, guards, and markdown.
# Inputs: Toy in-memory arrays, frozen constants, and small payload fixtures only; no model fitting or repository writes.
# Outputs: unittest pass/fail results that must fail RED before the A15 implementation exists.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ato_hybrid -v
# Used by: the A15 ato-hybrid task and the full repository test suite.

# Use temporary directories to test the one-shot guard without touching repository outputs.
import tempfile

# Use unittest for the repository test style.
import unittest

# Resolve temporary directory paths with pathlib.
from pathlib import Path

# Import numpy for toy arrays and expected threshold calculations.
import numpy as np

# Import the A15 pure helpers and constants under test.
from src.audits.ato_hybrid import (
    # Verify the aggregate-only list guard accepts short lists only.
    assert_aggregates_only,
    # Verify the one-shot output guard refuses an existing raw JSON file.
    assert_output_absent,
    # Verify scenario labels are excluded from model feature lists.
    assert_scenario_not_feature,
    # Verify the Model B test-step guard rejects forbidden steps.
    assert_no_test_steps,
    # Verify gate 1 metrics, counts, tolerance, and threshold counts.
    check_gate1,
    # Verify gate 2 handles matching and differing validation schemes correctly.
    check_if_gate,
    # Verify the LOSO counts helper reports scenario accounts and caught counts only.
    loso_scenario_counts,
    # Verify the R2 threshold helper matches the exact pooled union alert volume.
    match_pooled_volume_threshold,
    # Verify markdown is generated from payload values and includes all limits.
    render_markdown,
    # Verify Study A computes union, IF-only, and R2 comparison values.
    study_a_summary,
    # Verify the top-1% IF threshold uses q99 and inclusive alert semantics.
    top_fraction_threshold,
)


# Build one complete aggregate payload fixture for markdown rendering tests.
def _sample_payload():
    # Record the seven required interpretation limits.
    limits = [
        "simulated data",
        "dev OOF only; Model B test steps 1057-1560 are never scored",
        "6-11 attacked accounts per scenario so counts are unstable",
        "descriptive only; no pass/fail rule",
        "no tuning",
        "no test claim",
        "scenario rows are removed from training but features may carry shared history",
    ]
    # Return a payload matching the production aggregate JSON schema.
    return {
        "spec": "docs/ato-hybrid.md",
        "generated_utc": "2026-12-25T00:00:00+00:00",
        "descriptive_only": True,
        "method": {
            "oof_rows": 110016,
            "positives": 458,
            "ato_accounts": 61,
            "folds": 3,
            "logistic_threshold": 0.9896317955829664,
            "if_params": {"n_estimators": 300, "max_samples": 2048},
            "if_features": 35,
            "if_alert_rule": "score >= q99 of each fold's training-fold anomaly scores",
            "r2_rule": "lowered logistic threshold matched to union pooled alert volume",
            "scenario_usage": "grouping only; never a model input",
        },
        "gate_1_logistic_oof": {
            "recorded_pr_auc": 0.3417558006479408,
            "recomputed_pr_auc": 0.3417558006479408,
            "abs_diff": 0.0,
            "tolerance": 0.001,
            "passed": True,
            "rows": 110016,
            "positives": 458,
            "steps": [803, 1056],
            "threshold": 0.9896317955829664,
            "threshold_tp": 150,
            "threshold_fp": 150,
        },
        "gate_2_if_oof": {
            "recorded_pr_auc": 0.05824773367066061,
            "recomputed_pr_auc": 0.123456789,
            "abs_diff": 0.06520905533,
            "tolerance": 0.001,
            "same_scheme": False,
            "applied": False,
            "passed": None,
            "recorded_rows": 146690,
            "recorded_steps": [721, 1056],
            "recomputed_rows": 110016,
            "recomputed_steps": [803, 1056],
            "note": "reported only; validation schemes differ",
        },
        "study_a": {
            "scored_rows": 110016,
            "positives": 458,
            "ato_accounts": 61,
            "rules": {
                "logistic": {
                    "accounts_caught": 25,
                    "event_precision": 0.5,
                    "alert_volume": 300,
                    "alert_rate": 0.0027268727,
                },
                "isolation_forest": {
                    "accounts_caught": 3,
                    "event_precision": 0.12,
                    "alert_volume": 900,
                    "alert_rate": 0.00818062827,
                },
                "union": {
                    "accounts_caught": 27,
                    "event_precision": 0.45,
                    "alert_volume": 1000,
                    "alert_rate": 0.0090895864,
                },
                "control_r2": {
                    "threshold": 0.5,
                    "accounts_caught": 24,
                    "event_precision": 0.4,
                    "alert_volume": 1000,
                    "alert_rate": 0.0090895864,
                },
            },
            "if_only_extra_accounts": 2,
            "if_alert_rate_per_fold": [
                {
                    "fold_id": 1,
                    "threshold": 0.6,
                    "training_rows": 36674,
                    "training_alert_rate": 0.01,
                    "validation_rows": 36672,
                    "validation_alerts": 100,
                    "validation_alert_rate": 0.002727,
                }
            ],
        },
        "study_b_loso": [
            {
                "scenario": "ato_mixed",
                "scored_ato_accounts": 10,
                "logistic_caught": 4,
                "isolation_forest_caught": 2,
                "union_caught": 5,
            }
        ],
        "hashes": {
            "model_a_xgboost": {
                "path": "models/model_a/final_xgboost.joblib",
                "before": "A",
                "after": "A",
                "expected": "A",
                "unchanged": True,
            },
            "model_b_logistic": {
                "path": "models/model_b/final_logistic.joblib",
                "before": "B",
                "after": "B",
                "expected": "B",
                "unchanged": True,
            },
            "model_b_isolation_forest": {
                "path": "models/model_b/if_final.joblib",
                "before": "C",
                "after": "C",
                "expected": "C",
                "unchanged": True,
            },
        },
        "limits": limits,
    }


# Group tests for guards and gate evaluation.
class GuardAndGateTests(unittest.TestCase):
    # Check that Model B test-window steps are refused before any scoring.
    def test_step_guard_rejects_forbidden_test_steps(self):
        # Allow development-window steps up to 1056.
        assert_no_test_steps(np.asarray([803, 1056], dtype=np.int64))
        # Reject the first forbidden test step.
        with self.assertRaises(ValueError):
            assert_no_test_steps(np.asarray([1057], dtype=np.int64))
        # Reject the last forbidden test step as well.
        with self.assertRaises(ValueError):
            assert_no_test_steps(np.asarray([1560], dtype=np.int64))

    # Check that scenario audit columns never appear in model features.
    def test_scenario_column_is_forbidden_as_model_feature(self):
        # Accept a clean feature list without scenario metadata.
        assert_scenario_not_feature(["amount", "log_amount"])
        # Reject the grouping-only scenario column.
        with self.assertRaises(ValueError):
            assert_scenario_not_feature(["amount", "ato_scenario"])

    # Check that gate 1 passes with matching toy metrics and fails on control mismatches.
    def test_gate1_validates_pr_auc_counts_and_threshold(self):
        # Build binary toy labels with two positives and two negatives.
        labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        # Build toy scores whose average precision is exactly seven-twelfths.
        scores = np.asarray([0.1, 0.9, 0.8, 0.2], dtype=np.float64)
        # Place all toy rows in dev-only OOF steps.
        steps = np.asarray([803, 804, 805, 806], dtype=np.int64)
        # Run the gate with matching expected controls.
        result = check_gate1(
            labels,
            scores,
            steps,
            recorded_pr_auc=7.0 / 12.0,
            expected_rows=4,
            expected_positives=2,
            expected_steps=(803, 806),
            expected_tp=1,
            expected_fp=1,
            threshold=0.75,
            tolerance=0.001,
        )
        # Require the gate to pass and report the expected counts.
        self.assertTrue(result["passed"])
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["threshold_tp"], 1)
        self.assertEqual(result["threshold_fp"], 1)
        # Stop when the expected row count does not match.
        with self.assertRaises(RuntimeError):
            check_gate1(
                labels,
                scores,
                steps,
                recorded_pr_auc=7.0 / 12.0,
                expected_rows=5,
                expected_positives=2,
                expected_steps=(803, 806),
                expected_tp=1,
                expected_fp=1,
                threshold=0.75,
                tolerance=0.001,
            )

    # Check that gate 2 reports both validation values when schemes differ.
    def test_if_gate_reports_different_scheme_without_failing(self):
        # Build a dev-selection payload whose validation rows cover all 146,690 rows.
        selection = {
            "validation_metrics": {"pr_auc": 0.05824773367066061},
            "validation_rows": 146690,
            "validation_steps": [721, 1056],
        }
        # Evaluate without enforcing a tolerance gate on the mismatched scheme.
        result = check_if_gate(
            selection,
            recomputed_pr_auc=0.2,
            recomputed_rows=110016,
            recomputed_steps=(803, 1056),
        )
        # Record that the schemes differ and that no gate was applied.
        self.assertFalse(result["same_scheme"])
        self.assertFalse(result["applied"])
        self.assertIsNone(result["passed"])
        # Report both values in the result dictionary.
        self.assertAlmostEqual(result["recorded_pr_auc"], 0.05824773367066061)
        self.assertAlmostEqual(result["recomputed_pr_auc"], 0.2)

    # Check that gate 2 enforces tolerance only when the recorded scheme matches.
    def test_if_gate_enforces_tolerance_for_same_scheme(self):
        # Build a dev-selection payload recorded on the same 110,016-row OOF scheme.
        selection = {
            "validation_metrics": {"pr_auc": 0.2},
            "validation_rows": 110016,
            "validation_steps": [803, 1056],
        }
        # Accept a recomputed value within 1e-3.
        result = check_if_gate(
            selection,
            recomputed_pr_auc=0.2005,
            recomputed_rows=110016,
            recomputed_steps=(803, 1056),
        )
        # Confirm the matching scheme triggers and passes the gate.
        self.assertTrue(result["same_scheme"])
        self.assertTrue(result["applied"])
        self.assertTrue(result["passed"])
        # Reject a value outside tolerance on the matching scheme.
        with self.assertRaises(RuntimeError):
            check_if_gate(
                selection,
                recomputed_pr_auc=0.202,
                recomputed_rows=110016,
                recomputed_steps=(803, 1056),
            )

    # Check the one-shot raw JSON guard refuses an existing output file.
    def test_one_shot_guard_refuses_existing_raw_json(self):
        # Create an isolated temporary output path.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build a path that already exists.
            existing = Path(temp_dir) / "ato-hybrid-raw.json"
            # Create the file to simulate an earlier run.
            existing.write_text("{}", encoding="utf-8")
            # Require the one-shot guard to raise before any work.
            with self.assertRaises(RuntimeError):
                assert_output_absent(existing)

    # Check the aggregate-only guard rejects lists longer than one thousand items.
    def test_aggregate_json_rejects_long_lists(self):
        # Allow a list at the exact limit.
        assert_aggregates_only({"ok": [0] * 1000})
        # Reject any list over the limit.
        with self.assertRaises(ValueError):
            assert_aggregates_only({"bad": [0] * 1001})


# Group tests for IF threshold, Study A, R2, Study B, and markdown helpers.
class StudyHelperTests(unittest.TestCase):
    # Check that the IF threshold uses the 99th percentile with inclusive alerts.
    def test_top_fraction_threshold_uses_q99(self):
        # Build a known sorted score range from 0 through 99.
        scores = np.arange(100, dtype=np.float64)
        # Compute the top-1% threshold using the frozen numpy quantile rule.
        threshold = top_fraction_threshold(scores, fraction=0.01)
        # Match the q99 value exactly.
        self.assertAlmostEqual(threshold, float(np.quantile(scores, 0.99)))
        # Alert inclusively at the threshold as required by the study rule.
        self.assertEqual(int(np.sum(scores >= threshold)), 1)

    # Check that R2 threshold selection matches an exact pooled alert volume.
    def test_r2_threshold_matches_pooled_volume(self):
        # Build unique scores so an exact volume is attainable.
        scores = np.asarray([0.99, 0.95, 0.2, 0.1, 0.05], dtype=np.float64)
        # Match the fourth-highest score to produce four alerts.
        threshold = match_pooled_volume_threshold(scores, 4)
        # Require the threshold and alert count to match the target.
        self.assertAlmostEqual(threshold, 0.1)
        self.assertEqual(int(np.sum(scores >= threshold)), 4)
        # Reject a target volume impossible under tied boundary scores.
        with self.assertRaises(RuntimeError):
            match_pooled_volume_threshold(np.asarray([0.9, 0.1, 0.1]), 2)

    # Check Study A union, IF-only, and R2 control counts and precision.
    def test_study_a_union_if_only_and_control_r2(self):
        # Build toy labels, accounts, and OOF folds.
        labels = np.asarray([1, 0, 1, 0, 1], dtype=np.int64)
        accounts = np.asarray([1, 1, 2, 2, 3], dtype=np.int64)
        fold_ids = np.asarray([1, 1, 1, 1, 1], dtype=np.int64)
        # Build logistic scores where only account 2 crosses the frozen threshold.
        logistic_scores = np.asarray([0.95, 0.1, 0.99, 0.2, 0.05], dtype=np.float64)
        # Build IF scores where accounts 1 and 3 alert at the fold threshold.
        if_scores = np.asarray([0.9, 0.8, 0.1, 0.7, 0.95], dtype=np.float64)
        # Run Study A with a known frozen logistic threshold and IF fold threshold.
        result = study_a_summary(
            labels,
            accounts,
            fold_ids,
            logistic_scores,
            if_scores,
            threshold=0.98,
            if_fold_thresholds={1: 0.75},
        )
        # Verify logistic metrics and accounts.
        self.assertEqual(result["rules"]["logistic"]["accounts_caught"], 1)
        self.assertEqual(result["rules"]["logistic"]["alert_volume"], 1)
        self.assertAlmostEqual(result["rules"]["logistic"]["event_precision"], 1.0)
        # Verify IF metrics and accounts.
        self.assertEqual(result["rules"]["isolation_forest"]["accounts_caught"], 2)
        self.assertEqual(result["rules"]["isolation_forest"]["alert_volume"], 3)
        self.assertAlmostEqual(result["rules"]["isolation_forest"]["event_precision"], 2.0 / 3.0)
        # Verify union metrics and IF-only extra accounts.
        self.assertEqual(result["rules"]["union"]["accounts_caught"], 3)
        self.assertEqual(result["rules"]["union"]["alert_volume"], 4)
        self.assertAlmostEqual(result["rules"]["union"]["event_precision"], 0.75)
        self.assertEqual(result["if_only_extra_accounts"], 2)
        # Verify R2 matches union volume and reports its own accounts and precision.
        self.assertAlmostEqual(result["rules"]["control_r2"]["threshold"], 0.1)
        self.assertEqual(result["rules"]["control_r2"]["alert_volume"], 4)
        self.assertEqual(result["rules"]["control_r2"]["accounts_caught"], 2)
        self.assertAlmostEqual(result["rules"]["control_r2"]["event_precision"], 0.5)

    # Check LOSO counts per held-out scenario use scored accounts and model alerts.
    def test_loso_scenario_counts_reports_counts_only(self):
        # Build two scenarios with separate scored ATO account sets.
        labels = np.asarray([1, 1, 1, 0], dtype=np.int64)
        accounts = np.asarray([1, 2, 3, 1], dtype=np.int64)
        scenarios = np.asarray(["ato_mixed", "ato_mixed", "ato_off_hours", "ato_mixed"])
        # Logistic alerts account 1 for mixed and account 3 for off-hours.
        logistic_alerts = np.asarray([True, False, True, False])
        # IF alerts account 2 for mixed and leaves the negative row unalerted.
        if_alerts = np.asarray([False, True, False, False])
        # Evaluate only the held-out mixed scenario.
        result = loso_scenario_counts(
            labels,
            accounts,
            scenarios,
            logistic_alerts,
            if_alerts,
            "ato_mixed",
        )
        # Require the exact scenario account and caught counts.
        self.assertEqual(
            result,
            {
                "scenario": "ato_mixed",
                "scored_ato_accounts": 2,
                "logistic_caught": 1,
                "isolation_forest_caught": 1,
                "union_caught": 2,
            },
        )

    # Check markdown includes gates, Study A/R2, Study B, and every required limit.
    def test_markdown_uses_payload_numbers_and_required_limits(self):
        # Build a compact complete payload fixture.
        payload = _sample_payload()
        # Render markdown only from payload values.
        markdown = render_markdown(payload)
        # Require headings for the gates and both studies.
        for heading in ("Gate 1", "Gate 2", "Study A", "Study B", "R2"):
            # Check each required heading appears.
            self.assertIn(heading, markdown)
        # Require the Study B scenario row from the payload.
        self.assertIn("ato_mixed", markdown)
        # Require every interpretation limit to appear verbatim.
        for limit in payload["limits"]:
            # Check each required limit text.
            self.assertIn(limit, markdown)


# Guard direct unittest execution for the test module.
if __name__ == "__main__":
    # Run the tests when invoked as a script.
    unittest.main()
