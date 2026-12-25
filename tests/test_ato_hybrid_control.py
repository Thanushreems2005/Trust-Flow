# Purpose: Define the A15b matched-volume control contract for the LOSO count gate, control rows, totals, guards, and markdown.
# Inputs: Toy in-memory arrays, small recorded-count fixtures, and temporary paths only; no model fitting or repository writes.
# Outputs: unittest pass/fail results that must fail RED before the A15b implementation exists.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ato_hybrid_control -v
# Used by: the A15b ato-hybrid-control task and the full repository test suite.

# Use temporary directories to test the one-shot guard without touching repository outputs.
import tempfile

# Use unittest for the repository test style.
import unittest

# Resolve temporary directory paths with pathlib.
from pathlib import Path

# Import numpy for toy arrays and exact volume expectations.
import numpy as np

# Import the A15b pure helpers under test.
from src.audits.ato_hybrid_control import (
    # Verify the one-shot output guard refuses an existing raw JSON file.
    assert_control_output_absent,
    # Verify the control row matches the IF volume and reports the required counts.
    matched_volume_control_row,
    # Verify markdown is generated from payload values and includes all limits.
    render_control_markdown,
    # Verify totals sum the seven scenario rows.
    summarize_control_totals,
    # Verify the LOSO gate requires exact recorded counts for every scenario.
    verify_loso_counts_gate,
)


# Build one complete aggregate payload fixture for markdown rendering tests.
def _sample_control_payload():
    # Record the required interpretation limits.
    limits = [
        "simulated data",
        "dev OOF only; Model B test steps 1057-1560 are never scored",
        "6-11 attacked accounts per scenario",
        "counts unstable",
        "descriptive only; no pass/fail rule",
        "no test claim",
    ]
    # Build one scenario row matching the production schema.
    row = {
        "scenario": "ato_amount_deviation",
        "scored_ato_accounts": 9,
        "logistic_caught": 1,
        "isolation_forest_caught": 3,
        "control_caught": 2,
        "volume_used": 1524,
        "logistic_alert_volume": 300,
        "if_alert_volume": 1524,
        "control_threshold": 0.9392234763130646,
    }
    # Return a payload matching the production aggregate JSON schema.
    return {
        "spec": "docs/ato-hybrid-control.md",
        "generated_utc": "2026-12-25T00:00:00+00:00",
        "descriptive_only": True,
        "runtime_seconds": 12.5,
        "method": {
            "oof_rows": 110016,
            "positives": 458,
            "ato_accounts": 61,
            "folds": 3,
            "logistic_threshold": 0.9896317955829664,
            "if_alert_rule": "score >= q99 of each fold's training-fold anomaly scores",
            "control_rule": "lowered logistic threshold matched to IF pooled alert volume per held-out scenario",
            "scenario_usage": "grouping only; never a model input",
        },
        "gate_loso_reproduction": {
            "passed": True,
            "exact_match": True,
            "scenarios_checked": 7,
            "source": "docs/ato-hybrid-raw.json",
            "mismatches": [],
        },
        "control_rows": [row],
        "totals": {
            "scenarios": 1,
            "scored_ato_accounts": 9,
            "logistic_caught": 1,
            "isolation_forest_caught": 3,
            "control_caught": 2,
            "volume_used": 1524,
        },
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


# Group tests for the gate, control row, totals, guard, and markdown.
class ControlHelperTests(unittest.TestCase):
    # Check the LOSO gate accepts exact counts and raises on any mismatch.
    def test_loso_gate_requires_exact_recorded_counts(self):
        # Build computed rows for two scenarios.
        computed = [
            {
                "scenario": "ato_a",
                "scored_ato_accounts": 9,
                "logistic_caught": 1,
                "isolation_forest_caught": 3,
                "union_caught": 3,
            },
            {
                "scenario": "ato_b",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 3,
                "union_caught": 3,
            },
        ]
        # Build a recorded payload with the same exact counts.
        recorded = {"study_b_loso": [dict(row) for row in computed]}
        # Require the gate to pass and report the checked scenario count.
        result = verify_loso_counts_gate(computed, recorded)
        # Verify the gate record is aggregate-safe and exact.
        self.assertTrue(result["passed"])
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["scenarios_checked"], 2)
        self.assertEqual(result["mismatches"], [])
        # Change one recorded union count and require the gate to stop.
        bad_recorded = {"study_b_loso": [dict(row) for row in computed]}
        bad_recorded["study_b_loso"][0]["union_caught"] = 4
        with self.assertRaises(RuntimeError):
            verify_loso_counts_gate(computed, bad_recorded)

    # Check the matched-volume control uses IF volume and reports all counts.
    def test_matched_volume_control_matches_if_volume(self):
        # Build toy labels, accounts, and scenario labels.
        labels = np.asarray([1, 1, 1, 0, 1, 0], dtype=np.int64)
        accounts = np.asarray([1, 2, 3, 1, 4, 2], dtype=np.int64)
        scenarios = np.asarray(
            ["ato_a", "ato_a", "ato_a", "ato_a", "ato_b", "ato_b"],
            dtype=str,
        )
        # Build logistic scores where two rows clear the frozen threshold 0.8.
        scores = np.asarray([0.9, 0.85, 0.2, 0.1, 0.7, 0.6], dtype=np.float64)
        # Build IF alerts with pooled volume four across all rows.
        if_alerts = np.asarray([True, False, True, True, False, True], dtype=bool)
        # Compute the control row for scenario ato_a.
        row = matched_volume_control_row(
            labels,
            accounts,
            scenarios,
            scores,
            if_alerts,
            "ato_a",
            threshold=0.8,
        )
        # Verify the scenario denominator and frozen logistic count.
        self.assertEqual(row["scored_ato_accounts"], 3)
        self.assertEqual(row["logistic_caught"], 2)
        self.assertEqual(row["isolation_forest_caught"], 3)
        # Verify the matched-volume control threshold and caught count.
        self.assertEqual(row["volume_used"], 4)
        self.assertAlmostEqual(row["control_threshold"], 0.6)
        self.assertEqual(row["control_caught"], 2)
        self.assertEqual(row["logistic_alert_volume"], 2)
        self.assertEqual(row["if_alert_volume"], 4)

    # Check the control raises when IF volume is below the frozen logistic volume.
    def test_matched_volume_control_rejects_volume_below_logistic(self):
        # Build toy arrays with IF volume below the frozen logistic volume.
        labels = np.asarray([1, 1], dtype=np.int64)
        accounts = np.asarray([1, 2], dtype=np.int64)
        scenarios = np.asarray(["ato_a", "ato_a"], dtype=str)
        scores = np.asarray([0.9, 0.85], dtype=np.float64)
        if_alerts = np.asarray([False, True], dtype=bool)
        # Require the helper to stop because a threshold cannot be lowered to shrink volume.
        with self.assertRaises(RuntimeError):
            matched_volume_control_row(
                labels,
                accounts,
                scenarios,
                scores,
                if_alerts,
                "ato_a",
                threshold=0.8,
            )

    # Check totals sum the scenario rows exactly.
    def test_control_totals_sum_scenario_rows(self):
        # Build two scenario rows with distinct counts.
        rows = [
            {
                "scenario": "ato_a",
                "scored_ato_accounts": 9,
                "logistic_caught": 1,
                "isolation_forest_caught": 3,
                "control_caught": 2,
                "volume_used": 100,
            },
            {
                "scenario": "ato_b",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 3,
                "control_caught": 4,
                "volume_used": 200,
            },
        ]
        # Sum the rows with the pure totals helper.
        totals = summarize_control_totals(rows)
        # Require exact sums for every reported field.
        self.assertEqual(totals["scenarios"], 2)
        self.assertEqual(totals["scored_ato_accounts"], 15)
        self.assertEqual(totals["logistic_caught"], 1)
        self.assertEqual(totals["isolation_forest_caught"], 6)
        self.assertEqual(totals["control_caught"], 6)
        self.assertEqual(totals["volume_used"], 300)

    # Check the one-shot raw JSON guard refuses an existing output file.
    def test_one_shot_guard_refuses_existing_raw_json(self):
        # Create an isolated temporary output path.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build a path that already exists.
            existing = Path(temp_dir) / "ato-hybrid-control-raw.json"
            # Create the file to simulate an earlier run.
            existing.write_text("{}", encoding="utf-8")
            # Require the one-shot guard to raise before any work.
            with self.assertRaises(RuntimeError):
                assert_control_output_absent(existing)

    # Check markdown includes gate, control table, totals, and every required limit.
    def test_control_markdown_uses_payload_values_and_limits(self):
        # Build a compact complete payload fixture.
        payload = _sample_control_payload()
        # Render markdown only from payload values.
        markdown = render_control_markdown(payload)
        # Require headings for the gate and control table.
        for heading in ("Gate", "Control", "Totals", "Limits"):
            # Check each required heading appears.
            self.assertIn(heading, markdown)
        # Require the scenario row and volume from the payload.
        self.assertIn("ato_amount_deviation", markdown)
        self.assertIn("1,524", markdown)
        # Require every interpretation limit to appear verbatim.
        for limit in payload["limits"]:
            # Check each required limit text.
            self.assertIn(limit, markdown)


# Guard direct unittest execution for the test module.
if __name__ == "__main__":
    # Run the tests when invoked as a script.
    unittest.main()
