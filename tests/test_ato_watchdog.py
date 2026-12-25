# Purpose: Define the A16 volume-capped Isolation Forest watchdog contract for grid thresholds, selection, controls, gates, guards, and markdown.
# Inputs: Toy in-memory arrays, compact aggregate fixtures, and temporary paths only; no model fitting or repository writes.
# Outputs: unittest pass/fail results that must fail RED before the A16 watchdog implementation exists.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ato_watchdog -v
# Used by: the A16 ato-watchdog task and the full repository test suite.

# Use temporary directories to test the one-shot guard without touching repository outputs.
import tempfile

# Use unittest for the repository test style.
import unittest

# Resolve temporary directory paths with pathlib.
from pathlib import Path

# Import numpy for toy arrays and exact threshold expectations.
import numpy as np

# Import the frozen threshold helper to cross-check grid threshold reuse.
from src.audits.ato_hybrid import (
    # Compute the reference quantile threshold for comparison.
    top_fraction_threshold,
)

# Import the A16 pure helpers under test.
from src.audits.ato_watchdog import (
    # Verify the one-shot output guard refuses an existing raw JSON file.
    assert_watchdog_output_absent,
    # Verify level records map Study A, LOSO rows, and per-fold thresholds.
    build_level_record,
    # Verify all grid thresholds reuse the frozen quantile helper.
    compute_grid_thresholds,
    # Verify fold thresholds apply inclusively on each fold's scored rows.
    apply_fold_thresholds,
    # Verify LOSO rows include IF, union, and matched-volume logistic counts.
    loso_rows_for_level,
    # Verify markdown is generated from payload values and includes all limits.
    render_watchdog_markdown,
    # Verify selection uses pooled IF rate only and ignores accounts caught.
    select_if_alert_level,
    # Verify totals sum the required scenario fields.
    summarize_watchdog_loso_totals,
    # Verify the q99 gate requires exact A15 counts for Study A and every scenario.
    verify_q99_reference_gate,
)


# Build one complete aggregate watchdog payload fixture for markdown rendering tests.
def _sample_watchdog_payload():
    # Define the required interpretation limits verbatim.
    limits = [
        "simulated data",
        "dev OOF only; Model B test steps 1057-1560 are never scored",
        "6-11 attacked accounts per scenario",
        "counts unstable",
        "descriptive only; no pass/fail rule",
        "grid fixed in advance",
        "no test claim",
    ]
    # Build one q99 reference level row matching the production schema.
    q99_row = {
        "level": "q99",
        "threshold_fraction": 0.01,
        "fold_training_thresholds": [
            {"fold_id": 1, "threshold": 0.5481282692497729},
            {"fold_id": 2, "threshold": 0.5459589341703782},
            {"fold_id": 3, "threshold": 0.5454692214602487},
        ],
        "pooled_if_alert_rate": 0.013852530541012216,
        "pooled_if_alert_volume": 1524,
        "logistic_accounts_caught": 28,
        "if_accounts_caught": 27,
        "if_only_extra_accounts": 11,
        "union_accounts_caught": 39,
        "union_event_precision": 0.09521028037383178,
        "union_alert_volume": 1712,
        "union_alert_rate": 0.015561372891215824,
        "matched_volume_control_accounts_caught": 41,
        "matched_volume_control_threshold": 0.9392234763130646,
        "matched_volume_control_alert_volume": 1712,
        "loso_rows": [
            {
                "scenario": "ato_low_and_slow",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 3,
                "control_caught": 2,
                "union_caught": 3,
                "volume_used": 1540,
            },
        ],
        "loso_totals": {
            "scenarios": 1,
            "scored_ato_accounts": 6,
            "logistic_caught": 0,
            "isolation_forest_caught": 3,
            "control_caught": 2,
            "union_caught": 3,
            "volume_used": 1540,
        },
    }
    # Build one chosen-level row with different values to prove markdown uses payload values.
    chosen_row = {
        "level": "q99.5",
        "threshold_fraction": 0.005,
        "fold_training_thresholds": [
            {"fold_id": 1, "threshold": 0.6100000000000001},
            {"fold_id": 2, "threshold": 0.6200000000000001},
            {"fold_id": 3, "threshold": 0.6300000000000001},
        ],
        "pooled_if_alert_rate": 0.0030904595695171616,
        "pooled_if_alert_volume": 340,
        "logistic_accounts_caught": 28,
        "if_accounts_caught": 22,
        "if_only_extra_accounts": 7,
        "union_accounts_caught": 35,
        "union_event_precision": 0.123456789,
        "union_alert_volume": 405,
        "union_alert_rate": 0.003681282359657504,
        "matched_volume_control_accounts_caught": 31,
        "matched_volume_control_threshold": 0.9500000000000001,
        "matched_volume_control_alert_volume": 405,
        "loso_rows": [
            {
                "scenario": "ato_low_and_slow",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 2,
                "control_caught": 1,
                "union_caught": 2,
                "volume_used": 390,
            },
            {
                "scenario": "ato_mixed",
                "scored_ato_accounts": 10,
                "logistic_caught": 10,
                "isolation_forest_caught": 4,
                "control_caught": 8,
                "union_caught": 10,
                "volume_used": 390,
            },
        ],
        "loso_totals": {
            "scenarios": 2,
            "scored_ato_accounts": 16,
            "logistic_caught": 10,
            "isolation_forest_caught": 6,
            "control_caught": 9,
            "union_caught": 12,
            "volume_used": 780,
        },
    }
    # Return a payload matching the production aggregate JSON schema.
    return {
        "spec": "docs/ato-watchdog.md",
        "generated_utc": "2026-12-25T00:00:00+00:00",
        "descriptive_only": True,
        "runtime_seconds": 123.456,
        "method": {
            "oof_rows": 110016,
            "positives": 458,
            "ato_accounts": 61,
            "folds": 3,
            "logistic_threshold": 0.9896317955829664,
            "if_params": {"n_estimators": 300, "max_samples": 2048},
            "if_features": 35,
            "if_alert_grid": "q99, q99.5, q99.8, q99.9 on each fold's training-fold anomaly scores",
            "target_if_alert_rate": 0.003,
            "selection_rule": "closest pooled IF actual alert rate to 0.30% of events; volume only",
            "matched_volume_control_rule": "lowered logistic threshold matched to union pooled alert volume",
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
        "gate_2_q99_reference": {
            "passed": True,
            "exact_match": True,
            "if_accounts_caught": 27,
            "expected_if_accounts_caught": 27,
            "if_alert_volume": 1524,
            "expected_if_alert_volume": 1524,
            "union_accounts_caught": 39,
            "expected_union_accounts_caught": 39,
            "union_alert_volume": 1712,
            "expected_union_alert_volume": 1712,
            "loso_scenarios_checked": 7,
            "loso_exact_match": True,
            "mismatches": [],
        },
        "chosen_level": "q99.5",
        "selection": {
            "level": "q99.5",
            "pooled_if_alert_rate": 0.0030904595695171616,
            "pooled_if_alert_volume": 340,
            "target_if_alert_rate": 0.003,
            "abs_diff": 0.00009045956951716159,
            "rule": "closest pooled IF actual alert rate to 0.30% of events; volume only",
        },
        "grid_levels": [q99_row, chosen_row],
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


# Group tests for the A16 pure helpers.
class WatchdogHelperTests(unittest.TestCase):
    # Check every grid level reuses top_fraction_threshold on each fold's training scores.
    def test_compute_grid_thresholds_matches_frozen_quantiles(self):
        # Build deterministic training scores for two folds.
        train_scores = {
            1: np.linspace(0.0, 1.0, 101, dtype=np.float64),
            2: np.linspace(0.5, 1.5, 201, dtype=np.float64),
        }
        # Compute thresholds for the fixed grid.
        thresholds = compute_grid_thresholds(train_scores)
        # Require the exact four preregistered levels.
        self.assertEqual(set(thresholds.keys()), {"q99", "q99.5", "q99.8", "q99.9"})
        # Cross-check each level and fold against the frozen helper.
        for level, fraction in (
            ("q99", 0.01),
            ("q99.5", 0.005),
            ("q99.8", 0.002),
            ("q99.9", 0.001),
        ):
            # Check both training folds for this level.
            for fold_id, scores in train_scores.items():
                # Require exact equality with the frozen quantile helper.
                self.assertEqual(
                    thresholds[level][fold_id],
                    top_fraction_threshold(scores, fraction=fraction),
                )

    # Check the chosen level uses pooled IF alert rate only and never accounts caught.
    def test_select_if_alert_level_uses_rate_only(self):
        # Build records with misleading account counts but clear rate ordering.
        records = [
            {
                "level": "q99",
                "pooled_if_alert_rate": 0.014,
                "if_accounts_caught": 1,
            },
            {
                "level": "q99.5",
                "pooled_if_alert_rate": 0.0031,
                "if_accounts_caught": 0,
            },
            {
                "level": "q99.8",
                "pooled_if_alert_rate": 0.0025,
                "if_accounts_caught": 60,
            },
        ]
        # Require the level closest to 0.30% by rate despite zero accounts caught.
        self.assertEqual(select_if_alert_level(records), "q99.5")
        # Require exact ties to keep the first preregistered grid level.
        tie_records = [
            {"level": "q99", "pooled_if_alert_rate": 0.0025, "if_accounts_caught": 1},
            {"level": "q99.5", "pooled_if_alert_rate": 0.0035, "if_accounts_caught": 60},
        ]
        # Both rates are equally distant from 0.003, so q99 must win deterministically.
        self.assertEqual(select_if_alert_level(tie_records), "q99")

    # Check fold thresholds are inclusive and applied only within each fold.
    def test_apply_fold_thresholds_is_inclusive_per_fold(self):
        # Build toy IF scores and fold ids.
        scores = np.asarray([0.9, 0.5, 0.49, 0.8, 0.7, 0.1], dtype=np.float64)
        folds = np.asarray([1, 1, 1, 2, 2, 2], dtype=np.int64)
        # Build per-fold thresholds with exact equality cases.
        thresholds = {1: 0.5, 2: 0.7}
        # Apply inclusive thresholds per fold.
        alerts = apply_fold_thresholds(scores, folds, thresholds)
        # Require exact expected inclusive flags.
        expected = np.asarray([True, True, False, True, True, False], dtype=bool)
        # Compare boolean arrays exactly.
        self.assertTrue(np.array_equal(alerts, expected))

    # Check LOSO rows report IF, union, and matched-volume logistic counts per scenario.
    def test_loso_rows_for_level_reports_union_volume_control(self):
        # Build eight scored toy rows across two scenarios and two folds.
        labels = np.asarray([1, 0, 1, 0, 1, 0, 0, 1], dtype=np.int64)
        accounts = np.asarray([10, 20, 11, 21, 12, 22, 23, 10], dtype=np.int64)
        scenarios = np.asarray(
            ["ato_a", "", "ato_a", "", "ato_b", "", "", "ato_a"],
            dtype=str,
        )
        folds = np.asarray([1, 1, 1, 2, 2, 1, 2, 2], dtype=np.int64)
        logistic_scores = np.asarray(
            [0.95, 0.90, 0.20, 0.15, 0.10, 0.85, 0.30, 0.25],
            dtype=np.float64,
        )
        if_scores = np.asarray(
            [0.10, 0.60, 0.55, 0.90, 0.10, 0.50, 0.20, 0.80],
            dtype=np.float64,
        )
        # Use one threshold per fold so IF alerts match the intended toy pattern.
        thresholds = {1: 0.5, 2: 0.5}
        # Compute scenario rows for both held-out scenarios.
        rows = loso_rows_for_level(
            labels,
            accounts,
            scenarios,
            logistic_scores,
            if_scores,
            folds,
            thresholds,
            ["ato_a", "ato_b"],
            threshold=0.8,
        )
        # Require deterministic scenario order.
        self.assertEqual([row["scenario"] for row in rows], ["ato_a", "ato_b"])
        # Check ato_a counts and pooled union volume control.
        first = rows[0]
        self.assertEqual(first["scored_ato_accounts"], 2)
        self.assertEqual(first["logistic_caught"], 1)
        self.assertEqual(first["isolation_forest_caught"], 2)
        self.assertEqual(first["control_caught"], 2)
        self.assertEqual(first["union_caught"], 2)
        self.assertEqual(first["volume_used"], 6)
        # Check ato_b counts and the same pooled union volume.
        second = rows[1]
        self.assertEqual(second["scored_ato_accounts"], 1)
        self.assertEqual(second["logistic_caught"], 0)
        self.assertEqual(second["isolation_forest_caught"], 0)
        self.assertEqual(second["control_caught"], 0)
        self.assertEqual(second["union_caught"], 0)
        self.assertEqual(second["volume_used"], 6)

    # Check level records expose Study A fields, thresholds, LOSO rows, and totals.
    def test_build_level_record_maps_study_a_and_totals(self):
        # Build toy observation arrays to call the frozen Study A helper through a fixture-like map.
        study_a = {
            "rules": {
                "logistic": {
                    "accounts_caught": 28,
                    "event_precision": 0.5,
                    "alert_volume": 300,
                    "alert_rate": 0.002727,
                },
                "isolation_forest": {
                    "accounts_caught": 27,
                    "event_precision": 0.055118,
                    "alert_volume": 1524,
                    "alert_rate": 0.013853,
                },
                "union": {
                    "accounts_caught": 39,
                    "event_precision": 0.095210,
                    "alert_volume": 1712,
                    "alert_rate": 0.015561,
                },
                "control_r2": {
                    "accounts_caught": 41,
                    "event_precision": 0.122664,
                    "alert_volume": 1712,
                    "alert_rate": 0.015561,
                    "threshold": 0.9392234763130646,
                },
            },
            "if_only_extra_accounts": 11,
        }
        # Build one LOSO row matching production schema.
        loso_rows = [
            {
                "scenario": "ato_low_and_slow",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 3,
                "control_caught": 2,
                "union_caught": 3,
                "volume_used": 1540,
            }
        ]
        # Build the level record.
        record = build_level_record(
            "q99",
            0.01,
            {2: 0.4, 1: 0.5, 3: 0.6},
            study_a,
            loso_rows,
        )
        # Verify threshold ordering and values.
        self.assertEqual(
            record["fold_training_thresholds"],
            [
                {"fold_id": 1, "threshold": 0.5},
                {"fold_id": 2, "threshold": 0.4},
                {"fold_id": 3, "threshold": 0.6},
            ],
        )
        # Verify Study A mappings.
        self.assertEqual(record["pooled_if_alert_rate"], 0.013853)
        self.assertEqual(record["pooled_if_alert_volume"], 1524)
        self.assertEqual(record["logistic_accounts_caught"], 28)
        self.assertEqual(record["if_accounts_caught"], 27)
        self.assertEqual(record["if_only_extra_accounts"], 11)
        self.assertEqual(record["union_accounts_caught"], 39)
        self.assertEqual(record["union_event_precision"], 0.095210)
        self.assertEqual(record["union_alert_volume"], 1712)
        self.assertEqual(record["matched_volume_control_accounts_caught"], 41)
        self.assertEqual(record["matched_volume_control_alert_volume"], 1712)
        # Verify LOSO rows are copied and totals summed.
        self.assertEqual(record["loso_rows"], loso_rows)
        self.assertEqual(record["loso_totals"]["union_caught"], 3)
        self.assertEqual(record["loso_totals"]["volume_used"], 1540)

    # Check LOSO totals sum all required counts exactly.
    def test_loso_totals_sum_scenario_rows(self):
        # Build two scenario rows with distinct counts.
        rows = [
            {
                "scenario": "ato_a",
                "scored_ato_accounts": 9,
                "logistic_caught": 1,
                "isolation_forest_caught": 3,
                "control_caught": 4,
                "union_caught": 3,
                "volume_used": 1000,
            },
            {
                "scenario": "ato_b",
                "scored_ato_accounts": 6,
                "logistic_caught": 0,
                "isolation_forest_caught": 2,
                "control_caught": 3,
                "union_caught": 2,
                "volume_used": 1200,
            },
        ]
        # Sum the rows with the pure totals helper.
        totals = summarize_watchdog_loso_totals(rows)
        # Require exact sums for every reported field.
        self.assertEqual(totals["scenarios"], 2)
        self.assertEqual(totals["scored_ato_accounts"], 15)
        self.assertEqual(totals["logistic_caught"], 1)
        self.assertEqual(totals["isolation_forest_caught"], 5)
        self.assertEqual(totals["control_caught"], 7)
        self.assertEqual(totals["union_caught"], 5)
        self.assertEqual(totals["volume_used"], 2200)

    # Check the q99 gate accepts exact recorded values and stops on any mismatch.
    def test_q99_gate_requires_exact_study_a_and_loso_counts(self):
        # Build a compact q99 level record.
        q99_record = {
            "if_accounts_caught": 2,
            "pooled_if_alert_volume": 10,
            "union_accounts_caught": 3,
            "union_alert_volume": 12,
            "loso_rows": [
                {
                    "scenario": "ato_a",
                    "scored_ato_accounts": 4,
                    "logistic_caught": 1,
                    "isolation_forest_caught": 2,
                    "control_caught": 2,
                    "union_caught": 2,
                    "volume_used": 12,
                },
                {
                    "scenario": "ato_b",
                    "scored_ato_accounts": 3,
                    "logistic_caught": 0,
                    "isolation_forest_caught": 1,
                    "control_caught": 1,
                    "union_caught": 1,
                    "volume_used": 12,
                },
            ],
        }
        # Build a recorded A15-like payload with exact reference values.
        recorded = {
            "study_a": {
                "rules": {
                    "isolation_forest": {
                        "accounts_caught": 2,
                        "alert_volume": 10,
                    },
                    "union": {
                        "accounts_caught": 3,
                        "alert_volume": 12,
                    },
                }
            },
            "study_b_loso": [
                {
                    "scenario": "ato_a",
                    "scored_ato_accounts": 4,
                    "logistic_caught": 1,
                    "isolation_forest_caught": 2,
                    "union_caught": 2,
                },
                {
                    "scenario": "ato_b",
                    "scored_ato_accounts": 3,
                    "logistic_caught": 0,
                    "isolation_forest_caught": 1,
                    "union_caught": 1,
                },
            ],
        }
        # Require the exact gate to pass with toy expectations.
        result = verify_q99_reference_gate(
            q99_record,
            recorded,
            expected_if_accounts=2,
            expected_if_volume=10,
            expected_union_accounts=3,
            expected_union_volume=12,
        )
        # Verify the aggregate gate fields.
        self.assertTrue(result["passed"])
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["loso_scenarios_checked"], 2)
        self.assertEqual(result["mismatches"], [])
        # Change a per-scenario IF count and require the gate to stop.
        bad_recorded = {
            "study_a": recorded["study_a"],
            "study_b_loso": [dict(row) for row in recorded["study_b_loso"]],
        }
        bad_recorded["study_b_loso"][0]["isolation_forest_caught"] = 3
        with self.assertRaises(RuntimeError):
            verify_q99_reference_gate(
                q99_record,
                bad_recorded,
                expected_if_accounts=2,
                expected_if_volume=10,
                expected_union_accounts=3,
                expected_union_volume=12,
            )
        # Change a Study A union count and require the gate to stop.
        bad_q99 = dict(q99_record)
        bad_q99["union_alert_volume"] = 13
        with self.assertRaises(RuntimeError):
            verify_q99_reference_gate(
                bad_q99,
                recorded,
                expected_if_accounts=2,
                expected_if_volume=10,
                expected_union_accounts=3,
                expected_union_volume=12,
            )

    # Check the one-shot raw JSON guard refuses an existing output file.
    def test_one_shot_guard_refuses_existing_raw_json(self):
        # Create an isolated temporary output path.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build a path that already exists.
            existing = Path(temp_dir) / "ato-watchdog-raw.json"
            # Create the file to simulate an earlier run.
            existing.write_text("{}", encoding="utf-8")
            # Require the one-shot guard to raise before any work.
            with self.assertRaises(RuntimeError):
                assert_watchdog_output_absent(existing)

    # Check markdown includes gates, chosen level, thresholds, grid rows, LOSO highlight, and limits.
    def test_watchdog_markdown_uses_payload_values_and_limits(self):
        # Build a compact complete payload fixture.
        payload = _sample_watchdog_payload()
        # Render markdown only from payload values.
        markdown = render_watchdog_markdown(payload)
        # Require headings for gates, chosen level, grid table, LOSO, hashes, and limits.
        for heading in (
            "Gate 1",
            "Gate 2",
            "Chosen level",
            "Grid level results",
            "LOSO counts",
            "Frozen artifact hashes",
            "Limits",
        ):
            # Check each required heading appears.
            self.assertIn(heading, markdown)
        # Require both grid levels and the chosen level label.
        self.assertIn("q99", markdown)
        self.assertIn("q99.5", markdown)
        # Require chosen fold cut scores and union values from payload.
        self.assertIn("0.61", markdown)
        self.assertIn("0.62", markdown)
        self.assertIn("0.63", markdown)
        self.assertIn("405", markdown)
        # Require ato_low_and_slow to be highlighted and the totals row to appear.
        self.assertIn("**ato_low_and_slow**", markdown)
        self.assertIn("**Totals**", markdown)
        # Require every interpretation limit to appear verbatim.
        for limit in payload["limits"]:
            # Check each required limit text.
            self.assertIn(limit, markdown)


# Guard direct unittest execution for the test module.
if __name__ == "__main__":
    # Run the tests when invoked as a script.
    unittest.main()
