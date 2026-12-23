# Purpose: Define the failing-first contract for the A10 rolling-origin backtest helpers, runner, and output guards.
# Inputs: Tiny in-memory frames, toy result dictionaries, temporary files, and fixed constants only; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for exact window bounds, test-step rejection, validation-only thresholding, one-shot guard, aggregate-list guard, hash guard, summaries, and JSON-driven markdown.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_rolling_backtest -v
# Used by: the A10 implementation in src/backtest/rolling_origin.py and src/backtest/step_run_rolling_backtest.py.

# Use the repository's unittest style so this file runs under the existing suite command.
import unittest

# Use temporary directories for the one-shot and hash guards.
import tempfile

# Resolve temporary file paths with pathlib.
from pathlib import Path

# Use numpy for deterministic toy arrays and finite checks.
import numpy as np

# Build toy feature frames with pandas like the real loader.
import pandas as pd

# Import the core rolling-origin helpers under test; this import fails first, which is the intended red state.
from src.backtest.rolling_origin import (
    # Require the frozen Model A test-window range.
    MODEL_A_TEST_RANGE,
    # Require the five frozen rolling-origin window ends.
    WINDOW_ENDS,
    # Require the frozen 60-step window width.
    WINDOW_WIDTH,
    # Reject any test-window step.
    assert_no_test_steps,
    # Evaluate one rolling-origin window.
    evaluate_rolling_window,
    # Build all five frozen window specifications.
    rolling_window_specs,
    # Run all five windows for one estimator.
    run_rolling_backtest,
    # Materialize a step window while rejecting test rows.
    slice_steps,
    # Aggregate min/mean/max across windows.
    summarize_windows,
    # Build exact inclusive bounds for one T.
    window_bounds,
)

# Import the runner helpers under test.
from src.backtest.step_run_rolling_backtest import (
    # Require the frozen 1e-3 gate tolerance.
    GATE_TOLERANCE,
    # Require the 1000-element aggregate-list limit.
    MAX_LIST_LENGTH,
    # Reject any list longer than the aggregate limit.
    assert_aggregates_only,
    # Require the frozen joblib hash to be unchanged.
    assert_hash_unchanged,
    # Refuse to overwrite an existing raw output.
    assert_output_absent,
    # Build the committed payload from gate, hash, and result blocks.
    build_payload,
    # Compare recomputed and recorded PR-AUC within tolerance.
    check_gate,
    # Render markdown only from payload values.
    render_markdown,
    # Hash one frozen model artifact.
    sha256_file,
)

# Import the frozen threshold helper and logistic factory for toy checks.
from src.models.model_utils import choose_threshold, logistic_factory

# Import the frozen feature-matrix helper for an independent toy threshold check.
from src.models.step01_load_training_tables import feature_matrix


# Build a toy frame covering Model A dev steps 1-620 with two rows per step.
def _toy_frame():
    # Seed a private generator so the fixture is identical on every run.
    rng = np.random.default_rng(42)
    # Repeat each of steps 1-620 twice so every window has rows.
    steps = np.repeat(np.arange(1, 621), 2)
    # Count the total toy rows.
    row_count = len(steps)
    # Draw one informative feature.
    amount = rng.normal(size=row_count)
    # Draw a second feature for the logistic toy model.
    log_amount = rng.normal(size=row_count)
    # Build labels with roughly one quarter positives.
    labels = (amount + 0.5 * log_amount > 0.0).astype(int)
    # Return the toy frame and its two feature names.
    return pd.DataFrame({"step": steps, "amount": amount, "log_amount": log_amount, "label": labels}), ["amount", "log_amount"]


# Build one toy rolling window row for summary and markdown tests.
def _toy_row(index, eval_pr_auc):
    # Read the window end from the frozen sequence.
    T = WINDOW_ENDS[index]
    # Build a complete row matching the runner result schema.
    return {
        "T": int(T),
        "train_steps": [1, int(T - WINDOW_WIDTH)],
        "validation_steps": [int(T - WINDOW_WIDTH + 1), int(T)],
        "eval_steps": [int(T + 1), int(T + WINDOW_WIDTH)],
        "train_rows": 1000 + index,
        "train_positives": 100 + index,
        "validation_rows": 300,
        "validation_positives": 30,
        "eval_rows": 300,
        "eval_positives": 40,
        "threshold": 0.75 + index * 0.001,
        "threshold_rule": "precision>=0.50 (max recall)",
        "eval_pr_auc": eval_pr_auc,
        "eval_roc_auc": 0.800000 + index * 0.001,
        "eval_precision": 0.500000 + index * 0.001,
        "eval_recall": 0.400000 + index * 0.001,
        "eval_alert_rate": 0.100000 + index * 0.001,
        "validation_alert_rate": 0.090000 + index * 0.001,
        "alert_rate_ratio": 1.111111 + index * 0.001,
        "eval_base_rate": 0.130000 + index * 0.001,
    }


# Build a toy committed payload with distinctive numbers.
def _toy_payload(eval_pr_auc=0.612345):
    # Build one toy row per frozen window end.
    rows = [_toy_row(index, eval_pr_auc + index * 0.001) for index in range(len(WINDOW_ENDS))]
    # Build the two estimator result blocks.
    results = {
        "xgboost": {
            "role": "primary",
            "estimator": "XGBoost",
            "rows": rows,
            "summary": summarize_windows(rows),
        },
        "logistic": {
            "role": "secondary",
            "estimator": "logistic",
            "rows": rows,
            "summary": summarize_windows(rows),
        },
    }
    # Build a passing gate block.
    gate = {
        "recorded_pr_auc": 0.5433295244093281,
        "recomputed_pr_auc": 0.5433295244093281,
        "abs_diff": 0.0,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "rows": 86155,
        "positives": 1286,
    }
    # Build one hash block for the frozen Model A XGBoost joblib.
    hashes = {
        "model_a_xgboost": {
            "path": "models/model_a/final_xgboost.joblib",
            "before": "a" * 64,
            "after": "a" * 64,
            "unchanged": True,
        }
    }
    # Build the committed payload.
    return build_payload(
        gate,
        hashes,
        results,
        features=["amount", "log_amount"],
        params={"xgboost": {"max_depth": 5}, "logistic": {"C": 0.01}},
    )


# Cover exact window bounds and within-window non-overlap.
class WindowBoundsTests(unittest.TestCase):
    # Require the five frozen windows to have exact inclusive bounds and no overlap inside a window.
    def test_window_bounds_exact_and_non_overlapping(self):
        # Build all frozen window specifications.
        specs = rolling_window_specs()
        # Require the exact frozen T sequence.
        self.assertEqual([spec["T"] for spec in specs], list(WINDOW_ENDS))
        # Check every window specification.
        for spec in specs:
            # Read the current window end.
            T = spec["T"]
            # Require the exact train bound <= T-60.
            self.assertEqual(spec["train"], (1, T - WINDOW_WIDTH))
            # Require the exact validation bound (T-60, T].
            self.assertEqual(spec["validation"], (T - WINDOW_WIDTH + 1, T))
            # Require the exact eval bound (T, T+60].
            self.assertEqual(spec["eval"], (T + 1, T + WINDOW_WIDTH))
            # Require train and validation not to share a step.
            self.assertLess(spec["train"][1], spec["validation"][0])
            # Require validation and eval not to share a step.
            self.assertLess(spec["validation"][1], spec["eval"][0])
            # Require the whole window to stay outside the forbidden test range.
            self.assertLess(spec["eval"][1], MODEL_A_TEST_RANGE[0])
        # Require the helper for one T to match the first specification.
        self.assertEqual(window_bounds(320), specs[0])

    # Require a toy window to use the exact boundary rows.
    def test_toy_window_boundary_rows(self):
        # Read the toy frame and feature names.
        frame, features = _toy_frame()
        # Evaluate the first toy window with the frozen logistic factory.
        row = evaluate_rolling_window(frame, features, 320, logistic_factory, {"C": 1.0})
        # Require the exact train rows for steps 1-260 with two rows per step.
        self.assertEqual(row["train_rows"], 520)
        # Require the exact validation rows for steps 261-320 with two rows per step.
        self.assertEqual(row["validation_rows"], 120)
        # Require the exact eval rows for steps 321-380 with two rows per step.
        self.assertEqual(row["eval_rows"], 120)


# Cover the forbidden Model A test-window guard.
class TestStepGuardTests(unittest.TestCase):
    # Require any step inside the Model A test range to raise.
    def test_test_steps_raise(self):
        # Require the first test step to raise.
        with self.assertRaises(ValueError):
            # Check a step at the test-window start.
            assert_no_test_steps([620, 621])
        # Require the last test step to raise.
        with self.assertRaises(ValueError):
            # Check a step at the test-window end.
            assert_no_test_steps([743])
        # Allow a step after the test range.
        self.assertIsNone(assert_no_test_steps([620, 744]))

    # Require a bounds request that overlaps the test range to raise.
    def test_window_bounds_reject_test_overlap(self):
        # Require a T whose eval reaches step 621 to raise.
        with self.assertRaises(ValueError):
            # Attempt bounds whose eval window includes test step 621.
            window_bounds(561)

    # Require slicing bounds that cover test rows to raise.
    def test_slice_rejects_test_overlap(self):
        # Read the toy frame.
        frame, _ = _toy_frame()
        # Require a slice covering the forbidden test range to raise.
        with self.assertRaises(ValueError):
            # Attempt to slice steps 600-630.
            slice_steps(frame, (600, 630))


# Cover the validation-only threshold rule.
class ThresholdTests(unittest.TestCase):
    # Require the threshold to depend on validation data only, not eval labels.
    def test_threshold_uses_validation_only(self):
        # Read the toy frame and feature names.
        frame, features = _toy_frame()
        # Evaluate the first window on the original labels.
        original = evaluate_rolling_window(frame, features, 320, logistic_factory, {"C": 1.0})
        # Copy the frame and flip only eval labels in steps 321-380.
        flipped = frame.copy()
        # Detect the eval rows of the first window.
        eval_mask = flipped["step"].between(321, 380)
        # Flip eval labels while leaving train and validation untouched.
        flipped.loc[eval_mask, "label"] = 1 - flipped.loc[eval_mask, "label"]
        # Evaluate the first window again after only eval labels changed.
        changed = evaluate_rolling_window(flipped, features, 320, logistic_factory, {"C": 1.0})
        # Require the same validation-derived threshold.
        self.assertEqual(original["threshold"], changed["threshold"])
        # Require the same validation-derived threshold rule.
        self.assertEqual(original["threshold_rule"], changed["threshold_rule"])
        # Require the same validation alert rate.
        self.assertEqual(original["validation_alert_rate"], changed["validation_alert_rate"])
        # Require the changed eval labels to change the eval base rate.
        self.assertNotEqual(original["eval_base_rate"], changed["eval_base_rate"])
        # Independently fit the validation-only threshold to compare.
        train = slice_steps(frame, (1, 260))
        # Slice the validation window.
        validation = slice_steps(frame, (261, 320))
        # Build the independent training matrix.
        x_train = feature_matrix(train, features)
        # Read the independent training labels.
        y_train = train["label"].to_numpy(dtype=int)
        # Build the independent validation matrix.
        x_valid = feature_matrix(validation, features)
        # Read the independent validation labels.
        y_valid = validation["label"].to_numpy(dtype=int)
        # Fit the frozen logistic factory on the training window.
        model = logistic_factory({"C": 1.0}, y_train)
        # Fit the estimator in memory.
        model.fit(x_train, y_train)
        # Score validation once.
        validation_scores = model.predict_proba(x_valid)[:, 1]
        # Compute the expected threshold and rule from validation only.
        expected_threshold, expected_rule = choose_threshold(y_valid, validation_scores)
        # Require the returned threshold to match the independent validation-only threshold.
        self.assertAlmostEqual(original["threshold"], expected_threshold, places=12)
        # Require the returned threshold rule to match the frozen validation-only rule.
        self.assertEqual(original["threshold_rule"], expected_rule)


# Cover repeated windows, summaries, and row fields.
class RollingRunTests(unittest.TestCase):
    # Require five window rows per estimator with all required fields.
    def test_run_returns_five_windows_per_estimator(self):
        # Read the toy frame and feature names.
        frame, features = _toy_frame()
        # Run all five toy windows with the frozen logistic factory.
        rows = run_rolling_backtest(frame, features, logistic_factory, {"C": 1.0})
        # Require five rows in frozen order.
        self.assertEqual([row["T"] for row in rows], list(WINDOW_ENDS))
        # Check every row's required metric fields.
        for row in rows:
            # Require finite eval PR-AUC.
            self.assertTrue(np.isfinite(row["eval_pr_auc"]))
            # Require finite eval ROC-AUC.
            self.assertTrue(np.isfinite(row["eval_roc_auc"]))
            # Require finite eval precision.
            self.assertTrue(np.isfinite(row["eval_precision"]))
            # Require finite eval recall.
            self.assertTrue(np.isfinite(row["eval_recall"]))
            # Require finite eval alert rate.
            self.assertTrue(np.isfinite(row["eval_alert_rate"]))
            # Require finite validation alert rate.
            self.assertTrue(np.isfinite(row["validation_alert_rate"]))
            # Require a finite alert-rate ratio for the toy fixture.
            self.assertTrue(np.isfinite(row["alert_rate_ratio"]))
            # Require finite eval base rate.
            self.assertTrue(np.isfinite(row["eval_base_rate"]))
        # Build the min/mean/max summary over the toy rows.
        summary = summarize_windows(rows)
        # Require the summary to cover every requested metric.
        for key in (
            "eval_pr_auc",
            "eval_roc_auc",
            "eval_precision",
            "eval_recall",
            "eval_alert_rate",
            "validation_alert_rate",
            "alert_rate_ratio",
            "eval_base_rate",
        ):
            # Require min, mean, and max keys.
            self.assertEqual(set(summary[key]), {"min", "mean", "max"})
        # Read the toy eval PR-AUC values.
        values = [row["eval_pr_auc"] for row in rows]
        # Require exact min/mean/max for eval PR-AUC.
        self.assertAlmostEqual(summary["eval_pr_auc"]["min"], min(values), places=12)
        # Require the mean to match numpy.
        self.assertAlmostEqual(summary["eval_pr_auc"]["mean"], float(np.mean(values)), places=12)
        # Require the maximum to match.
        self.assertAlmostEqual(summary["eval_pr_auc"]["max"], max(values), places=12)


# Cover the reproduction-gate contract.
class GateTests(unittest.TestCase):
    # Require a difference inside the tolerance to pass.
    def test_gate_passes_within_tolerance(self):
        # Compare a recorded value with a slightly different recomputed value.
        result = check_gate(0.5433295244093281, 0.5440000000000000)
        # Require the gate to pass.
        self.assertTrue(result["passed"])
        # Require the absolute difference to be reported.
        self.assertAlmostEqual(result["abs_diff"], 0.0006704755906719, places=12)
        # Require the frozen tolerance to be echoed.
        self.assertEqual(result["tolerance"], GATE_TOLERANCE)

    # Require a difference outside the tolerance to stop the run.
    def test_gate_fails_outside_tolerance(self):
        # Require a clear failure for a 0.002 difference.
        with self.assertRaises(RuntimeError):
            # Attempt the gate comparison.
            check_gate(0.500000, 0.502000)


# Cover the one-shot output guard.
class OneShotGuardTests(unittest.TestCase):
    # Require a missing output path to be allowed.
    def test_missing_output_is_allowed(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "rolling-backtest-raw.json"
            # Require the guard to return None.
            self.assertIsNone(assert_output_absent(path))

    # Require an existing raw output to refuse a second run.
    def test_existing_output_is_refused(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "rolling-backtest-raw.json"
            # Create a placeholder output.
            path.write_text("{}", encoding="utf-8")
            # Require the guard to refuse the run.
            with self.assertRaises(RuntimeError):
                # Attempt the one-shot check.
                assert_output_absent(path)


# Cover the aggregate-only JSON guard.
class AggregateOnlyTests(unittest.TestCase):
    # Require short lists at any nesting depth to pass.
    def test_small_lists_pass(self):
        # Build a payload with only short aggregate lists.
        payload = {
            "window_ends": list(WINDOW_ENDS),
            "limits": ["one", "two"],
            "nested": {"rows": [1, 2, 3]},
        }
        # Require the guard to return None.
        self.assertIsNone(assert_aggregates_only(payload))

    # Require a top-level list longer than the limit to be rejected.
    def test_list_over_limit_is_rejected(self):
        # Build a payload with one oversized list.
        payload = {"too_long": [0] * (MAX_LIST_LENGTH + 1)}
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the aggregate check.
            assert_aggregates_only(payload)

    # Require a nested list longer than the limit to be rejected.
    def test_nested_list_over_limit_is_rejected(self):
        # Build a payload with one oversized nested list.
        payload = {"outer": {"too_long": [0] * (MAX_LIST_LENGTH + 1)}}
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the aggregate check.
            assert_aggregates_only(payload)


# Cover the frozen-joblib hash guard.
class HashGuardTests(unittest.TestCase):
    # Require an unchanged file to return the same hash.
    def test_unchanged_hash_passes(self):
        # Use a temporary directory for the toy artifact.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the toy artifact path.
            path = Path(temporary) / "final_xgboost.joblib"
            # Write fixed bytes.
            path.write_bytes(b"frozen model bytes")
            # Read the before hash.
            before = sha256_file(path)
            # Require the after hash to match.
            self.assertEqual(assert_hash_unchanged(path, before), before)

    # Require a changed file to stop the run.
    def test_changed_hash_is_rejected(self):
        # Use a temporary directory for the toy artifact.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the toy artifact path.
            path = Path(temporary) / "final_xgboost.joblib"
            # Write the original bytes.
            path.write_bytes(b"frozen model bytes")
            # Read the before hash.
            before = sha256_file(path)
            # Change the bytes.
            path.write_bytes(b"changed model bytes")
            # Require a clear failure.
            with self.assertRaises(RuntimeError):
                # Attempt the hash check.
                assert_hash_unchanged(path, before)


# Cover the JSON-driven markdown renderer.
class MarkdownTests(unittest.TestCase):
    # Require rendered numbers and limits to come from the payload, not typed literals.
    def test_markdown_uses_payload_numbers(self):
        # Render a payload with one toy eval PR-AUC value.
        first = render_markdown(_toy_payload(0.612345))
        # Render a payload with a different toy eval PR-AUC value.
        second = render_markdown(_toy_payload(0.712345))
        # Require the first payload's numbers.
        self.assertIn("0.612345", first)
        # Require the second payload's numbers.
        self.assertIn("0.712345", second)
        # Require the two renders to differ when the payload changes.
        self.assertNotEqual(first, second)
        # Require every frozen window T to appear.
        for T in WINDOW_ENDS:
            # Check the window end in the rendered text.
            self.assertIn(str(T), first)
        # Require both estimator names to appear.
        self.assertIn("XGBoost", first)
        # Require the secondary estimator name.
        self.assertIn("logistic", first)
        # Require the hash value to appear.
        self.assertIn("a" * 64, first)
        # Require the five-steps limit to appear.
        self.assertIn("5 windows of 60 steps", first)
        # Require the dev-data-only limit to appear.
        self.assertIn("only dev data", first)
        # Require the simulated-data limit to appear.
        self.assertIn("simulated data", first)
        # Require the overlap limit to appear.
        self.assertIn("windows overlap training history", first)
        # Require the not-frozen-model limit to appear.
        self.assertIn("not a test of the frozen model", first)
        # Require the descriptive-only marker to appear.
        self.assertIn("Descriptive only", first)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
