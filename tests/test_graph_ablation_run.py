# Purpose: Define the failing-first contract for the A8b graph-ablation runner and its output guards.
# Inputs: Tiny in-memory frames, toy score arrays, temporary files, and fixed constants only; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for the reproduction gate, Model B OOF path, one-shot guard, aggregate-list guard, hash guard, and JSON-driven markdown.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_graph_ablation_run -v
# Used by: the A8b implementation in src/ablation/step_run_graph_ablation.py and the graph-ablation run round.

# Use the repository's unittest style so this file runs under the existing suite command.
import unittest

# Use temporary directories for the one-shot and hash guards.
import tempfile

# Resolve temporary file paths with pathlib.
from pathlib import Path

# Use numpy for deterministic toy arrays and finite checks.
import numpy as np

# Build toy feature matrices with pandas like the real loader.
import pandas as pd

# Import the frozen A8a constants used by the runner contract.
from src.ablation.graph_ablation import (
    # Use the pre-registered bootstrap seed.
    BOOTSTRAP_SEED,
    # Require the six M4 names to be removed.
    GRAPH_FEATURES,
    # Use the exact not-supported rule string.
    GRAPH_NOT_SUPPORTED,
    # Use the exact supported rule string.
    GRAPH_SUPPORTED,
    # Use the exact inconclusive rule string.
    INCONCLUSIVE,
)

# Import the runner helpers under test; this import fails first, which is the intended red state.
from src.ablation.step_run_graph_ablation import (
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
    # Evaluate the Model B out-of-fold path.
    evaluate_oof_estimator,
    # Render markdown only from payload values.
    render_markdown,
    # Hash one frozen model artifact.
    sha256_file,
)

# Import the frozen logistic factory so the OOF test uses the real pipeline wrapper.
from src.models.model_utils import logistic_factory


# Build a toy frame with two non-graph features and all six M4 graph features.
def _toy_oof_frame():
    # Seed a private generator so the fixture is identical on every run.
    rng = np.random.default_rng(13)
    # Build 240 rows across 120 hourly steps.
    row_count = 240
    # Repeat each step twice so every 24-step block has rows.
    steps = np.repeat(np.arange(721, 841), 2)
    # Draw one informative non-graph signal column.
    signal = rng.normal(size=row_count)
    # Draw one weak graph signal so the full model can differ from the ablated model.
    graph_signal = rng.normal(size=row_count)
    # Start the feature dictionary with the two non-graph columns.
    data = {"amount": signal, "log_amount": rng.normal(size=row_count)}
    # Add every M4 column; only the first one carries the weak graph signal.
    for index, name in enumerate(GRAPH_FEATURES):
        # Use the graph signal for the first M4 column and noise for the rest.
        data[name] = graph_signal if index == 0 else rng.normal(size=row_count)
    # Build the frame in a fixed column order.
    frame = pd.DataFrame(data)
    # Build binary labels from the signal plus a small graph contribution.
    labels = (signal + 0.2 * graph_signal > 0.0).astype(int)
    # Return the frame, labels, and steps together.
    return frame, labels, steps


# Build one toy estimator result with the runner's result schema.
def _toy_result(pr_full, pr_ablated, rule=GRAPH_SUPPORTED, role="primary"):
    # Compute the relative drop from the two PR-AUC values.
    relative_drop = (pr_full - pr_ablated) / pr_full
    # Return every field the markdown renderer reads.
    return {
        "role": role,
        "feature_counts": {"full": 27, "ablated": 21, "dropped": 6},
        "full": {"pr_auc": pr_full, "roc_auc": 0.900000, "rows": 86155, "positives": 1286},
        "ablated": {"pr_auc": pr_ablated, "roc_auc": 0.880000, "rows": 86155, "positives": 1286},
        "delta_pr_auc": pr_full - pr_ablated,
        "relative_drop": relative_drop,
        "bootstrap": {
            "ci_low": 0.010000,
            "ci_high": 0.200000,
            "n_resamples": 2000,
            "valid_resamples": 2000,
            "seed": 2026,
            "block_steps": 24,
            "ci_level": 0.95,
        },
        "rule": rule,
    }


# Build a toy committed payload with distinctive numbers.
def _toy_payload(pr_full=0.612345, pr_ablated=0.512345):
    # Build one estimator result per model.
    results = {
        "model_a": {
            "model": "Model A",
            "validation": "holdout validation steps 501-620",
            "estimators": {"xgboost": _toy_result(pr_full, pr_ablated)},
        },
        "model_b": {
            "model": "Model B",
            "validation": "3 time-ordered OOF folds",
            "estimators": {"logistic": _toy_result(pr_full, pr_ablated)},
        },
    }
    # Build a passing gate block.
    gate = {
        "recorded_pr_auc": 0.500000,
        "recomputed_pr_auc": 0.500500,
        "abs_diff": 0.000500,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
    }
    # Build two distinguishable hash blocks.
    hashes = {
        "model_a_xgboost": {
            "path": "models/model_a/final_xgboost.joblib",
            "before": "a" * 64,
            "after": "a" * 64,
            "unchanged": True,
        },
        "model_b_logistic": {
            "path": "models/model_b/final_logistic.joblib",
            "before": "b" * 64,
            "after": "b" * 64,
            "unchanged": True,
        },
    }
    # Build the committed payload.
    return build_payload(gate, gate, hashes, results)


# Cover the reproduction-gate contract.
class GateTests(unittest.TestCase):
    # Require a difference inside the tolerance to pass and report the values.
    def test_gate_passes_within_tolerance(self):
        # Compare a recorded value with a slightly different recomputed value.
        result = check_gate(0.500000, 0.500500)
        # Require the gate to pass.
        self.assertTrue(result["passed"])
        # Require the absolute difference to be reported.
        self.assertAlmostEqual(result["abs_diff"], 0.0005, places=12)
        # Require the frozen tolerance to be echoed.
        self.assertEqual(result["tolerance"], GATE_TOLERANCE)

    # Require a difference exactly at the tolerance to pass because the limit is inclusive.
    def test_gate_boundary_passes(self):
        # Compare values exactly 0.001 apart.
        result = check_gate(0.500000, 0.501000)
        # Require the boundary to pass.
        self.assertTrue(result["passed"])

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
            path = Path(temporary) / "graph-ablation-raw.json"
            # Require the guard to return None.
            self.assertIsNone(assert_output_absent(path))

    # Require an existing raw output to refuse a second run.
    def test_existing_output_is_refused(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "graph-ablation-raw.json"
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
            "graph_features": list(GRAPH_FEATURES),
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
            path = Path(temporary) / "final_logistic.joblib"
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


# Cover the Model B out-of-fold path.
class OofPathTests(unittest.TestCase):
    # Require the OOF path to score only the time-ordered validation folds.
    def test_model_b_oof_path_returns_scored_rows(self):
        # Read the toy frame, labels, and steps.
        frame, labels, steps = _toy_oof_frame()
        # Evaluate the full and ablated logistic OOF paths.
        result = evaluate_oof_estimator(
            list(frame.columns),
            logistic_factory,
            {"C": 1.0},
            frame,
            labels,
            steps,
            (1057, 1560),
            n_resamples=50,
        )
        # Require the ablated feature list to exclude every M4 column.
        self.assertEqual(result["features_ablated"], ["amount", "log_amount"])
        # Require the removed list to be the six M4 names.
        self.assertEqual(result["graph_features"], list(GRAPH_FEATURES))
        # Require the OOF path to drop the unscored first fold block.
        self.assertEqual(result["full"]["rows"], 180)
        # Require the ablated path to score the same rows.
        self.assertEqual(result["ablated"]["rows"], 180)
        # Require both paths to share the same positives.
        self.assertEqual(result["full"]["positives"], result["ablated"]["positives"])
        # Require finite full PR-AUC.
        self.assertTrue(np.isfinite(result["full"]["pr_auc"]))
        # Require finite ablated PR-AUC.
        self.assertTrue(np.isfinite(result["ablated"]["pr_auc"]))
        # Require finite full ROC-AUC.
        self.assertTrue(np.isfinite(result["full"]["roc_auc"]))
        # Require finite ablated ROC-AUC.
        self.assertTrue(np.isfinite(result["ablated"]["roc_auc"]))
        # Require the toy resample count to be echoed.
        self.assertEqual(result["bootstrap"]["n_resamples"], 50)
        # Require the frozen seed to be used.
        self.assertEqual(result["bootstrap"]["seed"], BOOTSTRAP_SEED)
        # Require one of the three pre-registered rule strings.
        self.assertIn(result["rule"], (GRAPH_SUPPORTED, GRAPH_NOT_SUPPORTED, INCONCLUSIVE))

    # Require the OOF path to reject any step inside the test range.
    def test_oof_path_rejects_test_steps(self):
        # Read the toy frame, labels, and steps.
        frame, labels, steps = _toy_oof_frame()
        # Copy the steps so the fixture is not mutated.
        bad_steps = steps.copy()
        # Put one step inside the Model B test range.
        bad_steps[0] = 1100
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the OOF path.
            evaluate_oof_estimator(
                list(frame.columns),
                logistic_factory,
                {"C": 1.0},
                frame,
                labels,
                bad_steps,
                (1057, 1560),
                n_resamples=10,
            )


# Cover the JSON-driven markdown renderer.
class MarkdownTests(unittest.TestCase):
    # Require rendered numbers to come from the payload, not typed literals.
    def test_markdown_uses_payload_numbers(self):
        # Render a payload with the first pair of PR-AUC values.
        first = render_markdown(_toy_payload(0.612345, 0.512345))
        # Render a payload with a different pair of PR-AUC values.
        second = render_markdown(_toy_payload(0.712345, 0.612345))
        # Require the first payload's full and ablated values.
        self.assertIn("0.612345", first)
        # Require the first payload's ablated value.
        self.assertIn("0.512345", first)
        # Require the second payload's full value.
        self.assertIn("0.712345", second)
        # Require the second payload's ablated value.
        self.assertIn("0.612345", second)
        # Require the two renders to differ when the payload changes.
        self.assertNotEqual(first, second)
        # Require every dropped graph feature to appear.
        for name in GRAPH_FEATURES:
            # Check the feature name in the rendered text.
            self.assertIn(name, first)
        # Require the rule outcome to appear.
        self.assertIn(GRAPH_SUPPORTED, first)
        # Require both hash values to appear.
        self.assertIn("a" * 64, first)
        # Require the second hash value to appear.
        self.assertIn("b" * 64, first)
        # Require the M2 compensation limit to appear.
        self.assertIn("M2 velocity features may compensate", first)
        # Require the wide-CI limit to appear.
        self.assertIn("458 positives in 61 accounts", first)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
