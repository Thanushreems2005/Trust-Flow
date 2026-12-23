# Purpose: Define the failing-first contract for the A9 leave-one-out graph ablation runner and its output guards.
# Inputs: Tiny in-memory frames, toy score arrays, temporary files, and fixed constants only; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for the gate, one-column LOO runs, six rows per model, one-shot guard, aggregate-list guard, hash guard, and JSON-driven markdown.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_graph_loo -v
# Used by: the A9 implementation in src/ablation/step_run_graph_loo.py and the graph-loo run round.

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

# Import the frozen A8a constants used by the LOO runner contract.
from src.ablation.graph_ablation import (
    # Use the pre-registered bootstrap seed.
    BOOTSTRAP_SEED,
    # Require the six M4 names to be removed one at a time.
    GRAPH_FEATURES,
)

# Import the runner helpers under test; this import fails first, which is the intended red state.
from src.ablation.step_run_graph_loo import (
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
    # Evaluate the Model B out-of-fold leave-one-out path.
    evaluate_oof_loo,
    # Evaluate the Model A holdout leave-one-out path.
    evaluate_holdout_loo,
    # Render markdown only from payload values.
    render_markdown,
    # Hash one frozen model artifact.
    sha256_file,
)

# Import the frozen logistic factory so the toy tests use the real pipeline wrapper.
from src.models.model_utils import logistic_factory


# Build a toy holdout frame with two non-graph features and all six M4 graph features.
def _toy_holdout_fixture():
    # Seed a private generator so the fixture is identical on every run.
    rng = np.random.default_rng(17)
    # Build 120 training rows across 60 hourly steps.
    train_count = 120
    # Build 96 validation rows across 48 hourly steps.
    valid_count = 96
    # Repeat training steps twice so every 24-step block has rows.
    train_steps = np.repeat(np.arange(1, 61), 2)
    # Repeat validation steps twice so every 24-step block has rows.
    valid_steps = np.repeat(np.arange(101, 149), 2)
    # Draw training non-graph signal.
    train_signal = rng.normal(size=train_count)
    # Draw validation non-graph signal.
    valid_signal = rng.normal(size=valid_count)
    # Draw training weak graph signal.
    train_graph = rng.normal(size=train_count)
    # Draw validation weak graph signal.
    valid_graph = rng.normal(size=valid_count)
    # Start the training dictionary with two non-graph columns.
    train_data = {"amount": train_signal, "log_amount": rng.normal(size=train_count)}
    # Start the validation dictionary with two non-graph columns.
    valid_data = {"amount": valid_signal, "log_amount": rng.normal(size=valid_count)}
    # Add every M4 column; only the first carries the weak graph signal.
    for index, name in enumerate(GRAPH_FEATURES):
        # Use noise for the remaining graph columns.
        train_data[name] = train_graph if index == 0 else rng.normal(size=train_count)
        # Use noise for the remaining graph columns.
        valid_data[name] = valid_graph if index == 0 else rng.normal(size=valid_count)
    # Build the training frame in fixed column order.
    x_train = pd.DataFrame(train_data)
    # Build the validation frame in the same column order.
    x_valid = pd.DataFrame(valid_data)
    # Build binary training labels from signal plus a small graph contribution.
    y_train = (train_signal + 0.2 * train_graph > 0.0).astype(int)
    # Build binary validation labels from signal plus a small graph contribution.
    y_valid = (valid_signal + 0.2 * valid_graph > 0.0).astype(int)
    # Return both windows and their step numbers together.
    return x_train, y_train, train_steps, x_valid, y_valid, valid_steps


# Build a toy out-of-fold frame with 240 rows across 120 hourly steps.
def _toy_oof_fixture():
    # Seed a private generator so the fixture is identical on every run.
    rng = np.random.default_rng(13)
    # Build 240 rows across 120 hourly steps.
    row_count = 240
    # Repeat each step twice so every 24-step block has rows.
    steps = np.repeat(np.arange(721, 841), 2)
    # Draw one informative non-graph signal column.
    signal = rng.normal(size=row_count)
    # Draw one weak graph signal so the full model can differ from ablated models.
    graph_signal = rng.normal(size=row_count)
    # Start the feature dictionary with the two non-graph columns.
    data = {"amount": signal, "log_amount": rng.normal(size=row_count)}
    # Add every M4 column; only the first carries the weak graph signal.
    for index, name in enumerate(GRAPH_FEATURES):
        # Use the graph signal for the first M4 column and noise for the rest.
        data[name] = graph_signal if index == 0 else rng.normal(size=row_count)
    # Build the frame in a fixed column order.
    frame = pd.DataFrame(data)
    # Build binary labels from the signal plus a small graph contribution.
    labels = (signal + 0.2 * graph_signal > 0.0).astype(int)
    # Return the frame, labels, and steps together.
    return frame, labels, steps


# Build one toy LOO result block for markdown tests.
def _toy_model_result(model_name, estimator_name, validation, full_pr, ablated_pr):
    # Build the shared full-feature metric block.
    full = {"pr_auc": full_pr, "roc_auc": 0.900000, "rows": 100, "positives": 20}
    # Build one LOO row per graph feature.
    loo = []
    # Walk the six graph feature names in order.
    for name in GRAPH_FEATURES:
        # Build the ablated metric block with the toy ablated PR-AUC.
        ablated = {"pr_auc": ablated_pr, "roc_auc": 0.880000, "rows": 100, "positives": 20}
        # Append the row with every field the markdown renderer reads.
        loo.append(
            {
                "removed_feature": name,
                "feature_count_full": 27,
                "feature_count_ablated": 26,
                "ablated": ablated,
                "absolute_drop_pr_auc": full_pr - ablated_pr,
                "relative_drop": (full_pr - ablated_pr) / full_pr,
                "bootstrap": {
                    "ci_low": 0.010000,
                    "ci_high": 0.200000,
                    "n_resamples": 2000,
                    "valid_resamples": 2000,
                    "seed": 2026,
                    "block_steps": 24,
                    "ci_level": 0.95,
                },
            }
        )
    # Build the copied drop-all-six comparison row.
    drop_all_six = {
        "source": "docs/graph-ablation-raw.json",
        "source_model": "model_a",
        "source_estimator": "xgboost",
        "dropped_feature_count": 6,
        "full": dict(full),
        "ablated": {"pr_auc": 0.400000, "roc_auc": 0.870000, "rows": 100, "positives": 20},
        "absolute_drop_pr_auc": full_pr - 0.400000,
        "relative_drop": (full_pr - 0.400000) / full_pr,
        "bootstrap": {
            "ci_low": 0.050000,
            "ci_high": 0.250000,
            "n_resamples": 2000,
            "valid_resamples": 2000,
            "seed": 2026,
            "block_steps": 24,
            "ci_level": 0.95,
        },
    }
    # Return the complete model result block.
    return {
        "model": model_name,
        "estimator": estimator_name,
        "role": "primary",
        "validation": validation,
        "feature_counts": {"full": 27, "ablated": 26, "dropped": 1},
        "full": full,
        "loo": loo,
        "drop_all_six": drop_all_six,
    }


# Build a toy committed payload with distinctive numbers.
def _toy_payload(full_pr=0.612345, ablated_pr=0.512345):
    # Build a passing gate block for Model A.
    gate_a = {
        "recorded_pr_auc": 0.500000,
        "recomputed_pr_auc": 0.500500,
        "abs_diff": 0.000500,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "rows": 86155,
        "positives": 1286,
    }
    # Build a passing gate block for Model B.
    gate_b = {
        "recorded_pr_auc": 0.340000,
        "recomputed_pr_auc": 0.340500,
        "abs_diff": 0.000500,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "rows": 110016,
        "positives": 458,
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
    # Build both model result blocks.
    results = {
        "model_a": _toy_model_result(
            "Model A",
            "XGBoost",
            "holdout validation steps 501-620",
            full_pr,
            ablated_pr,
        ),
        "model_b": _toy_model_result(
            "Model B",
            "logistic",
            "3 time-ordered OOF folds via time_ordered_folds",
            full_pr,
            ablated_pr,
        ),
    }
    # Build the committed payload.
    return build_payload(gate_a, gate_b, hashes, results)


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

    # Require a difference outside the tolerance to stop the run.
    def test_gate_fails_outside_tolerance(self):
        # Require a clear failure for a 0.002 difference.
        with self.assertRaises(RuntimeError):
            # Attempt the gate comparison.
            check_gate(0.500000, 0.502000)


# Cover the Model A holdout leave-one-out path.
class HoldoutLooTests(unittest.TestCase):
    # Require exactly six runs and exactly one removed column per ablated fit.
    def test_holdout_loo_removes_one_column_per_run(self):
        # Read the toy holdout windows.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_holdout_fixture()
        # Collect the columns passed to each fitted estimator.
        recorded_columns = []

        # Wrap the frozen logistic factory to record the exact columns passed to fit.
        def recording_factory(params, y):
            # Build the real frozen pipeline estimator.
            base = logistic_factory(params, y)

            # Delegate to the real estimator while recording fit columns.
            class RecordingEstimator:
                # Record columns and fit the frozen estimator.
                def fit(self, inside_x, inside_y):
                    # Record the exact columns for this fit.
                    recorded_columns.append(list(inside_x.columns))
                    # Fit the frozen estimator.
                    base.fit(inside_x, inside_y)
                    # Return self so the factory contract is satisfied.
                    return self

                # Delegate prediction to the frozen estimator.
                def predict_proba(self, inside_x):
                    # Return the real predicted probabilities.
                    return base.predict_proba(inside_x)

            # Return the recording wrapper.
            return RecordingEstimator()

        # Run the holdout LOO path with the recording factory.
        result = evaluate_holdout_loo(
            list(x_train.columns),
            recording_factory,
            {"C": 1.0},
            x_train,
            y_train,
            train_steps,
            x_valid,
            y_valid,
            valid_steps,
            (621, 743),
            n_resamples=25,
        )
        # Require one full fit plus six single-feature-ablation fits.
        self.assertEqual(len(recorded_columns), 7)
        # Require the first fit to use every feature.
        self.assertEqual(recorded_columns[0], list(x_train.columns))
        # Require exactly six LOO rows.
        self.assertEqual(len(result["loo"]), 6)
        # Collect the removed features from the six rows.
        removed = [row["removed_feature"] for row in result["loo"]]
        # Require each of the six M4 features to be removed once.
        self.assertEqual(removed, list(GRAPH_FEATURES))
        # Collect the columns used by the six ablated fits.
        ablated_fit_columns = recorded_columns[1:]
        # Require six ablated fits.
        self.assertEqual(len(ablated_fit_columns), 6)
        # Track the features actually missing from each ablated fit.
        missing_per_fit = []
        # Check every ablated fit's columns.
        for columns in ablated_fit_columns:
            # Require one fewer column than the full matrix.
            self.assertEqual(len(columns), len(x_train.columns) - 1)
            # Find the columns removed from this fit.
            missing = sorted(set(x_train.columns) - set(columns))
            # Require exactly one removed column per fit.
            self.assertEqual(len(missing), 1)
            # Append the removed column for the aggregate check.
            missing_per_fit.append(missing[0])
        # Require the six fits to remove the six distinct M4 features.
        self.assertEqual(sorted(missing_per_fit), sorted(GRAPH_FEATURES))
        # Check every returned row's counts, metrics, and interval.
        for row in result["loo"]:
            # Require the full and ablated feature counts to differ by one.
            self.assertEqual(row["feature_count_ablated"], row["feature_count_full"] - 1)
            # Require finite ablated PR-AUC.
            self.assertTrue(np.isfinite(row["ablated"]["pr_auc"]))
            # Require finite ablated ROC-AUC.
            self.assertTrue(np.isfinite(row["ablated"]["roc_auc"]))
            # Require finite absolute drop.
            self.assertTrue(np.isfinite(row["absolute_drop_pr_auc"]))
            # Require finite relative drop.
            self.assertTrue(np.isfinite(row["relative_drop"]))
            # Require the toy resample count to be echoed.
            self.assertEqual(row["bootstrap"]["n_resamples"], 25)
            # Require the frozen bootstrap seed.
            self.assertEqual(row["bootstrap"]["seed"], BOOTSTRAP_SEED)

    # Require the holdout path to reject test-window steps before fitting.
    def test_holdout_loo_rejects_test_steps(self):
        # Read the toy holdout windows.
        x_train, y_train, train_steps, x_valid, y_valid, valid_steps = _toy_holdout_fixture()
        # Copy the validation steps so the fixture is not mutated.
        bad_steps = valid_steps.copy()
        # Put one validation step inside the Model A test range.
        bad_steps[0] = 650
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the holdout LOO path.
            evaluate_holdout_loo(
                list(x_train.columns),
                logistic_factory,
                {"C": 1.0},
                x_train,
                y_train,
                train_steps,
                x_valid,
                y_valid,
                bad_steps,
                (621, 743),
                n_resamples=10,
            )


# Cover the Model B out-of-fold leave-one-out path.
class OofLooTests(unittest.TestCase):
    # Require six OOF runs with one removed feature each and shared scored rows.
    def test_oof_loo_returns_six_single_feature_runs(self):
        # Read the toy OOF frame, labels, and steps.
        frame, labels, steps = _toy_oof_fixture()
        # Run the OOF LOO path with a small toy resample count.
        result = evaluate_oof_loo(
            list(frame.columns),
            logistic_factory,
            {"C": 1.0},
            frame,
            labels,
            steps,
            (1057, 1560),
            n_resamples=25,
        )
        # Require exactly six LOO rows.
        self.assertEqual(len(result["loo"]), 6)
        # Require each row to remove exactly one distinct M4 feature.
        self.assertEqual([row["removed_feature"] for row in result["loo"]], list(GRAPH_FEATURES))
        # Require the full path to score the expected 180 non-NaN rows.
        self.assertEqual(result["full"]["rows"], 180)
        # Check every returned row's counts, metrics, and interval.
        for row in result["loo"]:
            # Require one fewer feature in each ablated run.
            self.assertEqual(row["feature_count_ablated"], row["feature_count_full"] - 1)
            # Require the ablated OOF path to score the same rows.
            self.assertEqual(row["ablated"]["rows"], 180)
            # Require the ablated path to share the same positives.
            self.assertEqual(row["ablated"]["positives"], result["full"]["positives"])
            # Require finite ablated PR-AUC.
            self.assertTrue(np.isfinite(row["ablated"]["pr_auc"]))
            # Require finite ablated ROC-AUC.
            self.assertTrue(np.isfinite(row["ablated"]["roc_auc"]))
            # Require finite absolute drop.
            self.assertTrue(np.isfinite(row["absolute_drop_pr_auc"]))
            # Require finite relative drop.
            self.assertTrue(np.isfinite(row["relative_drop"]))
            # Require the toy resample count to be echoed.
            self.assertEqual(row["bootstrap"]["n_resamples"], 25)
            # Require the frozen bootstrap seed.
            self.assertEqual(row["bootstrap"]["seed"], BOOTSTRAP_SEED)

    # Require the OOF path to reject any step inside the test range.
    def test_oof_loo_rejects_test_steps(self):
        # Read the toy OOF frame, labels, and steps.
        frame, labels, steps = _toy_oof_fixture()
        # Copy the steps so the fixture is not mutated.
        bad_steps = steps.copy()
        # Put one step inside the Model B test range.
        bad_steps[0] = 1100
        # Require a clear failure.
        with self.assertRaises(ValueError):
            # Attempt the OOF LOO path.
            evaluate_oof_loo(
                list(frame.columns),
                logistic_factory,
                {"C": 1.0},
                frame,
                labels,
                bad_steps,
                (1057, 1560),
                n_resamples=10,
            )


# Cover the one-shot output guard.
class OneShotGuardTests(unittest.TestCase):
    # Require a missing output path to be allowed.
    def test_missing_output_is_allowed(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "graph-loo-raw.json"
            # Require the guard to return None.
            self.assertIsNone(assert_output_absent(path))

    # Require an existing raw output to refuse a second run.
    def test_existing_output_is_refused(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "graph-loo-raw.json"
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


# Cover the JSON-driven markdown renderer.
class MarkdownTests(unittest.TestCase):
    # Require rendered numbers and limits to come from the payload, not typed literals.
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
        # Require both hash values to appear.
        self.assertIn("a" * 64, first)
        # Require the second hash value to appear.
        self.assertIn("b" * 64, first)
        # Require the substitution limit to appear.
        self.assertIn("LOO understates features that substitute for each other", first)
        # Require the rough-CI limit to appear.
        self.assertIn("Model A validation has about 5 blocks so CIs are rough", first)
        # Require the time-proxy limit to appear.
        self.assertIn("recipient_age_steps may proxy time", first)
        # Require the validation-only limit to appear.
        self.assertIn("validation only", first)
        # Require the drop-all-six comparison label to appear.
        self.assertIn("drop all 6", first)
        # Require no pass/fail rule outcome to be rendered for the LOO rows.
        self.assertNotIn("graph supported", first)
        # Require no not-supported outcome to be rendered for the LOO rows.
        self.assertNotIn("graph not supported", first)
        # Require no inconclusive outcome to be rendered for the LOO rows.
        self.assertNotIn("INCONCLUSIVE", first)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
