# Purpose: Define the failing-first contract for the A11 ATO account policy helpers, OOF score regeneration, runner, and output guards.
# Inputs: Tiny in-memory arrays, toy frames, temporary files, mocks, and fixed constants only; no real feature table, data file, or frozen artifact is loaded.
# Outputs: Unittest pass/fail results for exact hold windows, causal decisions, fold-1/2-only tuning, test-step rejection, OOF alignment/gates, one-shot/aggregate/hash guards, and JSON-driven markdown.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ato_account_policy -v
# Used by: the A11 implementation in src/policy/ato_account_policy.py and src/policy/step_run_ato_policy.py.

# Use the repository's unittest style so this file runs under the existing suite command.
import unittest

# Use temporary directories for one-shot, hash, and npz guards.
import tempfile

# Resolve temporary file paths with pathlib.
from pathlib import Path

# Use mocks to prove the score-generation path avoids the frozen joblib and test window.
from unittest import mock

# Use numpy for deterministic toy arrays and finite checks.
import numpy as np

# Build toy frames with pandas like the real loader.
import pandas as pd

# Import the pure ATO account-policy helpers under test.
from src.policy.ato_account_policy import (
    # Require the frozen accumulation grid.
    ACCUMULATION_CONFIGS,
    # Require the single evaluation fold.
    EVALUATION_FOLD,
    # Require the frozen false-positive gate.
    EXPECTED_OOF_FP,
    # Require the frozen positives count gate.
    EXPECTED_OOF_POSITIVES,
    # Require the frozen scored-row count gate.
    EXPECTED_OOF_ROWS,
    # Require the frozen step range gate.
    EXPECTED_OOF_STEPS,
    # Require the frozen true-positive gate.
    EXPECTED_OOF_TP,
    # Require the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Require the frozen hold grid.
    HOLD_STEPS,
    # Require the frozen Model B test range.
    MODEL_B_TEST_RANGE,
    # Require the frozen quantile grid.
    QUANTILE_LEVELS,
    # Require the recorded OOF PR-AUC.
    RECORDED_OOF_PR_AUC,
    # Require the tuning fold pair.
    TUNING_FOLDS,
    # Reject any Model B test-window step.
    assert_no_test_steps,
    # Evaluate the selected policies on fold 3.
    evaluate_fold3_policies,
    # Compute P0 per-event alerts.
    policy_alerts_p0,
    # Compute P1 account-hold alerts.
    policy_alerts_p1,
    # Compute P2 account-accumulation alerts.
    policy_alerts_p2,
    # Compute fold metrics for one alert vector.
    policy_metrics,
    # Tune P1 hold lengths on folds 1-2.
    tune_p1,
    # Tune P2 accumulation settings on folds 1-2.
    tune_p2,
)

# Import the runner helpers under test.
from src.policy.step_run_ato_policy import (
    # Require the frozen gate tolerance.
    GATE_TOLERANCE,
    # Require the aggregate-list limit.
    MAX_LIST_LENGTH,
    # Require the gitignored OOF artifact path.
    OOF_SCORES_PATH,
    # Require the committed raw JSON path.
    RAW_PATH,
    # Reject any oversized aggregate list.
    assert_aggregates_only,
    # Require the frozen Model B logistic hash to stay unchanged.
    assert_hash_unchanged,
    # Refuse to overwrite an existing raw output.
    assert_output_absent,
    # Build the committed payload from computed blocks.
    build_payload,
    # Validate the regenerated OOF arrays against the frozen gate.
    compute_oof_gate,
    # Encode raw account names into deterministic integer ids.
    encode_account_ids,
    # Generate Model B logistic OOF arrays in memory.
    generate_model_b_oof_scores,
    # Render markdown only from payload values.
    render_markdown,
    # Save finite row-level OOF arrays to a gitignored npz.
    save_oof_scores,
    # Hash one frozen model artifact.
    sha256_file,
)


# Build a deterministic toy OOF frame with folds 1-2 for tuning and fold 3 for evaluation.
def _toy_policy_arrays():
    # Set four events per fold with allowed dev steps below the forbidden test range.
    steps = np.arange(900, 912, dtype=np.int64)
    # Give every fold two accounts so account-level metrics are meaningful.
    accounts = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    # Mark both accounts as ATO accounts on folds 1-2 and fold 3.
    labels = np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0], dtype=np.int64)
    # Place several P0 alerts in folds 1-2 and distinct values in fold 3.
    scores = np.array(
        [0.99, 0.99, 0.99, 0.1, 0.2, 0.99, 0.1, 0.1, 0.5, 0.6, 0.7, 0.8],
        dtype=float,
    )
    # Assign the frozen three fold ids in event order.
    folds = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64)
    # Return the toy arrays as a dictionary.
    return {
        "step": steps,
        "account_id": accounts,
        "label": labels,
        "score": scores,
        "fold_id": folds,
    }


# Build a small toy payload for JSON-driven markdown tests.
def _toy_payload(precision):
    # Build one passing gate block with the recorded OOF value.
    gate = {
        "recorded_pr_auc": RECORDED_OOF_PR_AUC,
        "recomputed_pr_auc": RECORDED_OOF_PR_AUC,
        "abs_diff": 0.0,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "scored_rows": EXPECTED_OOF_ROWS,
        "positives": EXPECTED_OOF_POSITIVES,
        "steps": list(EXPECTED_OOF_STEPS),
        "threshold": FROZEN_THRESHOLD,
        "threshold_tp": EXPECTED_OOF_TP,
        "threshold_fp": EXPECTED_OOF_FP,
    }
    # Build one metric block with the requested distinctive precision.
    metrics = {
        "distinct_ato_accounts": 2,
        "accounts_caught": 1,
        "ato_events_caught_or_held": 1,
        "event_precision": precision,
        "alert_volume": 2,
        "median_steps_from_first_ato_event_to_first_alert": 3.0,
    }
    # Build both tuning blocks with one candidate row each.
    tuning_p1 = {
        "selected": {"H": 12},
        "p0_alert_volume": 4,
        "max_alert_volume": 12,
        "tuning_rows": [
            {"H": 12, "eligible": True, "metrics": metrics},
        ],
    }
    # Build the P2 tuning block with one candidate row.
    tuning_p2 = {
        "selected": {"m": 2, "k": 3, "q_level": 0.95, "q": 0.5},
        "p0_alert_volume": 4,
        "max_alert_volume": 12,
        "quantiles": [{"q_level": 0.95, "q": 0.5}],
        "tuning_rows": [
            {"m": 2, "k": 3, "q_level": 0.95, "q": 0.5, "eligible": True, "metrics": metrics},
        ],
    }
    # Build the fold-3 evaluation block for all three policies.
    fold3 = {
        "p0": {"settings": {"threshold": FROZEN_THRESHOLD}, "metrics": metrics},
        "p1": {"settings": {"threshold": FROZEN_THRESHOLD, "H": 12}, "metrics": metrics},
        "p2": {"settings": {"m": 2, "k": 3, "q": 0.5}, "metrics": metrics},
    }
    # Build one unchanged-hash block.
    hashes = {
        "model_b_logistic": {
            "path": "models/model_b/final_logistic.joblib",
            "before": "b" * 64,
            "after": "b" * 64,
            "unchanged": True,
        }
    }
    # Return the payload built by the production builder.
    return build_payload(gate, tuning_p1, tuning_p2, fold3, hashes)


# Cover exact P1 hold windows and P2 accumulation decisions.
class PolicyRuleTests(unittest.TestCase):
    # Require P1 hold to cover exactly the H steps after a trigger without extending on held events.
    def test_hold_windows_exact(self):
        # Put one trigger and several low-score follow-up rows on each account.
        steps = np.array([1, 2, 3, 4, 5, 10, 11, 12, 13, 14], dtype=np.int64)
        # Keep low follow-up scores below the frozen threshold.
        scores = np.array([0.95, 0.1, 0.1, 0.1, 0.1, 0.95, 0.1, 0.1, 0.1, 0.1])
        # Separate the two accounts so holds do not cross accounts.
        accounts = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)
        # Compute alerts with H=2.
        alerts = policy_alerts_p1(steps, scores, accounts, 2, threshold=0.9)
        # Require the trigger and exactly steps 2 and 3 to alert for account 1.
        self.assertEqual(
            alerts.tolist(),
            [True, True, True, False, False, True, True, True, False, False],
        )
        # Require held low-score events not to extend the hold past step 3.
        self.assertFalse(bool(alerts[4]))
        # Require P0 to alert only the two exact threshold triggers.
        p0 = policy_alerts_p0(scores, threshold=0.9)
        # Check the P0 trigger positions.
        self.assertEqual(p0.tolist(), [True, False, False, False, False, True, False, False, False, False])

    # Require P2 to alert only when at least m of the last k account scores reach q.
    def test_account_accumulation_exact(self):
        # Keep one account so the rolling last-k window is explicit.
        scores = np.array([0.95, 0.2, 0.95, 0.1, 0.95], dtype=float)
        # Use one account id for every row.
        accounts = np.ones(5, dtype=np.int64)
        # Compute P2 alerts with m=2, k=3, q=0.9.
        alerts = policy_alerts_p2(scores, accounts, 2, 3, 0.9)
        # Require the third and fifth events to alert and the others not to alert.
        self.assertEqual(alerts.tolist(), [False, False, True, False, True])

    # Require P1 and P2 decisions on earlier rows not to change when later scores are shuffled.
    def test_only_past_events_used(self):
        # Build stepping rows and mixed accounts.
        steps = np.arange(1, 13, dtype=np.int64)
        # Repeat two accounts so both have rolling histories.
        accounts = np.array([1, 1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 2], dtype=np.int64)
        # Seed a mixture of threshold triggers and low scores.
        scores = np.array([0.99, 0.2, 0.95, 0.1, 0.99, 0.3, 0.2, 0.1, 0.9, 0.2, 0.1, 0.95])
        # Cut after the first six rows.
        cut = 6
        # Compute original P1 decisions.
        p1_original = policy_alerts_p1(steps, scores, accounts, 3, threshold=0.9)
        # Compute original P2 decisions.
        p2_original = policy_alerts_p2(scores, accounts, 2, 3, 0.9)
        # Copy the score vector before changing only later rows.
        changed_scores = scores.copy()
        # Reverse later scores while leaving earlier rows untouched.
        changed_scores[cut:] = scores[cut:][::-1]
        # Compute P1 decisions after the later shuffle.
        p1_changed = policy_alerts_p1(steps, changed_scores, accounts, 3, threshold=0.9)
        # Compute P2 decisions after the later shuffle.
        p2_changed = policy_alerts_p2(changed_scores, accounts, 2, 3, 0.9)
        # Require every earlier P1 decision to remain identical.
        self.assertEqual(p1_original[:cut].tolist(), p1_changed[:cut].tolist())
        # Require every earlier P2 decision to remain identical.
        self.assertEqual(p2_original[:cut].tolist(), p2_changed[:cut].tolist())

    # Require metrics to use account-level caught counts and first-event-to-first-alert steps.
    def test_fold_metrics_exact(self):
        # Mark account 3 as ATO but leave it unalerted.
        labels = np.array([1, 0, 1, 0, 1], dtype=np.int64)
        # Give the two caught ATO accounts and one uncaught ATO account distinct ids.
        accounts = np.array([1, 1, 2, 2, 3], dtype=np.int64)
        # Set first ATO event steps at 10, 20, and 30.
        steps = np.array([10, 11, 20, 21, 30], dtype=np.int64)
        # Alert account 1 at step 10 and account 2 first at step 21.
        alerts = np.array([True, True, False, True, False], dtype=bool)
        # Compute the fold metrics.
        metrics = policy_metrics(labels, accounts, steps, alerts)
        # Require three distinct ATO accounts.
        self.assertEqual(metrics["distinct_ato_accounts"], 3)
        # Require two caught ATO accounts.
        self.assertEqual(metrics["accounts_caught"], 2)
        # Require one ATO event caught because only the step-10 ATO row was alerted.
        self.assertEqual(metrics["ato_events_caught_or_held"], 1)
        # Require precision 1/3 because three rows were alerted and one is ATO.
        self.assertAlmostEqual(metrics["event_precision"], 1.0 / 3.0, places=12)
        # Require alert volume three.
        self.assertEqual(metrics["alert_volume"], 3)
        # Require median delay (0 and 1) = 0.5 steps across caught ATO accounts.
        self.assertAlmostEqual(metrics["median_steps_from_first_ato_event_to_first_alert"], 0.5, places=12)


# Cover the fold-1/2-only tuning contract.
class TuningTests(unittest.TestCase):
    # Require P1 and P2 tuning to depend only on folds 1-2 and obey the 3x P0 volume rule.
    def test_tuning_uses_folds_1_2_only(self):
        # Build the toy fold arrays.
        arrays = _toy_policy_arrays()
        # Tune P1 on the original arrays.
        p1_first = tune_p1(
            arrays["step"],
            arrays["score"],
            arrays["label"],
            arrays["account_id"],
            arrays["fold_id"],
        )
        # Tune P2 on the original arrays.
        p2_first = tune_p2(
            arrays["step"],
            arrays["score"],
            arrays["label"],
            arrays["account_id"],
            arrays["fold_id"],
        )
        # Copy the arrays before changing only fold 3.
        changed = {key: value.copy() for key, value in arrays.items()}
        # Flip every fold-3 score so any accidental fold-3 use changes tuning.
        fold3_mask = changed["fold_id"] == EVALUATION_FOLD
        # Replace with a distinctive fold-3 score pattern.
        changed["score"][fold3_mask] = np.linspace(0.01, 0.99, int(fold3_mask.sum()))
        # Flip fold-3 labels too.
        changed["label"][fold3_mask] = 1 - changed["label"][fold3_mask]
        # Retune P1 after changing only fold 3.
        p1_second = tune_p1(
            changed["step"],
            changed["score"],
            changed["label"],
            changed["account_id"],
            changed["fold_id"],
        )
        # Retune P2 after changing only fold 3.
        p2_second = tune_p2(
            changed["step"],
            changed["score"],
            changed["label"],
            changed["account_id"],
            changed["fold_id"],
        )
        # Require identical P1 tuning results and selected setting.
        self.assertEqual(p1_first, p1_second)
        # Require identical P2 tuning results and selected setting.
        self.assertEqual(p2_first, p2_second)
        # Require the P1 volume cap to be exactly three times P0 volume.
        self.assertEqual(p1_first["max_alert_volume"], 3 * p1_first["p0_alert_volume"])
        # Require the P2 volume cap to be exactly three times P0 volume.
        self.assertEqual(p2_first["max_alert_volume"], 3 * p2_first["p0_alert_volume"])
        # Require the selected P1 candidate to maximize accounts caught among eligible rows.
        eligible_p1 = [row for row in p1_first["tuning_rows"] if row["eligible"]]
        # Read the maximum eligible caught count.
        best_p1 = max(row["metrics"]["accounts_caught"] for row in eligible_p1)
        # Find the selected P1 row.
        selected_p1 = [row for row in eligible_p1 if row["H"] == p1_first["selected"]["H"]][0]
        # Require the selected row to reach the maximum eligible caught count.
        self.assertEqual(selected_p1["metrics"]["accounts_caught"], best_p1)
        # Require selected P1 volume to obey the cap.
        self.assertLessEqual(selected_p1["metrics"]["alert_volume"], p1_first["max_alert_volume"])
        # Require the selected P2 candidate to maximize accounts caught among eligible rows.
        eligible_p2 = [row for row in p2_first["tuning_rows"] if row["eligible"]]
        # Read the maximum eligible caught count.
        best_p2 = max(row["metrics"]["accounts_caught"] for row in eligible_p2)
        # Find the selected P2 row by all four settings.
        selected_p2 = [
            row
            for row in eligible_p2
            if row["m"] == p2_first["selected"]["m"]
            and row["k"] == p2_first["selected"]["k"]
            and row["q_level"] == p2_first["selected"]["q_level"]
        ][0]
        # Require the selected row to reach the maximum eligible caught count.
        self.assertEqual(selected_p2["metrics"]["accounts_caught"], best_p2)
        # Require selected P2 volume to obey the cap.
        self.assertLessEqual(selected_p2["metrics"]["alert_volume"], p2_first["max_alert_volume"])
        # Require every declared P1 candidate to appear.
        self.assertEqual([row["H"] for row in p1_first["tuning_rows"]], list(HOLD_STEPS))
        # Require every declared P2 candidate to appear.
        self.assertEqual(len(p2_first["tuning_rows"]), len(ACCUMULATION_CONFIGS) * len(QUANTILE_LEVELS))
        # Require every declared quantile level to be reported.
        self.assertEqual([row["q_level"] for row in p2_first["quantiles"]], list(QUANTILE_LEVELS))

    # Require fold-3 evaluation to apply the selected settings to fold 3 only.
    def test_evaluate_fold3_policies_returns_three_policy_blocks(self):
        # Build the toy fold arrays.
        arrays = _toy_policy_arrays()
        # Tune P1 and P2 on folds 1-2.
        p1 = tune_p1(
            arrays["step"],
            arrays["score"],
            arrays["label"],
            arrays["account_id"],
            arrays["fold_id"],
        )
        # Tune P2 on the same training folds.
        p2 = tune_p2(
            arrays["step"],
            arrays["score"],
            arrays["label"],
            arrays["account_id"],
            arrays["fold_id"],
        )
        # Evaluate once on fold 3.
        fold3 = evaluate_fold3_policies(
            arrays["step"],
            arrays["score"],
            arrays["label"],
            arrays["account_id"],
            arrays["fold_id"],
            p1["selected"]["H"],
            p2["selected"]["m"],
            p2["selected"]["k"],
            p2["selected"]["q"],
        )
        # Require all three policies.
        self.assertEqual(set(fold3), {"p0", "p1", "p2"})
        # Require every requested metric key.
        for name in ("p0", "p1", "p2"):
            # Read the metric block.
            metrics = fold3[name]["metrics"]
            # Check every required fold-3 field.
            for key in (
                "distinct_ato_accounts",
                "accounts_caught",
                "ato_events_caught_or_held",
                "event_precision",
                "alert_volume",
                "median_steps_from_first_ato_event_to_first_alert",
            ):
                # Require the key to exist.
                self.assertIn(key, metrics)


# Cover the forbidden Model B test-window guard.
class TestStepGuardTests(unittest.TestCase):
    # Require any step inside the Model B test range to raise.
    def test_test_steps_raise(self):
        # Require the first test step to raise.
        with self.assertRaises(ValueError):
            # Check a step at the test-window start.
            assert_no_test_steps([1056, 1057])
        # Require the last test step to raise.
        with self.assertRaises(ValueError):
            # Check a step at the test-window end.
            assert_no_test_steps([1560])
        # Allow dev steps below and steps after the test range.
        self.assertIsNone(assert_no_test_steps([1056, 1561]))

    # Require fold-3 evaluation to reject arrays carrying test-window steps.
    def test_evaluate_fold3_rejects_test_steps(self):
        # Build toy fold arrays.
        arrays = _toy_policy_arrays()
        # Replace fold-3 steps with a forbidden test step.
        arrays["step"][arrays["fold_id"] == EVALUATION_FOLD] = 1057
        # Require evaluation to stop before computing metrics.
        with self.assertRaises(ValueError):
            # Attempt fold-3 evaluation with forbidden steps.
            evaluate_fold3_policies(
                arrays["step"],
                arrays["score"],
                arrays["label"],
                arrays["account_id"],
                arrays["fold_id"],
                12,
                2,
                3,
                0.5,
            )

# Cover the amended OOF score-generation path.
class ScoreGenerationTests(unittest.TestCase):
    # Build a toy 40-row validation frame and matching raw validation identity rows.
    def _toy_inputs(self):
        # Use 40 rows so the frozen three-fold splitter scores 30 rows and leaves 10 unscored.
        count = 40
        # Keep toy steps inside the Model B validation window and below the test range.
        steps = np.arange(721, 721 + count, dtype=np.int64)
        # Give every row a unique event sequence starting at 5000.
        event_sequence = np.arange(5000, 5000 + count, dtype=np.int64)
        # Use five repeated raw account names, which must be integer-coded in the saved arrays.
        names = np.array([f"acct_{index % 5}" for index in range(count)])
        # Create binary labels with three positives.
        labels = (np.arange(count) % 7 == 0).astype(np.int64)
        # Build the training frame with one allowed feature and a window label.
        train_frame = pd.DataFrame(
            {
                "event_sequence": event_sequence,
                "step": steps,
                "label": labels,
                "amount": np.linspace(1.0, 40.0, count),
                "window": "validation",
            }
        )
        # Build the raw validation rows in the same order for alignment checks.
        raw_validation = pd.DataFrame(
            {
                "event_sequence": event_sequence,
                "step": steps,
                "nameOrig": names,
                "isATO": labels,
                "window": "validation",
            }
        )
        # Return the toy pieces.
        return count, train_frame, raw_validation

    # Require generation to ignore the test window, never load the frozen joblib, and keep only finite scores.
    def test_score_generation_never_touches_test_or_joblib(self):
        # Import the runner module so module-level loaders can be mocked.
        from src.policy import step_run_ato_policy as runner
        # Build the toy inputs.
        count, train_frame, raw_validation = self._toy_inputs()
        # Create an object that raises if any test-window attribute is accessed.
        class _ExplodingTestWindow:
            # Raise on any attribute access to prove the test window is never touched.
            def __getattr__(self, name):
                # Report the forbidden test-window access.
                raise AssertionError(f"test window touched via {name}")

        # Return OOF scores with NaNs only in the unscored initial block.
        def _toy_oof(_factory, _params, _x_values, y_values):
            # Copy the toy label length.
            scores = np.full(len(y_values), np.nan, dtype=float)
            # Score only the last 30 rows, matching the three folded validation blocks.
            scores[10:] = np.linspace(0.1, 0.9, len(y_values) - 10)
            # Return the toy OOF vector.
            return scores

        # Provide the frozen-like toy selection with the required C=0.1.
        toy_selection = {"features": ["amount"], "logistic": {"params": {"C": 0.1}}}
        # Patch all external readers and prove joblib.load is never called.
        with mock.patch.object(runner, "load_json", return_value=toy_selection), \
            mock.patch.object(runner, "load_model_b", return_value=(train_frame, ["amount"], None)), \
            mock.patch.object(
                runner,
                "split_model_b",
                return_value={"validation": train_frame, "test": _ExplodingTestWindow()},
            ), \
            mock.patch.object(runner, "_load_raw_validation_rows", return_value=raw_validation), \
            mock.patch.object(runner, "out_of_fold_predictions", side_effect=_toy_oof), \
            mock.patch("joblib.load", side_effect=AssertionError("frozen joblib loaded")):
            # Generate the toy OOF arrays.
            arrays = generate_model_b_oof_scores()
        # Require only the 30 finite folded rows to remain.
        self.assertEqual(len(arrays["score"]), 30)
        # Require every kept score to be finite.
        self.assertTrue(np.isfinite(arrays["score"]).all())
        # Require folds 1, 2, and 3 to each contribute 10 rows in order.
        self.assertEqual(
            arrays["fold_id"].tolist(),
            [1] * 10 + [2] * 10 + [3] * 10,
        )
        # Require the kept event sequences to come from the raw validation rows.
        self.assertEqual(arrays["event_sequence"].tolist(), list(range(5010, 5040)))
        # Require the kept steps to be the aligned validation steps.
        self.assertEqual(arrays["step"].tolist(), list(range(731, 761)))
        # Require the kept labels to match the raw labels.
        self.assertEqual(arrays["label"].tolist(), train_frame["label"].to_numpy()[10:].tolist())
        # Require integer account ids with no raw name field.
        self.assertEqual(arrays["account_id"].dtype, np.int64)
        # Require the exact saved array key set.
        self.assertEqual(
            set(arrays),
            {"score", "label", "step", "event_sequence", "account_id", "fold_id"},
        )
        # Save the toy arrays to a temporary npz and verify the keys again.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the temporary artifact path.
            path = Path(temporary) / "oof_scores_model_b_logistic.npz"
            # Save the toy arrays.
            save_oof_scores(path, arrays)
            # Load the saved npz inside a context manager so Windows releases the file.
            with np.load(path) as loaded:
                # Require exactly the six aggregate-safe row arrays and no raw account names.
                self.assertEqual(
                    set(loaded.files),
                    {"score", "label", "step", "event_sequence", "account_id", "fold_id"},
                )

    # Require a test-window step in the scoring frame to raise before any scoring.
    def test_score_generation_rejects_test_steps(self):
        # Import the runner module for patching.
        from src.policy import step_run_ato_policy as runner
        # Build toy inputs.
        _count, train_frame, raw_validation = self._toy_inputs()
        # Put one forbidden test step into the validation window rows.
        train_frame.loc[0, "step"] = 1057
        # Provide a toy selection.
        toy_selection = {"features": ["amount"], "logistic": {"params": {"C": 0.1}}}
        # Patch external readers and require the guard to stop the path.
        with mock.patch.object(runner, "load_json", return_value=toy_selection), \
            mock.patch.object(runner, "load_model_b", return_value=(train_frame, ["amount"], None)), \
            mock.patch.object(runner, "split_model_b", return_value={"validation": train_frame}), \
            mock.patch.object(runner, "_load_raw_validation_rows", return_value=raw_validation):
            # Require the forbidden step to raise.
            with self.assertRaises(ValueError):
                # Attempt score generation with a forbidden step.
                generate_model_b_oof_scores()

    # Require raw event_sequence misalignment to raise rather than silently pairing rows.
    def test_score_generation_rejects_alignment_mismatch(self):
        # Import the runner module for patching.
        from src.policy import step_run_ato_policy as runner
        # Build toy inputs.
        _count, train_frame, raw_validation = self._toy_inputs()
        # Corrupt one raw event sequence while keeping row counts identical.
        raw_validation.loc[0, "event_sequence"] = -1
        # Provide a toy selection.
        toy_selection = {"features": ["amount"], "logistic": {"params": {"C": 0.1}}}
        # Return finite toy scores matching the three folds.
        def _toy_oof(_factory, _params, _x_values, y_values):
            # Allocate NaN scores.
            scores = np.full(len(y_values), np.nan, dtype=float)
            # Fill only the scored tail.
            scores[10:] = 0.5
            # Return the toy scores.
            return scores

        # Patch external readers and require the alignment assertion to raise.
        with mock.patch.object(runner, "load_json", return_value=toy_selection), \
            mock.patch.object(runner, "load_model_b", return_value=(train_frame, ["amount"], None)), \
            mock.patch.object(runner, "split_model_b", return_value={"validation": train_frame}), \
            mock.patch.object(runner, "_load_raw_validation_rows", return_value=raw_validation), \
            mock.patch.object(runner, "out_of_fold_predictions", side_effect=_toy_oof):
            # Require the raw alignment check to raise.
            with self.assertRaises(RuntimeError):
                # Attempt score generation with a corrupted raw event sequence.
                generate_model_b_oof_scores()

    # Require account-name coding to be deterministic integer ids.
    def test_encode_account_ids_is_deterministic_integers(self):
        # Encode a small unsorted list of raw names.
        first = encode_account_ids(["acct_b", "acct_a", "acct_b", "acct_c"])
        # Encode the same names in a different input order.
        second = encode_account_ids(["acct_c", "acct_b", "acct_a", "acct_b"])
        # Require integer dtype.
        self.assertEqual(first.dtype, np.int64)
        # Require the same name to receive the same code.
        self.assertEqual(first[0], first[2])
        # Require sorted-name coding to be stable across input order.
        self.assertEqual(second[1], first[0])
        # Require distinct names to receive distinct ids.
        self.assertEqual(len(set(first.tolist())), 3)


# Cover the regenerated OOF gate and its failure stops.
class OofGateTests(unittest.TestCase):
    # Build a small valid OOF array dictionary for gate tests.
    def _toy_gate_arrays(self):
        # Return six finite validation rows with three positives.
        return {
            "score": np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.4], dtype=float),
            "label": np.array([1, 0, 1, 0, 0, 1], dtype=np.int64),
            "step": np.arange(900, 906, dtype=np.int64),
            "event_sequence": np.arange(100, 106, dtype=np.int64),
            "account_id": np.array([0, 1, 0, 1, 2, 2], dtype=np.int64),
            "fold_id": np.array([1, 1, 2, 2, 3, 3], dtype=np.int64),
        }

    # Require matching toy gate values to pass and record all gate fields.
    def test_gate_passes_on_matching_values(self):
        # Build toy OOF arrays.
        arrays = self._toy_gate_arrays()
        # Import sklearn to compute the expected toy PR-AUC.
        from sklearn.metrics import average_precision_score
        # Compute the toy PR-AUC.
        expected_pr_auc = float(average_precision_score(arrays["label"], arrays["score"]))
        # Run the gate with matching toy expectations.
        gate = compute_oof_gate(
            arrays,
            recorded_pr_auc=expected_pr_auc,
            expected_rows=6,
            expected_positives=3,
            expected_steps=(900, 905),
            expected_tp=2,
            expected_fp=0,
            threshold=0.5,
        )
        # Require the gate to pass.
        self.assertTrue(gate["passed"])
        # Require the recomputed value to be recorded.
        self.assertAlmostEqual(gate["recomputed_pr_auc"], expected_pr_auc, places=12)
        # Require the row count to be recorded.
        self.assertEqual(gate["scored_rows"], 6)
        # Require the threshold TP and FP to be recorded.
        self.assertEqual(gate["threshold_tp"], 2)
        # Require the recorded FP count.
        self.assertEqual(gate["threshold_fp"], 0)

    # Require a PR-AUC difference outside tolerance to stop the run.
    def test_gate_fails_outside_tolerance(self):
        # Build toy OOF arrays.
        arrays = self._toy_gate_arrays()
        # Require a clear failure when the recorded PR-AUC is off by 0.01.
        with self.assertRaises(RuntimeError):
            # Attempt the gate comparison with a mismatched recorded value.
            compute_oof_gate(
                arrays,
                recorded_pr_auc=0.123456,
                expected_rows=6,
                expected_positives=3,
                expected_steps=(900, 905),
                expected_tp=2,
                expected_fp=0,
                threshold=0.5,
            )

    # Require a row-count mismatch to stop the run even if PR-AUC is supplied.
    def test_gate_fails_on_count_mismatch(self):
        # Build toy OOF arrays.
        arrays = self._toy_gate_arrays()
        # Import sklearn to compute the expected toy PR-AUC.
        from sklearn.metrics import average_precision_score
        # Compute the toy PR-AUC.
        expected_pr_auc = float(average_precision_score(arrays["label"], arrays["score"]))
        # Require a row-count mismatch to raise.
        with self.assertRaises(RuntimeError):
            # Attempt the gate with an impossible expected row count.
            compute_oof_gate(
                arrays,
                recorded_pr_auc=expected_pr_auc,
                expected_rows=5,
                expected_positives=3,
                expected_steps=(900, 905),
                expected_tp=2,
                expected_fp=0,
                threshold=0.5,
            )

# Cover the one-shot, aggregate-only, hash, and gitignore guards.
class OutputGuardTests(unittest.TestCase):
    # Require a missing raw output to be allowed.
    def test_missing_output_is_allowed(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "ato-policy-raw.json"
            # Require the guard to return None.
            self.assertIsNone(assert_output_absent(path))

    # Require an existing raw output to refuse a second run.
    def test_existing_output_is_refused(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the raw output path.
            path = Path(temporary) / "ato-policy-raw.json"
            # Create a placeholder output.
            path.write_text("{}", encoding="utf-8")
            # Require the guard to refuse the run.
            with self.assertRaises(RuntimeError):
                # Attempt the one-shot check.
                assert_output_absent(path)

    # Require short lists at any nesting depth to pass the aggregate guard.
    def test_small_lists_pass(self):
        # Build a payload with only short aggregate lists.
        payload = {
            "quantiles": [0.9, 0.95, 0.99],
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

    # Require an unchanged frozen joblib hash to pass.
    def test_unchanged_hash_passes(self):
        # Use a temporary directory for the toy artifact.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the toy artifact path.
            path = Path(temporary) / "final_logistic.joblib"
            # Write fixed bytes.
            path.write_bytes(b"frozen model bytes")
            # Read the before hash.
            before = sha256_file(path)
            # Require the after hash to match.
            self.assertEqual(assert_hash_unchanged(path, before), before)

    # Require a changed frozen joblib hash to stop the run.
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

    # Require the OOF artifact path to be covered by the repository gitignore rule.
    def test_oof_artifact_path_is_gitignored(self):
        # Resolve the repository root from the test file location.
        repo_root = Path(__file__).resolve().parents[1]
        # Read the repository gitignore text.
        ignore_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
        # Require an explicit ignore entry for the artifacts/ato_policy directory.
        self.assertIn("/artifacts/ato_policy/", ignore_text)
        # Require the OOF path to end at the declared gitignored location.
        self.assertEqual(
            OOF_SCORES_PATH.relative_to(repo_root).as_posix(),
            "artifacts/ato_policy/oof_scores_model_b_logistic.npz",
        )
        # Require the raw JSON path to end at the declared committed location.
        self.assertEqual(
            RAW_PATH.relative_to(repo_root).as_posix(),
            "docs/ato-policy-raw.json",
        )


# Cover the JSON-driven markdown renderer.
class MarkdownTests(unittest.TestCase):
    # Require rendered numbers and limits to come from the payload, not typed literals.
    def test_markdown_uses_payload_numbers(self):
        # Render a payload with one toy precision value.
        first = render_markdown(_toy_payload(0.612345))
        # Render a payload with a different toy precision value.
        second = render_markdown(_toy_payload(0.712345))
        # Require the first payload value.
        self.assertIn("0.612345", first)
        # Require the second payload value.
        self.assertIn("0.712345", second)
        # Require the two renders to differ when the payload changes.
        self.assertNotEqual(first, second)
        # Require the recorded OOF gate value to appear as a formatted number.
        self.assertIn("0.341756", first)
        # Require all three policy names to appear.
        for name in ("P0", "P1", "P2"):
            # Check the policy label in the rendered text.
            self.assertIn(name, first)
        # Require the hash value to appear.
        self.assertIn("b" * 64, first)
        # Require the exploratory limit to appear.
        self.assertIn("exploratory", first)
        # Require the fold-3 accounts limit to appear.
        self.assertIn("fold 3 has few ATO accounts so CIs unreliable", first)
        # Require the dev-data-only limit to appear.
        self.assertIn("dev data only", first)
        # Require the simulated-data limit to appear.
        self.assertIn("simulated", first)
        # Require the no-test-claim limit to appear.
        self.assertIn("no test claim", first)
        # Require the descriptive-only marker to appear.
        self.assertIn("Descriptive only", first)
        # Require the fold-1/2 tuning results section marker.
        self.assertIn("Fold 1-2 tuning", first)
        # Require the fold-3 evaluation marker.
        self.assertIn("Fold 3 evaluation", first)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
