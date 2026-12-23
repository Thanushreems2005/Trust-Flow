# Purpose: Define the failing-first contract for the A14 account-clustered bootstrap helpers, runner gates, and output guards.
# Inputs: Tiny in-memory numpy arrays, toy bootstrap payloads, and temporary files only; no real artifact, feature table, or model is read.
# Outputs: Unittest pass/fail results for whole-account resampling, seed determinism, single-class skips, test-step guards, paired draws, one-shot guard, and aggregate-only JSON.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ato_bootstrap -v
# Used by: the A14 implementation in src/audits/ato_bootstrap.py and src/audits/step_run_ato_bootstrap.py.

# Use the repository's unittest style so this file runs under the existing suite command.
import unittest

# Use temporary directories for one-shot, hash, and aggregate-output guard tests.
import tempfile

# Resolve temporary file paths with pathlib.
from pathlib import Path

# Use numpy for deterministic toy arrays and percentile checks.
import numpy as np

# Use scikit-learn average precision for the manual paired-bootstrap reference.
from sklearn.metrics import average_precision_score

# Import the pure bootstrap helpers under test; this import fails first, which is the intended red state.
from src.audits.ato_bootstrap import (
    # Require the frozen bootstrap resample count.
    BOOTSTRAP_RESAMPLES,
    # Require the frozen bootstrap seed.
    BOOTSTRAP_SEED,
    # Require the frozen percentile interval level.
    CI_LEVEL,
    # Require the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Reject any forbidden Model B test-window step.
    assert_no_test_steps,
    # Compute descriptive point metrics including accounts-caught share.
    account_cluster_bootstrap_ci,
    # Compute descriptive point metrics for the original OOF rows.
    compute_point_metrics,
    # Iterate account-clustered resamples with whole-account row groups.
    generate_account_resamples,
    # Run the paired account-clustered bootstrap for the PR-AUC difference.
    paired_account_cluster_bootstrap_ci,
)

# Import the runner helpers under test; this import fails first while the feature is absent.
from src.audits.step_run_ato_bootstrap import (
    # Require the frozen gate tolerance.
    GATE_TOLERANCE,
    # Require the 1000-element aggregate-list limit.
    MAX_LIST_LENGTH,
    # Require the committed raw JSON path.
    RAW_PATH,
    # Reject any oversized aggregate list.
    assert_aggregates_only,
    # Require the frozen joblib hash to stay unchanged.
    assert_hash_unchanged,
    # Refuse to overwrite an existing raw output.
    assert_output_absent,
    # Build the committed payload from computed blocks.
    build_payload,
    # Compare recomputed ablated PR-AUC with the recorded graph-ablation value.
    check_ablated_gate,
    # Validate the OOF artifact arrays against the frozen gate 1 requirements.
    compute_oof_gate,
    # Render markdown only from payload values.
    render_markdown,
    # Hash one frozen model artifact.
    sha256_file,
)


# Build tiny valid OOF arrays and matching gate expectations for gate tests.
def _toy_gate_arrays():
    # Keep steps strictly inside the development window below 1057.
    steps = np.arange(900, 906, dtype=np.int64)
    # Use two positives and four negatives so ranking metrics are defined.
    labels = np.array([1, 1, 0, 0, 0, 0], dtype=np.int64)
    # Put the second positive low so PR-AUC is not a perfect 1.0.
    scores = np.array([0.9, 0.2, 0.8, 0.7, 0.1, 0.05], dtype=np.float64)
    # Assign deterministic account ids aligned with rows.
    accounts = np.array([1, 1, 2, 2, 3, 3], dtype=np.int64)
    # Return the artifact-shaped array mapping.
    return {
        "score": scores,
        "label": labels,
        "step": steps,
        "account_id": accounts,
    }


# Build toy bootstrap blocks for payload and markdown tests.
def _toy_payload():
    # Build one passing full OOF gate block.
    gate_full = {
        "recorded_pr_auc": 0.3417558006479408,
        "recomputed_pr_auc": 0.3417558006479408,
        "abs_diff": 0.0,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "scored_rows": 110016,
        "positives": 458,
        "steps": [803, 1056],
        "threshold": FROZEN_THRESHOLD,
        "threshold_tp": 150,
        "threshold_fp": 150,
    }
    # Build one full descriptive bootstrap block with distinctive numbers.
    full_bootstrap = {
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "valid_resamples": 1998,
        "skipped_single_class": 2,
        "seed": BOOTSTRAP_SEED,
        "ci_level": CI_LEVEL,
        "threshold": FROZEN_THRESHOLD,
        "metrics": {
            "pr_auc": {"point_estimate": 0.612345, "ci_low": 0.512345, "ci_high": 0.712345},
            "roc_auc": {"point_estimate": 0.812345, "ci_low": 0.792345, "ci_high": 0.832345},
            "precision_at_threshold": {"point_estimate": 0.500000, "ci_low": 0.400000, "ci_high": 0.600000},
            "recall_at_threshold": {"point_estimate": 0.327511, "ci_low": 0.227511, "ci_high": 0.427511},
            "accounts_caught_share": {"point_estimate": 0.409836, "ci_low": 0.309836, "ci_high": 0.509836},
        },
    }
    # Build one passing ablated OOF gate block.
    gate_ablated = {
        "recorded_pr_auc": 0.317517,
        "recomputed_pr_auc": 0.317517,
        "abs_diff": 0.0,
        "tolerance": GATE_TOLERANCE,
        "passed": True,
        "rows": 110016,
        "positives": 458,
        "full_features": 35,
        "ablated_features": 29,
        "removed_graph_features": ["recipient_in_degree_24h", "recipient_burst_ratio"],
    }
    # Build one paired graph bootstrap block with a positive point estimate.
    paired_bootstrap = {
        "metric": "pr_auc_difference_full_minus_ablated",
        "point_estimate": 0.024238,
        "ci_low": 0.010000,
        "ci_high": 0.040000,
        "ci_includes_zero": False,
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "valid_resamples": 1998,
        "skipped_single_class": 2,
        "seed": BOOTSTRAP_SEED,
        "ci_level": CI_LEVEL,
        "threshold": FROZEN_THRESHOLD,
    }
    # Build the scored counts block.
    counts = {
        "scored_rows": 110016,
        "positives": 458,
        "scored_accounts": 1981,
        "ato_accounts": 61,
    }
    # Build two distinguishable frozen-hash blocks.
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
    # Assemble the committed payload with the runner helper.
    return build_payload(gate_full, full_bootstrap, gate_ablated, paired_bootstrap, counts, hashes)


# Cover whole-account resampling with replacement.
class AccountResampleTests(unittest.TestCase):
    # Require each chosen account to bring every one of its rows and no partial account.
    def test_whole_account_resampling_keeps_all_rows_per_chosen_account(self):
        # Build an unbalanced toy account layout with repeated accounts.
        accounts = np.array([7, 7, 3, 7, 3, 9], dtype=np.int64)
        # Draw a few deterministic resamples.
        draws = list(generate_account_resamples(accounts, n_resamples=3, seed=BOOTSTRAP_SEED))
        # Require one yielded pair per requested resample.
        self.assertEqual(len(draws), 3)
        # Verify every draw keeps whole accounts with correct multiplicity.
        for chosen_accounts, row_indices in draws:
            # Require one sampled account instance per unique account cluster.
            self.assertEqual(len(chosen_accounts), 3)
            # Require the resampled row count to equal the sum of chosen account sizes.
            expected_rows = int(
                sum(int(np.sum(accounts == account)) for account in chosen_accounts.tolist())
            )
            # Compare the actual row count with the whole-account expected count.
            self.assertEqual(len(row_indices), expected_rows)
            # Require every chosen account to come from the observed clusters.
            self.assertTrue(set(chosen_accounts.tolist()).issubset({3, 7, 9}))
            # Verify each account contributes all of its rows for each draw occurrence.
            for account in (3, 7, 9):
                # Count how many times this account was sampled with replacement.
                draws_of_account = int(np.sum(chosen_accounts == account))
                # Count the original rows belonging to this account.
                original_rows = int(np.sum(accounts == account))
                # Count the resampled rows carrying this account id.
                resampled_rows = int(np.sum(accounts[row_indices] == account))
                # Require the resampled count to match whole-account multiplicity exactly.
                self.assertEqual(resampled_rows, draws_of_account * original_rows)

    # Require the same seed to yield identical resampled accounts and row indices.
    def test_seed_determinism_repeats_identical_draws(self):
        # Build an unbalanced toy account layout.
        accounts = np.array([7, 7, 3, 7, 3, 9], dtype=np.int64)
        # Draw the first deterministic sequence.
        first = list(generate_account_resamples(accounts, n_resamples=5, seed=BOOTSTRAP_SEED))
        # Draw the second sequence with the same seed.
        second = list(generate_account_resamples(accounts, n_resamples=5, seed=BOOTSTRAP_SEED))
        # Draw a sequence with a different seed.
        other = list(generate_account_resamples(accounts, n_resamples=5, seed=BOOTSTRAP_SEED + 1))
        # Require every chosen account vector to match for the same seed.
        for (left_accounts, left_rows), (right_accounts, right_rows) in zip(first, second):
            # Require identical sampled accounts.
            self.assertTrue(np.array_equal(left_accounts, right_accounts))
            # Require identical row indices.
            self.assertTrue(np.array_equal(left_rows, right_rows))
        # Require at least one difference when the seed changes.
        self.assertTrue(
            any(
                not np.array_equal(left_rows, right_rows)
                for (_, left_rows), (_, right_rows) in zip(first, other)
            )
        )


# Cover descriptive point metrics and single-class bootstrap skips.
class DescriptiveBootstrapTests(unittest.TestCase):
    # Require point metrics to include counts and accounts-caught share.
    def test_point_metrics_report_required_descriptive_values(self):
        # Build a tiny two-class layout where account 1 is an ATO account and caught.
        accounts = np.array([1, 1, 2, 2, 3], dtype=np.int64)
        # Give account 1 one positive row and one negative row.
        labels = np.array([1, 0, 0, 0, 0], dtype=np.int64)
        # Score the positive row above the threshold and every negative row below it.
        scores = np.array([0.99, 0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        # Compute point metrics at the frozen threshold.
        metrics = compute_point_metrics(labels, scores, accounts, threshold=FROZEN_THRESHOLD)
        # Require three scored accounts and one ATO account.
        self.assertEqual(metrics["scored_accounts"], 3)
        # Require one ATO account.
        self.assertEqual(metrics["ato_accounts"], 1)
        # Require one positive row.
        self.assertEqual(metrics["positives"], 1)
        # Require the single ATO account to be caught.
        self.assertEqual(metrics["accounts_caught_share"], 1.0)
        # Require perfect precision at the threshold for this toy case.
        self.assertEqual(metrics["precision_at_threshold"], 1.0)
        # Require perfect recall at the threshold for this toy case.
        self.assertEqual(metrics["recall_at_threshold"], 1.0)
        # Require finite ranking metrics.
        self.assertTrue(np.isfinite(metrics["pr_auc"]))
        # Require finite ROC-AUC.
        self.assertTrue(np.isfinite(metrics["roc_auc"]))

    # Require single-class resamples to be skipped and counted as invalid.
    def test_single_class_resamples_are_skipped_and_counted(self):
        # Build five accounts with two rows each.
        accounts = np.repeat(np.arange(5, dtype=np.int64), 2)
        # Make account 0 fully positive and every other account fully negative.
        labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        # Give positive rows high scores so PR-AUC is well defined when both classes appear.
        scores = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.05, 0.15, 0.25, 0.35], dtype=np.float64)
        # Run a modest bootstrap so some draws omit the only positive account.
        result = account_cluster_bootstrap_ci(
            labels,
            scores,
            accounts,
            n_resamples=50,
            seed=BOOTSTRAP_SEED,
            threshold=FROZEN_THRESHOLD,
        )
        # Require some resamples to be skipped as single-class.
        self.assertGreater(result["skipped_single_class"], 0)
        # Require some resamples to remain valid.
        self.assertGreater(result["valid_resamples"], 0)
        # Require valid plus skipped resamples to equal the requested count.
        self.assertEqual(
            result["valid_resamples"] + result["skipped_single_class"],
            result["n_resamples"],
        )
        # Require every descriptive metric to have an ordered percentile interval.
        for metric_name in (
            "pr_auc",
            "roc_auc",
            "precision_at_threshold",
            "recall_at_threshold",
            "accounts_caught_share",
        ):
            # Read the metric block.
            block = result["metrics"][metric_name]
            # Require finite point estimate, lower, and upper endpoints.
            self.assertTrue(np.isfinite(block["point_estimate"]))
            # Require finite lower endpoint.
            self.assertTrue(np.isfinite(block["ci_low"]))
            # Require finite upper endpoint.
            self.assertTrue(np.isfinite(block["ci_high"]))
            # Require the percentile interval to be ordered.
            self.assertLessEqual(block["ci_low"], block["ci_high"])


# Cover the paired account bootstrap and identical-account draws.
class PairedBootstrapTests(unittest.TestCase):
    # Require paired differences to reuse exactly the same account resamples.
    def test_paired_resamples_use_identical_accounts(self):
        # Seed a private generator for deterministic toy scores.
        rng = np.random.default_rng(7)
        # Build five accounts with four rows each.
        accounts = np.repeat(np.arange(5, dtype=np.int64), 4)
        # Give account 0 and one row of account 1 positive labels.
        labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        # Draw deterministic full and ablated score vectors with a real difference.
        full_scores = rng.random(len(labels)) + 0.2 * labels
        # Shift the ablated scores downward while keeping them finite in [0, 1].
        ablated_scores = 0.8 * rng.random(len(labels)) + 0.1 * labels
        # Run the paired account bootstrap.
        result = paired_account_cluster_bootstrap_ci(
            labels,
            full_scores,
            ablated_scores,
            accounts,
            n_resamples=30,
            seed=BOOTSTRAP_SEED,
        )
        # Compute the observed point estimate directly.
        point_estimate = float(
            average_precision_score(labels, full_scores)
            - average_precision_score(labels, ablated_scores)
        )
        # Rebuild the paired differences manually from the same account generator.
        manual_differences = []
        # Track the manual skipped count to check identical resample handling.
        manual_skipped = 0
        # Walk the shared account resamples in order.
        for _chosen_accounts, row_indices in generate_account_resamples(
            accounts,
            n_resamples=30,
            seed=BOOTSTRAP_SEED,
        ):
            # Read the labels on the shared resampled rows.
            resampled_labels = labels[row_indices]
            # Skip single-class resamples exactly as the helper does.
            if resampled_labels.min() == resampled_labels.max():
                # Count the skipped draw.
                manual_skipped += 1
                # Continue to the next shared draw.
                continue
            # Score both models on the identical resampled row indices.
            manual_differences.append(
                float(
                    average_precision_score(resampled_labels, full_scores[row_indices])
                    - average_precision_score(resampled_labels, ablated_scores[row_indices])
                )
            )
        # Compute the expected percentile interval from the manual differences.
        expected_low, expected_high = np.percentile(manual_differences, [2.5, 97.5])
        # Require the paired point estimate to match.
        self.assertAlmostEqual(result["point_estimate"], point_estimate, places=12)
        # Require the paired lower endpoint to match the identical-account manual draw.
        self.assertAlmostEqual(result["ci_low"], float(expected_low), places=12)
        # Require the paired upper endpoint to match the identical-account manual draw.
        self.assertAlmostEqual(result["ci_high"], float(expected_high), places=12)
        # Require the valid resample count to match.
        self.assertEqual(result["valid_resamples"], len(manual_differences))
        # Require the skipped resample count to match.
        self.assertEqual(result["skipped_single_class"], manual_skipped)
        # Require the includes-zero flag to equal the interval test.
        self.assertEqual(
            result["ci_includes_zero"],
            bool(result["ci_low"] <= 0.0 <= result["ci_high"]),
        )
        # Require no pass/fail rule field in the descriptive paired result.
        self.assertNotIn("rule", result)
        # Require no pass/fail rule field in the descriptive paired result.
        self.assertNotIn("pass_fail", result)


# Cover the frozen Model B test-step guard.
class TestStepGuardTests(unittest.TestCase):
    # Require development steps below 1057 and at the boundary to pass.
    def test_dev_steps_are_allowed(self):
        # Check the first and last recorded development steps.
        self.assertIsNone(assert_no_test_steps(np.array([803, 1056], dtype=np.int64)))

    # Require both forbidden test-window boundaries to raise.
    def test_forbidden_test_steps_raise(self):
        # Check the first forbidden test step and the last forbidden test step.
        for step in (1057, 1560):
            # Require a clear failure for every forbidden boundary.
            with self.assertRaises(ValueError):
                # Attempt the test-step guard on one forbidden step.
                assert_no_test_steps(np.array([900, step], dtype=np.int64))


# Cover the OOF gate, ablated gate, one-shot guard, hash guard, and aggregate-only JSON.
class RunnerGuardTests(unittest.TestCase):
    # Require the full OOF gate to pass for matching toy arrays.
    def test_oof_gate_passes_for_expected_values(self):
        # Build toy OOF arrays.
        arrays = _toy_gate_arrays()
        # Compute the toy PR-AUC expected by the gate.
        expected_pr = float(average_precision_score(arrays["label"], arrays["score"]))
        # Validate the arrays against the toy expectations.
        gate = compute_oof_gate(
            arrays,
            recorded_pr_auc=expected_pr,
            expected_rows=6,
            expected_positives=2,
            expected_steps=(900, 905),
            expected_tp=1,
            expected_fp=1,
            threshold=0.8,
        )
        # Require the gate to report a pass.
        self.assertTrue(gate["passed"])
        # Require zero absolute difference for identical toy values.
        self.assertEqual(gate["abs_diff"], 0.0)
        # Require the row count to be recorded.
        self.assertEqual(gate["scored_rows"], 6)
        # Require the positive count to be recorded.
        self.assertEqual(gate["positives"], 2)

    # Require the OOF gate to reject any forbidden test-window step.
    def test_oof_gate_rejects_test_steps(self):
        # Build toy OOF arrays.
        arrays = _toy_gate_arrays()
        # Put one row inside the forbidden Model B test window.
        arrays["step"] = arrays["step"].copy()
        # Inject the first forbidden test step.
        arrays["step"][0] = 1057
        # Compute the toy PR-AUC for the non-step gate argument.
        expected_pr = float(average_precision_score(arrays["label"], arrays["score"]))
        # Require the test-step guard to stop the gate.
        with self.assertRaises(ValueError):
            # Attempt the gate with one forbidden step present.
            compute_oof_gate(
                arrays,
                recorded_pr_auc=expected_pr,
                expected_rows=6,
                expected_positives=2,
                expected_steps=(803, 1056),
                expected_tp=1,
                expected_fp=1,
                threshold=0.8,
            )

    # Require the ablated gate to pass within tolerance and fail outside it.
    def test_ablated_gate_enforces_tolerance(self):
        # Compare a value within tolerance.
        passing = check_ablated_gate(0.317517, 0.317900)
        # Require the within-tolerance comparison to pass.
        self.assertTrue(passing["passed"])
        # Require a value outside tolerance to raise.
        with self.assertRaises(RuntimeError):
            # Attempt an out-of-tolerance comparison.
            check_ablated_gate(0.317517, 0.320000)

    # Require the one-shot guard to allow a missing path and refuse an existing output.
    def test_one_shot_guard_refuses_existing_raw_json(self):
        # Use a temporary directory for the raw output path.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the temporary raw JSON path.
            path = Path(temporary) / "ato-bootstrap-raw.json"
            # Require a missing path to be allowed.
            self.assertIsNone(assert_output_absent(path))
            # Create a placeholder output.
            path.write_text("{}", encoding="utf-8")
            # Require an existing output to refuse the run.
            with self.assertRaises(RuntimeError):
                # Attempt the one-shot guard on the existing file.
                assert_output_absent(path)

    # Require the frozen hash guard to pass when unchanged and fail when bytes change.
    def test_hash_guard_detects_changed_artifact(self):
        # Use a temporary directory for a toy frozen artifact.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the toy artifact path.
            path = Path(temporary) / "final_logistic.joblib"
            # Write fixed bytes.
            path.write_bytes(b"frozen model bytes")
            # Read the original hash.
            before = sha256_file(path)
            # Require the unchanged check to return the same hash.
            self.assertEqual(assert_hash_unchanged(path, before), before)
            # Change the artifact bytes.
            path.write_bytes(b"changed model bytes")
            # Require the changed artifact to stop the run.
            with self.assertRaises(RuntimeError):
                # Attempt the unchanged-hash check after modifying the bytes.
                assert_hash_unchanged(path, before)

    # Require aggregate-list guards to allow short lists and reject oversized lists.
    def test_aggregate_json_contains_no_row_level_lists(self):
        # Build a valid toy payload.
        payload = _toy_payload()
        # Require the valid payload to contain no list longer than the limit.
        self.assertIsNone(assert_aggregates_only(payload))
        # Require a list over the limit at top level to be rejected.
        with self.assertRaises(ValueError):
            # Attempt the guard with one oversized top-level list.
            assert_aggregates_only({"too_long": [0] * (MAX_LIST_LENGTH + 1)})
        # Require a nested list over the limit to be rejected.
        with self.assertRaises(ValueError):
            # Attempt the guard with one oversized nested list.
            assert_aggregates_only({"outer": {"too_long": [0] * (MAX_LIST_LENGTH + 1)}})
        # Require the committed raw path to point at the declared docs location.
        self.assertEqual(RAW_PATH.name, "ato-bootstrap-raw.json")
        # Require the committed raw path to live under docs.
        self.assertEqual(RAW_PATH.parent.name, "docs")


# Cover JSON-driven markdown rendering and required interpretation limits.
class MarkdownTests(unittest.TestCase):
    # Require rendered numbers, paired result, hashes, and limits to come from the payload.
    def test_markdown_uses_payload_numbers_and_required_limits(self):
        # Render a valid toy payload.
        markdown = render_markdown(_toy_payload())
        # Require the full descriptive point value to appear.
        self.assertIn("0.612345", markdown)
        # Require the full descriptive lower endpoint to appear.
        self.assertIn("0.512345", markdown)
        # Require the full descriptive upper endpoint to appear.
        self.assertIn("0.712345", markdown)
        # Require the paired point estimate to appear.
        self.assertIn("0.024238", markdown)
        # Require the recorded full OOF gate value to appear.
        self.assertIn("0.341756", markdown)
        # Require the recorded ablated OOF gate value to appear.
        self.assertIn("0.317517", markdown)
        # Require both frozen hash values to appear.
        self.assertIn("a" * 64, markdown)
        # Require the second frozen hash value to appear.
        self.assertIn("b" * 64, markdown)
        # Require every interpretation limit phrase to appear.
        for phrase in (
            "simulated data",
            "dev OOF only",
            "only 61 ATO accounts so CIs are wide",
            "descriptive",
            "one seed",
            "no test claim",
        ):
            # Check that the required limit phrase is rendered.
            self.assertIn(phrase, markdown)


# Run the tests when the file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
