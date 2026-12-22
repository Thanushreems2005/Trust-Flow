# Purpose: Specify A7b toy contracts for the descriptive null-scorer fields, null output/clean-tree allowlists, one-shot null runner, hash before/after guard, and guarded --null CLI path.
# Inputs: Deterministic in-memory toy arrays plus TemporaryDirectory ToyProvider fixtures and mocked git subprocess results only; no real data, models, artifacts, or frozen v1/v2 files are opened or modified.
# Outputs: Unittest pass/fail outcomes for A7b red/green verification of the null runner and its descriptive result fields.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_null_run -v
# Used by: A7b red/green verification and later full-suite sign-off; this test never pushes, stages README.md, or runs on real data.

# Use json to decode the written null raw aggregate.
import json  # Standard-library JSON decoder.
# Use tempfile to keep every toy artifact under a disposable directory.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository test style.
import unittest  # Standard-library test framework.
# Use Path for temporary repository roots and output paths.
from pathlib import Path  # Standard-library path wrapper.
# Use mock to intercept git, providers, and scoring calls without real files.
from unittest import mock  # Standard-library patching helper.
# Use numpy for deterministic toy arrays, expected quantiles, and percentile ranks.
import numpy as np  # Standard repository numeric dependency.
# Import the runner module under test for null-run and CLI contracts.
import src.audits.trust_audit_runner as runner_module  # Runner module under test.
# Import the guard under test for the A7b output allowlist checks.
from src.audits.trust_audit_guards import assert_output_allowed  # Output path allowlist helper.
# Import the null-scorer module under test for descriptive fields and toy scoring.
from src.audits import trust_audit_nullscorer as nullscorer_module  # Null-scorer module under test.
# Reuse the existing toy provider and aggregate-only checker from the runner tests.
from tests.test_trust_audit_runner import ToyProvider, _assert_aggregate_only  # Existing toy fixtures.
# Import the frozen expanding-fold helper to compute expected toy scored-row coverage.
from src.models.model_utils import time_ordered_folds  # Frozen fold protocol.

# Build deterministic toy features and labels with both classes in scored folds.
def _toy_data():  # Return a 96-row toy feature matrix and binary label vector.
    # Create a fixed toy feature generator so every test sees identical features.
    rng = np.random.default_rng(17)  # Deterministic toy feature generator.
    # Build four continuous toy features for 96 rows.
    X = rng.normal(size=(96, 4)).astype(np.float32)  # Toy feature matrix.
    # Mark every sixth row positive so scored folds contain both classes.
    y = np.array([1 if index % 6 == 0 else 0 for index in range(96)], dtype=int)  # Toy binary labels.
    # Return the toy matrix and labels.
    return X, y  # Toy test fixture.


# Hold A7b descriptive-field tests for the null-scorer result.
class NullDescriptiveFieldsTests(unittest.TestCase):  # Descriptive field contract tests.
    # Verify the extended PR-AUC and ROC-AUC descriptive fields without changing the rule.
    def test_descriptive_fields_and_no_rule_change(self):  # Descriptive extension test.
        # Build the deterministic toy fixture.
        X, y = _toy_data()  # Toy input arrays.
        # Run the frozen default 200-draw null distribution.
        result = nullscorer_module.null_oof_distribution(X, y)  # Full default toy null run.
        # Read the 200 PR-AUC draws as a float array for independent summaries.
        pr_array = np.asarray(result["pr_aucs"], dtype=float)  # PR-AUC draw array.
        # Read the 200 ROC-AUC draws as a float array for independent summaries.
        roc_array = np.asarray(result["roc_aucs"], dtype=float)  # ROC-AUC draw array.
        # Require 200 draws for both metrics.
        self.assertEqual(len(pr_array), 200)  # PR-AUC draw count.
        # Require the ROC-AUC draw count too.
        self.assertEqual(len(roc_array), 200)  # ROC-AUC draw count.
        # Require q75 to match the 75th percentile of the PR-AUC draws.
        self.assertEqual(result["q75"], float(np.quantile(pr_array, 0.75)))  # q75 summary.
        # Require the frozen median M value in the result from the module constant.
        self.assertEqual(result["median_M"], nullscorer_module.PRE_REGISTERED_MEDIAN)  # M value recorded.
        # Require the frozen M value itself.
        self.assertEqual(result["median_M"], 0.008149906780039682)  # Frozen M literal.
        # Require the M percentile rank to be the inclusive empirical CDF fraction.
        self.assertEqual(result["median_M_percentile"], float(np.mean(pr_array <= nullscorer_module.PRE_REGISTERED_MEDIAN)))  # M percentile.
        # Require the 10 frozen v2 shuffled-label logistic PR-AUCs in order.
        expected_v2 = [float(value) for value in nullscorer_module.V2_SHUFFLED_LOGISTIC_PR_AUCS]  # Frozen v2 values.
        # Require exactly ten recorded v2 shuffled-label logistic PR-AUC values.
        self.assertEqual(len(expected_v2), 10)  # Ten v2 seeds.
        # Require the median of those ten values to equal the frozen M.
        self.assertEqual(float(np.median(expected_v2)), nullscorer_module.PRE_REGISTERED_MEDIAN)  # Median matches M.
        # Require the result to expose the ten v2 values used for ranking.
        self.assertEqual(result["v2_shuffled_logistic_pr_aucs"], expected_v2)  # Recorded v2 values.
        # Require one percentile rank per v2 shuffled-label logistic PR-AUC.
        expected_v2_ranks = [float(np.mean(pr_array <= value)) for value in expected_v2]  # Expected v2 percentile ranks.
        # Compare the recorded percentile ranks exactly.
        self.assertEqual(result["v2_shuffled_logistic_percentiles"], expected_v2_ranks)  # V2 percentile ranks.
        # Require the frozen v2 seed-2026 logistic ROC-AUC reference.
        self.assertEqual(nullscorer_module.V2_LOGISTIC_ROC_AUC, 0.6146656501698647)  # Frozen ROC reference.
        # Require the ROC reference value to be recorded in the result.
        self.assertEqual(result["roc_reference"], 0.6146656501698647)  # Result ROC reference.
        # Require the ROC q05/q50/q95 to match the ROC-AUC draw percentiles.
        for key, percentile in (("roc_q05", 0.05), ("roc_q50", 0.50), ("roc_q95", 0.95)):  # ROC quantile fields.
            # Compare each ROC quantile against the independent percentile.
            self.assertEqual(result[key], float(np.quantile(roc_array, percentile)), msg=key)  # ROC quantile match.
        # Require the ROC reference percentile rank to use the inclusive empirical CDF fraction.
        self.assertEqual(result["roc_reference_percentile"], float(np.mean(roc_array <= nullscorer_module.V2_LOGISTIC_ROC_AUC)))  # ROC percentile.
        # Require the existing PR-AUC quantiles to remain unchanged.
        for key, percentile in (("q05", 0.05), ("q50", 0.50), ("q95", 0.95)):  # Original PR-AUC quantiles.
            # Compare each original quantile against the independent percentile.
            self.assertEqual(result[key], float(np.quantile(pr_array, percentile)), msg=key)  # PR-AUC quantile match.
        # Require the pre-registered rule outcome to be unchanged by the descriptive fields.
        self.assertEqual(result["rule_outcome"], nullscorer_module.interpret_null(result["q95"]))  # Rule outcome unchanged.
        # Require both pre-registered rule text constants in the result for report generation.
        self.assertEqual(result["rule_reproduces_text"], nullscorer_module.NULL_RULE_REPRODUCES)  # M <= q95 text.
        # Require the above-null rule text constant too.
        self.assertEqual(result["rule_above_text"], nullscorer_module.NULL_RULE_ABOVE)  # M > q95 text.


# Hold A7b allowlist tests for output paths and clean-tree statuses.
class NullAllowlistTests(unittest.TestCase):  # Output and clean-tree allowlist tests.
    # Verify both new null docs paths are permitted while v1/v2 remain permitted.
    def test_null_output_paths_are_allowed(self):  # Null output allowlist test.
        # List all six permitted output paths across v1, v2, and A7b.
        allowed = [  # Permitted output paths.
            "docs/trust-audit-results.md",  # v1 human-readable results.
            "docs/trust-audit-raw.json",  # v1 raw aggregate.
            "docs/trust-audit-v2.md",  # v2 human-readable results.
            "docs/trust-audit-v2-raw.json",  # v2 raw aggregate.
            "docs/trust-audit-null.md",  # A7b human-readable null report.
            "docs/trust-audit-null-raw.json",  # A7b raw null aggregate.
        ]  # Finish allowed path list.
        # Require every permitted path to pass the output guard.
        for path in allowed:  # Walk each allowed path.
            # Label each failing path clearly.
            with self.subTest(path=path):  # Separate subtest.
                # Require no exception for the permitted path.
                self.assertIsNone(assert_output_allowed(path))  # Allowed path passes.
        # Require slashes and case normalization for both new paths.
        for path in ("DOCS\\TRUST-AUDIT-NULL.MD", "DOCS\\TRUST-AUDIT-NULL-RAW.JSON"):  # Normalized null variants.
            # Label each variant clearly.
            with self.subTest(path=path):  # Separate subtest.
                # Require normalization to accept the null path.
                self.assertIsNone(assert_output_allowed(path))  # Normalized null path passes.
        # Require unrelated docs paths to remain rejected.
        with self.assertRaises(ValueError):  # Denied path must raise.
            # Attempt one other docs path.
            assert_output_allowed("docs/trust-audit-null-other.md")  # Other null-like path denied.

    # Verify clean-tree guard allows both new null paths in untracked or modified states.
    def test_clean_tree_allows_null_paths_and_keeps_v1_v2(self):  # Clean-tree allowlist test.
        # Use a temporary toy root so no repository path is touched.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Walk every allowed porcelain line across old and new outputs.
            lines = (  # Permitted status lines.
                " M README.md\n",  # Pre-existing README modification.
                "?? docs/trust-audit-raw.json\n",  # Untracked v1 raw JSON.
                " M docs/trust-audit-raw.json\n",  # Modified v1 raw JSON.
                "?? docs/trust-audit-v2-raw.json\n",  # Untracked v2 raw JSON.
                " M docs/trust-audit-v2-raw.json\n",  # Modified v2 raw JSON.
                "?? docs/trust-audit-null-raw.json\n",  # Untracked null raw JSON.
                " M docs/trust-audit-null-raw.json\n",  # Modified null raw JSON.
                "?? docs/trust-audit-null.md\n",  # Untracked null markdown.
                " M docs/trust-audit-null.md\n",  # Modified null markdown.
            )  # Finish permitted status lines.
            # Check each allowed line independently.
            for line in lines:  # Walk each allowed status line.
                # Label each failing line clearly.
                with self.subTest(line=line):  # Separate subtest.
                    # Patch git status to return only this allowed porcelain line.
                    with mock.patch.object(runner_module.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=line, stderr="")):  # Mocked git status.
                        # Require the guard to accept the allowed line.
                        runner_module._assert_clean_tree_except_readme(Path(tmp))  # Allowed status line.
            # Require a combined status with both null paths and README to pass.
            combined = " M README.md\n?? docs/trust-audit-null-raw.json\n M docs/trust-audit-null.md\n"  # Combined permitted status.
            # Patch git status to return the combined permitted lines.
            with mock.patch.object(runner_module.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=combined, stderr="")):  # Mocked combined status.
                # Require no exception for the combined permitted status.
                runner_module._assert_clean_tree_except_readme(Path(tmp))  # Combined status passes.
            # Require a null-like unknown docs path to still be refused.
            with mock.patch.object(runner_module.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="?? docs/trust-audit-null-other.md\n", stderr="")):  # Mocked other docs path.
                # Require RuntimeError for the non-whitelisted docs path.
                with self.assertRaises(RuntimeError):  # Other docs refused.
                    # Call the guard directly without any run work.
                    runner_module._assert_clean_tree_except_readme(Path(tmp))  # Refused other docs path.


# Hold A7b tests for the one-shot null runner and guarded CLI path.
class NullRunnerTests(unittest.TestCase):  # Null runner contract tests.
    # Verify _check_null scores the same Model B loader input with one 200-seed call and no builder.
    def test_check_null_uses_same_model_b_input_and_default_seeds(self):  # Same-loader test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Patch the runner's scorer with a wrapper around the real helper.
            with mock.patch.object(runner_module, "null_oof_distribution", wraps=nullscorer_module.null_oof_distribution) as scorer:  # Spy scoring call.
                # Run the null check directly on the toy provider.
                result = runner_module._check_null(provider)  # Toy null check.
            # Require exactly one call to the null scorer for all default seeds.
            self.assertEqual(scorer.call_count, 1)  # One scorer call.
            # Read the positional feature and label arguments passed to the scorer.
            args, kwargs = scorer.call_args  # Captured scorer call.
            # Require the scorer to receive the same feature matrix as provider.model_b_train.
            np.testing.assert_array_equal(np.asarray(args[0]), np.asarray(provider.X_model_b))  # Same Model B X input.
            # Require the scorer to receive the same labels as provider.model_b_train.
            np.testing.assert_array_equal(np.asarray(args[1]), np.asarray(provider.y_model_b))  # Same Model B y input.
            # Require the scorer to use its frozen default 2026-2225 seed sequence.
            self.assertNotIn("seeds", kwargs)  # Default seeds used.
            # Require exactly the frozen 200 seeds in the returned result.
            self.assertEqual(result["seeds"], list(range(2026, 2226)))  # Frozen seed sequence.
            # Compute the expected scored-row indices from the frozen folds.
            folds = time_ordered_folds(len(provider.y_model_b))  # Frozen toy folds.
            # Concatenate and sort validation indices to match mask row order.
            scored_indices = np.sort(np.concatenate([valid_index for _train_index, valid_index in folds]))  # Scored rows.
            # Require the reported row count to equal the frozen fold validation count.
            self.assertEqual(result["rows"], int(scored_indices.size))  # Scored row count.
            # Require the reported positives to equal labels on scored rows only.
            self.assertEqual(result["positives"], int(np.asarray(provider.y_model_b)[scored_indices].sum()))  # Scored positives.
            # Require no estimator builder call during null scoring.
            self.assertEqual(provider.builder_calls, [])  # No estimator build.

    # Verify _check_null refuses count mismatch and test windows before scoring.
    def test_check_null_guards_mismatch_and_test_windows(self):  # Null input guards.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build a toy provider with a corrupted recorded Model B row count.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Increase the recorded row count by one to simulate a loader mismatch.
            provider.counts["model_b_train"]["rows"] += 1  # Deliberate count mismatch.
            # Forbid any scorer call on count mismatch.
            with mock.patch.object(runner_module, "null_oof_distribution", side_effect=AssertionError("scorer called")):  # Scoring must not run.
                # Run the null check with the corrupted recorded count.
                result = runner_module._check_null(provider)  # Mismatch result.
            # Require an INCONCLUSIVE result with a row count reason.
            self.assertEqual(result["status"], "INCONCLUSIVE")  # Mismatch cannot score.
            # Require the reason to cite the row count mismatch.
            self.assertIn("row count mismatch", result["reason"])  # Explicit count reason.
            # Build a clean toy provider for the test-window guard.
            clean_provider = ToyProvider(tmp)  # Separate clean toy provider.
            # Inject one forbidden test-window label into the Model B windows.
            clean_provider.model_b_windows = ["train"] * (len(clean_provider.model_b_windows) - 1) + ["test"]  # Forbidden test window.
            # Forbid any scorer call when a test window label is present.
            with mock.patch.object(runner_module, "null_oof_distribution", side_effect=AssertionError("scorer called")):  # Scoring must not run.
                # Require the test-window guard to raise before scoring.
                with self.assertRaises(ValueError):  # Test rows must be refused.
                    # Run the null check on the test-window toy provider.
                    runner_module._check_null(clean_provider)  # Forbidden test-window call.
            # Require no builder call in either guard path.
            self.assertEqual(provider.builder_calls + clean_provider.builder_calls, [])  # No estimator build.

    # Verify _run_null_once writes aggregate-only raw JSON with before/after hashes and PASS guard.
    def test_run_null_once_writes_raw_and_hash_guard_passes(self):  # Raw output and hash guard test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Patch the scorer with a wrapper to count the one-shot call.
            with mock.patch.object(runner_module, "null_oof_distribution", wraps=nullscorer_module.null_oof_distribution) as scorer:  # Spy one-shot call.
                # Run one null aggregate through the runner.
                raw = runner_module._run_null_once(provider, tmp, raw_rel_path="docs/trust-audit-null-raw.json")  # One-shot toy null run.
            # Require exactly one scorer call in the one-shot run.
            self.assertEqual(scorer.call_count, 1)  # One call only.
            # Build the permitted null raw path under the temporary root.
            raw_path = Path(tmp) / "docs/trust-audit-null-raw.json"  # Null raw output path.
            # Require the null raw file to exist.
            self.assertTrue(raw_path.exists())  # Null raw written.
            # Decode the written null raw JSON.
            written = json.loads(raw_path.read_text(encoding="utf-8"))  # Written null raw object.
            # Require the returned object to match the written JSON.
            self.assertEqual(written, raw)  # Returned and written agree.
            # Require all aggregate sections to be present.
            for key in ("hash_before", "null", "hash_after", "hash_guard"):  # Required raw sections.
                # Assert each section exists.
                self.assertIn(key, written)  # Required raw section.
            # Require before and after hashes to be equal for the unchanged toy target.
            self.assertEqual(written["hash_before"], written["hash_after"])  # Stable toy hash.
            # Require the toy artifact hash label to be recorded.
            self.assertIn("toy_artifact", written["hash_before"])  # Hash target recorded.
            # Require the hash guard to pass.
            self.assertEqual(written["hash_guard"]["status"], "PASS")  # Stable hash PASS.
            # Require the raw output to contain no arrays and no lists longer than 1000.
            _assert_aggregate_only(self, written)  # Aggregate-only shape check.
            # Require 200 PR-AUC draws in the raw aggregate.
            self.assertEqual(len(written["null"]["pr_aucs"]), 200)  # PR-AUC draws recorded.
            # Require 200 ROC-AUC draws in the raw aggregate.
            self.assertEqual(len(written["null"]["roc_aucs"]), 200)  # ROC-AUC draws recorded.
            # Require extended descriptive fields in the raw null result.
            for key in ("q75", "median_M", "median_M_percentile", "v2_shuffled_logistic_pr_aucs", "v2_shuffled_logistic_percentiles", "roc_q05", "roc_q50", "roc_q95", "roc_reference", "roc_reference_percentile"):  # Extended fields.
                # Assert each descriptive field exists.
                self.assertIn(key, written["null"])  # Extended descriptive field.
            # Require no estimator builder call during the null run.
            self.assertEqual(provider.builder_calls, [])  # No model fit or build.
            # Require the v1 raw path to remain absent.
            self.assertFalse((Path(tmp) / "docs/trust-audit-raw.json").exists())  # v1 raw untouched.
            # Require the v2 raw path to remain absent.
            self.assertFalse((Path(tmp) / "docs/trust-audit-v2-raw.json").exists())  # v2 raw untouched.

    # Verify _run_null_once records hash_guard FAIL when a hashed file changes during scoring.
    def test_run_null_once_records_hash_guard_fail_on_change(self):  # Hash change guard test.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Save the original Model B loader so the wrapper can delegate.
            original_loader = provider.model_b_train  # Original toy Model B loader.
            # Track whether the simulated hash change has fired once.
            changed = {"done": False}  # One-shot mutation marker.
            # Wrap the Model B loader to mutate the toy hash target on first load.
            def mutating_loader():  # Mutate the hash target during the null run.
                # Mutate only once between before and after hashing.
                if not changed["done"]:  # First-call branch.
                    # Open the toy hash target in append mode under the temporary root.
                    with open(Path(tmp) / "toy/hash_target.bin", "ab") as handle:  # Simulated frozen-file change.
                        # Append bytes so the after hash differs from the before hash.
                        handle.write(b"-null-run-change")  # One-shot change bytes.
                    # Mark the mutation as completed.
                    changed["done"] = True  # Prevent further changes.
                # Return the original toy Model B tuple.
                return original_loader()  # Unchanged loader result.
            # Install the mutating loader on the provider.
            provider.model_b_train = mutating_loader  # Inject simulated hash change.
            # Run the one-shot null aggregate with the mutating loader.
            raw = runner_module._run_null_once(provider, tmp, raw_rel_path="docs/trust-audit-null-raw.json")  # Changed-hash null run.
            # Require the before and after hashes to differ.
            self.assertNotEqual(raw["hash_before"], raw["hash_after"])  # Hashes changed.
            # Require the hash guard to report FAIL.
            self.assertEqual(raw["hash_guard"]["status"], "FAIL")  # Changed hash fails guard.

    # Verify --null requires confirmation, saves HEAD to the null raw path, and avoids v1/v2 writes.
    def test_cli_null_guarded_run_records_head_in_null_raw(self):  # Null CLI test.
        # Require --null without --confirm-single-run to raise.
        with self.assertRaises(ValueError):  # Missing confirmation must raise.
            # Call the CLI with --null but no confirmation flag.
            runner_module.main(["--null"])  # Missing --confirm-single-run.
        # Require --null combined with --run to be rejected as ambiguous.
        with self.assertRaises(ValueError):  # Conflicting modes must raise.
            # Call the CLI with both null and run flags.
            runner_module.main(["--null", "--confirm-single-run", "--run"])  # Conflicting mode.
        # Create a disposable temporary repository root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Prepare fake git subprocess results for status and HEAD.
            def fake_git(cmd, *args, **kwargs):  # Fake git subprocess boundary.
                # Report README-only porcelain status.
                if cmd == ["git", "status", "--porcelain"]:  # Status command branch.
                    # Return allowed README-only dirty status.
                    return mock.Mock(returncode=0, stdout=" M README.md\n", stderr="")  # Clean-enough status.
                # Report a fixed HEAD for rev-parse.
                if cmd == ["git", "rev-parse", "HEAD"]:  # HEAD command branch.
                    # Return a fixed fake commit hash.
                    return mock.Mock(returncode=0, stdout="abc123def456\n", stderr="")  # Fake HEAD.
                # Reject any unexpected command.
                raise AssertionError(f"unexpected command: {cmd}")  # Unexpected git call.
            # Capture the null-run call arguments.
            called = {}  # Captured null-run arguments.
            # Fake null runner that records arguments without writing the final raw object.
            def fake_null_once(provider, repo_root, raw_rel_path="docs/trust-audit-null-raw.json"):  # Fake null-run boundary.
                # Record the provider and destination path.
                called["provider"] = provider  # Captured provider.
                # Record the repository root.
                called["repo_root"] = Path(repo_root)  # Captured root.
                # Record the selected raw path.
                called["raw_rel_path"] = raw_rel_path  # Captured raw path.
                # Return a minimal marker object.
                return {"null": True}  # Fake result.
            # Patch repository root, git, real provider factory, and null-run boundary.
            with mock.patch.object(runner_module, "REPO_ROOT", Path(tmp)), mock.patch.object(runner_module.subprocess, "run", side_effect=fake_git), mock.patch.object(runner_module, "RealProvider", side_effect=lambda root: ("provider", Path(root))), mock.patch.object(runner_module, "_run_null_once", side_effect=fake_null_once):  # Guard boundaries only.
                # Invoke the CLI with the null flag and required confirmation.
                code = runner_module.main(["--null", "--confirm-single-run"])  # Guarded null run.
            # Require successful exit code.
            self.assertEqual(code, 0)  # Successful CLI exit.
            # Require the null raw path to be passed to the null runner.
            self.assertEqual(called["raw_rel_path"], "docs/trust-audit-null-raw.json")  # Null raw path passed.
            # Require the real provider factory to be built for the temporary root.
            self.assertEqual(called["provider"], ("provider", Path(tmp)))  # Provider wiring captured.
            # Build the expected null raw path.
            null_raw = Path(tmp) / "docs/trust-audit-null-raw.json"  # Expected null raw path.
            # Require the null raw file to exist with the prerecorded HEAD.
            self.assertTrue(null_raw.exists())  # Null raw HEAD record written.
            # Require the recorded HEAD to match the fake git value.
            self.assertEqual(json.loads(null_raw.read_text(encoding="utf-8"))["git_head"], "abc123def456")  # HEAD recorded.
            # Require the v1 raw path to remain absent.
            self.assertFalse((Path(tmp) / "docs/trust-audit-raw.json").exists())  # v1 raw untouched.
            # Require the v2 raw path to remain absent.
            self.assertFalse((Path(tmp) / "docs/trust-audit-v2-raw.json").exists())  # v2 raw untouched.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run this test module.
