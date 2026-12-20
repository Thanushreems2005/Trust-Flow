# Purpose: Specify A3c-3a RED/GREEN toy contracts for hardened clean-tree statuses (including A6 v2 raw paths), per-estimator Audit 1a persistence/resume, and status-free progress lines.
# Inputs: Temporary ToyProvider fixtures, mocked git status completed processes, and captured stdout only; no real data, no real git run, and no --preflight or --run CLI invocation.
# Outputs: Unittest pass/fail outcomes for clean-tree allow/refuse lines, Audit 1a disk checkpoints and resume fit counts, and progress output whitelist.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_hardening -v
# Used by: A3c-3a red/green verification and later full-suite sign-off; this test never pushes or stages README.md.

# Use contextlib to capture runner stdout without external test plugins.
import contextlib  # Standard-library output redirection helper.
# Use io to provide an in-memory stdout stream for progress assertions.
import io  # Standard-library text stream helper.
# Use tempfile to keep every toy artifact under a disposable directory.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository test framework.
import unittest  # Standard-library test framework.
# Use datetime to verify each progress line begins with an ISO timestamp.
from datetime import datetime  # Standard-library ISO timestamp parser.
# Use Path for the temporary repository root passed to the clean-tree guard.
from pathlib import Path  # Standard-library path wrapper.
# Use mock to fake git status output and isolate Audit 3 checks during resume assertions.
from unittest import mock  # Standard-library patching helper.
# Import the runner module under test for internal guard and progress contracts.
import src.audits.trust_audit_runner as runner_module  # Runner module under test.
# Reuse the established toy provider and raw JSON reader from the runner tests.
from tests.test_trust_audit_runner import ToyProvider, _read_raw  # Existing toy fixtures.

# Freeze the ten Audit 1a estimator ids in the required report order.
_AUDIT1A_IDS = (  # Frozen Audit 1a estimator order with secondary_vendor last.
    "model_a_logistic",  # Model A logistic.
    "model_a_xgboost",  # Model A XGBoost.
    "model_b_logistic",  # Model B logistic.
    "model_b_xgboost",  # Model B XGBoost.
    "ieee_primary_logistic",  # IEEE-CIS primary logistic.
    "ieee_primary_xgboost",  # IEEE-CIS primary XGBoost.
    "ieee_sensitivity_c_logistic",  # IEEE-CIS sensitivity_c logistic.
    "ieee_sensitivity_c_xgboost",  # IEEE-CIS sensitivity_c XGBoost.
    "ieee_secondary_vendor_logistic",  # IEEE-CIS secondary_vendor logistic.
    "ieee_secondary_vendor_xgboost",  # IEEE-CIS secondary_vendor XGBoost last.
)  # Finish frozen Audit 1a order.
# Freeze the ordered builder request tuples matching _AUDIT1A_IDS.
_AUDIT1A_BUILDS = (  # Frozen builder calls in Audit 1a order.
    ("model_a", None, "logistic"),  # Model A logistic build.
    ("model_a", None, "xgboost"),  # Model A XGBoost build.
    ("model_b", None, "logistic"),  # Model B logistic build.
    ("model_b", None, "xgboost"),  # Model B XGBoost build.
    ("ieee", "primary", "logistic"),  # IEEE primary logistic build.
    ("ieee", "primary", "xgboost"),  # IEEE primary XGBoost build.
    ("ieee", "sensitivity_c", "logistic"),  # IEEE sensitivity_c logistic build.
    ("ieee", "sensitivity_c", "xgboost"),  # IEEE sensitivity_c XGBoost build.
    ("ieee", "secondary_vendor", "logistic"),  # IEEE secondary_vendor logistic build.
    ("ieee", "secondary_vendor", "xgboost"),  # IEEE secondary_vendor XGBoost build.
)  # Finish frozen builder order.
# Freeze the forbidden progress-output words required by A3c-3a.
_FORBIDDEN_PROGRESS = ("PASS", "FAIL", "INCONCLUSIVE", "pr_auc", "roc_auc")  # No statuses or metrics on progress lines.


# Build one completed-process-like mock for a porcelain status payload.
def _status_result(stdout):  # Return a successful fake git status result.
    # Build a minimal object exposing the subprocess attributes the guard reads.
    return mock.Mock(returncode=0, stdout=stdout, stderr="")  # Fake completed process.


# Hold clean-tree guard hardening tests.
class CleanTreeHardeningTests(unittest.TestCase):  # A3c-3a clean-tree allow/refuse tests plus A6 v2 raw paths.
    # Verify the only permitted porcelain lines are README.md modified and v1/v2 raw JSON '??' or ' M'.
    def test_clean_tree_allows_only_readme_modified_and_raw_json_statuses(self):  # Clean-tree whitelist test.
        # Use a temporary toy root so no repository path is touched.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Walk every allowed porcelain line across v1 and A6 v2 raw outputs.
            for line in (  # Permitted statuses.
                " M README.md\n",  # Pre-existing README modification.
                "?? docs/trust-audit-raw.json\n",  # Untracked v1 raw JSON.
                " M docs/trust-audit-raw.json\n",  # Modified v1 raw JSON.
                "?? docs/trust-audit-v2-raw.json\n",  # Untracked v2 raw JSON.
                " M docs/trust-audit-v2-raw.json\n",  # Modified v2 raw JSON.
            ):  # Finish allowed statuses.
                # Check each allowed line independently.
                with self.subTest(line=line):  # Separate assertion label.
                    # Patch subprocess.run to return this single porcelain line.
                    with mock.patch.object(runner_module.subprocess, "run", return_value=_status_result(line)):  # Mocked git status.
                        # Require the guard to accept the allowed line without raising.
                        runner_module._assert_clean_tree_except_readme(Path(tmp))  # Allowed status line.

    # Verify untracked docs/other.md is refused.
    def test_clean_tree_refuses_untracked_other_docs(self):  # Other docs refusal test.
        # Use a temporary toy root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Patch git status to report an untracked docs/other.md line.
            with mock.patch.object(runner_module.subprocess, "run", return_value=_status_result("?? docs/other.md\n")):  # Mocked dirty status.
                # Require RuntimeError for the non-whitelisted docs path.
                with self.assertRaises(RuntimeError):  # Other docs must refuse.
                    # Call the guard directly without any run_all or CLI work.
                    runner_module._assert_clean_tree_except_readme(Path(tmp))  # Refused status line.

    # Verify modified src/x.py is refused.
    def test_clean_tree_refuses_modified_src_file(self):  # Modified source refusal test.
        # Use a temporary toy root.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Patch git status to report a modified source file.
            with mock.patch.object(runner_module.subprocess, "run", return_value=_status_result(" M src/x.py\n")):  # Mocked dirty status.
                # Require RuntimeError for the modified src path.
                with self.assertRaises(RuntimeError):  # Modified source must refuse.
                    # Call the guard directly without any run_all or CLI work.
                    runner_module._assert_clean_tree_except_readme(Path(tmp))  # Refused status line.


# Hold Audit 1a persistence and resume hardening tests.
class Audit1aPersistenceHardeningTests(unittest.TestCase):  # A3c-3a Audit 1a persistence tests.
    # Verify three finished estimators persist before a KeyboardInterrupt and resume fits only the remaining seven.
    def test_keyboard_interrupt_persists_three_parts_and_resume_fits_other_seven(self):  # Audit 1a resume test.
        # Build the interrupted run in one disposable toy repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated interrupted toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Capture the original builder method so later resume uses normal behavior.
            original_build = provider.build_estimator  # Normal toy builder.
            # Track how many Audit 1a estimators have been built successfully.
            built = []  # Completed Audit 1a builder requests.
            # Wrap the builder to raise KeyboardInterrupt before the fourth estimator starts.
            def crashing_build(model, config, estimator):  # Crash after three Audit 1a builds.
                # Raise once three estimator builds have completed.
                if len(built) >= 3:  # Crash threshold branch.
                    # Simulate an operator interrupt between estimator parts.
                    raise KeyboardInterrupt("simulated interrupt after three estimators")  # Propagate beyond isolation.
                # Record the allowed builder request.
                built.append((model, config, estimator))  # Count one completed builder request.
                # Delegate to the original toy builder.
                return original_build(model, config, estimator)  # Fresh toy estimator closure.
            # Install the crashing builder on the provider.
            provider.build_estimator = crashing_build  # Inject simulated interrupt.
            # Require KeyboardInterrupt to escape run_all unchanged.
            with self.assertRaises(KeyboardInterrupt):  # Interrupt must propagate.
                # Start the toy run until the fourth Audit 1a estimator is requested.
                runner_module.run_all(provider, tmp)  # Interrupted toy run.
            # Read the partial aggregate written to disk before the interrupt.
            partial = _read_raw(tmp)  # Partial on-disk raw JSON.
            # Require the audit_1a aggregate to be absent until all ten estimators finish.
            self.assertNotIn("audit_1a", partial)  # Incomplete check cannot be recorded.
            # Require only the first three completed estimator results to be persisted.
            self.assertEqual(list(partial["audit_1a_parts"]), list(_AUDIT1A_IDS[:3]))  # Three persisted parts.
            # Require exactly the first three builder requests before the interrupt.
            self.assertEqual(provider.builder_calls, list(_AUDIT1A_BUILDS[:3]))  # Three pre-interrupt builds.
            # Clear the builder call log and restore normal builder behavior for resume.
            provider.builder_calls.clear()  # Reset builder call count.
            # Restore the original builder method.
            provider.build_estimator = original_build  # Normal builder for resume.
            # Patch only the later Audit 3 checks so builder calls measure Audit 1a resume alone.
            with mock.patch.object(runner_module, "_check_audit3_model_a", return_value={"status": "INCONCLUSIVE", "reason": "toy resume isolation"}), mock.patch.object(runner_module, "_check_audit3_model_b", return_value={"status": "INCONCLUSIVE", "reason": "toy resume isolation"}):  # Isolate Audit 1a fit counts.
                # Resume the toy run from the on-disk partial raw JSON.
                resumed = runner_module.run_all(provider, tmp)  # Resumed toy run.
            # Require the resumed run to fit only the remaining seven estimators.
            self.assertEqual(provider.builder_calls, list(_AUDIT1A_BUILDS[3:]))  # Seven missing builds only.
            # Require all ten persisted parts in frozen report order.
            self.assertEqual(list(resumed["audit_1a_parts"]), list(_AUDIT1A_IDS))  # All ten parts present.
            # Require the completed audit_1a report to be recorded after all ten parts exist.
            self.assertIn("audit_1a", resumed)  # Completed audit_1a present.
            # Keep the resumed aggregate for equality checking outside the patched context.
            resumed_1a = resumed["audit_1a"]  # Resumed Audit 1a report.
        # Build a second uninterrupted toy run for result equality.
        with tempfile.TemporaryDirectory() as baseline_tmp:  # Isolated baseline toy root.
            # Build a fresh deterministic toy provider.
            baseline_provider = ToyProvider(baseline_tmp)  # Baseline toy provider.
            # Run all checks without interruption.
            baseline = runner_module.run_all(baseline_provider, baseline_tmp)  # Non-interrupted toy run.
            # Keep the baseline Audit 1a report.
            baseline_1a = baseline["audit_1a"]  # Baseline Audit 1a report.
        # Require the resumed Audit 1a report to equal the non-interrupted toy run.
        self.assertEqual(resumed_1a, baseline_1a)  # Identical resumed Audit 1a result.


# Hold progress output hardening tests.
class ProgressHardeningTests(unittest.TestCase):  # A3c-3a progress stdout tests.
    # Verify progress lines contain only ISO time plus the check or estimator key with no status/metric words.
    def test_progress_lines_are_iso_time_plus_key_only(self):  # Progress whitelist test.
        # Use a disposable toy repository.
        with tempfile.TemporaryDirectory() as tmp:  # Isolated toy root.
            # Build the toy provider under the temporary root.
            provider = ToyProvider(tmp)  # Toy provider under test.
            # Capture stdout like pytest capsys for the full toy run.
            buffer = io.StringIO()  # In-memory stdout capture stream.
            # Run all toy checks while redirecting stdout.
            with contextlib.redirect_stdout(buffer):  # Capture progress lines only.
                # Execute the full toy run.
                runner_module.run_all(provider, tmp)  # Full toy run with progress output.
            # Read all captured stdout text.
            output = buffer.getvalue()  # Captured stdout.
        # Split captured output into non-empty stdout lines.
        lines = [line for line in output.splitlines() if line.strip()]  # Non-empty progress lines.
        # Require every check and each of the ten estimators to print a start and end line.
        self.assertEqual(len(lines), 2 * (len(runner_module._CHECK_KEYS) + len(_AUDIT1A_IDS)))  # Two lines per event.
        # Build the complete set of permitted progress keys.
        allowed_keys = set(runner_module._CHECK_KEYS) | set(_AUDIT1A_IDS)  # All check and estimator keys.
        # Track key occurrence counts to require both start and end lines.
        counts = {key: 0 for key in allowed_keys}  # Key to line count.
        # Walk each captured progress line.
        for line in lines:  # Validate every progress line.
            # Split each line into timestamp and key tokens only.
            tokens = line.split()  # Whitespace tokens.
            # Require exactly the ISO timestamp and key tokens.
            self.assertEqual(len(tokens), 2, line)  # ISO time plus key only.
            # Require the first token to parse as an ISO timestamp.
            self.assertIsNotNone(datetime.fromisoformat(tokens[0]))  # ISO timestamp token.
            # Require the second token to be a known check or estimator key.
            self.assertIn(tokens[1], allowed_keys)  # Known key token.
            # Increment the occurrence count for this key.
            counts[tokens[1]] += 1  # One more progress line for this key.
        # Require every check and estimator key to appear exactly twice (start and end).
        for key in allowed_keys:  # Cover all expected keys.
            # Assert one start and one end line for the key.
            self.assertEqual(counts[key], 2, key)  # Two lines per key.
        # Require every forbidden status or metric word to be absent from stdout.
        for forbidden in _FORBIDDEN_PROGRESS:  # Cover all forbidden words.
            # Assert the forbidden word does not appear anywhere in captured output.
            self.assertNotIn(forbidden, output)  # Forbidden word absent.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run this test module.
