# Purpose: Define the failing-first contract for the A13a0 fixed API HOLD-cut derivation helpers and guards.
# Inputs: Toy score arrays, toy step arrays, toy payload dictionaries, temporary files, and source/docs text only; no real data, model, or artifact file is opened.
# Outputs: Unittest pass/fail results for alert percentile derivation, test-window guards, aggregate-only JSON schema, one-shot refusal, hash checks, and fixed-cut disclaimers.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_api_hold_cut -v
# Used by: the A13a0 implementation in src/api/step_derive_hold_cut.py, docs/api-hold-cut.md, and the A13a API service.

# Use hashlib to reproduce the expected hash guard result for a toy temporary file.
import hashlib

# Use json to inspect the written configuration schema.
import json

# Use tempfile so every toy file lives outside data/, models/, and configs/.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock to prove one-shot refusal happens before any hashing or data work.
from unittest import mock

# Resolve repository, temporary, and module paths without hard-coding machine locations.
from pathlib import Path

# Use numpy for the toy score and step arrays.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.api import step_derive_hold_cut as hold_cut_module


# Cover the fixed-cut arithmetic and its input guards.
class HoldCutRuleTests(unittest.TestCase):
    # Require the cut to be the 75th percentile of scores at or above the frozen threshold.
    def test_hold_cut_uses_only_alerts_at_or_above_threshold(self):
        # Build toy scores with some rows below the threshold that must not affect the cut.
        scores = np.array([0.10, 0.20, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00], dtype=float)
        # Compute the rule output with the frozen 75th percentile.
        result = hold_cut_module.compute_hold_cut(scores, threshold=0.50)
        # Count only the six scores at or above 0.50.
        self.assertEqual(result["n_alerts"], 6)
        # Compare the cut with numpy's 75th percentile of the six alert scores.
        self.assertAlmostEqual(
            result["hold_cut"],
            float(np.percentile(np.array([0.50, 0.60, 0.70, 0.80, 0.90, 1.00]), 75)),
            places=12,
        )

    # Require the threshold itself to count as an alert.
    def test_hold_cut_treats_threshold_as_inclusive(self):
        # Build a toy alert vector entirely on the threshold.
        result = hold_cut_module.compute_hold_cut(
            np.array([0.40, 0.50, 0.50], dtype=float),
            threshold=0.50,
        )
        # Require both boundary rows to be counted as alerts.
        self.assertEqual(result["n_alerts"], 2)
        # Require the cut to equal the single repeated alert value.
        self.assertEqual(result["hold_cut"], 0.50)

    # Refuse an alert-free score set instead of returning an undefined cut.
    def test_hold_cut_rejects_no_alerts(self):
        # Require a clear failure when every score sits below the threshold.
        with self.assertRaises(ValueError):
            # Call the rule with no score at or above the threshold.
            hold_cut_module.compute_hold_cut(
                np.array([0.10, 0.20], dtype=float),
                threshold=0.50,
            )

    # Refuse non-finite scores and non-finite thresholds.
    def test_hold_cut_rejects_non_finite_inputs(self):
        # Require NaN scores to be refused.
        with self.assertRaises(ValueError):
            # Pass a NaN score above the threshold.
            hold_cut_module.compute_hold_cut(
                np.array([0.90, np.nan], dtype=float),
                threshold=0.50,
            )
        # Require an infinite threshold to be refused.
        with self.assertRaises(ValueError):
            # Pass an infinite threshold.
            hold_cut_module.compute_hold_cut(
                np.array([0.90], dtype=float),
                threshold=float("inf"),
            )


# Cover the development-window guards that keep test steps out of derivation.
class WindowGuardTests(unittest.TestCase):
    # Accept Model A validation steps at both inclusive boundaries.
    def test_accepts_model_a_validation_boundaries(self):
        # Require both validation endpoint steps to pass the guard.
        self.assertIsNone(
            hold_cut_module.assert_no_test_steps(
                np.array([501, 620]),
                hold_cut_module.MODEL_A_TEST_RANGE,
                "Model A",
            )
        )

    # Reject Model A test-window steps at the first forbidden boundary.
    def test_rejects_model_a_test_step(self):
        # Require step 621 to be refused as a Model A test step.
        with self.assertRaises(ValueError):
            # Pass the first forbidden Model A test step.
            hold_cut_module.assert_no_test_steps(
                np.array([620, 621]),
                hold_cut_module.MODEL_A_TEST_RANGE,
                "Model A",
            )

    # Reject Model B test-window steps at both forbidden boundaries.
    def test_rejects_model_b_test_steps(self):
        # Require the first and last Model B test steps to be refused.
        for bad_step in (1057, 1560):
            # Treat each forbidden boundary independently.
            with self.subTest(bad_step=bad_step):
                # Require the guard to raise for this test step.
                with self.assertRaises(ValueError):
                    # Pass a dev step next to the forbidden test step.
                    hold_cut_module.assert_no_test_steps(
                        np.array([1056, bad_step]),
                        hold_cut_module.MODEL_B_TEST_RANGE,
                        "Model B",
                    )

    # Accept the recorded Model B OOF dev step range.
    def test_accepts_model_b_oof_dev_steps(self):
        # Require the recorded dev OOF endpoint steps to pass the guard.
        self.assertIsNone(
            hold_cut_module.assert_no_test_steps(
                np.array([803, 1056]),
                hold_cut_module.MODEL_B_TEST_RANGE,
                "Model B",
            )
        )

    # Refuse non-finite steps before any range comparison can hide them.
    def test_rejects_non_finite_steps(self):
        # Require a NaN step to be refused.
        with self.assertRaises(ValueError):
            # Pass a NaN step to the guard.
            hold_cut_module.assert_no_test_steps(
                np.array([501.0, np.nan]),
                hold_cut_module.MODEL_A_TEST_RANGE,
                "Model A",
            )


# Cover the aggregate-only output schema and writer behavior.
class PayloadTests(unittest.TestCase):
    # Build one valid toy model entry for reuse.
    def _entry(self, model="a", threshold=0.50, hold_cut=0.75):
        # Delegate to the schema builder under test.
        return hold_cut_module.build_model_entry(
            model=model,
            threshold=threshold,
            n_alerts=12,
            hold_cut=hold_cut,
            source_window="Toy validation steps 1-2",
        )

    # Require exactly the six allowed aggregate keys and no lists.
    def test_model_entry_has_exact_aggregate_keys(self):
        # Build a toy Model A entry.
        entry = self._entry()
        # Require the exact sorted aggregate key set.
        self.assertEqual(
            sorted(entry),
            ["hold_cut", "model", "n_alerts", "percentile", "source_window", "threshold"],
        )
        # Require the frozen percentile value.
        self.assertEqual(entry["percentile"], 75)
        # Require no list anywhere in the aggregate payload.
        self.assertIsNone(hold_cut_module.assert_no_lists(entry))

    # Refuse malformed entries such as a cut below the threshold or a list window.
    def test_model_entry_rejects_invalid_values(self):
        # Require a cut below the threshold to be refused.
        with self.assertRaises(ValueError):
            # Build an entry whose hold cut sits below the threshold.
            self._entry(hold_cut=0.40)
        # Require an unknown model key to be refused.
        with self.assertRaises(ValueError):
            # Build an entry for an unsupported model label.
            self._entry(model="c")
        # Require a list-valued source window to be refused.
        with self.assertRaises(ValueError):
            # Pass a list where the schema requires one text window.
            hold_cut_module.build_model_entry(
                model="a",
                threshold=0.50,
                n_alerts=12,
                hold_cut=0.75,
                source_window=["501", "620"],
            )

    # Require the full config payload to reject extra keys and nested lists.
    def test_config_payload_validation_rejects_lists_and_extra_keys(self):
        # Build a valid two-model config payload.
        payload = hold_cut_module.build_config_payload(
            self._entry(model="a"),
            self._entry(model="b", threshold=0.60, hold_cut=0.80),
        )
        # Require the valid payload to pass validation.
        self.assertIsNone(hold_cut_module.validate_config_payload(payload))
        # Copy the payload to test an injected list without mutating the original.
        with_list = json.loads(json.dumps(payload))
        # Replace one scalar with a list.
        with_list["a"]["source_window"] = ["501", "620"]
        # Require list rejection.
        with self.assertRaises(ValueError):
            # Validate the list-containing payload.
            hold_cut_module.validate_config_payload(with_list)
        # Copy the payload to test an extra key without mutating the original.
        with_extra = json.loads(json.dumps(payload))
        # Add an unapproved key.
        with_extra["a"]["extra"] = 1
        # Require extra-key rejection.
        with self.assertRaises(ValueError):
            # Validate the extra-key payload.
            hold_cut_module.validate_config_payload(with_extra)

    # Require writing to round-trip and one-shot refusal to reject an existing path.
    def test_write_roundtrip_and_output_absent_guard(self):
        # Build a valid payload for writing.
        payload = hold_cut_module.build_config_payload(
            self._entry(model="a"),
            self._entry(model="b", threshold=0.60, hold_cut=0.80),
        )
        # Create a temporary directory for the toy config.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary output file path.
            target = Path(tmp) / "api_hold_cut.json"
            # Require the absent-output guard to pass before writing.
            self.assertIsNone(hold_cut_module.assert_output_absent(target))
            # Write the toy config through the module writer.
            hold_cut_module.write_config(target, payload)
            # Reload the written JSON to confirm the round trip.
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            # Require the one-shot guard to refuse overwriting the now-existing file.
            with self.assertRaises(RuntimeError):
                # Ask the guard to accept an existing output.
                hold_cut_module.assert_output_absent(target)

    # Require the one-shot runner to stop before hashing or data work when the output exists.
    def test_run_refuses_existing_output_before_reading_frozen_inputs(self):
        # Create a temporary directory for the existing output file.
        with tempfile.TemporaryDirectory() as tmp:
            # Create an existing output path.
            target = Path(tmp) / "api_hold_cut.json"
            # Write placeholder bytes to make the output exist.
            target.write_text("{}", encoding="utf-8")
            # Patch hashing to fail if the runner touches any frozen artifact.
            with mock.patch.object(
                hold_cut_module,
                "sha256_file",
                side_effect=AssertionError("runner hashed a frozen artifact"),
            ):
                # Require the runner to raise its overwrite refusal first.
                with self.assertRaises(RuntimeError):
                    # Call the runner with the existing temporary output path.
                    hold_cut_module.run_derivation(output_path=target)


# Cover the frozen constants, hash checks, and required disclaimers.
class FrozenContractTests(unittest.TestCase):
    # Require the threshold, percentile, and test-range constants to match the brief.
    def test_frozen_constants_match_the_brief(self):
        # Require the frozen Model A threshold.
        self.assertEqual(hold_cut_module.MODEL_A_THRESHOLD, 0.9763670563697815)
        # Require the frozen Model B threshold.
        self.assertEqual(hold_cut_module.MODEL_B_THRESHOLD, 0.9896317955829664)
        # Require the frozen HOLD percentile.
        self.assertEqual(hold_cut_module.PERCENTILE, 75)
        # Require the frozen Model A test range.
        self.assertEqual(hold_cut_module.MODEL_A_TEST_RANGE, (621, 743))
        # Require the frozen Model B test range.
        self.assertEqual(hold_cut_module.MODEL_B_TEST_RANGE, (1057, 1560))

    # Require the hash guard to accept the matching hash and reject a mismatch or mutation.
    def test_hash_guard_accepts_match_and_rejects_mismatch(self):
        # Create a temporary toy artifact file.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the toy artifact path.
            path = Path(tmp) / "artifact.bin"
            # Write deterministic bytes.
            path.write_bytes(b"trustflow-toy-artifact")
            # Compute the expected SHA-256 digest in the module's uppercase format.
            expected = hashlib.sha256(b"trustflow-toy-artifact").hexdigest().upper()
            # Require the matching hash to pass.
            self.assertIsNone(
                hold_cut_module.assert_hash_matches(path, expected, "toy")
            )
            # Require a mismatching expected hash to raise.
            with self.assertRaises(RuntimeError):
                # Pass a deliberately wrong expected hash.
                hold_cut_module.assert_hash_matches(path, "0" * 64, "toy")
            # Record the initial hash for the unchanged check.
            before = hold_cut_module.sha256_file(path)
            # Mutate the toy bytes to simulate a changed artifact.
            path.write_bytes(b"changed-toy-artifact")
            # Require the unchanged check to detect the mutation.
            with self.assertRaises(RuntimeError):
                # Compare the mutated file with the recorded before hash.
                hold_cut_module.assert_hash_unchanged(path, before, "toy")

    # Require the module header and docs to state the fixed-cut approximation limits.
    def test_header_and_docs_state_fixed_cut_limits(self):
        # Read the module header text directly from this repository file.
        header_text = Path(hold_cut_module.__file__).read_text(encoding="utf-8").lower()
        # Read the companion hold-cut docs file.
        docs_path = Path(hold_cut_module.REPO_ROOT) / "docs" / "api-hold-cut.md"
        # Require the companion docs file to exist.
        self.assertTrue(docs_path.exists())
        # Read the docs text in lowercase for phrase checks.
        docs_text = docs_path.read_text(encoding="utf-8").lower()
        # Combine both texts so each required phrase must appear in at least one.
        combined_text = header_text + "\n" + docs_text
        # Require the fixed-cut approximation wording.
        self.assertIn("fixed-cut approximation", combined_text)
        # Require the policy-study top-25-percent rule wording.
        self.assertIn('top 25% of alerts', combined_text)
        # Require the explicit non-policy-result wording.
        self.assertIn("not a policy-study result", combined_text)
        # Require the live-traffic share disclaimer.
        self.assertIn("live traffic can differ from 25%", combined_text)
        # Require the single-event scoring purpose.
        self.assertIn("single-event scoring", combined_text)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
