# Purpose: Specify the toy-number and tempfile contracts for the A2b trust-audit guard helpers plus A6 v2 output-path allowlist coverage before implementation.
# Inputs: Inline toy labels, timestamps, steps, path strings, and temporary files only; no data, model, artifact, or .npz input is opened.
# Outputs: Unittest pass/fail outcomes for shuffled labels, IEEE/model windows, test-row guards, path guards, and SHA-256 hash guards.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_guards -v
# Used by: A2b red/green verification and the A3 trust-audit runner.

# Use numpy for the toy label-shuffle contract required by section 2 Audit 1a.
import numpy as np  # Standard repository numeric dependency.
# Use tempfile to exercise file hashing and guards without touching real artifacts.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use Path to pass filesystem paths to the hash helper.
from pathlib import Path  # Standard-library path wrapper.

# Import the guard helpers under test; this missing module is the intended RED state before A2b implementation.
from src.audits.trust_audit_guards import (  # Load the new guard module only.
    assert_no_test_rows,  # Test the section 5 test-window label guard.
    assert_npz_allowed,  # Test the section 5 single-allowed-.npz guard.
    assert_output_allowed,  # Test the section 7 output-path guard.
    hash_guard,  # Test the section 6 pre/post hash comparison.
    ieee_window,  # Test the section 2 IEEE timestamp windows.
    model_window,  # Test the section 2 Model A/B step windows.
    sha256_file,  # Test the section 6 file-hash helper.
    shuffled_labels,  # Test the section 2 seed-2026 label shuffle.
)  # Finish importing the guard helpers.


# Hold the shuffled_labels tests from section 2 Audit 1a.
class ShuffledLabelsTests(unittest.TestCase):  # Group toy shuffle cases.
    # The same seed must reproduce the exact same permutation.
    def test_same_seed_gives_same_output(self):  # Determinism case.
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)  # Use a toy binary vector.
        first = shuffled_labels(labels, seed=2026)  # Shuffle with the frozen seed.
        second = shuffled_labels(labels, seed=2026)  # Repeat with the same seed.
        self.assertTrue(np.array_equal(first, second))  # Require deterministic output.

    # Shuffling must not mutate the caller's input vector.
    def test_input_is_not_mutated(self):  # Non-mutation case.
        labels = np.array([1, 1, 0, 0, 0, 0], dtype=int)  # Use a toy binary vector.
        original = labels.copy()  # Save the expected input contents.
        shuffled_labels(labels, seed=2026)  # Run the shuffle.
        self.assertTrue(np.array_equal(labels, original))  # Require the input to stay unchanged.

    # Shuffling must preserve the multiset of label values.
    def test_same_multiset_is_preserved(self):  # Permutation case.
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)  # Use a toy binary vector.
        shuffled = shuffled_labels(labels, seed=2026)  # Shuffle with the frozen seed.
        self.assertTrue(np.array_equal(np.sort(shuffled), np.sort(labels)))  # Require identical sorted values.

    # A toy vector of 20 labels with 5 ones must visibly change under seed 2026.
    def test_twenty_element_toy_vector_differs_from_input(self):  # Visible-change case.
        labels = np.array([1] * 5 + [0] * 15, dtype=int)  # Build the requested 20-label toy vector.
        shuffled = shuffled_labels(labels)  # Use the default seed 2026.
        self.assertFalse(np.array_equal(shuffled, labels))  # Require the output to differ from the input.


# Hold the ieee_window tests from section 2 Audit 1c.
class IeeeWindowTests(unittest.TestCase):  # Group IEEE timestamp boundary cases.
    # Every frozen timestamp boundary maps to the correct window.
    def test_timestamp_edges(self):  # Boundary edge case.
        cases = {  # Map toy boundary timestamps to expected windows.
            86399: "unassigned",  # One second before train starts.
            86400: "train",  # First inclusive train timestamp.
            11093712: "train",  # Last inclusive train timestamp.
            11093713: "validation",  # First exclusive-after train validation timestamp.
            13452421: "validation",  # Last inclusive validation timestamp.
            13452422: "test",  # First test timestamp.
        }  # Finish the expected boundary map.
        for transaction_dt, expected in cases.items():  # Check every frozen boundary.
            with self.subTest(transaction_dt=transaction_dt):  # Label each failing boundary clearly.
                self.assertEqual(ieee_window(transaction_dt), expected)  # Require the timestamp window.

    # The train/validation shared hour 3081 must still use the timestamp window.
    def test_hour_3081_shared_step_gets_different_windows(self):  # Hour 3081 boundary case.
        self.assertEqual(11093712 // 3600, 3081)  # Confirm the last train timestamp is hour 3081.
        self.assertEqual(11093713 // 3600, 3081)  # Confirm the first validation timestamp is hour 3081.
        self.assertEqual(ieee_window(11093712), "train")  # Require the earlier boundary in train.
        self.assertEqual(ieee_window(11093713), "validation")  # Require the later boundary in validation.

    # The validation/test shared hour 3736 must still use the timestamp window.
    def test_hour_3736_shared_step_gets_different_windows(self):  # Hour 3736 boundary case.
        self.assertEqual(13452421 // 3600, 3736)  # Confirm the last validation timestamp is hour 3736.
        self.assertEqual(13452422 // 3600, 3736)  # Confirm the first test timestamp is hour 3736.
        self.assertEqual(ieee_window(13452421), "validation")  # Require the earlier boundary in validation.
        self.assertEqual(ieee_window(13452422), "test")  # Require the later boundary in test.

    # Timestamps below the train start have no assigned window.
    def test_below_train_start_is_unassigned(self):  # Pre-dataset timestamp case.
        self.assertEqual(ieee_window(0), "unassigned")  # Require unassigned for zero timestamp.


# Hold the model_window tests from section 2 Audit 1c.
class ModelWindowTests(unittest.TestCase):  # Group Model A/B step boundary cases.
    # Every Model A step edge maps to the correct window.
    def test_model_a_edges(self):  # Model A boundary case.
        cases = {  # Map toy Model A edges to expected windows.
            0: "unassigned",  # Before train starts.
            1: "train",  # First inclusive train step.
            500: "train",  # Last inclusive train step.
            501: "validation",  # First validation step.
            620: "validation",  # Last inclusive validation step.
            621: "test",  # First test step.
            743: "test",  # Last inclusive test step.
            744: "unassigned",  # After test ends.
        }  # Finish the expected Model A map.
        for step, expected in cases.items():  # Check every Model A edge.
            with self.subTest(step=step):  # Label each failing step clearly.
                self.assertEqual(model_window("Model A", step), expected)  # Require the Model A window.

    # Every Model B step edge maps to the correct window.
    def test_model_b_edges(self):  # Model B boundary case.
        cases = {  # Map toy Model B edges to expected windows.
            0: "unassigned",  # Before history starts.
            1: "history",  # First inclusive history step.
            720: "history",  # Last inclusive history step.
            721: "train",  # First train step.
            1056: "train",  # Last inclusive train step.
            1057: "test",  # First test step.
            1560: "test",  # Last inclusive test step.
            1561: "unassigned",  # After test ends.
        }  # Finish the expected Model B map.
        for step, expected in cases.items():  # Check every Model B edge.
            with self.subTest(step=step):  # Label each failing step clearly.
                self.assertEqual(model_window("Model B", step), expected)  # Require the Model B window.

    # An unknown model name has no assigned window.
    def test_unknown_model_is_unassigned(self):  # Unknown-model case.
        self.assertEqual(model_window("Model C", 10), "unassigned")  # Require unassigned for an unknown model.


# Hold the assert_no_test_rows tests from section 5.
class NoTestRowsTests(unittest.TestCase):  # Group test-label guard cases.
    # Non-test labels pass without error.
    def test_clean_labels_pass(self):  # Clean-label case.
        self.assertIsNone(assert_no_test_rows(["train", "validation", "history"]))  # Require no exception.

    # Any test label raises ValueError.
    def test_one_test_label_raises(self):  # Forbidden-test-label case.
        with self.assertRaises(ValueError):  # Require the guard to reject test rows.
            assert_no_test_rows(["validation", "test", "train"])  # Include one forbidden test label.


# Hold the assert_npz_allowed tests from section 5.
class NpzAllowedTests(unittest.TestCase):  # Group allowed-.npz guard cases.
    # The exact validation-only reference path is allowed.
    def test_exact_allowed_path_passes(self):  # Allowed-path case.
        self.assertIsNone(assert_npz_allowed("artifacts/policy_study/validation_scores_model_a_xgboost.npz"))  # Require no exception.

    # Backslashes and uppercase normalize to the same allowed path.
    def test_backslashes_and_case_are_normalised(self):  # Normalisation case.
        self.assertIsNone(assert_npz_allowed("ARTIFACTS\\POLICY_STUDY\\VALIDATION_SCORES_MODEL_A_XGBOOST.NPZ"))  # Require no exception.

    # Any other .npz file, including test-score names, is rejected.
    def test_other_or_test_npz_raises(self):  # Denied-path case.
        denied = [  # Collect disallowed .npz paths.
            "artifacts/policy_study/test_scores_model_a_xgboost.npz",  # Test-score name in the study directory.
            "artifacts/test_scores.npz",  # Test-score archive outside the study directory.
            "artifacts/other/validation_scores_model_a_xgboost.npz",  # Wrong study directory.
            "data/validation_scores_model_a_xgboost.npz",  # Wrong top-level directory.
            "artifacts/policy_study/validation_scores_model_a_xgboost.txt",  # Wrong extension.
        ]  # Finish the denied list.
        for path in denied:  # Check every disallowed path.
            with self.subTest(path=path):  # Label each failing path clearly.
                with self.assertRaises(ValueError):  # Require rejection.
                    assert_npz_allowed(path)  # Attempt the denied path.

    # Path traversal and absolute paths are rejected even if they resemble the allowed path.
    def test_traversal_and_absolute_paths_raise(self):  # Traversal case.
        denied = [  # Collect traversal and absolute paths.
            "artifacts/policy_study/../validation_scores_model_a_xgboost.npz",  # Traversal inside the allowed prefix.
            "../artifacts/policy_study/validation_scores_model_a_xgboost.npz",  # Leading parent traversal.
            "artifacts/policy_study/../../artifacts/policy_study/validation_scores_model_a_xgboost.npz",  # Nested traversal.
            "/artifacts/policy_study/validation_scores_model_a_xgboost.npz",  # Absolute POSIX-style path.
            "C:\\artifacts\\policy_study\\validation_scores_model_a_xgboost.npz",  # Absolute Windows-style path.
        ]  # Finish the denied traversal list.
        for path in denied:  # Check every traversal path.
            with self.subTest(path=path):  # Label each failing path clearly.
                with self.assertRaises(ValueError):  # Require rejection.
                    assert_npz_allowed(path)  # Attempt the traversal path.


# Hold the assert_output_allowed tests from section 7 plus the A6 v2 declared amendment outputs.
class OutputAllowedTests(unittest.TestCase):  # Group output-path guard cases.
    # The four frozen v1 and A6 v2 output paths are allowed.
    def test_allowed_outputs_pass(self):  # Allowed-output case.
        allowed = [  # Permitted v1 and v2 outputs.
            "docs/trust-audit-results.md",  # v1 human-readable results.
            "docs/trust-audit-raw.json",  # v1 raw aggregate.
            "docs/trust-audit-v2.md",  # A6 v2 human-readable results.
            "docs/trust-audit-v2-raw.json",  # A6 v2 raw aggregate.
        ]  # Finish the allowed list.
        for path in allowed:  # Check every allowed output.
            with self.subTest(path=path):  # Label each failing path clearly.
                self.assertIsNone(assert_output_allowed(path))  # Require no exception.

    # Backslashes and uppercase normalize to the allowed v1 and v2 outputs.
    def test_output_slashes_and_case_are_normalised(self):  # Output normalisation case.
        for path in ("DOCS\\TRUST-AUDIT-RAW.JSON", "DOCS\\TRUST-AUDIT-V2-RAW.JSON", "DOCS\\TRUST-AUDIT-V2.MD"):  # Allowed v1/v2 variants.
            with self.subTest(path=path):  # Label each variant.
                self.assertIsNone(assert_output_allowed(path))  # Require no exception.

    # Forbidden directories, other docs, and traversal paths are rejected.
    def test_forbidden_output_paths_raise(self):  # Denied-output case.
        denied = [  # Collect disallowed output paths.
            "data/trust-audit-raw.json",  # Forbidden data directory.
            "models/trust-audit-results.md",  # Forbidden models directory.
            "artifacts/trust-audit-raw.json",  # Forbidden artifacts directory.
            "docs/other.md",  # Other docs file.
            "docs/../data/x",  # Required traversal example.
            "docs/sub/../trust-audit-results.md",  # Traversal inside docs.
            "/docs/trust-audit-results.md",  # Absolute path.
        ]  # Finish the denied output list.
        for path in denied:  # Check every denied output.
            with self.subTest(path=path):  # Label each failing path clearly.
                with self.assertRaises(ValueError):  # Require rejection.
                    assert_output_allowed(path)  # Attempt the denied path.


# Hold the sha256_file and hash_guard tests from section 6.
class HashGuardTests(unittest.TestCase):  # Group tempfile hashing and guard cases.
    # sha256_file returns the standard SHA-256 hex digest for a tempfile.
    def test_sha256_file_known_digest(self):  # Known-digest case.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a toy temporary directory.
            path = Path(temp_dir) / "toy.bin"  # Name a toy temporary file.
            path.write_bytes(b"abc")  # Write the standard test bytes.
            expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # SHA-256 of abc.
            self.assertEqual(sha256_file(path), expected)  # Require the exact digest.

    # Equal before/after hashes pass.
    def test_equal_hashes_pass(self):  # PASS guard case.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a toy temporary directory.
            path = Path(temp_dir) / "toy.bin"  # Name a toy temporary file.
            path.write_bytes(b"stable")  # Write stable bytes.
            digest = sha256_file(path)  # Hash the tempfile once.
            self.assertEqual(hash_guard({"model": digest}, {"model": digest}), "PASS")  # Require PASS.

    # A changed tempfile produces a different hash and fails.
    def test_changed_hash_fails(self):  # FAIL guard case.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a toy temporary directory.
            path = Path(temp_dir) / "toy.bin"  # Name a toy temporary file.
            path.write_bytes(b"before")  # Write initial bytes.
            before = {"model": sha256_file(path)}  # Record the pre-change hash.
            path.write_bytes(b"after")  # Modify the toy tempfile.
            after = {"model": sha256_file(path)}  # Record the post-change hash.
            self.assertEqual(hash_guard(before, after), "FAIL")  # Require FAIL on any differing hash.

    # A missing key in either mapping is inconclusive when no common hash changed.
    def test_missing_key_is_inconclusive(self):  # Missing-key guard case.
        self.assertEqual(hash_guard({"a": "1", "b": "2"}, {"a": "1"}), "INCONCLUSIVE")  # After lacks b, no common key changed.
        self.assertEqual(hash_guard({"a": "1"}, {"a": "1", "b": "2"}), "INCONCLUSIVE")  # After has an extra key, no common key changed.
        self.assertEqual(hash_guard({"a": "1"}, {"b": "1"}), "INCONCLUSIVE")  # Key names differ and no common key exists.

    # A changed common key must fail even when another key is missing on one side.
    def test_changed_common_key_fails_with_key_mismatch(self):  # FAIL-precedence guard case.
        self.assertEqual(hash_guard({"a": 1, "b": 2}, {"a": 9}), "FAIL")  # Common key a changed despite missing b.

    # An empty before or after mapping is inconclusive.
    def test_empty_mapping_is_inconclusive(self):  # Empty-dict guard case.
        self.assertEqual(hash_guard({}, {"a": "1"}), "INCONCLUSIVE")  # Empty before mapping.
        self.assertEqual(hash_guard({"a": "1"}, {}), "INCONCLUSIVE")  # Empty after mapping.
        self.assertEqual(hash_guard({}, {}), "INCONCLUSIVE")  # Both empty mappings.


# Run the tests directly when this module is executed as a script.
if __name__ == "__main__":  # Support direct script execution.
    unittest.main()  # Start unittest discovery.
