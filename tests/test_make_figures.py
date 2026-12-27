# Purpose: Define the failing-first contract for the A30 paper-figure generator that reads stored aggregate result files only.
# Inputs: Small temporary JSON fixtures written inside tests; no model, data, or raw row files are read.
# Outputs: Unittest pass/fail results for stored-value loading, missing file/key errors, and three PNG outputs in a temp directory.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_make_figures -v
# Used by: The A30 figure-generation step and the full repository test suite.

# Use json to write compact temporary fixture files.
import json

# Use tempfile to keep all fixture and PNG writes outside the repository.
import tempfile

# Use unittest for the repository test style.
import unittest

# Use pathlib to build and inspect temporary paths.
from pathlib import Path

# Import the loader and writer under test; this import fails RED before scripts/make_figures.py exists.
from scripts.make_figures import (
    # Load the Elliptic ablation PR-AUC values from a stored JSON path.
    load_elliptic_ablation,
    # Load the Elliptic before/after step-43 segment values from a stored JSON path.
    load_elliptic_step43,
    # Load the stored audit statuses from a raw audit JSON path.
    load_audit_statuses,
    # Write the three figure PNGs from stored JSON paths into an output directory.
    write_figures,
)


# Build one small fixture with unique sentinel values so stored-value loading is provable.
def _write_fixture(root, omit_ablation_key=False):
    # Define the four feature-set keys expected by the ablation and step-43 loaders.
    feature_sets = ("a", "b", "c", "d")
    # Define the two model keys expected by the Elliptic loaders.
    models = ("xgboost", "logistic")
    # Build sentinel test-metric PR-AUC values keyed by model and feature set.
    test_block = {}
    # Build sentinel exploratory-window PR-AUC values keyed by model and feature set.
    window_block = {}
    # Walk models with an integer offset so every stored value is distinct.
    for model_index, model in enumerate(models):
        # Seed per-model dictionaries for the test and exploratory blocks.
        test_block[model] = {}
        # Seed the exploratory block for both fixed stored window keys.
        window_block[model] = {}
        # Walk feature sets with an integer offset to create unique sentinel values.
        for set_index, feature_set in enumerate(feature_sets):
            # Compute a unique sentinel test PR-AUC value rounded to a clean decimal literal.
            test_value = round(0.11 + model_index * 0.07 + set_index * 0.01, 6)
            # Compute a unique sentinel before-step-43 PR-AUC value rounded to a clean decimal literal.
            before_value = round(0.41 + model_index * 0.03 + set_index * 0.01, 6)
            # Compute a unique sentinel after-step-43 PR-AUC value rounded to a clean decimal literal.
            after_value = round(0.05 + model_index * 0.02 + set_index * 0.005, 6)
            # Build the test metrics block, optionally omitting one PR-AUC key for the error test.
            if omit_ablation_key and model == "xgboost" and feature_set == "b":
                # Store metrics without pr_auc so the loader must raise a clear missing-key error.
                test_block[model][feature_set] = {"metrics": {"roc_auc": test_value}}
            else:
                # Store the complete sentinel test metrics block.
                test_block[model][feature_set] = {"metrics": {"pr_auc": test_value}}
            # Store both exploratory segments with their stored step bounds.
            window_block[model][feature_set] = {
                # Store the pre-step-43 segment and its sentinel PR-AUC value.
                "steps_35_42": {"steps": [35, 42], "metrics": {"pr_auc": before_value}},
                # Store the post-step-43 segment and its sentinel PR-AUC value.
                "steps_43_49": {"steps": [43, 49], "metrics": {"pr_auc": after_value}},
            }
    # Build the Elliptic fixture with only the keys the loaders read.
    elliptic = {
        # Store the ablation test metric block.
        "test": test_block,
        # Store the exploratory before/after segment block.
        "exploratory_test_windows": window_block,
    }
    # Build the audit fixture with mixed stored PASS/FAIL statuses at the keys the loader reads.
    audit = {
        # Store the four top-level audit statuses.
        "audit_status": {
            # Store a FAIL for Audit 1.
            "audit1": "FAIL",
            # Store a PASS for Audit 2.
            "audit2": "PASS",
            # Store a FAIL for required Audit 3.
            "audit3": "FAIL",
            # Store a PASS for exploratory Audit 3 Model B.
            "audit3_exploratory": "PASS",
        },
        # Store the Audit 1b status nested under its raw key.
        "audit_1b": {"status": "PASS"},
        # Store the Audit 1c status nested under its raw key.
        "audit_1c": {"status": "FAIL"},
        # Store the hash-guard status nested under its raw key.
        "hash_guard": {"status": "PASS"},
    }
    # Write the Elliptic fixture into the temporary directory.
    elliptic_path = root / "elliptic_fixture.json"
    # Encode the Elliptic fixture as UTF-8 JSON on disk.
    elliptic_path.write_text(json.dumps(elliptic), encoding="utf-8")
    # Write the audit fixture into the temporary directory.
    audit_path = root / "audit_fixture.json"
    # Encode the audit fixture as UTF-8 JSON on disk.
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    # Return both temporary fixture paths to the test.
    return elliptic_path, audit_path


# Cover stored-value loading, explicit errors, and PNG generation in one test class.
class MakeFiguresTests(unittest.TestCase):
    # Verify every loader returns exactly the values stored in the temporary fixture.
    def test_loaders_return_fixture_values(self):
        # Create a temporary directory that is removed after the test.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the fixture files and receive their paths.
            elliptic_path, audit_path = _write_fixture(root)
            # Load the ablation values from the fixture.
            ablation = load_elliptic_ablation(elliptic_path)
            # Rebuild the expected ablation dictionary from the same sentinel formula.
            expected_ablation = {
                # Expected XGBoost values across the four feature sets.
                "xgboost": {"a": 0.11, "b": 0.12, "c": 0.13, "d": 0.14},
                # Expected logistic values across the four feature sets.
                "logistic": {"a": 0.18, "b": 0.19, "c": 0.20, "d": 0.21},
            }
            # Require exact equality with the stored fixture values.
            self.assertEqual(ablation, expected_ablation)
            # Load the before/after step-43 segment values from the fixture.
            step43 = load_elliptic_step43(elliptic_path)
            # Require the stored segment values and stored step bounds to round-trip unchanged.
            self.assertEqual(
                step43["xgboost"]["a"],
                {
                    # Stored pre-step-43 PR-AUC value.
                    "before_pr_auc": 0.41,
                    # Stored post-step-43 PR-AUC value.
                    "after_pr_auc": 0.05,
                    # Stored pre-step-43 step bounds.
                    "before_steps": [35, 42],
                    # Stored post-step-43 step bounds.
                    "after_steps": [43, 49],
                },
            )
            # Require the logistic feature-set d sentinel values to round-trip unchanged.
            self.assertEqual(step43["logistic"]["d"]["before_pr_auc"], 0.47)
            # Require the post-step-43 sentinel value for the same cell to match.
            self.assertEqual(step43["logistic"]["d"]["after_pr_auc"], 0.085)
            # Load the audit status list from the fixture.
            audits = load_audit_statuses(audit_path)
            # Require exactly the seven stored statuses in the documented order.
            self.assertEqual(
                audits,
                [
                    # Audit 1 stored status.
                    ("Audit 1", "FAIL"),
                    # Audit 1b stored status.
                    ("Audit 1b", "PASS"),
                    # Audit 1c stored status.
                    ("Audit 1c", "FAIL"),
                    # Audit 2 stored status.
                    ("Audit 2", "PASS"),
                    # Audit 3 required stored status.
                    ("Audit 3 (required)", "FAIL"),
                    # Audit 3 exploratory stored status.
                    ("Audit 3 Model B (exploratory)", "PASS"),
                    # Hash guard stored status.
                    ("Hash guard", "PASS"),
                ],
            )

    # Verify a missing stored result file raises a clear FileNotFoundError.
    def test_missing_file_raises_clear_error(self):
        # Create a temporary directory for a guaranteed-missing path.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build a path that does not exist inside the temporary directory.
            missing = Path(temp_dir) / "does_not_exist.json"
            # Require the loader to fail loudly instead of plotting empty data.
            with self.assertRaises(FileNotFoundError) as caught:
                # Call the ablation loader on the missing path.
                load_elliptic_ablation(missing)
            # Require the error message to name the missing path for diagnosis.
            self.assertIn(str(missing), str(caught.exception))

    # Verify a missing stored key raises a clear KeyError naming the key and path.
    def test_missing_key_raises_clear_error(self):
        # Create a temporary directory for a fixture with one omitted key.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write a fixture missing the xgboost feature-set b pr_auc key.
            elliptic_path, _ = _write_fixture(root, omit_ablation_key=True)
            # Require the loader to fail loudly when a stored metric key is absent.
            with self.assertRaises(KeyError) as caught:
                # Call the ablation loader on the incomplete fixture.
                load_elliptic_ablation(elliptic_path)
            # Require the message to identify the missing key and source path.
            message = str(caught.exception)
            # Check the missing metric key appears in the error text.
            self.assertIn("pr_auc", message)
            # Check the source fixture filename appears in the error text.
            self.assertIn(elliptic_path.name, message)

    # Verify the script writes exactly three PNG files into a temporary output directory.
    def test_write_figures_writes_three_pngs_to_temp_dir(self):
        # Create one temporary directory for fixtures and another for figure output.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the fixture files and receive their paths.
            elliptic_path, audit_path = _write_fixture(root)
            # Choose a temporary output directory that does not exist yet.
            output_dir = root / "figures"
            # Generate all three figures from the fixture inputs.
            written = write_figures(elliptic_path, audit_path, output_dir)
            # Require exactly the three documented PNG names to be returned.
            self.assertEqual(
                sorted(path.name for path in written),
                [
                    # Elliptic ablation grouped-bar filename.
                    "fig1_elliptic_ablation.png",
                    # Elliptic step-43 before/after filename.
                    "fig2_elliptic_step43.png",
                    # Audit status grid filename.
                    "fig3_audit_status.png",
                ],
            )
            # Require each returned path to exist on disk.
            for path in written:
                # Check the generated file exists.
                self.assertTrue(path.is_file())
                # Check the generated PNG is non-empty.
                self.assertGreater(path.stat().st_size, 0)
                # Check the PNG magic bytes identify a real PNG file.
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


# Allow direct execution with unittest for the documented command.
if __name__ == "__main__":
    # Run the figure-generator contract tests.
    unittest.main()
