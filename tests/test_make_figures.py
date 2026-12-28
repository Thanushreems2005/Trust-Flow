# Purpose: Define the failing-first contract for the A30/A32/A33 paper-figure generator that reads stored aggregate result files only.
# Inputs: Small temporary JSON fixtures written inside tests; no model, data, or raw row files are read.
# Outputs: Unittest pass/fail results for stored-value loading, split-window reading, print-size dimensions, marker wording, missing file/key errors, and five PNG outputs in a temp directory.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_make_figures -v
# Used by: The A30/A32/A33 figure-generation steps and the full repository test suite.

# Use json to write compact temporary fixture files.
import json

# Use struct to read PNG width and height from the IHDR header without extra dependencies.
import struct

# Use tempfile to keep all fixture and PNG writes outside the repository.
import tempfile

# Use unittest for the repository test style.
import unittest

# Use pathlib to build and inspect temporary paths.
from pathlib import Path

# Import the loader and writer under test; this import fails RED before scripts/make_figures.py exists.
from scripts.make_figures import (
    # Import the figure 1 title constant so the label wording can be asserted.
    FIG1_TITLE,
    # Import the Kafka side-box wording constant so the required A32 label can be asserted.
    FIG4_KAFKA_SIDE_BOX,
    # Import the merged request-guards label constant so the required A33 wording can be asserted.
    FIG4_REQUEST_GUARDS_LABEL,
    # Import the figure 5 title constant so the required A32 wording can be asserted.
    FIG5_TITLE,
    # Import the figure 5 marker label suffix constant so the required shift wording can be asserted.
    FIG5_ELLIPTIC_MARKER_LABEL,
    # Import the figure 5 history footnote constant so the moved phrase can be asserted.
    FIG5_HISTORY_NOTE,
    # Import the figure 5 footnote constant so the required Model B validation note can be asserted.
    FIG5_FOOTNOTE,
    # Import the count helper that counts PASS and FAIL stored rows.
    count_status_rows,
    # Import the marker-label formatter so the stored step value can be asserted.
    format_elliptic_marker_label,
    # Load the Elliptic ablation PR-AUC values from a stored JSON path.
    load_elliptic_ablation,
    # Load the Elliptic before/after step-43 segment values from a stored JSON path.
    load_elliptic_step43,
    # Load the stored audit statuses from a raw audit JSON path.
    load_audit_statuses,
    # Load stored pass/fail row counts for audits that have row lists.
    load_audit_counts,
    # Load all three figure 5 split-window definitions from stored files.
    load_split_windows,
    # Write the five figure PNGs from stored JSON paths into an output directory.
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
        # Store sentinel Elliptic split definitions for the figure 5 window reader.
        "splits": {
            # Store a distinct sentinel train range in stored split format.
            "train": {"steps": [31, 34]},
            # Store a distinct sentinel validation range in stored split format.
            "validation": {"steps": [35, 37]},
            # Store a distinct sentinel test range in stored split format.
            "test": {"steps": [38, 45]},
            # Store exploratory segment ranges so the step-43 marker is read from stored data.
            "exploratory": {
                # Store the pre-marker exploratory segment.
                "steps_35_42": {"steps": [38, 41]},
                # Store the post-marker exploratory segment whose first step defines the marker.
                "steps_43_49": {"steps": [42, 45]},
            },
        },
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
        "audit_1b": {
            # Store the Audit 1b overall status read by the status loader.
            "status": "PASS",
            # Store three passing Audit 1b rows for the count helper.
            "estimators": {
                # First stored Audit 1b row passes.
                "row_pass_c": {"status": "PASS"},
                # Second stored Audit 1b row passes.
                "row_pass_d": {"status": "PASS"},
                # Third stored Audit 1b row passes.
                "row_pass_e": {"status": "PASS"},
            },
        },
        # Store the Audit 1c status nested under its raw key.
        "audit_1c": {"status": "FAIL"},
        # Store the Audit 1a row list counted for the Audit 1 cell.
        "audit_1a": {
            # Store Audit 1a rows as a mapping keyed by row identifier.
            "estimators": {
                # First stored Audit 1a row passes.
                "row_pass_a": {"status": "PASS"},
                # Second stored Audit 1a row passes.
                "row_pass_b": {"status": "PASS"},
                # Third stored Audit 1a row fails.
                "row_fail_a": {"status": "FAIL"},
            }
        },
        # Store the Audit 2 row list counted for the Audit 2 cell.
        "audit2": {
            # Store Audit 2 rows as a mapping keyed by row identifier.
            "estimators": {
                # First stored Audit 2 row passes.
                "row_pass_f": {"status": "PASS"},
                # Second stored Audit 2 row fails.
                "row_fail_b": {"status": "FAIL"},
                # Third stored Audit 2 row fails.
                "row_fail_c": {"status": "FAIL"},
            }
        },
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


# Write small stored-style model result fixtures whose window values are unique sentinels.
def _write_window_fixtures(root):
    # Store the PaySim Model A window keys used by the figure 5 reader.
    model_a_fixture = {
        # Store a sentinel train window.
        "train_steps": [2, 4],
        # Store a sentinel validation window.
        "validation_steps": [5, 7],
        # Store a sentinel test window.
        "test_steps": [8, 10],
    }
    # Write the Model A result fixture as UTF-8 JSON on disk.
    model_a_path = root / "model_a_results_fixture.json"
    # Encode the PaySim fixture without touching the repository models directory.
    model_a_path.write_text(json.dumps(model_a_fixture), encoding="utf-8")
    # Store the Model B training and test window keys used by the figure 5 reader.
    model_b_fixture = {
        # Store a sentinel training window that matches the stored validation window.
        "train_steps": [21, 25],
        # Store a sentinel test window.
        "test_steps": [26, 30],
    }
    # Write the Model B result fixture into the temporary directory.
    model_b_path = root / "model_b_results_fixture.json"
    # Encode the Model B fixture as UTF-8 JSON on disk.
    model_b_path.write_text(json.dumps(model_b_fixture), encoding="utf-8")
    # Store the Model B IF metadata keys used for history and consistency checks.
    model_b_if_fixture = {
        # Store a sentinel history window.
        "history_steps": [11, 20],
        # Store the stored validation window equal to the Model B training window.
        "validation_steps": [21, 25],
        # Store the stored IF test window equal to the Model B test window.
        "test_steps": [26, 30],
    }
    # Write the Model B IF result fixture into the temporary directory.
    model_b_if_path = root / "model_b_if_results_fixture.json"
    # Encode the Model B IF fixture as UTF-8 JSON on disk.
    model_b_if_path.write_text(json.dumps(model_b_if_fixture), encoding="utf-8")
    # Return all three temporary fixture paths to the test.
    return model_a_path, model_b_path, model_b_if_path


# Read PNG pixel dimensions from the standard 24-byte PNG signature and IHDR header.
def _png_dimensions(path):
    # Read only the fixed header bytes needed to locate the stored pixel dimensions.
    header = Path(path).read_bytes()[:24]
    # Require the PNG signature before interpreting the IHDR bytes.
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        # Raise a clear error when a generated output is not a PNG file.
        raise ValueError(f"Not a PNG file: {path}")
    # Unpack big-endian width and height from the IHDR chunk.
    width, height = struct.unpack(">II", header[16:24])
    # Return the pixel dimensions for the print-size assertions.
    return width, height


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
                    # Audit 1 stored status with the row-list label.
                    ("Audit 1 (1a)", "FAIL"),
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
            # Require stored pass/fail row counts for only the audits that have row lists.
            self.assertEqual(
                load_audit_counts(audit_path),
                {
                    # Audit 1 counts its ten-style row list under audit_1a.
                    "Audit 1 (1a)": {"pass": 2, "fail": 1},
                    # Audit 1b counts its estimator row list.
                    "Audit 1b": {"pass": 3, "fail": 0},
                    # Audit 2 counts its estimator row list.
                    "Audit 2": {"pass": 1, "fail": 2},
                },
            )

    # Verify the count helper reads statuses from a small temporary JSON fixture.
    def test_count_status_rows_reads_temp_fixture(self):
        # Create a temporary directory for the count fixture.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Choose a small fixture file path outside the repository.
            fixture_path = root / "count_rows_fixture.json"
            # Build a list of stored rows with known PASS and FAIL counts.
            fixture = {
                # Store four row records with a mix of statuses.
                "rows": [
                    # First row passes.
                    {"status": "PASS"},
                    # Second row fails.
                    {"status": "FAIL"},
                    # Third row fails.
                    {"status": "FAIL"},
                    # Fourth row passes.
                    {"status": "PASS"},
                ]
            }
            # Write the fixture as UTF-8 JSON on disk.
            fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
            # Read the fixture back from disk to mimic stored-result loading.
            stored = json.loads(fixture_path.read_text(encoding="utf-8"))
            # Require the helper to return exactly the fixture PASS and FAIL counts.
            self.assertEqual(count_status_rows(stored["rows"], fixture_path), {"pass": 2, "fail": 2})

    # Verify the split-window reader returns exactly the temporary fixture values.
    def test_window_reader_equals_temp_fixture(self):
        # Create a temporary directory for the window fixture files.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the sentinel Elliptic fixture that includes stored-style splits.
            elliptic_path, _ = _write_fixture(root)
            # Write the three sentinel model result fixtures.
            model_a_path, model_b_path, model_b_if_path = _write_window_fixtures(root)
            # Read every displayed split range from the temporary stored-style files.
            windows = load_split_windows(
                model_a_path,
                model_b_path,
                model_b_if_path,
                elliptic_path,
            )
            # Require exact round-trip equality with the unique fixture values.
            self.assertEqual(
                windows,
                {
                    # Check every PaySim range read from the Model A fixture.
                    "PaySim": {
                        "train": (2, 4),
                        "validation": (5, 7),
                        "test": (8, 10),
                        "marker_step": None,
                    },
                    # Check every synthetic ATO range read from the Model B fixtures.
                    "Synthetic ATO": {
                        "history": (11, 20),
                        "train": (21, 25),
                        "validation": (21, 25),
                        "test": (26, 30),
                        "marker_step": None,
                    },
                    # Check every Elliptic range and marker read from the Elliptic fixture.
                    "Elliptic": {
                        "train": (31, 34),
                        "validation": (35, 37),
                        "test": (38, 45),
                        "marker_step": 42,
                    },
                },
            )

    # Verify the Elliptic marker label includes the marker step read from the stored fixture.
    def test_elliptic_marker_label_contains_stored_step(self):
        # Create a temporary directory for the stored-style fixture files.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the sentinel Elliptic fixture including its stored exploratory bounds.
            elliptic_path, _ = _write_fixture(root)
            # Write the three sentinel model result fixtures.
            model_a_path, model_b_path, model_b_if_path = _write_window_fixtures(root)
            # Read the split windows so the marker value comes from the stored fixture.
            windows = load_split_windows(
                model_a_path,
                model_b_path,
                model_b_if_path,
                elliptic_path,
            )
            # Read the stored Elliptic marker step produced by the fixture.
            marker_step = windows["Elliptic"]["marker_step"]
            # Format the marker label using the code-read stored marker step.
            label = format_elliptic_marker_label(marker_step)
            # Require the label to contain the stored marker number.
            self.assertIn(str(marker_step), label)
            # Require the complete required marker wording using the stored value.
            self.assertEqual(label, f"step {marker_step}: consistent with a shift")

    # Verify figure 4 is landscape and both A33 figures fit within 7.2 inches at 200 dpi.
    def test_fig4_fig5_print_size_constraints(self):
        # Create one temporary directory for fixtures and another for figure output.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the fixture files and receive their paths.
            elliptic_path, audit_path = _write_fixture(root)
            # Write the three window fixtures needed by the figure 5 reader.
            model_a_path, model_b_path, model_b_if_path = _write_window_fixtures(root)
            # Choose a temporary output directory that does not exist yet.
            output_dir = root / "figures"
            # Generate all five figures from the fixture inputs.
            written = write_figures(
                elliptic_path,
                audit_path,
                output_dir,
                model_a_results=model_a_path,
                model_b_results=model_b_path,
                model_b_if_results=model_b_if_path,
            )
            # Index the generated outputs by filename for targeted dimension checks.
            by_name = {path.name: path for path in written}
            # Read the generated figure 4 pixel dimensions.
            fig4_width, fig4_height = _png_dimensions(by_name["fig4_architecture.png"])
            # Read the generated figure 5 pixel dimensions.
            fig5_width, _fig5_height = _png_dimensions(by_name["fig5_split_timeline.png"])
            # Require figure 4 to be landscape with a width/height ratio of at least 1.8.
            self.assertGreaterEqual(fig4_width / fig4_height, 1.8)
            # Compute the maximum allowed pixel width at 7.2 inches and 200 dpi.
            max_width_px = round(7.2 * 200)
            # Require figure 4 to fit the maximum print width.
            self.assertLessEqual(fig4_width, max_width_px)
            # Require figure 5 to fit the maximum print width.
            self.assertLessEqual(fig5_width, max_width_px)

    # Verify the figure 4 and figure 5 required wording constants.
    def test_fig4_fig5_wording_contracts(self):
        # Require the Kafka side box to carry the exact requested phrase.
        self.assertEqual(
            FIG4_KAFKA_SIDE_BOX.replace("\n", " "),
            "Kafka streaming demo path (separate scorer)",
        )
        # Require the merged request-guards box wording after collapsing line wraps.
        self.assertEqual(
            FIG4_REQUEST_GUARDS_LABEL.replace("\n", " "),
            "Request guards: API key (if set), contract validation, sequence guard",
        )
        # Require the exact figure 5 title from the A32 request.
        self.assertEqual(FIG5_TITLE, "Chronological train/validation/test split")
        # Require the Elliptic marker label wording suffix.
        self.assertEqual(FIG5_ELLIPTIC_MARKER_LABEL, "consistent with a shift")
        # Require the moved history note wording.
        self.assertEqual(FIG5_HISTORY_NOTE, "feature history only, no fraud labels used")
        # Require the synthetic ATO footnote wording and source reference.
        self.assertEqual(
            FIG5_FOOTNOTE,
            "Model B trains on the generated validation window (docs/model-results.md:41-42)",
        )
        # Require the figure 5 title and labels not to use the forbidden leakage phrase.
        self.assertNotIn("no leakage", FIG5_TITLE.lower())

    # Verify the figure 1 title wording omits A19 and matches the requested title.
    def test_fig1_title_has_no_a19(self):
        # Require the figure 1 title label to contain no A19 abbreviation.
        self.assertNotIn("A19", FIG1_TITLE)
        # Require the exact requested figure 1 title text.
        self.assertEqual(FIG1_TITLE, "Elliptic test PR-AUC by feature set")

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

    # Verify the script writes exactly five PNG files into a temporary output directory.
    def test_write_figures_writes_five_pngs_to_temp_dir(self):
        # Create one temporary directory for fixtures and another for figure output.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary root path.
            root = Path(temp_dir)
            # Write the fixture files and receive their paths.
            elliptic_path, audit_path = _write_fixture(root)
            # Write the three window fixtures needed by the figure 5 reader.
            model_a_path, model_b_path, model_b_if_path = _write_window_fixtures(root)
            # Choose a temporary output directory that does not exist yet.
            output_dir = root / "figures"
            # Generate all five figures from the fixture inputs.
            written = write_figures(
                elliptic_path,
                audit_path,
                output_dir,
                model_a_results=model_a_path,
                model_b_results=model_b_path,
                model_b_if_results=model_b_if_path,
            )
            # Require exactly the five documented PNG names to be returned.
            self.assertEqual(
                sorted(path.name for path in written),
                [
                    # Elliptic ablation grouped-bar filename.
                    "fig1_elliptic_ablation.png",
                    # Elliptic step-43 before/after filename.
                    "fig2_elliptic_step43.png",
                    # Audit status grid filename.
                    "fig3_audit_status.png",
                    # Verified architecture diagram filename.
                    "fig4_architecture.png",
                    # Stored split-window timeline filename.
                    "fig5_split_timeline.png",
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
