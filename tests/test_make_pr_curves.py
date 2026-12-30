# Purpose: Define the failing-first contract for A38 PR curve figure generation and PR/ROC aggregate JSON from stored test-window scores and frozen operating points.
# Inputs: Read-only models test-score NPZ archives, docs/complete-metrics-raw.json, and temporary output directories; no models/ or data/ files are written.
# Outputs: Unittest pass/fail results covering stored AP/AUC agreement, bounded JSON lists, one-shot overwrite refusal, forced PR-figure output, and new/old P6 filename state.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_make_pr_curves -v
# Used by: The prcurves-v1 figure-generation task and the repository test suite.

# Use json to read stored metrics and parse the generated aggregate curve JSON.
import json

# Use struct to read PNG dimensions and pHYs resolution from generated figure bytes.
import struct

# Use subprocess to exercise the real command-line one-shot overwrite guard.
import subprocess

# Use sys to invoke the running virtual-environment Python for the script subprocess.
import sys

# Use tempfile so tests never write into repository docs outputs.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use pathlib to resolve repository inputs and temporary output paths.
from pathlib import Path

# Use numpy to load stored test labels and scores from the NPZ archives.
import numpy as np

# Use sklearn average precision as the independent AP computation from stored scores.
from sklearn.metrics import average_precision_score

# Use sklearn ROC AUC as the independent AUC computation from stored scores.
from sklearn.metrics import roc_auc_score

# Import the generator functions and constants under test; this import is RED until scripts/make_pr_curves.py exists.
from scripts.make_pr_curves import (
    # Import constants so tests can assert the documented repository output paths.
    DEFAULT_OUTPUT_FIGURE,
    # Import the default JSON output path for path assertions.
    DEFAULT_OUTPUT_JSON,
    # Import the maximum curve-point limit required by the task.
    MAX_POINTS,
    # Import the payload builder that reads archives and stored metrics.
    build_curves_payload,
    # Import the JSON writer used to inspect the persisted aggregate structure.
    write_raw_json,
# End the imported generator symbols.
)

# Resolve the repository root from this test file for explicit path assertions.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Resolve the script path used by isolated subprocess one-shot guard tests.
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_pr_curves.py"

# Use only the accepted primary test-score archives, never secondary_vendor or sensitivity_c.
ARCHIVE_SPECS = {
    # Model A uses its three final test-score archives.
    "model_a": {
        # XGBoost archive for Model A.
        "xgboost": REPO_ROOT / "models" / "model_a" / "final_xgboost_test_scores.npz",
        # Logistic archive for Model A.
        "logistic": REPO_ROOT / "models" / "model_a" / "final_logistic_test_scores.npz",
        # Isolation Forest archive for Model A.
        "isolation_forest": REPO_ROOT / "models" / "model_a" / "if_final_test_scores.npz",
    # End the Model A archive mapping.
    },
    # Model B uses its three final test-score archives.
    "model_b": {
        # XGBoost archive for Model B.
        "xgboost": REPO_ROOT / "models" / "model_b" / "final_xgboost_test_scores.npz",
        # Logistic archive for Model B.
        "logistic": REPO_ROOT / "models" / "model_b" / "final_logistic_test_scores.npz",
        # Isolation Forest archive for Model B.
        "isolation_forest": REPO_ROOT / "models" / "model_b" / "if_final_test_scores.npz",
    # End the Model B archive mapping.
    },
    # IEEE-CIS uses only the primary test-score archives.
    "ieee_cis_primary": {
        # XGBoost archive for IEEE-CIS primary.
        "xgboost": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_xgboost.npz",
        # Logistic archive for IEEE-CIS primary.
        "logistic": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_logistic.npz",
        # Isolation Forest archive for IEEE-CIS primary.
        "isolation_forest": REPO_ROOT / "models" / "ieee_cis" / "primary" / "test_scores_isolation_forest.npz",
    # End the IEEE-CIS primary archive mapping.
    },
# End the accepted primary archive mapping.
}

# List estimator keys in the task's requested display order.
ESTIMATOR_ORDER = ("xgboost", "logistic", "isolation_forest")

# Load stored labels and scores from one NPZ archive without opening any other files.
def _load_labels_scores(path):
    # Open the NPZ archive read-only with pickle disabled because it stores plain arrays only.
    with np.load(path, allow_pickle=False) as archive:
        # Read the stored integer labels as a flat array.
        labels = np.asarray(archive["label"], dtype=np.int64).ravel()
        # Read the stored floating scores as a flat array.
        scores = np.asarray(archive["score"], dtype=np.float64).ravel()
    # Return the label and score arrays for independent metric computation.
    return labels, scores


# Walk a parsed JSON value and return the maximum list length found anywhere.
def _maximum_list_length(value):
    # Start with zero because non-list leaves contain no lists.
    maximum = 0
    # Measure this value directly when it is a list.
    if isinstance(value, list):
        # Include this list's own length in the maximum.
        maximum = len(value)
        # Also inspect every nested list element.
        for item in value:
            # Keep the largest nested list length discovered so far.
            maximum = max(maximum, _maximum_list_length(item))
    # Inspect nested list lengths when this value is a mapping.
    elif isinstance(value, dict):
        # Visit every mapping value for nested lists.
        for item in value.values():
            # Keep the largest nested list length discovered so far.
            maximum = max(maximum, _maximum_list_length(item))
    # Return the maximum list length across the traversed structure.
    return maximum


# Read PNG dimensions and pHYs resolution from generated PNG bytes.
def _png_metadata(path):
    # Read the generated PNG bytes once for signature and chunk parsing.
    payload = Path(path).read_bytes()
    # Require the standard PNG signature before parsing IHDR and pHYs chunks.
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        # Fail clearly when the generated output is not a real PNG file.
        raise ValueError(f"Not a PNG file: {path}")
    # Unpack the big-endian pixel width and height from the fixed IHDR bytes.
    width, height = struct.unpack(">II", payload[16:24])
    # Initialise horizontal pixels-per-metre to None until pHYs is found.
    x_ppm = None
    # Initialise vertical pixels-per-metre to None until pHYs is found.
    y_ppm = None
    # Start walking PNG chunks immediately after the fixed signature.
    offset = 8
    # Walk chunks until the pHYs chunk is reached or bytes end.
    while offset + 12 <= len(payload):
        # Read the chunk payload length from its big-endian length field.
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        # Read the four-byte chunk type marker.
        chunk_type = payload[offset + 4 : offset + 8]
        # Parse the resolution payload when this is the pHYs chunk.
        if chunk_type == b"pHYs":
            # Unpack horizontal and vertical pixels-per-metre plus the unit flag.
            x_ppm, y_ppm, _unit = struct.unpack(">IIB", payload[offset + 8 : offset + 17])
        # Advance past the chunk header, payload, and trailing CRC.
        offset += 12 + length
    # Convert horizontal pixels-per-metre to dots per inch when present.
    dpi_x = x_ppm * 0.0254 if x_ppm is not None else None
    # Convert vertical pixels-per-metre to dots per inch when present.
    dpi_y = y_ppm * 0.0254 if y_ppm is not None else None
    # Return pixel dimensions and both embedded resolutions.
    return width, height, dpi_x, dpi_y


# Cover stored-score metric parity, bounded JSON output, and the one-shot overwrite guard.
class MakePrCurvesTests(unittest.TestCase):
    # Build the production payload once for the metric and JSON structure checks.
    @classmethod
    # Define the class-level setup that caches stored metrics and the generated payload.
    def setUpClass(cls):
        # Read the stored complete metrics fixture independently in the test class.
        cls.stored_metrics = json.loads((REPO_ROOT / "docs" / "complete-metrics-raw.json").read_text(encoding="utf-8"))
        # Build the production aggregate payload once from the accepted primary archives.
        cls.payload = build_curves_payload()

    # Verify the generator defaults point inside the repository docs outputs.
    def test_default_output_paths_are_repo_docs(self):
        # Require the default JSON output to be docs/pr-curves-raw.json.
        self.assertEqual(Path(DEFAULT_OUTPUT_JSON).resolve(), (REPO_ROOT / "docs" / "pr-curves-raw.json").resolve())
        # Require the default figure output to be docs/figures/figP6_pr_curves.png.
        self.assertEqual(
            # Resolve the generator's default figure path.
            Path(DEFAULT_OUTPUT_FIGURE).resolve(),
            # Build the expected repository figure path.
            (REPO_ROOT / "docs" / "figures" / "figP6_pr_curves.png").resolve(),
        # Finish the figure-path equality assertion.
        )

    # Verify the new P6 PR-only figure exists in the repository and the old ROC filename is removed.
    def test_new_p6_figure_exists_and_old_filename_removed(self):
        # Build the repository path for the new PR-only P6 figure.
        new_figure = REPO_ROOT / "docs" / "figures" / "figP6_pr_curves.png"
        # Build the repository path for the retired PR/ROC P6 figure.
        old_figure = REPO_ROOT / "docs" / "figures" / "figP6_pr_roc_curves.png"
        # Require the new PR-only figure to exist on disk.
        self.assertTrue(new_figure.is_file())
        # Require the retired PR/ROC figure filename to be absent from the repository.
        self.assertFalse(old_figure.exists())

    # Verify average precision from stored scores equals stored pr_auc for every model/estimator.
    def test_average_precision_from_scores_matches_stored(self):
        # Check every accepted primary dataset and estimator combination.
        for dataset_key, estimator_paths in ARCHIVE_SPECS.items():
            # Walk estimators in the required display order.
            for estimator_key in ESTIMATOR_ORDER:
                # Load the stored labels and scores independently from the primary archive.
                labels, scores = _load_labels_scores(estimator_paths[estimator_key])
                # Compute average precision directly from the stored labels and scores.
                computed_ap = float(average_precision_score(labels, scores))
                # Read the stored PR-AUC value from complete-metrics-raw.json.
                stored_ap = float(self.stored_metrics[dataset_key][estimator_key]["pr_auc"])
                # Require independent computed AP to match the stored value within 1e-6.
                self.assertLessEqual(abs(computed_ap - stored_ap), 1e-6, f"{dataset_key}/{estimator_key}")
                # Read the AP that the production payload records for the PR curve.
                payload_ap = float(
                    # Read the production AP value nested under the PR curve record.
                    self.payload["datasets"][dataset_key]["estimators"][estimator_key]["pr_curve"]["average_precision"]
                # Finish the production AP extraction.
                )
                # Require the production payload AP to match the stored value within 1e-6.
                self.assertLessEqual(abs(payload_ap - stored_ap), 1e-6, f"payload {dataset_key}/{estimator_key}")

    # Verify ROC AUC from stored scores equals stored roc_auc for every model/estimator.
    def test_roc_auc_from_scores_matches_stored(self):
        # Check every accepted primary dataset and estimator combination.
        for dataset_key, estimator_paths in ARCHIVE_SPECS.items():
            # Walk estimators in the required display order.
            for estimator_key in ESTIMATOR_ORDER:
                # Load the stored labels and scores independently from the primary archive.
                labels, scores = _load_labels_scores(estimator_paths[estimator_key])
                # Compute ROC AUC directly from the stored labels and scores.
                computed_auc = float(roc_auc_score(labels, scores))
                # Read the stored ROC-AUC value from complete-metrics-raw.json.
                stored_auc = float(self.stored_metrics[dataset_key][estimator_key]["roc_auc"])
                # Require independent computed AUC to match the stored value within 1e-6.
                self.assertLessEqual(abs(computed_auc - stored_auc), 1e-6, f"{dataset_key}/{estimator_key}")
                # Read the AUC that the production payload records for the ROC curve.
                payload_auc = float(
                    # Read the production AUC value nested under the ROC curve record.
                    self.payload["datasets"][dataset_key]["estimators"][estimator_key]["roc_curve"]["roc_auc"]
                # Finish the production AUC extraction.
                )
                # Require the production payload AUC to match the stored value within 1e-6.
                self.assertLessEqual(abs(payload_auc - stored_auc), 1e-6, f"payload {dataset_key}/{estimator_key}")

    # Verify the persisted aggregate JSON contains no list longer than 200 entries.
    def test_output_json_has_no_list_longer_than_200(self):
        # Require the documented maximum point limit to equal the task's 200-point cap.
        self.assertEqual(MAX_POINTS, 200)
        # Create a disposable directory for the persisted JSON structure check.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_path = Path(temp_dir) / "pr-curves-raw.json"
            # Persist the production payload through the production JSON writer.
            write_raw_json(self.payload, output_path)
            # Parse the persisted JSON back to verify its actual serialized structure.
            parsed = json.loads(output_path.read_text(encoding="utf-8"))
            # Compute the longest list length anywhere in the persisted JSON.
            maximum_length = _maximum_list_length(parsed)
            # Require every nested list to contain at most 200 entries.
            self.assertLessEqual(maximum_length, 200)
            # Require at least one curve list to exist rather than an empty JSON file.
            self.assertGreater(maximum_length, 0)
            # Require every curve x/y list to respect the 200-point cap.
            for dataset_key, estimator_paths in ARCHIVE_SPECS.items():
                # Walk estimators in the required display order.
                for estimator_key in ESTIMATOR_ORDER:
                    # Read the stored PR curve record for this dataset/estimator.
                    pr_curve = parsed["datasets"][dataset_key]["estimators"][estimator_key]["pr_curve"]
                    # Read the stored ROC curve record for this dataset/estimator.
                    roc_curve = parsed["datasets"][dataset_key]["estimators"][estimator_key]["roc_curve"]
                    # Require the PR x and y point arrays to exist and stay under the cap.
                    self.assertLessEqual(len(pr_curve["x"]), 200)
                    # Require the PR y array to stay under the cap as well.
                    self.assertLessEqual(len(pr_curve["y"]), 200)
                    # Require the ROC x array to stay under the cap.
                    self.assertLessEqual(len(roc_curve["x"]), 200)
                    # Require the ROC y array to stay under the cap.
                    self.assertLessEqual(len(roc_curve["y"]), 200)

    # Verify the script refuses to overwrite either existing output without --force.
    def test_script_refuses_overwrite_without_force(self):
        # Check refusal when only the JSON output already exists.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_json = Path(temp_dir) / "pr-curves-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP6_pr_curves.png"
            # Write a sentinel JSON payload that must remain untouched.
            sentinel = b"existing-json-sentinel"
            # Create the existing JSON output before running the script.
            output_json.write_bytes(sentinel)
            # Invoke the script without --force and expect a nonzero refusal exit.
            result = subprocess.run(
                # Pass both temporary output paths and omit --force to trigger the guard.
                [sys.executable, str(SCRIPT_PATH), "--output-json", str(output_json), "--output-figure", str(output_figure)],
                # Run from the repository root so relative imports resolve.
                cwd=str(REPO_ROOT),
                # Capture output so the test can assert the --force hint.
                capture_output=True,
                # Decode captured output as text for readable assertions.
                text=True,
            # Finish the subprocess call.
            )
            # Require the guard to refuse the run with a nonzero exit code.
            self.assertNotEqual(result.returncode, 0)
            # Require the existing JSON output to remain byte-identical.
            self.assertEqual(output_json.read_bytes(), sentinel)
            # Require the guard to avoid creating the missing figure output.
            self.assertFalse(output_figure.exists())
            # Require the error text to mention --force so users know how to overwrite.
            self.assertIn("--force", result.stdout + result.stderr)
        # Check refusal when only the figure output already exists.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_json = Path(temp_dir) / "pr-curves-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP6_pr_curves.png"
            # Write a sentinel PNG payload that must remain untouched.
            sentinel = b"existing-png-sentinel"
            # Create the existing figure output before running the script.
            output_figure.write_bytes(sentinel)
            # Invoke the script without --force and expect a nonzero refusal exit.
            result = subprocess.run(
                # Pass both temporary output paths and omit --force to trigger the guard.
                [sys.executable, str(SCRIPT_PATH), "--output-json", str(output_json), "--output-figure", str(output_figure)],
                # Run from the repository root so relative imports resolve.
                cwd=str(REPO_ROOT),
                # Capture output so the test can assert the --force hint.
                capture_output=True,
                # Decode captured output as text for readable assertions.
                text=True,
            # Finish the subprocess call.
            )
            # Require the guard to refuse the run with a nonzero exit code.
            self.assertNotEqual(result.returncode, 0)
            # Require the existing figure output to remain byte-identical.
            self.assertEqual(output_figure.read_bytes(), sentinel)
            # Require the guard to avoid creating the missing JSON output.
            self.assertFalse(output_json.exists())
            # Require the error text to mention --force so users know how to overwrite.
            self.assertIn("--force", result.stdout + result.stderr)

    # Verify --force writes the aggregate JSON and a 7.0-inch-wide 200 dpi PNG.
    def test_force_writes_outputs_and_figure_width(self):
        # Create a disposable directory for the forced end-to-end CLI run.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_json = Path(temp_dir) / "pr-curves-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP6_pr_curves.png"
            # Pre-create sentinel files to prove --force overwrites both outputs.
            output_json.write_bytes(b"old-json")
            # Pre-create the figure sentinel as well.
            output_figure.write_bytes(b"old-png")
            # Invoke the script with --force and expected success.
            result = subprocess.run(
                # Build the CLI argument list with --force to allow overwriting sentinels.
                [
                    # Use the active virtual-environment Python interpreter.
                    sys.executable,
                    # Run the generator script under test.
                    str(SCRIPT_PATH),
                    # Override the JSON output to the temporary path.
                    "--output-json",
                    # Provide the temporary JSON path value.
                    str(output_json),
                    # Override the figure output to the temporary path.
                    "--output-figure",
                    # Provide the temporary PNG path value.
                    str(output_figure),
                    # Permit overwriting the pre-created sentinel outputs.
                    "--force",
                # Finish the CLI argument list.
                ],
                # Run from the repository root so repository-relative inputs resolve.
                cwd=str(REPO_ROOT),
                # Capture output so failures show the script error text.
                capture_output=True,
                # Decode captured output as text for readable assertions.
                text=True,
            # Finish the subprocess call.
            )
            # Require the forced run to exit successfully.
            self.assertEqual(result.returncode, 0, result.stderr)
            # Require both output files to exist after the forced run.
            self.assertTrue(output_json.is_file())
            # Require the generated figure file to exist as well.
            self.assertTrue(output_figure.is_file())
            # Parse the generated JSON to verify it is valid UTF-8 JSON.
            generated = json.loads(output_json.read_text(encoding="utf-8"))
            # Require the generated JSON to retain the maximum-point metadata.
            self.assertEqual(generated["max_points"], 200)
            # Read generated PNG dimensions and pHYs resolution.
            width_px, height_px, dpi_x, dpi_y = _png_metadata(output_figure)
            # Require positive PNG pixel dimensions.
            self.assertGreater(width_px, 0)
            # Require positive PNG pixel height.
            self.assertGreater(height_px, 0)
            # Require a stored horizontal resolution rather than an assumed default.
            self.assertIsNotNone(dpi_x)
            # Require a stored vertical resolution.
            self.assertIsNotNone(dpi_y)
            # Require the figure to be saved at 200 dpi horizontally.
            self.assertAlmostEqual(dpi_x, 200.0, delta=0.05)
            # Require the figure to be saved at 200 dpi vertically.
            self.assertAlmostEqual(dpi_y, 200.0, delta=0.05)
            # Compute the saved figure width in inches from pixels and embedded dpi.
            width_in = width_px / dpi_x
            # Require the paper figure width to be 7.0 inches within PNG rounding tolerance.
            self.assertAlmostEqual(width_in, 7.0, delta=0.01)


# Allow direct execution with unittest for the documented command.
if __name__ == "__main__":
    # Run the PR/ROC curve contract tests.
    unittest.main()
