# Purpose: Define the failing-first contract for P7 threshold-sweep and calibration-check generation from stored test-window scores.
# Inputs: Accepted primary test-score NPZ archives, docs/complete-metrics-raw.json, and temporary output directories; no models/ or data/ files are written.
# Outputs: Unittest pass/fail results covering frozen-threshold precision/recall agreement, bounded JSON lists, the one-shot overwrite guard, and forced figure output.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_make_threshold_calibration -v
# Used by: The thresh-v1 figure-generation task and the repository test suite.

# Use json to read stored metrics and parse the generated aggregate JSON.
import json

# Use math to detect the stored NaN precision convention for an all-negative prediction set.
import math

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

# Import the generator functions and constants under test; this import is RED until scripts/make_threshold_calibration.py exists.
from scripts.make_threshold_calibration import (
    # Import the calibration bin count so tests can assert the required 10 quantile bins.
    CALIBRATION_BINS,
    # Import the default JSON output path for path assertions.
    DEFAULT_OUTPUT_FIGURE,
    # Import the default figure output path for path assertions.
    DEFAULT_OUTPUT_JSON,
    # Import the maximum curve-point limit required by the task.
    MAX_POINTS,
    # Import the payload builder that reads accepted archives and stored metrics.
    build_threshold_payload,
    # Import the JSON writer used to inspect the persisted aggregate structure.
    write_raw_json,
# End the imported generator symbols.
)

# Resolve the repository root from this test file for explicit path assertions.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Resolve the script path used by isolated subprocess one-shot guard tests.
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_threshold_calibration.py"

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

# List the final estimator chosen for each dataset column in the P7 figure.
FINAL_ESTIMATORS = {
    # Model A uses its XGBoost estimator.
    "model_a": "xgboost",
    # Model B uses its logistic estimator.
    "model_b": "logistic",
    # IEEE-CIS uses its logistic estimator.
    "ieee_cis_primary": "logistic",
# End the final-estimator mapping.
}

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


# Compute precision, recall, and F1 directly at one threshold using the stored-score convention.
def _metrics_at_threshold(labels, scores, threshold):
    # Flag every stored score at or above the threshold as a positive prediction.
    predicted = scores >= threshold
    # Count true positives from stored labels and thresholded scores.
    tp = int(np.sum(predicted & (labels == 1)))
    # Count false positives from stored labels and thresholded scores.
    fp = int(np.sum(predicted & (labels == 0)))
    # Count false negatives from stored labels and thresholded scores.
    fn = int(np.sum((~predicted) & (labels == 1)))
    # Map an empty predicted-positive set to 0.0 precision instead of NaN.
    precision = float(tp) / float(tp + fp) if (tp + fp) else 0.0
    # Map an empty positive-label set to 0.0 recall for completeness.
    recall = float(tp) / float(tp + fn) if (tp + fn) else 0.0
    # Compute F1 from stored counts and map an undefined denominator to 0.0.
    f1 = (2.0 * float(tp)) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # Return the three scalar metrics for exact stored-value comparison.
    return precision, recall, f1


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


# Cover frozen-threshold metric parity, bounded JSON output, and the one-shot overwrite guard.
class MakeThresholdCalibrationTests(unittest.TestCase):
    # Build the production payload once for the metric and JSON structure checks.
    @classmethod
    # Define the class-level setup that caches stored metrics and the generated payload.
    def setUpClass(cls):
        # Read the stored complete metrics fixture independently in the test class.
        cls.stored_metrics = json.loads((REPO_ROOT / "docs" / "complete-metrics-raw.json").read_text(encoding="utf-8"))
        # Build the production aggregate payload once from the accepted primary archives.
        cls.payload = build_threshold_payload()

    # Verify the generator defaults point inside the repository docs outputs.
    def test_default_output_paths_are_repo_docs(self):
        # Require the default JSON output to be docs/threshold-calibration-raw.json.
        self.assertEqual(
            # Resolve the generator's default JSON path.
            Path(DEFAULT_OUTPUT_JSON).resolve(),
            # Build the expected repository JSON path.
            (REPO_ROOT / "docs" / "threshold-calibration-raw.json").resolve(),
        # Finish the JSON-path equality assertion.
        )
        # Require the default figure output to be docs/figures/figP7_threshold_calibration.png.
        self.assertEqual(
            # Resolve the generator's default figure path.
            Path(DEFAULT_OUTPUT_FIGURE).resolve(),
            # Build the expected repository figure path.
            (REPO_ROOT / "docs" / "figures" / "figP7_threshold_calibration.png").resolve(),
        # Finish the figure-path equality assertion.
        )

    # Verify sweep precision/recall at every stored frozen threshold equals stored complete-metrics values.
    def test_frozen_threshold_precision_recall_matches_stored(self):
        # Check every accepted primary dataset and estimator combination.
        for dataset_key, estimator_paths in ARCHIVE_SPECS.items():
            # Walk estimators in the required display order.
            for estimator_key in ESTIMATOR_ORDER:
                # Read the stored complete-metrics record for this dataset and estimator.
                stored = self.stored_metrics[dataset_key][estimator_key]
                # Load stored labels and scores independently from the accepted primary archive.
                labels, scores = _load_labels_scores(estimator_paths[estimator_key])
                # Read the stored frozen threshold value from complete-metrics-raw.json.
                threshold = float(stored["threshold"])
                # Compute precision, recall, and F1 directly from stored scores at the frozen threshold.
                computed_precision, computed_recall, computed_f1 = _metrics_at_threshold(labels, scores, threshold)
                # Read the stored reference precision value.
                stored_precision = float(stored["precision"])
                # Use 0.0 when stored precision is NaN because no row was flagged at the frozen threshold.
                expected_precision = 0.0 if math.isnan(stored_precision) else stored_precision
                # Require direct stored-score precision to match the stored reference within 1e-6.
                self.assertLessEqual(abs(computed_precision - expected_precision), 1e-6, f"{dataset_key}/{estimator_key}")
                # Read the stored reference recall value.
                stored_recall = float(stored["recall"])
                # Require direct stored-score recall to match the stored reference within 1e-6.
                self.assertLessEqual(abs(computed_recall - stored_recall), 1e-6, f"{dataset_key}/{estimator_key}")
                # Read the stored reference F1 value for the row-1 metric check.
                stored_f1 = float(stored["f1"])
                # Require direct stored-score F1 to match the stored reference within 1e-6.
                self.assertLessEqual(abs(computed_f1 - stored_f1), 1e-6, f"{dataset_key}/{estimator_key}")
                # Read the production threshold sweep record for this estimator.
                sweep = self.payload["datasets"][dataset_key]["estimators"][estimator_key]["threshold_sweep"]
                # Read the persisted thresholds from the sweep.
                sweep_thresholds = sweep["thresholds"]
                # Locate the frozen threshold entry exactly in the persisted sweep.
                matching_indices = [
                    # Select each sweep index whose threshold matches the stored value.
                    index
                    # Enumerate the sweep thresholds for lookup.
                    for index, value in enumerate(sweep_thresholds)
                    # Accept exact or tiny round-trip differences around the stored threshold.
                    if abs(float(value) - threshold) <= 1e-12
                # Close the matching-index list comprehension.
                ]
                # Require exactly one sweep point at the stored frozen threshold.
                self.assertEqual(len(matching_indices), 1, f"{dataset_key}/{estimator_key}")
                # Read the matching sweep index.
                frozen_index = matching_indices[0]
                # Read precision from the sweep at the frozen threshold.
                sweep_precision = float(sweep["precision"][frozen_index])
                # Require sweep precision to match the stored reference within 1e-6.
                self.assertLessEqual(abs(sweep_precision - expected_precision), 1e-6, f"sweep {dataset_key}/{estimator_key}")
                # Read recall from the sweep at the frozen threshold.
                sweep_recall = float(sweep["recall"][frozen_index])
                # Require sweep recall to match the stored reference within 1e-6.
                self.assertLessEqual(abs(sweep_recall - stored_recall), 1e-6, f"sweep {dataset_key}/{estimator_key}")
                # Read F1 from the sweep at the frozen threshold.
                sweep_f1 = float(sweep["f1"][frozen_index])
                # Require sweep F1 to match the stored reference within 1e-6.
                self.assertLessEqual(abs(sweep_f1 - stored_f1), 1e-6, f"sweep {dataset_key}/{estimator_key}")

    # Verify the persisted aggregate JSON contains no list longer than 200 entries.
    def test_output_json_has_no_list_longer_than_200(self):
        # Require the documented maximum point limit to equal the task's 200-point cap.
        self.assertEqual(MAX_POINTS, 200)
        # Require the documented calibration bin count to equal the task's 10 quantile bins.
        self.assertEqual(CALIBRATION_BINS, 10)
        # Create a disposable directory for the persisted JSON structure check.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_path = Path(temp_dir) / "threshold-calibration-raw.json"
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
            # Require the JSON note to state that scores are not calibrated probabilities.
            self.assertIn("not calibrated", parsed["interpretation_note"].lower())
            # Check every accepted dataset and estimator for bounded list sizes.
            for dataset_key, estimator_paths in ARCHIVE_SPECS.items():
                # Walk estimators in the required display order.
                for estimator_key in ESTIMATOR_ORDER:
                    # Read the stored estimator record for this dataset and estimator.
                    record = parsed["datasets"][dataset_key]["estimators"][estimator_key]
                    # Read the threshold sweep record.
                    sweep = record["threshold_sweep"]
                    # Require the sweep thresholds list to respect the 200-point cap.
                    self.assertLessEqual(len(sweep["thresholds"]), 200)
                    # Require the sweep precision list to match the threshold list length.
                    self.assertEqual(len(sweep["precision"]), len(sweep["thresholds"]))
                    # Require the sweep recall list to match the threshold list length.
                    self.assertEqual(len(sweep["recall"]), len(sweep["thresholds"]))
                    # Require the sweep F1 list to match the threshold list length.
                    self.assertEqual(len(sweep["f1"]), len(sweep["thresholds"]))
                    # Read the quantile-bin calibration-check record.
                    calibration = record["calibration_curve"]
                    # Require exactly 10 calibration quantile bins.
                    self.assertEqual(len(calibration["x"]), CALIBRATION_BINS)
                    # Require one observed-rate value per calibration bin.
                    self.assertEqual(len(calibration["y"]), CALIBRATION_BINS)
                    # Require one row-count value per calibration bin.
                    self.assertEqual(len(calibration["bin_rows"]), CALIBRATION_BINS)
                    # Require the calibration bin row counts to sum to the dataset rows.
                    self.assertEqual(sum(calibration["bin_rows"]), int(record["rows"]))
            # Check that the figure uses each dataset's required final estimator.
            for dataset_key, final_estimator in FINAL_ESTIMATORS.items():
                # Require the payload to record the final estimator used in the figure column.
                self.assertEqual(parsed["datasets"][dataset_key]["final_estimator"], final_estimator)

    # Verify the script refuses to overwrite either existing output without --force.
    def test_script_refuses_overwrite_without_force(self):
        # Check refusal when only the JSON output already exists.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Resolve the temporary JSON output path.
            output_json = Path(temp_dir) / "threshold-calibration-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP7_threshold_calibration.png"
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
            output_json = Path(temp_dir) / "threshold-calibration-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP7_threshold_calibration.png"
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
            output_json = Path(temp_dir) / "threshold-calibration-raw.json"
            # Resolve the temporary figure output path.
            output_figure = Path(temp_dir) / "figP7_threshold_calibration.png"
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
    # Run the threshold-calibration contract tests.
    unittest.main()
