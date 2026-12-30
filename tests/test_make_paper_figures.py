# Purpose: Define the failing-first contract for the A37 paper-figure generator that reads stored JSON aggregates in docs and writes four named PNGs.
# Inputs: Read-only repository files under docs/*.json and a temporary output directory created by each test; no data/, models/, or raw row files are read.
# Outputs: Unittest pass/fail results covering non-empty PNG outputs, exact JSON ablation values, recounted sensitivity-grid counts, and absence of raw IDs.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_make_paper_figures -v
# Used by: The A37 paper-figure migration and the repository test suite.

# Use json to parse the stored aggregate JSON files independently inside tests.
import json

# Use re to check generated outputs and loaded figure data for raw-ID patterns.
import re

# Use struct to read PNG pixel dimensions from the fixed IHDR header.
import struct

# Use tempfile so generated test figures never change tracked repository outputs.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use pathlib to resolve repository JSON inputs and temporary output paths.
from pathlib import Path

# Import the generator under test; this import is RED until scripts/make_paper_figures.py exists.
from scripts.make_paper_figures import (
    # Import the default docs directory so tests can assert repository-relative input paths.
    DEFAULT_DOCS_DIR,
    # Import the loader that reads SHAP and layer-ablation values from docs JSON.
    load_ablation_shap,
    # Import the loader that recounts audit pass/fail cells from docs JSON.
    load_audit_sensitivity,
    # Import the helper that returns the exact ablation values used for bars.
    plotted_ablation_values,
    # Import the writer that produces the four required paper-figure PNG files.
    write_paper_figures,
)

# Resolve the repository root from this test file for explicit path assertions.
REPO_ROOT = Path(__file__).resolve().parents[1]

# List the exact four PNG filenames requested for the paper figures.
EXPECTED_FILENAMES = [
    # P1 framework figure filename.
    "figP1_framework.png",
    # P2 illustrative temporal-graph figure filename.
    "figP2_temporal_graph.png",
    # P3 ablation and SHAP figure filename.
    "figP3_ablation_shap.png",
    # P4 audit sensitivity grid filename.
    "figP4_audit_sensitivity.png",
]

# Compile a raw account-ID pattern so tests can reject any leaked raw IDs in outputs.
RAW_ID_PATTERN = re.compile(rb"\bC\d{6,}\b")


# Read PNG width and height from the standard PNG signature and IHDR header.
def _png_dimensions(path):
    # Read the fixed header bytes that carry the PNG signature and IHDR dimensions.
    header = Path(path).read_bytes()[:24]
    # Require the standard PNG signature before parsing the dimensions.
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        # Fail clearly when an expected output is not a real PNG file.
        raise ValueError(f"Not a PNG file: {path}")
    # Unpack the big-endian width and height fields from the IHDR chunk.
    width, height = struct.unpack(">II", header[16:24])
    # Return the pixel dimensions for non-empty figure assertions.
    return width, height


# Cover the four required paper-figure outputs and their JSON traceability contracts.
class MakePaperFiguresTests(unittest.TestCase):
    # Verify the default docs path really points at <repo>/docs.
    def test_default_docs_path_is_repo_docs(self):
        # Require the generator's default docs path to resolve to the repository docs directory.
        self.assertEqual(Path(DEFAULT_DOCS_DIR).resolve(), (REPO_ROOT / "docs").resolve())

    # Verify all four named PNG files are written and non-empty.
    def test_outputs_written_and_non_empty(self):
        # Create a temporary directory so repository figures remain untouched during tests.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build the temporary output directory path for the generated figures.
            output_dir = Path(temp_dir) / "figures"
            # Generate all four figures from the real stored docs JSON files.
            written = write_paper_figures(docs_dir=REPO_ROOT / "docs", output_dir=output_dir)
            # Index the returned paths by filename for exact name checks.
            by_name = {Path(path).name: Path(path) for path in written}
            # Require exactly the four requested output filenames.
            self.assertEqual(sorted(by_name), sorted(EXPECTED_FILENAMES))
            # Check every returned output file exists, is non-empty, and is a valid PNG.
            for name in EXPECTED_FILENAMES:
                # Resolve the generated path for this expected output name.
                path = by_name[name]
                # Require the generated output file to exist on disk.
                self.assertTrue(path.is_file(), f"Missing output: {path}")
                # Require the generated output file to be non-empty.
                self.assertGreater(path.stat().st_size, 0, f"Empty output: {path}")
                # Require the PNG signature bytes to identify a real PNG output.
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                # Require readable positive pixel dimensions from the PNG header.
                width, height = _png_dimensions(path)
                # Require both pixel dimensions to be positive integers.
                self.assertGreater(width, 0)
                # Require the figure height to be positive as well.
                self.assertGreater(height, 0)

    # Verify every plotted ablation value equals the stored JSON value exactly.
    def test_ablation_values_equal_json(self):
        # Resolve the stored SHAP and ablation JSON file used by the P3 figure.
        shap_path = REPO_ROOT / "docs" / "shap-results-raw.json"
        # Parse the stored JSON independently of the production loader.
        raw = json.loads(shap_path.read_text(encoding="utf-8"))
        # Load the figure data through the production loader.
        loaded = load_ablation_shap(shap_path)
        # Build the expected non-null ablation PR-AUC values directly from the stored JSON.
        expected = {}
        # Walk both stored model blocks in their documented order.
        for model_key in ("model_a", "model_b"):
            # Collect the stored recorded PR-AUC values for this model only where present.
            expected[model_key] = [
                # Keep the exact stored float value for each non-null ablation row.
                row["recorded_pr_auc"]
                # Visit every stored layer-link row for this model.
                for row in raw["models"][model_key]["layer_link"]["rows"]
                # Skip rows where the stored ablation value is null.
                if row["recorded_pr_auc"] is not None
            ]
        # Require the loaded layer rows to expose every stored ablation value unchanged.
        self.assertEqual(plotted_ablation_values(loaded), expected)
        # Also require every loaded row's SHAP share to equal the stored JSON share.
        for model_key in ("model_a", "model_b"):
            # Pair the loaded layer rows with the independently read stored rows.
            for loaded_row, stored_row in zip(
                loaded[model_key]["rows"], raw["models"][model_key]["layer_link"]["rows"]
            ):
                # Require exact equality of the stored SHAP share used for the SHAP bars.
                self.assertEqual(loaded_row["shap_share"], stored_row["shap_share"])
                # Require exact equality of the stored ablation PR-AUC where it exists.
                self.assertEqual(loaded_row["recorded_pr_auc"], stored_row["recorded_pr_auc"])

    # Verify the sensitivity-grid counts match an independent recount from the raw audit JSON.
    def test_sensitivity_grid_counts_match_recount(self):
        # Resolve the stored v2 raw audit JSON file used by the P4 figure.
        audit_path = REPO_ROOT / "docs" / "trust-audit-v2-raw.json"
        # Parse the audit JSON independently to recount statuses directly in the test.
        raw = json.loads(audit_path.read_text(encoding="utf-8"))
        # Load the sensitivity-grid counts through the production loader.
        loaded = load_audit_sensitivity(audit_path)
        # Recount stored statuses for each audit block and compare to the loaded grid counts.
        for label, path_parts in (
            ("Audit 1a", ("audit_1a", "estimators")),
            ("Audit 1b", ("audit_1b", "estimators")),
            ("Audit 2", ("audit2", "estimators")),
        ):
            # Descend from the parsed raw JSON to the stored estimator mapping.
            rows = raw
            # Walk each stored key segment for the audit block.
            for part in path_parts:
                # Move one stored mapping level down.
                rows = rows[part]
            # Read all stored status strings for the independent recount.
            statuses = [row["status"] for row in rows.values()]
            # Build the expected pass/fail/total counts solely from the stored statuses.
            expected = {
                "pass": statuses.count("PASS"),
                "fail": statuses.count("FAIL"),
                "total": len(statuses),
            }
            # Require exact equality between the loader cell and the independent recount.
            self.assertEqual(loaded["counts"][label], expected, label)
        # Require the pre-specified Audit 2 grid cell to be exactly 5 passing of 15 estimators.
        self.assertEqual(loaded["counts"]["Audit 2"]["pass"], 5)
        # Require the pre-specified Audit 2 denominator to be exactly 15 estimators.
        self.assertEqual(loaded["counts"]["Audit 2"]["total"], 15)
        # Require the grid rows to cover all 15 estimator identifiers.
        self.assertEqual(len(loaded["grid"]), 15)

    # Verify generated PNG bytes contain no raw account identifiers.
    def test_outputs_contain_no_raw_ids(self):
        # Create a temporary output directory for the raw-ID scan.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build the temporary figure output directory path.
            output_dir = Path(temp_dir) / "figures"
            # Generate all four figures from the real stored docs JSON files.
            written = write_paper_figures(docs_dir=REPO_ROOT / "docs", output_dir=output_dir)
            # Scan every generated output file for raw-ID patterns.
            for path in written:
                # Read the generated PNG bytes for the raw-ID check.
                payload = Path(path).read_bytes()
                # Require no raw account-ID-like token in any generated output.
                self.assertIsNone(RAW_ID_PATTERN.search(payload), f"Raw ID found in {path}")


# Allow direct execution with unittest for the documented command.
if __name__ == "__main__":
    # Run the paper-figure contract tests.
    unittest.main()
