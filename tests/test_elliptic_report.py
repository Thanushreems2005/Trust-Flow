# Purpose: Define the A19 report generator contract so docs/elliptic.md is rendered from docs/elliptic-raw.json with no hand-typed numbers.
# Inputs: A compact toy aggregate JSON dictionary and temporary file paths only; no real Elliptic data is read.
# Outputs: Unittest pass/fail results that must fail RED before src/elliptic/report.py exists and pass GREEN after it.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_elliptic_report -v
# Used by: The A19b report generation step and the full repository test suite.

# Use json to write toy raw JSON files in temporary directories.
import json

# Use tempfile to avoid touching repository docs during tests.
import tempfile

# Use unittest for the repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Import the report renderer and writer under test; this import fails RED before the generator exists.
from src.elliptic import report as elliptic_report


# Build one complete toy aggregate JSON with unique sentinel values so raw-driven rendering is provable.
def _toy_raw():
    # Define every model/feature combination needed by the report tables.
    model_names = ("xgboost", "logistic")
    # Define the four pre-registered feature-set keys.
    feature_keys = ("a", "b", "c", "d")
    # Build unique per-cell test metrics and validation thresholds from deterministic sentinels.
    validation = {}
    # Build the test metrics block keyed by model and feature set.
    test = {}
    # Build the exploratory subwindow block keyed by model and feature set.
    exploratory = {}
    # Build paired bootstrap summaries keyed by model and contrast.
    paired = {}
    # Walk each model family to fill every required report block.
    for model_index, model_name in enumerate(model_names):
        # Initialise per-model dictionaries.
        validation[model_name] = {}
        # Initialise test metrics for this model.
        test[model_name] = {}
        # Initialise exploratory metrics for this model.
        exploratory[model_name] = {}
        # Walk each feature set for this model.
        for feature_index, feature_key in enumerate(feature_keys):
            # Compute a unique offset for validation threshold sentinels.
            offset = model_index * 10 + feature_index + 1
            # Store a unique validation threshold and fixed rule string.
            validation[model_name][feature_key] = {
                "threshold": round(0.300000 + offset * 0.001111, 6),
                "rule": "precision>=0.50 (max recall)",
                "metrics": {
                    "rows": 4,
                    "positives": 1,
                    "pr_auc": round(0.100000 + offset * 0.010101, 6),
                    "roc_auc": round(0.200000 + offset * 0.010101, 6),
                    "threshold": round(0.300000 + offset * 0.001111, 6),
                    "precision": round(0.400000 + offset * 0.001001, 6),
                    "recall": round(0.500000 + offset * 0.001001, 6),
                },
            }
            # Store unique test metrics including TP and FP counts.
            test[model_name][feature_key] = {
                "threshold": round(0.300000 + offset * 0.001111, 6),
                "metrics": {
                    "rows": 4,
                    "positives": 1,
                    "threshold": round(0.300000 + offset * 0.001111, 6),
                    "pr_auc": round(0.600000 + offset * 0.001001, 6),
                    "roc_auc": round(0.700000 + offset * 0.001001, 6),
                    "precision": round(0.800000 + offset * 0.001001, 6),
                    "recall": round(0.100000 + offset * 0.001001, 6),
                    "true_positives": 100 + offset,
                    "false_positives": 200 + offset,
                },
            }
            # Store unique exploratory PR-AUC values for each pre-registered subwindow.
            exploratory[model_name][feature_key] = {
                "steps_35_42": {
                    "label": "exploratory",
                    "steps": [35, 42],
                    "rows": 2,
                    "metrics": {
                        "pr_auc": round(0.110000 + offset * 0.001001, 6),
                        "roc_auc": 0.5,
                        "precision": 0.5,
                        "recall": 0.5,
                        "true_positives": 1,
                        "false_positives": 1,
                    },
                },
                "steps_43_49": {
                    "label": "exploratory",
                    "steps": [43, 49],
                    "rows": 2,
                    "metrics": {
                        "pr_auc": round(0.120000 + offset * 0.001001, 6),
                        "roc_auc": 0.5,
                        "precision": 0.5,
                        "recall": 0.5,
                        "true_positives": 1,
                        "false_positives": 1,
                    },
                },
            }
        # Build unique paired summaries for both pre-registered contrasts.
        paired[model_name] = {
            "b_minus_a": {
                "point_estimate": round(0.013000 + model_index * 0.001, 6),
                "ci_low": round(0.011000 + model_index * 0.001, 6),
                "ci_high": round(0.019000 + model_index * 0.001, 6),
                "resamples": 2000,
                "valid_resamples": 2000,
                "skipped_resamples": 0,
                "seed": 2026,
                "ci_excludes_zero": True,
            },
            "d_minus_c": {
                "point_estimate": round(-0.017000 + model_index * 0.001, 6),
                "ci_low": round(-0.021000 + model_index * 0.001, 6),
                "ci_high": round(0.001000 + model_index * 0.001, 6),
                "resamples": 2000,
                "valid_resamples": 2000,
                "skipped_resamples": 0,
                "seed": 2026,
                "ci_excludes_zero": False,
            },
        }
    # Return a toy raw JSON with unique limit and rule strings so tests prove raw-driven text.
    return {
        "study": "A19 toy study title",
        "spec_path": "docs/elliptic-spec.md",
        "status": "toy aggregate status",
        "dataset": {
            "feature_columns": 167,
            "node_rows": 11,
            "edge_rows": 7,
            "class_codes": ["1", "2", "unknown"],
            "class_counts": {"1": 3, "2": 5, "unknown": 3},
            "time_step_bounds": {"min": 1, "max": 49},
        },
        "feature_sets": {
            feature_key: {"width": 93 + index * 2, "names": []}
            for index, feature_key in enumerate(feature_keys)
        },
        "splits": {
            "train": {
                "steps": [1, 29],
                "counts": {"rows": 5, "labelled_rows": 3, "positives": 2},
            },
            "validation": {
                "steps": [30, 34],
                "counts": {"rows": 2, "labelled_rows": 1, "positives": 1},
            },
            "test": {
                "steps": [35, 49],
                "counts": {"rows": 4, "labelled_rows": 4, "positives": 1},
            },
            "exploratory": {
                "label": "exploratory",
                "steps_35_42": {"steps": [35, 42], "labelled_rows": 2},
                "steps_43_49": {"steps": [43, 49], "labelled_rows": 2},
            },
        },
        "frozen_xgboost_params": {"max_depth": 5},
        "validation": validation,
        "test": test,
        "exploratory_test_windows": exploratory,
        "bootstrap": {
            "unit": "whole_time_step",
            "resamples": 2000,
            "seed": 2026,
            "paired_differences": paired,
        },
        "verdict": {
            "label": "TOY VERDICT LABEL",
            "rule": "TOY VERDICT RULE from raw JSON.",
            "per_model": {
                "xgboost": {
                    "b_minus_a_supported": True,
                    "d_minus_c_supported": False,
                    "supported": False,
                },
                "logistic": {
                    "b_minus_a_supported": True,
                    "d_minus_c_supported": True,
                    "supported": True,
                },
            },
        },
        "frozen_artifact_hashes_before": {"model_a": "hash_before_toy"},
        "frozen_artifact_hashes_after": {"model_a": "hash_before_toy"},
        "limits": ["TOY LIMIT ALPHA", "TOY LIMIT BETA"],
    }


# Cover raw-driven limits, verdict rule, metrics, exploratory tables, and file writing.
class EllipticReportTests(unittest.TestCase):
    # Require limits and verdict rule to come from the raw JSON fields rather than literals.
    def test_report_uses_raw_limits_and_verdict_rule(self):
        # Build the toy aggregate payload.
        raw = _toy_raw()
        # Render the report string from the toy payload.
        text = elliptic_report.render_report(raw)
        # Require the report title to come from the toy raw study field.
        self.assertIn("A19 toy study title", text)
        # Require every toy limit string to appear verbatim in the generated report.
        for limit in raw["limits"]:
            # Use subTest so any missing limit is named.
            with self.subTest(limit=limit):
                # Check the exact limit text.
                self.assertIn(limit, text)
        # Require the verdict rule text from raw JSON to appear verbatim.
        self.assertIn(raw["verdict"]["rule"], text)
        # Require the verdict label from raw JSON to appear verbatim.
        self.assertIn(raw["verdict"]["label"], text)

    # Require all model/feature metrics, CIs, exploratory values, and computed base rate to come from JSON.
    def test_report_renders_all_metrics_from_json(self):
        # Build the toy aggregate payload.
        raw = _toy_raw()
        # Render the report string from the toy payload.
        text = elliptic_report.render_report(raw)
        # Require both model names and all four feature-set rows to be present.
        for model_name in ("xgboost", "logistic"):
            # Require each model heading to appear.
            self.assertIn(model_name, text)
            # Walk each feature set for this model.
            for feature_key in ("a", "b", "c", "d"):
                # Read the test metrics for this toy cell.
                metrics = raw["test"][model_name][feature_key]["metrics"]
                # Require the formatted test PR-AUC sentinel to appear.
                self.assertIn(f"{metrics['pr_auc']:.6f}", text)
                # Require the formatted test ROC-AUC sentinel to appear.
                self.assertIn(f"{metrics['roc_auc']:.6f}", text)
                # Require the validation-selected threshold sentinel to appear.
                self.assertIn(
                    f"{raw['test'][model_name][feature_key]['threshold']:.6f}", text
                )
                # Require the test precision sentinel to appear.
                self.assertIn(f"{metrics['precision']:.6f}", text)
                # Require the test recall sentinel to appear.
                self.assertIn(f"{metrics['recall']:.6f}", text)
                # Require the TP count sentinel to appear.
                self.assertIn(str(metrics["true_positives"]), text)
                # Require the FP count sentinel to appear.
                self.assertIn(str(metrics["false_positives"]), text)
                # Read the exploratory PR-AUC values for this toy cell.
                windows = raw["exploratory_test_windows"][model_name][feature_key]
                # Require the 35-42 exploratory PR-AUC sentinel.
                self.assertIn(
                    f"{windows['steps_35_42']['metrics']['pr_auc']:.6f}", text
                )
                # Require the 43-49 exploratory PR-AUC sentinel.
                self.assertIn(
                    f"{windows['steps_43_49']['metrics']['pr_auc']:.6f}", text
                )
        # Require both paired contrast labels to appear.
        for contrast in ("b_minus_a", "d_minus_c"):
            # Read each model's paired summary for this contrast.
            for model_name in ("xgboost", "logistic"):
                # Read the toy paired summary.
                summary = raw["bootstrap"]["paired_differences"][model_name][contrast]
                # Require the formatted point estimate to appear.
                self.assertIn(f"{summary['point_estimate']:.6f}", text)
                # Require the formatted CI lower bound to appear.
                self.assertIn(f"{summary['ci_low']:.6f}", text)
                # Require the formatted CI upper bound to appear.
                self.assertIn(f"{summary['ci_high']:.6f}", text)
        # Require the computed toy test illicit base rate 1/4 = 25.00% to appear.
        self.assertIn("25.00%", text)

    # Require the writer to read raw JSON and create the markdown output from it.
    def test_write_report_reads_json_and_writes_markdown(self):
        # Build the toy aggregate payload.
        raw = _toy_raw()
        # Use a temporary directory so repository docs are never touched by tests.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary raw JSON path.
            raw_path = Path(tmp) / "elliptic-raw.json"
            # Resolve the temporary markdown output path.
            output_path = Path(tmp) / "elliptic.md"
            # Write the toy raw JSON payload.
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
            # Generate markdown from the raw JSON file.
            result_path = elliptic_report.write_report(raw_path, output_path)
            # Require the writer to return the created markdown path.
            self.assertEqual(Path(result_path), output_path)
            # Read the generated markdown text.
            written = output_path.read_text(encoding="utf-8")
            # Require the generated file to equal direct rendering from the parsed JSON.
            self.assertEqual(written, elliptic_report.render_report(raw))
            # Require the generated file to end with a newline.
            self.assertTrue(written.endswith("\n"))
            # Require the house-style purpose header to be present.
            self.assertIn("Purpose:", written)
            # Require the house-style how-to-run line to be present.
            self.assertIn("How to run:", written)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
