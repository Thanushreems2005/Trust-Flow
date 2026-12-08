# Purpose: Test synthetic ATO diagnostics, prior-only features, and report writing.
# Inputs: Small hand-built combined-dataset fixtures.
# Outputs: Unit-test pass/fail results.
# How to run: python -m unittest tests.test_synthetic_ato_diagnose -v
# Used by: the full project test suite and the Round V2-3b acceptance run.

# Use the standard library test framework already used by the project.
import unittest

# Capture CLI output without printing it during tests.
import contextlib

# Build temporary input and output directories.
import tempfile

# Capture CLI output with a text buffer.
import io

# Resolve temporary paths.
from pathlib import Path

# Build and compare small fixtures with pandas.
import pandas as pd

# Import the exact combined schema and profile filename.
from src.data.synthetic_ato.config import (
    A8_ROC_AUC_MIN_SIGNAL,
    A8B_BOOTSTRAP_RESAMPLES,
    A8B_MIN_BEST_SINGLE_ROC_AUC,
    A8B_MIN_LOGISTIC_ROC_AUC,
    BACKGROUND_SCENARIO,
    CUSTOMER_PROFILES_FILE,
    OUTPUT_COLUMNS,
)

# Import the diagnostics helpers under test.
from src.data.synthetic_ato.diagnose_ato_dataset import (
    bootstrap_roc_auc_se,
    build_feature_frame,
    check_a14,
    load_dataset,
    main,
    pr_auc,
    roc_auc,
)

# Import the shared A14 metric helper under test.
from src.data.synthetic_ato.validate_ato_dataset import compute_a14_metrics


# Build one valid combined row with the required schema.
def _row(
    step,
    event_sequence,
    name_orig,
    name_dest,
    amount,
    old_balance_orig,
    new_balance_orig,
    old_balance_dest,
    new_balance_dest,
    is_ato,
    scenario,
    window,
    signals,
):
    # Return the row in the exact output-column order.
    return {
        "step": step,
        "event_sequence": event_sequence,
        "type": "PAYMENT",
        "amount": amount,
        "nameOrig": name_orig,
        "oldbalanceOrg": old_balance_orig,
        "newbalanceOrig": new_balance_orig,
        "nameDest": name_dest,
        "oldbalanceDest": old_balance_dest,
        "newbalanceDest": new_balance_dest,
        "isFraud": None,
        "isFlaggedFraud": None,
        "isATO": is_ato,
        "ato_scenario": scenario,
        "dataset_source": "synthetic",
        "account_compromised": is_ato,
        "window": window,
        "recipient_kind": "merchant",
        "ato_signals": signals,
    }


# Build a small ordered fixture with history, validation, and test rows.
def _fixture():
    # Define the rows in strict event order.
    rows = [
        _row(720, 1, "C000001", "M00001", 100.0, 10_000.0, 9_900.0, 0.0, 100.0, 0, "normal_history", "history", "normal"),
        _row(720, 2, "C000001", "M00002", 120.0, 9_900.0, 9_780.0, 0.0, 120.0, 0, "normal_history", "history", "normal"),
        _row(721, 3, "C000002", "M00001", 700.0, 10_000.0, 9_300.0, 100.0, 800.0, 1, "ato_mixed", "validation", "velocity|amount"),
        _row(721, 4, "C000003", "M00003", 50.0, 10_000.0, 9_950.0, 0.0, 50.0, 0, "background", "validation", "background"),
        _row(1041, 5, "C000004", "M00002", 700.0, 10_000.0, 9_300.0, 120.0, 820.0, 1, "ato_mixed", "test", "velocity|amount"),
        _row(1041, 6, "C000005", "M00003", 50.0, 10_000.0, 9_950.0, 50.0, 100.0, 0, "background", "test", "background"),
    ]
    # Return the fixture with the exact schema.
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# Build a temporary combined CSV from the fixture.
def _write_fixture(directory):
    # Resolve the fixture path.
    path = Path(directory) / "synthetic_ato_transactions.csv"
    # Write the fixture without a pandas index.
    _fixture().to_csv(path, index=False)
    # Return the path for the CLI test.
    return path


# Build a small history and background fixture with matching activity shapes.
def _a14_fixture():
    # Define history rows with one inside burst and one outside row.
    rows = [
        _row(1, 1, "C000001", "M00001", 100.0, 10_000.0, 9_900.0, 0.0, 100.0, 0, "normal_history", "history", "normal"),
        _row(1, 2, "C000001", "M00002", 100.0, 9_900.0, 9_800.0, 0.0, 100.0, 0, "normal_history", "history", "normal"),
        _row(12, 3, "C000001", "M00001", 100.0, 9_800.0, 9_700.0, 100.0, 200.0, 0, "normal_history", "history", "normal"),
        _row(721, 4, "C000001", "M00001", 100.0, 9_700.0, 9_600.0, 200.0, 300.0, 0, BACKGROUND_SCENARIO, "validation", "background"),
        _row(721, 5, "C000001", "M00002", 100.0, 9_600.0, 9_500.0, 100.0, 200.0, 0, BACKGROUND_SCENARIO, "validation", "background"),
        _row(732, 6, "C000001", "M00001", 100.0, 9_500.0, 9_400.0, 300.0, 400.0, 0, BACKGROUND_SCENARIO, "validation", "background"),
    ]
    # Return the fixture with the exact schema.
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# Write the A14 fixture and its matching profiles.
def _write_a14_fixture(directory):
    # Resolve the combined fixture path.
    path = Path(directory) / "synthetic_ato_transactions.csv"
    # Write the combined fixture without a pandas index.
    _a14_fixture().to_csv(path, index=False)
    # Build the minimal true-home-window profile table.
    profiles = pd.DataFrame(
        [
            {
                "customer_id": "C000001",
                "home_window_start": 0,
                "home_window_length": 8,
            }
        ]
    )
    # Write the profiles beside the combined fixture.
    profiles.to_csv(Path(directory) / CUSTOMER_PROFILES_FILE.name, index=False)
    # Return the combined fixture path.
    return path


# Test that later-row changes cannot alter earlier feature values.
class PriorOnlyFeatureTests(unittest.TestCase):
    # Verify the strict prior-row feature boundary.
    def test_changing_later_row_does_not_change_earlier_features(self):
        # Build the original dataset.
        dataset = _fixture()
        # Compute the original feature frame.
        original = build_feature_frame(dataset)
        # Copy the dataset so the fixture stays reusable.
        changed = dataset.copy()
        # Change the last row's amount after every earlier row has been scored.
        changed.loc[changed.index[-1], "amount"] = 999_999.0
        # Change the last row's type after every earlier row has been scored.
        changed.loc[changed.index[-1], "type"] = "TRANSFER"
        # Change the last row's recipient after every earlier row has been scored.
        changed.loc[changed.index[-1], "nameDest"] = "M99999"
        # Compute features again with the changed later row.
        updated = build_feature_frame(changed)
        # Assert every row except the changed row is identical.
        pd.testing.assert_frame_equal(original.iloc[:-1], updated.iloc[:-1])


# Test the standalone AUC helpers.
class AucHelperTests(unittest.TestCase):
    # Verify perfect ranking produces unit AUC and unit average precision.
    def test_perfect_ranking(self):
        # Use two negatives followed by one positive.
        labels = [0, 0, 1]
        # Use scores that rank the positive last.
        scores = [0.0, 1.0, 2.0]
        # Assert perfect ROC-AUC.
        self.assertEqual(roc_auc(scores, labels), 1.0)
        # Assert perfect PR-AUC.
        self.assertEqual(pr_auc(scores, labels), 1.0)

    # Verify a one-class input is undefined rather than silently wrong.
    def test_one_class_is_nan(self):
        # Assert ROC-AUC is NaN without positives.
        self.assertTrue(pd.isna(roc_auc([1.0, 2.0], [0, 0])))
        # Assert PR-AUC is NaN without positives.
        self.assertTrue(pd.isna(pr_auc([1.0, 2.0], [0, 0])))


# Test the amended A8b thresholds and bootstrap helper.
class A8LearnabilityTests(unittest.TestCase):
    # Verify the amended thresholds keep the old 0.60 floor informational.
    def test_a8b_thresholds_are_amended(self):
        # Assert the original 0.60 floor is retained for reporting.
        self.assertEqual(A8_ROC_AUC_MIN_SIGNAL, 0.60)
        # Assert the amended single-feature floor.
        self.assertEqual(A8B_MIN_BEST_SINGLE_ROC_AUC, 0.55)
        # Assert the amended logistic floor.
        self.assertEqual(A8B_MIN_LOGISTIC_ROC_AUC, 0.65)
        # Assert the required bootstrap resample count.
        self.assertEqual(A8B_BOOTSTRAP_RESAMPLES, 200)

    # Verify the bootstrap standard error is seeded and finite.
    def test_bootstrap_roc_auc_se_is_deterministic(self):
        # Use ten rows with both classes.
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        # Use scores that separate the classes imperfectly.
        scores = [0.1, 0.2, 0.3, 0.4, 0.9, 0.5, 0.6, 0.7, 0.8, 0.95]
        # Compute the first bootstrap standard error.
        first = bootstrap_roc_auc_se(scores, labels, 200, 2026)
        # Compute the second bootstrap standard error with the same seed.
        second = bootstrap_roc_auc_se(scores, labels, 200, 2026)
        # Assert the seeded result is deterministic.
        self.assertEqual(first, second)
        # Assert the standard error is finite.
        self.assertTrue(pd.notna(first))
        # Assert the standard error is non-negative.
        self.assertGreaterEqual(first, 0.0)


# Test A14 background consistency against the normal history.
class BackgroundConsistencyTests(unittest.TestCase):
    # Verify matching history and background shapes pass A14.
    def test_a14_metrics_match_history(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Write the A14 fixture and profiles.
            path = _write_a14_fixture(temporary)
            # Load the fixture through the production loader.
            dataset = load_dataset(path)
            # Resolve the profiles path.
            profiles_path = Path(temporary) / CUSTOMER_PROFILES_FILE.name
            # Compute the shared A14 metrics.
            metrics = compute_a14_metrics(dataset, profiles_path)
            # Assert that A14 could run.
            self.assertTrue(metrics["available"])
            # Assert the matching outside-window shares.
            self.assertAlmostEqual(metrics["history_outside"], 1 / 3)
            # Assert the matching post-history outside-window shares.
            self.assertAlmostEqual(metrics["post_outside"], 1 / 3)
            # Assert the matching sender-step burst shares.
            self.assertAlmostEqual(metrics["history_burst"], 0.5)
            # Assert the matching post-history burst shares.
            self.assertAlmostEqual(metrics["post_burst"], 0.5)
            # Run the A14 rows used by the acceptance table.
            rows = check_a14(dataset, profiles_path)
            # Assert the three expected A14 row IDs.
            self.assertEqual([row["id"] for row in rows], ["A14a", "A14b", "A14c"])
            # Assert that every A14 row passes.
            self.assertTrue(all(row["passed"] for row in rows))

    # Verify a background outside-share mismatch fails A14a.
    def test_a14_fails_on_outside_share_mismatch(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Write the A14 fixture and profiles.
            path = _write_a14_fixture(temporary)
            # Load the fixture through the production loader.
            dataset = load_dataset(path)
            # Move the outside background row inside the home window.
            dataset.loc[dataset["step"] == 732, "step"] = 722
            # Resolve the profiles path.
            profiles_path = Path(temporary) / CUSTOMER_PROFILES_FILE.name
            # Run the A14 rows used by the acceptance table.
            rows = check_a14(dataset, profiles_path)
            # Assert that the outside-share component fails.
            self.assertFalse(rows[0]["passed"])
            # Assert that the burst component still passes.
            self.assertTrue(rows[1]["passed"])


# Test loader and CLI behaviour on a small fixture.
class DiagnoseCliTests(unittest.TestCase):
    # Verify the loader accepts the exact fixture schema.
    def test_loader_accepts_fixture(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Write the fixture CSV.
            path = _write_fixture(temporary)
            # Load the fixture through the production loader.
            dataset = load_dataset(path)
            # Assert the row count survives loading.
            self.assertEqual(len(dataset), 6)

    # Verify the default run prints a summary but writes no files.
    def test_default_run_writes_nothing(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Write the fixture CSV.
            path = _write_fixture(temporary)
            # Choose an output directory that must remain absent.
            output_dir = Path(temporary) / "diagnostics"
            # Capture the default CLI output.
            output = io.StringIO()
            # Run the CLI without --save or --verbose.
            with contextlib.redirect_stdout(output):
                # Execute the production entry point.
                main(["--input", str(path), "--output-dir", str(output_dir)])
            # Assert the acceptance table was printed.
            self.assertIn("Acceptance table", output.getvalue())
            # Assert verbose tables stay hidden by default.
            self.assertNotIn("Scenario x feature AUC table", output.getvalue())
            # Assert the default run created no output directory.
            self.assertFalse(output_dir.exists())

    # Verify --save writes the three expected CSV reports.
    def test_save_writes_reports(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Write the fixture CSV.
            path = _write_fixture(temporary)
            # Choose the requested report directory.
            output_dir = Path(temporary) / "diagnostics"
            # Capture the verbose CLI output.
            output = io.StringIO()
            # Run the CLI with --save and --verbose.
            with contextlib.redirect_stdout(output):
                # Execute the production entry point.
                main([
                    "--input",
                    str(path),
                    "--output-dir",
                    str(output_dir),
                    "--save",
                    "--verbose",
                ])
            # Assert the verbose AUC table was printed.
            self.assertIn("Scenario x feature AUC table", output.getvalue())
            # Assert the acceptance report exists.
            self.assertTrue((output_dir / "acceptance_checks.csv").exists())
            # Assert the scenario-feature report exists.
            self.assertTrue((output_dir / "scenario_feature_auc.csv").exists())
            # Assert the logistic report exists.
            self.assertTrue((output_dir / "logistic_comparison.csv").exists())
            # Read the acceptance report.
            acceptance = pd.read_csv(output_dir / "acceptance_checks.csv")
            # Assert the report has the expected columns.
            self.assertEqual(
                list(acceptance.columns),
                ["id", "check", "measured", "threshold", "result"],
            )


# Run the tests when this module is executed directly.
if __name__ == "__main__":
    # Start the standard unittest runner.
    unittest.main()
