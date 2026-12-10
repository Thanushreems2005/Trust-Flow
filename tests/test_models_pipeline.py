# Purpose: Verify the model loaders, forbidden-feature contract, window splits, and final-run guard.
# Inputs: Tiny temporary manifests/tables and hand-made window frames; no real dataset is read.
# Outputs: unittest pass/fail results for the F4/F5 model pipeline helpers.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_models_pipeline -v
# Used by: the repository test suite and the F4/F5 verification step.

# Use temporary directories so fixture CSVs never touch the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Use numpy for tiny label arrays and NaN checks.
import numpy as np

# Build fixture tables with pandas like the real loader.
import pandas as pd

# Import the loader helpers under test.
from src.models.step01_load_training_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_feature_tables,
    select_model_a_features,
    split_model_a,
    split_model_b,
)

# Import the final-run guard under test.
from src.models.model_utils import final_run_guard


# Build one small frame covering all three Model A windows.
def _model_a_window_frame():
    # Return a frame with boundary steps and labels.
    return pd.DataFrame(
        {
            "event_sequence": [0, 1, 2, 3, 4, 5],
            "step": [1, 500, 501, 620, 621, 743],
            "label": [0, 1, 0, 1, 0, 1],
            "window": ["train", "train", "validation", "validation", "test", "test"],
        }
    )


# Build one small frame covering all three Model B windows.
def _model_b_window_frame():
    # Return a frame with history, validation, and test rows.
    return pd.DataFrame(
        {
            "event_sequence": [10, 11, 12, 13],
            "step": [1, 720, 721, 1057],
            "label": [0, 0, 1, 0],
            "window": ["history", "history", "validation", "test"],
        }
    )


class ModelLoaderContractTests(unittest.TestCase):
    # Verify every forbidden label, audit, identity, or balance column is rejected.
    def test_forbidden_features_are_rejected(self):
        # List representative forbidden columns.
        forbidden = [
            "isFraud",
            "isFlaggedFraud",
            "isATO",
            "ato_scenario",
            "dataset_source",
            "account_compromised",
            "ato_signals",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "nameOrig",
            "nameDest",
        ]
        # Reject each forbidden column.
        for column in forbidden:
            # Expect a clear runtime refusal.
            with self.assertRaises(RuntimeError):
                # Check the forbidden-feature contract.
                assert_no_forbidden_features([column])
        # Confirm a clean manifest-like list passes.
        assert_no_forbidden_features(["amount", "sender_prior_count", "recipient_age_steps"])

    # Verify feature_matrix also rejects forbidden columns unless the balance ablation opts in.
    def test_feature_matrix_rejects_forbidden_and_allows_labelled_ablation(self):
        # Build a tiny frame with one safe and one forbidden column.
        frame = pd.DataFrame({"amount": [1.0, 2.0], "oldbalanceOrg": [10.0, 20.0]})
        # Expect the normal contract to reject the balance column.
        with self.assertRaises(RuntimeError):
            # Build a normal model matrix.
            feature_matrix(frame, ["amount", "oldbalanceOrg"])
        # Allow the explicitly labelled ablation path.
        matrix = feature_matrix(frame, ["amount", "oldbalanceOrg"], allow_forbidden=True)
        # Confirm both columns survive.
        self.assertEqual(list(matrix.columns), ["amount", "oldbalanceOrg"])
        # Confirm the matrix is float32.
        self.assertEqual(str(matrix["amount"].dtype), "float32")
        # Refuse a label column even inside the ablation path.
        with self.assertRaises(RuntimeError):
            # Try to bypass with a non-balance forbidden column.
            feature_matrix(frame, ["amount", "isFraud"], allow_forbidden=True)

    # Verify load_feature_tables keeps only manifest features and drops labels and audit columns.
    def test_feature_tables_contain_only_manifest_columns(self):
        # Create a temporary feature directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture directory.
            root = Path(directory)
            # Write a one-layer manifest with two features.
            pd.DataFrame(
                {
                    "column": ["amount", "sender_prior_count"],
                    "layer": ["m1_transaction", "m1_transaction"],
                    "formula": ["amount", "prior count"],
                    "cold-start rule": ["none", "none"],
                    "dtype": ["float64", "int64"],
                }
            ).to_csv(root / "manifest.csv", index=False)
            # Write a layer table with safe features plus label, audit, and identity columns.
            pd.DataFrame(
                {
                    "event_sequence": [1, 2],
                    "amount": [10.0, 20.0],
                    "sender_prior_count": [0, 1],
                    "isFraud": [0, 1],
                    "isATO": [0, 1],
                    "ato_scenario": ["background_activity", "ato_mixed"],
                    "nameOrig": ["C1", "C2"],
                    "oldbalanceOrg": [100.0, 200.0],
                }
            ).to_csv(root / "m1_transaction.csv", index=False)
            # Load the fixture through the real loader.
            combined, manifest, feature_columns = load_feature_tables(root)
            # Confirm only the two manifest features were selected.
            self.assertEqual(feature_columns, ["amount", "sender_prior_count"])
            # Confirm the returned columns are the event key plus manifest features only.
            self.assertEqual(list(combined.columns), ["event_sequence", "amount", "sender_prior_count"])
            # Confirm no label or audit column leaked into the feature frame.
            for forbidden in ("isFraud", "isATO", "ato_scenario", "nameOrig", "oldbalanceOrg"):
                # Fail clearly if a forbidden column survived.
                self.assertNotIn(forbidden, combined.columns)
            # Confirm the manifest was returned for layer selection.
            self.assertEqual(len(manifest), 2)


class WindowSplitTests(unittest.TestCase):
    # Verify Model A windows are disjoint and chronologically ordered.
    def test_model_a_windows_are_disjoint_and_ordered(self):
        # Split the boundary fixture.
        windows = split_model_a(_model_a_window_frame())
        # Confirm the three expected windows exist.
        self.assertEqual(list(windows), ["train", "validation", "test"])
        # Read the event keys for each window.
        train_keys = set(windows["train"]["event_sequence"])
        # Read validation keys.
        validation_keys = set(windows["validation"]["event_sequence"])
        # Read test keys.
        test_keys = set(windows["test"]["event_sequence"])
        # Confirm the windows are pairwise disjoint.
        self.assertFalse(train_keys & validation_keys)
        # Confirm train and test are disjoint.
        self.assertFalse(train_keys & test_keys)
        # Confirm validation and test are disjoint.
        self.assertFalse(validation_keys & test_keys)
        # Confirm the step ranges obey the protocol order.
        self.assertLess(windows["train"]["step"].max(), windows["validation"]["step"].min())
        # Confirm validation precedes test.
        self.assertLess(windows["validation"]["step"].max(), windows["test"]["step"].min())

    # Verify Model B uses only the validation and test windows and they are disjoint.
    def test_model_b_windows_are_disjoint_and_ordered(self):
        # Split the boundary fixture.
        windows = split_model_b(_model_b_window_frame())
        # Confirm only the protocol training and test windows are returned.
        self.assertEqual(list(windows), ["validation", "test"])
        # Read training keys.
        train_keys = set(windows["validation"]["event_sequence"])
        # Read test keys.
        test_keys = set(windows["test"]["event_sequence"])
        # Confirm the windows are disjoint.
        self.assertFalse(train_keys & test_keys)
        # Confirm the validation window precedes the test window.
        self.assertLess(windows["validation"]["step"].max(), windows["test"]["step"].min())
        # Confirm history rows were not included in training.
        self.assertNotIn(10, train_keys)
        # Confirm history rows were not included in test.
        self.assertNotIn(10, test_keys)


class DropRuleTests(unittest.TestCase):
    # Verify constant and all-NaN TRAIN columns are dropped and useful columns survive.
    def test_select_model_a_features_drops_constant_and_all_nan(self):
        # Build a tiny training frame.
        train = pd.DataFrame(
            {
                "constant": [1, 1, 1],
                "all_nan": [np.nan, np.nan, np.nan],
                "useful": [0, 1, 2],
            }
        )
        # Apply the protocol drop rule.
        kept, dropped = select_model_a_features(train, ["constant", "all_nan", "useful"])
        # Confirm only the useful feature survives.
        self.assertEqual(kept, ["useful"])
        # Confirm both drop reasons are recorded.
        self.assertEqual(
            dropped,
            [
                {"column": "constant", "reason": "constant on train"},
                {"column": "all_nan", "reason": "all-NaN on train"},
            ],
        )


class FinalRunGuardTests(unittest.TestCase):
    # Verify a second final run is refused unless forced, and every run is logged.
    def test_second_final_run_requires_force(self):
        # Create a temporary log location.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the temporary log path.
            log_path = Path(directory) / "final_runs.jsonl"
            # Record the first final run.
            final_run_guard(log_path, False, {"model": "test", "stage": "final"})
            # Refuse a second final run without force.
            with self.assertRaises(RuntimeError):
                # Attempt the second final run.
                final_run_guard(log_path, False, {"model": "test", "stage": "final"})
            # Allow a deliberate forced run.
            final_run_guard(log_path, True, {"model": "test", "stage": "final", "forced": True})
            # Read the append-only log lines.
            lines = log_path.read_text(encoding="utf-8").splitlines()
            # Confirm exactly two runs were recorded.
            self.assertEqual(len(lines), 2)
            # Confirm each line is a JSON object mentioning the test model.
            self.assertTrue(all('"model": "test"' in line for line in lines))


# Run the tests when invoked directly.
if __name__ == "__main__":
    # Start unittest.
    unittest.main()
