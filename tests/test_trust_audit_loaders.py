# Purpose: Specify the A3a train/validation audit loader contracts from sections 12.1 and 12.2 before implementation.
# Inputs: Toy temporary manifests, layer CSVs, and raw label CSVs only; no data, models, or artifacts contents are opened.
# Outputs: Unittest pass/fail outcomes for Model A/B row filtering, ordering, early stop, count checks, and equivalence.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_loaders -v
# Used by: A3a red/green verification and the A3 audit runner.

# Use tempfile so every toy CSV lives in a disposable directory.
import tempfile  # Standard-library temporary directory helper.
# Use unittest to match the repository test style.
import unittest  # Standard-library test framework.
# Use Path to resolve toy fixture paths.
from pathlib import Path  # Standard-library path wrapper.
# Use pandas to build toy tables and compare frames.
import pandas as pd  # Standard data-frame dependency.
# Import the old loaders only in tests so equivalence can be checked on toy files.
from src.models.step01_load_training_tables import load_model_a, load_model_b, split_model_a, split_model_b  # Preserved reference loaders.
# Import the new loader functions and errors under test.
from src.audits.trust_audit_loaders import (  # New audit loader module.
    LoaderCountMismatch,  # Count-mismatch error under test.
    LoaderOrderError,  # Ordering error under test.
    load_model_a_train_validation,  # Model A train+validation audit loader.
    load_model_b_train,  # Model B train audit loader.
)  # Finish importing new loader symbols.

# Freeze the four layer names and one toy feature column per layer, matching the manifest contract.
_LAYERS = (  # Toy layer/column pairs.
    ("m1_transaction", "toy_m1"),  # First layer and feature.
    ("m2_velocity", "toy_m2"),  # Second layer and feature.
    ("m3_behaviour", "toy_m3"),  # Third layer and feature.
    ("m4_graph", "toy_m4"),  # Fourth layer and feature.
)  # Finish the fixed layer list.

# Freeze the default toy Model A raw rows spanning train, validation, and test plus one non-emitted type.
_MODEL_A_ROWS = [  # Default Model A raw toy rows.
    (1, "TRANSFER", 0),  # Train emitted row at event_sequence 0.
    (2, "PAYMENT", 0),  # Train state-only non-emitted row at event_sequence 1.
    (500, "CASH_OUT", 1),  # Train emitted row at event_sequence 2.
    (501, "TRANSFER", 0),  # Validation emitted row at event_sequence 3.
    (620, "CASH_OUT", 1),  # Last validation emitted row at event_sequence 4.
    (621, "TRANSFER", 0),  # First test emitted row at event_sequence 5.
    (743, "CASH_OUT", 0),  # Last test emitted row at event_sequence 6.
]  # Finish the default Model A rows.

# Freeze the default toy Model B raw rows spanning history, train, and test.
_MODEL_B_ROWS = [  # Default Model B raw toy rows.
    (0, 1, 0, "background", "history"),  # History row at event_sequence 0.
    (1, 720, 0, "background", "history"),  # Last history row at event_sequence 1.
    (2, 721, 1, "ato_shape", "validation"),  # First train row at event_sequence 2.
    (3, 900, 0, "background", "validation"),  # Middle train row at event_sequence 3.
    (4, 1056, 1, "ato_shape", "validation"),  # Last train row at event_sequence 4.
    (5, 1057, 0, "background", "test"),  # First test row at event_sequence 5.
    (6, 1560, 0, "background", "test"),  # Last test row at event_sequence 6.
]  # Finish the default Model B rows.

# Write a manifest and four toy layer CSV files from the supplied event sequences.
def _write_layers(feature_dir, event_sequences):  # Create the toy frozen feature layout.
    # Create the temporary feature directory tree.
    feature_dir.mkdir(parents=True, exist_ok=True)  # Make the toy feature directory.
    # Build one manifest row per layer so the old and new loaders see all four layers.
    manifest_rows = [  # Manifest records in fixed layer order.
        {  # Manifest entry for one layer.
            "column": column,  # Frozen feature name.
            "layer": layer,  # Frozen layer name.
            "formula": f"toy {column}",  # Toy formula text.
            "cold-start rule": "none",  # Toy cold-start rule text.
            "dtype": "float64",  # Toy declared dtype text.
        }  # Finish one manifest row.
        for layer, column in _LAYERS  # Walk all four fixed layers.
    ]  # Finish the manifest row list.
    # Write the manifest CSV required by both old and new loaders.
    pd.DataFrame(manifest_rows).to_csv(feature_dir / "manifest.csv", index=False)  # Save toy manifest.
    # Write every layer with event_sequence plus its one manifest feature.
    for offset, (layer, column) in enumerate(_LAYERS):  # Walk fixed layers with an offset.
        # Build deterministic feature values that differ by layer and event.
        values = [float(sequence + offset + 1) for sequence in event_sequences]  # Toy feature values.
        # Build the layer frame with only the join key and manifest feature.
        frame = pd.DataFrame({"event_sequence": list(event_sequences), column: values})  # Toy layer table.
        # Write the layer CSV beside the manifest.
        frame.to_csv(feature_dir / f"{layer}.csv", index=False)  # Save one toy layer table.

# Write a toy Model A raw file plus toy layers covering train, validation, and test.
def _make_model_a(root, raw_rows=None, feature_sequences=None, malformed_tail=False):  # Create Model A toy inputs.
    # Resolve the temporary feature directory.
    feature_dir = root / "model_a_features"  # Use a dedicated feature subdirectory.
    # Resolve the temporary raw file path.
    raw_path = root / "model_a_raw.csv"  # Use a dedicated raw CSV.
    # Use default rows unless a test supplies custom rows.
    rows = _MODEL_A_ROWS if raw_rows is None else raw_rows  # Select raw rows for this case.
    # Use all default emitted event_sequence values unless a test supplies custom order.
    emitted = [0, 2, 3, 4, 5, 6] if feature_sequences is None else feature_sequences  # Select feature rows.
    # Write the manifest and layer CSVs.
    _write_layers(feature_dir, emitted)  # Build toy feature tables.
    # Build the raw CSV with the old loader's required raw columns.
    raw_frame = pd.DataFrame(rows, columns=["step", "type", "isFraud"])  # Toy PaySim raw table.
    # Write the raw CSV.
    raw_frame.to_csv(raw_path, index=False)  # Save toy raw CSV.
    # Optionally append a malformed record after the boundary chunk.
    if malformed_tail:  # Only early-stop tests need the malformed record.
        # Append one non-numeric step line after all valid records.
        with raw_path.open("a", encoding="utf-8") as handle:  # Open in append mode for the toy tail.
            # Write a line that pandas would reject if the loader read its chunk.
            handle.write("not_a_step,TRANSFER,0\n")  # Malformed step tail beyond the stop chunk.
    # Return both toy paths to the caller.
    return feature_dir, raw_path  # Return the toy fixture paths.

# Write a toy Model B raw file plus toy layers covering history, train, and test.
def _make_model_b(root, raw_rows=None, feature_sequences=None, malformed_tail=False):  # Create Model B toy inputs.
    # Resolve the temporary feature directory.
    feature_dir = root / "model_b_features"  # Use a dedicated feature subdirectory.
    # Resolve the temporary raw file path.
    raw_path = root / "model_b_raw.csv"  # Use a dedicated raw CSV.
    # Use default rows unless a test supplies custom rows.
    rows = _MODEL_B_ROWS if raw_rows is None else raw_rows  # Select raw rows for this case.
    # Use all default event_sequence values unless a test supplies custom order.
    sequences = [0, 1, 2, 3, 4, 5, 6] if feature_sequences is None else feature_sequences  # Select feature rows.
    # Write the manifest and layer CSVs.
    _write_layers(feature_dir, sequences)  # Build toy feature tables.
    # Build the raw CSV with the old loader's required audit columns.
    raw_frame = pd.DataFrame(rows, columns=["event_sequence", "step", "isATO", "ato_scenario", "window"])  # Toy raw table.
    # Write the raw CSV.
    raw_frame.to_csv(raw_path, index=False)  # Save toy raw CSV.
    # Optionally append a malformed record after the boundary chunk.
    if malformed_tail:  # Only early-stop tests need the malformed record.
        # Append one non-numeric step line after all valid records.
        with raw_path.open("a", encoding="utf-8") as handle:  # Open in append mode for the toy tail.
            # Write a line that pandas would reject if the loader read its chunk.
            handle.write("7,not_a_step,0,background,test\n")  # Malformed step tail beyond the stop chunk.
    # Return both toy paths to the caller.
    return feature_dir, raw_path  # Return the toy fixture paths.


# Hold the Model A train/validation loader tests from section 12.1.
class ModelALoaderTests(unittest.TestCase):  # Group Model A audit loader checks.
    # Verify new train+validation output equals the old loader's train and validation rows.
    def test_train_validation_matches_old_loader(self):  # Equivalence check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_a(Path(temp_dir))  # Build the Model A toy fixture.
            new_frame, new_features, new_manifest = load_model_a_train_validation(feature_dir, raw_path, chunksize=2)  # Load with the new loader.
            old_frame, old_features, old_manifest = load_model_a(feature_dir, raw_path)  # Load all windows with the old loader in the test only.
            old_windows = split_model_a(old_frame)  # Split old rows into train, validation, and test.
            old_rows = pd.concat([old_windows["train"], old_windows["validation"]], ignore_index=True)  # Keep only train+validation rows for equivalence.
            old_rows = old_rows.sort_values("event_sequence").reset_index(drop=True)  # Sort and reset like the new loader output.
            new_rows = new_frame.sort_values("event_sequence").reset_index(drop=True)  # Sort and reset the new frame.
            pd.testing.assert_frame_equal(new_rows, old_rows)  # Require exact frame equality after sorting.
            self.assertEqual(list(new_features), list(old_features))  # Require identical feature order.
            pd.testing.assert_frame_equal(new_manifest, old_manifest)  # Require identical manifest content.

    # Verify every returned row respects the allowed end and no test label remains.
    def test_no_rows_beyond_limit_and_no_test_window(self):  # Limit/window check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_a(Path(temp_dir))  # Build the Model A toy fixture.
            frame, _, _ = load_model_a_train_validation(feature_dir, raw_path, chunksize=2)  # Load the audit frame.
            self.assertTrue((frame["step"] <= 620).all())  # Require no row beyond Model A validation end.
            self.assertNotIn("test", set(frame["window"]))  # Require no test window label.
            self.assertEqual(set(frame["window"]), {"train", "validation"})  # Require only train and validation labels.
            self.assertEqual(frame["event_sequence"].tolist(), [0, 2, 3, 4])  # Require only allowed emitted rows.

    # Verify a malformed line in an unread chunk after the boundary does not cause a failure.
    def test_early_stop_skips_malformed_tail(self):  # Early-stop check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_a(Path(temp_dir), malformed_tail=True)  # Add a malformed chunk after the boundary.
            frame, _, _ = load_model_a_train_validation(feature_dir, raw_path, chunksize=2)  # Loader must stop before reading the malformed chunk.
            self.assertEqual(len(frame), 4)  # Require all allowed emitted train+validation rows.

    # Verify a row-count mismatch raises LoaderCountMismatch, a ValueError subclass.
    def test_expected_rows_mismatch_raises(self):  # Count guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_a(Path(temp_dir))  # Build the Model A toy fixture.
            with self.assertRaises(LoaderCountMismatch):  # Require the mismatch error.
                load_model_a_train_validation(feature_dir, raw_path, chunksize=2, expected_rows=99)  # Supply a wrong expected count.
            self.assertTrue(issubclass(LoaderCountMismatch, ValueError))  # Require the specified exception hierarchy.
            frame, _, _ = load_model_a_train_validation(feature_dir, raw_path, chunksize=2, expected_rows=4)  # Supply the correct toy count.
            self.assertEqual(len(frame), 4)  # Require the matching count to succeed.

    # Verify decreasing step values in the raw file raise LoaderOrderError.
    def test_unsorted_step_raises(self):  # Order guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            unsorted = [(1, "TRANSFER", 0), (500, "CASH_OUT", 1), (2, "PAYMENT", 0), (501, "TRANSFER", 0)]  # Put step 2 after step 500.
            feature_dir, raw_path = _make_model_a(Path(temp_dir), raw_rows=unsorted)  # Build an unsorted raw fixture.
            with self.assertRaises(LoaderOrderError):  # Require the ordering error.
                load_model_a_train_validation(feature_dir, raw_path, chunksize=2)  # Attempt to load the unsorted raw file.
            self.assertTrue(issubclass(LoaderOrderError, ValueError))  # Require the specified exception hierarchy.

    # Verify decreasing feature event_sequence values raise LoaderOrderError.
    def test_unsorted_feature_sequence_raises(self):  # Feature order guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_a(Path(temp_dir), feature_sequences=[0, 2, 4, 3, 5, 6])  # Put event 3 after event 4.
            with self.assertRaises(LoaderOrderError):  # Require the feature ordering error.
                load_model_a_train_validation(feature_dir, raw_path, chunksize=2)  # Attempt to load unsorted layers.


# Hold the Model B train loader tests from sections 12.1 and 12.2.
class ModelBLoaderTests(unittest.TestCase):  # Group Model B audit loader checks.
    # Verify new train output equals old validation rows after mapping the frozen window name to model_window's train label.
    def test_train_matches_old_loader(self):  # Equivalence check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_b(Path(temp_dir))  # Build the Model B toy fixture.
            new_frame, new_features, new_manifest = load_model_b_train(feature_dir, raw_path, chunksize=2)  # Load with the new loader.
            old_frame, old_features, old_manifest = load_model_b(feature_dir, raw_path)  # Load all windows with the old loader in the test only.
            old_windows = split_model_b(old_frame)  # Split old rows into raw validation and test windows.
            old_rows = old_windows["validation"].sort_values("event_sequence").reset_index(drop=True)  # Select old train rows and sort.
            old_expected = old_rows.copy()  # Copy before aligning the window label with model_window.
            old_expected["window"] = "train"  # Section 12.1 assigns model_window's train label to steps 721-1056.
            new_rows = new_frame.sort_values("event_sequence").reset_index(drop=True)  # Sort and reset the new frame.
            pd.testing.assert_frame_equal(new_rows, old_expected)  # Require exact equality after window-name alignment.
            self.assertEqual(list(new_rows.columns), list(old_rows.columns))  # Require identical columns to old loader rows.
            self.assertEqual(list(new_features), list(old_features))  # Require identical feature order.
            pd.testing.assert_frame_equal(new_manifest, old_manifest)  # Require identical manifest content.

    # Verify only train rows are returned and history rows are excluded.
    def test_train_only_and_history_excluded(self):  # History exclusion check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_b(Path(temp_dir))  # Build the Model B toy fixture.
            frame, _, _ = load_model_b_train(feature_dir, raw_path, chunksize=2)  # Load the audit frame.
            self.assertTrue((frame["step"] >= 721).all())  # Require no history rows below step 721.
            self.assertTrue((frame["step"] <= 1056).all())  # Require no test rows beyond step 1056.
            self.assertNotIn("test", set(frame["window"]))  # Require no test window label.
            self.assertNotIn("history", set(frame["window"]))  # Require history labels excluded from the returned frame.
            self.assertEqual(set(frame["window"]), {"train"})  # Require model_window's train label only.
            self.assertEqual(frame["event_sequence"].tolist(), [2, 3, 4])  # Require three toy train rows only.
            self.assertEqual(frame.attrs.get("history_rows_excluded"), 2)  # Require the two excluded toy history rows to be reported.
            self.assertEqual(len(frame), 3)  # Report the returned train-row count in the assertion.

    # Verify a malformed line in an unread chunk after the boundary does not cause a failure.
    def test_early_stop_skips_malformed_tail(self):  # Early-stop check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_b(Path(temp_dir), malformed_tail=True)  # Add a malformed chunk after the boundary.
            frame, _, _ = load_model_b_train(feature_dir, raw_path, chunksize=2)  # Loader must stop before reading the malformed chunk.
            self.assertEqual(len(frame), 3)  # Require all allowed train rows.

    # Verify a row-count mismatch raises LoaderCountMismatch.
    def test_expected_rows_mismatch_raises(self):  # Count guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_b(Path(temp_dir))  # Build the Model B toy fixture.
            with self.assertRaises(LoaderCountMismatch):  # Require the mismatch error.
                load_model_b_train(feature_dir, raw_path, chunksize=2, expected_rows=99)  # Supply a wrong expected count.
            frame, _, _ = load_model_b_train(feature_dir, raw_path, chunksize=2, expected_rows=3)  # Supply the correct returned train count.
            self.assertEqual(len(frame), 3)  # Require the matching count to succeed.

    # Verify decreasing step values in the raw file raise LoaderOrderError.
    def test_unsorted_step_raises(self):  # Order guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            unsorted = [  # Build raw rows with a step decrease inside the allowed range.
                (0, 1, 0, "background", "history"),  # First history row.
                (1, 720, 0, "background", "history"),  # Last history row.
                (2, 721, 1, "ato_shape", "validation"),  # First train row.
                (3, 700, 0, "background", "validation"),  # Deliberately decreasing step.
            ]  # Finish the unsorted raw rows.
            feature_dir, raw_path = _make_model_b(Path(temp_dir), raw_rows=unsorted, feature_sequences=[0, 1, 2, 3])  # Build the unsorted fixture.
            with self.assertRaises(LoaderOrderError):  # Require the ordering error.
                load_model_b_train(feature_dir, raw_path, chunksize=2)  # Attempt to load the unsorted raw file.

    # Verify decreasing feature event_sequence values raise LoaderOrderError.
    def test_unsorted_feature_sequence_raises(self):  # Feature order guard check.
        with tempfile.TemporaryDirectory() as temp_dir:  # Create a disposable toy directory.
            feature_dir, raw_path = _make_model_b(Path(temp_dir), feature_sequences=[0, 1, 2, 4, 3, 5, 6])  # Put event 3 after event 4.
            with self.assertRaises(LoaderOrderError):  # Require the feature ordering error.
                load_model_b_train(feature_dir, raw_path, chunksize=2)  # Attempt to load unsorted layers.


# Run tests directly when this module is executed as a script.
if __name__ == "__main__":  # Support direct script execution.
    unittest.main()  # Start unittest discovery.
