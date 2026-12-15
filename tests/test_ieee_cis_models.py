# Purpose: Define failing-first tests for the IEEE-CIS guarded loaders and development helpers.
# Inputs: Tiny temporary manifests, feature tables, and raw label fixtures; no real IEEE-CIS data is read.
# Outputs: unittest pass/fail results for window guards, feature loading, drop rules, and diagnostics.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ieee_cis_models -v
# Used by: the Round I3a guarded loader and model-development implementation.

# Use hashlib to check the saved-estimator fingerprint helper.
import hashlib

# Use temporary directories so fixture CSV files never touch the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Use numpy for small label and score fixtures.
import numpy as np

# Build fixture tables with pandas like the real loader.
import pandas as pd

# Import the guarded loaders under test.
from src.models.ieee_cis.step01_load_tables import (
    assert_no_forbidden_features,
    feature_matrix,
    load_ieee_cis_frame,
    load_ieee_cis_labels,
    select_ieee_cis_features,
    split_ieee_cis,
)

# Import the development helpers under test.
from src.models.ieee_cis.development import (
    grid_edge_flags,
    ieee_logistic_factory,
    label_shuffle_validation_roc_auc,
    layer_feature_sets,
    select_supervised_on_validation,
    sha256_file,
)

# Import the saved-estimator audit helper under test.
from src.models.ieee_cis.step02_develop_models import estimator_feature_names

# Freeze the temporary train and validation transaction timestamps.
TRAIN_DT = 100
VALIDATION_DT = 11093713
TEST_DT = 13452422


# Write one four-layer primary fixture under a temporary feature root.
def _write_primary_fixture(root):
    # Resolve the primary directory.
    primary = Path(root) / "primary"
    # Create the primary directory.
    primary.mkdir(parents=True, exist_ok=True)
    # Define one feature per layer in manifest order.
    rows = [
        ("amount", "m1_transaction", "raw amount", "none", "float64"),
        ("dist1", "m1_transaction", "raw distance", "none", "float64"),
        ("entity_tx_count_24", "m2_velocity", "prior count", "0", "float64"),
        ("new_product_flag", "m3_behaviour", "new product", "NaN", "float64"),
        ("source_out_degree_24", "m4_graph", "prior out degree", "NaN", "float64"),
    ]
    # Write the primary manifest.
    pd.DataFrame(rows, columns=["column", "layer", "formula", "cold-start rule", "dtype"]).to_csv(
        primary / "manifest.csv",
        index=False,
    )
    # Define the event keys shared by every layer.
    keys = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "event_sequence": [0, 1, 2, 3, 4, 5],
        }
    )
    # Write the M1 layer with two features.
    keys.assign(amount=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dist1=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).to_csv(
        primary / "m1_transaction.csv",
        index=False,
    )
    # Write the M2 layer.
    keys.assign(entity_tx_count_24=[0, 0, 1, 2, 3, 4]).to_csv(
        primary / "m2_velocity.csv",
        index=False,
    )
    # Write the M3 layer.
    keys.assign(new_product_flag=[np.nan, 0.0, 1.0, 0.0, np.nan, 1.0]).to_csv(
        primary / "m3_behaviour.csv",
        index=False,
    )
    # Write the M4 layer.
    keys.assign(source_out_degree_24=[np.nan, 1.0, 1.0, 2.0, 2.0, 3.0]).to_csv(
        primary / "m4_graph.csv",
        index=False,
    )


# Write one vendor fixture under a temporary feature root.
def _write_vendor_fixture(root):
    # Resolve the vendor directory.
    vendor = Path(root) / "vendor"
    # Create the vendor directory.
    vendor.mkdir(parents=True, exist_ok=True)
    # Write the vendor manifest.
    pd.DataFrame(
        [("C1", "vendor", "vendor C1", "not applicable", "float64")],
        columns=["column", "layer", "formula", "cold-start rule", "dtype"],
    ).to_csv(vendor / "manifest.csv", index=False)
    # Write the vendor feature table in the same event order as the primary tables.
    pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "event_sequence": [0, 1, 2, 3, 4, 5],
            "C1": [0.0, 1.0, np.nan, 3.0, 4.0, 5.0],
        }
    ).to_csv(vendor / "vendor.csv", index=False)


# Write a raw label fixture with a deliberately unusable test label.
def _write_label_fixture(path):
    # Build the tiny raw label table.
    pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [TRAIN_DT, TRAIN_DT + 1, VALIDATION_DT, VALIDATION_DT + 1, TEST_DT, TEST_DT + 1],
            "isFraud": [0, 1, 0, 1, "SENTINEL", "SENTINEL"],
        }
    ).to_csv(path, index=False)


class GuardedLabelLoaderTests(unittest.TestCase):
    # Verify the test window is refused before any file is opened.
    def test_test_window_requires_explicit_allow(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Point the loader at a path that must not be read.
            missing_path = Path(directory) / "does_not_exist.csv"
            # Require the guard to refuse test access before reading.
            with self.assertRaises(RuntimeError):
                # Request the guarded test window.
                load_ieee_cis_labels(missing_path, windows=("test",))
            # Allow the explicit final-stage opt-in only when the file exists.
            self.assertFalse(missing_path.exists())

    # Verify only requested windows are returned and test labels are not retained by default.
    def test_requested_windows_only(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the raw fixture path.
            raw_path = Path(directory) / "raw.csv"
            # Write the raw label fixture.
            _write_label_fixture(raw_path)
            # Load train and validation labels with a small chunk size.
            frame = load_ieee_cis_labels(
                raw_path,
                windows=("train", "validation"),
                chunksize=2,
            )
            # Confirm only the requested windows appear.
            self.assertEqual(sorted(frame["window"].unique().tolist()), ["train", "validation"])
            # Confirm test rows were not retained.
            self.assertEqual(sorted(frame["TransactionID"].tolist()), [1, 2, 3, 4])
            # Confirm the unusable test label never entered the returned frame.
            self.assertFalse(frame["label"].astype(str).str.contains("SENTINEL").any())
            # Confirm train and validation labels are intact.
            self.assertEqual(frame.loc[frame["window"] == "train", "label"].tolist(), [0, 1])
            # Confirm validation labels are intact.
            self.assertEqual(frame.loc[frame["window"] == "validation", "label"].tolist(), [0, 1])

    # Verify the explicit final-stage opt-in returns only the test window.
    def test_explicit_test_access(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the raw fixture path.
            raw_path = Path(directory) / "raw.csv"
            # Write the raw label fixture.
            _write_label_fixture(raw_path)
            # Load only the test labels with the explicit opt-in.
            frame = load_ieee_cis_labels(raw_path, windows=("test",), allow_test=True)
            # Confirm only test rows were returned.
            self.assertEqual(frame["TransactionID"].tolist(), [5, 6])
            # Confirm the test labels are present only under the explicit opt-in.
            self.assertEqual(frame["label"].tolist(), ["SENTINEL", "SENTINEL"])


class GuardedFeatureLoaderTests(unittest.TestCase):
    # Verify the primary loader returns only requested windows and manifest features.
    def test_primary_frame_requested_windows(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture root.
            root = Path(directory)
            # Write the primary feature fixture.
            _write_primary_fixture(root)
            # Resolve the raw fixture path.
            raw_path = root / "raw.csv"
            # Write the raw label fixture.
            _write_label_fixture(raw_path)
            # Load the primary frame for train and validation only.
            frame, feature_names, manifest = load_ieee_cis_frame(
                "primary",
                windows=("train", "validation"),
                input_csv=raw_path,
                feature_root=root,
            )
            # Confirm the manifest order is preserved.
            self.assertEqual(feature_names, ["amount", "dist1", "entity_tx_count_24", "new_product_flag", "source_out_degree_24"])
            # Confirm the manifest row count matches the feature count.
            self.assertEqual(len(manifest), len(feature_names))
            # Confirm only train and validation rows were returned.
            self.assertEqual(sorted(frame["TransactionID"].tolist()), [1, 2, 3, 4])
            # Confirm both windows survive the join.
            self.assertEqual(sorted(frame["window"].unique().tolist()), ["train", "validation"])
            # Confirm every feature column survived the join.
            for name in feature_names:
                self.assertIn(name, frame.columns)

    # Verify the secondary vendor loader merges primary and vendor features in order.
    def test_secondary_vendor_merge(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture root.
            root = Path(directory)
            # Write the primary feature fixture.
            _write_primary_fixture(root)
            # Write the vendor feature fixture.
            _write_vendor_fixture(root)
            # Resolve the raw fixture path.
            raw_path = root / "raw.csv"
            # Write the raw label fixture.
            _write_label_fixture(raw_path)
            # Load the secondary frame for train and validation only.
            frame, feature_names, _ = load_ieee_cis_frame(
                "secondary_vendor",
                windows=("train", "validation"),
                input_csv=raw_path,
                feature_root=root,
            )
            # Confirm the vendor feature follows the primary features.
            self.assertEqual(feature_names[-1], "C1")
            # Confirm the primary and vendor features both survive.
            self.assertIn("amount", frame.columns)
            self.assertIn("C1", frame.columns)
            # Confirm only requested windows were returned.
            self.assertEqual(sorted(frame["TransactionID"].tolist()), [1, 2, 3, 4])

    # Verify a test-window frame request is refused without the explicit opt-in.
    def test_frame_test_window_requires_allow(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the fixture root.
            root = Path(directory)
            # Write the primary feature fixture.
            _write_primary_fixture(root)
            # Resolve the raw fixture path.
            raw_path = root / "raw.csv"
            # Write the raw label fixture.
            _write_label_fixture(raw_path)
            # Require the guard to refuse test access.
            with self.assertRaises(RuntimeError):
                # Request the test window without the explicit opt-in.
                load_ieee_cis_frame(
                    "primary",
                    windows=("test",),
                    input_csv=raw_path,
                    feature_root=root,
                )


class FeatureContractTests(unittest.TestCase):
    # Verify forbidden inputs are rejected by name.
    def test_forbidden_feature_names_are_rejected(self):
        # Reject a raw entity key.
        with self.assertRaises(RuntimeError):
            assert_no_forbidden_features(["amount", "card1"])
        # Reject a raw timestamp.
        with self.assertRaises(RuntimeError):
            assert_no_forbidden_features(["TransactionDT"])
        # Reject an identity string field by prefix.
        with self.assertRaises(RuntimeError):
            assert_no_forbidden_features(["id_30"])
        # Accept clean primary and vendor feature names.
        assert_no_forbidden_features(["amount", "entity_tx_count_24", "C1"])

    # Verify the model matrix is float32 and refuses join keys.
    def test_feature_matrix_contract(self):
        # Build a tiny frame with one safe feature and one join key.
        frame = pd.DataFrame({"amount": [1.0, 2.0], "TransactionID": [10, 11]})
        # Build the safe matrix.
        matrix = feature_matrix(frame, ["amount"])
        # Confirm the float32 dtype.
        self.assertEqual(str(matrix["amount"].dtype), "float32")
        # Refuse the join key.
        with self.assertRaises(RuntimeError):
            feature_matrix(frame, ["amount", "TransactionID"])

    # Verify constant and all-NaN TRAIN columns are dropped with explicit reasons.
    def test_train_only_drop_rule(self):
        # Build a tiny training frame.
        train = pd.DataFrame(
            {
                "constant": [1.0, 1.0, 1.0],
                "all_nan": [np.nan, np.nan, np.nan],
                "useful": [0.0, 1.0, 2.0],
            }
        )
        # Apply the drop rule.
        kept, dropped = select_ieee_cis_features(train, ["constant", "all_nan", "useful"])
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

    # Verify the split helper returns only the windows present in the frame.
    def test_split_present_windows(self):
        # Build a tiny frame with train and validation rows.
        frame = pd.DataFrame(
            {
                "window": ["train", "train", "validation"],
                "label": [0, 1, 0],
            }
        )
        # Split the present windows.
        windows = split_ieee_cis(frame)
        # Confirm the split keys follow the frozen order.
        self.assertEqual(list(windows), ["train", "validation"])
        # Confirm the row counts.
        self.assertEqual(len(windows["train"]), 2)
        self.assertEqual(len(windows["validation"]), 1)


class _ConstantScoreEstimator:
    # Store one fixed positive-class score.
    def __init__(self, score=0.5):
        # Keep the fixed score.
        self.score = float(score)

    # Accept the fit contract without using labels.
    def fit(self, x_values, y_values):
        # Expose the binary classes for predict_proba.
        self.classes_ = np.array([0, 1])
        # Return the fitted estimator.
        return self

    # Return the same score for every row.
    def predict_proba(self, x_values):
        # Build one probability row per input row.
        return np.tile(np.array([1.0 - self.score, self.score]), (len(x_values), 1))


class DevelopmentHelperTests(unittest.TestCase):
    # Verify a selected value at a grid boundary is flagged.
    def test_grid_edge_flags(self):
        # Build a two-parameter grid.
        candidates = [
            {"C": 0.01, "depth": 3},
            {"C": 0.1, "depth": 5},
            {"C": 1.0, "depth": 7},
        ]
        # Flag a lower-edge selection.
        flags = grid_edge_flags({"C": 0.01, "depth": 5}, candidates)
        # Confirm the lower edge.
        self.assertEqual(flags["C"], "lower")
        # Confirm an interior value.
        self.assertEqual(flags["depth"], "interior")
        # Flag an upper-edge selection.
        upper = grid_edge_flags({"C": 1.0, "depth": 3}, candidates)
        # Confirm the upper edge.
        self.assertEqual(upper["C"], "upper")

    # Verify the cumulative layer ablation sets follow manifest order.
    def test_layer_feature_sets(self):
        # Build a manifest with one feature per layer.
        manifest = pd.DataFrame(
            {
                "column": ["a", "b", "c", "d"],
                "layer": ["m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"],
            }
        )
        # Build the cumulative sets.
        sets = layer_feature_sets(manifest, ["a", "b", "c", "d"])
        # Confirm the M1 set.
        self.assertEqual(sets["M1"], ["a"])
        # Confirm the M1+M2 set.
        self.assertEqual(sets["M1+M2"], ["a", "b"])
        # Confirm the M1+M2+M3 set.
        self.assertEqual(sets["M1+M2+M3"], ["a", "b", "c"])
        # Confirm the full set.
        self.assertEqual(sets["M1+M2+M3+M4"], ["a", "b", "c", "d"])

    # Verify the label-shuffle helper uses every requested seed and returns plain statistics.
    def test_label_shuffle_statistics(self):
        # Build a tiny feature frame.
        x_train = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
        # Build balanced training labels.
        y_train = np.array([0, 1, 0, 1], dtype=int)
        # Reuse the same rows as the validation window.
        x_valid = x_train.copy()
        # Keep the validation labels unchanged.
        y_valid = y_train.copy()
        # Build a constant scorer so the collapsed AUC is exactly chance.
        factory = lambda params, labels: _ConstantScoreEstimator()
        # Run three seeded shuffles.
        result = label_shuffle_validation_roc_auc(
            factory,
            {},
            x_train,
            y_train,
            x_valid,
            y_valid,
            seeds=(0, 1, 2),
        )
        # Confirm one score per seed.
        self.assertEqual(len(result["scores"]), 3)
        # Confirm the chance-level mean.
        self.assertAlmostEqual(result["mean"], 0.5)
        # Confirm the zero population spread.
        self.assertAlmostEqual(result["std"], 0.0)

    # Verify threaded candidate scoring returns one result per candidate.
    def test_parallel_candidate_scoring(self):
        # Build a tiny feature frame with a real signal.
        x = pd.DataFrame({"a": np.r_[np.zeros(50), np.ones(50)], "b": np.arange(100) % 3})
        # Build labels that follow the first column.
        y = np.r_[np.zeros(50, dtype=int), np.ones(50, dtype=int)]
        # Score two candidates with a two-thread pool.
        best, results = select_supervised_on_validation(
            ieee_logistic_factory,
            [{"C": 0.01}, {"C": 1.0}],
            x,
            y,
            x,
            y,
            parallel_n_jobs=2,
        )
        # Confirm both candidates were scored.
        self.assertEqual(len(results), 2)
        # Confirm the best candidate carries its validation score.
        self.assertIn("validation_pr_auc", best)

    # Verify the saved-estimator audit reads the pipeline feature names.
    def test_estimator_feature_names_from_pipeline(self):
        # Build a tiny named feature frame.
        x_train = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0], "dist1": [0.0, 1.0, 0.0, 1.0]})
        # Build balanced labels.
        y_train = np.array([0, 1, 0, 1], dtype=int)
        # Fit the real logistic pipeline.
        model = ieee_logistic_factory({"C": 1.0}, y_train)
        # Fit on the named frame.
        model.fit(x_train, y_train)
        # Read the recorded feature names.
        names = estimator_feature_names(model)
        # Confirm the order matches the input frame.
        self.assertEqual(names, ["amount", "dist1"])

    # Verify the file fingerprint helper matches hashlib.
    def test_sha256_file(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve a tiny file path.
            path = Path(directory) / "artifact.bin"
            # Write known bytes.
            path.write_bytes(b"ieee-cis")
            # Compare the helper against hashlib.
            self.assertEqual(sha256_file(path), hashlib.sha256(b"ieee-cis").hexdigest())


# Run the tests when invoked directly.
if __name__ == "__main__":
    # Start unittest.
    unittest.main()
