# Purpose: Define failing-first tests for the independent recompute, name audit, and AUC scan helpers.
# Inputs: Tiny hand-built feature fixtures and temporary frames; no real IEEE-CIS data is read.
# Outputs: unittest pass/fail results for the Round I2 verification helpers.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ieee_cis_verify -v
# Used by: the Round I2 verification run and the full repository test suite.

# Use math for NaN checks in the AUC and recompute assertions.
import math

# Use temporary directories so the label-loader fixture never touches the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Use numpy for small fixture arrays.
import numpy as np

# Use pandas for the independent recompute frames.
import pandas as pd

# Import the encoder and engine that the verification helpers compare against.
from src.feature_engineering.ieee_cis.state_engine import IEEECISStateEngine, M1Encoder

# Import the helpers under test.
from src.feature_engineering.ieee_cis.verify import (
    audit_feature_names,
    compare_feature_frames,
    naive_feature_frame,
    single_feature_auc_table,
    train_labels_for_order,
)

# Import the one-percent category threshold constant for the encoder fixture.
from src.feature_engineering.ieee_cis.config import MIN_CATEGORY_FREQUENCY


# Build the tiny encoder training fixture for verification tests.
def _encoder_rows():
    # Return a stable set of rows with two product codes and common emails.
    return [
        # Add a row with the dominant product and email values.
        {
            "TransactionID": index,
            "ProductCD": "W" if index % 2 == 0 else "C",
            "addr2": 87.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": "gmail.com",
        }
        for index in range(100)
    ]


# Build a sorted-frame fixture that mirrors the builder output.
def _sorted_frame():
    # Return a small in-order frame for one entity with two recipients.
    return pd.DataFrame(
        {
            # Keep transaction identifiers unique and increasing with order.
            "TransactionID": [101, 102, 103, 104, 105, 106],
            # Keep event sequences as the 0-based order.
            "event_sequence": [0, 1, 2, 3, 4, 5],
            # Use hour buckets that straddle a twenty-four-step edge.
            "step": [0, 1, 2, 24, 24, 25],
            # Keep one complete entity key for every row.
            "entity_key": ["A"] * 6,
            # Use distinct amounts for the amount aggregates.
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            # Use two product codes so distinct counts are exercised.
            "ProductCD": ["W", "C", "W", "C", "W", "C"],
            # Keep the address constant so new-address flags stay zero after cold start.
            "addr2": [87.0] * 6,
            # Keep one distance defined.
            "dist1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            # Keep the second distance missing.
            "dist2": [np.nan] * 6,
            # Keep the purchaser email constant.
            "P_emaildomain": ["gmail.com"] * 6,
            # Alternate the recipient email so edges are exercised.
            "R_emaildomain": ["r1.example", "r2.example", "r1.example", "r2.example", "r1.example", "r2.example"],
        }
    )


# Convert a list of engine feature dicts into a DataFrame keyed by event order.
def _engine_frame(sorted_frame, encoder):
    # Build a fresh engine so state matches the independent run.
    engine = IEEECISStateEngine(encoder)
    # Store one feature dict per row.
    rows = []
    # Iterate the sorted frame in event order.
    for record in sorted_frame.to_dict("records"):
        # Build the engine event from the frame record.
        event = {
            # Preserve the transaction id.
            "TransactionID": int(record["TransactionID"]),
            # Preserve the event order.
            "event_sequence": int(record["event_sequence"]),
            # Preserve the hour bucket.
            "step": int(record["step"]),
            # Preserve the entity key.
            "entity_key": record["entity_key"],
            # Preserve the amount.
            "amount": float(record["amount"]),
            # Preserve the product code.
            "ProductCD": record["ProductCD"],
            # Preserve the address value, converting NaN to None.
            "addr2": None if pd.isna(record["addr2"]) else float(record["addr2"]),
            # Preserve the first distance.
            "dist1": None if pd.isna(record["dist1"]) else float(record["dist1"]),
            # Preserve the second distance.
            "dist2": None if pd.isna(record["dist2"]) else float(record["dist2"]),
            # Preserve the purchaser email.
            "P_emaildomain": record["P_emaildomain"],
            # Preserve the recipient email.
            "R_emaildomain": record["R_emaildomain"],
        }
        # Add the computed features.
        rows.append(engine.process_event(event))
    # Return a DataFrame in the same row order.
    return pd.DataFrame(rows)


# Hold the independent recompute tests.
class IndependentRecomputeTests(unittest.TestCase):
    # Verify the naive recompute matches the engine on every feature for the fixture.
    def test_naive_matches_engine(self):
        # Build the encoder from the fixture vocabulary.
        encoder = M1Encoder.from_rows(_encoder_rows(), min_frequency=MIN_CATEGORY_FREQUENCY)
        # Build the sorted frame.
        sorted_frame = _sorted_frame()
        # Compute the engine frame.
        engine_frame = _engine_frame(sorted_frame, encoder)
        # Compute the naive frame for every position.
        naive_frame = naive_feature_frame(
            sorted_frame,
            positions=list(range(len(sorted_frame))),
            key_column="entity_key",
            encoder=encoder,
        )
        # Compare every feature column.
        result = compare_feature_frames(engine_frame, naive_frame)
        # Require no mismatches.
        self.assertEqual(result["mismatch_count"], 0, msg=str(result["examples"][:5]))

    # Verify a deliberate difference is reported as a mismatch.
    def test_compare_reports_mismatch(self):
        # Build two tiny aligned frames with one difference.
        left = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, 3.0]})
        # Change one value on the right.
        right = pd.DataFrame({"a": [1.0, 5.0], "b": [np.nan, 3.0]})
        # Compare the frames.
        result = compare_feature_frames(left, right)
        # Require exactly one mismatched value.
        self.assertEqual(result["mismatch_count"], 1)


# Hold the feature-name audit tests.
class FeatureNameAuditTests(unittest.TestCase):
    # Verify forbidden and target-like names are reported.
    def test_forbidden_names(self):
        # Name a set of columns containing raw keys, a label, and a target-like name.
        columns = ["amount", "card1", "TransactionDT", "isFraud", "target_score"]
        # Run the audit.
        violations = audit_feature_names(columns)
        # Require the exact forbidden names to be reported.
        self.assertIn("card1", violations["forbidden_exact"])
        # Require the timestamp to be reported.
        self.assertIn("TransactionDT", violations["forbidden_exact"])
        # Require the label to be reported.
        self.assertIn("isFraud", violations["forbidden_exact"])
        # Require the target-like substring to be reported.
        self.assertIn("target_score", violations["target_like"])

    # Verify ordinary feature names pass.
    def test_normal_names_pass(self):
        # Use ordinary layer names.
        columns = ["amount", "log_amount", "entity_tx_count_24", "recipient_novelty_ratio"]
        # Run the audit.
        violations = audit_feature_names(columns)
        # Require no exact forbidden name.
        self.assertEqual(violations["forbidden_exact"], [])
        # Require no target-like name.
        self.assertEqual(violations["target_like"], [])


# Hold the single-feature AUC tests.
class SingleFeatureAucTests(unittest.TestCase):
    # Verify a perfect feature gets an AUC of one and a constant feature gets NaN.
    def test_auc_table(self):
        # Build labels with two positives and two negatives.
        labels = pd.Series([0, 1, 0, 1])
        # Build one perfect feature and one constant feature.
        features = pd.DataFrame(
            {
                # The perfect feature orders negatives below positives.
                "perfect": [0.0, 1.0, 0.0, 1.0],
                # The constant feature carries no signal.
                "constant": [5.0, 5.0, 5.0, 5.0],
            }
        )
        # Compute the AUC table.
        table = single_feature_auc_table(features, labels)
        # Index the table by feature name.
        indexed = table.set_index("feature")
        # Require a perfect AUC.
        self.assertAlmostEqual(indexed.loc["perfect", "auc"], 1.0)
        # Require a chance-level AUC for the constant feature.
        self.assertAlmostEqual(indexed.loc["constant", "auc"], 0.5)
        # Require the perfect feature to be flagged at the high end.
        self.assertTrue(bool(indexed.loc["perfect", "flagged"]))
        # Require the constant feature to use all four rows.
        self.assertEqual(int(indexed.loc["constant", "n_used"]), 4)
        # Require the constant feature not to be flagged.
        self.assertFalse(bool(indexed.loc["constant", "flagged"]))

    # Verify a strong but inverted feature is flagged at the low end.
    def test_low_auc_flag(self):
        # Build labels with two positives and two negatives.
        labels = pd.Series([0, 1, 0, 1])
        # Build a perfectly inverted feature.
        features = pd.DataFrame({"inverted": [1.0, 0.0, 1.0, 0.0]})
        # Compute the AUC table.
        table = single_feature_auc_table(features, labels)
        # Require the inverted feature to be flagged.
        self.assertTrue(bool(table.loc[0, "flagged"]))
        # Require an AUC of zero.
        self.assertAlmostEqual(table.loc[0, "auc"], 0.0)


# Hold the train-only label loader tests.
class TrainLabelLoaderTests(unittest.TestCase):
    # Verify validation and test labels are not retained by the AUC-scan loader.
    def test_train_labels_for_order_retains_train_rows_only(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            # Resolve the raw fixture path.
            path = Path(directory) / "raw.csv"
            # Write train labels plus deliberately unusable validation and test labels.
            pd.DataFrame(
                {
                    "TransactionID": [1, 2, 3, 4, 5, 6],
                    "TransactionDT": [100, 101, 11093713, 11093714, 13452422, 13452423],
                    "isFraud": [0, 1, "SENTINEL", "SENTINEL", "SENTINEL", "SENTINEL"],
                }
            ).to_csv(path, index=False)
            # Build the ordered frame with the frozen train mask.
            ordered = pd.DataFrame(
                {
                    "TransactionID": [1, 2, 3, 4, 5, 6],
                    "window": ["train", "train", "validation", "validation", "test", "test"],
                }
            )
            # Load the aligned train labels.
            aligned = train_labels_for_order(path, ordered)
            # Confirm the train labels are intact.
            self.assertEqual(aligned.iloc[:2].tolist(), [0, 1])
            # Confirm no validation or test label was retained.
            self.assertEqual(int(aligned.isna().sum()), 4)
            # Confirm the sentinel value never entered the aligned series.
            self.assertFalse(aligned.astype(str).str.contains("SENTINEL").any())


# Run the tests when this module is executed directly.
if __name__ == "__main__":
    # Start the standard unittest runner.
    unittest.main()
