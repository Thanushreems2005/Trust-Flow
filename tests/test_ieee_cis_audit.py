# Purpose: Test the IEEE-CIS audit helpers before the audit script exists.
# Inputs: Small hand-built DataFrames and temporary files.
# Outputs: Unit-test pass/fail results.
# How to run: python -m unittest tests.test_ieee_cis_audit -v
# Used by: the full project test suite and the Round I1 data audit.

# Use the standard library test framework already used by the project.
import unittest

# Build temporary files for the hash test.
import tempfile

# Resolve temporary paths.
from pathlib import Path

# Build and compare small fixtures with pandas.
import pandas as pd

# Import the audit helpers under test.
from src.data.ieee_cis.audit_ieee_cis import (
    assign_time_windows,
    duplicate_transaction_id_count,
    entity_coverage,
    fraud_by_category,
    fraud_by_week,
    fraud_summary,
    identity_join_coverage,
    missingness_by_group,
    select_entity_key,
    sha256_file,
    split_window_summary,
    time_span_days,
    time_split_bounds,
)


# Build a small labeled transaction fixture.
def _transaction_frame():
    # Return rows with known fraud labels and integer timestamps.
    return pd.DataFrame(
        {
            # Use unique identifiers except where a duplicate is tested.
            "TransactionID": [1, 2, 3, 4, 5, 6, 2],
            # Mark known fraud rows for rate and split checks.
            "isFraud": [0, 1, 0, 0, 1, 0, 1],
            # Use timestamps inside one 7-day block plus one later row.
            "TransactionDT": [0, 100, 200, 300, 400, 500, 700],
            # Use two product codes so category grouping is testable.
            "ProductCD": ["W", "W", "C", "W", "C", "W", "C"],
            # Use two card values so entity grouping is testable.
            "card1": [10, 10, 20, 20, 30, 30, 40],
        }
    )


# Test the streaming file hash helper.
class HashTests(unittest.TestCase):
    # Verify the hash matches a known byte sequence.
    def test_sha256_file_matches_known_content(self):
        # Create a temporary directory.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve a temporary file path.
            path = Path(temporary) / "sample.csv"
            # Write a file with the ASCII bytes used in the known hash.
            path.write_bytes(b"abc")
            # Assert the documented SHA-256 for the three bytes.
            self.assertEqual(
                sha256_file(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )


# Test transaction-level summary helpers.
class SummaryTests(unittest.TestCase):
    # Verify identity coverage uses the transaction denominator.
    def test_identity_join_coverage(self):
        # Compute coverage with two of four transactions matched.
        result = identity_join_coverage([1, 2, 3, 4], [2, 4, 9])
        # Assert the matched transaction count.
        self.assertEqual(result["matched"], 2)
        # Assert the transaction denominator.
        self.assertEqual(result["total"], 4)
        # Assert the matched share.
        self.assertEqual(result["share"], 0.5)

    # Verify fraud counts, rate, and the do-nothing accuracy.
    def test_fraud_summary(self):
        # Compute fraud facts from the fixture.
        result = fraud_summary(_transaction_frame())
        # Assert the row count.
        self.assertEqual(result["total"], 7)
        # Assert the fraud count across all rows.
        self.assertEqual(result["fraud_count"], 3)
        # Assert the fraud rate as an exact fraction.
        self.assertAlmostEqual(result["fraud_rate"], 3 / 7)
        # Assert the do-nothing accuracy is one minus the fraud rate.
        self.assertAlmostEqual(result["do_nothing_accuracy"], 4 / 7)

    # Verify duplicate transaction identifiers are counted after the first.
    def test_duplicate_transaction_id_count(self):
        # Assert that only the repeated identifier is counted.
        self.assertEqual(duplicate_transaction_id_count(_transaction_frame()), 1)

    # Verify the timestamp span is reported in days from the minimum.
    def test_time_span_days(self):
        # Compute span facts from the fixture.
        result = time_span_days(_transaction_frame())
        # Assert the minimum day.
        self.assertEqual(result["min_day"], 0.0)
        # Assert the maximum day.
        self.assertAlmostEqual(result["max_day"], 700 / 86400)
        # Assert the span in days.
        self.assertAlmostEqual(result["span_days"], 700 / 86400)


# Test grouping helpers.
class GroupingTests(unittest.TestCase):
    # Verify fraud is grouped by product code.
    def test_fraud_by_category(self):
        # Compute product-code fraud facts.
        result = fraud_by_category(_transaction_frame(), "ProductCD")
        # Assert both product codes are present.
        self.assertEqual(set(result["ProductCD"]), {"W", "C"})
        # Assert the W row count.
        self.assertEqual(int(result.loc[result["ProductCD"] == "W", "rows"].iloc[0]), 4)
        # Assert the W fraud count.
        self.assertEqual(
            int(result.loc[result["ProductCD"] == "W", "fraud_count"].iloc[0]), 1
        )

    # Verify week buckets are anchored at the minimum timestamp.
    def test_fraud_by_week(self):
        # Build a frame with rows on both sides of one seven-day block.
        frame = pd.DataFrame(
            {
                # Place three rows in the first week and two in the second week.
                "TransactionDT": [0, 100, 200, 604800, 604801],
                # Give the first row of each week a fraud label.
                "isFraud": [1, 0, 0, 1, 0],
            }
        )
        # Compute week-level fraud facts.
        result = fraud_by_week(frame)
        # Assert the first week exists.
        self.assertIn(0, set(result["week"]))
        # Assert the second week exists because the last rows are past 7 days.
        self.assertIn(1, set(result["week"]))
        # Assert the first-week row count.
        self.assertEqual(int(result.loc[result["week"] == 0, "rows"].iloc[0]), 3)

    # Verify missingness is aggregated by the requested column groups.
    def test_missingness_by_group(self):
        # Build a frame with one missing value.
        frame = pd.DataFrame({"a": [1.0, None], "b": [1.0, 2.0]})
        # Count missing values per column.
        counts = frame.isna().sum()
        # Compute group-level missingness.
        result = missingness_by_group(
            counts,
            len(frame),
            {"group_a": ["a"], "group_ab": ["a", "b"]},
        )
        # Assert the single-column missing share.
        self.assertAlmostEqual(result.loc[result["group"] == "group_a", "missing_share"].iloc[0], 0.5)
        # Assert the two-column missing share.
        self.assertAlmostEqual(result.loc[result["group"] == "group_ab", "missing_share"].iloc[0], 0.25)


# Test the frozen time split helpers.
class TimeSplitTests(unittest.TestCase):
    # Verify cut points use the full observed time span.
    def test_time_split_bounds(self):
        # Compute the split boundaries.
        result = time_split_bounds(_transaction_frame())
        # Assert the minimum timestamp.
        self.assertEqual(result["min"], 0)
        # Assert the maximum timestamp.
        self.assertEqual(result["max"], 700)
        # Assert the first cut point.
        self.assertEqual(result["cut1"], 490)
        # Assert the second cut point.
        self.assertEqual(result["cut2"], 595)

    # Verify window labels use inclusive cut points.
    def test_assign_time_windows(self):
        # Assign window labels with simple cut points.
        labels = assign_time_windows(_transaction_frame(), 300, 500)
        # Assert the expected labels in fixture order.
        self.assertEqual(labels.tolist(), ["train"] * 4 + ["validation"] * 2 + ["test"])

    # Verify each time window reports rows, fraud, rate, and do-nothing accuracy.
    def test_split_window_summary(self):
        # Compute window-level facts.
        result = split_window_summary(_transaction_frame(), 300, 500)
        # Assert the window order is stable.
        self.assertEqual(result["window"].tolist(), ["train", "validation", "test"])
        # Assert the train row count.
        self.assertEqual(int(result.loc[result["window"] == "train", "rows"].iloc[0]), 4)
        # Assert the train fraud count.
        self.assertEqual(int(result.loc[result["window"] == "train", "fraud_count"].iloc[0]), 1)
        # Assert the train do-nothing accuracy.
        self.assertAlmostEqual(result.loc[result["window"] == "train", "do_nothing_accuracy"].iloc[0], 0.75)


# Test the proxy entity coverage helper.
class EntityCoverageTests(unittest.TestCase):
    # Build an ordered fixture with one dense key and two sparse keys.
    def _entity_frame(self):
        # Return rows where key ten has six transactions.
        return pd.DataFrame(
            {
                # Keep identifiers unique so order falls back to the timestamp.
                "TransactionID": [1, 2, 3, 4, 5, 6, 7, 8],
                # Place key ten before the train cut and key thirty after it.
                "TransactionDT": [1, 2, 3, 4, 5, 6, 3, 8],
                # Give key ten six rows, key twenty one row, and key thirty one row.
                "card1": [10, 10, 10, 10, 10, 10, 20, 30],
            }
        )

    # Verify unique, mean, median, prior, and test-overlap coverage.
    def test_entity_coverage(self):
        # Compute coverage for the single-card key.
        result = entity_coverage(
            self._entity_frame(),
            ["card1"],
            train_end=6,
            test_start=6,
            min_prior=5,
        )
        # Assert the unique key count.
        self.assertEqual(result["unique_keys"], 3)
        # Assert the mean transactions per key.
        self.assertAlmostEqual(result["mean_tx_per_key"], 8 / 3)
        # Assert the median transactions per key.
        self.assertEqual(result["median_tx_per_key"], 1.0)
        # Assert that only the sixth key-ten row has five earlier rows.
        self.assertAlmostEqual(result["share_rows_with_min_prior"], 1 / 8)
        # Assert that the only test-window key is unseen in train.
        self.assertAlmostEqual(result["share_test_keys_seen_in_train"], 0.0)

    # Verify a trivially huge key is not selected over a usable key.
    def test_select_entity_key_rejects_huge_group(self):
        # Build candidate statistics with one over-concentrated key.
        stats = [
            {
                "candidate": "A",
                "unique_keys": 1000,
                "max_group_share": 0.01,
                "share_rows_with_min_prior": 0.20,
                "share_test_keys_seen_in_train": 0.50,
            },
            {
                "candidate": "B",
                "unique_keys": 500,
                "max_group_share": 0.01,
                "share_rows_with_min_prior": 0.40,
                "share_test_keys_seen_in_train": 0.60,
            },
            {
                "candidate": "C",
                "unique_keys": 50,
                "max_group_share": 0.20,
                "share_rows_with_min_prior": 0.90,
                "share_test_keys_seen_in_train": 0.90,
            },
        ]
        # Assert the usable candidate with the best coverage wins.
        self.assertEqual(select_entity_key(stats), "B")


# Run the tests when this module is executed directly.
if __name__ == "__main__":
    # Start the standard unittest runner.
    unittest.main()
