import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.paysim.account_analysis import (
    analyze_account_activity,
    analyze_account_connections,
    analyze_recipient_amounts,
    analyze_sender_behavior,
    analyze_sender_recipient_novelty,
    analyze_velocity,
)
from src.data.paysim.fraud_analysis import (
    analyze_flag_agreement,
    analyze_fraud_by_type,
)
from src.data.paysim.temporal_analysis import (
    analyze_fraud_by_hour,
    analyze_hourly_transactions,
)
from src.data.paysim.transaction_analysis import (
    analyze_amounts,
    analyze_balance_consistency,
)
from src.data.paysim import __file__ as paysim_package_file
from src.data.paysim.paysim_io import dataset_path, project_root
from src.data.paysim.validate_paysim_raw import audit_dataset, verify_dataset


def sample_data() -> pd.DataFrame:
    """Small PaySim-shaped fixture with repeats, fraud labels, and step 28."""
    data = pd.DataFrame({
        "step": [28, 28, 29, 30, 30, 51],
        "nameOrig": ["A", "A", "A", "B", "C", "A"],
        "nameDest": ["X", "X", "Y", "X", "Z", "Y"],
        "type": ["TRANSFER", "CASH_OUT", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER"],
        "amount": [100.0, 50.0, 30.0, 200.0, 0.0, 30.0],
        "isFraud": [0, 1, 0, 1, 0, 0],
        "isFlaggedFraud": [0, 0, 1, 1, 0, 0],
        "oldbalanceOrg": [200.0, 150.0, 130.0, 300.0, 100.0, 130.0],
        "newbalanceOrig": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "oldbalanceDest": [0.0] * 6,
        "newbalanceDest": [100.0, 50.0, 30.0, 200.0, 0.0, 30.0],
    })
    return data


class PaysimAnalysisTests(unittest.TestCase):
    def test_amount_metrics_match_original_grouping_formulas(self) -> None:
        df = sample_data()
        results = analyze_amounts(df)
        expected = df.groupby("isFraud")["amount"].agg(
            ["count", "mean", "median", "min", "max"]
        )
        pd.testing.assert_frame_equal(results["by_fraud"], expected)
        pd.testing.assert_frame_equal(
            results["by_type"],
            df.groupby("type")["amount"].agg(["count", "mean", "min", "max"]),
        )
        self.assertEqual(results["zero_count"], int((df["amount"] == 0).sum()))
        self.assertEqual(results["overall"]["median"], df["amount"].median())

    def test_fraud_label_tables_match_original_counts(self) -> None:
        df = sample_data()
        expected_flags = pd.crosstab(df["isFraud"], df["isFlaggedFraud"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        )
        pd.testing.assert_frame_equal(
            analyze_flag_agreement(df), expected_flags
        )
        result = analyze_fraud_by_type(df)
        self.assertEqual(result["Fraud"].sum(), int(df["isFraud"].sum()))
        self.assertAlmostEqual(
            result.loc["CASH_OUT", "Fraud_Percentage"], 100.0
        )

    def test_hourly_counts_rates_and_transaction_volume(self) -> None:
        df = sample_data()
        hourly = analyze_hourly_transactions(df)
        self.assertEqual(hourly.loc[28], 2)
        fraud = analyze_fraud_by_hour(df)
        self.assertEqual(fraud["hour_28"]["total_transactions"], 2)
        self.assertEqual(fraud["hour_28"]["fraud_rate"], 50.0)
        self.assertEqual(fraud["max_fraud_count_in_hour"], 1)

    def test_account_connections_and_activity(self) -> None:
        df = sample_data()
        activity = analyze_account_activity(df)
        connections = analyze_account_connections(df)
        self.assertEqual(activity["unique_senders"], 3)
        self.assertEqual(activity["unique_recipients"], 3)
        self.assertEqual(activity["unique_accounts_overall"], 6)
        self.assertEqual(connections["unique_sender_recipient_pairs"], 4)
        self.assertEqual(connections["repeated_pair_transactions"], 2)
        self.assertEqual(connections["maximum_distinct_senders"], 2)

    def test_novelty_and_velocity_counts(self) -> None:
        df = sample_data()
        novelty = analyze_sender_recipient_novelty(df)
        self.assertEqual(novelty["first_time_recipient_transactions"], 4)
        self.assertEqual(
            novelty["previously_contacted_recipient_transactions"], 2
        )
        self.assertEqual(
            int(novelty["novelty_by_fraud_label"].to_numpy().sum()), len(df)
        )

        velocity = analyze_velocity(df)
        self.assertEqual(velocity["sender_maximum_1h"], 2)
        self.assertEqual(velocity["sender_maximum_6h"], 3)
        self.assertEqual(velocity["recipient_maximum_1h"], 2)
        self.assertEqual(velocity["recipient_maximum_6h"], 3)

    def test_velocity_handles_empty_input(self) -> None:
        empty = pd.DataFrame(columns=["step", "nameOrig", "nameDest"])
        result = analyze_velocity(empty)
        self.assertTrue(result["sender_velocity"].empty)
        self.assertTrue(result["recipient_velocity"].empty)
        self.assertTrue(result["sender_top_10_by_24h"].empty)
        self.assertTrue(result["recipient_top_10_by_24h"].empty)
        self.assertEqual(result["sender_maximum_1h"], 1)
        self.assertEqual(result["recipient_maximum_1h"], 0)

    def test_sender_and_recipient_amount_summaries(self) -> None:
        df = sample_data()
        sender = analyze_sender_behavior(df)
        recipient = analyze_recipient_amounts(df)
        self.assertEqual(sender["repeated_senders"], 1)
        self.assertEqual(sender["repeated_senders_using_multiple_types"], 1)
        self.assertEqual(recipient["unique_recipients"], 3)
        self.assertEqual(recipient["recipients_with_multiple_transactions"], 2)

    def test_file_validation_streams_in_batches(self) -> None:
        df = sample_data()[["step", "type", "isFraud", "isFlaggedFraud"]]
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "paysim.csv"
            df.to_csv(path, index=False)
            verified = verify_dataset(path)
            audited = audit_dataset(path, chunksize=2)
        self.assertEqual(verified["total_records"], len(df))
        self.assertEqual(audited["total_rows"], len(df))
        self.assertEqual(audited["minimum_step"], 28)
        self.assertEqual(audited["maximum_step"], 51)

    def test_balance_consistency_uses_original_difference_tolerance(self) -> None:
        result = analyze_balance_consistency(sample_data())
        self.assertEqual(result["sender_matches_amount"], 6)
        self.assertEqual(result["receiver_matches_amount"], 6)

    def test_dataset_path_resolves_from_paysim_package_to_project_root(self) -> None:
        root = project_root()
        self.assertEqual(root, Path(paysim_package_file).resolve().parents[3])
        self.assertTrue((root / "src").is_dir())
        self.assertTrue((root / "tests").is_dir())
        self.assertEqual(dataset_path(), root / "data" / "raw" / "PS_20174392719_1491204439457_log.csv")


if __name__ == "__main__":
    unittest.main()
