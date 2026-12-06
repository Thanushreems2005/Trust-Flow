import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from src.data.synthetic.diagnose_ato_dataset import main


EXPECTED_REPORTS = {
    "dataset_column_overview.csv",
    "transaction_amount_statistics.csv",
    "transaction_type_distribution.csv",
    "transaction_amount_percentiles.csv",
    "recipient_class_sampling.csv",
    "account_velocity_diagnostics.csv",
    "amount_deviation_diagnostics.csv",
    "recipient_familiarity_summary.csv",
    "recipient_familiarity_transactions.csv",
    "transaction_type_deviation_diagnostics.csv",
    "ato_legitimate_normal_comparison.csv",
    "account_balance_summary.csv",
    "temporal_transaction_distribution.csv",
    "scenario_temporal_distribution.csv",
}


def fixture_row(
    step,
    event_sequence,
    transaction_type,
    amount,
    sender,
    sender_old,
    sender_new,
    recipient,
    recipient_old,
    recipient_new,
    scenario,
    is_ato,
    compromised,
):
    return {
        "step": step,
        "event_sequence": event_sequence,
        "type": transaction_type,
        "amount": amount,
        "nameOrig": sender,
        "oldbalanceOrg": sender_old,
        "newbalanceOrig": sender_new,
        "nameDest": recipient,
        "oldbalanceDest": recipient_old,
        "newbalanceDest": recipient_new,
        "isFraud": None,
        "isFlaggedFraud": None,
        "isATO": is_ato,
        "ato_scenario": scenario,
        "dataset_source": "synthetic",
        "account_compromised": compromised,
    }


def fixture_rows(broken=False):
    rows = [
        fixture_row(
            1, 1, "PAYMENT", 100.0, "C1", 1_000_000.0, 999_900.0,
            "M1", 500_000.0, 500_100.0, "normal_history", 0, 0,
        ),
        fixture_row(
            2, 2, "TRANSFER", 100.0, "C1", 999_900.0, 999_800.0,
            "C2", 500_000.0, 500_100.0, "normal_history", 0, 0,
        ),
        fixture_row(
            167, 3, "CASH_OUT", 100.0, "C1", 999_800.0, 999_700.0,
            "M2", 500_000.0, 500_100.0, "normal_history", 0, 0,
        ),
        fixture_row(
            168, 4, "DEBIT", 100.0, "C1", 999_700.0, 999_600.0,
            "C3", 500_000.0, 500_100.0, "normal_history", 0, 0,
        ),
        fixture_row(
            169, 5, "TRANSFER", 100.0, "C1", 999_600.0, 999_500.0,
            "C4", 500_000.0, 500_100.0, "ato_velocity_burst", 1, 1,
        ),
        fixture_row(
            170, 6, "TRANSFER", 300.0, "C1", 999_500.0, 999_200.0,
            "C5", 500_000.0, 500_300.0, "ato_amount_deviation", 1, 1,
        ),
        fixture_row(
            171, 7, "PAYMENT", 100.0, "C1", 999_200.0, 999_100.0,
            "M3", 500_000.0, 500_100.0, "ato_unfamiliar_recipient", 1, 1,
        ),
        fixture_row(
            172, 8, "CASH_OUT", 100.0, "C1", 999_100.0, 999_000.0,
            "C6", 500_000.0, 500_100.0,
            "ato_transaction_type_deviation", 1, 1,
        ),
        fixture_row(
            173, 9, "TRANSFER", 100.0, "C1", 999_000.0, 998_900.0,
            "C7", 500_000.0, 500_100.0, "legitimate_velocity", 0, 0,
        ),
        fixture_row(
            174, 10, "TRANSFER", 300.0, "C1", 998_900.0, 998_600.0,
            "C8", 500_000.0, 500_300.0, "legitimate_large_amount", 0, 0,
        ),
        fixture_row(
            175, 11, "PAYMENT", 100.0, "C1", 998_600.0, 998_500.0,
            "M4", 500_000.0, 500_100.0,
            "legitimate_new_recipients", 0, 0,
        ),
        fixture_row(
            176, 12, "DEBIT", 100.0, "C1", 998_500.0, 998_400.0,
            "C9", 500_000.0, 500_100.0,
            "legitimate_type_variation", 0, 0,
        ),
        fixture_row(
            192, 13, "PAYMENT", 100.0, "C1", 998_400.0, 998_300.0,
            "M5", 500_000.0, 500_100.0, "background_activity", 0, 0,
        ),
    ]
    if broken:
        rows[0]["newbalanceOrig"] -= 1.0
    return rows


def write_fixture(path, broken=False):
    pd.DataFrame(fixture_rows(broken)).to_csv(path, index=False)


def run_default(csv_path, output_dir):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main([
            "--input",
            str(csv_path),
            "--output-dir",
            str(output_dir),
        ])
    return buffer.getvalue()


def parse_tally(output):
    match = re.search(r"Checks: (\d+) PASS, (\d+) FAIL", output)
    if match is None:
        raise AssertionError("No check tally found in output.")
    return int(match.group(1)), int(match.group(2))


class DiagnoseAtoDatasetTests(unittest.TestCase):
    def test_default_run_creates_no_files_and_prints_tally(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "fixture.csv"
            output_dir = root / "diagnostics"
            write_fixture(csv_path)

            output = run_default(csv_path, output_dir)

            self.assertFalse(output_dir.exists())
            self.assertEqual([path.name for path in root.iterdir()], ["fixture.csv"])
            self.assertIn("Reports: not written (use --save).", output)
            self.assertNotIn("Saved report:", output)
            self.assertNotIn("Data types:", output)
            passed, failed = parse_tally(output)
            self.assertGreaterEqual(passed, 0)
            self.assertGreaterEqual(failed, 0)

    def test_save_creates_expected_csv_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "fixture.csv"
            output_dir = root / "diagnostics"
            write_fixture(csv_path)

            buffer = io.StringIO()
            with redirect_stdout(buffer):
                main([
                    "--input",
                    str(csv_path),
                    "--save",
                    "--output-dir",
                    str(output_dir),
                ])
            output = buffer.getvalue()

            self.assertTrue(output_dir.is_dir())
            self.assertIn("Saved report:", output)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                EXPECTED_REPORTS,
            )
            for filename in EXPECTED_REPORTS:
                report = pd.read_csv(output_dir / filename)
                self.assertFalse(report.empty)

    def test_broken_fixture_prints_fail_and_tally_counts_it(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            clean_csv = root / "clean.csv"
            broken_csv = root / "broken.csv"
            write_fixture(clean_csv)
            write_fixture(broken_csv, broken=True)

            clean_output = run_default(clean_csv, root / "clean_diagnostics")
            broken_output = run_default(
                broken_csv,
                root / "broken_diagnostics",
            )

            self.assertIn(
                "FAIL - Sender balance continuity issues found.",
                broken_output,
            )
            clean_passed, clean_failed = parse_tally(clean_output)
            broken_passed, broken_failed = parse_tally(broken_output)
            self.assertTrue(
                (
                    broken_passed,
                    broken_failed,
                )
                != (
                    clean_passed,
                    clean_failed,
                )
            )
            self.assertGreater(broken_failed, clean_failed)
            self.assertGreater(broken_failed, 0)


if __name__ == "__main__":
    unittest.main()
