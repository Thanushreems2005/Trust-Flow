# Purpose: Verify the K2 CSV reader uses explicit usecols and never loads label or balance columns.
# Inputs: Tiny temporary CSV files with extra isFraud, isATO, and balance columns; no real data file is read.
# Outputs: unittest pass/fail results for the CSV usecols and PaySim sequence-derivation checks.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_csv -v
# Used by: the K2 streaming contract gate and the full repository test suite.

# Use tempfile so fixture CSVs never touch the repository data directory.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use pathlib for temporary fixture paths.
from pathlib import Path

# Use pandas to write temporary fixture CSVs with extra forbidden columns.
import pandas as pd

# Use mock to inspect the exact usecols argument passed to pandas.
from unittest import mock

# Import the reader and its expected column contracts under test.
from src.streaming.csv_events import (
    PAYSIM_COLUMNS,
    SYNTHETIC_COLUMNS,
    iter_csv_events,
)

# Import the contract fields so the test can assert the reader never adds extras.
from src.streaming.event_contract import EVENT_FIELDS


# Build a temporary CSV with extra forbidden columns that must never be selected.
def _write_fixture(path, include_sequence):
    # Build the base fixture columns in the same order as the synthetic CSV.
    columns = ["step", "nameOrig", "nameDest", "type", "amount"]
    # Add event_sequence only for the synthetic fixture.
    if include_sequence:
        # Insert the supplied sequence before the account columns.
        columns.insert(1, "event_sequence")
    # Start the fixture rows.
    rows = []
    # Add three rows with the base values.
    for index in range(3):
        # Build one row with the base columns.
        row = {
            "step": 1 + index,
            "nameOrig": f"S{index}",
            "nameDest": f"R{index}",
            "type": "CASH_OUT",
            "amount": 10.0 + index,
        }
        # Add the supplied sequence only for the synthetic fixture.
        if include_sequence:
            # Use a non-zero supplied sequence to prove it is not re-derived.
            row["event_sequence"] = 5 + index
        # Append the row to the fixture.
        rows.append(row)
    # Add the forbidden columns to the written header so they really exist in the CSV.
    columns.extend(
        ["isFraud", "isATO", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    )
    # Add label and balance columns that the reader must never select.
    for row in rows:
        # Add a label column.
        row["isFraud"] = "not-a-number"
        # Add a second label column.
        row["isATO"] = "not-a-number"
        # Add the four balance columns.
        row["oldbalanceOrg"] = "not-a-number"
        # Add the sender new balance column.
        row["newbalanceOrig"] = "not-a-number"
        # Add the recipient old balance column.
        row["oldbalanceDest"] = "not-a-number"
        # Add the recipient new balance column.
        row["newbalanceDest"] = "not-a-number"
    # Write the fixture with pandas for a valid CSV.
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


# Hold the CSV reader tests.
class StreamingCsvTests(unittest.TestCase):
    # Check PaySim usecols, derived event_sequence, and ignored forbidden columns.
    def test_paysim_reader_uses_usecols_and_derives_sequence(self):
        # Use a temporary directory for the fixture.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the fixture path.
            path = Path(tmp) / "paysim.csv"
            # Write the PaySim-style fixture without an event_sequence column.
            _write_fixture(path, include_sequence=False)
            # Wrap pandas so the test can inspect the exact usecols argument.
            with mock.patch("src.streaming.csv_events.pd.read_csv", wraps=pd.read_csv) as reader:
                # Read all fixture rows in small chunks.
                events = list(iter_csv_events(path, "paysim", chunksize=2))
            # Require exactly three events.
            self.assertEqual(len(events), 3)
            # Require a 0-based derived sequence.
            self.assertEqual([event["event_sequence"] for event in events], [0, 1, 2])
            # Require exactly the six contract fields.
            for event in events:
                # Compare the key set to the contract field set.
                self.assertEqual(set(event), set(EVENT_FIELDS))
            # Require at least one pandas read.
            self.assertGreaterEqual(reader.call_count, 1)
            # Check every chunk used the same explicit PaySim columns.
            for call in reader.call_args_list:
                # Compare the exact usecols list.
                self.assertEqual(list(call.kwargs["usecols"]), list(PAYSIM_COLUMNS))
            # Require the PaySim columns to exclude event_sequence and all labels.
            self.assertNotIn("event_sequence", PAYSIM_COLUMNS)
            # Require every forbidden name to be absent.
            self.assertFalse(set(PAYSIM_COLUMNS) & {"isFraud", "isATO", "oldbalanceOrg"})

    # Check synthetic usecols and preservation of the supplied event_sequence.
    def test_synthetic_reader_uses_usecols_and_preserves_sequence(self):
        # Use a temporary directory for the fixture.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the fixture path.
            path = Path(tmp) / "synthetic.csv"
            # Write the synthetic-style fixture with a supplied sequence.
            _write_fixture(path, include_sequence=True)
            # Wrap pandas so the test can inspect the exact usecols argument.
            with mock.patch("src.streaming.csv_events.pd.read_csv", wraps=pd.read_csv) as reader:
                # Read all fixture rows in small chunks.
                events = list(iter_csv_events(path, "synthetic_ato", chunksize=2))
            # Require exactly three events.
            self.assertEqual(len(events), 3)
            # Require the supplied 5, 6, 7 sequence values, not 0, 1, 2.
            self.assertEqual([event["event_sequence"] for event in events], [5, 6, 7])
            # Require exactly the six contract fields.
            for event in events:
                # Compare the key set to the contract field set.
                self.assertEqual(set(event), set(EVENT_FIELDS))
            # Require at least one pandas read.
            self.assertGreaterEqual(reader.call_count, 1)
            # Check every chunk used the same explicit synthetic columns.
            for call in reader.call_args_list:
                # Compare the exact usecols list.
                self.assertEqual(list(call.kwargs["usecols"]), list(SYNTHETIC_COLUMNS))
            # Require the synthetic columns to include event_sequence.
            self.assertIn("event_sequence", SYNTHETIC_COLUMNS)
            # Require every forbidden name to be absent.
            self.assertFalse(set(SYNTHETIC_COLUMNS) & {"isFraud", "isATO", "oldbalanceOrg"})


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
