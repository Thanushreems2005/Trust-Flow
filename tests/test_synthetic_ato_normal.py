# Purpose: Test the synthetic ATO normal-history generator helpers and validator.
# Inputs: Small hand-built DataFrames and deterministic random seeds.
# Outputs: Unit-test pass/fail results.
# How to run: python -m unittest tests.test_synthetic_ato_normal -v
# Used by: the full project test suite and the Part 2 acceptance run.

# Use the standard library test framework already used by the project.
import unittest

# Use a seeded random source for deterministic helper tests.
import random

# Build small validation fixtures with pandas.
import pandas as pd

# Import constants used by the helper assertions.
from src.data.synthetic_ato.config import (
    HISTORY_STEPS,
    MAX_NORMAL_TX_PER_STEP,
    MAX_TRANSACTION_AMOUNT,
    MIN_TRANSACTION_AMOUNT,
    OUTPUT_COLUMNS,
)

# Import the private helpers that the tests exercise directly.
from src.data.synthetic_ato.step01_generate_normal_histories import (
    _draw_amount,
    _simulate_activity,
)

# Import the validator under test.
from src.data.synthetic_ato.validate_normal_histories import validate_normal_histories


# Build a small but valid normal-history fixture with 60 rows per customer.
def _make_valid_history():
    # Define the two customer senders used by the fixture.
    customers = ["C000001", "C000002"]
    # Define one merchant recipient per customer to keep continuity simple.
    merchants = ["M00001", "M00002"]
    # Start each customer with a comfortable balance.
    initial_balance = 10_000.0
    # Use a fixed cent-rounded amount per transaction.
    amount = 100.0
    # Collect fixture rows in global event order.
    rows = []
    # Start the contiguous event sequence at one.
    event_sequence = 1
    # Emit one transaction per customer per step.
    for index in range(60):
        # Emit both customers at the same step in a stable order.
        for customer_index, customer in enumerate(customers):
            # Compute the sender opening balance before this payment.
            sender_opening = initial_balance - index * amount
            # Compute the sender closing balance after this payment.
            sender_closing = sender_opening - amount
            # Compute the merchant opening balance before this receipt.
            recipient_opening = index * amount
            # Compute the merchant closing balance after this receipt.
            recipient_closing = recipient_opening + amount
            # Append one fully populated normal-history row.
            rows.append({
                "step": index + 1,
                "event_sequence": event_sequence,
                "type": "PAYMENT",
                "amount": amount,
                "nameOrig": customer,
                "oldbalanceOrg": sender_opening,
                "newbalanceOrig": sender_closing,
                "nameDest": merchants[customer_index],
                "oldbalanceDest": recipient_opening,
                "newbalanceDest": recipient_closing,
                "isFraud": None,
                "isFlaggedFraud": None,
                "isATO": 0,
                "ato_scenario": "normal_history",
                "dataset_source": "synthetic",
                "account_compromised": 0,
                "window": "history",
                "recipient_kind": "merchant",
                "ato_signals": "normal",
            })
            # Advance the event sequence after each row.
            event_sequence += 1
    # Return the fixture with the exact expected column order.
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# A fixed profile used by the amount and activity tests.
_AMOUNT_PROFILE = {
    "amount_median": 5_000.0,
    "amount_sigma": 0.60,
    "active_prob_in": 0.50,
    "active_prob_out": 0.50,
    "home_window_start": 0,
    "home_window_length": 12,
}


# Test the validator and helper behaviour.
class TestSyntheticAtoNormal(unittest.TestCase):
    # Verify that a well-formed fixture passes every check.
    def test_validator_accepts_valid_fixture(self):
        # Build the valid fixture.
        frame = _make_valid_history()
        # Run all validator checks.
        errors = validate_normal_histories(frame)
        # Assert that no error was reported.
        self.assertEqual(errors, [])

    # Verify that the validator reports a missing required column.
    def test_validator_rejects_missing_column(self):
        # Build the valid fixture.
        frame = _make_valid_history()
        # Remove one required audit column.
        frame = frame.drop(columns=["recipient_kind"])
        # Run the validator checks.
        errors = validate_normal_histories(frame)
        # Assert that the schema failure is reported.
        self.assertTrue(any("Missing required columns" in error for error in errors))

    # Verify that the validator reports a self-transfer.
    def test_validator_rejects_self_transfer(self):
        # Build the valid fixture.
        frame = _make_valid_history()
        # Turn the first recipient into the sender.
        frame.loc[0, "nameDest"] = frame.loc[0, "nameOrig"]
        # Run the validator checks.
        errors = validate_normal_histories(frame)
        # Assert that the self-transfer failure is reported.
        self.assertTrue(any("Self-transfers" in error for error in errors))

    # Verify that the validator reports a duplicate event sequence.
    def test_validator_rejects_duplicate_sequence(self):
        # Build the valid fixture.
        frame = _make_valid_history()
        # Duplicate the first sequence value on the second row.
        frame.loc[1, "event_sequence"] = frame.loc[0, "event_sequence"]
        # Run the validator checks.
        errors = validate_normal_histories(frame)
        # Assert that the duplicate-sequence failure is reported.
        self.assertTrue(any("Duplicate event_sequence" in error for error in errors))

    # Verify that amount draws stay positive, bounded, and cent-rounded.
    def test_draw_amount_respects_limits(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Draw a batch of amounts with a fixed budget.
        amounts = [
            _draw_amount(_AMOUNT_PROFILE, 4_000_000.0, 1_000, rng)
            for _ in range(200)
        ]
        # Assert that every amount meets the lower bound.
        self.assertTrue(all(amount >= MIN_TRANSACTION_AMOUNT for amount in amounts))
        # Assert that every amount meets the upper bound.
        self.assertTrue(all(amount <= MAX_TRANSACTION_AMOUNT for amount in amounts))
        # Assert that every amount is cent-rounded.
        self.assertTrue(all(round(amount, 2) == amount for amount in amounts))

    # Verify that activity slots stay inside the history and obey the per-step cap.
    def test_activity_slots_respect_bounds_and_cap(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Simulate activity for the fixed profile.
        slots = _simulate_activity(_AMOUNT_PROFILE, rng)
        # Assert that every slot is inside the history window.
        self.assertTrue(all(1 <= step <= HISTORY_STEPS for step in slots))
        # Count how many slots each step received.
        per_step = pd.Series(slots).value_counts()
        # Assert that no step exceeds the configured normal burst cap.
        self.assertLessEqual(int(per_step.max()), MAX_NORMAL_TX_PER_STEP)
        # Assert that the profile produced at least the minimum normal activity.
        self.assertGreaterEqual(len(slots), 60)


# Run the tests when this file is executed directly.
if __name__ == "__main__":
    # Start unittest's command-line runner.
    unittest.main()
