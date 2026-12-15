# Purpose: Verify the K2 six-field streaming contract and the imported engine forbidden-key sets.
# Inputs: Tiny hand-made event dictionaries; no real CSV, label, balance, or test-score file is read.
# Outputs: unittest pass/fail results for the D1 schema and wrong-type guards.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_contract -v
# Used by: the K2 streaming contract gate and the full repository test suite.

# Use math for the NaN wrong-type case.
import math

# Use unittest to match the repository test style.
import unittest

# Import the emitted-type constant so this test also proves the config import path is live.
from src.feature_engineering.config import MODEL_A_EMITTED_TYPES, TYPE_CATEGORIES

# Import the engine contract sets rather than copying forbidden key names.
from src.feature_engineering.step01_state_engine import (
    ALLOWED_EVENT_KEYS,
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
)

# Import the K2 contract helpers under test.
from src.streaming.event_contract import (
    EVENT_FIELDS,
    EventContractError,
    event_id,
    validate_event,
)


# Build a fresh valid event so one test cannot mutate another test's fixture.
def _base_event():
    # Return exactly the six contract fields with simple values.
    return {
        "step": 1,
        "event_sequence": 0,
        "nameOrig": "S1",
        "nameDest": "R1",
        "type": "CASH_OUT",
        "amount": 10.0,
    }


# Hold the D1 contract tests.
class StreamingContractTests(unittest.TestCase):
    # Check that the accepted payload is exactly the six engine fields.
    def test_D1_event_contract_is_exactly_six_fields(self):
        # Build a valid event.
        event = _base_event()
        # Validate a copy through the public contract helper.
        validated = validate_event(event)
        # Require the six-field tuple to match the engine's allowed-key set.
        self.assertEqual(set(EVENT_FIELDS), ALLOWED_EVENT_KEYS)
        # Require validation to return exactly those six fields.
        self.assertEqual(set(validated), ALLOWED_EVENT_KEYS)
        # Require the alias rule event_id == event_sequence.
        self.assertEqual(event_id(validated), validated["event_sequence"])
        # Require event_id to remain metadata, not a payload field.
        self.assertNotIn("event_id", validated)
        # Require the valid payload to survive unchanged.
        self.assertEqual(validated, event)

    # Check that every imported label, audit, and balance key is rejected.
    def test_forbidden_label_balance_and_audit_keys_are_rejected(self):
        # Walk the engine's label/audit set without copying its names.
        for key in FORBIDDEN_EVENT_KEYS:
            # Build a fresh valid event for each forbidden key.
            event = _base_event()
            # Add the forbidden key with a harmless-looking value.
            event[key] = 0
            # Require the contract to reject the payload.
            with self.assertRaises(EventContractError):
                # Run the validator to trigger the rejection.
                validate_event(event)
        # Walk the engine's balance set without copying its names.
        for key in FORBIDDEN_BALANCE_KEYS:
            # Build a fresh valid event for each forbidden key.
            event = _base_event()
            # Add the forbidden balance key with a harmless-looking value.
            event[key] = 0.0
            # Require the contract to reject the payload.
            with self.assertRaises(EventContractError):
                # Run the validator to trigger the rejection.
                validate_event(event)
        # Build one event with an unsupported event_id payload field.
        event = _base_event()
        # Add the metadata name as a payload field.
        event["event_id"] = 0
        # Require the contract to reject the seventh field.
        with self.assertRaises(EventContractError):
            # Run the validator to trigger the rejection.
            validate_event(event)

    # Check that wrong field types are rejected before the engine sees them.
    def test_wrong_types_are_rejected(self):
        # Build one wrong-type case per contract field.
        cases = []
        # Reject a string step.
        event = _base_event()
        # Replace the integer step with a string.
        event["step"] = "1"
        # Add the case to the table.
        cases.append(("step-string", event))
        # Reject a boolean step even though bool is an int subclass.
        event = _base_event()
        # Replace the integer step with a boolean.
        event["step"] = True
        # Add the case to the table.
        cases.append(("step-bool", event))
        # Reject a float event_sequence.
        event = _base_event()
        # Replace the integer sequence with a float.
        event["event_sequence"] = 1.0
        # Add the case to the table.
        cases.append(("sequence-float", event))
        # Reject a missing sender identity.
        event = _base_event()
        # Replace the sender with None.
        event["nameOrig"] = None
        # Add the case to the table.
        cases.append(("sender-none", event))
        # Reject a list recipient identity.
        event = _base_event()
        # Replace the recipient with a list.
        event["nameDest"] = []
        # Add the case to the table.
        cases.append(("recipient-list", event))
        # Reject a type outside the frozen type vocabulary.
        event = _base_event()
        # Replace the type with an unknown value.
        event["type"] = "BOGUS"
        # Add the case to the table.
        cases.append(("type-unknown", event))
        # Reject a string amount.
        event = _base_event()
        # Replace the amount with a string.
        event["amount"] = "10.0"
        # Add the case to the table.
        cases.append(("amount-string", event))
        # Reject a boolean amount.
        event = _base_event()
        # Replace the amount with a boolean.
        event["amount"] = True
        # Add the case to the table.
        cases.append(("amount-bool", event))
        # Reject a non-finite amount.
        event = _base_event()
        # Replace the amount with NaN.
        event["amount"] = math.nan
        # Add the case to the table.
        cases.append(("amount-nan", event))
        # Walk every wrong-type case.
        for label, event in cases:
            # Require the contract to reject the specific case.
            with self.assertRaises(EventContractError, msg=label):
                # Run the validator to trigger the rejection.
                validate_event(event)

    # Check that the frozen type vocabulary stays available to the contract.
    def test_type_vocabulary_is_importable(self):
        # Require the known Model A types to belong to the frozen vocabulary.
        self.assertTrue(set(MODEL_A_EMITTED_TYPES).issubset(set(TYPE_CATEGORIES)))


# Run the tests when this file is invoked directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
