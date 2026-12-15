# Purpose: Enforce the K2 six-field event contract without changing the feature engine.
# Inputs: In-memory event dictionaries from a CSV reader, producer, or test fixture; no labels or balances are accepted.
# Outputs: A validated six-field dict plus an event_id alias equal to event_sequence.
# How to run: Imported by the CSV reader, ordered producer, scorer, and tests/test_streaming_contract.py.
# Used by: the K2 streaming contract gate and the later K3-K6 streaming rounds.

# Use math to reject non-finite amounts before the engine sees them.
import math

# Import the frozen type vocabulary so the contract rejects unknown transaction types.
from src.feature_engineering.config import TYPE_CATEGORIES

# Import the engine's allowed and forbidden sets so the contract reuses them instead of copying names.
from src.feature_engineering.step01_state_engine import (
    ALLOWED_EVENT_KEYS,
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
)

# Fix the payload order to the six-field contract used by the engine and the spec.
EVENT_FIELDS = ("step", "event_sequence", "nameOrig", "nameDest", "type", "amount")


# Use a dedicated error type so callers can distinguish contract failures from engine order failures.
class EventContractError(ValueError):
    # Keep the standard exception behavior with a clear contract-specific name.
    pass


# Check an integer without accepting bool, which is an int subclass in Python.
def _is_int(value):
    # Require a real int and exclude bool deliberately.
    return isinstance(value, int) and not isinstance(value, bool)


# Check a string or integer account id without accepting bool or empty strings.
def _is_account_id(value):
    # Accept a non-empty string account id.
    if isinstance(value, str):
        # Require the string to carry at least one character.
        return bool(value)
    # Accept a real integer account id.
    if _is_int(value):
        # Return true for a valid integer id.
        return True
    # Reject every other account-id representation.
    return False


# Validate one event and return exactly the six contract fields in a fixed order.
def validate_event(event):
    # Require a mapping-like dict because the engine expects a dict.
    if not isinstance(event, dict):
        # Reject non-dict payloads before key inspection.
        raise EventContractError("event must be a dict")
    # Read the supplied key set once.
    supplied_keys = set(event)
    # Find any required key that is absent.
    missing_keys = ALLOWED_EVENT_KEYS - supplied_keys
    # Reject a missing required key with a clear list.
    if missing_keys:
        # Report the missing fields.
        raise EventContractError(f"event is missing required fields: {sorted(missing_keys)}")
    # Find any key outside the six-field contract.
    extra_keys = supplied_keys - ALLOWED_EVENT_KEYS
    # Reject labels, audits, balances, and metadata names as extras.
    if extra_keys:
        # Split the extras into the imported forbidden groups for a useful message.
        label_extras = sorted(extra_keys & FORBIDDEN_EVENT_KEYS)
        # Split out the imported balance extras.
        balance_extras = sorted(extra_keys & FORBIDDEN_BALANCE_KEYS)
        # Report the forbidden groups when any are present.
        if label_extras or balance_extras:
            # Raise with the imported names rather than a copied list.
            raise EventContractError(
                "event contains forbidden label/audit or balance fields: "
                f"labels={label_extras}, balances={balance_extras}"
            )
        # Reject any other extra field because the payload allows only six.
        raise EventContractError(f"event contains unsupported fields: {sorted(extra_keys)}")
    # Read the step for type and range checks.
    step = event["step"]
    # Require a non-negative integer step.
    if not _is_int(step) or step < 0:
        # Reject floats, strings, bools, and negative steps.
        raise EventContractError("step must be a non-negative integer")
    # Read the event sequence for type and range checks.
    event_sequence = event["event_sequence"]
    # Require a non-negative integer event sequence.
    if not _is_int(event_sequence) or event_sequence < 0:
        # Reject floats, strings, bools, and negative sequences.
        raise EventContractError("event_sequence must be a non-negative integer")
    # Require a valid sender account id.
    if not _is_account_id(event["nameOrig"]):
        # Reject missing, boolean, or composite sender identities.
        raise EventContractError("nameOrig must be a non-empty string or integer")
    # Require a valid recipient account id.
    if not _is_account_id(event["nameDest"]):
        # Reject missing, boolean, or composite recipient identities.
        raise EventContractError("nameDest must be a non-empty string or integer")
    # Require the transaction type to belong to the frozen vocabulary.
    if event["type"] not in TYPE_CATEGORIES:
        # Reject unknown transaction types before the engine hears about them.
        raise EventContractError(f"type must be one of {TYPE_CATEGORIES}")
    # Read the amount for numeric checks.
    amount = event["amount"]
    # Require a real int or float and exclude bool.
    if not isinstance(amount, (int, float)) or isinstance(amount, bool):
        # Reject strings, bools, and other non-numeric values.
        raise EventContractError("amount must be a finite non-negative number")
    # Require a finite and non-negative amount.
    if not math.isfinite(float(amount)) or amount < 0:
        # Reject NaN, infinity, and negative amounts.
        raise EventContractError("amount must be a finite non-negative number")
    # Return the validated values in the fixed contract order.
    return {field: event[field] for field in EVENT_FIELDS}


# Expose the D1 alias without adding event_id to the payload.
def event_id(event):
    # Validate first so the alias cannot be read from a malformed event.
    validated = validate_event(event)
    # Return the event_sequence value under the metadata name event_id.
    return validated["event_sequence"]
