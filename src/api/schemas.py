# Purpose: Define strict Pydantic request and response schemas for the A13a /score and /health endpoints.
# Inputs: JSON transaction fields (step, event_sequence, nameOrig, nameDest, type, amount) plus model, and response payloads from scoring.
# Outputs: Validated request models, model_dump event dictionaries, and typed response models with no extra request fields.
# How to run: Imported by src/api/app.py; invalid request payloads become FastAPI 422 responses automatically.
# Used by: the A13a FastAPI scoring service and tests/test_api_service.py.

# Use math for finite amount checks before the feature engine sees a value.
import math

# Use Pydantic strict field types and field validators for request validation.
from typing import Union

# Import the Pydantic base model, strict scalar types, validators, and extra-field policy.
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

# Define the accepted account-id union without bool coercion.
AccountId = Union[StrictStr, StrictInt]


# Define one strict /score request body matching the six-field event contract plus model.
class ScoreRequest(BaseModel):
    # Forbid extra keys so label, audit, and balance fields return 422 automatically.
    model_config = ConfigDict(extra="forbid")

    # Require a non-empty model selector string; app logic maps unknown values to 400.
    model: StrictStr

    # Require a non-negative integer step matching StateEngine input.
    step: StrictInt = Field(ge=0)

    # Require a non-negative integer event sequence matching StateEngine input.
    event_sequence: StrictInt = Field(ge=0)

    # Require a non-empty string or integer sender identity.
    nameOrig: AccountId

    # Require a non-empty string or integer recipient identity.
    nameDest: AccountId

    # Require a string transaction type; membership is checked by the event contract.
    type: StrictStr

    # Require an int or float amount, excluding bool, then validate finiteness and sign below.
    amount: Union[StrictInt, StrictFloat]

    # Reject empty account ids before the event contract runs.
    @field_validator("nameOrig", "nameDest")
    @classmethod
    def validate_account_id(cls, value):
        # Reject an empty string sender or recipient identity.
        if isinstance(value, str) and not value:
            # Raise a validation error that FastAPI renders as 422.
            raise ValueError("account id must be a non-empty string or integer")
        # Return the validated value unchanged.
        return value

    # Reject negative, non-finite, or boolean amounts.
    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value):
        # Reject bool even though it is an int subclass in Python.
        if isinstance(value, bool):
            # Raise a validation error for boolean amounts.
            raise ValueError("amount must be a finite non-negative number")
        # Convert to float for finite and sign checks.
        number = float(value)
        # Reject NaN, infinity, and negative amounts.
        if not math.isfinite(number) or number < 0.0:
            # Raise a validation error that FastAPI renders as 422.
            raise ValueError("amount must be a finite non-negative number")
        # Return the checked float.
        return number


# Define one descriptive SHAP top-feature reason entry.
class ReasonItem(BaseModel):
    # Name the model feature selected by SHAP ranking.
    feature: str

    # Keep the signed SHAP contribution value rather than an absolute magnitude.
    shap_value: float

    # Provide the descriptive feature-text label, not a causal claim.
    reason: str


# Define the exact /score response body.
class ScoreResponse(BaseModel):
    # Return the frozen model positive-class probability as a float.
    score: float

    # Return the frozen decision threshold as a float.
    threshold: float

    # Return whether score >= threshold.
    flagged: bool

    # Return one of HOLD, VERIFY, or ALLOW from the config-driven fixed-cut rule.
    tier: str

    # Return up to three descriptive signed-SHAP feature entries.
    top3_reasons: list[ReasonItem]


# Define the exact /health response body.
class HealthResponse(BaseModel):
    # Report service status text.
    status: str

    # Report whether the frozen models are loaded.
    loaded: bool

    # Map model keys to display names.
    model_names: dict[str, str]

    # Map model keys to verified frozen artifact SHA-256 digests.
    hashes: dict[str, str]
