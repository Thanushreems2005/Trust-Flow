# Purpose: Define strict Pydantic request and response schemas for the A13a/A13b /score, /health, /monitor, and /alerts endpoints.
# Inputs: JSON transaction fields (step, event_sequence, nameOrig, nameDest, type, amount) plus model, and response payloads from scoring, monitoring, and the SQLite store.
# Outputs: Validated request models, model_dump event dictionaries, and typed response models with no extra request fields or raw account ids in alerts.
# How to run: Imported by src/api/app.py; invalid request payloads and invalid alert tiers become FastAPI 422 responses automatically.
# Used by: the A13a/A13b FastAPI scoring service and tests/test_api_service.py plus tests/test_api_monitor_store.py.

# Use math for finite amount checks before the feature engine sees a value.
import math

# Use Optional and Literal for the Model B shadow watchdog response and monitor fields.
from typing import Literal, Optional, Union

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


# Define the Model B shadow watchdog response object.
class WatchdogResponse(BaseModel):
    # Return the frozen IF anomaly score as a float.
    score: float

    # Return whether the IF score is at or above the fixed IF cut.
    would_alert: bool

    # Report that the watchdog is shadow-only and never changes logistic outputs.
    mode: Literal["shadow"]


# Define the /score response body with an optional Model B shadow watchdog.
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

    # Return the Model B shadow watchdog object; omitted for Model A.
    watchdog: Optional[WatchdogResponse] = None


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


# Define the separate Model B shadow monitor snapshot without fallback_recommended.
class ShadowSnapshot(BaseModel):
    # Report WARMING_UP, LOW, HIGH, or OK from the shadow rolling alert-volume rule.
    status: str

    # Report the shadow would_alert share over the retained rolling window.
    alert_rate: float

    # Report the shadow baseline alert rate from configs/api_if_cut.json.
    baseline_rate: float

    # Report how many Model B events are currently retained in the shadow window.
    window_size: int


# Define one per-model /monitor snapshot with the five logistic monitor fields.
class MonitorSnapshot(BaseModel):
    # Report WARMING_UP, LOW, HIGH, or OK from the rolling alert-volume rule.
    status: str

    # Report the flagged share over the retained rolling window.
    alert_rate: float

    # Report the DEV-only baseline alert rate from configs/api_monitor.json.
    baseline_rate: float

    # Report how many scored events are currently retained in the window.
    window_size: int

    # Report a HIGH-only flag; this is not an implementation of the S2 policy.
    fallback_recommended: bool

    # Report the separate Model B shadow monitor snapshot; omitted for Model A.
    shadow: Optional[ShadowSnapshot] = None


# Define one /alerts row with only aggregate stored fields and no raw account ids.
class AlertItem(BaseModel):
    # Identify the stored scored_event row.
    id: int

    # Identify which frozen model scored the event.
    model: str

    # Report the UTC scoring timestamp.
    scored_at: str

    # Report the frozen model score.
    score: float

    # Report the HOLD or VERIFY alert tier.
    tier: str

