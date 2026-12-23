# Purpose: Build the A13a FastAPI application with GET /health and POST /score using the frozen models and in-memory streaming state.
# Inputs: Frozen model/config registry loaded once at app creation, strict JSON request bodies, and six-field events validated by the streaming contract.
# Outputs: JSON health metadata, JSON score responses with tier and descriptive top-3 SHAP reasons, 400 for unknown models, 422 for invalid input, and no stack traces in responses.
# How to run: .venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# Used by: the A13a FastAPI scoring service and tests/test_api_service.py through FastAPI TestClient.

# Import FastAPI and HTTPException for the two endpoints and controlled error statuses.
from fastapi import FastAPI, HTTPException, Request

# Build plain JSON error bodies for unhandled exceptions without exposing tracebacks.
from fastapi.responses import JSONResponse

# Import the loader module so hash-mismatch tests can patch its module function before startup.
from src.api import model_loader

# Import the strict request and response schemas.
from src.api.schemas import HealthResponse, ScoreRequest, ScoreResponse

# Import the stateful scoring service and registration helper.
from src.api.scoring import ScoringService

# Import the event contract validator and dedicated contract error type.
from src.streaming.event_contract import EventContractError, validate_event


# Build the FastAPI app and load frozen models once unless a test supplies a registry.
def create_app(models=None):
    # Load both frozen models once when the caller does not supply an already loaded registry.
    if models is None:
        # Verify hashes and load adapters/backgrounds through the loader module.
        models = model_loader.load_models()
    # Create the process-local scoring service with fresh in-memory state engines.
    service = ScoringService(models)
    # Construct the FastAPI application.
    application = FastAPI(
        title="TrustFlow Scoring API",
        version="0.1.0",
        description=(
            "Single-event scoring with frozen Model A/Model B artifacts and " 
            "descriptive, non-causal SHAP top-3 reasons."
        ),
    )
    # Expose the loaded registry for the API parity test and startup diagnostics.
    application.state.models = models
    # Expose the scoring service for endpoint handlers.
    application.state.service = service

    # Define the health endpoint returning model names, hashes, and loaded=true.
    @application.get("/health", response_model=HealthResponse)
    def health():
        # Return the service health dictionary built from loaded metadata.
        return service.health()

    # Define the single-event scoring endpoint.
    @application.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest):
        # Normalise the requested model selector to lowercase for lookup.
        model_key = str(request.model).strip().lower()
        # Return 400 for any model selector outside the two frozen models.
        if not service.is_supported_model(model_key):
            # Raise a controlled 400 error naming the supported labels.
            raise HTTPException(
                status_code=400,
                detail="unknown model; expected 'a' or 'b'",
            )
        # Build the six-field event dictionary without the model selector.
        event_payload = request.model_dump(exclude={"model"})
        # Validate and score while mapping contract/order errors to 422 with no stack trace.
        try:
            # Run the strict six-field event contract before the state engine sees the payload.
            event = validate_event(event_payload)
            # Score the validated event through the stateful service.
            return service.score_event(model_key, event)
        # Catch event-contract failures and map them to invalid-input 422 responses.
        except EventContractError as error:
            # Return 422 with a plain detail message and no exception chain.
            raise HTTPException(status_code=422, detail=str(error)) from None
        # Catch engine state/order and validation value errors and map them to 422 responses.
        except ValueError as error:
            # Return 422 with a plain detail message and no exception chain.
            raise HTTPException(status_code=422, detail=str(error)) from None

    # Catch unexpected exceptions and return a minimal JSON 500 body without tracebacks.
    @application.exception_handler(Exception)
    async def unhandled_exception(_request: Request, _error: Exception):
        # Return a generic JSON error without exception text or a stack trace.
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    # Return the configured FastAPI application.
    return application


# Create the module-level app once for uvicorn and TestClient imports.
app = create_app()
