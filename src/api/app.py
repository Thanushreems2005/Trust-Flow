# Purpose: Build the A13a/A13b FastAPI application with GET /health, GET /ready, POST /score, GET /monitor, and GET /alerts using frozen models, in-memory or optionally journaled feature state, a rolling monitor, an aggregate SQLite store, optional shared API key auth, and opt-in exact-origin CORS.
# Inputs: Frozen model/config registry loaded once at app creation, strict JSON request bodies, six-field events validated by the streaming contract, DEV-only monitor baselines, temporary or configured SQLite paths, optional TRUSTFLOW_JOURNAL_KEY, optional TRUSTFLOW_API_KEY/X-API-Key values, optional TRUSTFLOW_CORS_ORIGINS exact origins, and GET /ready requests.
# Outputs: JSON health metadata, JSON readiness check results with 200/503 status, JSON score responses with tier and descriptive top-3 SHAP reasons, per-model monitor snapshots, recent alert lists, opt-in CORS response headers and key-free preflight responses, 400 for unknown models, 422 for invalid input, 503 for journal write failures, 401 for missing or wrong API keys when configured, startup ValueError for invalid CORS origins, and no stack traces in responses.
# How to run: .venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# Used by: the A13a/A13b FastAPI scoring service, tests/test_api_service.py, tests/test_api_monitor_store.py, tests/test_api_auth.py, tests/test_api_cors.py, tests/test_api_persistence.py, and tests/test_api_ready.py through FastAPI TestClient.

# Use contextlib.closing so short-lived readiness probe connections close explicitly.
import contextlib

# Use UTC timestamps for aggregate scored-event rows.
from datetime import datetime, timezone

# Use logging to record non-fatal store write failures and readiness failure classes.
import logging

# Use os to read the optional journal key from the environment without logging it.
import os

# Use sqlite3 for the no-write journal readiness transaction probe.
import sqlite3

# Use Optional and Literal so /alerts accepts only HOLD or VERIFY as a tier filter.
from typing import Literal, Optional

# Import FastAPI, Depends, HTTPException, Query, and Request for endpoints, auth dependencies, query constraints, and controlled error statuses.
from fastapi import Depends, FastAPI, HTTPException, Query, Request

# Build plain JSON error bodies for unhandled exceptions without exposing tracebacks.
from fastapi.responses import JSONResponse

# Import the optional API key dependency and startup warning helper.
from src.api.auth import log_auth_startup_status, require_api_key

# Import the opt-in CORS origin parser so startup rejects wildcard and malformed values.
from src.api.cors import load_cors_origins

# Import Starlette's CORS middleware for opt-in exact-origin browser access.
from starlette.middleware.cors import CORSMiddleware

# Import the monitor helpers that build logistic monitors and the separate shadow monitor.
from src.api import config, model_loader

# Import the opt-in SQLite journal and the write error mapped to HTTP 503.
from src.api.journal import EventJournal, JournalWriteError

# Import the strict request and response schemas including monitor and alert shapes.
from src.api.monitor import build_monitors, build_shadow_monitor

# Import the stateful scoring service with config-driven tiers and SHAP top reasons.
from src.api.schemas import (
    AlertItem,
    HealthResponse,
    MonitorSnapshot,
    ScoreRequest,
    ScoreResponse,
)

# Import the stdlib sqlite3 store that creates scored_events on startup.
from src.api.store import ScoreStore

# Import the stateful scoring service class and registration helper.
from src.api.scoring import ScoringService

# Import the event contract validator and dedicated contract error type.
from src.streaming.event_contract import EventContractError, validate_event

# Create a module logger for non-fatal store persistence failures.
LOGGER = logging.getLogger(__name__)


# Read the optional journal key bytes from the environment without logging the value.
def _read_journal_key():
    # Read the raw environment value without modifying or logging it.
    raw_key = os.environ.get("TRUSTFLOW_JOURNAL_KEY")
    # Treat unset or empty values as journal disabled.
    if not raw_key:
        # Return None so no journal tables are created when the key is absent.
        return None
    # Encode the non-empty key as UTF-8 bytes for EventJournal.
    return raw_key.encode("utf-8")


# Check that both model registry entries exist without re-hashing frozen artifacts.
def _check_models(models):
    # Require both supported model keys in the loaded registry.
    for key in ("a", "b"):
        # Treat a missing key or missing entry as a readiness failure.
        if not isinstance(models, dict) or key not in models or models[key] is None:
            # Raise a key error so readiness logs only the failure class name.
            raise KeyError(key)
    # Return True only when both registry entries are present.
    return True


# Probe the optional journal without changing rows or leaking paths or keys.
def _probe_journal(journal):
    # Report the documented disabled status immediately when the journal is off.
    if journal is None:
        # Return disabled without touching SQLite.
        return "disabled"
    # Run a rollback-only probe against the same journal database path.
    try:
        # Always close the short-lived probe connection after the transaction check.
        with contextlib.closing(
            sqlite3.connect(str(journal.db_path), timeout=5.0)
        ) as connection:
            # Acquire a write transaction without inserting or updating rows.
            connection.execute("BEGIN IMMEDIATE")
            # Read one metadata row to confirm the journal schema remains usable.
            metadata = connection.execute(
                "SELECT schema_version FROM journal_meta LIMIT 1"
            ).fetchone()
            # Roll back immediately so the probe leaves no persistent changes.
            connection.execute("ROLLBACK")
        # Require one metadata row so a missing journal schema fails readiness.
        if metadata is None:
            # Raise a SQLite error so only its class name is logged.
            raise sqlite3.DatabaseError("missing journal metadata")
    # Catch any probe failure and map it to the generic fail status word.
    except Exception as error:
        # Log only the failing exception class to avoid leaking paths, keys, or IDs.
        LOGGER.warning("readiness journal check failed: %s", type(error).__name__)
        # Return the documented generic failure status word.
        return "fail"
    # Return ok only after both the transaction probe and metadata check pass.
    return "ok"


# Build the FastAPI app and load frozen models once unless a test supplies a registry.
def create_app(models=None, db_path=None):
    # Log one startup warning when TRUSTFLOW_API_KEY is unset so operators know auth is disabled.
    log_auth_startup_status()
    # Read and validate opt-in CORS origins before any middleware is attached.
    cors_origins = load_cors_origins()
    # Emit one startup log line only when CORS is configured with exact origins.
    if cors_origins:
        # List only validated origin strings here so no key material is ever logged.
        LOGGER.info("CORS enabled for origins: %s", ", ".join(cors_origins))
    # Load both frozen models once when the caller does not supply an already loaded registry.
    if models is None:
        # Verify hashes and load adapters/backgrounds through the loader module.
        models = model_loader.load_models()
    # Load the committed DEV-only monitor baseline and database-path config.
    monitor_config = config.load_monitor_config()
    # Load the committed aggregate IF shadow cut config.
    if_cut_config = config.load_if_cut_config()
    # Build one in-memory rolling monitor per model from the validated config baselines.
    monitors = build_monitors(monitor_config)
    # Build the separate Model B shadow monitor from the IF cut config baseline.
    shadow_monitor = build_shadow_monitor(if_cut_config)
    # Resolve the SQLite path from the explicit override or the committed config default.
    database_path = config.get_database_path(monitor_config, override=db_path)
    # Read the optional journal key without logging its value.
    journal_key = _read_journal_key()
    # Create the journal only when the environment explicitly enables it.
    journal = (
        EventJournal(database_path, journal_key)
        if journal_key is not None
        else None
    )
    # Open the aggregate store and create scored_events if it is missing.
    store = ScoreStore(database_path)
    # Create the process-local scoring service, replaying journal state when enabled.
    service = ScoringService(models, journal=journal, journal_key=journal_key)
    # Construct the FastAPI application.
    application = FastAPI(
        title="TrustFlow Scoring API",
        version="0.2.0",
        description=(
            "Single-event scoring with frozen Model A/Model B artifacts, "
            "descriptive, non-causal SHAP top-3 reasons, rolling alert-volume "
            "monitoring, and aggregate SQLite alert history."
        ),
    )
    # Attach opt-in CORS middleware only when at least one exact origin is configured.
    if cors_origins:
        # Use the required methods, headers, and non-credentialed exact-origin policy.
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["X-API-Key", "Content-Type"],
            allow_credentials=False,
        )
    # Expose the loaded registry for the API parity test and startup diagnostics.
    application.state.models = models
    # Expose the scoring service for endpoint handlers.
    application.state.service = service
    # Expose the per-model rolling monitors for /monitor and /score updates.
    application.state.monitors = monitors
    # Expose the separate Model B shadow monitor for /monitor and /score updates.
    application.state.shadow_monitor = shadow_monitor
    # Expose the aggregate SQLite store for /alerts and /score persistence.
    application.state.store = store
    # Expose the optional journal for startup and runtime diagnostics.
    application.state.journal = journal

    # Define the health endpoint returning model names, hashes, and loaded=true.
    @application.get("/health", response_model=HealthResponse)
    def health():
        # Return the service health dictionary built from loaded metadata.
        return service.health()

    # Define the open readiness endpoint with no API key dependency and fixed check words.
    @application.get("/ready")
    def ready():
        # Collect check status words in the fixed models, store, journal order.
        checks = {}
        # Check model registry presence without re-hashing frozen artifacts.
        try:
            # Verify both registry entries are present in the loaded service registry.
            _check_models(service.models)
        # Map any model registry check failure to the generic fail word.
        except Exception as error:
            # Record the model check failure without exposing exception text.
            checks["models"] = "fail"
            # Log only the failing exception class for the model check.
            LOGGER.warning("readiness models check failed: %s", type(error).__name__)
        # Record models as ok when both entries are present.
        else:
            # Store the allowed success word for the model check.
            checks["models"] = "ok"
        # Run the store write probe that rolls back without changing rows.
        try:
            # Execute the no-write transaction probe on the configured store path.
            store.probe_writable()
        # Map any store probe failure to the generic fail word.
        except Exception as error:
            # Record the store check failure without exposing exception text or paths.
            checks["store"] = "fail"
            # Log only the failing exception class for the store check.
            LOGGER.warning("readiness store check failed: %s", type(error).__name__)
        # Record store as ok when the rollback probe completes.
        else:
            # Store the allowed success word for the store check.
            checks["store"] = "ok"
        # Run the optional journal readiness probe and store disabled, ok, or fail.
        checks["journal"] = _probe_journal(journal)
        # Overall readiness requires every check to be ok or explicitly disabled.
        is_ready = all(value in ("ok", "disabled") for value in checks.values())
        # Return 200 when ready and 503 when any check failed, with no extra fields.
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={"ready": is_ready, "checks": checks},
        )

    # Define the single-event scoring endpoint with required optional API key auth, aggregate persistence, and monitor updates.
    @application.post(
        "/score",
        response_model=ScoreResponse,
        response_model_exclude_none=True,
        dependencies=[Depends(require_api_key)],
    )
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
            response_body = service.score_event(model_key, event)
        # Catch event-contract failures and map them to invalid-input 422 responses.
        except EventContractError as error:
            # Return 422 with a plain detail message and no exception chain.
            raise HTTPException(status_code=422, detail=str(error)) from None
        # Catch journal write failures and return the generic 503 before state changes.
        except JournalWriteError:
            # Return 503 with a generic message and no exception chain or identifiers.
            raise HTTPException(status_code=503, detail="journal write failed") from None
        # Catch engine state/order and validation value errors and map them to 422 responses.
        except ValueError as error:
            # Return 422 with a plain detail message and no exception chain.
            raise HTTPException(status_code=422, detail=str(error)) from None
        # Update the scored model's rolling monitor before persistence so a store failure cannot skip it.
        monitors[model_key].record(bool(response_body["flagged"]))
        # Update the separate shadow monitor only for Model B events with a watchdog object.
        if model_key == "b" and "watchdog" in response_body:
            # Record the shadow would_alert outcome without touching fallback logic.
            shadow_monitor.record(bool(response_body["watchdog"]["would_alert"]))
        # Build one UTC scoring timestamp for the aggregate store row.
        scored_at = datetime.now(timezone.utc).isoformat()
        # Persist only aggregate score fields and log failures without failing the score response.
        try:
            # Read the optional shadow fields for Model B persistence.
            watchdog_body = response_body.get("watchdog")
            # Write one aggregate scored_event row with no raw account ids or input fields.
            store.insert_scored_event(
                model=model_key,
                scored_at=scored_at,
                score=float(response_body["score"]),
                tier=str(response_body["tier"]),
                flagged=bool(response_body["flagged"]),
                shadow_score=(
                    float(watchdog_body["score"])
                    if watchdog_body is not None
                    else None
                ),
                shadow_flag=(
                    bool(watchdog_body["would_alert"])
                    if watchdog_body is not None
                    else None
                ),
            )
        # Catch any store error so /score still returns the score and monitor update.
        except Exception as error:
            # Log the store failure for operators while the HTTP response stays free of tracebacks.
            LOGGER.error("failed to store scored event for model %s: %s", model_key, error)
        # Return the exact five-field /score response body.
        return response_body

    # Define the per-model rolling alert-volume monitor endpoint with required optional API key auth.
    @application.get(
        "/monitor",
        response_model=dict[str, MonitorSnapshot],
        response_model_exclude_none=True,
        dependencies=[Depends(require_api_key)],
    )
    def monitor():
        # Build one snapshot per supported model in fixed key order.
        snapshots = {}
        # Walk both model keys in fixed order.
        for key in ("a", "b"):
            # Read the logistic monitor snapshot.
            snapshot = monitors[key].snapshot()
            # Add the separate shadow snapshot only for Model B.
            if key == "b":
                # Read the shadow monitor snapshot and omit fallback_recommended.
                shadow_snapshot = shadow_monitor.snapshot()
                # Remove the fallback flag so shadow stats never recommend fallback.
                shadow_snapshot.pop("fallback_recommended", None)
                # Attach the separate shadow snapshot.
                snapshot["shadow"] = shadow_snapshot
            # Store the model snapshot.
            snapshots[key] = snapshot
        # Return exactly one snapshot per supported model in fixed key order.
        return snapshots

    # Define the recent alert query endpoint with required optional API key auth, a capped limit, and optional tier filter.
    @application.get(
        "/alerts",
        response_model=list[AlertItem],
        dependencies=[Depends(require_api_key)],
    )
    def alerts(
        limit: int = Query(default=50, ge=1),
        tier: Optional[Literal["HOLD", "VERIFY"]] = Query(default=None),
    ):
        # Return flagged alert rows newest first, with the store clamping the limit to 200.
        return store.list_alerts(limit=limit, tier=tier)

    # Catch unexpected exceptions and return a minimal JSON 500 body without tracebacks.
    @application.exception_handler(Exception)
    async def unhandled_exception(_request: Request, _error: Exception):
        # Return a generic JSON error without exception text or a stack trace.
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    # Return the configured FastAPI application.
    return application


# Create the module-level app once for uvicorn and TestClient imports.
app = create_app()
