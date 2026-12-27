# Purpose: Provide the A23 optional shared API key dependency and startup warning for the FastAPI scoring service.
# Inputs: The TRUSTFLOW_API_KEY environment variable and the optional X-API-Key request header; missing or empty environment values disable authentication.
# Outputs: A FastAPI dependency that raises generic HTTP 401 responses for missing or wrong keys when configured, and one startup warning when authentication is disabled.
# How to run: Imported by src/api/app.py and exercised by tests/test_api_auth.py through TestClient requests.
# Used by: the /score, /monitor, and /alerts routes in src/api/app.py; /health stays open and never uses this dependency.

# Use hmac.compare_digest for constant-time comparison of supplied and configured API keys.
import hmac

# Use logging to emit one startup warning when authentication is disabled.
import logging

# Use os to read the optional TRUSTFLOW_API_KEY environment variable.
import os

# Use Optional to type the optional X-API-Key header value.
from typing import Optional

# Import FastAPI Header and HTTPException helpers for dependency injection and generic 401 responses.
from fastapi import Header, HTTPException

# Name the environment variable that holds the shared API key.
API_KEY_ENV_VAR = "TRUSTFLOW_API_KEY"

# Name the request header that carries the supplied API key.
API_KEY_HEADER = "X-API-Key"

# Keep one generic 401 detail so missing and wrong keys share the same safe response.
API_KEY_ERROR_DETAIL = "invalid or missing API key"

# Create a module logger for the startup warning without logging any key material.
LOGGER = logging.getLogger(__name__)


# Read the configured API key and treat missing or empty values as authentication disabled.
def configured_api_key():
    # Read the environment value without logging or echoing it anywhere.
    value = os.environ.get(API_KEY_ENV_VAR)
    # Treat an absent or empty value as unset so authentication stays off unless a key is configured.
    if not value:
        # Return None to signal that authentication is disabled.
        return None
    # Return the configured key for constant-time comparison only.
    return value


# Emit one startup warning when no API key is configured.
def log_auth_startup_status():
    # Check whether authentication is disabled based on the current environment.
    if configured_api_key() is None:
        # Warn once per app creation with the exact documented message and no key material.
        LOGGER.warning("API auth disabled")


# Require X-API-Key when TRUSTFLOW_API_KEY is configured and allow access when it is unset.
def require_api_key(
    # Read the optional header using the documented header name.
    x_api_key: Optional[str] = Header(default=None, alias=API_KEY_HEADER),
) -> None:
    # Read the current configured key so runtime and tests use the environment value.
    expected_key = configured_api_key()
    # Leave routes open when no key is configured, matching existing behavior.
    if expected_key is None:
        # Return without raising so the route handler runs normally.
        return None
    # Reject a missing header before attempting comparison.
    if x_api_key is None:
        # Raise the generic 401 response without including key material.
        raise HTTPException(status_code=401, detail=API_KEY_ERROR_DETAIL)
    # Compare UTF-8 bytes in constant time so configured key material is never exposed by timing.
    if not hmac.compare_digest(x_api_key.encode("utf-8"), expected_key.encode("utf-8")):
        # Raise the same generic 401 response for a wrong key without echoing either value.
        raise HTTPException(status_code=401, detail=API_KEY_ERROR_DETAIL)
    # Return None on success because the dependency only gates access to the route.
    return None
