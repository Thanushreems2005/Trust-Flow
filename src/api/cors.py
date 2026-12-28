# Purpose: Parse and validate A31 opt-in CORS origins from TRUSTFLOW_CORS_ORIGINS for the FastAPI scoring service.
# Inputs: The optional TRUSTFLOW_CORS_ORIGINS environment value containing comma-separated exact http:// or https:// origin entries.
# Outputs: A validated tuple of exact origin strings, or an empty tuple when unset or empty; ValueError for wildcard or malformed entries.
# How to run: Imported by src/api/app.py during create_app startup and exercised by tests/test_api_cors.py.
# Used by: src/api/app.py startup middleware wiring and tests/test_api_cors.py.

# Use os to read the opt-in CORS environment variable without logging key material.
import os

# Use urlsplit to require a non-empty host after the http:// or https:// scheme.
from urllib.parse import urlsplit

# Name the environment variable that holds the opt-in CORS origin list.
CORS_ORIGINS_ENV_VAR = "TRUSTFLOW_CORS_ORIGINS"


# Validate a raw comma-separated origins value into an exact-origin tuple.
def parse_cors_origins(raw_value):
    # Treat unset or whitespace-only values as CORS off without changing current behavior.
    if raw_value is None or not raw_value.strip():
        # Return an empty tuple so no middleware or startup log line is added.
        return ()
    # Build the validated origin list in configured order.
    origins = []
    # Split the comma-separated value into individual origin entries.
    for entry in raw_value.split(","):
        # Trim surrounding whitespace without changing the origin text itself.
        origin = entry.strip()
        # Reject an empty entry inside a non-empty configured list.
        if not origin:
            # Name the environment variable so the startup error is actionable.
            raise ValueError(f"{CORS_ORIGINS_ENV_VAR} contains an empty origin entry")
        # Reject wildcard entries because only exact origins are allowed.
        if "*" in origin:
            # State plainly that wildcard origins are not accepted.
            raise ValueError(
                f"{CORS_ORIGINS_ENV_VAR} must list exact origins; '*' is not allowed"
            )
        # Require every configured origin to start with http:// or https://.
        if not origin.startswith(("http://", "https://")):
            # Name the offending entry and required schemes without logging keys.
            raise ValueError(
                f"{CORS_ORIGINS_ENV_VAR} entry must start with http:// or https://: {origin!r}"
            )
        # Require a host component so bare scheme strings are rejected at startup.
        if not urlsplit(origin).netloc:
            # Name the malformed entry so the startup configuration error is clear.
            raise ValueError(
                f"{CORS_ORIGINS_ENV_VAR} entry must include a host: {origin!r}"
            )
        # Append the validated exact origin string.
        origins.append(origin)
    # Return an immutable tuple for middleware configuration.
    return tuple(origins)


# Read and validate the optional CORS origins environment value at startup.
def load_cors_origins():
    # Read the environment value and pass it through the same startup validation rules.
    return parse_cors_origins(os.environ.get(CORS_ORIGINS_ENV_VAR))
