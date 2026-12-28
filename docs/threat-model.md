# TrustFlow Scoring API Threat Model

Purpose: State the TrustFlow scoring API assets, trust boundaries, existing
security controls, and absent controls for the current local service.
Inputs: `src/api/auth.py`, `src/api/cors.py`, `src/api/app.py`,
`src/api/journal.py`, `src/api/store.py`, `src/api/scoring.py`,
`src/api/schemas.py`, `Dockerfile`, `docs/api.md`, and `docs/docker.md`, with
grep verification where a control is listed as absent.
Outputs: An assets-boundary-controls summary with file:line citations and
explicit "not found" or documented-absence notes, including opt-in exact-origin
CORS behavior.
How to run: Review against the cited source and documentation; verification
commands are recorded in the relevant sections.
Used by: reviewers and operators assessing the current security scope of the
scoring API and its container, including A31 opt-in CORS configuration.

## Assets

- Frozen model artifacts and their verified SHA-256 hashes, plus scoring
  integrity. Startup refuses to run on a hash mismatch.
  Source: `docs/api.md:23-25`; `src/api/scoring.py:124-133`.
- Feature state, monitor state, and per-model sequence guards, including the
  opt-in SQLite journal.
  Source: `docs/api.md:76-112`; `src/api/journal.py:47-56`.
- Aggregate `scored_events` rows and recent alerts, which exclude raw account
  IDs and input fields. Source: `src/api/store.py:24-41,204-207`;
  `docs/api.md:53-56`.
- `TRUSTFLOW_API_KEY` and `TRUSTFLOW_JOURNAL_KEY` key material and the derived
  keyed account tokens / key check. The key itself is not stored or logged in
  the journal. Source: `src/api/auth.py:23,36-44`;
  `src/api/journal.py:34,54-55,173-190`; `docs/api.md:86-88`.

## Trust boundary

- **Network boundary:** clients send HTTP requests to the FastAPI/uvicorn
  service. When `TRUSTFLOW_API_KEY` is configured, `POST /score`, `GET /monitor`,
  and `GET /alerts` require the shared key in the `X-API-Key` header;
  `GET /health` and `GET /ready` are open without a key.
  Source: `src/api/app.py:177-184,226-231,300-305,327-331`;
  `src/api/auth.py:55-75`; `docs/api.md:63-71`.
- **Container boundary:** the image runs as non-root uid/gid `10001:10001`;
  only `/app/artifacts/api` is chowned for that user, while `models/` and
  `data/` are read-only runtime mounts and are not baked into the image.
  Source: `Dockerfile:13-14,22-29`; `docs/docker.md:23-33,63-69`.
- **Process boundary:** the service is single-process; in-memory feature state
  and monitors live in that process, and SQLite files live under
  `/app/artifacts/api` in the container deployment.
  Source: `docs/api.md:81-85,102-112,250-255`; `docs/docker.md:31-33,40`.
- **Input boundary:** strict `/score` request validation rejects extra fields
  and invalid values; `/score` and `/alerts` map errors to controlled responses
  without stack traces. Source: `src/api/schemas.py:28-31`; `src/api/app.py:244-261,339-343`;
  `docs/api.md:36-43,53-56`.

## What exists

- **Shared API key:** one shared key from `TRUSTFLOW_API_KEY`, presented as
  `X-API-Key`; missing or wrong keys return `401` with the generic detail
  `invalid or missing API key`. Unset or empty `TRUSTFLOW_API_KEY` disables auth
  and logs one warning `API auth disabled`.
  Source: `src/api/auth.py:23,28,36-48,52,55-75`; `docs/api.md:58-74`.
- **Constant-time comparison:** supplied and configured keys are compared with
  `hmac.compare_digest` over UTF-8 bytes.
  Source: `src/api/auth.py:7-8,71-72`; `docs/api.md:72`.
- **Tokenised IDs in the journal:** `EventJournal` stores `orig_token` and
  `dest_token` columns only, produced by `_token_for` with HMAC-SHA256; the key
  itself is not stored, and `journal_meta` stores only schema version and the
  HMAC key check.
  Source: `src/api/journal.py:34,54-55,65-71,123-141,187-190,249-251,262-273`;
  `docs/api.md:86-88`.
- **Aggregate-only store:** `scored_events` contains only `id`, `model`,
  `scored_at`, `score`, `tier`, `flagged`, `shadow_score`, and `shadow_flag`;
  inserts use only those aggregate fields, and `/alerts` selects only `id`,
  `model`, `scored_at`, `score`, and `tier`.
  Source: `src/api/store.py:24-41,204-207`; `docs/api.md:53-56`.
- **No stack traces in responses:** controlled `422`/`503` responses use
  `from None`, store-write failures are logged without failing the response,
  and the unhandled-exception handler returns only
  `{"detail": "internal server error"}` with HTTP `500`.
  Source: `src/api/app.py:250-261,292-295,339-343`; `docs/api.md:42-43`.
- **Readiness responses avoid sensitive details:** `/ready` returns only
  `ready` and fixed check words, and failure logs include only exception class
  names. Source: `src/api/app.py:182-223`; `docs/api.md:26-35`.

## CORS (opt-in)

- CORS is off when `TRUSTFLOW_CORS_ORIGINS` is unset or empty. When set, only
  exact `http://` or `https://` origins are accepted; `*` and malformed entries
  are rejected at startup. Allowed-origin `OPTIONS` preflight succeeds without
  the API key, while real requests to `POST /score`, `GET /monitor`, and
  `GET /alerts` still require `X-API-Key` when configured. `/health` and
  `/ready` remain open. Disallowed origins receive no
  `Access-Control-Allow-Origin` header, and `allow_credentials=False` means no
  `Access-Control-Allow-Credentials` header is sent. Startup logs one line
  listing configured origins and never logs keys.
  Source: `src/api/cors.py`; `src/api/app.py`; `docs/api.md`.
- A shared key placed in browser JavaScript is readable by any visitor, so use
  a server-side proxy for anything beyond a local demo. CORS is not a substitute
  for keeping `TRUSTFLOW_API_KEY` server-side. Streamlit does not need CORS.

## What does not exist

- **Key rotation: not found.** Grep over `src/api/*.py` for
  `rotat|rotation` returned no matches, and the documentation states there is
  no key rotation or recovery path.
  Source: docs/api.md:73,107; grep verification of `src/api/*.py`: not found.
- **Users or per-user identity: not found.** Grep over `src/api/*.py` for
  `user|authoriz` returned no matches; the documentation states there are no
  users, no per-user identity, and no authorization roles.
  Source: `docs/api.md:73-74,256-258`; grep verification of `src/api/*.py`:
  not found.
- **Rate limits: not found.** Grep over `src/api/*.py` for `rate.?limit`
  returned no matches; the documentation states there are no rate limits.
  Source: `docs/api.md:73-74,257-258`; grep verification of `src/api/*.py`:
  not found.
- **TLS in the service: not found.** Grep over `src/api/*.py` and `Dockerfile`
  for `ssl|tls|https|certfile|keyfile` returned no matches; the documented local
  uvicorn command has no TLS flags and the Docker command starts uvicorn on
  plain HTTP port `8000`.
  Source: `docs/api.md:198-205`; `Dockerfile:35,38`.
- **Multi-process support: not found.** Grep over `src/api/*.py` and
  `Dockerfile` for `workers|multi.?process` returned no matches; the
  documentation states single process only and that multiple workers or
  processes are not supported, and the container command starts one uvicorn
  process without workers.
  Source: `docs/api.md:111-112,250-255`; `Dockerfile:38`;
  grep verification of `src/api/*.py` and `Dockerfile`: not found.
