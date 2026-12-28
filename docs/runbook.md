# TrustFlow API Runbook

Purpose: Give operators the start, stop, environment-variable, health/readiness,
restart, journal-key, database-growth, backup, and error-response procedures for
the TrustFlow scoring API.
Inputs: `docs/api.md`, `docs/docker.md`, and the cited implementation in
`src/api/auth.py`, `src/api/app.py`, `src/api/journal.py`, `src/api/scoring.py`,
and `src/api/store.py`.
Outputs: Operating steps and failure meanings for local and Docker deployments.
How to run: Use the commands from the repository root; replace all placeholder
key values locally and never commit real keys.
Used by: operators and reviewers running the API, the opt-in journal, or the
Docker image.

## Environment variables (names only)

- `TRUSTFLOW_API_KEY`: optional shared key for `POST /score`, `GET /monitor`,
  and `GET /alerts`; supplied in the `X-API-Key` header. If unset or empty,
  authentication is disabled and startup logs `API auth disabled`.
  Source: `docs/api.md:58-74`; `src/api/auth.py:23-75`.
- `TRUSTFLOW_JOURNAL_KEY`: optional key that enables the SQLite feature-state
  journal. If unset or empty, the journal is off and no `journal_meta` or
  `journal_events` tables are created.
  Source: `docs/api.md:76-88`; `src/api/app.py:68`; `src/api/journal.py:173-185`.
- `TRUSTFLOW_CORS_ORIGINS`: optional comma-separated exact `http://` or `https://` origins; unset means CORS is off, and `*` is rejected at startup (`docs/api.md`).

Do not place real key values in committed files, logs, or documentation.

## Start

### Local uvicorn

Set the environment variables in the shell and start uvicorn from the repository
root:

```powershell
$env:TRUSTFLOW_API_KEY = "<your-shared-key>"
$env:TRUSTFLOW_JOURNAL_KEY = "<your-journal-key>"
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Omit `TRUSTFLOW_JOURNAL_KEY` to keep the API in-memory only.
Source: `docs/api.md:196-208`.

### Docker

Build and run the hardened image with read-only `models/` and `data/` mounts, a
named volume for `/app/artifacts/api`, host port `8010`, and placeholder keys:

```powershell
docker build -t trustflow-api .
docker run --rm --name tf-api -p 8010:8000 `
  -v "<absolute path to models>:/app/models:ro" `
  -v "<absolute path to data>:/app/data:ro" `
  -v trustflow-api-data:/app/artifacts/api `
  -e TRUSTFLOW_API_KEY="<your-shared-key>" `
  -e TRUSTFLOW_JOURNAL_KEY="<your-journal-key>" `
  trustflow-api
```

The named volume keeps the SQLite store and opt-in journal across container
replacement. The image runs as non-root uid/gid `10001:10001`, and only
`/app/artifacts/api` is chowned for the runtime user.
Source: `docs/docker.md:17-44,63-67`.

## Stop

- Stop the local uvicorn process with `Ctrl+C` (the process started in the
  local command above). Source: `docs/api.md:196-205`.
- Stop the Docker container with `docker stop tf-api`. Because the documented
  run command uses `--rm`, the container is removed while the named volume
  `trustflow-api-data` remains for replacement containers.
  Source: `docs/api.md:212-223,246`; `docs/docker.md:31-44`.

## Health vs ready

- `GET /health` is open without a key. It returns service status, `loaded=true`,
  frozen model names, and verified SHA-256 hashes for `"a"`, `"b"`, and
  `"b_if"`. Startup verifies the frozen hashes and refuses to start on a
  mismatch. Source: `docs/api.md:23-25,68-69`;
  `src/api/scoring.py:124-133`.
- `GET /ready` is open without a key. It returns `200` with `ready: true` and
  checks `models`, `store`, and `journal` using only `ok`, `fail`, or
  `disabled`. The store check uses a no-write rollback probe; the journal check
  is `disabled` when `TRUSTFLOW_JOURNAL_KEY` is unset or empty and `ok` only
  when its probe passes. Any failed check returns `503` with `ready: false`.
  Responses never include paths, account IDs, keys, or exception text, and
  failure logs include only the exception class.
  Source: `docs/api.md:26-35,68-69`; `src/api/app.py:182-223`.
- The Docker healthcheck calls `GET /ready` with Python `urllib`.
  Source: `docs/docker.md:24-25,70`.

## Restart behaviour

- With `TRUSTFLOW_JOURNAL_KEY` set, startup replays each model's journal in
  row-id order through the state engine without scoring, monitor updates, or
  SQLite writes. Feature state and per-model sequence guards are restored;
  duplicate or backward sequences after restart return `422`.
  Source: `docs/api.md:89-101`; `docs/docker.md:71-73`.
- Monitor windows reset on restart. Existing aggregate `scored_events` rows and
  alerts remain in SQLite. Without the journal, feature state is lost on
  restart. Source: `docs/api.md:102-103,250-255`.
- Single process only; multiple workers or processes are not supported.
  Source: `docs/api.md:111-112`.

## Journal key loss

A lost or changed `TRUSTFLOW_JOURNAL_KEY` makes the existing journal unusable:
`journal_meta.key_check` will not match. Startup fails clearly on
`JournalKeyMismatch`, `JournalVersionError`, or `JournalCorruptError` without
logging raw IDs or the key, and there is no key rotation or recovery path.
Source: `docs/api.md:104-107`; `src/api/journal.py:227-240`.

## Database growth

- The journal is append-only and unbounded: one row per appended event with no
  truncation or compaction, so disk use and restart replay cost grow linearly
  with the number of journaled events.
  Source: `docs/api.md:108-110`.
- The journal uses the same SQLite path as the aggregate store, defaulting to
  `artifacts/api/trustflow.db`. Each scored event writes one aggregate row, and
  existing aggregate rows and alerts remain in SQLite.
  Source: `docs/api.md:43-48,81-85,102-103,231-232`.

## Backup the artifacts/api volume

Back up the named volume mounted at `/app/artifacts/api` (or the
`artifacts/api/trustflow.db` database it contains) so the aggregate store,
alerts, and any opt-in journal survive container replacement or loss. The
named volume is the documented location that makes the SQLite store and journal
survive container replacement.
Source: `docs/docker.md:31-33,40,66-67`; `docs/api.md:219-223,231-232`.

## What 503 and 422 mean

- `503` on `GET /ready` means one of the readiness checks failed; the body has
  `ready: false` and per-check `fail`/`disabled`/`ok` words.
  Source: `docs/api.md:26-35`; `src/api/app.py:219-223`.
- `503` on `POST /score` means the enabled journal append failed. The generic
  detail is `journal write failed`, and the failure occurs before feature state
  or the sequence guard advances, so the same request can be retried. Aggregate
  `scored_events` write failures remain non-fatal and do not return `503`.
  Source: `docs/api.md:44-48,89-95`; `src/api/app.py:254-257`.
- `422` on `POST /score` means invalid input, an event-contract failure, or a
  state/order error such as a duplicate or backward `event_sequence`; after a
  journal restart, replaying a duplicate or backward sequence returns `422`.
  Source: `docs/api.md:42-43,100-101`; `docs/docker.md:71-73`;
  `src/api/app.py:244-261`; `src/api/scoring.py:154-160`.
- `422` on `GET /alerts` means the `tier` filter is not `HOLD` or `VERIFY`.
  An unknown model on `POST /score` is `400`, not `422`.
  Source: `docs/api.md:53-55`; `src/api/app.py:235-240,326-337`.
