# TrustFlow Docker Image (A25b)

Purpose: Document how to build and run the hardened, non-root TrustFlow API
image with read-only model/data mounts, a persistent SQLite named volume,
placeholder API/journal key settings, and host port 8010.
Inputs: `Dockerfile`, `.dockerignore`, `requirements-api.txt`, `src/`,
`configs/`, read-only `models/` and `data/` bind mounts, a named volume for
`/app/artifacts/api`, and placeholder values for `TRUSTFLOW_API_KEY` and
`TRUSTFLOW_JOURNAL_KEY`.
Outputs: Build and run commands for the API container, readiness and scoring
checks on port 8010, and operational notes for non-root uid 10001, the
`HEALTHCHECK`, and restart parity.
How to run: Use the build and run commands below from the repository root.
Used by: operators and reviewers of the hardened Docker image and the A25b
container checks.

## Build

```powershell
docker build -t trustflow-api .
```

The image runs as fixed non-root uid/gid `10001`, owns only
`/app/artifacts/api`, and uses a Python `urllib` `/ready` healthcheck because the
slim base image has no `curl`. The `.dockerignore` file keeps `.git`, `.venv`,
`data`, `models`, `artifacts`, `__pycache__`, `*.csv`, and `.env` out of the
build context.

## Run

Mount `models/` and `data/` read-only at runtime. Use a named volume for
`/app/artifacts/api` so the SQLite store and opt-in feature journal survive
container replacement. Replace the placeholder text with local values; no real
keys belong in committed files.

```powershell
docker run --rm --name tf-api -p 8010:8000 `
  -v "<absolute path to models>:/app/models:ro" `
  -v "<absolute path to data>:/app/data:ro" `
  -v trustflow-api-data:/app/artifacts/api `
  -e TRUSTFLOW_API_KEY="<your-shared-key>" `
  -e TRUSTFLOW_JOURNAL_KEY="<your-journal-key>" `
  trustflow-api
```

`GET /ready` is open without an API key and is reachable on host port 8010:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8010/ready
```

`POST /score` uses the configured API key in `X-API-Key`:

```powershell
Invoke-WebRequest -UseBasicParsing `
  -Method Post `
  -Uri http://127.0.0.1:8010/score `
  -Headers @{ "X-API-Key" = "<your-shared-key>" } `
  -ContentType "application/json" `
  -Body '{"model":"a","step":1,"event_sequence":1,"nameOrig":"C100001","nameDest":"C200001","type":"TRANSFER","amount":100.0}'
```

## Operational notes

- The container process runs as uid `10001:10001`.
- Only `/app/artifacts/api` is chowned for the runtime user and covered by the
  named volume.
- `models/` and `data/` remain read-only bind mounts and are never baked into
  the image.
- `HEALTHCHECK` calls `GET /ready` at `127.0.0.1:8000` with Python `urllib`.
- With `TRUSTFLOW_JOURNAL_KEY` set, restarting the container with the same
  named volume replays feature state and sequence guards; replaying a duplicate
  or backward `event_sequence` returns `422`.
