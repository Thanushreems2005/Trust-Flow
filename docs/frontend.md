# TrustFlow Dashboard (A34r)

Purpose: Document the local black-and-white React dashboard, its four tabs,
server-side Vite proxy configuration, test/build commands, and security and
deployment limits.

Inputs: `frontend/` sources, `frontend/package-lock.json`, `frontend/.env.local`
(gitignored, created locally from `frontend/.env.example`), and the FastAPI
scoring service from `src/api/app.py` with the endpoints documented in
`docs/api.md`.

Outputs: A local dashboard showing Status (`/health`, `/ready`), Monitor
(`/monitor`), Alerts (`/alerts`), and a one-event Score demo (`POST /score`)
with the footer `Prototype. Synthetic and benchmark data. Not production.`

How to run: Follow the local run steps below from the repository root and
`frontend/`.

Used by: local reviewers and operators of the A34r dashboard prototype.

## Local run steps

Prerequisites: Node.js and npm are installed (`node -v`, `npm -v`). The
dashboard was verified with Node v24.13.0 and npm 11.6.2. Python FastAPI
dependencies are installed in `.venv` as described in `docs/api.md`.

1. Install pinned frontend dependencies from the lockfile:

```powershell
cd frontend
npm ci
```

2. Optional: create `frontend/.env.local` (gitignored) when the API uses
   authentication or a non-default port:

```dotenv
TRUSTFLOW_API_URL=http://127.0.0.1:8010
TRUSTFLOW_API_KEY=<shared-key>
```

Leave `TRUSTFLOW_API_KEY` blank when the API runs with authentication disabled.
Never commit `.env.local` and never prefix these names with `VITE_`; Vite only
exposes prefixed variables to browser code, and the proxy reads these values
server-side in `vite.config.ts` via `loadEnv(mode, process.cwd(), '')`.

3. Start the API from the repository root using the same shared key when auth
   is enabled, on the default proxy port 8010:

```powershell
$env:TRUSTFLOW_API_KEY = "<shared-key>"
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8010
```

When the API runs with `TRUSTFLOW_API_KEY` unset, omit that step and leave the
frontend key blank. If you use a different port, set `TRUSTFLOW_API_URL` in
`frontend/.env.local` to match.

4. Start the Vite dev server from `frontend/`:

```powershell
npm run dev
```

Open the printed local URL (normally `http://localhost:5173`). The browser calls
same-origin `/api/...`; Vite strips `/api` and forwards to
`TRUSTFLOW_API_URL` (default `http://127.0.0.1:8010`), injecting the shared
credential header server-side only when `TRUSTFLOW_API_KEY` is set. No browser
CORS configuration is needed for this local proxy path.

5. Verify tests and the production build:

```powershell
npm test
npm run build
```

`npm test` runs Vitest with mocked fetch covering success, 401, timeout, bad
JSON, other HTTP/network errors, tier badge mapping, proxy behavior, and a
source scan proving no browser source file under `frontend/src/` references the
API-key header name or server key environment names. `npm run build` runs
TypeScript `--noEmit` and Vite production bundling.

## Tabs

- **Status**: Calls `GET /health` and `GET /ready`; shows status, loaded flag,
  model names, frozen hashes, overall readiness, and `models`/`store`/`journal`
  checks. Loading, empty, and error states are shown per panel.
- **Monitor**: Calls `GET /monitor`; shows each model's `status`, `alert_rate`,
  `baseline_rate`, `window_size`, and `fallback_recommended`, plus the Model B
  shadow snapshot (`status`, `alert_rate`, `baseline_rate`, `window_size`).
- **Alerts**: Calls `GET /alerts?limit=50`; shows `id`, `model`, `scored_at`,
  `score`, `tier`, and HOLD/VERIFY/total counts. There is no reasons column
  because the API stores no reason text for alerts.
- **Score demo**: One-event form for `model`, `step`, `event_sequence`,
  `nameOrig`, `nameDest`, `type`, and `amount`; posts to `POST /score` and shows
  score, tier, flagged, and threshold. The form is labeled
  `demo input, not real bank data`. Submitting updates the API's in-memory
  monitor and SQLite aggregate store, so `event_sequence` must increase per
  model.

## Limits

- **Local demo proxy only**: The `/api` proxy is a Vite dev-server feature for
  local development. Do not treat a built static bundle as deployable with the
  credential: a static build contains no proxy.
- **Shared key**: Authentication is one shared API key only; there is no key
  rotation, per-user identity, authorization roles, or rate limiting. The key
  stays in the Node-side Vite proxy and is never bundled into browser code or
  read by `frontend/src/`.
- **No TLS**: Local HTTP only; there is no HTTPS termination or transport
  security in the dashboard or Vite dev server.
- **No own auth**: The dashboard has no login, session, or access control of
  its own. It relies entirely on the API's optional shared key injected by the
  proxy.
- **Deployment needs a server-side proxy**: Any non-local deployment must sit
  behind a server-side reverse proxy that serves the built files, forwards
  `/api` to the FastAPI service with the `/api` prefix stripped, and injects
  the shared credential header server-side. Never put the shared key in browser
  JavaScript, a client-exposed build variable, or a committed file.
- **Prototype data and scope**: Synthetic and benchmark data only, not
  production-hardened. `data/`, `models/`, and `src/` are not modified by the
  dashboard work.

## Screenshots

TODO: Add local screenshots of the Status, Monitor, Alerts, and Score demo tabs
after a later review pass. Keep screenshots free of real keys, local secrets,
and non-synthetic data.
