# TrustFlow Scoring API (A13a / A13b)

Purpose: Document the local FastAPI scoring service endpoints, readiness probe,
optional shared API key authentication, optional feature-state journal
persistence, tier rule, alert-volume monitor rule and caveats, Model B Isolation
Forest shadow watchdog, run commands, and known limits.
Inputs: `configs/api_hold_cut.json`, `configs/api_if_cut.json`,
`configs/api_monitor.json`, `configs/reason_codes.json`, frozen Model A/Model B
logistic artifacts, the frozen Model B Isolation Forest artifact, validated
six-field transaction events, optional `TRUSTFLOW_API_KEY` / `X-API-Key` values,
optional `TRUSTFLOW_JOURNAL_KEY` key material, and optional
`TRUSTFLOW_CORS_ORIGINS` exact origins.
Outputs: A reference for running and interpreting the `/health`, `/ready`,
`/score`, `/monitor`, and `/alerts` endpoints, including `401` API-key behavior,
`503` journal write-failure behavior, readiness `200`/`503` behavior, opt-in
exact-origin CORS headers and key-free preflight behavior, and opt-in
restart restoration of feature state and sequence guards.
How to run: See the uvicorn and Docker sections below.
Used by: operators and reviewers of the A13a/A13b/A17 API service, API key
authentication, the A24c feature-state journal wiring, the A25a readiness
probe, and the A31 opt-in CORS configuration.

## Endpoints

- `GET /health` returns `status`, `loaded=true`, frozen model names, and
  verified SHA-256 hashes for `"a"`, `"b"`, and `"b_if"`. Startup verifies the
  frozen Model B Isolation Forest hash `b_if` and refuses to start on mismatch.
- `GET /ready` is an unauthenticated readiness probe for orchestrators. It
  returns `200` with `ready: true` and checks for models, store, and journal
  using only `ok`, `fail`, or `disabled` values. The models check verifies both
  registry entries are present without re-hashing artifacts. The store check
  runs a no-write `BEGIN IMMEDIATE` then `ROLLBACK` probe on the configured
  SQLite path. The journal check is `disabled` when `TRUSTFLOW_JOURNAL_KEY` is
  unset or empty and `ok` only when its enabled probe passes. Any failure
  returns `503` with `ready: false`; responses never include paths, account IDs,
  keys, or exception text, and failure logs include only the exception class.
  The probe writes zero rows to `scored_events`.
- `POST /score` accepts one transaction event plus `model` (`"a"` or `"b"`)
  and returns `score`, `threshold`, `flagged`, `tier`, and `top3_reasons`.
  `top3_reasons` lists up to three signed SHAP feature contributions with
  descriptive labels; labels are descriptive, not causal.
  Model B responses also include a shadow-only `watchdog` object with `score`,
  `would_alert`, and `mode: "shadow"`; Model A responses never include it.
  Unknown models return `400`; invalid input returns `422`; responses never
  include stack traces. Each scored event also updates that model's monitor
  and writes one aggregate row to SQLite. If the aggregate SQLite write fails,
  the score is still returned, the monitor is still updated, and the error is
  logged. When the opt-in feature-state journal is enabled and its append fails,
  `/score` returns `503` with the generic detail `journal write failed` before
  feature state or the sequence guard advances.
- `GET /monitor` returns per-model `status`, `alert_rate`, `baseline_rate`,
  `window_size`, and `fallback_recommended`. Model B also includes a separate
  `shadow` object with `status`, `alert_rate`, `baseline_rate`, and
  `window_size`; shadow `HIGH` never sets `fallback_recommended`.
- `GET /alerts?limit=50&tier=HOLD|VERIFY` returns the most recent flagged
  alerts (`id`, `model`, `scored_at`, `score`, `tier`) newest first. The limit
  is capped at 200. Any tier other than `HOLD` or `VERIFY` returns `422`.
  Raw account IDs and other input fields are never stored.

## API key authentication

API key authentication is optional and controlled by the `TRUSTFLOW_API_KEY`
environment variable.

- When `TRUSTFLOW_API_KEY` is set, `POST /score`, `GET /monitor`, and
  `GET /alerts` require the key in the `X-API-Key` request header.
- A missing or wrong `X-API-Key` returns HTTP `401` with a generic error
  message; neither the configured key nor the supplied key is returned or
  logged.
- `GET /health` and `GET /ready` remain open without a key so Docker health
  checks and orchestrator readiness probes continue to work.
- When `TRUSTFLOW_API_KEY` is unset or empty, authentication is off and all
  routes work as before. Startup logs one warning: `API auth disabled`.
- Keys are compared with `hmac.compare_digest`.
- This is one shared key only: there is no key rotation, no users or per-user
  identity, and no rate limits. It does not add authorization roles.

## CORS (opt-in)

CORS is opt-in and controlled by the `TRUSTFLOW_CORS_ORIGINS` environment
variable.

- When `TRUSTFLOW_CORS_ORIGINS` is unset or empty, CORS is off and responses
  are identical to the existing service: no `Access-Control-*` headers are added.
- The value is a comma-separated list of exact origins such as
  `http://localhost:3000,https://example.test`. Startup rejects `*` and any
  entry that does not start with `http://` or `https://` with a clear error.
- When enabled, the service uses Starlette/FastAPI `CORSMiddleware` with
  `allow_methods=["GET", "POST", "OPTIONS"]`,
  `allow_headers=["X-API-Key", "Content-Type"]`, and
  `allow_credentials=False`. Startup logs one line listing the configured
  origins and never logs key material.
- `OPTIONS` preflight requests from an allowed origin succeed without the API
  key. Real requests to `POST /score`, `GET /monitor`, and `GET /alerts` still
  require `X-API-Key` when `TRUSTFLOW_API_KEY` is set; `/health` and `/ready`
  remain open. A disallowed origin gets no `Access-Control-Allow-Origin` header,
  and `allow_credentials=False` means no `Access-Control-Allow-Credentials`
  header is sent.
- A shared key placed in browser JavaScript is readable by any visitor, so use
  a server-side proxy for anything beyond a local demo. CORS does not make a
  shared key secret in the browser. Streamlit does not need CORS.

## Feature-state journal (opt-in)

Feature-state persistence is opt-in and controlled by the
`TRUSTFLOW_JOURNAL_KEY` environment variable.

- When `TRUSTFLOW_JOURNAL_KEY` is non-empty, the API opens an `EventJournal` on
  the same SQLite database path as `ScoreStore` (`artifacts/api/trustflow.db` by
  default, configured by `configs/api_monitor.json`). When the variable is
  unset or empty, the journal is off, behavior is unchanged, and no
  `journal_meta` or `journal_events` tables are created.
- Journal rows store HMAC-SHA256 tokens for `nameOrig` and `nameDest`, not raw
  account IDs, plus model, event sequence, step, type, amount, and row id. The
  key itself is not stored or logged.
- On a successful request, the per-model lock checks the sequence guard,
  appends and commits the journal row, and then updates the in-memory
  `StateEngine` using the same HMAC tokens used on replay. If the journal append
  raises `JournalWriteError`, `/score` returns `503` with the generic message
  `journal write failed` before feature state or `last_sequences` changes; the
  same request can be retried. Aggregate `scored_events` write failures keep
  their existing non-fatal behavior.
- On startup, each model's journal is replayed in row-id order through
  `StateEngine.process_event` only, with no scoring, monitor updates, or SQLite
  writes. Rows the engine rejects are skipped as live rejected events were, and
  `last_sequences` is set only after the engine accepts a row, mirroring live
  behavior. Feature state and per-model sequence guards are restored; duplicate
  or backward sequences after restart return `422`.
- Monitor state is not restored: logistic and shadow monitor windows reset on
  restart. Existing aggregate `scored_events` rows and alerts remain in SQLite.
- Startup fails clearly on `JournalKeyMismatch`, `JournalVersionError`, or
  `JournalCorruptError`, without logging raw IDs or the key. A lost or changed
  key makes the existing journal unusable (`journal_meta.key_check` will not
  match); there is no key rotation or recovery path.
- The journal is append-only and unbounded: it has one row per appended event
  and no truncation or compaction, so disk use and restart replay cost grow
  linearly with the number of journaled events.
- Single process only. Multiple workers or processes are not supported because
  feature state remains per process and one SQLite journal is shared.

## Tier rule

Tier assignment reads fixed HOLD cuts from `configs/api_hold_cut.json`:

- `score >= hold_cut` -> `HOLD`
- `threshold <= score < hold_cut` -> `VERIFY`
- `score < threshold` -> `ALLOW`

The fixed cuts are a single-event approximation of the policy study's
per-batch top-25%-of-alerts rule, derived from development data only. They are
not a policy-study result, and live HOLD share can differ from 25%. See
`docs/api-hold-cut.md` for derivation details.

## Monitor rule and caveats

One rolling monitor is kept per model over the last `1000` scored events.
`alert_rate` is the flagged share in that window. Baselines are DEV-only and
come from `configs/api_monitor.json`:

- Model A baseline: `1218 / 86155`
- Model B baseline: `300 / 110016`

Status rules:

- `WARMING_UP` when fewer than `200` events are in the window.
- `LOW` when `alert_rate < 0.5 * baseline_rate`.
- `HIGH` when `alert_rate > 2 * baseline_rate`.
- `OK` otherwise (including the exact `0.5x` and `2x` boundaries).

`fallback_recommended` is `true` only for `HIGH`. It is a flag only; the S2
policy is not implemented here.

Caveat: the `0.5x`-`2x` band is a design choice from the rolling-backtest
alert-volume spread (`0.16x` to `5x`). It is not a tuned or validated value.

## Model B Isolation Forest shadow mode

Model B runs the frozen Isolation Forest watchdog in shadow mode only. The
watchdog uses the same feature vector and recorded median fill as the batch IF
path, and the anomaly score is `-score_samples`. `would_alert` is
`score >= if_cut`, where `if_cut` comes from `configs/api_if_cut.json`. That
fixed cut is the 99.8th percentile (`alert_fraction=0.002`) of frozen IF
scores on the history rows IF was fit on (steps `1-720`), and it is a
fixed-cut approximation of A16's per-fold training quantile rule, not a
policy-study result.

### Alert rate

The cut is the 99.8th percentile of IF scores on the rows the IF was fit on
(history, steps `1-720`). The alert rate on those rows is 0.2%. Those rows are
in-sample for the IF, so they score less anomalous than new rows. On the dev
validation window (steps `721-1056`) the same cut fires on 1.04% (1,528 of
146,690).

A16 studied a per-fold training cut with a pooled rate of about 0.29%. The API
cut fires at roughly 3.6x that volume. The A16 no-gain result was measured at
the lower volume.

The shadow monitor baseline is the validation rate 1.04%. It is a reference
level for the monitor. It is never used to choose the cut.

Shadow mode has no effect on tier, flag or reasons, so the higher volume
changes no decision.

The logistic `score`, `threshold`, `flagged`, `tier`, and `top3_reasons` come
from the logistic model only; the IF watchdog never changes them. Each Model B
event stores its shadow score and shadow flag in SQLite next to the aggregate
logistic fields, with no raw IDs. The shadow monitor tracks the `would_alert`
share over the last `1000` Model B events with its baseline from
`configs/api_if_cut.json`, and it does not set `fallback_recommended`.

Why shadow mode: A15, A15b, and A16 showed no gain at matched alert volume for
the Isolation Forest watchdog over the logistic model, including the
matched-volume control and the volume-capped watchdog study. Shadow mode keeps
the IF signal observable for live monitoring without letting it alter scoring,
tiering, or fallback decisions.

Limits: shadow results are observational only, the fixed cut can drift from
the live alert share, the monitor baseline is a development-window reference,
and monitoring state is in memory. See `docs/ato-watchdog.md` for the A16
watchdog study details.

## How to run

Local uvicorn (from the repository root). Set `TRUSTFLOW_API_KEY` first to
enable authentication, then send the same value in the `X-API-Key` header:

```powershell
$env:TRUSTFLOW_API_KEY = "<your-shared-key>"
$env:TRUSTFLOW_JOURNAL_KEY = "<your-journal-key>"
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Set `TRUSTFLOW_JOURNAL_KEY` only when feature-state persistence is wanted; omit
it to keep the original in-memory-only behavior.

Docker (verified on branch `docker-check2`):

```powershell
docker build -t trustflow-api .
docker run --rm -d --name tf-api -p 8000:8000 -e TRUSTFLOW_API_KEY=<your-shared-key> -v <absolute path to models>:/app/models:ro -v <absolute path to data>:/app/data:ro trustflow-api
```

Omit `-e TRUSTFLOW_API_KEY=...` to run with authentication disabled.

For the opt-in journal in Docker, also pass `-e TRUSTFLOW_JOURNAL_KEY=<key>` and
mount a writable volume at `/app/artifacts/api` so the SQLite database survives
container replacement. The default `artifacts/api/trustflow.db` path is not
covered by the read-only `models/` and `data/` mounts, and a container without
that writable volume loses the journal and aggregate SQLite store when removed.

The image installs `requirements-api.txt`, which carries the API dependency
pins without the unused CPU `torch` wheel, and contains source and committed
configs only. `data/` and `models/` are excluded from the build context and
never baked in; both are mounted read-only at runtime. The `data/` mount is
required because Model B linear SHAP loads its guarded train-window background
from `/app/data/synthetic_ato/synthetic_ato_transactions.csv`; a models-only
mount failed at startup on that missing file. The SQLite database defaults to
`artifacts/api/trustflow.db` (gitignored).

Verified for A18d:

- `docker build -t trustflow-api .` succeeded in `1m 54s`; image size
  `1.42GB` (`1,424,440,746` bytes).
- Started `tf-api` with `models/` and `data/` mounted read-only as above.
- `GET /health` returned HTTP 200 with `status=ok`, `loaded=true`, model names
  `Model A XGBoost` and `Model B logistic`, and the frozen hashes reported by
  the service.
- `POST /score` with the test-style payload (`step=1`, `event_sequence=1`,
  `nameOrig=C100001`, `nameDest=C200001`, `type=TRANSFER`, `amount=100.0`)
  returned HTTP 200 for model `a` (`tier=HOLD`, `flagged=true`) and model `b`
  (`tier=ALLOW`, `flagged=false`).
- `docker stop tf-api` stopped the container.

## Limits

- Single process only; monitor state lives in memory and resets on restart.
  Feature state also lives in memory and is lost on restart unless the opt-in
  `TRUSTFLOW_JOURNAL_KEY` journal is enabled, in which case feature state and
  sequence guards are restored from SQLite. SQLite persists aggregate
  scored-event rows and alerts. The opt-in journal is unbounded and replay cost
  grows with journal length; a lost or changed key makes the journal unusable.
- Optional authentication is one shared API key supplied through
  `TRUSTFLOW_API_KEY`; there is no key rotation, no users, no authorization, and
  no rate limits. `/health` and `/ready` remain unauthenticated.
- Uses simulated/synthetic data and frozen research artifacts.
- Not production-hardened or production-ready.
