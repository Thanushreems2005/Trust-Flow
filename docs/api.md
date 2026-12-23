# TrustFlow Scoring API (A13a / A13b)

Purpose: Document the local FastAPI scoring service endpoints, tier rule,
alert-volume monitor rule and caveats, run commands, and known limits.
Inputs: `configs/api_hold_cut.json`, `configs/api_monitor.json`,
`configs/reason_codes.json`, frozen Model A/Model B artifacts, and validated
six-field transaction events.
Outputs: A reference for running and interpreting the `/health`, `/score`,
`/monitor`, and `/alerts` endpoints.
How to run: See the uvicorn and Docker sections below.
Used by: operators and reviewers of the A13a/A13b API service.

## Endpoints

- `GET /health` returns `status`, `loaded=true`, frozen model names, and
  verified SHA-256 hashes.
- `POST /score` accepts one transaction event plus `model` (`"a"` or `"b"`)
  and returns `score`, `threshold`, `flagged`, `tier`, and `top3_reasons`.
  `top3_reasons` lists up to three signed SHAP feature contributions with
  descriptive labels; labels are descriptive, not causal.
  Unknown models return `400`; invalid input returns `422`; responses never
  include stack traces. Each scored event also updates that model's monitor
  and writes one aggregate row to SQLite. If the SQLite write fails, the score
  is still returned, the monitor is still updated, and the error is logged.
- `GET /monitor` returns per-model `status`, `alert_rate`, `baseline_rate`,
  `window_size`, and `fallback_recommended`.
- `GET /alerts?limit=50&tier=HOLD|VERIFY` returns the most recent flagged
  alerts (`id`, `model`, `scored_at`, `score`, `tier`) newest first. The limit
  is capped at 200. Any tier other than `HOLD` or `VERIFY` returns `422`.
  Raw account IDs and other input fields are never stored.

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

## How to run

Local uvicorn (from the repository root):

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Docker (image not built as part of A13b):

```powershell
docker build -t trustflow-api .
docker run -p 8000:8000 -v models:/app/models:ro -v data:/app/data:ro trustflow-api
```

The image contains source and committed configs only; `data/` and `models/`
are excluded from the build context and never baked in. Models are mounted
read-only at runtime. The `data/` read-only mount is also needed at runtime
because Model B linear SHAP loads its guarded train-window background through
the existing loader. The SQLite database defaults to
`artifacts/api/trustflow.db` (gitignored).

## Limits

- Single process only; monitor state and feature state live in memory and are
  lost on restart. SQLite persists aggregate scored-event rows and alerts.
- No authentication or authorization.
- Uses simulated/synthetic data and frozen research artifacts.
- Not production-hardened or production-ready.
