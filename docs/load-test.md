# TrustFlow Load Test (A26)

Purpose: Record the A26 synthetic load-test method, machine facts, exact
commands, and aggregate HTTP results for journal-off and journal-on Docker runs.
Inputs: `scripts/load_test.py`, the `trustflow-api:a25b-main` image built from
`main`, read-only `models/` and `data/` mounts, fresh named volumes for
`/app/artifacts/api`, and dummy API/journal keys supplied only in the shell.
Outputs: Two aggregate result tables with p50, p95, p99, max, mean, throughput,
and non-200 counts for models `a` and `b`, plus the stated benchmark limits.
How to run: Use the build, container, and script commands shown below from the
repository root.
Used by: reviewers of the A26 load-test results and the `scripts/load_test.py`
load generator.

## Scope and method

- The load generator uses only the Python standard library (`http.client`,
  `threading`, `json`, `time`, and `random` seeded with `7`).
- It sends valid six-field synthetic events with made-up IDs, 12 senders, 12
  recipients, strictly increasing `event_sequence`, and increasing `step`.
- Each model runs in parallel in its own ordered thread with one persistent HTTP
  connection: 20 warm-up events per model are discarded, then 500 measured
  events per model are timed.
- The script prints aggregate statistics only; no raw event lists are printed
  or saved.
- Both runs used a freshly built `trustflow-api:a25b-main` image from `main`,
  read-only mounts for `models/` and `data/`, port `8010`, fresh named volumes
  for `/app/artifacts/api`, and dummy keys typed only into the shell. Containers
  and volumes were removed after each run.

## Machine facts

- CPU: Intel(R) Core(TM) 7 240H, 10 cores / 16 logical processors.
- RAM: 15.69 GB total.
- OS: Microsoft Windows 11 Home Single Language, version 10.0.26300, 64-bit.
- Docker version: 29.10.1 (client and server).

## Exact commands

Build the image once before both runs:

```powershell
docker build -t trustflow-api:a25b-main .
```

Journal OFF run with a fresh named volume:

```powershell
$apiKey = "<dummy-api-key>"
$journalKey = "<dummy-journal-key>"
$modelsPath = (Resolve-Path .\models).Path
$dataPath = (Resolve-Path .\data).Path
docker run -d --name tf-a26-off -p 8010:8000 `
  -v "${modelsPath}:/app/models:ro" `
  -v "${dataPath}:/app/data:ro" `
  -v tf-a26-off-volume:/app/artifacts/api `
  -e "TRUSTFLOW_API_KEY=$apiKey" `
  trustflow-api:a25b-main
$env:TRUSTFLOW_API_KEY = $apiKey
.venv\Scripts\python.exe scripts\load_test.py --url http://127.0.0.1:8010
```

Journal ON run with a separate fresh named volume:

```powershell
$apiKey = "<dummy-api-key>"
$journalKey = "<dummy-journal-key>"
$modelsPath = (Resolve-Path .\models).Path
$dataPath = (Resolve-Path .\data).Path
docker run -d --name tf-a26-on -p 8010:8000 `
  -v "${modelsPath}:/app/models:ro" `
  -v "${dataPath}:/app/data:ro" `
  -v tf-a26-on-volume:/app/artifacts/api `
  -e "TRUSTFLOW_API_KEY=$apiKey" `
  -e "TRUSTFLOW_JOURNAL_KEY=$journalKey" `
  trustflow-api:a25b-main
$env:TRUSTFLOW_API_KEY = $apiKey
.venv\Scripts\python.exe scripts\load_test.py --url http://127.0.0.1:8010
```

Before each load run, `GET /ready` returned `200`. With the journal off it
reported `{"ready":true,"checks":{"models":"ok","store":"ok","journal":"disabled"}}`;
with the journal on it reported
`{"ready":true,"checks":{"models":"ok","store":"ok","journal":"ok"}}`.

## Results: journal OFF

| model | warmup discarded | measured | p50 ms | p95 ms | p99 ms | max ms | mean ms | throughput req/s | non-200 | warmup non-200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 20 | 500 | 57.985 | 116.689 | 140.159 | 177.675 | 63.761 | 15.672 | 0 | 0 |
| b | 20 | 500 | 58.568 | 121.006 | 170.923 | 182.424 | 65.459 | 15.265 | 0 | 0 |

## Results: journal ON

| model | warmup discarded | measured | p50 ms | p95 ms | p99 ms | max ms | mean ms | throughput req/s | non-200 | warmup non-200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 20 | 500 | 71.182 | 145.197 | 165.850 | 209.368 | 83.547 | 11.962 | 0 | 0 |
| b | 20 | 500 | 71.310 | 149.268 | 173.277 | 202.294 | 84.212 | 11.868 | 0 | 0 |

## Benchmark limits

These numbers are from a single machine, using synthetic events over localhost
against a local Docker container. They are not a production benchmark and do
not predict throughput, latency, or capacity on production hardware, networks,
traffic distributions, or multi-instance deployments.
