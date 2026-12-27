# TrustFlow: Graph-Enhanced Fraud Detection Using Behavioural Analytics

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![Status](https://img.shields.io/badge/Project-Backend%20complete-green)
![Domain](https://img.shields.io/badge/Domain-Financial%20Fraud%20Detection-green)
![Models](https://img.shields.io/badge/Models-XGBoost%20%7C%20Logistic%20%7C%20Isolation%20Forest-informational)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Streaming](https://img.shields.io/badge/Streaming-Kafka-black)

**TrustFlow** is a fraud detection system that scores payment transactions using three kinds of evidence: the transaction itself, how the account has behaved over time, and the network of accounts around the recipient. It combines data analysis, graph features, machine learning, streaming, explanations, a tiered decision policy and a REST scoring service. It also ships a set of audits that state where the results can and cannot be trusted.

> **Read this first.** The headline numbers come from **simulated** data (PaySim and a synthetic account-takeover generator). They show the method works under controlled conditions, not that it will work on real traffic. The two real-data checks are weaker or mixed: IEEE-CIS card fraud is weak, and on the real Elliptic Bitcoin graph the structural gain is small and every model collapses after a market shift. See [Results](#11-results) and [Limitations](#22-limitations).

**Start with [`docs/data-guide.md`](docs/data-guide.md).** Model results are in [`docs/model-results.md`](docs/model-results.md). The earlier synthetic v1 pipeline was retired and replaced by `synthetic_ato`. Its history and recovery steps are in [`docs/synthetic-v1-baseline.md`](docs/synthetic-v1-baseline.md) and git tag `synthetic-v1-baseline`. A shorter folder guide is in [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md).

> **Project status:** The backend is a production-style prototype: models, features, streaming, explanations, policy tiers, API, monitor and audits, with optional shared-key API authentication and an opt-in feature-state journal. Not built: multi-partition Kafka, key rotation, rate limits, TLS and real-data validation. The front end is outside this repository's backend scope.

------------------------------------------------------------------------

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [How TrustFlow Works](#4-how-trustflow-works)
5. [Datasets](#5-datasets)
6. [Technology Stack](#6-technology-stack)
7. [Project Structure](#7-project-structure)
8. [Implemented Features](#8-implemented-features)
9. [Graph Theory in TrustFlow](#9-graph-theory-in-trustflow)
10. [Fraud Detection Approach](#10-fraud-detection-approach)
11. [Results](#11-results)
12. [Decision Policy and Explanations](#12-decision-policy-and-explanations)
13. [Scoring API](#13-scoring-api)
14. [Streaming Pipeline](#14-streaming-pipeline)
15. [Trust Audits and Research Studies](#15-trust-audits-and-research-studies)
16. [Installation](#16-installation)
17. [Configuration](#17-configuration)
18. [Usage](#18-usage)
19. [Understanding the Outputs](#19-understanding-the-outputs)
20. [Visualizations](#20-visualizations)
21. [Roadmap](#21-roadmap)
22. [Limitations](#22-limitations)
23. [Contributing](#23-contributing)
24. [Code of Conduct](#24-code-of-conduct)
25. [License](#25-license)
26. [Support](#26-support)
27. [Changelog](#27-changelog)

------------------------------------------------------------------------

## 1. Project Overview

Financial fraud often involves several accounts, repeated transfers and unusual behaviour. A transaction can look legitimate on its own while the relationships and history around it show something is wrong.

TrustFlow tackles two fraud problems, with one model for each:

| | Model A: recipient risk | Model B: account takeover (ATO) |
| --- | --- | --- |
| Question | Is this transfer or cash-out going to a fraudulent recipient? | Has this account been taken over? |
| Data | PaySim (TRANSFER and CASH_OUT rows) | Synthetic ATO generator built on PaySim histories |
| Final model | XGBoost | Logistic regression (C = 0.1) |
| Features | 27 (21 non-graph plus 6 graph) | 35 (all four layers) |

Transactions are also represented as a graph:

- **Nodes** are financial accounts.
- **Edges** are transactions between accounts.
- **Edge direction** is the direction money moves.
- **Edge attributes** hold amount, type, time step and fraud label.

## 2. Problem Statement

Traditional fraud systems judge each transaction alone, using fixed rules. That makes it hard to catch:

- Multiple accounts working together.
- Unusual transaction relationships.
- Rapid movement of money between accounts.
- Accounts receiving funds from many different senders.
- Suspicious transaction sequences.
- Sudden changes in how an account normally behaves (account takeover).

A system that only sees the current transaction cannot see these. It needs account history and network context, and it also needs to explain its decisions and tell its operators when it stops being reliable.

## 3. Project Objectives

1. Analyse financial transaction data.
2. Build a directed, weighted transaction graph.
3. Engineer transaction, velocity, behavioural and graph features.
4. Train and compare fraud models with time-ordered validation.
5. Measure honestly whether the graph features help.
6. Explain every score with its top reasons.
7. Turn scores into actions (allow, verify, hold) with a tested policy.
8. Serve scores in real time through a streaming pipeline and an API.
9. Monitor alert volume and audit the models for leakage, drift and shortcuts.

## 4. How TrustFlow Works

```mermaid
flowchart LR
    A[Transactions] --> K[Kafka topic]
    K --> F[Streaming feature engine<br/>35 features, 4 layers]
    F --> MA[Model A<br/>XGBoost]
    F --> MB[Model B<br/>Logistic regression]
    F -.-> IF[Isolation Forest<br/>shadow watchdog]
    MA --> P[Policy tiers<br/>ALLOW / VERIFY / HOLD]
    MB --> P
    P --> S[SHAP top-3 reasons]
    S --> API[FastAPI service]
    API --> DB[(SQLite alert log)]
    API --> M[Alert-rate monitor]
```

| Stage | Description |
| --- | --- |
| Data loading | Loads PaySim, synthetic ATO and IEEE-CIS records |
| Validation | Checks data quality and time-ordered splits |
| Transaction analysis | Examines amounts, types and balances |
| Graph construction | Builds the account and recipient network |
| Feature engineering | Builds 35 features in four layers |
| Modelling | Trains Model A and Model B, plus baselines |
| Policy | Converts a score into ALLOW, VERIFY or HOLD |
| Explanation | SHAP gives the top three reasons for each score |
| Serving | Kafka stream and FastAPI scoring service |
| Monitoring | Rolling alert-rate monitor with a fallback flag |
| Auditing | Leakage, drift, shortcut, ablation and bootstrap studies |

**Feature layers**

| Layer | Name | Examples |
| --- | --- | --- |
| M1 | Transaction | Amount, type, hour of day |
| M2 | Velocity | Counts and amounts over recent windows |
| M3 | Behaviour | Deviation from the account's own history |
| M4 | Graph | Recipient in-degree (24 h, total, this step), distinct senders, recipient age, burst ratio |

## 5. Datasets

| Dataset | Used for | Notes |
| --- | --- | --- |
| **PaySim** (6,362,620 rows) | Model A | Uses the 2,770,409 TRANSFER and CASH_OUT rows. Train steps 1 to 500, validation 501 to 620, test 621 to 743 |
| **Synthetic ATO** (675,816 rows) | Model B | Seven attack scenarios. History 1 to 720, development 721 to 1056, test 1057 to 1560 |
| **IEEE-CIS** | Real-data sanity check | Card-not-present fraud. Graph built from recipient email domain only |
| **Elliptic Bitcoin graph** (203,769 transactions, 234,355 edges) | Real-graph check | Real Bitcoin transactions over 49 time steps, anonymised features. 4,545 illicit and 42,019 licit labelled, the rest unknown. Train steps 1 to 29, validation 30 to 34, test 35 to 49 |

PaySim columns used:

| Column | Description |
| --- | --- |
| `step` | Time step of the transaction |
| `type` | Transaction type: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` |
| `amount` | Transaction amount |
| `nameOrig` / `nameDest` | Sender and recipient account identifiers |
| `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` | Balances before and after. **Never used as features** |
| `isFraud` | Fraud label |
| `isFlaggedFraud` | Existing system flag |

**Data is not in this repository.** `data/` is gitignored, so a fresh clone has no datasets.

| Model | Dataset | Location | Source |
| --- | --- | --- | --- |
| A: recipient risk | PaySim | `data/raw/PS_20174392719_1491204439457_log.csv` | [PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). Public simulator, not generated by TrustFlow |
| B: account takeover | `synthetic_ato` | `data/synthetic_ato/` | Generated by this repo: normal histories, customer profiles, ATO attacks, lookalikes and background activity |

TrustFlow generates only **one** synthetic dataset, `synthetic_ato`. `normal_account_histories.csv` and `customer_profiles.csv` are parts of Model B's data, not a separate dataset. IEEE-CIS and Elliptic are also on Kaggle under their own licences and are not redistributed. Place the three Elliptic files (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`) in `data/external/elliptic/`.

**Data-layer validation.** The generator is seeded and reproducible. Seed 2026 passes checks A1 to A14. Seed 2027 passes all checks. Seed 2028 fails check A8 only, on the `ato_low_and_slow` scenario. That failure is accepted and recorded in `docs/synthetic-ato-baseline.md`.

**Leakage rules.** Balance columns, label columns and raw account IDs are never model inputs. The ATO scenario label is used only to group results.

## 6. Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Main language |
| Pandas, NumPy | Data handling and numerics |
| Scikit-learn | Logistic regression, Isolation Forest, metrics |
| XGBoost | Model A |
| SHAP-style attributions | Per-prediction explanations (XGBoost tree contributions for Model A, linear contributions for Model B; no `shap` package) |
| PyTorch (CPU) and SciPy | GraphSAGE experiment |
| NetworkX | Early graph construction and analysis |
| Matplotlib | Charts |
| Apache Kafka | Streaming transport |
| FastAPI and Uvicorn | Scoring API |
| SQLite | Alert log |
| Docker | Hardened non-root image with `/ready` healthcheck (see [`docs/docker.md`](docs/docker.md)) |
| Git and GitHub | Version control |

## 7. Project Structure

```text
TrustFlow/
├── src/
│   ├── data/
│   │   ├── paysim/            PaySim loading (Model A)
│   │   └── synthetic_ato/     ATO data generator and validators (Model B)
│   ├── feature_engineering/   feature layers M1 to M4
│   ├── graph/                 graph building and analysis
│   ├── models/                training, baselines, Isolation Forest
│   ├── explainability/        SHAP explanations
│   ├── policy/                tier assignment and policy studies
│   ├── simulation/            simulation support
│   ├── streaming/             Kafka producer, consumer, streaming features
│   ├── ablation/              graph ablation and leave-one-out
│   ├── backtest/              rolling backtest
│   ├── graphsage/             GraphSAGE experiment
│   ├── elliptic/              real Bitcoin graph study
│   ├── audits/                trust audits, bootstrap, hybrid and watchdog studies
│   └── api/                   FastAPI service, monitor, SQLite store
├── configs/                   fixed HOLD cuts, monitor band, shadow cut
├── docker/                    Docker compose setup
├── docs/                      one write-up and raw JSON per study, plus api.md
├── tests/                     unit and integration tests
├── data/                      local datasets (gitignored)
├── models/                    frozen models (not committed)
├── PROJECT_STRUCTURE.md
├── Dockerfile
├── requirements-api.txt       lean dependencies for the Docker image (no PyTorch)
├── requirements.txt
└── README.md
```

**Main modules**

- `src/data/paysim/` and `src/data/synthetic_ato/`: data loading, the seeded ATO generator, and validators.
- `src/feature_engineering/`: the four feature layers.
- `src/models/`: training and baselines. Frozen models are written to `models/`.
- `src/api/`: the scoring service (`app.py`, `scoring.py`, `monitor.py`, `store.py`, `model_loader.py`).
- `src/audits/`, `src/ablation/`, `src/backtest/`, `src/graphsage/`: the research studies. Each runner is named `step_run_*.py`.

## 8. Implemented Features

### Transaction analysis
- Overall transaction amount statistics.
- Mean, median, minimum and maximum transaction amounts, and amount percentiles.
- Fraud versus non-fraud transaction comparisons.
- Transaction-type analysis.
- Balance consistency analysis.
- Zero-value transaction analysis.

### Transaction graph construction
- Account nodes.
- Directed transaction edges.
- Multigraph support for multiple transactions between the same accounts.
- Transaction amount, type, time step and fraud label stored as edge attributes.

### Graph analysis

| Feature | Purpose |
| --- | --- |
| In-degree | Counts incoming transactions |
| Out-degree | Counts outgoing transactions |
| Unique senders | Counts distinct sending accounts |
| Unique recipients | Counts distinct receiving accounts |
| In-degree centrality | Measures normalised incoming connectivity |
| Out-degree centrality | Measures normalised outgoing connectivity |
| Weakly connected components | Identifies connected account groups |
| Component size distribution | Measures connected group sizes |
| Total incoming amount | Calculates total money received |
| Total outgoing amount | Calculates total money sent |
| Average incoming amount | Calculates average received amount |
| Average outgoing amount | Calculates average sent amount |
| Highest transaction amount | Finds the largest single transaction involving an account |

### Modelling
- Time-ordered train, validation and test windows. No random splits across time.
- Model A (XGBoost) and Model B (logistic regression) with frozen, hash-verified files.
- Baselines: logistic regression, XGBoost and Isolation Forest on every dataset.

### Explanations and policy
- SHAP top-three reasons for every score.
- Three tiers: ALLOW, VERIFY, HOLD.

### Serving and monitoring
- Kafka streaming with exact parity to batch features.
- REST API with health, readiness, scoring, monitoring and alert endpoints.
- Optional shared API key authentication and opt-in feature-state journal.
- Rolling alert-rate monitor and a SQLite alert log.
- Isolation Forest shadow watchdog for Model B.

### Audits
- Leakage, drift, shortcut, graph ablation, leave-one-out, GraphSAGE, rolling backtest, account-clustered bootstrap.

## 9. Graph Theory in TrustFlow

A **graph** is a mathematical structure made up of nodes and edges. In TrustFlow, nodes are accounts and edges are transactions.

### Directed graph

A directed graph has edges with a direction.

```text
Account A ──────> Account B
```

This represents a transaction from Account A to Account B.

### Weighted graph

A weighted graph assigns a numerical value to an edge.

```text
Account A ── 5000 ──> Account B
```

The weight is the transaction amount.

### Multigraph

A multigraph allows multiple edges between the same pair of nodes.

```text
Account A ── 1000 ──> Account B
Account A ── 2000 ──> Account B
Account A ── 3000 ──> Account B
```

Each transaction is kept separately.

### Connected components

Connected components are groups of accounts connected through transaction relationships. TrustFlow uses weakly connected components, which ignore edge direction when grouping accounts.

### Degree and centrality

Degree counts an account's connections. Degree centrality measures an account's connectivity relative to the other accounts in the graph. These metrics are the foundation for graph-based feature engineering.

### Graph features used by the models

The six recipient-side features are: in-degree over 24 hours, total in-degree, in-degree this step, distinct senders, recipient age and burst ratio. They answer questions like "is this recipient suddenly receiving money from many different people?"

### GraphSAGE

GraphSAGE is a neural method that learns an embedding for each account from its neighbours. Here it was trained without labels to predict links, then used as features. It recovers about 82% of what the hand-built graph features give, but stays slightly below them.

## 10. Fraud Detection Approach

### Transaction level
Amount, type, time step and hour of day.

### Account level (behaviour and velocity)
Counts and amounts over recent windows, and how far the current transaction deviates from the account's own history. This is what catches account takeover.

### Graph level
The six recipient features above. They add the most for Model A, and a small amount for Model B.

### Two models, two questions
- **Model A** answers: is the recipient fraudulent?
- **Model B** answers: is the account behaving as if it has been taken over? It covers seven attack scenarios: amount deviation, low and slow, mixed, off-hours, transaction-type deviation, unfamiliar recipient, and velocity burst.

### Why logistic regression for Model B
On the development windows, logistic regression (OOF PR-AUC 0.342) beat both XGBoost (0.162) and Isolation Forest (0.094).

## 11. Results

All numbers below are on held-out **test windows** that were never used to choose models or thresholds.

| Model | PR-AUC | Precision | Recall | Notes |
| --- | --- | --- | --- | --- |
| A: XGBoost (PaySim) | 0.607 (95% CI 0.518 to 0.778) | 0.575 | 0.461 | Accuracy 0.9688 against 0.9645 for "flag nothing" |
| B: logistic (synthetic ATO) | 0.350 | 0.815 (194 of 238 alerts) | 0.204 | Precision-first threshold |
| IEEE-CIS (real data) | about 0.12 to 0.15 | n/a | n/a | Weak. Reported for honesty |

**Does the graph help?** Removing the six graph features, validation window:

| Model | PR-AUC with graph | Without graph | Change | Verdict |
| --- | --- | --- | --- | --- |
| A: XGBoost | 0.5433 | 0.3872 | -28.7% | Supported |
| A: logistic | 0.2484 | 0.1268 | -48.9% | Supported |
| B: XGBoost | 0.1623 | 0.1250 | -23.0% | Supported |
| B: logistic (final) | 0.3418 | 0.3175 | -7.1% | **Not supported** by the pre-registered test |

For Model B logistic, a later paired account-clustered check gives +0.024 (CI 0.009 to 0.040). It was run afterwards as a sensitivity check, so the pre-registered verdict stays "not supported". Both are reported.

**Real Bitcoin graph (Elliptic), test steps 35 to 49.** Pre-registered, run once. Illicit base rate in the labelled test rows is 6.50%.

| Model | (a) local only | (b) + our structure | (c) + dataset aggregates | (d) all |
| --- | --- | --- | --- | --- |
| XGBoost PR-AUC | 0.769 | 0.775 | 0.785 | 0.784 |
| Logistic PR-AUC | 0.147 | 0.158 | 0.218 | 0.225 |

Paired whole-time-step bootstrap of the PR-AUC gain (2,000 draws, 15 test steps):

| Model | Contrast | Gain | 95% CI | Verdict |
| --- | --- | --- | --- | --- |
| XGBoost | (b) minus (a) | +0.006 | [0.003, 0.009] | Supported |
| XGBoost | (d) minus (c) | -0.001 | [-0.003, 0.000] | Not supported |
| Logistic | (b) minus (a) | +0.011 | [0.004, 0.021] | Supported |
| Logistic | (d) minus (c) | +0.006 | [0.001, 0.010] | Supported |

The registered headline verdict needs all four to pass, so it is **NOT SUPPORTED**. Read plainly: simple degree structure adds a small, consistent gain over local features (under 1% relative for XGBoost), and nothing beyond the dataset's own neighbourhood aggregates for XGBoost. **Every model collapses after step 43** (exploratory split: XGBoost PR-AUC about 0.90 on steps 35 to 42, about 0.03 on steps 43 to 49). Thresholds chosen on validation do not transfer (test precision 0.15 to 0.19). Details in [`docs/elliptic.md`](docs/elliptic.md).

**Rolling backtest** (Model A, five training cut-offs): ranking is stable (mean ROC-AUC 0.931), but alert volume at a fixed threshold swings from 0.16x to 5x. That is why the API has an alert-volume monitor.

**Explanations (SHAP, descriptive not causal):** Model A importance is 63% transaction, 37% graph. Model B is 57% velocity, 21% transaction, 16% behaviour, 6% graph.

## 12. Decision Policy and Explanations

| Tier | Meaning |
| --- | --- |
| ALLOW | Below the frozen threshold |
| VERIFY | At or above the threshold, below the HOLD cut |
| HOLD | At or above the HOLD cut |

The HOLD cuts are fixed values (75th percentile of development alert scores). They approximate the policy study's "top 25% of alerts" rule and are **not** a policy-study result.

**Policy study** compared four strategies: S1 static threshold, S2 alert budget, S3 delayed recalibration and S4 oracle. Recommendation: S1 with the alert-volume monitor, and S2 as a documented fallback design. Account-level policies for Model B (hold after N alerts, escalating thresholds) added no gain over the plain threshold.

Every response includes `top3_reasons` from SHAP: tree SHAP for Model A, linear SHAP for Model B.

## 13. Scoring API

FastAPI service in `src/api/`.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` (open) | Service status and verified model hashes |
| `GET /ready` (open) | Readiness checks for models, store and journal |
| `POST /score` | Score one transaction with model `a` or `b` |
| `GET /monitor` | Rolling alert rate against the development baseline |
| `GET /alerts` | Recent logged alerts |

`/score` returns `score`, `threshold`, `flagged`, `tier` and `top3_reasons`. For Model B it also returns a `watchdog` block. Invalid input returns 422, an unknown model returns 400. Request fields and examples are in [`docs/api.md`](docs/api.md).

**Authentication.** `POST /score`, `GET /monitor` and `GET /alerts` use optional shared API key authentication through `TRUSTFLOW_API_KEY` and the `X-API-Key` request header. `GET /health` and `GET /ready` stay open without a key. If `TRUSTFLOW_API_KEY` is empty or unset, authentication is disabled and startup logs one warning (`API auth disabled`).

**Feature-state journal (opt-in).** Setting `TRUSTFLOW_JOURNAL_KEY` enables the SQLite journal so feature state and per-model sequence guards survive restart. Monitor windows reset on restart. It is single process only. The journal is append-only and unbounded, with no compaction, and a lost or changed key makes the journal unusable. Details are in [`docs/api.md`](docs/api.md).

**Safety.** Frozen model files are SHA-256 verified at startup. A mismatch refuses to start. No raw account IDs are stored; journal rows use HMAC-SHA256 account tokens.

**Operations and security.** Runbook: [`docs/runbook.md`](docs/runbook.md). Threat model: [`docs/threat-model.md`](docs/threat-model.md).

**Monitor.** Last 1,000 events per model, 200-event warm-up, band 0.5x to 2x of the development alert rate. A high rate sets `fallback_recommended`. The fallback itself is not implemented and the band is untuned.

**Isolation Forest shadow mode (Model B).** The frozen Isolation Forest scores every Model B request and logs it, but **never** changes the tier, flag or reasons. Logistic regression is the only decision driver. Three studies (hybrid, matched-volume control, volume-capped watchdog) showed the forest adds alert volume, not information, at matched volume, and loses on unseen attack scenarios. The shadow cut is fixed from the history window: it fires on 0.2% of history rows but about 1.04% of validation rows, because history rows are in-sample for the forest. Details in `docs/api.md`.

## 14. Streaming Pipeline

Kafka (single partition) feeds the same feature engine used in batch. Delivery is at-least-once with de-duplication. Streaming features equal batch features exactly (max difference 0.0). Single-row latency is about 22 ms for Model A and 17 ms for Model B. Kafka streaming feature state is held in memory and resets on restart; the API's opt-in journal is separate (see [Scoring API](#13-scoring-api)).

## 15. Trust Audits and Research Studies

Each study is one-shot, aggregates-only, and recorded in `docs/` with a raw JSON file.

| Study | Outcome |
| --- | --- |
| Leakage audit | Sub-check 1a FAIL (miscalibrated), 1b and 1c PASS. A null-scorer test says leakage is "not supported", which is weaker than "no leakage" |
| Drift audit | FAIL, 10 of 15 checks |
| Shortcut audit | FAIL. A time-only model scores PR-AUC 0.1905 against a limit of 0.0299. Retraining Model A without time drops PR-AUC by 18.3% (0.5433 to 0.4440) |
| Leave-one-out | The six graph features are redundant. Single removals sum to about 0.017 against 0.156 for all six |
| GraphSAGE | Embeddings recover about 82% of the hand-built gain |
| Rolling backtest | Stable ranking, unstable thresholded volume |
| Bootstrap (Model B) | PR-AUC 0.342, 95% CI 0.226 to 0.450, resampled by account |
| Isolation Forest hybrid studies | No gain at matched alert volume |
| Elliptic real-graph study | Structural features add a small, supported gain over local features. No gain beyond the dataset's aggregates for XGBoost. Registered headline NOT SUPPORTED. All models collapse after step 43 |

The audit limits are the authors' own definitions and have not been confirmed by an external reviewer. Specification: `docs/trust-audit-spec.md`. Full interpretation: [`docs/audit-interpretation.md`](docs/audit-interpretation.md).

## 16. Installation

### Prerequisites
- Python 3.11 or later (pandas 3.x requires it), Git and pip.
- The PaySim dataset.
- Optional: Docker, and a Kafka broker for the streaming demo.

### Steps

```bash
git clone https://github.com/Thanushreems2005/Trust-Flow.git
cd Trust-Flow
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify:

```bash
python -c "import pandas, numpy, sklearn, xgboost, fastapi; print('TrustFlow dependencies installed successfully')"
```

### Reproducing from a clean clone

1. Create and activate a virtual environment as above, then install the pinned dependencies with the PyTorch CPU extra index:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`torch` is pinned as `2.16.0+cpu` in `requirements.txt`, which is not on the default index.

2. `data/` and `models/` are not in git, and the tests need them. Data sources and regeneration are in [Prepare the data](#prepare-the-data) and [`docs/data-guide.md`](docs/data-guide.md): PaySim is downloaded from Kaggle to `data/raw/PS_20174392719_1491204439457_log.csv`, and `synthetic_ato` is generated by the seeded commands in [Build the data (run order)](#build-the-data-run-order). [`docs/model-results.md`](docs/model-results.md) records the training protocol and commands used to produce the fitted models from frozen feature tables under `data/features/`. The repo does not document a complete end-to-end regeneration of all frozen models from raw data: [`docs/data-guide.md`](docs/data-guide.md) gives a feature-table build command only for Model B, and no Model A feature-table build command or full model regeneration is documented.

3. Run the suite with `python -m unittest discover -s tests` from any folder name. Unsetting `TRUSTFLOW_API_KEY` and `TRUSTFLOW_JOURNAL_KEY` is no longer required because the tests clear both variables.

The first clean-clone run passed 705 of 717 tests; the 12 failures came from a shell API key and a folder-name assertion, fixed in `101df52` (merged `4ef2fd4`). A clean-clone full pass is not claimed.

### Prepare the data

1. Download PaySim and place it at `data/raw/PS_20174392719_1491204439457_log.csv`.
   Expected SHA-256: `16910F90577B0D981BF8FF289714510BB89BC71BFF7D3F220F024E287E4EEA6B`.
2. Generate the synthetic ATO data (commands in [Usage](#18-usage)).
3. Verify the four `synthetic_ato` file hashes against `docs/synthetic-ato-baseline.md`:

```powershell
Get-FileHash -Algorithm SHA256 `
  -LiteralPath 'data/synthetic_ato/normal_account_histories.csv', `
               'data/synthetic_ato/customer_profiles.csv', `
               'data/synthetic_ato/synthetic_ato_transactions.csv', `
               'data/synthetic_ato/synthetic_ato_summary.txt'
```

## 17. Configuration

Fixed values live in `configs/`:

| File | Holds |
| --- | --- |
| `api_hold_cut.json` | HOLD cut for each model |
| `api_monitor.json` | Monitor window, warm-up and band |
| `api_if_cut.json` | Isolation Forest shadow cut and baseline rates |

Recommended `.gitignore` entries:

```gitignore
# Python cache
__pycache__/
*.py[cod]

# Virtual environments
.venv/
venv/

# Jupyter
.ipynb_checkpoints/

# Data, models and generated artifacts
data/
models/
artifacts/
*.csv

# Environment variables
.env

# IDE and operating system
.vscode/
.idea/
.DS_Store
Thumbs.db
```

Do not commit private credentials, sensitive financial records or large raw datasets.

## 18. Usage

Run commands from the project root.

### Run the tests

```bash
python -m unittest discover -s tests
```

The suite has 717 tests. 12 are real-Kafka tests that skip without a broker. On 2026-12-27 the full suite ran with `TRUSTFLOW_KAFKA=1` and an API key set in the shell: 717 tests, OK, 679 s.

### Start the API (needs the frozen model files in `models/`)

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```


### Score a transaction

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d @request.json
```

See `docs/api.md` for the request body.

### Build the data (run order)

Run from the repository root with your virtual environment's Python.

```bash
# 1. Generate normal histories and customer profiles
python -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026

# 2. Validate the normal histories
python -m src.data.synthetic_ato.validate_normal_histories

# 3. Generate the ATO scenarios
python -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026

# 4. Validate the ATO dataset
python -m src.data.synthetic_ato.validate_ato_dataset

# 5. Run ATO diagnostics
python -m src.data.synthetic_ato.diagnose_ato_dataset --input data/synthetic_ato/synthetic_ato_transactions.csv --verbose
```

### Run a study

The Elliptic study needs its three files in `data/external/elliptic/` and runs once: `python -m src.elliptic.step_run_elliptic`.

```bash
python -m src.audits.step_run_<name>
```

Each runner refuses to run twice if its output already exists.

### Command-line options

Most data-generation scripts take `--seed`, `--output-dir` and input paths, as shown above. Study runners use their internal configuration and take no options.

### Docker

The hardened image installs `requirements-api.txt`, which leaves out PyTorch because the API never loads it, runs as non-root uid `10001`, and uses a Python `urllib` `/ready` healthcheck. Build and run instructions with read-only `models/` and `data/` mounts, a named volume for `/app/artifacts/api`, host port `8010`, and placeholder key settings are in [`docs/docker.md`](docs/docker.md).

Both read-only mounts are required. The frozen models are not copied into the image, and Model B's explanation background sample reads `data/synthetic_ato/` at startup. Image verification details are in [`docs/api.md`](docs/api.md), and dependency audit findings are in [`docs/dependency-audit.md`](docs/dependency-audit.md).

**Load test.** Single-machine, synthetic-event, localhost load-test results (not a production benchmark) are in [`docs/load-test.md`](docs/load-test.md). Both models ran in parallel with 20 warm-up events discarded and 500 measured events per model:

| Journal | Model | p50 ms | p95 ms | p99 ms | max ms | mean ms | throughput req/s | non-200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF | a | 57.985 | 116.689 | 140.159 | 177.675 | 63.761 | 15.672 | 0 |
| OFF | b | 58.568 | 121.006 | 170.923 | 182.424 | 65.459 | 15.265 | 0 |
| ON | a | 71.182 | 145.197 | 165.850 | 209.368 | 83.547 | 11.962 | 0 |
| ON | b | 71.310 | 149.268 | 173.277 | 202.294 | 84.212 | 11.868 | 0 |

## 19. Understanding the Outputs

### A score response

```text
score:         0.9971
threshold:     0.9764
flagged:       true
tier:          HOLD
top3_reasons:  the three features that pushed the score up most
```

The numbers above are illustrative. A score is a ranking value, not a probability of fraud.

### Transaction analysis

Statistics on transaction amounts, fraud and non-fraud distributions, transaction types and balance differences.

### Graph analysis

Reports total accounts and transactions, top accounts by incoming and outgoing transactions, degree centrality, connected components, component size distribution and weighted amounts.

### Weighted transaction analysis

Ranks accounts by total incoming and outgoing amounts and by their largest single transaction. This separates accounts with similar connectivity but different financial activity.

> High amounts, high degree or large components do not prove fraud. They are signals for review, not proof.

### Monitor

`status`, `alert_rate`, `baseline_rate`, `window_size` and `fallback_recommended`. A high alert rate means the model's behaviour has shifted from development. It does not by itself mean fraud has risen.

## 20. Visualizations

Planned: transaction network around a flagged recipient, SHAP reason charts, rolling-backtest alert-volume chart, ablation chart. Screenshots will be added here.

## 21. Roadmap

### Done

- [x] Data exploration and transaction analysis
- [x] Graph construction and graph analytics
- [x] Four-layer feature engineering (35 features), leakage rules
- [x] Baseline models on PaySim, synthetic ATO and IEEE-CIS
- [x] Model A (XGBoost) and Model B (logistic regression), frozen and hash-verified
- [x] Class imbalance handling, precision, recall and PR-AUC evaluation on unseen windows
- [x] SHAP explanations
- [x] Policy layer and policy study
- [x] Kafka streaming pipeline with batch parity
- [x] Graph ablation, leave-one-out, GraphSAGE and rolling backtest
- [x] Trust audits, null-scorer test and account-clustered bootstrap
- [x] FastAPI service, monitor and SQLite store
- [x] Optional shared API key authentication
- [x] Opt-in feature-state journal
- [x] Isolation Forest shadow mode
- [x] Readiness probe and hardened Docker image (`/health`, `/ready` and `/score`)
- [x] Load test and dependency audit
- [x] Real Bitcoin graph study (Elliptic), pre-registered and run once

### Remaining

- [ ] Multi-partition Kafka
- [ ] Validation on real labelled bank payment data
- [ ] Implement the S2 alert-budget fallback
- [ ] Tune the monitor band
- [ ] Confirm audit definitions with an external reviewer

## 22. Limitations

Stated plainly, because they matter more than the headline numbers.

1. **Simulated data.** PaySim and the ATO generator are synthetic. Real fraud is messier.
2. **Weak or mixed real-data results.** On IEEE-CIS the models reach PR-AUC about 0.12 to 0.15. On the real Elliptic Bitcoin graph the structural gain is small, and every model collapses after the step-43 market shift. Elliptic is cryptocurrency, not bank payments, and its features are anonymised.
3. **Model B recall is about 20%** at the precision-first threshold.
4. **Model B validation is thin:** 61 attacked accounts (458 events). The effective sample is about 61, so confidence intervals are resampled by account.
5. **Graph benefit for Model B is small** and depends on the resampling scheme.
6. **Some audits fail.** Drift and shortcut audits fail; 61 attacked accounts; the null-scorer check shows the test is miscalibrated at that sample size. No leakage is known. None can be proven absent.
7. **Thresholded behaviour is unstable** across time even though ranking is stable.
8. **Production-style prototype:** authentication is an optional shared key, feature-state persistence is opt-in, Kafka runs on one partition, and the container needs read-only mounts of `models/` and `data/`.

**Not claimed:**
- Real bank data
- Scale
- Multi-partition Kafka
- Key rotation
- Rate limits
- TLS

## 23. Contributing

Contributions, suggestions and bug reports are welcome.

1. Fork the repository.
2. Create a new branch.
3. Make your changes and add tests.
4. Run the full test suite.
5. Commit with a meaningful message, staging only the files you changed.
6. Push your branch and open a Pull Request.

```bash
git checkout -b feature/my-change
git add path/to/changed_file.py
git commit -m "Describe the change"
git push origin feature/my-change
```

A Pull Request should describe the problem, the implementation, the tests run, and sample output where relevant. Do not commit datasets, virtual environments, model files or generated files.

### Team Members

| Name | GitHub |
| --- | --- |
| USHA B M | [@ushabmusha](https://github.com/ushabmusha) |
| ULLAS B R | [@ullas9525](https://github.com/ullas9525) |
| THRISHOOL M S | [@thrishGit04](https://github.com/thrishGit04) |
| THANUSHREE M S | [@Thanushreems2005](https://github.com/Thanushreems2005) |

Final-year major project, PES College of Engineering, Mandya.

## 24. Code of Conduct

- Communicate respectfully.
- Welcome constructive feedback.
- Avoid harassment or discrimination.
- Provide clear issue reports.
- Respect maintainers and other contributors.

## 25. License

The code in this repository is released under the [MIT License](LICENSE).

The license covers TrustFlow's code only. The datasets keep their own terms: PaySim and IEEE-CIS are third-party data from Kaggle and are not redistributed here. The synthetic ATO data is generated by this repository's code.

## 26. Support

- Open an issue in the GitHub repository.
- Include the error message and execution details.
- Describe the expected behaviour and steps to reproduce.

## 27. Changelog

Milestones, in order. Each has a git tag.

| Tag | What it added |
| --- | --- |
| `synthetic-v1-baseline`, `data-final-synthetic-ato` | Synthetic ATO data and first baselines |
| `baseline-models-v1`, `complete-metrics-v1` | Baseline models and full metric set |
| `ieee-cis-validation-v1` | Real-data check |
| `shap-v1`, `policy-study-v1` | Explanations and tiered policy |
| `kafka-demo-v1` | Streaming pipeline |
| `trust-audits-v1`, `trust-audits-v2` | Leakage, drift and shortcut audits |
| `graph-ablation-v1`, `graph-loo-v1` | Graph ablation and leave-one-out |
| `rolling-backtest-v1`, `ato-policy-v1` | Backtest and account-level policies |
| `api-service-v1` | FastAPI service, monitor and store |
| `graphsage-v1` | GraphSAGE experiment |
| `ato-bootstrap-v1`, `ato-hybrid-v1`, `ato-watchdog-v1` | Bootstrap and Isolation Forest studies |
| `api-shadow-v1` | Isolation Forest shadow mode |
| `elliptic-v1` | Real Bitcoin graph study |
| `docker-v1` | Lean Docker image, verified build and endpoints |
| `api-auth-v1` | Optional shared API key authentication |
| `api-persist-v1` | Opt-in feature-state journal |
| `api-harden-v1` | Open readiness probe and hardened Docker image |
| `api-bench-v1` | Load test and dependency audit |

**Initial development version (earliest work):** transaction analysis, directed multigraph construction, degree and centrality analysis, connected components, weighted transaction analysis.

------------------------------------------------------------------------

## Project Vision

TrustFlow aims to move beyond judging transactions one at a time and towards understanding the relationships and behaviour across a financial network, with explanations an analyst can read and checks that say when not to trust the score.

**TrustFlow: understanding the flow, identifying the risk.**