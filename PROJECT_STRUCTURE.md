# TrustFlow Project Structure

This file maps the current repository tree and states the purpose of each folder and source/documentation file. Data files are listed by name only. PaySim is the Model A source; `synthetic_ato` is the Model B account-takeover dataset.

## Folder tree

```text
TrustFlow/
|-- .gitattributes
|-- .gitignore
|-- PROJECT_STRUCTURE.md
|-- README.md
|-- requirements.txt
|-- data/
|   |-- processed/
|   |   |-- graph_summary.txt
|   |   `-- temporal_investigation/
|   |       |-- feature_coverage.csv
|   |       |-- fraud_history_comparison.csv
|   |       |-- recipient_history_overview.csv
|   |       |-- sender_history_overview.csv
|   |       `-- step_temporal_metrics.csv
|   |-- raw/
|   |   `-- PS_20174392719_1491204439457_log.csv
|   `-- synthetic_ato/
|       |-- customer_profiles.csv
|       |-- normal_account_histories.csv
|       |-- synthetic_ato_transactions.csv
|       |-- synthetic_ato_summary.txt
|       `-- diagnostics/
|-- docs/
|   |-- data-analysis-refactor.md
|   |-- data-baseline.md
|   |-- data-guide.md
|   |-- feature-notes.md
|   |-- graph-notes.md
|   |-- paysim-findings.md
|   |-- synthetic-ato-baseline.md
|   |-- synthetic-ato-spec.md
|   |-- synthetic-v1-baseline.md
|   `-- trustflow-project-journey.md
|-- notebooks/                  (empty)
|-- src/
|   |-- api/                    (empty)
|   |-- data/
|   |   |-- paysim/
|   |   |   |-- __init__.py
|   |   |   |-- account_analysis.py
|   |   |   |-- fraud_analysis.py
|   |   |   |-- paysim_io.py
|   |   |   |-- temporal_analysis.py
|   |   |   |-- transaction_analysis.py
|   |   |   `-- validate_paysim_raw.py
|   |   `-- synthetic_ato/
|   |       |-- __init__.py
|   |       |-- config.py
|   |       |-- diagnose_ato_dataset.py
|   |       |-- step01_generate_normal_histories.py
|   |       |-- step02_generate_ato_scenarios.py
|   |       |-- validate_ato_dataset.py
|   |       `-- validate_normal_histories.py
|   |-- explainability/         (empty)
|   |-- feature_engineering/
|   |   |-- __init__.py
|   |   |-- config.py
|   |   |-- step01_state_engine.py
|   |   `-- step02_build_feature_tables.py
|   |-- graph/
|   |   |-- __init__.py
|   |   |-- full_graph_processing.py
|   |   |-- full_temporal_investigation.py
|   |   |-- graph_builder.py
|   |   |-- graph_visualization.py
|   |   `-- validate_full_graph_processing.py
|   |-- policy/                 (empty)
|   `-- simulation/             (empty)
`-- tests/
    |-- test_paysim_data_analysis.py
    |-- test_synthetic_ato_diagnose.py
    |-- test_synthetic_ato_normal.py
    `-- test_synthetic_ato_scenarios.py
```

## Folder purposes

| Folder | Purpose |
|---|---|
| `data/` | Local datasets and generated outputs; ignored by Git. |
| `data/processed/` | Processed PaySim summaries and investigation outputs. |
| `data/processed/temporal_investigation/` | PaySim temporal investigation CSV outputs. |
| `data/raw/` | Original PaySim input CSV (Model A). |
| `data/synthetic_ato/` | Generated `synthetic_ato` profiles, histories, combined ATO data, summary, and diagnostics (Model B). |
| `docs/` | Project documentation and data notes. |
| `notebooks/` | Not recorded. |
| `src/` | Python source code for the data layer and retained graph scripts. |
| `src/api/` | Not recorded. |
| `src/data/` | Data-layer code for PaySim analysis and `synthetic_ato` generation. |
| `src/data/paysim/` | PaySim raw-data loading, validation, and analysis modules (Model A). |
| `src/data/synthetic_ato/` | Synthetic normal-history and ATO generation, validation, and diagnostics (Model B). |
| `src/explainability/` | Not recorded. |
| `src/feature_engineering/` | Stateful feature engine and chunked feature-table builder. |
| `src/graph/` | PaySim graph construction, visualization, full-graph processing, and temporal investigation. |
| `src/policy/` | Not recorded. |
| `src/simulation/` | Not recorded. |
| `tests/` | Unit tests. |

## File purposes

### Repository root

- `.gitattributes`: Requests Git text normalization with `* text=auto`.
- `.gitignore`: Git ignore rules for caches, environments, generated data, models, archived exploration scripts, and temporary files.
- `PROJECT_STRUCTURE.md`: Documents the current repository tree and file purposes.
- `README.md`: Project overview, install steps, run order, folder map, status, and test command.
- `requirements.txt`: Pinned Python dependencies: matplotlib, networkx, numpy, and pandas.

### `docs/`

- `docs/data-analysis-refactor.md`: Notes on the PaySim exploration refactor and archived-script mapping.
- `docs/data-baseline.md`: Current PaySim and `synthetic_ato` SHA-256 baseline.
- `docs/data-guide.md`: Current PaySim and `synthetic_ato` data guide.
- `docs/feature-notes.md`: Historical feature-engineering notes for a future rebuild.
- `docs/graph-notes.md`: Pre-cleanup graph code and output notes.
- `docs/paysim-findings.md`: Full-data PaySim temporal findings.
- `docs/synthetic-ato-baseline.md`: `synthetic_ato` hashes, acceptance status, and known limitations.
- `docs/synthetic-ato-spec.md`: `synthetic_ato` specification and amendment log.
- `docs/synthetic-v1-baseline.md`: Retired synthetic v1 baseline and recovery instructions.
- `docs/trustflow-project-journey.md`: Project history and interview context.

### `src/data/paysim/`

- `src/data/paysim/__init__.py`: Marks the PaySim analysis folder as a Python package.
- `src/data/paysim/account_analysis.py`: Summarizes PaySim accounts, connections, novelty, amounts, and velocity.
- `src/data/paysim/fraud_analysis.py`: Explores PaySim's fraud label and separate fraud flag.
- `src/data/paysim/paysim_io.py`: Resolves the raw PaySim path and provides shared CSV loading and chunking.
- `src/data/paysim/temporal_analysis.py`: Summarizes transactions, fraud rates, and sender activity by step.
- `src/data/paysim/transaction_analysis.py`: Analyzes amounts, zero-value rows, and balance consistency.
- `src/data/paysim/validate_paysim_raw.py`: Inspects and verifies the original PaySim CSV.

### `src/data/synthetic_ato/`

- `src/data/synthetic_ato/__init__.py`: Marks the synthetic ATO folder as a Python package.
- `src/data/synthetic_ato/config.py`: Shared synthetic ATO settings, expected counts, and paths.
- `src/data/synthetic_ato/diagnose_ato_dataset.py`: Produces A1-A14 diagnostics, AUC tables, and optional reports.
- `src/data/synthetic_ato/step01_generate_normal_histories.py`: Generates customer profiles and normal histories.
- `src/data/synthetic_ato/step02_generate_ato_scenarios.py`: Generates ATO, lookalike, background, and combined data.
- `src/data/synthetic_ato/validate_ato_dataset.py`: Validates the combined synthetic ATO dataset.
- `src/data/synthetic_ato/validate_normal_histories.py`: Validates the normal synthetic histories.

### `src/feature_engineering/`

- `src/feature_engineering/__init__.py`: Marks the feature-engineering folder as a Python package.
- `src/feature_engineering/config.py`: Fixed feature-window and threshold settings from `docs/feature-spec.md`.
- `src/feature_engineering/step01_state_engine.py`: Stateful M1-M4 feature engine and feature metadata.
- `src/feature_engineering/step02_build_feature_tables.py`: Chunked driver that writes layer CSVs and the manifest.

### `src/graph/`

- `src/graph/__init__.py`: Marks the graph folder as a Python package.
- `src/graph/full_graph_processing.py`: Streams full PaySim data into SQLite account aggregates and CSV/summary outputs.
- `src/graph/full_temporal_investigation.py`: Builds temporal history tables and CSV investigation outputs from PaySim.
- `src/graph/graph_builder.py`: Loads PaySim transactions and builds a directed transaction multigraph.
- `src/graph/graph_visualization.py`: Draws a PaySim transaction graph with NetworkX and Matplotlib.
- `src/graph/validate_full_graph_processing.py`: Compares SQLite and CSV account aggregates from full graph processing.

### `tests/`

- `tests/test_paysim_data_analysis.py`: Tests PaySim analysis formulas, validation, path handling, and chunk loading.
- `tests/test_synthetic_ato_diagnose.py`: Tests synthetic ATO diagnostics, prior-only features, and report writing.
- `tests/test_synthetic_ato_normal.py`: Tests normal-history generator helpers and validation.
- `tests/test_synthetic_ato_scenarios.py`: Tests ATO scenario helpers, shapes, and validation guards.

## Data files (names only)

- `data/processed/graph_summary.txt`
- `data/processed/temporal_investigation/feature_coverage.csv`
- `data/processed/temporal_investigation/fraud_history_comparison.csv`
- `data/processed/temporal_investigation/recipient_history_overview.csv`
- `data/processed/temporal_investigation/sender_history_overview.csv`
- `data/processed/temporal_investigation/step_temporal_metrics.csv`
- `data/raw/PS_20174392719_1491204439457_log.csv`
- `data/synthetic_ato/customer_profiles.csv`
- `data/synthetic_ato/normal_account_histories.csv`
- `data/synthetic_ato/synthetic_ato_transactions.csv`
- `data/synthetic_ato/synthetic_ato_summary.txt`
- `data/synthetic_ato/diagnostics/acceptance_checks.csv`
- `data/synthetic_ato/diagnostics/logistic_comparison.csv`
- `data/synthetic_ato/diagnostics/scenario_feature_auc.csv`
- `data/synthetic_ato/diagnostics/seed_stability.csv`

## Scan notes

- Excluded from this scan: `.git`, `.venv`, `.venv-1`, `__pycache__`, and models directories.
- Data file contents are not described here; only their names are listed.
- Empty folders are marked `(empty)` in the tree; their purpose is marked `Not recorded.` where no documented purpose was found.
- Synthetic v1 is not in the working tree. Its code is recoverable from tag `synthetic-v1-baseline`; its data baseline is in `docs/synthetic-v1-baseline.md`.
