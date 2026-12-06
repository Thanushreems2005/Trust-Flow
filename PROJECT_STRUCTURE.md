# TrustFlow Project Structure

This file maps the current repository tree and states the purpose of each folder and source/documentation file. Data files are listed by name only.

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
|   `-- synthetic/
|       |-- normal_account_histories.csv
|       `-- synthetic_ato_transactions.csv
|-- docs/
|   |-- data-analysis-refactor.md
|   |-- data-baseline.md
|   |-- data-guide.md
|   |-- feature-notes.md
|   |-- graph-notes.md
|   |-- paysim-findings.md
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
|   |   `-- synthetic/
|   |       |-- __init__.py
|   |       |-- config.py
|   |       |-- diagnose_ato_dataset.py
|   |       |-- step01_generate_normal_histories.py
|   |       |-- step02_generate_ato_scenarios.py
|   |       |-- validate_ato_dataset.py
|   |       `-- validate_normal_histories.py
|   |-- explainability/         (empty)
|   |-- feature_engineering/
|   |   `-- .gitkeep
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
    |-- test_diagnose_ato_dataset.py
    |-- test_paysim_data_analysis.py
    `-- test_synthetic_generator_args.py
```

## Folder purposes

| Folder | Purpose |
|---|---|
| `data/` | Local datasets and generated outputs; ignored by Git. |
| `data/processed/` | Processed PaySim summaries and investigation outputs. |
| `data/processed/temporal_investigation/` | PaySim temporal investigation CSV outputs. |
| `data/raw/` | Original PaySim input CSV. |
| `data/synthetic/` | Generated synthetic baseline CSV files. |
| `docs/` | Project documentation and data notes. |
| `notebooks/` | Not recorded. |
| `src/` | Python source code for the data layer and retained graph scripts. |
| `src/api/` | Not recorded. |
| `src/data/` | Data-layer code for PaySim analysis and synthetic generation. |
| `src/data/paysim/` | PaySim raw-data loading, validation, and analysis modules. |
| `src/data/synthetic/` | Synthetic normal-history and ATO generation, validation, and diagnostics. |
| `src/explainability/` | Not recorded. |
| `src/feature_engineering/` | Empty placeholder; feature engineering has not been rebuilt yet. |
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
- `docs/data-baseline.md`: Source-data SHA-256 baseline and verification details.
- `docs/data-guide.md`: Current PaySim and synthetic ATO data guide.
- `docs/feature-notes.md`: Pre-cleanup feature-engineering notes for a future rebuild.
- `docs/graph-notes.md`: Pre-cleanup graph code and output notes.
- `docs/paysim-findings.md`: Full-data PaySim temporal findings.
- `docs/trustflow-project-journey.md`: Project history and interview context.

### `src/data/paysim/`

- `src/data/paysim/__init__.py`: Marks the PaySim analysis folder as a Python package.
- `src/data/paysim/account_analysis.py`: Summarizes PaySim accounts, connections, novelty, amounts, and velocity.
- `src/data/paysim/fraud_analysis.py`: Explores PaySim's fraud label and separate fraud flag.
- `src/data/paysim/paysim_io.py`: Resolves the raw PaySim path and provides shared CSV loading and chunking.
- `src/data/paysim/temporal_analysis.py`: Summarizes transactions, fraud rates, and sender activity by step.
- `src/data/paysim/transaction_analysis.py`: Analyzes amounts, zero-value rows, and balance consistency.
- `src/data/paysim/validate_paysim_raw.py`: Inspects and verifies the original PaySim CSV.

### `src/data/synthetic/`

- `src/data/synthetic/__init__.py`: Marks the synthetic-data folder as a Python package.
- `src/data/synthetic/config.py`: Shared synthetic-generation settings, expected counts, and paths.
- `src/data/synthetic/diagnose_ato_dataset.py`: Produces synthetic ATO diagnostics and optional reports.
- `src/data/synthetic/step01_generate_normal_histories.py`: Generates normal synthetic histories.
- `src/data/synthetic/step02_generate_ato_scenarios.py`: Generates ATO, lookalike, background, and combined active-period data.
- `src/data/synthetic/validate_ato_dataset.py`: Validates the combined synthetic ATO dataset.
- `src/data/synthetic/validate_normal_histories.py`: Validates the normal synthetic histories.

### `src/feature_engineering/`

- `src/feature_engineering/.gitkeep`: Keeps the empty feature-engineering directory present until code is rebuilt.

### `src/graph/`

- `src/graph/__init__.py`: Marks the graph folder as a Python package.
- `src/graph/full_graph_processing.py`: Streams full PaySim data into SQLite account aggregates and CSV/summary outputs.
- `src/graph/full_temporal_investigation.py`: Builds temporal history tables and CSV investigation outputs from PaySim.
- `src/graph/graph_builder.py`: Loads PaySim transactions and builds a directed transaction multigraph.
- `src/graph/graph_visualization.py`: Draws a PaySim transaction graph with NetworkX and Matplotlib.
- `src/graph/validate_full_graph_processing.py`: Compares SQLite and CSV account aggregates from full graph processing.

### `tests/`

- `tests/test_diagnose_ato_dataset.py`: Tests synthetic ATO diagnostics output with fixture data.
- `tests/test_paysim_data_analysis.py`: Tests PaySim analysis formulas, validation, path handling, and chunk loading.
- `tests/test_synthetic_generator_args.py`: Tests synthetic generator CLI defaults and custom paths.

## Data files (names only)

- `data/processed/graph_summary.txt`
- `data/processed/temporal_investigation/feature_coverage.csv`
- `data/processed/temporal_investigation/fraud_history_comparison.csv`
- `data/processed/temporal_investigation/recipient_history_overview.csv`
- `data/processed/temporal_investigation/sender_history_overview.csv`
- `data/processed/temporal_investigation/step_temporal_metrics.csv`
- `data/raw/PS_20174392719_1491204439457_log.csv`
- `data/synthetic/normal_account_histories.csv`
- `data/synthetic/synthetic_ato_transactions.csv`

## Scan notes

- Excluded from this scan: `.git`, `.venv`, `.venv-1`, `__pycache__`, and models directories.
- Data file contents are not described here; only their names are listed.
- Empty folders are marked `(empty)` in the tree; their purpose is marked `Not recorded.` where no documented purpose was found.
