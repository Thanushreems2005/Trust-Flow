# Graph code and output notes

This note reviews `src/graph/` and `data/processed/` before cleanup. It
records what each file does, which outputs are sample-only, which
columns come from the fraud label, and where time leakage can occur.
No files were deleted in this round.

## Full-data checks

`data/processed/graph_summary.txt` records the complete PaySim run:

- 6,362,620 transactions and 8,213 fraud-labelled transactions
- 9,073,900 unique accounts
- 6,353,307 sender accounts and 2,722,362 recipient accounts
- Only 1,769 accounts appear in both roles
- Outgoing and incoming counts both match the transaction total
- Fraud sent and fraud received involvement both equal 8,213
- Processing time was 554.61 seconds

These totals match the temporal investigation. The full graph output
is therefore complete, but it is not automatically safe to use as a
model feature set.

## What each graph script does

| File | Data used | What it produces | Model-input status |
|---|---|---|---|
| `src/graph/__init__.py` | None | Package marker only | Safe |
| `src/graph/graph_builder.py` | Caller chooses; its `main()` loads 100 rows | Loads transactions and builds a directed multigraph in memory | Safe building block |
| `src/graph/graph_analysis.py` | First 100 transactions by default | Prints sample analysis and writes `graph_features.csv` | Not safe |
| `src/graph/graph_visualization.py` | First 500 transactions by default | Draws a sample graph on screen; writes no data file | Safe but sample-only |
| `src/graph/full_graph_processing.py` | All 6,362,620 transactions | `graph_processing.db`, `all_graph_accounts.csv`, `graph_summary.txt` | EDA only |
| `src/graph/validate_full_graph_processing.py` | The full database and CSV | Validation report only | Safe |
| `src/graph/full_temporal_investigation.py` | All 6,362,620 transactions | `temporal_investigation.db` and five summary CSVs | History columns are time-safe at step boundaries |
| `src/graph/temporal_graph_features.py` | First 100,000 transactions by default | Prints sample features and test results; writes no data file | Not safe as a data source |

## Sample-only outputs

- `data/processed/graph_features.csv` has 192 rows and 40 columns. It
  comes from the first 100 PaySim transactions, so it is a sample, not
  a full-data account table.
- `src/graph/graph_analysis.py` produces that file.
- `src/graph/graph_visualization.py` uses a 500-transaction sample and
  only draws a picture.
- `src/graph/temporal_graph_features.py` uses a 100,000-transaction
  sample and does not export its result.
- `all_graph_accounts.csv`, `graph_processing.db`, and the temporal
  investigation outputs are full-data outputs.

## Label-derived columns

The fraud label is `isFraud`. Columns built from it must not be used as
model inputs:

- `graph_features.csv`: `fraud_connection_count`, `fraud_sent_count`,
  `fraud_received_count`, and `total_fraud_involvement`.
- `all_graph_accounts.csv`: `fraud_sent_count` and
  `fraud_received_count`.
- `temporal_investigation.db`: `fraud_count` in `sender_step`,
  `recipient_step`, and `pair_step`.
- `step_temporal_metrics.csv`: `fraud_transactions` and
  `fraud_percentage`.
- `fraud_history_comparison.csv`: `transaction_count` by label, plus
  the fraud and legitimate split itself; it is a report, not a feature
  table.

Some columns are not label-derived but are still unsafe in a model:

- `risk_indicator_score` and all `high_*` columns in
  `graph_features.csv` use 95th-percentile thresholds calculated on
  the same 100-transaction sample. Those thresholds are unstable and
  are not full-data or time-aware.
- `role`, `type`, `transaction_count`, `total_amount`, and
  `average_amount` in `graph_features.csv` are also sample-only
  aggregates.

## Time leakage

A whole-dataset graph is not a point-in-time feature set.

`full_graph_processing.py` aggregates every account over all 743
steps. If an account's degree, total amount, or connection count is
attached to an early transaction, it includes transactions that happen
later. That is future leakage. Its `fraud_*` columns are also built
from the label. This output is useful for description and validation,
but not for model training.

`graph_features.csv` has the same problem at sample scale, and also
includes label-derived columns.

`full_temporal_investigation.py` is different. Its sender and recipient
history calculations use only rows in earlier steps, so the current
step and all future steps are excluded. The history columns are
therefore usable as point-in-time features at step boundaries. Two
cautions remain:

1. The step-level summary aggregates all transactions in that step.
   It is an analysis table, not a transaction-level feature table.
2. The database also stores label counts. Keep only the history
   columns and drop every fraud column before modelling.

At prediction time, the same rule must be followed: build history from
already observed transactions only. A random train/test split would
reuse accounts across time and leak future behaviour. Split by step
instead.

## Keep or remove

No deletion has been done. The table is a proposal for the next
approval step.

### `src/graph/`

| File | Recommendation | Reason |
|---|---|---|
| `src/graph/__init__.py` | Keep | Empty package marker; package imports need it. |
| `src/graph/graph_builder.py` | Keep | Small shared loader and graph builder; supports both full and sample loading. |
| `src/graph/graph_analysis.py` | Remove | Sample-only (100 rows); writes a 192-row feature file with label-derived columns; overlaps newer full scripts. |
| `src/graph/graph_visualization.py` | Keep | Optional sample visual check; writes no data and is easy to separate from modelling. |
| `src/graph/full_graph_processing.py` | Keep | Full-dataset account aggregation and validation data; clearly EDA-only. |
| `src/graph/validate_full_graph_processing.py` | Keep | Checks full database and CSV totals; useful before any output removal. |
| `src/graph/full_temporal_investigation.py` | Keep | Only full-data, strictly earlier-step investigation; source of the temporal findings. |
| `src/graph/temporal_graph_features.py` | Remove | 100,000-row duplicate of the temporal logic; writes no output; its self-test assertions can be moved into `tests/` first if wanted. |

### `data/processed/`

| File | Size | Recommendation | Reason |
|---|---:|---|---|
| `data/processed/graph_summary.txt` | 767 B | Keep | Small full-data verification record. |
| `data/processed/temporal_investigation/feature_coverage.csv` | 194 B | Keep | Small full-data coverage summary. |
| `data/processed/temporal_investigation/fraud_history_comparison.csv` | 517 B | Keep | Small descriptive report; not a feature table. |
| `data/processed/temporal_investigation/sender_history_overview.csv` | 248 B | Keep | Small full-data sender summary. |
| `data/processed/temporal_investigation/recipient_history_overview.csv` | 307 B | Keep | Small full-data recipient summary. |
| `data/processed/temporal_investigation/step_temporal_metrics.csv` | 24,225 B | Keep | Small 743-step analysis table. |
| `data/processed/graph_features.csv` | 32,137 B | Remove | Sample-only, stale, and contains label-derived columns. |
| `data/processed/all_graph_accounts.csv` | 341,761,208 B | Remove | Large full account dump; label-derived columns; no time protection; regenerable. |
| `data/processed/graph_processing.db` | 524,754,944 B | Remove | Same data as the account CSV; large and regenerable. |
| `data/processed/temporal_investigation/temporal_investigation.db` | 2,839,031,808 B | Remove | Very large working database; the five CSV summaries are enough for the findings. |

The proposed removals total 3,705,580,097 bytes, about 3.45 GiB. The
five temporal CSV summaries and `graph_summary.txt` are only about
26 KB together.

## Recommendation summary

Keep the full temporal investigation script and its small CSV
summaries. Keep the full graph processing and validation scripts as
EDA tools. Remove the sample-only graph feature path and the large
regenerable databases and account dump after approval. Do not treat
any whole-dataset graph column or any `fraud_*` column as a model
input.
