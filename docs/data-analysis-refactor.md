# PaySim exploration refactor

> **Cleanup note:** The archived exploration scripts were removed during cleanup. They were never tracked in Git; a copy exists only in the local backup at `../TrustFlow_backup`.

## Proposed structure

```text
src/data/
├── consolidated/
│   ├── __init__.py
│   ├── paysim_io.py             # Shared paths, DataFrame loader, chunk iterator
│   ├── validation.py            # Inspection, file verification, dataset audit
│   ├── transaction_analysis.py  # Amount, zero amount, balance consistency
│   ├── fraud_analysis.py        # Fraud labels, flags, types, involved accounts
│   ├── temporal_analysis.py     # Hourly counts, rates, sender-by-hour activity
│   └── account_analysis.py      # Account activity, connections, novelty, velocity
└── archive/
    └── original_exploration_scripts/  # 30 preserved originals plus temporal copy
```

The five analysis modules and one shared I/O module keep related calculations
together. Graph construction and graph algorithms are not included here; they
remain under `src/graph/`. The 30 original scripts remain in the archive; only
their moved-file project-root paths were corrected. The archive also contains
a separate copy of `temporal_analysis.py`.

## Original-script mapping

| Existing script | Consolidated module and function(s) |
|---|---|
| `account_activity_analysis.py` | `account_analysis.analyze_account_activity` |
| `account_analysis.py` | `account_analysis.analyze_account_activity` |
| `account_connections.py` | `account_analysis.analyze_account_connections` |
| `amount_by_fraud_label.py` | `transaction_analysis.analyze_amounts` → `by_fraud` |
| `amount_by_type_and_fraud.py` | `transaction_analysis.analyze_amounts` → `by_type_and_fraud` |
| `amount_median.py` | `transaction_analysis.analyze_amounts` → `overall.median` |
| `amount_percentile_analysis.py` | `transaction_analysis.analyze_amounts` → `percentiles` |
| `amount_percentiles_by_type_and_fraud.py` | `transaction_analysis.analyze_amounts` → `percentiles_by_type_and_fraud` |
| `audit_paysim.py` | `validation.audit_dataset` |
| `balance_consistency_analysis.py` | `transaction_analysis.analyze_balance_consistency` |
| `fraud_activity_per_hour.py` | `temporal_analysis.analyze_fraud_by_hour` → `hourly_counts` |
| `fraud_by_transaction_type.py` | `fraud_analysis.analyze_fraud_by_type` |
| `fraud_flag_analysis.py` | `fraud_analysis.analyze_flag_agreement` |
| `fraud_sender_recipient_analysis.py` | `fraud_analysis.analyze_fraud_associated_accounts` |
| `hourly_fraud_rate.py` | `temporal_analysis.analyze_fraud_by_hour` → `hourly_summary` and rate metrics |
| `inspect_paysim.py` | `validation.inspect_dataset` |
| `recipient_activity_distribution.py` | `account_analysis.analyze_recipient_activity` |
| `recipient_amount_analysis.py` | `account_analysis.analyze_recipient_amounts` |
| `recipient_velocity_analysis.py` | `account_analysis.analyze_velocity` → recipient results |
| `sender_activity_distribution.py` | `account_analysis.analyze_account_activity` |
| `sender_activity_per_hour.py` | `temporal_analysis.analyze_sender_activity_per_hour` |
| `sender_amount_behavior.py` | `account_analysis.analyze_sender_behavior` |
| `sender_recipient_novelty.py` | `account_analysis.analyze_sender_recipient_novelty` |
| `sender_transaction_type_analysis.py` | `account_analysis.analyze_sender_behavior` |
| `sender_velocity_analysis.py` | `account_analysis.analyze_velocity` → sender results |
| `transactions_per_hour.py` | `temporal_analysis.analyze_hourly_transactions` |
| `transaction_amount_analysis.py` | `transaction_analysis.analyze_amounts` → overall, `by_type`, and `by_fraud` |
| `verify_paysim.py` | `validation.verify_dataset` |
| `verify_unique_pairs.py` | `account_analysis.analyze_account_connections` → unique pairs and repeated-pair count |
| `zero_amount_analysis.py` | `transaction_analysis.analyze_amounts` → zero count, percentage, and breakdowns |

Analysis functions accept a DataFrame so callers can run one calculation
independently. The `run_all()` entry point in each analysis module loads its
needed columns once and prints that module's results.

## Consolidated calculations

- Amount median and amount percentiles now come from the same amount summary;
  median is retained both as an overall statistic and within the fraud groups.
- Amount summaries by fraud label, transaction type, and type-plus-fraud reuse
  common grouping logic. Original count/mean/median/min/max metrics remain.
- Zero-amount totals, percentage, and type/fraud breakdowns are part of the
  amount analysis.
- Hourly transaction counts and hourly fraud counts/rates share the same
  temporal module. Counts, highest-fraud-count hour, rate extrema, top rate
  hours, low-volume counts, and the original hour-28 detail are retained.
- Sender and recipient transaction counts are grouped together. Distinct
  sender-recipient pairs also provide fan-in/fan-out and repeated-pair counts.
- Sender amount statistics and sender transaction-type/fraud summaries share
  the sender-behavior calculation, without dropping either set of metrics.
- Sender and recipient velocity use one window implementation for 1, 6, and
  24 simulation-hour windows.
- Dataset preview, row/file verification, missing values, label/type
  distributions, and step range are grouped in validation utilities.

The calculations that look similar but answer different questions are still
available: transaction counts versus distinct connections; total hourly
volume versus hourly fraud rate; per-account transaction activity versus
rolling velocity; raw fraud/flag combinations versus fraud rates by type;
and total amount percentiles versus percentiles split by labels.

## Interpretation and behavior notes

- `isFraud` is PaySim's transaction-level dataset label. `isFlaggedFraud` is a
  separate simulator flag. Neither is described as verified account takeover.
- Sender/recipient terms map directly to `nameOrig` and `nameDest`; they do
  not establish real-world account identity or malicious intent.
- Novelty means the first observed sender-recipient pair in this CSV after
  stable sorting by `step`. Equal-step transactions retain CSV order. This is
  not first contact in real-world history; PaySim steps have hourly granularity.
- Velocity windows are inclusive integer steps: an `N`-hour window ending at
  step `s` contains steps `s-N+1` through `s`.
- Balance differences within absolute tolerance `0.01` count as matches, as in
  the original. A mismatch alone is not evidence of fraud.
- The new unique-pair verification calculates the transaction row count from
  the current CSV instead of relying on the old hardcoded `6_362_620`.
- `fraud_flag_analysis.py` had comments assigning incorrect confusion-matrix
  names to label combinations. The refactor reports the actual raw label-pair
  counts without assigning TP/FP/TN/FN terminology or changing their values.

## Memory and data handling

`paysim_io.load_dataset()` reads only requested columns, and `dtype` preserves
account identifiers as strings. Each module's `run_all()` makes one dataset
load rather than re-reading the CSV for each calculation. For bounded-memory
scans, `paysim_io.iter_dataset_chunks(columns=..., chunksize=100_000)` yields
selected-column batches; validation uses this iterator.

Some analyses need account-level groupings, sorting, or quantiles and therefore
retain aggregated data in memory. Run one analysis module at a time rather
than launching all module entry points concurrently. The original scripts
remain untouched, and the raw CSV is never written by the refactored code.

## Run instructions

Run commands from the TrustFlow repository root with its Python environment
activated:

```powershell
python -m src.data.consolidated.validation
python -m src.data.consolidated.transaction_analysis
python -m src.data.consolidated.fraud_analysis
python -m src.data.consolidated.temporal_analysis
python -m src.data.consolidated.account_analysis
```

The module commands above work from the repository root. Direct execution by
file path is also supported, for example:

```powershell
python .\src\data\consolidated\account_analysis.py
```

To call one analysis independently, load only its needed columns and pass the
DataFrame to the function:

```python
from src.data.consolidated.paysim_io import load_dataset
from src.data.consolidated.fraud_analysis import analyze_fraud_by_type

df = load_dataset(["type", "isFraud"])
result = analyze_fraud_by_type(df)
print(result)
```

For custom bounded-memory scans, use `iter_dataset_chunks` and combine each
batch's partial aggregates where the calculation is mergeable. Exact quantiles
and chronological novelty require special treatment and should not be
approximated silently.

## Verification

- Nine unit tests pass. They check amount groupings, fraud/flag counts, hourly
  metrics, account activity/connections, novelty, velocity, balance tolerance,
  path resolution, and chunked dataset validation on a deterministic fixture.
- The actual CSV was read through the new chunked audit: **6,362,620 rows**,
  `isFraud` counts `{0: 6,354,407, 1: 8,213}`, `isFlaggedFraud` counts
  `{0: 6,362,604, 1: 16}`, steps `1` through `743`, and **0 missing values**.
  The row count agrees with the total hardcoded in the old unique-pairs
  verifier.
- The tests verify formulas against direct pandas calculations on a fixture;
  they do not replay and compare every original script's complete stdout on
  all 6.36 million records. The original scripts remain in the archive.
  Compare their outputs against the consolidated functions before considering
  any further archival cleanup.
- Archived scripts were also syntax-checked. Their 20 project-root references
  now account for the deeper archive folder, and the archived duplicate
  `temporal_analysis.py` imports the shared loader from the consolidated
  package. The archived scripts were not all executed because some recreate
  SQLite tables and would overwrite interim analysis databases.
- For the full PaySim dataset, the arithmetic mean of the per-step fraud
  percentages is approximately **43.93%**; the overall fraction of fraud-
  labelled transactions is approximately **0.1291%**. These are different
  calculations. Step 28 contains **4 transactions**, all fraud-labelled, so
  its 100% rate is a small-sample observation, not evidence that the hour is
  generally high-risk.
