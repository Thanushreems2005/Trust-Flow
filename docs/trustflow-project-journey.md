# TrustFlow Project Journey

> **Current documentation:** See [docs/data-guide.md](data-guide.md) for the maintained data guide. Sections marked historical describe code that has been removed.

This guide explains the work completed in TrustFlow so far, how the main
datasets and code fit together, and how to describe the project accurately in
an interview. It is an overview of the repository as it stood before the data-layer cleanup. See data-guide.md for the current state.

## 1. Project in one view

TrustFlow explores financial transaction behaviour and account relationships
to support fraud and account-takeover detection. The repository currently has
two related, but distinct, data tracks:

1. **PaySim exploration and graph analysis** examines the PaySim transaction
   dataset, its fraud labels, account activity, and transaction network.
2. **Synthetic ATO data and feature engineering** creates a separate
   transaction-level account-takeover dataset, builds historical behavioural
   features, and integrates them for a future model prototype.

The graph analysis of PaySim is not the same dataset as the synthetic ATO
pipeline, and its graph outputs are not part of the 30-feature integrated ATO
CSV.

```text
PaySim CSV
  ├─> PaySim data analysis
  └─> transaction graph and graph/temporal analysis

Synthetic normal-history generator
  └─> normal account histories
       └─> ATO scenario generator
            └─> canonical synthetic transaction dataset
                 └─> five feature datasets
                      └─> integrated ATO feature dataset
                           └─> future model development
```

## 2. PaySim data exploration

### What PaySim is

PaySim is a simulated mobile-money transaction dataset. The project
documentation records 6,362,620 transactions, with fields such as transaction
step, type, amount, origin and destination account IDs, balances, `isFraud`,
and `isFlaggedFraud`.

The PaySim loaders expect the source CSV at
`data/raw/PS_20174392719_1491204439457_log.csv`.

Two labels must be distinguished:

- **`isFraud`** is PaySim's transaction-level simulated fraud label.
- **`isFlaggedFraud`** is a separate flag produced by the PaySim simulation.

Neither label means that an account takeover has been verified. TrustFlow's
synthetic dataset introduces a separate `isATO` label for its ATO scenarios.

### PaySim analysis

The original analysis work was organized into reusable modules under
[`src/data/paysim/`](../src/data/paysim/). The refactor groups
related calculations, shares dataset-loading code, and lets analysis
functions accept DataFrames so calculations can be run independently.

The analysis covers:

- Transaction amount distributions, percentiles, zero amounts, and balance
  consistency.
- Fraud-label and flag distributions, transaction types, and fraud-associated
  accounts.
- Transactions and fraud by time step, hourly activity, and sender activity
  over time.
- Sender/recipient activity, account connections, repeated pairs, novelty,
  and velocity.
- Dataset inspection, missing values, file verification, and chunked scans.

[`docs/data-analysis-refactor.md`](data-analysis-refactor.md) records the
refactor's module mapping, calculation behavior, and verification details.
[`tests/test_paysim_data_analysis.py`](../tests/test_paysim_data_analysis.py)
contains unit tests for the PaySim calculations using deterministic
test data.

| File | Purpose |
| --- | --- |
| [`src/data/paysim/__init__.py`](../src/data/paysim/__init__.py) | Marks the PaySim Python package |
| [`src/data/paysim/paysim_io.py`](../src/data/paysim/paysim_io.py) | Shared dataset path, selected-column loader, and chunk iterator |
| [`src/data/paysim/validate_paysim_raw.py`](../src/data/paysim/validate_paysim_raw.py) | Dataset inspection, verification, and audit helpers |
| [`src/data/paysim/transaction_analysis.py`](../src/data/paysim/transaction_analysis.py) | Amount, zero-amount, and balance-consistency calculations |
| [`src/data/paysim/fraud_analysis.py`](../src/data/paysim/fraud_analysis.py) | Fraud labels, flags, transaction types, and associated accounts |
| [`src/data/paysim/temporal_analysis.py`](../src/data/paysim/temporal_analysis.py) | Hourly transaction/fraud measures and sender-by-hour activity |
| [`src/data/paysim/account_analysis.py`](../src/data/paysim/account_analysis.py) | Sender/recipient activity, connections, novelty, and velocity |

## 3. Transaction graph and temporal analysis

> **Historical: describes removed code.** See [docs/data-guide.md](data-guide.md) for the current data documentation.

The graph track represents accounts and transactions as a directed network:

- A **node** represents an account.
- A directed **edge** represents a transaction from sender to recipient.
- Edge attributes hold transaction details such as amount, type, step, and
  PaySim's `isFraud` label.
- A **directed multigraph** permits multiple transactions between the same
  accounts while preserving their direction.

[`src/graph/graph_builder.py`](../src/graph/graph_builder.py) loads PaySim
transactions and builds this graph. The basic graph-analysis and visualization
entry points use samples to inspect graph construction and behaviour.

The project also contains larger-scale and temporal analysis scripts:

- [`src/graph/graph_analysis.py`](../src/graph/graph_analysis.py) calculates
  degree and weighted measures, connected components, account activity and
  velocity, and fraud-associated graph patterns.
- [`src/graph/graph_visualization.py`](../src/graph/graph_visualization.py)
  draws a transaction network for visual inspection.
- [`src/graph/full_graph_processing.py`](../src/graph/full_graph_processing.py)
  processes PaySim in chunks and writes account-level counts and totals to a
  SQLite database, with CSV and summary outputs.
- [`src/graph/validate_full_graph_processing.py`](../src/graph/validate_full_graph_processing.py)
  compares account totals in that database and CSV.
- [`src/graph/full_temporal_investigation.py`](../src/graph/full_temporal_investigation.py)
  aggregates sender, recipient, and sender-recipient activity over time and
  produces temporal investigation outputs.
- [`src/graph/temporal_graph_features.py`](../src/graph/temporal_graph_features.py)
  is a standalone exploration of seven historical sender and recipient
  measures. Its controlled checks demonstrate excluding same-step activity
  when the calculation is defined on earlier steps.
- [`src/graph/__init__.py`](../src/graph/__init__.py) marks the graph package.

These graph tools form a PaySim analysis track. Their results are not among
the 30 engineered features in the synthetic ATO integration.

## 4. Synthetic normal account histories

The ATO data is generated separately from PaySim. The synthetic pipeline first
creates ordinary account histories, then uses those histories as a behavioural
baseline for the active period.

Key settings in
[`src/data/synthetic/config.py`](../src/data/synthetic/config.py) include:

- Random seed: `42`.
- 1,000 total accounts, including 100 designated compromised accounts.
- 100 merchant accounts.
- 168 hours of normal history (steps 1–168).
- An active period from step 169 through step 192.
- Transaction types and their sampling probabilities.
- Shared input/output locations and validator expectations.

[`src/data/synthetic/step01_generate_normal_histories.py`](../src/data/synthetic/step01_generate_normal_histories.py)
generates the normal history and writes:

```text
data/synthetic/normal_account_histories.csv
```

The validated normal-history dataset contains **30,157 rows**. Its purpose is
to provide per-account prior behaviour against which the active-period events
can be compared.

[`src/data/synthetic/validate_normal_histories.py`](../src/data/synthetic/validate_normal_histories.py)
checks the generated normal history, including its expected time coverage,
structure, account metadata, and generation expectations.

## 5. Synthetic ATO and lookalike scenarios

[`src/data/synthetic/step02_generate_ato_scenarios.py`](../src/data/synthetic/step02_generate_ato_scenarios.py)
uses the normal histories to create the active period and combine it with the
normal rows. Its canonical output is:

```text
data/synthetic/synthetic_ato_transactions.csv
```

The active period has **4,830 rows**, and the combined dataset has **34,987
rows**:

| Dataset component | Rows | Meaning |
| --- | ---: | --- |
| Normal history | 30,157 | Ordinary history across steps 1–168 |
| ATO transactions | 725 | Positively labelled synthetic ATO events |
| Legitimate lookalikes | 80 | Legitimate events designed to resemble suspicious behaviour |
| Background activity | 4,025 | Ordinary active-period transactions |
| **Combined dataset** | **34,987** | Normal history plus all active-period events |

The four ATO scenario recipes are:

| Scenario label | Transactions | Behaviour represented |
| --- | ---: | --- |
| `ato_velocity_burst` | 300 | Unusually rapid transaction activity |
| `ato_amount_deviation` | 125 | Amounts that deviate from prior behaviour |
| `ato_unfamiliar_recipient` | 150 | Activity involving unfamiliar recipients |
| `ato_transaction_type_deviation` | 150 | Unusual transaction-type behaviour |
| **ATO total** | **725** | |

The legitimate lookalikes are:

| Scenario label | Transactions |
| --- | ---: |
| `legitimate_velocity` | 30 |
| `legitimate_large_amount` | 10 |
| `legitimate_new_recipients` | 30 |
| `legitimate_type_variation` | 10 |
| **Lookalike total** | **80** |

The synthetic target, `isATO`, distinguishes ATO transactions from the other
synthetic transactions: ATO events have `isATO = 1`, while normal history,
legitimate lookalikes, and background activity have `isATO = 0`. The scenario
and account fields also provide audit context:

- `isATO`: transaction-level synthetic ATO target.
- `ato_scenario`: which generation scenario produced a row.
- `account_compromised`: account-level scenario metadata.
- `dataset_source`: identifies the data source/category.
- `event_sequence`: records event order, including order within a shared step.

The validator expects the 725 ATO events to span 100 compromised accounts and
the 80 legitimate lookalike events to span 40 legitimate accounts.

These fields help construct and audit the dataset. In a model, the target and
scenario/audit metadata must not be used as predictors. In particular,
`isFraud` is not interchangeable with `isATO`.

[`src/data/synthetic/validate_ato_dataset.py`](../src/data/synthetic/validate_ato_dataset.py)
checks scenario counts, labels, event identities and ordering, account
metadata, active-period coverage, recipient sampling and novelty, balance
arithmetic and continuity, and background activity around ATO onset.
[`src/data/synthetic/diagnose_ato_dataset.py`](../src/data/synthetic/diagnose_ato_dataset.py)
produces additional diagnostic summaries for the generated scenarios.

| File | Purpose |
| --- | --- |
| [`src/data/synthetic/__init__.py`](../src/data/synthetic/__init__.py) | Marks the synthetic-data Python package |
| [`src/data/synthetic/config.py`](../src/data/synthetic/config.py) | Seed, account/step settings, transaction sampling, paths, and shared expectations |
| [`src/data/synthetic/step01_generate_normal_histories.py`](../src/data/synthetic/step01_generate_normal_histories.py) | Generates the normal account histories |
| [`src/data/synthetic/validate_normal_histories.py`](../src/data/synthetic/validate_normal_histories.py) | Validates the normal-history dataset |
| [`src/data/synthetic/step02_generate_ato_scenarios.py`](../src/data/synthetic/step02_generate_ato_scenarios.py) | Generates ATO, lookalike, and background activity and combines it with history |
| [`src/data/synthetic/validate_ato_dataset.py`](../src/data/synthetic/validate_ato_dataset.py) | Validates scenario counts, labels, ordering, metadata, recipients, and balances |
| [`src/data/synthetic/diagnose_ato_dataset.py`](../src/data/synthetic/diagnose_ato_dataset.py) | Creates detailed scenario and behavior diagnostics |

## 6. Feature engineering

> **Historical: describes removed code.** See [docs/data-guide.md](data-guide.md) for the current data documentation.

The feature builders read the canonical 34,987-row synthetic dataset. They
calculate features using prior transaction history, with event ordering used
to determine what was known before each transaction. The builders keep
sender and recipient history separate and preserve the original row order
after calculation.

The five feature groups contain **30 engineered columns**:

### Sender historical behaviour — 8 features

Built by [`src/feature_engineering/sender_features.py`](../src/feature_engineering/sender_features.py)
and written by
[`src/feature_engineering/run_sender_features.py`](../src/feature_engineering/run_sender_features.py):

- `sender_previous_count`
- `sender_previous_total_amount`
- `sender_previous_average_amount`
- `sender_previous_median_amount`
- `sender_previous_max_amount`
- `sender_amount_to_average_ratio`
- `sender_amount_to_median_ratio`
- `sender_amount_exceeds_max`

These summarize a sender's earlier transaction count and amounts, then compare
the current amount with that sender's prior average, median, and maximum.

### Sender velocity — 6 features

Built by [`src/feature_engineering/sender_velocity_features.py`](../src/feature_engineering/sender_velocity_features.py)
and run by
[`src/feature_engineering/run_sender_velocity_features.py`](../src/feature_engineering/run_sender_velocity_features.py):

- `sender_previous_count_1h`, `sender_previous_count_6h`,
  `sender_previous_count_24h`
- `sender_previous_amount_1h`, `sender_previous_amount_6h`,
  `sender_previous_amount_24h`

These measure prior sender transaction counts and amounts in 1-, 6-, and
24-step/hour windows.

### Recipient historical behaviour — 4 features

Built by [`src/feature_engineering/recipient_features.py`](../src/feature_engineering/recipient_features.py)
and run by
[`src/feature_engineering/run_recipient_features.py`](../src/feature_engineering/run_recipient_features.py):

- `recipient_previous_count`
- `recipient_previous_total_amount`
- `recipient_previous_average_amount`
- `recipient_previous_unique_senders`

These summarize earlier incoming transactions and the number of distinct
senders seen by a recipient.

### Recipient velocity — 6 features

Built and run by
[`src/feature_engineering/recipient_velocity_features.py`](../src/feature_engineering/recipient_velocity_features.py):

- `recipient_previous_count_1h`, `recipient_previous_count_6h`,
  `recipient_previous_count_24h`
- `recipient_previous_amount_1h`, `recipient_previous_amount_6h`,
  `recipient_previous_amount_24h`

These describe previous incoming transaction volume and amounts in the
1-, 6-, and 24-step/hour windows.

### Sender transaction-type behaviour — 6 features

Built and run by
[`src/feature_engineering/sender_transaction_type_features.py`](../src/feature_engineering/sender_transaction_type_features.py):

- `sender_previous_payment_count`
- `sender_previous_transfer_count`
- `sender_previous_cash_out_count`
- `sender_previous_debit_count`
- `sender_transaction_type_unseen`
- `sender_transaction_type_frequency`

The counts summarize previous sender activity by type. The unseen indicator
and frequency compare the current transaction type with the sender's history.

### Prior-history missing values

Some history-based values are intentionally missing when there is no prior
observation from which to calculate them. The validated data has 1,000 initial
sender-history NaNs in each of the sender average, median, maximum, and two
amount-ratio fields, and 1,100 initial recipient-history NaNs in
`recipient_previous_average_amount`. These represent the first observation
for the relevant entity, not a transaction amount of zero. The validators
preserve and check this behavior rather than replacing those values silently.

### Feature files and validators

| File | Role |
| --- | --- |
| [`src/feature_engineering/sender_features.py`](../src/feature_engineering/sender_features.py) | Sender historical builder |
| [`src/feature_engineering/run_sender_features.py`](../src/feature_engineering/run_sender_features.py) | Sender historical runner and output writer |
| [`src/feature_engineering/validation.py`](../src/feature_engineering/validation.py) | Sender historical checks |
| [`src/feature_engineering/sender_velocity_features.py`](../src/feature_engineering/sender_velocity_features.py) | Sender velocity builder |
| [`src/feature_engineering/run_sender_velocity_features.py`](../src/feature_engineering/run_sender_velocity_features.py) | Sender velocity runner and output writer |
| [`src/feature_engineering/velocity_validation.py`](../src/feature_engineering/velocity_validation.py) | Sender velocity checks |
| [`src/feature_engineering/recipient_features.py`](../src/feature_engineering/recipient_features.py) | Recipient historical builder |
| [`src/feature_engineering/run_recipient_features.py`](../src/feature_engineering/run_recipient_features.py) | Recipient historical runner and output writer |
| [`src/feature_engineering/recipient_validation.py`](../src/feature_engineering/recipient_validation.py) | Recipient historical checks |
| [`src/feature_engineering/recipient_velocity_features.py`](../src/feature_engineering/recipient_velocity_features.py) | Recipient velocity builder, runner, and output writer |
| [`src/feature_engineering/recipient_velocity_validation.py`](../src/feature_engineering/recipient_velocity_validation.py) | Recipient velocity checks |
| [`src/feature_engineering/sender_transaction_type_features.py`](../src/feature_engineering/sender_transaction_type_features.py) | Sender transaction-type builder, runner, and output writer |
| [`src/feature_engineering/sender_transaction_type_validation.py`](../src/feature_engineering/sender_transaction_type_validation.py) | Sender transaction-type checks |
| [`src/feature_engineering/integrate_features.py`](../src/feature_engineering/integrate_features.py) | Integrates and checks the five datasets |
| [`src/feature_engineering/__init__.py`](../src/feature_engineering/__init__.py) | Python package marker |

The validators include controlled examples for history, time-window, event
ordering, and feature-value behavior. They are separate from the generation
entry points so each feature group can be checked independently.

The five generated CSVs are:

| Output | Feature group | Engineered columns |
| --- | --- | ---: |
| `data/processed/features/sender_historical_features.csv` | Sender historical behaviour | 8 |
| `data/processed/features/sender_velocity_features.csv` | Sender velocity | 6 |
| `data/processed/features/recipient_historical_features.csv` | Recipient historical behaviour | 4 |
| `data/processed/features/recipient_velocity_features.csv` | Recipient velocity | 6 |
| `data/processed/features/sender_transaction_type_features.csv` | Sender transaction-type behaviour | 6 |

### Validation completed

- The normal-history generator and the combined scenario generator were each
  run twice with the unchanged seed and flow; the corresponding outputs were
  byte-identical between runs.
- The normal-history and combined-dataset validators passed their expected
  count, identity, label, metadata, ordering, and time-coverage checks.
- Scenario checks covered unique, contiguous event sequences; `(step,
  event_sequence)` ordering; active-period coverage through step 192; no
  background transactions for compromised accounts after ATO onset; recipient
  class sampling and unfamiliar-recipient event position; and balance
  arithmetic, continuity, and nonnegative balances.
- All five feature outputs were generated with 34,987 rows and passed their
  validators. Checks covered expected features, transaction identity and row
  alignment, prior-only history, event ordering, velocity behavior, and
  expected initial-history missing values.

## 7. Feature integration

> **Historical: describes removed code.** See [docs/data-guide.md](data-guide.md) for the current data documentation.

[`src/feature_engineering/integrate_features.py`](../src/feature_engineering/integrate_features.py)
joins the five feature datasets to the original synthetic transactions. It
checks transaction identity and event sequence before combining values, then
validates that the integrated features match their source datasets.

The canonical output is:

```text
data/processed/features/integrated_ato_features.csv
```

Its validated shape is **34,987 rows × 46 columns**:

- 16 original transaction and audit columns.
- 30 engineered features.

The original columns are:

```text
step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest,
oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud, isATO,
ato_scenario, dataset_source, account_compromised, event_sequence
```

The integrated dataset keeps metadata for auditing. Retaining a column in the
CSV does not mean it is a valid model predictor.

Integration was performed into a temporary output first. The integrated
dataset was checked for the 34,987 expected transaction rows, all 16 original
columns, all 30 engineered features, event-sequence preservation, feature
value agreement with the five source CSVs, and consistent initial-history
missing values. The canonical output was then promoted and re-read for final
validation.

## 8. Model-development context

Feature engineering is complete for the current synthetic transaction-level
prototype. Model training has not been performed.

For **Model B — Account Takeover Detection**, the current `isATO` target is
transaction-level: it says whether a particular synthetic transaction was
generated as an ATO event. An account-level model would need a separate
definition of what counts as an account takeover episode and when that episode
begins.

For a first transaction-level prototype, the predictor set should be based on
information available before authorization. The current transaction's
`amount` and `type` may be considered along with appropriate historical
features. Exclude target or audit fields such as `isATO`, `isFraud`,
`isFlaggedFraud`, `account_compromised`, `ato_scenario`, `dataset_source`,
and `event_sequence`. Treat post-transaction balances such as
`newbalanceOrig` and `newbalanceDest` as unavailable at pre-authorization
scoring time. Sender and recipient IDs are useful for grouping and leakage-safe
evaluation, but should not be fed as ordinary memorized numeric predictors.

The `step` field is time context, not a transaction-behaviour signal by
itself. It should be evaluated carefully because synthetic scenario schedules
may make time informative in a way that would not generalize to future data.
For evaluation, keep sender accounts grouped by partition, and separately
report performance on known scenarios and on held-out scenario recipes.
Also measure recipient overlap and sender-recipient relationships across
partitions. Build historical features using only information available at
each prediction time; do not calculate a test row's history using later test
events.

Because the positive class is much smaller than the negative class, report
precision-recall measures such as PR-AUC, precision, recall, and recall at a
chosen precision target. Accuracy alone would hide errors on the minority
ATO class. Choose a decision threshold according to the agreed costs of missed
ATO events and unnecessary investigations. These are evaluation recommendations;
no model metrics have been produced.

**Model A — Recipient Risk Assessment** has a different target: recipient
activity that merits investigation. The current transaction dataset does not
provide a separately defined recipient-level risk label; `isATO` labels ATO
transactions, not recipient risk.

## 9. Reproducing the current pipeline

Run commands from the repository root in an environment with the project's
Python dependencies available. The generated CSVs are under `data/` and are
ignored by Git; regenerate them in dependency order.

### PaySim analysis

```powershell
python -m src.data.paysim.validate_paysim_raw
python -m src.data.paysim.transaction_analysis
python -m src.data.paysim.fraud_analysis
python -m src.data.paysim.temporal_analysis
python -m src.data.paysim.account_analysis
```

### Synthetic dataset

```powershell
python -m src.data.synthetic.step01_generate_normal_histories
python -m src.data.synthetic.validate_normal_histories
python -m src.data.synthetic.step02_generate_ato_scenarios
python -m src.data.synthetic.validate_ato_dataset
python -m src.data.synthetic.diagnose_ato_dataset
```

The scenario generator consumes the normal-history CSV, so the account
generator comes first.

### Feature generation and integration

Run the five generators using the canonical combined synthetic dataset:

```powershell
python -m src.feature_engineering.run_sender_features
python -m src.feature_engineering.run_sender_velocity_features
python -m src.feature_engineering.run_recipient_features
python -m src.feature_engineering.recipient_velocity_features
python -m src.feature_engineering.sender_transaction_type_features
```

Then run the corresponding validators and integrate:

```powershell
python -m src.feature_engineering.validation
python -m src.feature_engineering.velocity_validation
python -m src.feature_engineering.recipient_validation
python -m src.feature_engineering.recipient_velocity_validation
python -m src.feature_engineering.sender_transaction_type_validation
python -m src.feature_engineering.integrate_features
```

## 10. Repository files and generated data

- [`src/data/synthetic/__init__.py`](../src/data/synthetic/__init__.py),
  [`src/data/paysim/__init__.py`](../src/data/paysim/__init__.py),
  [`src/feature_engineering/__init__.py`](../src/feature_engineering/__init__.py),
  and [`src/graph/__init__.py`](../src/graph/__init__.py) are package markers.
- The `.gitignore` rule `/data/` ignores repository-root data and generated
  outputs while leaving source code under `src/data/` visible to Git.
- Generated datasets, diagnostic reports, SQLite databases, and graph outputs
  are local data artifacts. The Python source and documentation define how to
  regenerate or analyze them.
- The synthetic generator and feature-engineering sources were committed in
  `3e2299c` (`Add synthetic data pipeline and feature engineering`). The graph
  processing additions were pushed in `82bb4ca` (`Add graph processing
  workflows`).

## 11. Design choices to explain in an interview

| Choice | Why it fits the work |
| --- | --- |
| Keep PaySim fraud and synthetic ATO labels distinct | PaySim's `isFraud` does not identify account takeover; the synthetic generator supplies a task-specific `isATO` label. |
| Generate normal history before attack scenarios | The active behavior can be compared with each account's own preceding pattern. |
| Include legitimate lookalikes | Large amounts, new recipients, velocity, or type changes can also occur legitimately; they should not automatically be equated with ATO. |
| Keep feature groups in separate builders | Each behavioural view can be generated and validated independently before integration. |
| Use prior-history features | A scoring system should base behavioural comparisons on information already observed, not on future transactions. |
| Preserve event sequence and audit metadata | They support exact row alignment, reproducibility checks, scenario review, and investigation of generated examples. |
| Integrate only after each dataset is checked | The final table can be checked for row identity, ordering, expected columns, and feature-value consistency. |
| Keep PaySim graph analysis separate | Graph exploration and synthetic ATO feature generation are distinct analytical tracks in the current repository. |

These are explanations of the implemented design. They do not imply that
every alternative was implemented or benchmarked.

## 12. Interview-ready project summary

> “TrustFlow is a financial transaction analysis project with two data
> tracks. I explored PaySim transaction behaviour and represented accounts
> and transfers as a directed graph. Separately, I built a reproducible
> synthetic account-takeover pipeline: it generates 168 hours of normal
> account history, adds controlled ATO and legitimate lookalike scenarios in
> an active period, and validates labels, event order, account behavior, and
> balance consistency. From the 34,987-row dataset I generated five groups of
> prior-history features—sender history, sender velocity, recipient history,
> recipient velocity, and sender transaction-type behavior—and integrated
> them into a 46-column dataset. The 30 engineered features are validated
> against transaction identity and event order. The current target is
> transaction-level synthetic `isATO`; model training is the next stage.”

## 13. Useful terminology

| Term | Meaning in this project |
| --- | --- |
| PaySim | Simulated mobile-money transactions used for data exploration and graph analysis |
| Normal history | Synthetic ordinary transactions at steps 1–168 |
| Active period | Synthetic transactions at steps 169–192 |
| ATO | Account takeover scenario represented by generated transaction behavior |
| Lookalike | A legitimate synthetic pattern that resembles a suspicious behavior |
| `isATO` | Synthetic transaction-level ATO target |
| `isFraud` | PaySim's transaction-level fraud label |
| `isFlaggedFraud` | PaySim's separate simulator flag |
| Historical feature | A summary of an account's transactions preceding the current event |
| Velocity feature | Prior transaction count or amount within a recent time window |
| `event_sequence` | Unique event order used to distinguish transactions at the same `step` |
| `nameOrig` / `nameDest` | PaySim sender / recipient identifiers |
| `oldbalanceOrg` / `oldbalanceDest` | Sender / recipient balances before the transaction |
| `newbalanceOrig` / `newbalanceDest` | Sender / recipient balances after the transaction |
| Feature integration | Joining feature outputs back to the original transaction rows |
| Leakage | Using a target, future observation, or unavailable-at-scoring-time value as a predictor |
