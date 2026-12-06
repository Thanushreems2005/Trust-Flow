# TrustFlow Data Guide

This guide describes the data used by TrustFlow. It covers the raw PaySim data and the synthetic account-takeover data.

## 1. What this data is for

TrustFlow studies two related risks. PaySim supports recipient-risk analysis (Model A). Synthetic data supports sender-behaviour analysis and account-takeover detection (Model B). PaySim senders almost never repeat, so sender-history patterns must come from synthetic data.

| Role | Dataset | Purpose |
|---|---|---|
| Model A: recipient risk | PaySim raw transactions | Study recipient behaviour and recipient history. |
| Sender behaviour | Synthetic normal history | Provide repeated sender behaviour that PaySim does not contain. |
| Model B: account takeover | Synthetic ATO transactions | Build and test transaction-level ATO detection. |

## 2. Folder map

All files under `data/` are Git-ignored by the `/data/` rule. Only `.gitkeep` files are exempt.

| Path | Contents | Status |
|---|---|---|
| `data/raw/PS_20174392719_1491204439457_log.csv` | Original PaySim transactions. | Irreplaceable here. Download it from Kaggle. |
| `data/synthetic/normal_account_histories.csv` | Synthetic normal history, steps 1-168. | Regenerable with `step01`. |
| `data/synthetic/synthetic_ato_transactions.csv` | Synthetic normal history plus active period, steps 1-192. | Regenerable with `step01` then `step02`. |
| `data/synthetic/synthetic_ato_summary.txt` | Human-readable summary of the synthetic dataset. | Regenerable with `step02`. |
| `data/synthetic/diagnostics/` | Optional diagnostic CSV reports. | Regenerable with `diagnose_ato_dataset --save`. |
| `data/processed/graph_summary.txt` | Summary of the full PaySim graph run. | Regenerable from PaySim with `src/graph/full_graph_processing.py`. |
| `data/processed/temporal_investigation/` | PaySim temporal summary CSVs. | Regenerable from PaySim with `src/graph/full_temporal_investigation.py`. |

## 3. PaySim raw data

Source: [PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

Local path: `data/raw/PS_20174392719_1491204439457_log.csv`

### Columns

| Column | Type | Meaning |
|---|---|---|
| `step` | integer | Hourly simulation step. Values run from 1 to 743. |
| `type` | string | Transaction type: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, or `TRANSFER`. |
| `amount` | float | Transaction amount. |
| `nameOrig` | string | Sender account ID. |
| `oldbalanceOrg` | float | Sender balance before the transaction. |
| `newbalanceOrig` | float | Sender balance after the transaction. |
| `nameDest` | string | Recipient account ID. |
| `oldbalanceDest` | float | Recipient balance before the transaction. |
| `newbalanceDest` | float | Recipient balance after the transaction. |
| `isFraud` | integer | PaySim transaction-level simulated fraud label. `1` means fraud-labelled. |
| `isFlaggedFraud` | integer | Separate flag produced by the PaySim simulator. |

### Key facts

| Fact | Verified value |
|---|---:|
| Rows | 6,362,620 |
| Steps | 743, from 1 to 743 |
| Fraud-labelled rows | 8,213 (0.1291%) |
| Rows with sender history | 9,266 (0.1456%) |
| Rows with recipient history | 3,592,717 (56.466%) |
| Unique senders | 6,353,307 |
| Unique recipients | 2,722,362 |

A row has sender history when the sender appeared in an earlier step. A row has recipient history when the recipient appeared in an earlier step.

### Fraud and type distribution

Fraud appears only in `CASH_OUT` (4,116 rows) and `TRANSFER` (4,097 rows). `CASH_IN`, `DEBIT`, and `PAYMENT` have zero fraud rows.

| Type | Rows | Fraud rows |
|---|---:|---:|
| `CASH_IN` | 1,399,284 | 0 |
| `CASH_OUT` | 2,237,500 | 4,116 |
| `DEBIT` | 41,432 | 0 |
| `PAYMENT` | 2,151,495 | 0 |
| `TRANSFER` | 532,909 | 4,097 |
| **Total** | **6,362,620** | **8,213** |

There are 16 zero-amount rows. `isFlaggedFraud=1` also has 16 rows. The two sets do not overlap: no row is both zero-amount and flagged.

### Labels

`isFraud` is PaySim's transaction-level fraud label. It is not an account-takeover label.

`isFlaggedFraud` is a separate simulator flag. It is not a replacement label and not a clean model input.

### Warnings

- Balance columns can leak the label. Treat `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` as leakage risks.
- `isFlaggedFraud` is a simulator flag, not a validated target.
- `isFraud` and `isFlaggedFraud` are never model inputs.
- Use earlier steps only when building history features.
- Use a time-based train/test split by `step`. A random row split can leak later behaviour into earlier rows.

## 4. Synthetic data

### How it is made

`step01_generate_normal_histories.py` creates 168 hours of ordinary transactions for 1,000 customer accounts and 100 merchant accounts. It writes `data/synthetic/normal_account_histories.csv`.

`step02_generate_ato_scenarios.py` reads the normal history. It adds a 24-step active period from step 169 to step 192. It writes the combined dataset and a summary text file.

Seed: `42`. Reason not recorded. Reasons for the 168-hour history, 24-step active period, account counts, and scenario thresholds are also not recorded.

### Run commands

Run these commands from the repository root, in this order.

```powershell
.venv\Scripts\python.exe -m src.data.synthetic.step01_generate_normal_histories
.venv\Scripts\python.exe -m src.data.synthetic.step02_generate_ato_scenarios
```

### Output files

| File | Written by | Contents |
|---|---|---|
| `data/synthetic/normal_account_histories.csv` | `step01` | Normal history only, steps 1-168. |
| `data/synthetic/synthetic_ato_transactions.csv` | `step02` | Normal history plus active-period rows, steps 1-192. |
| `data/synthetic/synthetic_ato_summary.txt` | `step02` | Row counts and scenario summary. |

### Reproducibility proof

The synthetic files were regenerated into a temporary folder. The runs used the default hash seed, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`. All three runs matched.

```powershell
$tmp = Join-Path $env:TEMP "trustflow-data-check"

.venv\Scripts\python.exe -m src.data.synthetic.step01_generate_normal_histories --output-dir $tmp

.venv\Scripts\python.exe -m src.data.synthetic.step02_generate_ato_scenarios `
  --normal-input "$tmp\normal_account_histories.csv" `
  --output-dir $tmp
```

| Dataset | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|
| Normal history | `756B2732ABFCEA5736195C0F28396DFD2D13527CDEAF0739D441E0802DBC9EF8` | `C2E56B7C2AF75EC2BF07961933D97BDE782C7A55C6CD12E5565BB7B08C0B255F` |
| ATO transactions | `F34927B36AC7CD69F25C0FE994B340BA63C4923A5A7F7C433D7635FDBD70FDE8` | `7E7DFE2C93AC311AE733421090AFE4CCAD91483B773E464FA892B5DDFB498AAF` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

## 5. Synthetic ATO column dictionary

The CSV has 34,987 rows and 16 columns. The diagnostic tool prints 17 columns because it adds a temporary `dataset_group` helper column.

| Column | Type | Allowed values or range | Meaning | Use as model input? |
|---|---|---|---|---|
| `step` | integer | 1-192 | Hourly step. | No as a raw predictor. Use for time splits. |
| `event_sequence` | integer | 1-34,987, unique | Event order, including order within a step. | No. Ordering and audit only. |
| `type` | string | `PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT` | Transaction type. | Yes, after encoding. |
| `amount` | float | Positive; observed 266.23-50,000.00 | Transaction amount. | Yes. |
| `nameOrig` | string | `Cxxxxxx` customer IDs | Pseudo sender account ID. | No as a raw ID. Use to build sender history. |
| `oldbalanceOrg` | float | Nonnegative | Sender balance before the transaction. | Use with care. |
| `newbalanceOrig` | float | Nonnegative | Sender balance after the transaction. | Use with care. |
| `nameDest` | string | `Cxxxxxx` customer IDs or `Mxxxxx` merchant IDs | Pseudo recipient account ID. | No as a raw ID. Use to build recipient history. |
| `oldbalanceDest` | float | Nonnegative | Recipient balance before the transaction. | Use with care. |
| `newbalanceDest` | float | Nonnegative | Recipient balance after the transaction. | Use with care. |
| `isFraud` | float, all blank | Blank | Intentionally blank. PaySim fraud label is not used here. | No. |
| `isFlaggedFraud` | float, all blank | Blank | Intentionally blank. PaySim flag is not used here. | No. |
| `isATO` | integer | `0`, `1` | Transaction label. `1` means synthetic ATO. | Target only. Never an input. |
| `ato_scenario` | string | Ten scenario labels, listed in section 6 | Generation scenario. | No. Audit only. |
| `dataset_source` | string | `synthetic` | Data source label. | No. Audit only. |
| `account_compromised` | integer | `0`, `1` | Account-level scenario metadata. | No. Audit only. |

Only `isFraud` and `isFlaggedFraud` are missing. Each has 34,987 blanks. The total is 69,974 missing values. No other column has missing values.

`isATO` is the label. `ato_scenario`, `dataset_source`, and `account_compromised` are audit-only fields.

## 6. Scenario table

| Group | Scenario | Rows | What it simulates |
|---|---|---:|---|
| History | `normal_history` | 30,157 | Ordinary history, steps 1-168. |
| Background | `background_activity` | 4,025 | Ordinary active-period transactions, steps 169-192. |
| ATO | `ato_velocity_burst` | 300 | 12 transfers in one step for each of 25 accounts. |
| ATO | `ato_amount_deviation` | 125 | 5 transfers at 2.5x the sender's normal median for each of 25 accounts. |
| ATO | `ato_unfamiliar_recipient` | 150 | 6 transfers to recipients the sender has not paid before, for each of 25 accounts. |
| ATO | `ato_transaction_type_deviation` | 150 | 6 transfers using the sender's least-used type, for each of 25 accounts. |
| Lookalike | `legitimate_velocity` | 30 | 3 payments in one step for each of 10 accounts. |
| Lookalike | `legitimate_new_recipients` | 30 | 3 payments to new recipients for each of 10 accounts. |
| Lookalike | `legitimate_large_amount` | 10 | 1 transfer at 2x the sender's normal median, capped at 75,000, for each of 10 accounts. |
| Lookalike | `legitimate_type_variation` | 10 | 1 transaction using an unused or least-used type for each of 10 accounts. |
| **Total** | | **34,987** | |

The four ATO scenarios contain 725 rows. The four legitimate lookalike scenarios contain 80 rows.

## 7. Validation and diagnostics

Run these commands from the repository root.

| Command | What it checks | Expected result |
|---|---|---|
| `python -m src.data.synthetic.validate_normal_histories` | Normal-history structure, counts, amounts, labels, metadata, ordering, and balances. | `All validation checks passed.` |
| `python -m src.data.synthetic.validate_ato_dataset` | Combined event order, counts, accounts, scenario totals, velocity, amount deviation, recipient novelty, background activity, balances, and chronology. | `ALL VALIDATION CHECKS PASSED` |
| `python -m src.data.synthetic.diagnose_ato_dataset` | Scenario distributions, recipient sampling, velocity, amount deviation, novelty, type deviation, balance integrity, and label consistency. | `Checks: 33 PASS, 0 FAIL` |

The diagnostic command writes no files by default. Add `--save` to write CSV reports to `data/synthetic/diagnostics/`. Add `--verbose` for more detail. Use `--input` and `--output-dir` to point at another dataset or report folder.

## 8. Known limits

- Recipient novelty gives almost no signal. 98.58% of normal-history rows go to a recipient the sender never paid before.
- Velocity burst is easy. Normal history has at most 1 transaction per sender per step. The ATO burst uses 12.
- Lookalike hard-negative rows are few. The file has only 80 legitimate lookalike rows.
- Amount deviation is a generator fingerprint. ATO amount-deviation rows target exactly 2.5x the sender's normal median, rounded up to cents. Normal-history amounts reach p95 3.11x the sender's median, and only 9.14% of normal-history rows (2,755 of 30,157) already exceed 2.5x. The ATO maximum is 19,143.20. The normal maximum is 50,000.
- The synthetic graph is essentially random. Recipient choice is sampled, so graph structure is not realistic.
- Report results per scenario. Aggregate scores can hide a weak scenario.

## 9. Open decisions

- Define the Model A recipient label. This guide does not choose a definition.
- Decide whether PaySim balance columns are allowed as model inputs.
- Decide whether to build synthetic v2 with realistic normal behaviour: favourite recipients, per-sender amounts and types, and active hours. Build v2 as new files. Keep v1 as the baseline.
