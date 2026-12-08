# TrustFlow Data Guide

This guide describes the data used by TrustFlow. It covers the raw PaySim data and the synthetic account-takeover data.

## 1. What this data is for

TrustFlow studies two related risks. PaySim supports recipient-risk analysis (Model A). `synthetic_ato` supports sender-behaviour analysis and account-takeover detection (Model B). PaySim senders almost never repeat, so sender-history patterns must come from synthetic data.

| Role | Dataset | Purpose |
|---|---|---|
| Model A: recipient risk | PaySim raw transactions | Study recipient behaviour and recipient history. |
| Sender behaviour | `synthetic_ato` normal history | Provide repeated sender behaviour that PaySim does not contain. |
| Model B: account takeover | `synthetic_ato` transactions | Build and test transaction-level ATO detection. |

## 2. Folder map

All files under `data/` are Git-ignored by the `/data/` rule. Only `.gitkeep` files are exempt.

| Path | Contents | Status |
|---|---|---|
| `data/raw/PS_20174392719_1491204439457_log.csv` | Original PaySim transactions. | Irreplaceable here. Download it from Kaggle. |
| `data/synthetic_ato/customer_profiles.csv` | Per-customer ground-truth profiles, never a model input. | Regenerable with `step01`. |
| `data/synthetic_ato/normal_account_histories.csv` | Synthetic normal history, steps 1-720. | Regenerable with `step01`. |
| `data/synthetic_ato/synthetic_ato_transactions.csv` | Combined history, validation, and test rows, steps 1-1,560. | Regenerable with `step01` then `step02`. |
| `data/synthetic_ato/synthetic_ato_summary.txt` | Human-readable summary of the synthetic dataset. | Regenerable with `step02`. |
| `data/synthetic_ato/diagnostics/` | Optional diagnostic CSV reports. | Regenerable with `diagnose_ato_dataset --save`. |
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

`step01_generate_normal_histories.py` creates 720 hours of ordinary transactions for 2,000 customer accounts and 250 merchant accounts. It writes customer profiles plus `data/synthetic_ato/normal_account_histories.csv`.

`step02_generate_ato_scenarios.py` reads the profiles and normal history. It adds validation steps 721-1,056 and test steps 1,057-1,560, then writes the combined dataset and summary. `synthetic_ato` replaced synthetic v1 because v1 had weak, random recipient behaviour and only 80 lookalikes; v1 is archived in [`docs/synthetic-v1-baseline.md`](synthetic-v1-baseline.md).

Seed: `2026`. The specification records the reason for each count and time window.

### Run commands

Run these commands from the repository root, in this order.

```powershell
.venv\Scripts\python.exe -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026
.venv\Scripts\python.exe -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026
```

### Output files

| File | Written by | Contents |
|---|---|---|
| `data/synthetic_ato/customer_profiles.csv` | `step01` | Per-customer ground-truth profiles. |
| `data/synthetic_ato/normal_account_histories.csv` | `step01` | Normal history only, steps 1-720. |
| `data/synthetic_ato/synthetic_ato_transactions.csv` | `step02` | Combined history, validation, and test rows. |
| `data/synthetic_ato/synthetic_ato_summary.txt` | `step02` | Row counts and scenario summary. |

### Reproducibility proof

The synthetic files were regenerated into a temporary folder. The runs used `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`. All three runs matched.

```powershell
$tmp = Join-Path $env:TEMP "trustflow-data-check"

.venv\Scripts\python.exe -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir $tmp --seed 2026

.venv\Scripts\python.exe -m src.data.synthetic_ato.step02_generate_ato_scenarios `
  --normal-input "$tmp\normal_account_histories.csv" `
  --output-dir $tmp --seed 2026
```

| Dataset | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|
| Normal history | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| ATO transactions | `D99EEEEF96EC05741F6A75A896C83A18A67312CE9DB7E54414B9C2AC590BC9A5` | `D03E369117CE6DD20A2A04C475C96F750B0B692EF001A75DBF7886B0EB704E17` |
| ATO summary | `C7B1480D260C2465A25D7C9EB2B00258365FDDE7AFAA3927352FF221AA6F834A` | `63EFA650F2D2C3F83F1B6C29ECFF2751F1DB4280C98F0BB9D09700CE60450BC3` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

## 5. Synthetic ATO column dictionary

The CSV has 675,722 rows and 19 columns. The first 16 columns reuse the v1 schema; the last three are synthetic-ATO audit fields.

| Column | Type | Allowed values or range | Meaning | Use as model input? |
|---|---|---|---|---|
| `step` | integer | 1-1,560 | Hourly step. | No as a raw predictor. Use for time splits. |
| `event_sequence` | integer | 1-675,722, unique | Event order, including order within a step. | No. Ordering and audit only. |
| `type` | string | `PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT` | Transaction type. | Yes, after encoding. |
| `amount` | float | Positive; observed 50.00-67,217.09 | Transaction amount. | Yes. |
| `nameOrig` | string | `Cxxxxxx` customer IDs | Pseudo sender account ID. | No as a raw ID. Use to build sender history. |
| `oldbalanceOrg` | float | Nonnegative | Sender balance before the transaction. | Use with care. |
| `newbalanceOrig` | float | Nonnegative | Sender balance after the transaction. | Use with care. |
| `nameDest` | string | `Cxxxxxx` customer or mule IDs; `Mxxxxx` merchant IDs | Pseudo recipient account ID. | No as a raw ID. Use to build recipient history. |
| `oldbalanceDest` | float | Nonnegative | Recipient balance before the transaction. | Use with care. |
| `newbalanceDest` | float | Nonnegative | Recipient balance after the transaction. | Use with care. |
| `isFraud` | float, all blank | Blank | Intentionally blank. PaySim fraud label is not used here. | No. |
| `isFlaggedFraud` | float, all blank | Blank | Intentionally blank. PaySim flag is not used here. | No. |
| `isATO` | integer | `0`, `1` | Transaction label. `1` means synthetic ATO. | Target only. Never an input. |
| `ato_scenario` | string | 13 scenario labels, listed in section 6 | Generation scenario. | No. Audit only. |
| `dataset_source` | string | `synthetic` | Data source label. | No. Audit only. |
| `account_compromised` | integer | `0`, `1` | Account-level scenario metadata. | No. Audit only. |
| `window` | string | `history`, `validation`, `test` | Time split. | No. Split metadata only. |
| `recipient_kind` | string | `favourite`, `merchant`, `mule`, `new` | Recipient audit class. | No. Audit only; never an input. |
| `ato_signals` | string | `normal`, `background`, `lookalike`, or pipe-separated signal names | Signal audit for ATO rows. | No. Audit only. |

Only `isFraud` and `isFlaggedFraud` are missing. Each has 675,722 blanks. The total is 1,351,444 missing values. No other column has missing values.

`isATO` is the label. `ato_scenario`, `dataset_source`, `account_compromised`, `window`, `recipient_kind`, and `ato_signals` are audit-only or split-only fields.

## 6. Scenario table

| Group | Scenario | Rows | What it simulates |
|---|---|---:|---|
| History | `normal_history` | 319,680 | Ordinary history, steps 1-720. |
| Background | `background_activity` | 352,687 | Ordinary validation/test transactions after history. |
| ATO | `ato_velocity_burst` | 324 | 4-16 transactions over 1-3 steps for each of 35 accounts. |
| ATO | `ato_amount_deviation` | 205 | 3-10 transactions at 1.8-12.0x the sender's normal median for each of 30 accounts. |
| ATO | `ato_unfamiliar_recipient` | 269 | 4-12 transactions, mostly to the mule pool, for each of 35 accounts. |
| ATO | `ato_transaction_type_deviation` | 140 | 3-8 transactions, mostly non-primary type, for each of 25 accounts. |
| ATO | `ato_off_hours` | 131 | 3-8 transactions, mostly outside the home window, for each of 25 accounts. |
| ATO | `ato_low_and_slow` | 144 | 4-10 transactions over 10-30 steps, deliberately close to normal, for each of 20 accounts. |
| ATO | `ato_mixed` | 306 | 6-14 transactions combining two signals for each of 30 accounts. |
| Lookalike | `legitimate_velocity` | 700 | Legitimate rapid activity for 120 accounts. |
| Lookalike | `legitimate_large_amount` | 120 | One large legitimate purchase per account for 120 accounts. |
| Lookalike | `legitimate_new_recipients` | 554 | Legitimate payments to new recipients for 120 accounts. |
| Lookalike | `legitimate_type_variation` | 230 | Legitimate non-primary type use for 80 accounts. |
| Lookalike | `legitimate_off_hours` | 232 | Legitimate activity outside the home window for 60 accounts. |
| **Total** | | **675,722** | |

The seven ATO scenarios contain 1,519 positive rows across 200 compromised accounts. The five legitimate lookalike scenarios contain 1,836 rows across 500 accounts.

## 7. Validation and diagnostics

Run these commands from the repository root.

| Command | What it checks | Expected result |
|---|---|---|
| `python -m src.data.synthetic_ato.validate_normal_histories` | Normal-history structure, counts, amounts, labels, metadata, ordering, and balances. | `All validation checks passed.` |
| `python -m src.data.synthetic_ato.validate_ato_dataset` | Combined event order, counts, accounts, scenario totals, velocity, amount deviation, recipient novelty, background activity, balances, and chronology. | `ALL VALIDATION CHECKS PASSED` |
| `python -m src.data.synthetic_ato.diagnose_ato_dataset --input data/synthetic_ato/synthetic_ato_transactions.csv --verbose` | A1-A14 acceptance checks, scenario-feature AUCs, and seed stability. | Seed 2026 passes A1-A14; seed 2028 fails A8 only on `ato_low_and_slow`. |

The diagnostic command writes no files by default. Add `--save` to write CSV reports to `data/synthetic_ato/diagnostics/`. Add `--verbose` for more detail. Use `--input` and `--output-dir` to point at another dataset or report folder.

## 8. Known limits

- `ato_low_and_slow` is the weakest scenario by design: best single-feature test ROC-AUC ranges from `0.59` to `0.63`; logistic test ROC-AUC ranges from `0.63` to `0.70` across seeds.
- Seed-to-seed variation is about 1 to 2 standard errors. Seed `2028` fails the A8b logistic floor on `ato_low_and_slow` (`0.6341` vs `0.65`); this is accepted and recorded in the baseline.
- The synthetic graph is still sampled rather than learned from real behaviour. Recipient popularity uses a configured Zipf shape, so graph structure is not fully realistic.
- Lookalike hard negatives are larger than in v1 but remain small relative to the full dataset: 1,836 rows out of 675,722.
- Report results per scenario. Aggregate scores can hide the weak `ato_low_and_slow` scenario.
- Data CSVs are not tracked by Git; verify them with SHA-256 and the baseline documents.

## 9. Open decisions

- Define the Model A recipient label. This guide does not choose a definition.
- Decide whether PaySim balance columns are allowed as model inputs.
- Decide how to handle the accepted `ato_low_and_slow` weakness in Model B evaluation and reporting.
- Build feature engineering against `data/synthetic_ato/synthetic_ato_transactions.csv`; do not use `isATO`, scenario, window, recipient-kind, or signal audit fields as predictors.
