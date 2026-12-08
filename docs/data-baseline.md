# TrustFlow Data Baseline

This file records the current data hashes for the two TrustFlow data tracks. PaySim is the source data for Model A (recipient risk). `synthetic_ato` is the account-takeover data for Model B. The retired synthetic v1 baseline is documented in [`docs/synthetic-v1-baseline.md`](synthetic-v1-baseline.md) and can be recovered from tag `synthetic-v1-baseline`.

- Algorithm: SHA-256
- Recorded: 2026-12-08
- Data directory: `data/` is ignored by Git; the CSV files are local generated outputs.

## Model A: PaySim raw data

| Dataset | Path | Raw SHA-256 |
|---|---|---|
| PaySim raw transactions | `data/raw/PS_20174392719_1491204439457_log.csv` | `16910F90577B0D981BF8FF289714510BB89BC71BFF7D3F220F024E287E4EEA6B` |

## Model B: synthetic ATO data

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_ato/normal_account_histories.csv` | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `data/synthetic_ato/customer_profiles.csv` | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| Combined synthetic ATO transactions | `data/synthetic_ato/synthetic_ato_transactions.csv` | `D99EEEEF96EC05741F6A75A896C83A18A67312CE9DB7E54414B9C2AC590BC9A5` | `D03E369117CE6DD20A2A04C475C96F750B0B692EF001A75DBF7886B0EB704E17` |
| ATO summary | `data/synthetic_ato/synthetic_ato_summary.txt` | `C7B1480D260C2465A25D7C9EB2B00258365FDDE7AFAA3927352FF221AA6F834A` | `63EFA650F2D2C3F83F1B6C29ECFF2751F1DB4280C98F0BB9D09700CE60450BC3` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The `synthetic_ato` hashes match `docs/synthetic-ato-baseline.md`. The v1 synthetic data was replaced because it had known behavioural weaknesses; it is not current.

## Regeneration commands

Run these commands from the repository root, in this order.

```powershell
python -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026
python -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026
```

The first command writes `normal_account_histories.csv` and `customer_profiles.csv`. The second command writes `synthetic_ato_transactions.csv` and `synthetic_ato_summary.txt`.

## Verification command

```powershell
Get-FileHash -Algorithm SHA256 `
  -LiteralPath 'data/raw/PS_20174392719_1491204439457_log.csv', `
               'data/synthetic_ato/normal_account_histories.csv', `
               'data/synthetic_ato/customer_profiles.csv', `
               'data/synthetic_ato/synthetic_ato_transactions.csv', `
               'data/synthetic_ato/synthetic_ato_summary.txt'
```

## Notes

- `data/raw/` must not be edited.
- The PaySim hash must stay `16910F90...`.
- The `synthetic_ato` hashes must stay as recorded above.
- Synthetic v1 history and recovery details are in [`docs/synthetic-v1-baseline.md`](synthetic-v1-baseline.md).
