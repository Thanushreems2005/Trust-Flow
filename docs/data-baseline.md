# TrustFlow Data Baseline

This file records the data hashes captured at the start of the cleanup work. Use these values to verify that cleanup, renaming, or regeneration has not changed the source data by accident.

- Branch: `cleanup/restructure`
- Algorithm: SHA-256
- Recorded: 2026-12-06
- Backup verified at: `../TrustFlow_backup`

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| PaySim raw transactions | `data/raw/PS_20174392719_1491204439457_log.csv` | `16910F90577B0D981BF8FF289714510BB89BC71BFF7D3F220F024E287E4EEA6B` | - |
| Synthetic normal account histories | `data/synthetic/normal_account_histories.csv` | `756B2732ABFCEA5736195C0F28396DFD2D13527CDEAF0739D441E0802DBC9EF8` | `C2E56B7C2AF75EC2BF07961933D97BDE782C7A55C6CD12E5565BB7B08C0B255F` |
| Synthetic ATO transactions | `data/synthetic/synthetic_ato_transactions.csv` | `F34927B36AC7CD69F25C0FE994B340BA63C4923A5A7F7C433D7635FDBD70FDE8` | `7E7DFE2C93AC311AE733421090AFE4CCAD91483B773E464FA892B5DDFB498AAF` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The synthetic files matched these hashes in three separate runs: default hash seed, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`.

## Regeneration commands

Run these commands from the repository root, in this order.

```powershell
.venv\Scripts\python.exe -m src.data.synthetic.step01_generate_normal_histories
.venv\Scripts\python.exe -m src.data.synthetic.step02_generate_ato_scenarios
```

The first command writes `data/synthetic/normal_account_histories.csv`. The second command writes `data/synthetic/synthetic_ato_transactions.csv` and `data/synthetic/synthetic_ato_summary.txt`.

## Environment

| Tool | Version |
|---|---|
| Python | 3.13.12 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |

## Verification command

```powershell
Get-FileHash -Algorithm SHA256 `
  -LiteralPath 'data/raw/PS_20174392719_1491204439457_log.csv', `
               'data/synthetic/normal_account_histories.csv', `
               'data/synthetic/synthetic_ato_transactions.csv'
```

## Notes

- `data/raw/` must not be edited.
- The synthetic CSVs are the reference point for the later regeneration comparison.
- The backup was verified with matching file counts, total bytes, and these three hashes before this baseline was recorded.
