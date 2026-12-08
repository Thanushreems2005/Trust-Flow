# Synthetic v1 Data Baseline (Historical)

Code and data removed from the working tree. Recover with: git checkout synthetic-v1-baseline

This file records the retired synthetic v1 data baseline. The v1 CSV files were not tracked by Git because `data/` is ignored; after checking out the tag, regenerate them with the commands below using the tagged v1 generator.

- Branch when recorded: `cleanup/restructure`
- Algorithm: SHA-256
- Recorded: 2026-12-06
- Status: replaced by `synthetic_ato`; kept for history and recovery.

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| PaySim raw transactions | `data/raw/PS_20174392719_1491204439457_log.csv` | `16910F90577B0D981BF8FF289714510BB89BC71BFF7D3F220F024E287E4EEA6B` | - |
| Synthetic normal account histories | `data/synthetic/normal_account_histories.csv` | `756B2732ABFCEA5736195C0F28396DFD2D13527CDEAF0739D441E0802DBC9EF8` | `C2E56B7C2AF75EC2BF07961933D97BDE782C7A55C6CD12E5565BB7B08C0B255F` |
| Synthetic ATO transactions | `data/synthetic/synthetic_ato_transactions.csv` | `F34927B36AC7CD69F25C0FE994B340BA63C4923A5A7F7C433D7635FDBD70FDE8` | `7E7DFE2C93AC311AE733421090AFE4CCAD91483B773E464FA892B5DDFB498AAF` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The synthetic files matched these hashes in three separate runs: default hash seed, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`.

## Regeneration commands after checking out the tag

```powershell
.venv\Scripts\python.exe -m src.data.synthetic.step01_generate_normal_histories
.venv\Scripts\python.exe -m src.data.synthetic.step02_generate_ato_scenarios
```

The first command writes `data/synthetic/normal_account_histories.csv`. The second command writes `data/synthetic/synthetic_ato_transactions.csv` and `data/synthetic/synthetic_ato_summary.txt`.

## Verification command

```powershell
Get-FileHash -Algorithm SHA256 `
  -LiteralPath 'data/raw/PS_20174392719_1491204439457_log.csv', `
               'data/synthetic/normal_account_histories.csv', `
               'data/synthetic/synthetic_ato_transactions.csv'
```
