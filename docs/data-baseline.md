# TrustFlow Data Baseline

This file records the data hashes captured at the start of the cleanup work. Use these values to verify that cleanup, renaming, or regeneration has not changed the source data by accident.

- Branch: `cleanup/restructure`
- Algorithm: SHA-256
- Recorded: 2026-12-06
- Backup verified at: `../TrustFlow_backup`

| Dataset | Path | SHA-256 |
|---|---|---|
| PaySim raw transactions | `data/raw/PS_20174392719_1491204439457_log.csv` | `16910F90577B0D981BF8FF289714510BB89BC71BFF7D3F220F024E287E4EEA6B` |
| Synthetic normal account histories | `data/synthetic/normal_account_histories.csv` | `756B2732ABFCEA5736195C0F28396DFD2D13527CDEAF0739D441E0802DBC9EF8` |
| Synthetic ATO transactions | `data/synthetic/synthetic_ato_transactions.csv` | `F34927B36AC7CD69F25C0FE994B340BA63C4923A5A7F7C433D7635FDBD70FDE8` |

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
