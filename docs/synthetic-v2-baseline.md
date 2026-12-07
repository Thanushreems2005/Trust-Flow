# Synthetic v2 Data Baseline

This file records the synthetic v2 hashes after the Round V2-3d background-model fix. Use these values to verify that later regeneration has not changed the v2 data by accident.

- Branch: `synthetic-v2`
- Algorithm: SHA-256
- Recorded: 2026-12-07
- Amount parameter: `AMOUNT_RATIO_LOG_MEDIAN = 2.2`
- Background model: step01 profile probabilities plus `1 + Poisson` extra transactions

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_v2/normal_account_histories.csv` | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `data/synthetic_v2/customer_profiles.csv` | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| Combined synthetic ATO transactions | `data/synthetic_v2/synthetic_ato_transactions.csv` | `D99EEEEF96EC05741F6A75A896C83A18A67312CE9DB7E54414B9C2AC590BC9A5` | `D03E369117CE6DD20A2A04C475C96F750B0B692EF001A75DBF7886B0EB704E17` |
| ATO summary | `data/synthetic_v2/synthetic_ato_summary.txt` | `C7B1480D260C2465A25D7C9EB2B00258365FDDE7AFAA3927352FF221AA6F834A` | `63EFA650F2D2C3F83F1B6C29ECFF2751F1DB4280C98F0BB9D09700CE60450BC3` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The step01 hashes are unchanged from the previous baseline. The step02 combined and summary hashes changed because background activity now follows the step01 customer activity model.

The step02 files matched these hashes in three separate runs: `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`.

Acceptance status for this baseline: the official validator and diagnostics pass, including A14. A13 seed `2028` fails A8b because `ato_low_and_slow` best test ROC-AUC is `0.5939`, below `0.60`.

## Regeneration commands

Run these commands from the repository root, in this order.

```powershell
python -m src.data.synthetic_v2.step01_generate_normal_histories --output-dir data/synthetic_v2 --seed 2026
python -m src.data.synthetic_v2.step02_generate_ato_scenarios --normal-input data/synthetic_v2/normal_account_histories.csv --output-dir data/synthetic_v2 --seed 2026
```

The first command writes `normal_account_histories.csv` and `customer_profiles.csv`. The second command writes `synthetic_ato_transactions.csv` and `synthetic_ato_summary.txt`.

## Verification command

```powershell
Get-FileHash -Algorithm SHA256 `
  -LiteralPath 'data/synthetic_v2/normal_account_histories.csv', `
               'data/synthetic_v2/customer_profiles.csv', `
               'data/synthetic_v2/synthetic_ato_transactions.csv', `
               'data/synthetic_v2/synthetic_ato_summary.txt'
```

## Notes

- `data/raw/`, `data/synthetic/`, and v1 files must not be edited.
- The step01 output hashes must stay `3827016C...` for normal histories and `DC9B23A5...` for profiles.
- The step02 combined and summary hashes are the new reference point for Round V2-3d.
