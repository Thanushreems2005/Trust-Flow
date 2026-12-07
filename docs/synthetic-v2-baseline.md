# Synthetic v2 Data Baseline

This file records the synthetic v2 hashes after the Round V2-3c amount-overlap change. Use these values to verify that later regeneration has not changed the v2 data by accident.

- Branch: `synthetic-v2`
- Algorithm: SHA-256
- Recorded: 2026-12-07
- Amount parameter: `AMOUNT_RATIO_LOG_MEDIAN = 2.2`

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_v2/normal_account_histories.csv` | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `data/synthetic_v2/customer_profiles.csv` | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| Combined synthetic ATO transactions | `data/synthetic_v2/synthetic_ato_transactions.csv` | `861BB0750244744605286D47229B6885E2819493062409600AEEDA80D167295B` | `0371606E9599FE69A8B2A9744F42F427FF8160F848E3C7DEBE21AE33ED0EA47E` |
| ATO summary | `data/synthetic_v2/synthetic_ato_summary.txt` | `FD01E7D40E24AC9D042507D8B82BD8CDD63710381E922766E9679D996CB8C0B5` | `56E681FB33562029877CC3B84AC3F31C39853553E911011C2088ECAC3A601006` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The step01 hashes are unchanged from the previous baseline. The step02 combined and summary hashes changed after `AMOUNT_RATIO_LOG_MEDIAN` moved from `3.0` to `2.2`.

The step02 files matched these hashes in three separate runs: `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`.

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
- The step02 combined and summary hashes are the new reference point for Round V2-3c.
