# Synthetic ATO Data Baseline

This file records the `synthetic_ato` hashes after the Round V2-3d background-model fix. Use these values to verify that later regeneration has not changed the synthetic ATO data by accident. These files are not tracked by Git because `data/` is ignored.

- Branch: current feature branch
- Algorithm: SHA-256
- Recorded: 2026-12-07
- Amount parameter: `AMOUNT_RATIO_LOG_MEDIAN = 2.2`
- Background model: step01 profile probabilities plus `1 + Poisson` extra transactions

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_ato/normal_account_histories.csv` | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `data/synthetic_ato/customer_profiles.csv` | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| Combined synthetic ATO transactions | `data/synthetic_ato/synthetic_ato_transactions.csv` | `D99EEEEF96EC05741F6A75A896C83A18A67312CE9DB7E54414B9C2AC590BC9A5` | `D03E369117CE6DD20A2A04C475C96F750B0B692EF001A75DBF7886B0EB704E17` |
| ATO summary | `data/synthetic_ato/synthetic_ato_summary.txt` | `C7B1480D260C2465A25D7C9EB2B00258365FDDE7AFAA3927352FF221AA6F834A` | `63EFA650F2D2C3F83F1B6C29ECFF2751F1DB4280C98F0BB9D09700CE60450BC3` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The step01 hashes are unchanged from the previous baseline. The step02 combined and summary hashes changed because background activity now follows the step01 customer activity model.

The step02 files matched these hashes in three separate runs: `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`.

Acceptance status for this baseline: the official dataset (seed `2026`) passes A1-A14. Robustness seed `2027` passes all checks; seed `2028` fails A8 on `ato_low_and_slow` (logistic test ROC-AUC `0.6341` < `0.65`; best single-feature `0.5939`). The A8b rule and generator were not changed after seeing this result.

### A13 seed x check table

| Seed | Runtime(s) | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A14 |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026 (input) | 298.99 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 2027 | 375.54 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 2028 | 378.85 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |

Total A13 runtime: `1055.30s`.

### Per-scenario A8b table

| Seed | Scenario | Best feature | Test AUC | SE | Logistic | Info>0.60 |
|---:|---|---|---:|---:|---:|---|
| 2026 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8804 | 0.0151 | 0.9192 | yes |
| 2026 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8930 | 0.0059 | 0.9041 | yes |
| 2026 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.9022 | 0.0072 | 0.9515 | yes |
| 2026 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.7839 | 0.0251 | 0.8897 | yes |
| 2026 | `ato_off_hours` | `off_hours_flag` | 0.6427 | 0.0185 | 0.7206 | yes |
| 2026 | `ato_low_and_slow` | `new_recipient_flag` | 0.6325 | 0.0252 | 0.6958 | yes |
| 2026 | `ato_mixed` | `amount_to_prior_median` | 0.8804 | 0.0051 | 0.9412 | yes |
| 2027 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8472 | 0.0160 | 0.8755 | yes |
| 2027 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8669 | 0.0060 | 0.8697 | yes |
| 2027 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.9075 | 0.0066 | 0.9443 | yes |
| 2027 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.8073 | 0.0247 | 0.8825 | yes |
| 2027 | `ato_off_hours` | `off_hours_flag` | 0.6618 | 0.0167 | 0.7347 | yes |
| 2027 | `ato_low_and_slow` | `new_recipient_flag` | 0.6259 | 0.0264 | 0.6946 | yes |
| 2027 | `ato_mixed` | `amount_to_prior_median` | 0.8852 | 0.0054 | 0.9151 | yes |
| 2028 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8793 | 0.0137 | 0.9063 | yes |
| 2028 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8715 | 0.0053 | 0.8836 | yes |
| 2028 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.8984 | 0.0079 | 0.9478 | yes |
| 2028 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.7760 | 0.0238 | 0.8600 | yes |
| 2028 | `ato_off_hours` | `off_hours_flag` | 0.6688 | 0.0159 | 0.7321 | yes |
| 2028 | `ato_low_and_slow` | `sender_tx_count_this_step` | 0.5939 | 0.0274 | 0.6341 | no |
| 2028 | `ato_mixed` | `amount_to_prior_median` | 0.8689 | 0.0051 | 0.9255 | yes |

## Known limitations

- `ato_low_and_slow` is the weakest scenario by design: best single-feature test ROC-AUC ranges from `0.59` to `0.63`; logistic test ROC-AUC ranges from `0.63` to `0.70` across seeds.
- Seed-to-seed variation is about `1` to `2` standard errors.
- Seed `2028` fails the A8b logistic floor on `ato_low_and_slow` (`0.6341` vs `0.65`). This is accepted, reported, and not hidden; no threshold or generator change was made.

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
  -LiteralPath 'data/synthetic_ato/normal_account_histories.csv', `
               'data/synthetic_ato/customer_profiles.csv', `
               'data/synthetic_ato/synthetic_ato_transactions.csv', `
               'data/synthetic_ato/synthetic_ato_summary.txt'
```

## Notes

- `data/raw/` must not be edited.
- The retired v1 baseline is documented in `docs/synthetic-v1-baseline.md` and recoverable from tag `synthetic-v1-baseline`.
- The step01 output hashes must stay `3827016C...` for normal histories and `DC9B23A5...` for profiles.
- The step02 combined and summary hashes are the new reference point for Round V2-3d.
- The data files are local generated outputs; `git status` will not show them.
