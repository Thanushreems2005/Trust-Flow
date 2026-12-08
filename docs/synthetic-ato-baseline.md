# Synthetic ATO Data Baseline

This file records the `synthetic_ato` hashes after the Round V2-F cohort-split fix. Use these values to verify that later regeneration has not changed the synthetic ATO data by accident. These files are not tracked by Git because `data/` is ignored.

- Branch: `synthetic-v2`
- Algorithm: SHA-256
- Recorded: 2026-12-08
- Amount parameter: `AMOUNT_RATIO_LOG_MEDIAN = 2.2`
- Background model: step01 profile probabilities plus `1 + Poisson` extra transactions
- Cohort split: seeded random permutation of sorted account IDs, with the 40/60 validation/test share unchanged

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_ato/normal_account_histories.csv` | `3827016CA78616012A38474C003D821013E79A147B59615E83BA4623DBA28F5A` | `AE6C84E5569096283FD79330807D2DABDBB5E7B9AA94F4AE684B52437DF1E8F4` |
| Customer profiles | `data/synthetic_ato/customer_profiles.csv` | `DC9B23A54962E8762DDEF99E7895C86CFE1D4C14A6B472114DE2CD98773371A8` | `55A952E64564BF8243D8E77D933F6D40A2D2539077D58614685EA97975ACE24E` |
| Combined synthetic ATO transactions | `data/synthetic_ato/synthetic_ato_transactions.csv` | `45FFBA3777D02F33DBECDFAAE1C6C5BD0433BD8955B9439549E7EF4E85D802DA` | `1A988A748AC4CE92121FA96D9C312BC90671744FF6A538EDDEC7E776E59453BB` |
| ATO summary | `data/synthetic_ato/synthetic_ato_summary.txt` | `70CF30AD7F0E03FD6BE32C440B97D4F2398C1F2BC534EF8D25C82BB4ECC88144` | `E5D21E0E8326A22DB8BC1638006566A960891045B144A03CC8371D300E420A2A` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The step01 hashes are unchanged from the previous baseline. The step02 combined and summary hashes changed because cohort assignment now uses a seeded random permutation instead of sorted-ID slices.

The step02 files matched these hashes in three separate full rebuilds: `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`. Each rebuild also matched the working files byte for byte.

Row counts changed relative to the previous baseline: total `675,816`; history `319,680`; post-history `356,136`; ATO `1,560`; lookalikes `1,894`. The V2 verifier still checks the previous counts, so V2 fails on the current dataset. This is a reported count deviation from the split fix, not a threshold change.

Acceptance status for this baseline: the official dataset (seed `2026`) fails A8 on `ato_low_and_slow` (best single-feature test ROC-AUC `0.6091` > `0.55`; logistic test ROC-AUC `0.6287` < `0.65`). Robustness seed `2027` fails A8 on `ato_low_and_slow` because the logistic test ROC-AUC `0.6555` does not beat the best single-feature AUC `0.6618`. Robustness seed `2028` fails A8b on `ato_low_and_slow` (logistic test ROC-AUC `0.6331` < `0.65`; best single-feature `0.5966`). The A8b rule and generator were not changed after seeing these results.

The independent verifier also flags balance columns in the validation window and `nameDest_numeric` in validation. These are known data-guide leakage risks and mule-recipient effects. The original `nameOrig_numeric` split leak is fixed: validation `0.5917`, test `0.5242`.

### A13 seed x check table

| Seed | Runtime(s) | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A14 |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026 (input) | 83.78 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |
| 2027 | 114.27 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |
| 2028 | 118.32 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |

Total A13 runtime: `318.15s`.

### Per-scenario A8b table

| Seed | Scenario | Best feature | Test AUC | SE | Logistic | Info>0.60 |
|---:|---|---|---:|---:|---:|---|
| 2026 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8457 | 0.0172 | 0.8728 | yes |
| 2026 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8836 | 0.0063 | 0.8958 | yes |
| 2026 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.9146 | 0.0041 | 0.9679 | yes |
| 2026 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.7840 | 0.0255 | 0.8563 | yes |
| 2026 | `ato_off_hours` | `off_hours_flag` | 0.6551 | 0.0171 | 0.7543 | yes |
| 2026 | `ato_low_and_slow` | `sender_tx_count_this_step` | 0.6091 | 0.0285 | 0.6287 | yes |
| 2026 | `ato_mixed` | `amount_to_prior_median` | 0.8737 | 0.0050 | 0.9321 | yes |
| 2027 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8666 | 0.0172 | 0.8995 | yes |
| 2027 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8692 | 0.0056 | 0.8747 | yes |
| 2027 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.9037 | 0.0068 | 0.9263 | yes |
| 2027 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.7698 | 0.0264 | 0.8530 | yes |
| 2027 | `ato_off_hours` | `amount_to_prior_median` | 0.6474 | 0.0157 | 0.6646 | yes |
| 2027 | `ato_low_and_slow` | `new_recipient_flag` | 0.6618 | 0.0272 | 0.6555 | yes |
| 2027 | `ato_mixed` | `amount_to_prior_median` | 0.8819 | 0.0047 | 0.9249 | yes |
| 2028 | `ato_velocity_burst` | `sender_tx_count_this_step` | 0.8741 | 0.0140 | 0.9024 | yes |
| 2028 | `ato_amount_deviation` | `amount_to_prior_median` | 0.8768 | 0.0059 | 0.8833 | yes |
| 2028 | `ato_unfamiliar_recipient` | `new_recipient_flag` | 0.9079 | 0.0061 | 0.9162 | yes |
| 2028 | `ato_transaction_type_deviation` | `rare_type_flag` | 0.7704 | 0.0243 | 0.8194 | yes |
| 2028 | `ato_off_hours` | `amount_to_prior_median` | 0.6844 | 0.0128 | 0.7211 | yes |
| 2028 | `ato_low_and_slow` | `sender_tx_count_this_step` | 0.5966 | 0.0283 | 0.6331 | no |
| 2028 | `ato_mixed` | `amount_to_prior_median` | 0.8768 | 0.0054 | 0.9106 | yes |

## Known limitations

- `ato_low_and_slow` remains the weakest scenario by design: best single-feature test ROC-AUC ranges from `0.5966` to `0.6618`; logistic test ROC-AUC ranges from `0.6287` to `0.6555` across seeds.
- Seed-to-seed variation is about `1` to `2` standard errors.
- All three checked seeds now fail A8. Seeds `2026` and `2028` fail the A8b logistic floor on `ato_low_and_slow`. Seed `2027` fails A8c because the logistic model does not beat the best single feature on `ato_low_and_slow`.
- The previous A8b amendment remains in force. No threshold or generator change was made after seeing these results.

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
- The step02 combined and summary hashes are the new reference point for Round V2-F.
- The data files are local generated outputs; `git status` will not show them.
