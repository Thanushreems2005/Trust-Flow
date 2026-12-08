# Synthetic ATO Data Baseline

This file records the `synthetic_ato` hashes after the Round V2-H mule-ID relabel. Use these values to verify that later regeneration has not changed the synthetic ATO data by accident. These files are not tracked by Git because `data/` is ignored.

- Branch: `synthetic-v2`
- Algorithm: SHA-256
- Recorded: 2026-12-08
- Amount parameter: `AMOUNT_RATIO_LOG_MEDIAN = 2.2`
- Background model: step01 profile probabilities plus `1 + Poisson` extra transactions
- Cohort split: seeded random permutation of sorted account IDs, with the 40/60 validation/test share unchanged
- Account IDs: final seeded relabel mapping at write time; internal generation still uses canonical IDs

## File hashes

| Dataset | Path | Raw SHA-256 | LF-normalized SHA-256 |
|---|---|---|---|
| Normal account histories | `data/synthetic_ato/normal_account_histories.csv` | `9C9B16E974FA2A904B6A487B21B8099A9D968AE9D493798661FBE321F5199A60` | `0B8805EED55762FB717AEE2C7BB4A1E31C0423468C4F7E7BDEB9C3A8D5CD17CE` |
| Customer profiles | `data/synthetic_ato/customer_profiles.csv` | `2F725BDAEBB8D12FDF53FEA3C99909DFE1FBA4754882EA43CBEC6A7BB6BFB6EC` | `C05D418CB4EBF31E34261030C314EF4397E7944DD47A5C88634AA3AC6B060B53` |
| Combined synthetic ATO transactions | `data/synthetic_ato/synthetic_ato_transactions.csv` | `526A781E43450B74F1B5E51B14BB15C76599859046844AB73AE99B221F8254C5` | `CA816E6AE7BC14A8505BB3FC7157814CD8AAB0DB15E550D089866EFAA45AC87E` |
| ATO summary | `data/synthetic_ato/synthetic_ato_summary.txt` | `70CF30AD7F0E03FD6BE32C440B97D4F2398C1F2BC534EF8D25C82BB4ECC88144` | `E5D21E0E8326A22DB8BC1638006566A960891045B144A03CC8371D300E420A2A` |

LF-normalized means `\r\n` is replaced with `\n` before hashing.

The step01 hashes changed because customer and mule IDs are now relabelled at write time. The step02 combined hash changed for the same reason. The summary hash is unchanged because it contains no account IDs.

The files matched these hashes in three separate full rebuilds: `PYTHONHASHSEED=0`, `PYTHONHASHSEED=1`, and `PYTHONHASHSEED=2`. Each rebuild also matched the working files byte for byte.

Row counts are unchanged: total `675,816`; history `319,680`; post-history `356,136`; ATO `1,560`; lookalikes `1,894`. The V2 verifier now checks these values with this baseline as its source.

Acceptance status for this baseline: the official dataset (seed `2026`) FAILS A8b on `ato_low_and_slow` (logistic test ROC-AUC `0.6287` < `0.65`; best single-feature `0.6091`). Seed `2027` fails A8c on `ato_low_and_slow` (logistic test ROC-AUC `0.6555` does not beat the best single-feature AUC `0.6618`). Seed `2028` fails A8b on `ato_low_and_slow` (logistic test ROC-AUC `0.6331` < `0.65`; best single-feature `0.5966`). The A8b rule and generator were not changed after seeing these results.

V8b now PASSES: mule-ID AUC is validation `0.5283` and test `0.5559`, with mule numeric IDs spanning `103-1912`. V8 still flags four non-signal balance columns: `oldbalanceDest` validation `0.6104`, `newbalanceDest` validation `0.6102`, `oldbalanceDest_C` validation/test `0.6417/0.6536`, and `newbalanceDest_C` validation/test `0.6416/0.6536`. The `nameDest_numeric` columns are no longer flagged.

### Step 1 leakage diagnosis (seed 2026, C recipients)

Validation: C rows `87,948`; ATO positives `434`; mule recipient rows `1,066`; non-mule rows `86,882`.

- `oldbalanceDest`: all best `0.6417` (raw `0.3583`); exclude mules `0.5289` (raw `0.5289`).
- `newbalanceDest`: all best `0.6416` (raw `0.3584`); exclude mules `0.5292` (raw `0.5292`).
- `nameDest` numeric: all best `0.5208` (raw `0.4792`); exclude mules `0.5498` (raw `0.4502`).
- `mule_from_oldbalanceDest`: best `1.0000` (raw `0.0000`).

Test: C rows `126,810`; ATO positives `680`; mule recipient rows `2,064`; non-mule rows `124,746`.

- `oldbalanceDest`: all best `0.6536` (raw `0.3464`); exclude mules `0.5225` (raw `0.5225`).
- `newbalanceDest`: all best `0.6536` (raw `0.3464`); exclude mules `0.5226` (raw `0.5226`).
- `nameDest` numeric: all best `0.5237` (raw `0.5237`); exclude mules `0.5113` (raw `0.5113`).
- `mule_from_oldbalanceDest`: best `0.9998` (raw `0.0002`).

### A13 seed x check table

| Seed | Runtime(s) | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A14 |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026 (input) | 394.31 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |
| 2027 | 388.03 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |
| 2028 | 466.10 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | PASS |

Total A13 runtime: `1257.22s` (limit `1800s`).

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
- V8 still flags the balance columns above. The C-only balance flags disappear when mule-recipient rows are excluded, as shown in the Step 1 diagnosis.
- Windowed features did not lift low_and_slow beyond sampling noise; it remains the hardest scenario.
- Mule accounts are separable by recipient balance (AUC about 1.0). V8 flags oldbalanceDest/newbalanceDest for this reason (AUC drops to 0.52-0.53 when mule-recipient rows are excluded). Handled by the model input policy, not by changing the data. low_and_slow fails A8 on all three seeds and windowed features did not lift it.

### Windowed low_and_slow diagnostic

These tables are informational only. They are not acceptance checks and have no threshold.

| Seed | Scenario | Test pos | 7 AUC | 7 SE | +4 AUC | +4 SE | Delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2026 (input) | `ato_low_and_slow` | 88 | 0.6287 | 0.0306 | 0.6232 | 0.0372 | -0.0055 |

| Seed | Control | Test pos | 7 AUC | 7 SE | +4 AUC | +4 SE | Delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2026 (input) | `ato_velocity_burst` | 205 | 0.8728 | 0.0152 | 0.9008 | 0.0129 | +0.0280 |
| 2026 (input) | `ato_off_hours` | 84 | 0.7543 | 0.0213 | 0.7848 | 0.0250 | +0.0305 |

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
- The step01 output hashes are the new reference point for Round V2-H.
- The step02 combined and summary hashes are the new reference point for Round V2-H.
- The data files are local generated outputs; `git status` will not show them.
