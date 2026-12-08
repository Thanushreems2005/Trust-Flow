# Synthetic ATO Specification

Specification and implementation contract for the `synthetic_ato` dataset. `synthetic_ato` replaces synthetic v1 as the account-takeover data for Model B; PaySim remains the source data for Model A. The retired v1 code and data are archived by tag `synthetic-v1-baseline` and documented in `docs/synthetic-v1-baseline.md`.

## 1. Layout

New code:

| File | Purpose |
|---|---|
| `src/data/synthetic_ato/__init__.py` | Package marker. |
| `src/data/synthetic_ato/config.py` | synthetic ATO constants and paths. |
| `src/data/synthetic_ato/step01_generate_normal_histories.py` | Customer profiles and normal history. |
| `src/data/synthetic_ato/step02_generate_ato_scenarios.py` | ATO, lookalike, and background rows. |
| `src/data/synthetic_ato/validate_normal_histories.py` | Schema, time, label, balance checks. |
| `src/data/synthetic_ato/validate_ato_dataset.py` | Scenario and acceptance checks. |
| `src/data/synthetic_ato/diagnose_ato_dataset.py` | Diagnostics and single-rule tests. |

New outputs:

| Path | Contents |
|---|---|
| `data/synthetic_ato/customer_profiles.csv` | One row per customer: primary type, amount median and sigma, home window, activity probabilities, favourite list, new-recipient probability. Ground truth, never a model input. step02 reads it so step01 and step02 stay in sync. |
| `data/synthetic_ato/normal_account_histories.csv` | Steps 1-720 only. |
| `data/synthetic_ato/synthetic_ato_transactions.csv` | Combined history, validation, and test rows. |
| `data/synthetic_ato/synthetic_ato_summary.txt` | Run summary. |
| `data/synthetic_ato/diagnostics/` | Diagnostic reports. |

### CSV schema

Same 16 v1 columns, same names, same order:

`step`, `event_sequence`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `dataset_source`, `account_compromised`

`isATO` remains the label. `isFraud` and `isFlaggedFraud` remain null.

### Extra audit columns

Appended after the 16 v1 columns. Later feature code must select the 16 original columns by name and must not use audit columns.

| Column | Values | Why |
|---|---|---|
| `window` | `history`, `validation`, `test` | Makes the fixed temporal split explicit and prevents a random row split. |
| `recipient_kind` | `favourite`, `new`, `mule`, `merchant`, `other` | Audits novelty, favourite reuse, and mule graph signal. |
| `ato_signals` | `normal`, `background`, `lookalike`, or pipe-separated signal names | Audits which signals each ATO row carries, especially for mixed and low-and-slow rows. |

## Model input policy

- Labels and audit columns are never model inputs: `isFraud`, `isFlaggedFraud`, `isATO`, `ato_scenario`, `account_compromised`, `dataset_source`, `window`, `recipient_kind`, `ato_signals`. `isFlaggedFraud` is PaySim's own rule-based flag, not behaviour.
- Raw account IDs (`nameOrig`, `nameDest`) are identifiers only. They are never numeric or encoded features.
- Destination balance columns (`oldbalanceDest`, `newbalanceDest`) are never model inputs for Model A or Model B, because mule accounts are separable by recipient balance (AUC about 1.0 in `synthetic_ato`, shown in V8). Sender balance columns are also excluded in v1. One ablation with balances is planned later.

## 2. Normal behaviour model

Each customer has a profile. Profiles are drawn from the seed and are stable for the whole dataset.

### Favourite recipients

- Each customer has 5-12 favourite recipients.
- 40% of favourites are merchants, 60% are customers.
- Favourites are sampled with popularity weights, so popular merchants and customers become hubs.
- For each transaction, 80-88% go to a favourite; the rest go to a recipient the sender has never paid.
- Each customer's new-recipient probability is drawn from `Uniform(0.12, 0.20)`.
- 30% of newly used recipients are added to that customer's favourite set.
- 2% of new-recipient choices go to the shared mule pool. This keeps mule membership from being a perfect rule.

Target normal new-recipient rate: 12-20% per customer, acceptance band 10-25% globally.

### Amount profile

- Base median: 5,000.
- Per-customer median: `5000 * exp(Normal(0, 0.60))`, clipped to 500-12,000.
- Per-customer log spread: `Uniform(0.45, 0.90)`.
- Amount: lognormal using the customer's own median and spread, clipped to 50-50,000, rounded to cents.
- Amount is reduced when needed to keep the sender solvent and to preserve the reserve.

### Preferred transaction types

- Each customer has one primary type: PAYMENT 50%, TRANSFER 30%, CASH_OUT 15%, DEBIT 5%.
- 70% of the customer's transactions use the primary type.
- The remaining 30% use the global mix: PAYMENT 55%, TRANSFER 25%, CASH_OUT 15%, DEBIT 5%.

### Active hours

- `hour = step % 24`.
- Each customer has a home window: start `Uniform(0, 23)`, length `Uniform(6, 12)` hours, wrapping past midnight.
- Inside the window, the per-step activity probability is `Uniform(0.30, 0.60)`.
- Outside the window, the per-step activity probability is `Uniform(0.01, 0.04)`.

### Variable activity

- If a step is active, transaction count = `1 + Poisson(0.20)`, capped at 4.
- Normal max transactions per sender per step is therefore 4.
- Every customer must have at least 60 normal-history transactions; resample the profile if not.

### Merchant popularity

- Merchant selection uses Zipf weights with exponent 1.1.
- Customer-recipient selection uses Zipf weights with exponent 0.8.
- This gives merchant and customer hubs instead of a uniform random graph.

### Balances

Same continuity rules as v1:

- Initial customer balance: `Uniform(8,000,000, 9,000,000)`.
- Reserve ratio: 0.40.
- Process transactions in `(step, event_sequence)` order.
- Sender opening balance minus amount equals sender closing balance.
- Recipient opening balance plus amount equals recipient closing balance.
- Recipients start at zero when first seen.
- No negative balances, no self-transfers, two-decimal cent rounding.
- The larger balance range preserves room for the longer normal history.

## 3. ATO scenarios

200 compromised senders split into seven cohorts. Accounts are sorted by ID; the first 40% of each cohort acts in the validation window, the rest in the test window. No random row split.

| Scenario | Accounts | Behaviour |
|---|---:|---|
| `ato_velocity_burst` | 35 | 4-16 transactions over 1-3 steps, distributed across the steps. |
| `ato_amount_deviation` | 30 | 3-10 transactions; amount ratio drawn from lognormal median 3.0, sigma 0.45, clipped to 1.8-12.0. |
| `ato_unfamiliar_recipient` | 35 | 4-12 transactions; 75% to the shared mule pool, 25% to ordinary unseen recipients; amount 0.8-2.0x median. |
| `ato_transaction_type_deviation` | 25 | 3-8 transactions; 80% non-primary type, 20% primary type; amount 0.8-2.0x median. |
| `ato_off_hours` | 25 | 3-8 transactions; 80% outside the customer's home window, 20% inside; amount 0.8-2.0x median. |
| `ato_low_and_slow` | 20 | 4-10 transactions over 10-30 steps; amount 0.6-1.8x median; 60% favourite recipients; mostly normal type and hours. |
| `ato_mixed` | 30 | 6-14 transactions over 1-5 steps; combines 2 signals from the six signal types; amount ratio uses the amount-deviation distribution. |

Mixed signal pairs, chosen evenly across the 30 mixed accounts:

- velocity + amount
- velocity + unfamiliar
- amount + unfamiliar
- unfamiliar + off-hours
- unfamiliar + type
- type + off-hours

Four of the six pairs include the unfamiliar signal, so the mule pool receives rows from both the unfamiliar and mixed cohorts.

Rules:

- No fixed burst size, duration, ratio, type, hour, or recipient class.
- Every scenario overlaps normal behaviour in at least one feature.
- `ato_low_and_slow` is deliberately close to normal.
- `ato_mixed` rows carry at least two signal names in `ato_signals`.
- ATO rows start at step 721 or later.
- Background activity for a compromised sender stops at its first ATO step and does not resume.
- Background activity uses the same per-customer in-window and out-of-window probabilities, `1 + Poisson` extra transactions, and per-step cap as normal history.
- The mule pool has 25 dedicated receiving accounts. They can receive normal and lookalike payments.
- Mule account IDs use the same customer-style format as ordinary customers: `C` plus six zero-padded digits. No role-revealing prefix. Mules are not senders in normal history.
- `recipient_kind` is an audit column only. It is never a model input and its values are not derivable from the ID prefix.

## 4. Hard negatives

500 non-compromised accounts produce lookalike rows. Planned minimum is 1,300 rows; expected about 1,900; acceptance floor is 800.

| Scenario | Accounts | Rows per account | Planned rows |
|---|---:|---|---:|
| `legitimate_velocity` | 120 | 4-8 over 1-2 steps | 480-960 |
| `legitimate_large_amount` | 120 | 1 | 120 |
| `legitimate_new_recipients` | 120 | 3-6, 10% to mules | 360-720 |
| `legitimate_type_variation` | 80 | 2-4 non-primary | 160-320 |
| `legitimate_off_hours` | 60 | 3-5 outside home window | 180-300 |

Large legitimate purchase ratio: lognormal median 4.0, sigma 0.5, clipped to 2.0-10.0 and the normal amount cap.

Lookalike rows are `isATO=0`, `account_compromised=0`, and use `legitimate_*` scenario labels.

## 5. Time plan

| Window | Steps | Length | Role |
|---|---:|---:|---|
| History | 1-720 | 720 | Generate profiles and normal history only. |
| Validation | 721-1,056 | 336 | ATO onset, threshold tuning, lookalikes, background. |
| Test | 1,057-1,560 | 504 | Final ATO and lookalike reporting. |

- Total steps: 1,560.
- Earliest ATO onset: 721.
- Latest validation onset: 1,026 (1,056 minus the 30-step maximum ATO duration).
- Latest test onset: 1,530 (1,560 minus 30).
- History is never mixed into validation or test.
- The split is by fixed step and by sorted account cohort, never by random row sampling.
- ATO rows exist in both validation and test.
- Every ATO scenario has at least 20 positive rows in each window.

## 6. Size and runtime

| Item | Value |
|---|---:|
| Customer senders | 2,000 |
| Merchants | 250 |
| Mule accounts | 25 |
| Compromised senders | 200 |
| Lookalike accounts | 500 |
| Normal-history rows | about 330,000 |
| Background rows | about 350,000 |
| ATO rows | about 1,600 |
| Lookalike rows | about 1,900 |
| Total rows | about 650,000 |
| CSV size estimate | 70-100 MB |

Runtime estimate on the recorded environment: step01 about 30-90 seconds, step02 about 2-5 minutes, validators and diagnostics about 1-3 minutes. These are estimates, not measurements.

## 7. Parameter table

Values marked "Chosen by the authors; reason not recorded." have no recorded design rationale.

| Parameter | Value | Why |
|---|---:|---|
| `RANDOM_SEED` | 2026 | Chosen by the authors; reason not recorded. |
| `TOTAL_CUSTOMERS` | 2,000 | Chosen by the authors; reason not recorded. |
| `MERCHANT_COUNT` | 250 | Chosen by the authors; reason not recorded. |
| `MULE_COUNT` | 25 | Chosen by the authors; reason not recorded. |
| `COMPROMISED_ACCOUNT_COUNT` | 200 | Chosen by the authors; reason not recorded. |
| `LOOKALIKE_ACCOUNT_COUNT` | 500 | Chosen by the authors; reason not recorded. |
| `HISTORY_STEPS` | 720 | Longer than v1's 168, as required by the brief. |
| `VALIDATION_START` | 721 | Derived: history end plus one. |
| `VALIDATION_END` | 1,056 | Derived: 721 + 336 - 1. |
| `TEST_START` | 1,057 | Derived: validation end plus one. |
| `TEST_END` | 1,560 | Derived: 1,057 + 504 - 1. |
| `TOTAL_STEPS` | 1,560 | Derived: 720 + 336 + 504. |
| `ATO_START_MIN_STEP` | 721 | Set so ATO starts only after full history. |
| `ATO_START_MAX_VALIDATION` | 1,026 | Derived: 1,056 - 30. |
| `ATO_START_MAX_TEST` | 1,530 | Derived: 1,560 - 30. |
| `MAX_ATO_DURATION_STEPS` | 30 | Set by the low-and-slow scenario. |
| `VALIDATION_COHORT_SHARE` | 0.40 | Chosen by the authors; reason not recorded. |
| `FAVOURITE_COUNT_MIN` | 5 | Chosen by the authors; reason not recorded. |
| `FAVOURITE_COUNT_MAX` | 12 | Chosen by the authors; reason not recorded. |
| `FAVOURITE_MERCHANT_SHARE` | 0.40 | Chosen by the authors; reason not recorded. |
| `FAVOURITE_REUSE_SHARE` | 0.80-0.88 | Set so most payments go to favourites while leaving room for new recipients. |
| `NEW_RECIPIENT_PROB_MIN` | 0.12 | Set inside the brief's 10-25% band. |
| `NEW_RECIPIENT_PROB_MAX` | 0.20 | Set inside the brief's 10-25% band. |
| `NEW_RECIPIENT_ADDED_FAVOURITE_PROB` | 0.30 | Chosen by the authors; reason not recorded. |
| `NORMAL_MULE_TRAFFIC_SHARE` | 0.02 | Chosen by the authors; reason not recorded. |
| `BASE_AMOUNT_MEDIAN` | 5,000 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_MEDIAN_LOG_SIGMA` | 0.60 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_MEDIAN_MIN` | 500 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_MEDIAN_MAX` | 12,000 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_AMOUNT_SIGMA_MIN` | 0.45 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_AMOUNT_SIGMA_MAX` | 0.90 | Chosen by the authors; reason not recorded. |
| `MIN_TRANSACTION_AMOUNT` | 50 | Chosen by the authors; reason not recorded. |
| `MAX_TRANSACTION_AMOUNT` | 50,000 | Chosen by the authors; reason not recorded. |
| `PRIMARY_TYPE_PROBABILITIES` | PAYMENT 0.50, TRANSFER 0.30, CASH_OUT 0.15, DEBIT 0.05 | Chosen by the authors; reason not recorded. |
| `PRIMARY_TYPE_SHARE` | 0.70 | Chosen by the authors; reason not recorded. |
| `GLOBAL_TYPE_PROBABILITIES` | PAYMENT 0.55, TRANSFER 0.25, CASH_OUT 0.15, DEBIT 0.05 | Reuses the v1 configured mix. |
| `HOME_WINDOW_START_MIN` | 0 | Chosen by the authors; reason not recorded. |
| `HOME_WINDOW_START_MAX` | 23 | Chosen by the authors; reason not recorded. |
| `HOME_WINDOW_LENGTH_MIN` | 6 | Chosen by the authors; reason not recorded. |
| `HOME_WINDOW_LENGTH_MAX` | 12 | Chosen by the authors; reason not recorded. |
| `ACTIVE_PROB_IN_MIN` | 0.30 | Chosen by the authors; reason not recorded. |
| `ACTIVE_PROB_IN_MAX` | 0.60 | Chosen by the authors; reason not recorded. |
| `ACTIVE_PROB_OUT_MIN` | 0.01 | Chosen by the authors; reason not recorded. |
| `ACTIVE_PROB_OUT_MAX` | 0.04 | Chosen by the authors; reason not recorded. |
| `BATCH_EXTRA_POISSON_LAMBDA` | 0.20 | Chosen by the authors; reason not recorded. |
| `MAX_NORMAL_TX_PER_STEP` | 4 | Set above 1 to defeat v1's trivial velocity rule. |
| `MIN_NORMAL_TX_PER_CUSTOMER` | 60 | Chosen by the authors; reason not recorded. |
| `MERCHANT_ZIPF_EXPONENT` | 1.1 | Chosen by the authors; reason not recorded. |
| `CUSTOMER_ZIPF_EXPONENT` | 0.8 | Chosen by the authors; reason not recorded. |
| `MIN_INITIAL_BALANCE` | 8,000,000 | Chosen by the authors; reason not recorded. |
| `MAX_INITIAL_BALANCE` | 9,000,000 | Chosen by the authors; reason not recorded. |
| `RESERVED_BALANCE_RATIO` | 0.40 | Reuses the v1 reserve rule. |
| `ATO_VELOCITY_ACCOUNTS` | 35 | Chosen by the authors; reason not recorded. |
| `ATO_AMOUNT_ACCOUNTS` | 30 | Chosen by the authors; reason not recorded. |
| `ATO_UNFAMILIAR_ACCOUNTS` | 35 | Chosen by the authors; reason not recorded. |
| `ATO_TYPE_ACCOUNTS` | 25 | Chosen by the authors; reason not recorded. |
| `ATO_OFF_HOURS_ACCOUNTS` | 25 | Chosen by the authors; reason not recorded. |
| `ATO_LOW_SLOW_ACCOUNTS` | 20 | Chosen by the authors; reason not recorded. |
| `ATO_MIXED_ACCOUNTS` | 30 | Chosen by the authors; reason not recorded. |
| `VELOCITY_TX_MIN` | 4 | Set to overlap the normal per-step maximum of 4. |
| `VELOCITY_TX_MAX` | 16 | Chosen by the authors; reason not recorded. |
| `VELOCITY_DURATION_MIN` | 1 | Chosen by the authors; reason not recorded. |
| `VELOCITY_DURATION_MAX` | 3 | Chosen by the authors; reason not recorded. |
| `AMOUNT_TX_MIN` | 3 | Chosen by the authors; reason not recorded. |
| `AMOUNT_TX_MAX` | 10 | Chosen by the authors; reason not recorded. |
| `AMOUNT_RATIO_LOG_MEDIAN` | 2.2 | Reduce amount-feature separability so ATO amounts overlap the normal upper tail, as the spec requires. |
| `AMOUNT_RATIO_LOG_SIGMA` | 0.45 | Chosen by the authors; reason not recorded. |
| `AMOUNT_RATIO_MIN` | 1.8 | Set to overlap the normal upper tail. |
| `AMOUNT_RATIO_MAX` | 12.0 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_TX_MIN` | 4 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_TX_MAX` | 12 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_MULE_SHARE` | 0.75 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_DURATION_MIN` | 1 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_DURATION_MAX` | 5 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_AMOUNT_RATIO_MIN` | 0.8 | Chosen by the authors; reason not recorded. |
| `UNFAMILIAR_AMOUNT_RATIO_MAX` | 2.0 | Chosen by the authors; reason not recorded. |
| `TYPE_TX_MIN` | 3 | Chosen by the authors; reason not recorded. |
| `TYPE_TX_MAX` | 8 | Chosen by the authors; reason not recorded. |
| `TYPE_NON_PRIMARY_SHARE` | 0.80 | Chosen by the authors; reason not recorded. |
| `TYPE_AMOUNT_RATIO_MIN` | 0.8 | Chosen by the authors; reason not recorded. |
| `TYPE_AMOUNT_RATIO_MAX` | 2.0 | Chosen by the authors; reason not recorded. |
| `OFF_HOURS_TX_MIN` | 3 | Chosen by the authors; reason not recorded. |
| `OFF_HOURS_TX_MAX` | 8 | Chosen by the authors; reason not recorded. |
| `OFF_HOURS_OUTSIDE_SHARE` | 0.80 | Chosen by the authors; reason not recorded. |
| `OFF_HOURS_AMOUNT_RATIO_MIN` | 0.8 | Chosen by the authors; reason not recorded. |
| `OFF_HOURS_AMOUNT_RATIO_MAX` | 2.0 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_TX_MIN` | 4 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_TX_MAX` | 10 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_DURATION_MIN` | 10 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_DURATION_MAX` | 30 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_AMOUNT_RATIO_MIN` | 0.6 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_AMOUNT_RATIO_MAX` | 1.8 | Chosen by the authors; reason not recorded. |
| `LOW_SLOW_FAVOURITE_SHARE` | 0.60 | Chosen by the authors; reason not recorded. |
| `MIXED_TX_MIN` | 6 | Chosen by the authors; reason not recorded. |
| `MIXED_TX_MAX` | 14 | Chosen by the authors; reason not recorded. |
| `MIXED_DURATION_MIN` | 1 | Chosen by the authors; reason not recorded. |
| `MIXED_DURATION_MAX` | 5 | Chosen by the authors; reason not recorded. |
| `MIXED_SIGNAL_PAIRS` | velocity+amount; velocity+unfamiliar; amount+unfamiliar; unfamiliar+off-hours; unfamiliar+type; type+off-hours | Derived from the six single-signal types. |
| `MIXED_SIGNAL_PAIR_COUNT` | 6 | Derived from the six single-signal types. |
| `LEGIT_VELOCITY_ACCOUNTS` | 120 | Chosen by the authors; reason not recorded. |
| `LEGIT_VELOCITY_TX_MIN` | 4 | Chosen by the authors; reason not recorded. |
| `LEGIT_VELOCITY_TX_MAX` | 8 | Chosen by the authors; reason not recorded. |
| `LEGIT_VELOCITY_DURATION_MIN` | 1 | Chosen by the authors; reason not recorded. |
| `LEGIT_VELOCITY_DURATION_MAX` | 2 | Chosen by the authors; reason not recorded. |
| `LEGIT_LARGE_ACCOUNTS` | 120 | Chosen by the authors; reason not recorded. |
| `LEGIT_LARGE_RATIO_LOG_MEDIAN` | 4.0 | Chosen by the authors; reason not recorded. |
| `LEGIT_LARGE_RATIO_LOG_SIGMA` | 0.5 | Chosen by the authors; reason not recorded. |
| `LEGIT_LARGE_RATIO_MIN` | 2.0 | Set to overlap normal and ATO amount tails. |
| `LEGIT_LARGE_RATIO_MAX` | 10.0 | Chosen by the authors; reason not recorded. |
| `LEGIT_NEW_ACCOUNTS` | 120 | Chosen by the authors; reason not recorded. |
| `LEGIT_NEW_TX_MIN` | 3 | Chosen by the authors; reason not recorded. |
| `LEGIT_NEW_TX_MAX` | 6 | Chosen by the authors; reason not recorded. |
| `LEGIT_NEW_MULE_SHARE` | 0.10 | Chosen by the authors; reason not recorded. |
| `LEGIT_TYPE_ACCOUNTS` | 80 | Chosen by the authors; reason not recorded. |
| `LEGIT_TYPE_TX_MIN` | 2 | Chosen by the authors; reason not recorded. |
| `LEGIT_TYPE_TX_MAX` | 4 | Chosen by the authors; reason not recorded. |
| `LEGIT_OFF_HOURS_ACCOUNTS` | 60 | Chosen by the authors; reason not recorded. |
| `LEGIT_OFF_HOURS_TX_MIN` | 3 | Chosen by the authors; reason not recorded. |
| `LEGIT_OFF_HOURS_TX_MAX` | 5 | Chosen by the authors; reason not recorded. |
| `WARM_UP_STEPS` | 240 | Chosen by the authors; reason not recorded. |
| `A1_POST_WARMUP_LOW` | 0.10 | Set by the brief's 10-25% band. |
| `A1_POST_WARMUP_HIGH` | 0.25 | Set by the brief's 10-25% band. |
| `ACCEPTANCE_SEEDS` | 2026, 2027, 2028 | Set by the brief for A13. |
| `A8_ROC_AUC_MAX` | 0.90 | Original A8 ceiling retained as an informational column. |
| `A8_ROC_AUC_AMENDED_MAX` | 0.95 | Amended A8 ceiling set by the Round V2-3c brief. |
| `A8_PR_AUC_MAX` | 0.50 | Amended A8 PR-AUC ceiling set by the Round V2-3c brief. |
| `A8_ROC_AUC_MIN_SIGNAL` | 0.60 | Original A8b single-feature floor retained as an informational column. |
| `A8B_MIN_BEST_SINGLE_ROC_AUC` | 0.55 | Amended A8b single-feature floor set by the Round V2-3e brief. |
| `A8B_MIN_LOGISTIC_ROC_AUC` | 0.65 | Amended A8b logistic floor set by the Round V2-3e brief. |
| `A8B_BOOTSTRAP_RESAMPLES` | 200 | Informational A8b standard-error resample count set by the Round V2-3e brief. |
| `A8B_BOOTSTRAP_SEED` | 2026 | Informational A8b standard-error seed set by the Round V2-3e brief. |
| `A13_RUNTIME_LIMIT_SECONDS` | 1,800 | Set by the Round V2-3c brief for the three-seed A13 run. |
| `A14_OUTSIDE_SHARE_TOLERANCE` | 0.03 | Set by the Round V2-3d brief. |
| `A14_SENDER_STEP_SHARE_TOLERANCE` | 0.03 | Set by the Round V2-3d brief. |
| `A14_ACTIVITY_RATE_TOLERANCE` | 0.20 | Set by the Round V2-3d brief. |
| `LOGISTIC_L2_PENALTY` | 1.0 | Chosen by the authors; reason not recorded. |
| `LOGISTIC_LEARNING_RATE` | 0.1 | Chosen by the authors; reason not recorded. |
| `LOGISTIC_ITERATIONS` | 1,000 | Chosen by the authors; reason not recorded. |
| `BALANCE_TOLERANCE` | 0.02 | Reuses the v1 tolerance. |

## Implementation decisions

These entries record choices made where the specification is silent. They are not design rationales.

| Area | Decision |
|---|---|
| Amount-deviation shape | Duration equals transaction count, so there is one transaction per consecutive step. |
| Amount-deviation median | `AMOUNT_RATIO_LOG_MEDIAN` is `2.2`, chosen from validation-only AUC for `2.5` and `2.2`; reason: reduce amount-feature separability so ATO amounts overlap the normal upper tail, as the spec requires. |
| Type-deviation shape | Duration equals transaction count, so there is one transaction per consecutive step. |
| Velocity shape | Duration is `min(drawn duration, transaction count)`; every step in that duration receives at least one row, and extra rows are assigned uniformly. |
| Unfamiliar shape | Duration is `min(drawn duration, transaction count)`; every step in that duration receives at least one row, and extra rows are assigned uniformly. |
| Mixed shape | Duration is `min(drawn duration, transaction count)`; every step in that duration receives at least one row, and extra rows are assigned uniformly. |
| Low-and-slow steps | The onset is forced into the home window, remaining rows sample optional in-window steps with replacement, and rows are sorted chronologically. A step may repeat. |
| Low-and-slow onset | An onset is eligible only when its duration contains at least two in-window steps. |
| Low-and-slow duration | Duration is `max(drawn duration, transaction count)`. |
| Off-hours shape | Duration equals transaction count; rows are spread over a 24-step search span rather than a consecutive block. |
| Off-hours mix | Outside count is `round(count * 0.80)` clamped to `[1, count - 1]`; remaining rows are inside. |
| Off-hours onset | The onset is forced outside the home window and is counted as one outside row. |
| Off-hours step sampling | Remaining outside and inside steps are sampled without replacement and sorted chronologically. |
| Mixed off-hours pair | When the pair contains `off_hours`, the onset is an outside block covering the full mixed duration. |
| Mixed amount | Every `ato_mixed` row uses the amount-deviation lognormal ratio distribution, even when the pair does not contain `amount`. |
| Mixed type | Every row in a mixed pair containing `type` uses a non-primary type; other mixed rows use the normal type draw. |
| Mixed pair assignment | Pairs are assigned by `cohort_index % 6` using the sorted cohort index separately in validation and test. |
| Type/off-hours amount | Type-deviation and off-hours rows use `UNFAMILIAR_AMOUNT_RATIO_MIN/MAX`; `TYPE_AMOUNT_RATIO_*` and `OFF_HOURS_AMOUNT_RATIO_*` are not read by step02. |
| Account assignment | The customer pool is shuffled once; compromised accounts take the first slice, lookalike accounts the next slice, and each scenario takes a contiguous slice. |
| Cohort split | Each scenario slice is sorted by account ID, then split 40% validation and 60% test; lookalike uses its configured validation share. |
| Recipient state | ATO, lookalike, and background generation use independent copies of the post-history recipient state. |
| Background rate | A customer's per-step background activity uses profile `active_prob_in` inside the true home window and `active_prob_out` outside it, matching step01. |
| Background cadence | An active background step generates `1 + Poisson(BATCH_EXTRA_POISSON_LAMBDA)` rows capped at `MAX_NORMAL_TX_PER_STEP`, matching step01. |
| Background truncation | Background stops at a compromised sender's first ATO step. |
| Background solvency | A background row is skipped when its amount exceeds the sender's current balance; ATO and lookalike rows raise instead. |
| Same-step order | Post-history events are shuffled within each step before `event_sequence` is assigned. |
| Summary content | The summary reports dataset facts and excludes runtime. |
| A8 prior share | `rare_type_flag` and `off_hours_flag` use a prior-share threshold of `0.10`. |
| A8 no-history fallback | No prior sender history makes both flags `1`; no prior amount makes `amount_to_prior_median` `1.0`. |
| A8 trailing window | `recipient_trailing_24h_in_degree` counts prior recipient rows with `step >= current_step - 24`, including earlier same-step rows. |
| A8 direction | The direction with the better validation ROC-AUC is selected; ties use `>=`. |
| A8 PR-AUC | PR-AUC is step-wise average precision over distinct score groups. |
| A8 logistic | Validation mean and standard deviation standardise both windows; L2 does not penalise the intercept. |

## Amendment log

### Background activity model and A14

- Bug: background generation used `observed history transaction count / 720` and generated at most one row per active step, ignoring the profile activity probabilities and step01's extra-transaction draw.
- Fix: step02 imports step01's Poisson and home-window helpers, reads `active_prob_in` and `active_prob_out`, generates `1 + Poisson` rows per active step capped at `MAX_NORMAL_TX_PER_STEP`, and still stops at the first ATO step.
- New check: A14 compares normal post-history against normal history for outside-window share (within 3 percentage points), sender-step burst share (within 3 percentage points), and transactions per customer per 100 steps (within 20%).
- Oracle result after the fix: official validation true-window ROC-AUC `0.8364`; test `0.8507`.
- Timing: Round V2-3d.

### A8b learnability rule

- Old rule: every scenario has a best single-feature test ROC-AUC above 0.60.
- New rule: for every scenario, best single-feature test ROC-AUC above 0.55 AND logistic (all 7 features) test ROC-AUC above 0.65.
- Why: The 0.60 single-feature bar is within sampling noise for scenarios with about 80 test positives (AUC standard error about 0.03); the combined-model AUC is a better learnability test. Revised after seeing results (seed 2028 gave 0.5939).
- After the amendment, seed 2028 still fails the new logistic floor on ato_low_and_slow (0.6341 vs 0.65). We decided not to amend again and not to alter the generator. Reported as a known limitation.
- Reporting: the old 0.60 check remains visible as an informational column.
- Bootstrap: the best single-feature test ROC-AUC standard error uses 200 seeded resamples and is informational only.

### A8a single-rule ceiling

- Original rule: test ROC-AUC < 0.90 for every scenario-feature pair.
- Revised rule: test ROC-AUC < 0.95 and test PR-AUC < 0.50 for every scenario-feature pair.
- Why: binary-flag AUC is bounded near 1 minus half the normal rate, so a binary feature can exceed 0.90 even when the generator is correct; PR-AUC measures precision at the actual imbalance.
- Timing: revised after seeing Round V2-3b results.
- Reporting: the original ROC-AUC < 0.90 threshold remains visible as an informational table column.

### Cohort split

- Cohort split changed from sorted account ID to seeded random permutation. Found by the independent verification script (V8: nameOrig_numeric AUC 0.6795). Not a threshold change.
- The seeded permutation applies to both compromised and lookalike cohorts and leaves the 40/60 validation/test share unchanged.
- Timing: Round V2-F.

### Mule account IDs

- Account IDs: mule IDs are now a seeded random subset of the ID space. Found by independent verification V8b (mule-ID AUC 1.0). Not a threshold change.
- The final seeded relabel mapping is applied at write time, so internal generation and RNG streams otherwise use canonical customer and mule IDs.
- Timing: Round V2-H.

## 8. Acceptance tests

The diagnostics must pass every check.

| ID | Check | Threshold |
|---|---|---|
| A1 | Normal new-recipient rate | Report two values. Raw novelty: share of normal-history rows whose recipient has not appeared earlier for that sender, including first payments to favourites. Post-warm-up novelty: the same share using only steps above 240. The acceptance band applies to post-warm-up novelty: 0.10-0.25 inclusive. Raw novelty is reported for context and has no acceptance band. |
| A2 | Normal per-step activity | Max normal transactions per sender per step is at least 2; at least 100 sender-steps have 2 or more normal transactions. |
| A3 | Per-customer amount profiles | Ratio of the 90th to 10th percentile of per-customer median amounts is at least 3.0. |
| A4 | Merchant hubs | Merchant recipient in-degree Gini is at least 0.50. |
| A5 | ATO amount not constant | At least 20 distinct ATO amount ratios; coefficient of variation at least 0.15; interquartile range at least 0.5. |
| A6 | Lookalike volume | At least 800 lookalike rows in total and at least 100 rows for each of the five lookalike scenarios. |
| A7 | Mule graph signal | The mule pool receives from at least 40 distinct compromised senders; at least 5% of mule-pool rows come from non-ATO senders. |
| A8 | Single-rule failure | For every ATO scenario and every feature in the test list, choose a threshold on validation, score on test, and report ROC-AUC and PR-AUC. AUC below means ROC-AUC. Pass requires: (a) test ROC-AUC < 0.95 and test PR-AUC < 0.50 for every scenario-feature pair; (b) every scenario has best single-feature test ROC-AUC > 0.55 and logistic (all 7 features) test ROC-AUC > 0.65; (c) a logistic regression on all test-list features beats the best single feature on `ato_mixed` and `ato_low_and_slow` by ROC-AUC. The original ROC-AUC < 0.90 rule and the old 0.60 single-feature check remain visible as informational columns. |
| A9 | Balance integrity | Continuity violations = 0; arithmetic violations = 0; negative balances = 0; self-transfers = 0. |
| A10 | Time boundaries | No ATO row before step 721; all rows inside 1-1,560; every ATO scenario has at least 20 positive rows in validation and 20 in test. |
| A11 | Mixed scenario audit | Every `ato_mixed` row has at least 2 signals; at least 3 distinct signal pairs appear. |
| A12 | Reproducibility | Raw and LF-normalized SHA-256 are identical across `PYTHONHASHSEED=0,1,2`. |
| A13 | Seed stability | A1-A11 and A14 also pass for seeds 2026, 2027, and 2028. The seed is a command-line option. |
| A14 | Background consistency | Normal post-history must match normal history on: (a) outside-true-window share within 3 percentage points; (b) sender-step share with 2 or more transactions within 3 percentage points; (c) transactions per customer per 100 steps within 20%. |

Single-rule test procedure:

1. Features: `amount_to_prior_median`, `sender_tx_count_this_step`, `new_recipient_flag`, `rare_type_flag`, `off_hours_flag`, `recipient_trailing_24h_in_degree`, `recipient_total_in_degree`.
2. Features use only prior data; audit columns are excluded.
3. Positives: rows of one ATO scenario. Negatives: all `isATO=0` rows in the same window.
4. Choose a threshold on validation, score the same threshold on test, and report ROC-AUC and PR-AUC. The amended A8(a) uses both test ROC-AUC and test PR-AUC.
5. Try both `>=` and `<=` directions and report the best ROC-AUC for each scenario-feature pair.
6. Logistic fit for A8(c): standardize features with validation mean and standard deviation, add an intercept, fit with L2 penalty 1.0, learning rate 0.1, and 1,000 iterations. Score test ROC-AUC and compare with the best single-feature test ROC-AUC.
7. `scikit-learn` is not in `requirements.txt`. Implement ROC-AUC, PR-AUC, and the logistic fit with numpy and pandas only.

## 9. Reproducibility

- Default seed: `2026`.
- Acceptance seeds for A13: `2026`, `2027`, `2028`.
- Use one seeded `random.Random` stream per generator, as v1 does.
- Sort sets before iteration or sampling; never depend on set or hash order.
- Regenerate into three directories with `PYTHONHASHSEED=0`, `1`, and `2`.
- Compare raw and LF-normalized SHA-256 for both CSV files and the summary file.
- `step01` accepts `--output-dir` and `--seed`.
- `step02` accepts `--normal-input`, `--output-dir`, and `--seed`.
- Validators and diagnostics accept `--input` and `--output-dir` where they read or write files.
- Record hashes in `docs/synthetic-ato-baseline.md` using the same table format as `docs/data-baseline.md`. The retired v1 baseline is kept in `docs/synthetic-v1-baseline.md`.

Regeneration commands:

```powershell
python -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026
python -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026
python -m src.data.synthetic_ato.validate_normal_histories
python -m src.data.synthetic_ato.validate_ato_dataset
python -m src.data.synthetic_ato.diagnose_ato_dataset --save
```

## 10. Risks and decisions

Decisions:

- Mules are dedicated accounts with customer-style IDs. They are not reused ordinary customers and their IDs do not reveal their role.
- Validation and test use the same scenario mix.
- Single-rule tuning is done on validation, then scored on test.

Risks:

- Runtime may exceed the estimate at about 650,000 rows because balance processing is row by row.
- A8 may fail for velocity or amount deviation until the overlap ranges are tuned against real diagnostics.
- The mule pool may be too easy for a graph rule if `NORMAL_MULE_TRAFFIC_SHARE` is too small.
- The mule pool may be too weak if normal mule traffic is too large.
- Per-customer medians may be unstable for low-activity customers; `MIN_NORMAL_TX_PER_CUSTOMER` is the guard.
- Larger initial balances solve solvency but may look unrealistic. Alternative: lower the amount cap for long histories.
- Lookalike volume is still small relative to normal history; it is mainly a test-window negative set.
- Windows vs Linux CSV line endings may differ; the reproducibility check uses LF-normalized hashes for cross-platform comparison.
