# IEEE-CIS feature tables (Round I2)

Source: `data/external/ieee_cis/train_transaction.csv`
Spec: `docs/ieee-cis-validation-spec.md` sections 1-15 and Amendment 4
Rows: 590,540

The build never reads `isFraud`. Outputs carry only the join keys `TransactionID`
and `event_sequence`; the raw order key `TransactionDT` and the entity key columns
are excluded from every manifest.

Labels are joined only by the modelling loader in
`src/models/ieee_cis/step01_load_tables.py`. That loader reads the raw label
columns in bounded chunks, retains only the requested windows, and refuses the
test window unless the explicit final-stage guard is opened. The feature tables
themselves never carry a label or a test score.

## Event order and windows

Rows are sorted by `(TransactionDT, TransactionID)` with a stable merge sort.
`event_sequence` is the 0-based rank, `step = TransactionDT // 3600`, and the
frozen windows are:

| Window | Rows |
|---|---|
| train | 438,125 |
| validation | 75,560 |
| test | 76,855 |

## Outputs

| Run | Entity key | Tables |
|---|---|---|
| primary | `card1|card2|card3|card4|card5|card6` | `m1_transaction`, `m2_velocity`, `m3_behaviour`, `m4_graph`, `manifest` |
| sensitivity_c | `card1` | `m1_transaction`, `m2_velocity`, `m3_behaviour`, `m4_graph`, `manifest` |
| vendor | none (row level) | `vendor`, `manifest` |

Feature counts: primary 66 (M1 27, M2 22, M3 8, M4 9); vendor 377
(C1-C14, D1-D15, M1-M9, V1-V339).

## Feature definitions

- M1: `amount`, `log_amount`, one-hot `ProductCD`, `addr2`, `P_emaildomain`,
  `R_emaildomain`, and raw `dist1`, `dist2`. One-hot vocabularies are learned on
  the train window only; categories below 1% of train rows map to `other`, and
  missing values map to `missing`. An unseen `ProductCD` produces an all-zero
  one-hot row.
- M2: prior-entity count, amount sum, mean, maximum, and distinct products over
  windows 1, 6, 24, and 168 steps, plus `entity_steps_since_last_tx` and
  `has_history`. Counts and sums are always defined; empty-window mean and
  maximum are NaN; `has_history=1` at five or more prior transactions.
- M3: `amount_to_prior_median`, `amount_to_prior_mean`, `amount_zscore`
  (sample standard deviation, ddof=1), the new product/address/email flags, and
  `prior_product_share`. All history features are NaN below five prior
  transactions; ratios are NaN on a zero denominator.
- M4: source out-degree and recipient in-degree over 24, 168, and all steps,
  `new_edge_flag`, `prior_edge_count`, and `recipient_novelty_ratio`. The edge is
  `(primary key, R_emaildomain)`. A missing recipient or an incomplete key
  produces all-NaN M4 features and creates no edge.
- Vendor: C1-C14, D1-D15, M1-M9 (T=1, F=0, all other values NaN), V1-V339 as
  given. The vendor table is never merged into the primary tables.

An incomplete entity key is any key with at least one missing card component,
including pandas `NaN`, not only `None`.

## Leakage and usage checks

| Check | Result |
|---|---|
| Incomplete-key share (primary, overall) | 0.018698 |
| Incomplete-key share (sensitivity_c, overall) | 0.000000 |
| M4 usable-edge share (primary, overall) | 0.229575 |
| M4 available at the 0.20 threshold | yes |
| Independent recompute, 50k rows, primary | 0 mismatches |
| Independent recompute, 50k rows, sensitivity_c | 0 mismatches |
| Feature-name audit (primary, sensitivity, vendor) | no forbidden or target-like names |
| Shared-neighbour count | unavailable in Round I2 |

Per-window primary rates:

| Window | Incomplete key | Cold start (`has_history=0`) | M4 usable edge |
|---|---|---|---|
| train | 0.019335 | 0.113815 | 0.242006 |
| validation | 0.011938 | 0.044958 | 0.173319 |
| test | 0.021716 | 0.052866 | 0.214013 |

## Single-feature train AUC

No primary feature crosses the 0.90 high flag or the 0.10 low flag. The strongest
primary features are `ProductCD__C` 0.637893, `addr2__missing` 0.632558,
`R_emaildomain__gmail_com` 0.617771, `amount_zscore` 0.551649, and
`ProductCD__W` 0.343845.

Top ten features by distance from 0.5 (all vendor):

| Run | Feature | AUC | Flagged |
|---|---|---|---|
| vendor | D5 | 0.252670 | no |
| vendor | V258 | 0.745415 | no |
| vendor | V218 | 0.741327 | no |
| vendor | V219 | 0.737202 | no |
| vendor | V264 | 0.734852 | no |
| vendor | V265 | 0.730260 | no |
| vendor | V257 | 0.727185 | no |
| vendor | V217 | 0.718154 | no |
| vendor | V232 | 0.714267 | no |
| vendor | V274 | 0.712152 | no |

## Frozen feature-table hashes (SHA-256)

Primary:

| File | SHA-256 |
|---|---|
| `primary/m1_transaction.csv` | `afde1b2b6cb9802f2b13e2a23accc20c2387ed4c7840cb118125c8af4b46f7da` |
| `primary/m2_velocity.csv` | `7e9435a20d6aacaf8a345cca15c5408c62f937f3b8188e52622c49a407b98d32` |
| `primary/m3_behaviour.csv` | `ffd8c022a1ddb4898da6262db024ee5b3f55b738f167eb0dac003d9c69f41c6b` |
| `primary/m4_graph.csv` | `9cf9c5551dbdaa0d71e517e9c6256cce2c758f95617229cea8e70cad0c6c357e` |
| `primary/manifest.csv` | `cda2ce686bb1f102a7e337beba533a00eaec7141c03640b40e47c91adf18081b` |

Sensitivity C:

| File | SHA-256 |
|---|---|
| `sensitivity_c/m1_transaction.csv` | `afde1b2b6cb9802f2b13e2a23accc20c2387ed4c7840cb118125c8af4b46f7da` |
| `sensitivity_c/m2_velocity.csv` | `45897e436828ed7aef194ff25fbef2ecb2415c18af746191c1666badc1fb2e7f` |
| `sensitivity_c/m3_behaviour.csv` | `c6479428cc9d7782368a6a9946aeb63f12a009ce8fb7f9da03741946d5bf6472` |
| `sensitivity_c/m4_graph.csv` | `b1be1b35f33297a4ab6ce94c0826c8c458e2789bd00b64abcb38ef1009404d2c` |
| `sensitivity_c/manifest.csv` | `cda2ce686bb1f102a7e337beba533a00eaec7141c03640b40e47c91adf18081b` |

Vendor:

| File | SHA-256 |
|---|---|
| `vendor/vendor.csv` | `a54f94ee4f5c60ec234bb51bf261a3c3383ce05872c21ef62c712405ba7bd01d` |
| `vendor/manifest.csv` | `31dd939b528b8a8a2cd888dd3c9ed843d816c6a4f3ce6c81451216800aeac4c6` |

The primary and sensitivity M1 tables are identical because M1 does not depend on
the entity key.

## Existing frozen tables unchanged

| File | SHA-256 |
|---|---|
| `model_a/m1_transaction.csv` | `5c584e0e7f7c181c1f9b1381e4a3161fc5b48b666993090cc8ae6702c4c3af03` |
| `model_a/m2_velocity.csv` | `ce7400416a946610f042ad755fa604ec9ebc9ea84c891b2a123c17679034240a` |
| `model_a/m3_behaviour.csv` | `a8228929cced2f0e9b592bde555d5fc2189530beb2347597b6cc6f8597399e64` |
| `model_a/m4_graph.csv` | `8bf37db3e856b7b10353f725ff5e1624d03cfdc9c8993c6a74f8b1ea67560b11` |
| `model_a/manifest.csv` | `fc7e9fbd319a4c1a9866a39a685fa9f1f50e1c243db7d9022f95c212685a1331` |
| `model_b/m1_transaction.csv` | `d3538bc91265165e7583da2806402cdc111552eb88193a19aae2e68b1a7ca143` |
| `model_b/m2_velocity.csv` | `a64d53cab719278a2ce78743ee713a2ccc0a417d8bab21ab376c818cbb297c8f` |
| `model_b/m3_behaviour.csv` | `905b989c6c44e44245d9e1e2857608199687c80f5ac643c526ee42243626eeff` |
| `model_b/m4_graph.csv` | `354dbe2fe967726037a44587b0be99f5ca2305148d5ee2e5affe55356ee2a804` |
| `model_b/manifest.csv` | `fc7e9fbd319a4c1a9866a39a685fa9f1f50e1c243db7d9022f95c212685a1331` |

## Assumptions

- Vendor M values other than `T` and `F` (including `M0`, `M1`, `M2`) map to NaN.
- Category names are sanitised to `[0-9A-Za-z_]` before one-hot naming.
- Address and email frequency shares use all train-window rows as the denominator.
- An unseen `ProductCD` value produces an all-zero one-hot row.
- The shared-neighbour count is not built in Round I2.

## Commands

```powershell
.venv\Scripts\python.exe -m src.feature_engineering.ieee_cis.build_feature_tables `
  --input data/external/ieee_cis/train_transaction.csv `
  --output-root data/features/ieee_cis --chunk-rows 50000

.venv\Scripts\python.exe -m src.feature_engineering.ieee_cis.verify `
  --input data/external/ieee_cis/train_transaction.csv `
  --output-root data/features/ieee_cis --sample-size 50000 --seed 0

.venv\Scripts\python.exe -m unittest tests.test_ieee_cis_features tests.test_ieee_cis_verify -v
```
