# Trust Audit Null-Scorer Results (A7b)

- Date: 2026-12-20
- Branch: `trust-audits`
- Run git HEAD: `6ed6f6ee40e0571d2d5f5e37007967e507e121ad`
- Raw evidence: `docs/trust-audit-null-raw.json`
- Raw SHA-256: `2A0D702676035862B565FC06A9580D854A760ED7A1F92110F5821208FCD75D2D`
- Input: same Model B OOF input as Audit 1a through the same provider loader and frozen feature order (35 features)
- Scored rows: `110016`; positives: `458`; scored rate: `0.004163030831879`; rate * 1.5 limit: `0.006244546247818499`
- Draws: 200 seeds 2026-2225 (`2026, 2225` inclusive)

## 1. Pre-registered rule and outcome

The pre-registered rule is fixed before this run:

- `M <= q95` -> `null reproduces; test miscalibrated, leakage not supported`
- `M > q95` -> `above null; investigate features`

Here `M = 0.008149906780039682` is the recorded v2 shuffled-label Model B logistic median PR-AUC.

- Observed 200-draw PR-AUC `q95`: `0.08351192228463565`
- `M <= q95`: `0.008149906780039682 <= 0.08351192228463565` -> `null reproduces; test miscalibrated, leakage not supported`
- `M` percentile rank in the 200 null PR-AUC draws: `0.535`
- Percentile ranks use the inclusive empirical CDF fraction of null draws less than or equal to the reference value.

## 2. 200-draw null distribution

| Statistic | PR-AUC |
|---|---|
| q05 | `0.002632785869252563` |
| q50 | `0.007381151144609645` |
| q75 | `0.021984425844819005` |
| q95 | `0.08351192228463565` |
| mean | `0.02032348088050041` |

`M = 0.008149906780039682` has percentile rank `0.535` in these 200 PR-AUC draws.

| Descriptive ROC-AUC statistic | Value |
|---|---|
| q05 | `0.2840399755157504` |
| q50 | `0.4855404897694914` |
| q95 | `0.6995705889588422` |
| v2 seed-2026 logistic ROC-AUC reference | `0.6146656501698647` |
| reference percentile rank | `0.825` |

## 3. v2 results quoted beside

v2 Model B logistic (seeds 2026-2035): median PR-AUC `0.008149906780039682`, above limit `6/10` (fraction `0.6`), limit `0.006244546247818499`, seed-2026 PR-AUC `0.012073010704094625`, seed-2026 ROC-AUC `0.6146656501698647`, seed-2026 status `FAIL`, rule outcome `persistent, investigate features`.

v2 Model B xgboost (seeds 2026-2035): median PR-AUC `0.0030176773753195557`, above limit `0/10` (fraction `0.0`), rule outcome `variance, leakage not supported`.

| v2 logistic seed | v2 PR-AUC | Null PR-AUC percentile rank |
|---|---|---|
| 2026 | `0.012073010704094625` | `0.645` |
| 2027 | `0.004135647151026816` | `0.25` |
| 2028 | `0.00994723838327449` | `0.58` |
| 2029 | `0.004377315510309007` | `0.3` |
| 2030 | `0.006352575176804875` | `0.43` |
| 2031 | `0.010473536107126773` | `0.6` |
| 2032 | `0.00556442902357863` | `0.39` |
| 2033 | `0.0038425827850403155` | `0.215` |
| 2034 | `0.013578234654624582` | `0.665` |
| 2035 | `0.018982284603889087` | `0.7` |

## 4. Commit note

The A7a test commit `7c60657` was amended from an earlier commit hash before A7b work. No A7b commit was amended.

## 5. Hash guard

- Hash guard status: `PASS`
- Files hashed before and after: `37`; before/after maps equal: `True`
- Model B logistic SHA-256 before: `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2`
- Model B logistic SHA-256 after: `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2`
- Model B xgboost SHA-256 before: `023ec2fe7b8f2934bf441b317388132d419adcf595579f3a50216a929f0c6422`
- Model B xgboost SHA-256 after: `023ec2fe7b8f2934bf441b317388132d419adcf595579f3a50216a929f0c6422`

## 6. Limits

- The random-direction null is not identical to shuffled-label training: it standardizes features with train-fold mean/std and scores a random N(0,1) feature direction with intercept zero, without fitting a model or using training labels; shuffled-label training refits the estimator on permuted labels.
- This null distribution does not prove absence of leakage.
- The descriptive fields do not change the pre-registered rule or any frozen v1/v2 result or status.
