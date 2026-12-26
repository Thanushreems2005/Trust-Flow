# Elliptic Graph-Structure Study Results

**Purpose:** Record the generated A19b results for A19 Elliptic graph-structure study.
**Inputs:** `docs/elliptic-raw.json` only; every number in this file is rendered from that JSON.
**Outputs:** This generated markdown file, `docs/elliptic.md`.
**How to run:** `.venv\Scripts\python.exe -m src.elliptic.report`
**Used by:** The A19b Elliptic study record, reviewers, and the final A19b report.

## Verdict

**Label:** `NOT SUPPORTED`

**Verdict rule:** SUPPORTED only when both paired contrasts have positive point gain and a positive 95% bootstrap interval for both model families

| Model | (b)-(a) supported | (d)-(c) supported | Model verdict |
|---|---:|---:|---|
| xgboost | `True` | `False` | `NOT SUPPORTED` |
| logistic | `True` | `True` | `SUPPORTED` |

## Data and splits

- Node rows: 203,769
- Edge rows: 234,355
- Feature columns: 167
- Time-step bounds: 1-49

| Class code | Count |
|---|---:|
| `1` | 4,545 |
| `2` | 42,019 |
| `unknown` | 157,205 |

| Split | Steps | Rows | Labelled rows | Illicit |
|---|---|---:|---:|---:|
| train | 1-29 | 120,804 | 26,381 | 2,871 |
| validation | 30-34 | 15,461 | 3,513 | 591 |
| test | 35-49 | 67,504 | 16,670 | 1,083 |

**Test illicit base rate:** 6.50% (1,083 / 16,670 labelled test rows)

## Feature sets

| Key | Description | Width |
|---|---|---:|
| `a` | local only | 93 |
| `b` | local + structural | 99 |
| `c` | local + dataset aggregate | 165 |
| `d` | all features | 171 |

## Validation thresholds

| Model | Set | Threshold | Rule |
|---|---|---:|---|
| xgboost | `a` | 0.016396 | precision>=0.50 (max recall) |
| xgboost | `b` | 0.014584 | precision>=0.50 (max recall) |
| xgboost | `c` | 0.012296 | precision>=0.50 (max recall) |
| xgboost | `d` | 0.011816 | precision>=0.50 (max recall) |
| logistic | `a` | 0.767558 | precision>=0.50 (max recall) |
| logistic | `b` | 0.775569 | precision>=0.50 (max recall) |
| logistic | `c` | 0.942610 | precision>=0.50 (max recall) |
| logistic | `d` | 0.945235 | precision>=0.50 (max recall) |

## Test metrics (steps 35-49)

| Model | Set | PR-AUC | ROC-AUC | Validation threshold | Precision | Recall | TP | FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| xgboost | `a` | 0.768921 | 0.913079 | 0.016396 | 0.149685 | 0.876270 | 949 | 5,391 |
| xgboost | `b` | 0.774961 | 0.918555 | 0.014584 | 0.149420 | 0.891967 | 966 | 5,499 |
| xgboost | `c` | 0.785084 | 0.922946 | 0.012296 | 0.189172 | 0.848569 | 919 | 3,939 |
| xgboost | `d` | 0.783944 | 0.923883 | 0.011816 | 0.191829 | 0.854109 | 925 | 3,897 |
| logistic | `a` | 0.146524 | 0.795310 | 0.767558 | 0.183394 | 0.791320 | 857 | 3,816 |
| logistic | `b` | 0.157504 | 0.806411 | 0.775569 | 0.193119 | 0.777470 | 842 | 3,518 |
| logistic | `c` | 0.218468 | 0.847317 | 0.942610 | 0.175130 | 0.808864 | 876 | 4,126 |
| logistic | `d` | 0.224501 | 0.849207 | 0.945235 | 0.176016 | 0.799631 | 866 | 4,054 |

## Paired whole-step bootstrap

Unit: `whole_time_step`; resamples: 2,000; seed: 2026.

| Model | Contrast | Point | 95% CI low | 95% CI high | Valid | Skipped | Supported |
|---|---|---:|---:|---:|---:|---:|---|
| xgboost | (b)-(a) | 0.006040 | 0.002906 | 0.009378 | 2,000 | 0 | `True` |
| xgboost | (d)-(c) | -0.001140 | -0.002910 | 0.000402 | 2,000 | 0 | `False` |
| logistic | (b)-(a) | 0.010981 | 0.003838 | 0.020718 | 2,000 | 0 | `True` |
| logistic | (d)-(c) | 0.006033 | 0.000930 | 0.010385 | 2,000 | 0 | `True` |

## Exploratory test windows (labelled exploratory)

No verdict is attached to these exploratory subwindows.

| Model | Set | PR-AUC steps 35-42 | PR-AUC steps 43-49 |
|---|---|---:|---:|
| xgboost | `a` | 0.898174 | 0.033900 |
| xgboost | `b` | 0.902368 | 0.034962 |
| xgboost | `c` | 0.913550 | 0.033422 |
| xgboost | `d` | 0.913542 | 0.033239 |
| logistic | `a` | 0.239389 | 0.028764 |
| logistic | `b` | 0.255534 | 0.029912 |
| logistic | `c` | 0.352597 | 0.046590 |
| logistic | `d` | 0.356022 | 0.048983 |

## Limits

- Elliptic features are anonymised; feature semantics are not interpreted.
- Nodes are transactions, not accounts; no account-level policy claim follows.
- Structural features use same-step edges only and ignore cross-step edges.
- The test window has 15 time steps, so whole-step bootstrap resolution is limited.

## Frozen artifact hashes

| Artifact | Before | After |
|---|---|---|
| `models/model_a/final_xgboost.joblib` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` |
| `models/model_b/final_logistic.joblib` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` | `617e70bfefc00608f0ceef8362cbd78b7842ebe22077d65c82ae2623d59175f2` |
| `models/model_b/if_final.joblib` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` | `d5665e697fe31cbc2cb7d33c39697ad532b34bd5d3d1b24e8022c2f93c98762d` |
