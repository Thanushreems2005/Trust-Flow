# Elliptic Graph-Structure Study Specification (A19)

Purpose: Pre-register the A19 study design, data guards, feature sets,
models, metrics, uncertainty procedure, verdict rule, and limits before any
Elliptic study code is written or run.
Inputs: Read-only `data/external/elliptic/elliptic_txs_features.csv`,
`data/external/elliptic/elliptic_txs_classes.csv`, and
`data/external/elliptic/elliptic_txs_edgelist.csv`, plus frozen Model A
parameters from `models/model_a/dev_selection.json`. Data files are never
committed, copied into the repository, or redistributed.
Outputs: The fixed protocol for `src/elliptic/loader.py`,
`src/elliptic/structural.py`, `src/elliptic/study.py`,
`src/elliptic/step_run_elliptic.py`, `tests/test_elliptic.py`, and the future
aggregate-only `docs/elliptic-raw.json`.
How to run: The future one-shot study command is
`.venv\Scripts\python.exe -m src.elliptic.step_run_elliptic`; it refuses to
overwrite an existing `docs/elliptic-raw.json`. A19a does not run the study.
Used by: The A19 implementation, tests, future run, and reviewers of the
pre-registered Elliptic graph-structure question.

## Data inspection and guards

Only headers, shapes, and aggregate class counts were inspected before this
specification was written:

| File | Shape | Header |
|---|---:|---|
| `elliptic_txs_features.csv` | 203,769 rows x 167 columns | Headerless |
| `elliptic_txs_classes.csv` | 203,769 rows x 2 columns | `txId,class` |
| `elliptic_txs_edgelist.csv` | 234,355 rows x 2 columns | `txId1,txId2` |

Feature columns are fixed by position: column 0 is `txId`, column 1 is the
integer time step, columns 2-94 are the 93 local dataset features, and columns
95-166 are the 72 dataset aggregate features. The observed class codes and
counts are `"1"` (illicit, positive) 4,545 rows, `"2"` (licit, negative)
42,019 rows, and `"unknown"` 157,205 rows. The loader asserts these schema
facts instead of assuming them: exactly 167 feature columns, supported class
codes only, unique node IDs, valid time steps 1-49, edge endpoints present in
the node table, and no self-loop or duplicate directed edge.

Data files under `data/external/elliptic/` are read-only and are never written,
staged, committed, or moved. No test-window row information is saved to any
output.

## Time windows and test isolation

Windows are fixed by time step:

| Split | Inclusive time steps |
|---|---|
| Train | 1-29 |
| Validation | 30-34 |
| Test | 35-49 |

Only labelled nodes (class `"1"` illicit or `"2"` licit) are trained and
scored. Unknown nodes remain in the graph and contribute only to structural
connectivity; their labels are never used as targets, features, or selection
signals.

The test window steps 35-49 are scored exactly once, at the end, after all
training, preprocessing, validation threshold selection, and model choices
are frozen. Any helper that receives a test step before the final scoring
stage raises `ValueError`. The runner's final test scoring is gated behind an
explicit final-stage flag and a one-shot guard on `docs/elliptic-raw.json`.

## Feature sets

Each feature set uses the same labelled row set and fixed train/validation/test
splits:

- (a) `a_local`: the 93 local dataset features only.
- (b) `b_local_structural`: the 93 local features plus our 6 structural
  features.
- (c) `c_local_aggregate`: the 93 local features plus the dataset's 72
  aggregate features.
- (d) `d_all`: all 93 local features, all 72 dataset aggregate features, and
  our 6 structural features.

Labels and raw node IDs are never model input features. Structural features
are computed within each time step only, using only same-step directed edges
where both endpoints have that same time step; cross-step edges are ignored
for structural features. An edge is a directed pair `txId1 -> txId2`. Exact
duplicate directed edges and self-loops are refused by the loader.

Our six structural features for node `v` in step `t` are:

1. `struct_in_degree`: number of same-step directed edges `u -> v`.
2. `struct_out_degree`: number of same-step directed edges `v -> w`.
3. `struct_undirected_degree`: number of distinct same-step neighbours of
   `v` connected by at least one edge in either direction.
4. `struct_two_hop_count`: number of distinct nodes `w != v` reachable by a
   directed two-edge path `v -> u -> w` in the same step (zero when none).
5. `struct_mean_pred_in_degree`: mean in-degree of the distinct same-step
   predecessors `u` with `u -> v` (zero when `v` has no predecessor).
6. `struct_mean_succ_out_degree`: mean out-degree of the distinct same-step
   successors `w` with `v -> w` (zero when `v` has no successor).

## Models and validation threshold

Two model families are evaluated for every feature set (eight combinations):

- **XGBoost:** the exact frozen Model A parameters are read from
  `models/model_a/dev_selection.json` at `xgboost.params` and used without
  tuning. The frozen parameter dictionary is `colsample_bytree=0.9`,
  `learning_rate=0.05`, `max_depth=5`, `min_child_weight=2`,
  `n_estimators=300`, `reg_lambda=1.0`, and `subsample=0.9`. Runtime settings
  follow the existing repository XGBoost factory: `objective="binary:logistic"`,
  `eval_metric="aucpr"`, `tree_method="hist"`, training-only
  `scale_pos_weight`, and fixed random seed `0` (the repository seed).
- **Logistic regression:** scikit-learn pipeline with median imputation,
  standardisation, and `LogisticRegression(C=0.1, class_weight="balanced",
  solver="lbfgs", max_iter=1000, random_state=0)`. Median imputation and
  standardisation are fitted on the labelled training rows only, then applied
  unchanged to validation and test rows.

Each model is fitted on labelled train steps 1-29 only. The validation window
30-34 selects one decision threshold per model and feature set by maximising
recall among validation thresholds whose precision is at least 0.50. If no
validation threshold reaches precision 0.50, the pre-registered fallback is
the maximum-F1 validation threshold and the rule used is recorded. Test rows
never choose thresholds or model settings.

## Metrics

For each model and feature set on validation and on the final test window, the
runner reports:

- PR-AUC (primary metric),
- ROC-AUC,
- precision at the validation-selected threshold,
- recall at the validation-selected threshold,
- the validation-selected threshold and rule, plus label/row counts needed to
  interpret the metrics.

Precision and recall at the threshold use the inclusive rule
`score >= threshold` for a predicted positive.

## Uncertainty and verdict rule

Uncertainty is a paired bootstrap over whole time steps on the test window
steps 35-49, with 2,000 draws and seed 2026. Each draw samples test time steps
with replacement and keeps every labelled test row belonging to each sampled
step; rows are never sampled independently within a step. A draw lacking
either class for any compared model is skipped and counted. The same step
draws are used for both members of a paired difference.

The two pre-registered paired differences are:

- `(b) - (a)`: local plus our structural features minus local features.
- `(d) - (c)`: all features (local plus dataset aggregate plus our structural
  features) minus local plus dataset aggregate features, so a positive value
  means our structural features add gain over the dataset aggregate set.

The point estimate is the full-test-window PR-AUC difference; the 95%
percentile bootstrap interval is reported with valid/skipped draw counts,
draw count, seed, and whether the interval includes zero.

Verdict rule, fixed before results: graph structure is **SUPPORTED** only when
a paired PR-AUC difference has a positive point gain and its 95% paired
step-bootstrap interval excludes zero and is entirely positive; otherwise it is
**NOT SUPPORTED**. Each model family has its own verdict requiring both paired
contrasts to be SUPPORTED; the headline verdict is SUPPORTED only when both
model families are SUPPORTED. No other comparison is used for the verdict.

## Exploratory windows and output

Exploratory and labelled as exploratory only, the runner separately reports
test steps 35-42 and test steps 43-49 for every model and feature set using the
same validation-selected thresholds. No verdict is attached to either
exploratory subwindow.

The one-shot output is committed as `docs/elliptic-raw.json` and contains
aggregate metrics, bootstrap summaries, verdict fields, dataset/window counts,
and frozen hash guards only. It contains no row-level predictions, no raw
account or node identifiers, and no list longer than 1,000 elements.

Frozen Model A, Model B logistic, and Model B Isolation Forest joblib SHA-256
hashes are checked before and after the run and must remain identical. Nothing
under `models/` or `data/` is written.

## Limits

- Elliptic features are anonymised; feature semantics are not interpreted.
- Nodes are transactions, not accounts; no account-level policy claim follows.
- Structural features use same-step edges only and ignore cross-step edges.
- Test time steps are only 15 and bootstrap resampling over whole steps has
  limited resolution; results are descriptive for this graph and split.
