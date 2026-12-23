# GraphSAGE Baseline Specification (A12a)

Purpose: Pre-register the GraphSAGE baseline design, guards, evaluation, and
limits before any A12a code or experiment is written or run.
Inputs: PaySim Model A development rows only (train steps 1-500, validation
steps 501-620), frozen Model A feature tables and `dev_selection.json`
hyperparameters, and the frozen Model A joblib hashes for read-only integrity
checks.
Outputs: A fixed protocol for `src/graphsage/graph_build.py`,
`src/graphsage/sage_model.py`, `src/graphsage/step_run_graphsage.py`,
`tests/test_graphsage.py`, and the future aggregate-only
`docs/graphsage-raw.json`.
How to run: The full experiment command after approval is
`.venv\Scripts\python.exe -m src.graphsage.step_run_graphsage`; it refuses to
overwrite an existing `docs/graphsage-raw.json`.
Used by: the A12a tests, the GraphSAGE baseline implementation, and the
A12a report.

## Scope and data guard

- Dataset: PaySim Model A only.
- Allowed transaction types: `TRANSFER` and `CASH_OUT` only.
- Development data only:
  - train steps `1-500`
  - validation steps `501-620`
- Forbidden test steps: `621-743`. They are never read, scored, fitted, or
  exported. Any function receiving a test step asserts and raises `ValueError`.
- No `data/` or `models/` writes. Downstream XGBoost models are fit in memory
  only and are never saved under `models/`.
- Frozen model joblibs are hashed before and after the run and must remain
  unchanged.

## Graph construction and time safety

- Nodes are accounts (`nameOrig`, `nameDest`).
- Directed edges are `TRANSFER` and `CASH_OUT` transactions from sender
  `nameOrig` to recipient `nameDest`, with `step` and `amount`.
- Multiple transactions between the same ordered pair are kept for degree and
  amount-sum features; neighbor aggregation and link-prediction positives use
  unique account pairs.

Time-safe windows are 60 steps wide, anchored at step 1:

| Split | Windows |
|---|---|
| train | `1-60`, `61-120`, `121-180`, `181-240`, `241-300`, `301-360`, `361-420`, `421-480`, `481-500` |
| validation | `501-560`, `561-620` |

- Rows in window `w = [start, end]` may use only edges with `step < start`.
- The validation window `501-560` uses edges with max step `< 501` (up to
  step 500); `561-620` uses edges with max step `< 561` (up to step 560).
- Every window builder explicitly asserts `max(edge_step) < window_start`; an
  empty historical edge set is allowed only for the first train window.
- Training rows also follow the same window rule for downstream embedding
  generation. The first train window starts at step 1 and therefore has no
  prior historical edges; its node graph features and embeddings are cold-start
  values derived without any future edges.

## Node input features (graph only)

The GraphSAGE encoder input features are computed from historical graph edges
only. There are five numeric node features, with no labels, no balances, and no
raw account ID columns:

1. `in_degree`: number of historical incoming edges.
2. `out_degree`: number of historical outgoing edges.
3. `log_sum_amount_in`: `log1p(sum of historical incoming amounts)`.
4. `log_sum_amount_out`: `log1p(sum of historical outgoing amounts)`.
5. `distinct_counterparties`: number of distinct accounts connected to the node
   by at least one historical edge in either direction.

No other columns are passed into the GraphSAGE encoder. `label`, `isFraud`,
`isFlaggedFraud`, balance columns, and raw ID strings are forbidden as node
input features.

For a window graph, the node set is the union of historical graph nodes and
accounts appearing as sender or recipient in that window's rows. Accounts with
no prior historical edges receive all-zero input features and have no
neighbors; they remain as isolated nodes so their embeddings are still defined.

## GraphSAGE model

- Plain PyTorch with scipy sparse matrices; no PyG or other graph library.
- Two-layer GraphSAGE with mean aggregation:
  - input dimension `5`
  - hidden dimension `32`
  - output embedding dimension `16`
- Layer 1:
  `h_i = ReLU(x_i W_self1 + mean_{j in N_cap(i)}(x_j) W_neigh1 + b1)`
- Layer 2:
  `z_i = h_i W_self2 + mean_{j in N_cap(j)}(h_j) W_neigh2 + b2`
- `N_cap(i)` is the capped neighbor set over unique neighbors connected in
  either direction (undirected neighbor relation for aggregation), excluding
  self loops.
- Neighbor cap is `15` per node. For each node with more than 15 unique
  neighbors, 15 are selected without replacement from the node's sorted
  neighbor list using a deterministic `numpy.random.default_rng(2026)`
  stream fixed per graph construction.
- Mean aggregation is implemented as sparse row-normalized neighbor matrix
  multiplication (scipy CSR converted to a torch sparse tensor); nodes with no
  neighbors get a zero neighbor mean.

## Unsupervised link-prediction training

- GraphSAGE training uses edges from steps `1-500` only.
- No labels are used anywhere in GraphSAGE training.
- Positive links are unique directed account pairs `(sender, recipient)` from
  steps `1-500`.
- Negative links are sampled ordered account pairs not present as positive
  directed pairs and not self-loops. Each training epoch samples one negative
  pair per positive pair using the fixed seed `2026`.
- Score for a pair `(u, v)` is the dot product `z_u · z_v`; training loss is
  mean binary cross-entropy with logits over all positive and sampled negative
  pairs in the epoch.
- Optimizer: Adam, learning rate `0.01`, no weight decay.
- Epochs: `10`.
- Fixed seed `2026` controls Python, NumPy, and PyTorch initialization and
  negative sampling. The same seed and inputs must reproduce identical embeddings
  and losses on repeated runs.

## Downstream evaluation

Downstream estimator is XGBoost with the frozen Model A hyperparameters from
`models/model_a/dev_selection.json`:

```json
{
  "n_estimators": 300,
  "max_depth": 5,
  "learning_rate": 0.05,
  "subsample": 0.9,
  "colsample_bytree": 0.9,
  "min_child_weight": 2,
  "reg_lambda": 1.0
}
```

- The existing `src.models.model_utils.xgboost_factory` protocol is reused
  (including training-only `scale_pos_weight`, `random_state=0`, native NaN
  handling, and `n_jobs=-1`).
- Each feature set is refit on train steps `1-500` and scored on validation
  steps `501-620`. No model artifact is saved.
- Feature lists reuse the existing graph-ablation/model-selection code:
  - 27 frozen Model A features = the 21 non-graph features plus the six
    `recipient_*` graph features.
  - 21 non-graph features = the frozen 27-feature list with exactly those six
    graph features removed.
- Three feature sets are compared:
  - **(a)** the 21 non-graph features.
  - **(b)** the 27 features (21 + 6 recipient graph features).
  - **(c)** the 21 non-graph features plus sender and recipient GraphSAGE
    embeddings: 16 sender dimensions + 16 recipient dimensions = 32 embedding
    dimensions, for `53` features total.
- The sender and recipient embeddings for each row are looked up from that
  row's time-safe window graph. Window graphs are constructed independently for
  each 60-step window; embeddings are never derived from future edges or test
  rows.

## Metrics and account-clustered bootstrap

- Primary metric: validation PR-AUC (`average_precision_score`) and ROC-AUC on
  validation steps `501-620` for each feature set (a), (b), and (c).
- Account-clustered bootstrap:
  - resample recipient account clusters (`nameDest`) with replacement because
    PaySim senders are nearly unique while recipients repeat; preserve all rows
    belonging to each selected recipient account.
  - `2000` resamples, seed `2026`, percentile 95% CI.
  - skip any resample that contains one class; require at least two defined
    resamples and record the valid count.
  - report a clustered 95% CI for each feature set's valid PR-AUC and paired
    clustered 95% CIs for differences `(b - a)`, `(c - a)`, and `(c - b)` on
    the same resampled rows.
- No pass/fail rule is applied to the comparison. All three results are
  reported plainly. Feature set (c) may not beat (b).

## Reproduction gate

Feature set (b) must reproduce the recorded Model A full-feature validation
PR-AUC from `docs/graph-ablation-raw.json` / `docs/graph-ablation.md`:
`0.5433295244093281` (reported `0.5433`). The run must match within `1e-3`
absolute difference or STOP with an error before writing aggregate results.

## Output and guards

- Output JSON path is `docs/graphsage-raw.json`.
- The runner is one-shot: it refuses to start if `docs/graphsage-raw.json`
  already exists.
- The JSON contains aggregate metrics, settings, gate outcome, hashes, and
  aggregate-only configuration lists; it contains no per-row predictions,
  labels, embeddings, account IDs, or row-level lists. Lists in the output are
  bounded by the existing aggregate-only validator.
- No test-step rows are ever included in outputs or computations.

## Limits

- Simulated PaySim data, not real account-takeover transactions.
- Validation split only; no test-window claims.
- Descriptive baseline comparison; no pass/fail conclusion.
- One fixed seed (`2026`); no seed-robustness claim.
- GraphSAGE training is unsupervised and may learn structural patterns that
  are only weakly related to the supervised fraud label.
- Feature set (c) may not improve over (b); all three are reported regardless.
