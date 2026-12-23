# GraphSAGE Baseline Results

**Purpose.** Record the A12a validation-only GraphSAGE baseline for Model A using time-safe dev windows, frozen XGBoost settings, and account-clustered bootstrap comparisons.
**Inputs.** Frozen development feature tables and `models/model_a/dev_selection.json` settings under `data/` and `models/` (read-only); GraphSAGE training used label-free edges from train steps 1-500 only.
**Outputs.** `docs/graphsage-raw.json` and this markdown, generated from that JSON.
**How to run.** `.venv\Scripts\python.exe -m src.graphsage.step_run_graphsage` (one-shot; add `--smoke` for the dev-only no-write check).
**Used by.** The A12a GraphSAGE baseline record and the final report.
**Generated (UTC).** `2026-12-23T13:15:02.493615+00:00`
**Dataset.** PaySim Model A; descriptive only: `True`; pass/fail rule: `None`
**Seed.** `2026`
**Train / validation steps.** `1-500` / `501-620`; forbidden test steps: `621-743`.

## Reproduction gate

| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed | Rows | Positives |
|---:|---:|---:|---:|---|---:|---:|
| 0.543330 | 0.543330 | 0.000000 | 0.001000 | `True` | 86,155 | 1,286 |

## Feature sets

### Results

| Set | Feature count | PR-AUC | PR-AUC clustered 95% CI | ROC-AUC |
|---|---:|---:|---|---:|
| (a) 21 non-graph | 21 | 0.387186 | 0.361724 to 0.414770 | 0.871046 |
| (b) 27 full | 27 | 0.543330 | 0.516780 to 0.569755 | 0.930816 |
| (c) 53 with GraphSAGE embeddings | 53 | 0.515140 | 0.488346 to 0.542688 | 0.931420 |

Clustered 95% CIs are recorded in the raw JSON for PR-AUC only; ROC-AUC point estimates are reported without a recorded CI.

### Paired PR-AUC differences

| Difference | Point estimate | Clustered 95% CI |
|---|---:|---|
| (b) - (a) | 0.156143 | 0.141209 to 0.170587 |
| (c) - (a) | 0.127954 | 0.114655 to 0.141704 |
| (c) - (b) | -0.028190 | -0.035963 to -0.020254 |

Bootstrap clusters: recipient account `nameDest`; clusters: 79,766; resamples: 2,000 requested, 2,000 valid; seed: 2026; CI level: 0.95.

### Feature lists

**(a) 21 non-graph** (21 features): `amount`, `log_amount`, `type_CASH_OUT`, `type_TRANSFER`, `hour_of_day`, `day_of_week`, `sender_prior_count`, `sender_tx_count_1`, `sender_amount_sum_1`, `sender_distinct_recipients_1`, `sender_tx_count_6`, `sender_amount_sum_6`, `sender_distinct_recipients_6`, `sender_tx_count_24`, `sender_amount_sum_24`, `sender_distinct_recipients_24`, `sender_tx_count_168`, `sender_amount_sum_168`, `sender_distinct_recipients_168`, `sender_tx_count_this_step`, `sender_steps_since_last_tx`

**(b) 27 full** (27 features): `amount`, `log_amount`, `type_CASH_OUT`, `type_TRANSFER`, `hour_of_day`, `day_of_week`, `sender_prior_count`, `sender_tx_count_1`, `sender_amount_sum_1`, `sender_distinct_recipients_1`, `sender_tx_count_6`, `sender_amount_sum_6`, `sender_distinct_recipients_6`, `sender_tx_count_24`, `sender_amount_sum_24`, `sender_distinct_recipients_24`, `sender_tx_count_168`, `sender_amount_sum_168`, `sender_distinct_recipients_168`, `sender_tx_count_this_step`, `sender_steps_since_last_tx`, `recipient_in_degree_24h`, `recipient_in_degree_total`, `recipient_in_degree_this_step`, `recipient_distinct_senders_total`, `recipient_age_steps`, `recipient_burst_ratio`

**(c) 53 with GraphSAGE embeddings** (53 features): `amount`, `log_amount`, `type_CASH_OUT`, `type_TRANSFER`, `hour_of_day`, `day_of_week`, `sender_prior_count`, `sender_tx_count_1`, `sender_amount_sum_1`, `sender_distinct_recipients_1`, `sender_tx_count_6`, `sender_amount_sum_6`, `sender_distinct_recipients_6`, `sender_tx_count_24`, `sender_amount_sum_24`, `sender_distinct_recipients_24`, `sender_tx_count_168`, `sender_amount_sum_168`, `sender_distinct_recipients_168`, `sender_tx_count_this_step`, `sender_steps_since_last_tx`, `sage_sender_00`, `sage_sender_01`, `sage_sender_02`, `sage_sender_03`, `sage_sender_04`, `sage_sender_05`, `sage_sender_06`, `sage_sender_07`, `sage_sender_08`, `sage_sender_09`, `sage_sender_10`, `sage_sender_11`, `sage_sender_12`, `sage_sender_13`, `sage_sender_14`, `sage_sender_15`, `sage_recipient_00`, `sage_recipient_01`, `sage_recipient_02`, `sage_recipient_03`, `sage_recipient_04`, `sage_recipient_05`, `sage_recipient_06`, `sage_recipient_07`, `sage_recipient_08`, `sage_recipient_09`, `sage_recipient_10`, `sage_recipient_11`, `sage_recipient_12`, `sage_recipient_13`, `sage_recipient_14`, `sage_recipient_15`

Graph features removed for set (a): `recipient_in_degree_24h`, `recipient_in_degree_total`, `recipient_in_degree_this_step`, `recipient_distinct_senders_total`, `recipient_age_steps`, `recipient_burst_ratio`

Dropped Model A manifest features: `type_CASH_IN` (constant on train), `type_DEBIT` (constant on train), `type_PAYMENT` (constant on train), `has_history` (constant on train), `amount_to_prior_median` (all-NaN on train), `new_recipient_flag` (constant on train), `rare_type_flag` (all-NaN on train), `off_hours_surprisal` (all-NaN on train)

## Graph and model settings

**Graph.** Nodes: accounts; edge types: TRANSFER, CASH_OUT; windows: 1-60, 61-120, 121-180, 181-240, 241-300, 301-360, 361-420, 421-480, 481-500, 501-560, 561-620; neighbor cap: 15.
**Time safety.** rows in window w use edges with step < window start; max edge step asserted < start.
**Node features.** `in_degree`, `out_degree`, `log_sum_amount_in`, `log_sum_amount_out`, `distinct_counterparties`.
**Model.** GraphSAGE; implementation: plain PyTorch with scipy sparse mean aggregation; layers: 2; aggregator: mean; hidden dim: 32; output dim: 16; neighbor cap: 15; uses PyG: `False`.
**Training.** Steps: 1-500; uses labels: `False`; loss: `unsupervised_link_prediction_bce_with_negatives`; nodes: 3,126,868; positive pairs: 2,645,779; node feature dim: 5; hidden dim: 32; output dim: 16; epochs: 10; learning rate: 0.01; neighbor cap: 15; seed: 2026.
**Epoch losses.** 371.983887, 201.768631, 110.318581, 56.492161, 32.898247, 28.000999, 27.350859, 28.655346, 29.937992, 29.836210.

## Artifact hashes

| Artifact | SHA-256 before | SHA-256 after | Unchanged |
|---|---|---|---|
| model_a_xgboost (`models/model_a/final_xgboost.joblib`) | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `cdd16fedef2e7b9e076f8dd43949b35060650598877a5b0a6163b22490973c09` | `True` |

## Limits

- Simulated PaySim data, not real account-takeover transactions.
- Validation split only; no test-window claims.
- Descriptive baseline comparison; no pass/fail conclusion.
- One fixed seed (2026); no seed-robustness claim.
- GraphSAGE training is unsupervised and may learn structural patterns only weakly related to the supervised fraud label.
- Feature set (c) may not improve over (b); all three are reported regardless.
- Encoder weights were trained on edges that include the training rows' own edges, so training-row embeddings can reflect those rows' own edges.
- One seed only (2026); no seed-robustness claim.
