# Paper Figures (A30/A32/A33)

**Purpose:** Document the five A30/A32/A33 paper figures generated only from stored aggregate result files, stored split definitions, and verified code-path labels.
**Inputs:** `docs/elliptic-raw.json`, `docs/trust-audit-v2-raw.json` (with `docs/trust-audit-v2.md` as the recorded status table), `docs/complete-metrics-raw.json`, `docs/shap-results-raw.json`, the read-only stored result definitions `models/model_a/final_results.json`, `models/model_b/final_results.json`, and `models/model_b/if_final_results.json`, and verified API/streaming source paths for figure 4.
**Outputs:** `docs/figures/fig1_elliptic_ablation.png`, `docs/figures/fig2_elliptic_step43.png`, `docs/figures/fig3_audit_status.png`, `docs/figures/fig4_architecture.png`, `docs/figures/fig5_split_timeline.png`, `docs/figures/figP1_framework.png`, `docs/figures/figP2_temporal_graph.png`, `docs/figures/figP3_ablation_shap.png`, and `docs/figures/figP4_audit_sensitivity.png`.
**How to run:** `.venv\Scripts\python.exe scripts\make_figures.py` for figures 1-5 and `.venv\Scripts\python.exe scripts\make_paper_figures.py` for P1-P4.
**Used by:** The A30/A32/A33 paper figure deliverable and reviewers.

Figures 1-3 and 5 contain aggregates and stored window definitions only. Figure 4 is a verified code-path diagram built with matplotlib patches and arrows only. None of the figures include raw transaction or account IDs or raw rows. Every plotted number and window is read from the stated stored files at generation time; no model was retrained, rescored, or loaded. Figures 4 and 5 are sized for print readability at 200 dpi: figure 4 is 7.0 x 3.2 inches (1400 x 640 px) and figure 5 is 7.0 x 3.0 inches (1400 x 600 px), with all text at least 7 pt.

## Figure 1: Elliptic ablation

- **File:** `docs/figures/fig1_elliptic_ablation.png`
- **Caption:** Grouped bars titled "Elliptic test PR-AUC by feature set" showing stored Elliptic test PR-AUC by feature set (a = local, b = local + structural, c = local + aggregate, d = all) for XGBoost and logistic. Each stored value is printed above its bar to three decimal places. The y-axis starts at 0.
- **Source file:** `docs/elliptic-raw.json`
- **Source keys:** `test.xgboost.{a,b,c,d}.metrics.pr_auc` and `test.logistic.{a,b,c,d}.metrics.pr_auc`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 2: Elliptic step-43 split

- **File:** `docs/figures/fig2_elliptic_step43.png`
- **Caption:** Grouped bars of stored exploratory Elliptic PR-AUC before step 43 (steps 35-42) versus after step 43 (steps 43-49) for each model and feature set. Each stored segment value is printed above its bar to three decimal places. The title says "consistent with a shift", not "caused by", because the stored result is an association only. No per-step PR-AUC values are stored, so the figure uses only the two stored segment values.
- **Source file:** `docs/elliptic-raw.json`
- **Source keys:** `exploratory_test_windows.{xgboost,logistic}.{a,b,c,d}.steps_35_42.metrics.pr_auc`, `exploratory_test_windows.{xgboost,logistic}.{a,b,c,d}.steps_43_49.metrics.pr_auc`, and the stored `steps` bounds for the legend.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 3: Trust audit status grid

- **File:** `docs/figures/fig3_audit_status.png`
- **Caption:** Pass/fail grid of the seven audit statuses stored in the declared v2 amendment (`docs/trust-audit-v2.md` status table). Each tile shows its stored status. Pass/fail row counts are read by code from the stored row lists only where those lists exist: Audit 1 (1a) from `audit_1a.estimators`, Audit 1b from `audit_1b.estimators`, and Audit 2 from `audit2.estimators`. Audit 1c, Audit 3 required, Audit 3 Model B exploratory, and Hash guard show the stored status only. The Audit 1c cell includes the footnote "passed on fake-broker evidence only", and the bottom line reads "Thresholds frozen in advance; see docs/audit-interpretation.md".
- **Source file:** `docs/trust-audit-v2-raw.json`
- **Source keys:** `audit_status.audit1`, `audit_1b.status`, `audit_1c.status`, `audit_status.audit2`, `audit_status.audit3`, `audit_status.audit3_exploratory`, `hash_guard.status`, `audit_1a.estimators.*.status`, `audit_1b.estimators.*.status`, and `audit2.estimators.*.status`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 4: TrustFlow serving architecture

- **File:** `docs/figures/fig4_architecture.png`
- **Caption:** Verified architecture diagram titled "TrustFlow serving architecture (verified code paths)" drawn in landscape left-to-right layout at 7.0 x 3.2 inches and 200 dpi with all text at least 7 pt, using matplotlib patches and arrows only. The top-row HTTP chain flows left to right through `POST /score` event in, one merged request-guards box labelled "Request guards: API key (if set), contract validation, sequence guard", optional journal (HMAC-SHA256 tokens, SQLite), state engine (feature state), Model A (XGBoost) and Model B (logistic), and the tier box labelled "tier (HOLD / VERIFY / ALLOW) + top-3 SHAP reasons", ending at the response box (score, threshold, flagged, tier, top3_reasons, optional watchdog for Model B). Isolation Forest is shown as the dashed Model B shadow watchdog attached directly to the response without claiming it sets tier. On the lower row, the response aggregate fields branch downward to in-memory monitors (per-model plus Model B shadow) feeding `GET /monitor`, and to the aggregate SQLite store (no raw account IDs) feeding `GET /alerts` (flagged rows only), with no crossing arrows. `GET /health` and `GET /ready` are shown open. A separate dashed side box reads "Kafka streaming demo path (separate scorer)" with no arrows into the HTTP chain. No Top-K box is drawn.
- **Source files:** Verified code paths only: `src/api/app.py:66-74`, `src/api/app.py:142-152`, `src/api/app.py:176-337`; `src/api/scoring.py:79-111`, `src/api/scoring.py:141-229`, `src/api/scoring.py:233-337`; `src/api/auth.py:23-75`; `src/api/journal.py:123-141`, `src/api/journal.py:243-328`; `src/streaming/event_contract.py:51-116`; `src/feature_engineering/step01_state_engine.py:713-726`; `src/api/model_loader.py:207-272`; `src/api/monitor.py:31-140`; `src/api/store.py:23-42`, `src/api/store.py:110-226`; `src/streaming/kafka_broker.py:34-248`; `src/streaming/scorer.py:18-173`.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 5: Chronological split timeline

- **File:** `docs/figures/fig5_split_timeline.png`
- **Caption:** Three horizontal timelines titled "Chronological train/validation/test split" for PaySim, Synthetic ATO, and Elliptic at 7.0 x 3.0 inches and 200 dpi with all text at least 7 pt, sharing one bottom x-axis label "Time step". All displayed ranges and tick labels are read from the stored result files at generation time. PaySim uses blue Train, vermilion Validation, and green Test segments. Synthetic ATO uses a grey History segment labelled only "History 1-720", followed by blue Train and green Test segments; the history explanation appears in the bottom footnote as "Synthetic ATO history: feature history only, no fraud labels used". Elliptic uses blue Train, vermilion Validation, and green Test segments with a dashed marker at the stored marker boundary labelled "step 43: consistent with a shift", where the step value is read by code from `splits.exploratory.steps_43_49.steps[0]`. The other bottom footnote reads "Model B trains on the generated validation window (docs/model-results.md:41-42)".
- **Source files and keys:** `models/model_a/final_results.json` (`train_steps`, `validation_steps`, `test_steps`); `models/model_b/final_results.json` (`train_steps`, `test_steps`); `models/model_b/if_final_results.json` (`history_steps`, `validation_steps`, `test_steps`); `docs/elliptic-raw.json` (`splits.train.steps`, `splits.validation.steps`, `splits.test.steps`, and `splits.exploratory.steps_43_49.steps` for the dashed boundary).
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Paper Figure P1: Evaluation framework

- **File:** `docs/figures/figP1_framework.png`
- **Caption:** Four-box left-to-right evaluation framework titled "TrustFlow evaluation framework (stored values)" showing temporal splits, feature layers, frozen models, and trust audits. Every displayed number and status is read from `docs/*.json` at generation time: the Elliptic test step bounds, rows, and positives from `docs/elliptic-raw.json`; Model A and Model B feature counts from `docs/shap-results-raw.json`; frozen model PR-AUC values from `docs/complete-metrics-raw.json`; and overall audit statuses from `docs/trust-audit-v2-raw.json`. No `data/` or `models/` file is read.
- **Source file:** `docs/elliptic-raw.json`; `docs/shap-results-raw.json`; `docs/complete-metrics-raw.json`; `docs/trust-audit-v2-raw.json`
- **Source keys:** `splits.test.steps`, `splits.test.counts.rows`, `splits.test.counts.positives`; `models.model_a.feature_count`, `models.model_b.feature_count`; `model_a.xgboost.pr_auc`, `model_b.logistic.pr_auc`, `ieee_cis_primary.xgboost.pr_auc`; `audit_status.audit1`, `audit_status.audit2`, `audit_status.audit3`, `hash_guard.status`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P2: Illustrative temporal graph

- **File:** `docs/figures/figP2_temporal_graph.png`
- **Caption:** **Illustrative schematic only; not empirical graph data.** The upper panel draws the stored Elliptic chronological train, validation, and test step bounds read from `docs/elliptic-raw.json`; the lower panel is a deliberately illustrative temporal-graph node-and-edge schematic labeled with those stored split bounds. Node positions and edges are schematic layout, not computed graph results, and no raw rows or IDs are plotted.
- **Source file:** `docs/elliptic-raw.json`
- **Source keys:** `splits.train.steps`, `splits.validation.steps`, `splits.test.steps` (and the stored exploratory bounds read for traceability: `splits.exploratory.steps_35_42.steps`, `splits.exploratory.steps_43_49.steps`)
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P3: Layer ablation and SHAP

- **File:** `docs/figures/figP3_ablation_shap.png`
- **Caption:** Two-row, two-column panel titled "Stored layer ablation PR-AUC and SHAP layer share". For each stored model (Model A XGBoost and Model B logistic), the left panel shows the stored per-layer SHAP share and the right panel shows every stored non-null recorded layer-ablation PR-AUC with its stored delta versus the full model. Every plotted ablation and SHAP value is read from `docs/shap-results-raw.json` unchanged at generation time; no value is typed into the script.
- **Source file:** `docs/shap-results-raw.json`
- **Source keys:** `models.model_a.layer_link.rows[].layer_label`, `models.model_a.layer_link.rows[].shap_share`, `models.model_a.layer_link.rows[].recorded_ablation_row`, `models.model_a.layer_link.rows[].recorded_pr_auc`, `models.model_a.layer_link.rows[].recorded_delta_pr_vs_full`, and the matching `models.model_b.layer_link.rows[]` keys
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P4: Audit sensitivity grid

- **File:** `docs/figures/figP4_audit_sensitivity.png`
- **Caption:** **Post-hoc summary of stored estimator statuses; not part of the pre-specified audit.** A 15-estimator by 3-audit grid recounting stored PASS/FAIL statuses from the raw v2 audit JSON for Audit 1a, Audit 1b, and Audit 2. Audit 1a shows not-applicable cells for estimators not covered by the label-shuffle scope; the recounted Audit 2 cell is 5/15 PASS. The figure performs no rerun, changes no stored status, and does not replace the pre-specified audit record.
- **Source file:** `docs/trust-audit-v2-raw.json`
- **Source keys:** `audit_1a.estimators.*.status`, `audit_1b.estimators.*.status`, `audit2.estimators.*.status`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`
