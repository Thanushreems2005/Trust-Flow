# Paper Figures (A30/A32/A33, A37b, P5, A38, P7)

**Purpose:** Document the five A30/A32/A33 paper figures, the four A37b paper figures, the P5 confusion-matrix and GraphSAGE figure, the A38 PR/ROC curve figure, and the P7 threshold-sweep and quantile-bin reliability figure generated only from stored aggregate result files, stored test-window scores, fixed schematic labels, stored split definitions, and verified code-path labels.
**Inputs:** `docs/elliptic-raw.json`, `docs/trust-audit-v2-raw.json` (with `docs/trust-audit-v2.md` as the recorded status table), `docs/complete-metrics-raw.json`, `docs/graphsage-raw.json`, `docs/shap-results-raw.json`, `docs/graph-ablation-raw.json`, the read-only stored result definitions `models/model_a/final_results.json`, `models/model_b/final_results.json`, and `models/model_b/if_final_results.json`, the accepted primary test-score archives `models/model_a/{final_xgboost,final_logistic,if_final}_test_scores.npz`, `models/model_b/{final_xgboost,final_logistic,if_final}_test_scores.npz`, and `models/ieee_cis/primary/test_scores_{xgboost,logistic,isolation_forest}.npz`, and verified API/streaming source paths for figure 4.
**Outputs:** `docs/figures/fig1_elliptic_ablation.png`, `docs/figures/fig2_elliptic_step43.png`, `docs/figures/fig3_audit_status.png`, `docs/figures/fig4_architecture.png`, `docs/figures/fig5_split_timeline.png`, `docs/figures/figP1_framework.png`, `docs/figures/figP2_temporal_graph.png`, `docs/figures/figP3_ablation_shap.png`, `docs/figures/figP4_audit_sensitivity.png`, `docs/figures/figP5_confusion_graphsage.png`, `docs/figures/figP6_pr_roc_curves.png`, `docs/pr-curves-raw.json`, `docs/figures/figP7_threshold_calibration.png`, and `docs/threshold-calibration-raw.json`.
**How to run:** `.venv\Scripts\python.exe scripts\make_figures.py` for figures 1-5, `.venv\Scripts\python.exe scripts\make_paper_figures.py` for P1-P5, `.venv\Scripts\python.exe scripts\make_pr_curves.py` for P6 and the aggregate curve JSON, and `.venv\Scripts\python.exe scripts\make_threshold_calibration.py` for P7 and the aggregate threshold JSON.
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
- **Caption:** Five-box left-to-right evaluation framework on a 7.0 x 2.55 inch canvas at 200 dpi (saved with tight bounding box): Data, Time split, Features, Fit and freeze, and Evaluate once, connected by rightward arrows. A downward arrow from Fit and freeze reaches a Serving prototype (HTTP) box reading "POST /score -> score, tier, top-3 SHAP reasons" and "tiers HOLD / VERIFY / ALLOW; GET /monitor, GET /alerts". An italic lower-left note states that Models A and B use the state engine while IEEE-CIS and Elliptic use dataset-specific features. This is a fixed schematic; it plots no stored numeric values.
- **Source file:** `scripts/make_paper_figures.py`
- **Source keys:** None; all schematic labels are fixed strings in the script and no JSON aggregate is plotted in P1.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P2: Illustrative temporal graph

- **File:** `docs/figures/figP2_temporal_graph.png`
- **Caption:** **Illustrative schematic only; no data is read or plotted.** On a narrow 3.45 x 2.6 inch canvas at 200 dpi (saved with tight bounding box), earlier sender nodes S1, S2, and S3 connect to recipient R with solid blue arrows labelled t1, t2, and t3. Current-event sender S4 connects to R with a dashed vermilion arrow annotated "scored at t; not yet in state". The feature block reads "in-degree = 3", "distinct senders = 3", and "age = t - t1", above a time arrow labelled "time: t1 < t2 < t3 < t". Node positions, labels, and values are illustrative schematic layout, not empirical graph results.
- **Source file:** `scripts/make_paper_figures.py`
- **Source keys:** None; P2 is an illustrative schematic with no JSON or data input.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P3: Graph ablation and SHAP

- **File:** `docs/figures/figP3_ablation_shap.png`
- **Caption:** Three-panel figure on a 7.0 x 2.9 inch canvas at 200 dpi (saved with tight bounding box). Panel (a), "Graph-feature ablation", shows grouped validation PR-AUC bars for A XGB, A LR, B LR, and B XGB: full model in blue and no-graph ablation in vermilion, with each stored PR-AUC printed to two decimals and a check/cross mark from the stored rule. Panels (b) and (c), "Model A, top-8 SHAP" and "Model B, top-8 SHAP", show the stored top-8 features as horizontal mean |SHAP| bars in reverse top-8 order, coloured by recipient-graph, time, or other category with compact feature labels. Every bar value and rule mark is read unchanged from the stored JSON aggregates at generation time.
- **Source files:** `docs/graph-ablation-raw.json`; `docs/shap-results-raw.json`
- **Source keys:** `results.model_a.estimators.xgboost.{full.pr_auc,ablated.pr_auc,rule}`, `results.model_a.estimators.logistic.{full.pr_auc,ablated.pr_auc,rule}`, `results.model_b.estimators.logistic.{full.pr_auc,ablated.pr_auc,rule}`, `results.model_b.estimators.xgboost.{full.pr_auc,ablated.pr_auc,rule}`; `models.model_a.top15_features[:8].{feature,mean_abs_shap}` and `models.model_b.top15_features[:8].{feature,mean_abs_shap}`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P4: Audit sensitivity grid

- **File:** `docs/figures/figP4_audit_sensitivity.png`
- **Caption:** **Post-hoc recount under other limits; not part of the pre-specified audit.** A 3 x 3 grid on a 3.45 x 2.3 inch canvas at 200 dpi (saved with tight bounding box) titled "Audit 2 rows passing (post-hoc)". Rows are precision-gap limits <= 0.05, <= 0.10, and <= 0.15; columns are upper alert-rate ratio limits <= 1.5, <= 2.0, and <= 3.0 with the fixed lower alert-rate ratio limit 0.5. Each cell counts the 15 stored Audit 2 estimators satisfying `precision_difference <= gap` and `0.5 <= alert_rate_ratio <= upper`; a null `precision_difference` (or null alert-rate ratio) counts as a fail and is not counted. The cell at the pre-specified setting (precision gap 0.10, upper alert-rate ratio 2.0) is outlined in vermilion and recounts 5/15; the full grid is 4/15, 4/15, 4/15 / 5/15, 5/15, 6/15 / 5/15, 5/15, 6/15.
- **Source file:** `docs/trust-audit-v2-raw.json`
- **Source keys:** `audit2.estimators.*.precision_difference`, `audit2.estimators.*.alert_rate_ratio`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P5: Confusion matrices and GraphSAGE validation

- **File:** `docs/figures/figP5_confusion_graphsage.png`
- **Caption:** One-row, four-panel figure on a 7.0 x 2.35 inch canvas at 200 dpi (saved with tight bounding box). Panels (a)-(c) show row-normalised confusion matrices titled "(a) Model A XGB", "(b) Model B LR", and "(c) IEEE-CIS LR" from the stored `tp`, `fp`, `fn`, and `tn` counts in `docs/complete-metrics-raw.json`; each cell prints its stored count with thousands separators and its row percentage, uses the blue sequential colormap, labels rows "true 0"/"true 1" and columns "pred. 0"/"pred. 1", and switches to white text on cells above 0.55. Panel (d), titled "(d) GraphSAGE", shows validation PR-AUC bars for 21 non-graph features, 27 full features, and 53 features with GraphSAGE embeddings in grey, blue, and green, with asymmetric bootstrap confidence-interval error bars, the stored PR-AUC printed to three decimals above each confidence interval, x tick labels "21\nnone", "27\ngraph", and "53\n+SAGE", and y-axis range 0-0.66. Every plotted count, bar height, interval, and label value is read from stored JSON aggregates at generation time.
- **Source files:** `docs/complete-metrics-raw.json`; `docs/graphsage-raw.json`
- **Source keys:** `{model_a.xgboost, model_b.logistic, ieee_cis_primary.logistic}.{tp,fp,fn,tn}`; `results.{a_21_non_graph,b_27_full,c_53_with_graphsage_embeddings}.metrics.pr_auc`; `bootstrap.feature_pr_auc.{a_21_non_graph,b_27_full,c_53_with_graphsage_embeddings}.{ci_low,ci_high}`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_paper_figures.py`

## Paper Figure P6: Test-window PR and ROC curves

- **File:** `docs/figures/figP6_pr_roc_curves.png`
- **Caption:** Two-row by three-column test-window curve grid on a 7.0 x 5.8 inch canvas at 200 dpi, with columns Model A, Model B, and IEEE-CIS, a top row of precision-recall panels, and a bottom row of ROC panels. Each panel overlays XGBoost (blue), logistic (vermilion), and Isolation Forest (green) curves derived from the accepted primary stored test-window labels and scores, with all text at least 6 pt and a shared bottom legend. Each PR panel includes a dashed grey prevalence reference line, each ROC panel includes a dashed grey chance diagonal, and each curve has a black-outlined circle marker at its frozen threshold operating point computed from the stored `tp`, `fp`, `fn`, and `tn` counts. Only aggregate curves (downsampled to at most 200 points per curve) and scalar metrics are written to `docs/pr-curves-raw.json`; recomputed AP and ROC AUC are recorded per curve and checked against the stored `pr_auc` and `roc_auc` values within `1e-6`. No raw transaction or account IDs or raw rows are plotted.
- **Source files:** `docs/complete-metrics-raw.json`; `models/model_a/final_xgboost_test_scores.npz`, `models/model_a/final_logistic_test_scores.npz`, `models/model_a/if_final_test_scores.npz`; `models/model_b/final_xgboost_test_scores.npz`, `models/model_b/final_logistic_test_scores.npz`, `models/model_b/if_final_test_scores.npz`; `models/ieee_cis/primary/test_scores_xgboost.npz`, `models/ieee_cis/primary/test_scores_logistic.npz`, `models/ieee_cis/primary/test_scores_isolation_forest.npz`.
- **Source keys:** archive `label` and `score`; `complete-metrics-raw.json` `{model_a,model_b,ieee_cis_primary}.{xgboost,logistic,isolation_forest}.{pr_auc,roc_auc,threshold,tp,fp,fn,tn,rows,positives}`. Output aggregates are in `docs/pr-curves-raw.json`.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_pr_curves.py --force`

## Paper Figure P7: Threshold sweeps and quantile-bin reliability checks

- **File:** `docs/figures/figP7_threshold_calibration.png`
- **Caption:** Two-row by three-column figure on a 7.0 x 5.8 inch canvas at 200 dpi with all text at least 6 pt, columns for Model A, Model B, and IEEE-CIS, and a shared bottom legend. Row 1 shows precision (blue), recall (vermilion), and F1 (green) versus threshold for each dataset's final model (Model A XGBoost, Model B logistic, IEEE-CIS logistic), with a dashed vertical line at the frozen threshold read from `docs/complete-metrics-raw.json`; sweep precision, recall, and F1 at the frozen threshold match the stored complete-metrics values within `1e-6`. Row 2 shows a calibration-style reliability check using 10 equal-count quantile bins of mean predicted score versus observed fraud rate (grey circles and line) with a dotted diagonal reference line. **Caption note:** scores are ranking outputs, not calibrated probabilities; where these curves deviate from the diagonal, that deviation is a reliability diagnostic and does not establish probability calibration. No raw transaction or account IDs or raw rows are plotted.
- **Source files:** `docs/complete-metrics-raw.json`; `models/model_a/final_xgboost_test_scores.npz`, `models/model_a/final_logistic_test_scores.npz`, `models/model_a/if_final_test_scores.npz`; `models/model_b/final_xgboost_test_scores.npz`, `models/model_b/final_logistic_test_scores.npz`, `models/model_b/if_final_test_scores.npz`; `models/ieee_cis/primary/test_scores_xgboost.npz`, `models/ieee_cis/primary/test_scores_logistic.npz`, `models/ieee_cis/primary/test_scores_isolation_forest.npz`.
- **Source keys:** archive `label` and `score`; `complete-metrics-raw.json` `{model_a,model_b,ieee_cis_primary}.{xgboost,logistic,isolation_forest}.{threshold,tp,fp,fn,tn,precision,recall,f1,rows,positives}`. Output aggregates (threshold sweeps bounded to at most 200 points, 10 quantile bins, and the explicit non-calibration note) are in `docs/threshold-calibration-raw.json`.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_threshold_calibration.py --force`
