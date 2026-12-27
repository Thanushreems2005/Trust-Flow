# Paper Figures (A30)

**Purpose:** Document the three A30 paper figures generated only from stored aggregate result files.
**Inputs:** `docs/elliptic-raw.json` and `docs/trust-audit-v2-raw.json` (with `docs/trust-audit-v2.md` as the recorded status table).
**Outputs:** `docs/figures/fig1_elliptic_ablation.png`, `docs/figures/fig2_elliptic_step43.png`, and `docs/figures/fig3_audit_status.png`.
**How to run:** `.venv\Scripts\python.exe scripts\make_figures.py`
**Used by:** The A30 paper figure deliverable and reviewers.

All three figures contain aggregates only. They include no raw transaction or account IDs and no raw rows. Every plotted value is read from the stored result files at generation time; no model was retrained, rescored, or loaded.

## Figure 1: Elliptic ablation

- **File:** `docs/figures/fig1_elliptic_ablation.png`
- **Caption:** Grouped bars of stored Elliptic A19 test PR-AUC (steps 35-49) by feature set (a = local, b = local + structural, c = local + aggregate, d = all) for XGBoost and logistic. The y-axis starts at 0.
- **Source file:** `docs/elliptic-raw.json`
- **Source keys:** `test.xgboost.{a,b,c,d}.metrics.pr_auc` and `test.logistic.{a,b,c,d}.metrics.pr_auc`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 2: Elliptic step-43 split

- **File:** `docs/figures/fig2_elliptic_step43.png`
- **Caption:** Grouped bars of stored exploratory Elliptic PR-AUC before step 43 (steps 35-42) versus after step 43 (steps 43-49) for each model and feature set. The title says "consistent with a shift", not "caused by", because the stored result is an association only. No per-step PR-AUC values are stored, so the figure uses only the two stored segment values.
- **Source file:** `docs/elliptic-raw.json`
- **Source keys:** `exploratory_test_windows.{xgboost,logistic}.{a,b,c,d}.steps_35_42.metrics.pr_auc`, `exploratory_test_windows.{xgboost,logistic}.{a,b,c,d}.steps_43_49.metrics.pr_auc`, and the stored `steps` bounds for the legend.
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`

## Figure 3: Trust audit status grid

- **File:** `docs/figures/fig3_audit_status.png`
- **Caption:** Pass/fail grid of the seven audit statuses stored in the declared v2 amendment (`docs/trust-audit-v2.md` status table). Each tile shows only the stored status for that audit.
- **Source file:** `docs/trust-audit-v2-raw.json`
- **Source keys:** `audit_status.audit1`, `audit_1b.status`, `audit_1c.status`, `audit_status.audit2`, `audit_status.audit3`, `audit_status.audit3_exploratory`, and `hash_guard.status`
- **Regenerate:** `.venv\Scripts\python.exe scripts\make_figures.py`
