# Purpose: Implement Audit 1a label-shuffle plumbing (sections 2 1a, 5, 6, 11.1, 12) with holdout, Model B OOF and A6 v2 multi-seed OOF checks, no-test guards, cleanup, and exception isolation.
# Inputs: Caller-supplied fresh-estimator builder, in-memory toy or frozen-window feature matrices, training/validation labels, window-label strings, and seed 2026 or the A6 v2 multi-seed sequence; no file, model, artifact, or score I/O occurs here.
# Outputs: PR-AUC, ROC-AUC, limit, rate, PASS/FAIL/INCONCLUSIVE status, descriptive ROC flag, scored row counts/positives, A6 v2 per-seed/median/fraction/rule summaries, and isolated INCONCLUSIVE error dicts.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_shuffle -v
# Used by: A3b-3 red/green verification and the A3 trust-audit runner; tests use toy fixtures only.

# Use gc to reclaim fitted diagnostic models after scoring as section 6 requires.
import gc  # Standard-library garbage collector.
# Use math for finite-value checks around the descriptive ROC band.
import math  # Standard-library numeric predicate helper.
# Use numpy for label arrays, OOF score storage, and row slicing.
import numpy as np  # Standard repository numeric dependency.
# Use average_precision_score and roc_auc_score for the frozen ranking metrics.
from sklearn.metrics import average_precision_score, roc_auc_score  # Frozen metric implementations.
# Import the frozen seed-2026 shuffle and section 5 no-test guard from A2b.
from src.audits.trust_audit_guards import assert_no_test_rows, shuffled_labels  # Reuse tested guard helpers.
# Import the frozen section 2 Audit 1a PR-AUC limit rule and the A6 v2 multi-seed interpretation rule from A2a.
from src.audits.trust_audit_core import interpret_multiseed, shuffle_status  # Reuse tested status and interpretation rules.
# Import the recorded Model B expanding-fold routine from the frozen protocol code.
from src.models.model_utils import time_ordered_folds  # Frozen TimeSeriesSplit(n_splits=3) routine.

# Freeze the section 2 1a validation PR-AUC factor of 1.5 times the validation fraud rate.
VALIDATION_RATE_FACTOR = 1.5  # Frozen one-sided PR-AUC limit multiplier.
# Freeze the default Amendment 1 label-shuffle seed for seed-2026 evidence.
DEFAULT_SHUFFLE_SEED = 2026  # Frozen Audit 1a label-shuffle seed.
# Freeze the A6 v2 declared ten-seed Model B multi-seed sequence in order.
DEFAULT_MULTISEED_SEEDS = tuple(range(2026, 2036))  # Frozen seeds 2026-2035 inclusive.
# Freeze the default non-test window labels for the section 5 guard.
DEFAULT_WINDOW_LABELS = ("train", "validation")  # Default permitted windows only.
# Freeze the lower bound of the descriptive ROC-AUC band from Amendment 11.1.
ROC_BAND_LOW = 0.4  # Inclusive lower bound of the descriptive band.
# Freeze the upper bound of the descriptive ROC-AUC band from Amendment 11.1.
ROC_BAND_HIGH = 0.6  # Inclusive upper bound of the descriptive band.
# Freeze the exact descriptive flag text required by Amendment 11.1.
ROC_FLAG = "unexplained deviation"  # Reported when ROC-AUC lies outside [0.4, 0.6].
# Freeze the section 1 INCONCLUSIVE status used by isolated exceptions.
INCONCLUSIVE = "INCONCLUSIVE"  # Section 12.4 isolated failure status.


# Compute PR-AUC and ROC-AUC only when both classes exist.
def _ranking_metrics(labels, scores):  # Return (pr_auc, roc_auc) as plain floats.
    # Read labels as a flat integer array without mutating the caller's array.
    y = np.asarray(labels, dtype=int)  # Label vector.
    # Read scores as a flat float array.
    s = np.asarray(scores, dtype=float)  # Score vector.
    # Count validation positives for the class-presence guard.
    positives = int(y.sum())  # Positive count.
    # Count validation rows for the class-presence guard.
    rows = int(y.size)  # Row count.
    # Return NaN metrics when one class is missing because ranking is undefined per section 1.
    if rows == 0 or positives == 0 or positives == rows:  # Undefined ranking condition.
        return float("nan"), float("nan")  # Undefined PR-AUC and ROC-AUC.
    # Compute PR-AUC via the frozen average_precision_score implementation.
    pr_auc = float(average_precision_score(y, s))  # Section 2 1a PR-AUC.
    # Compute ROC-AUC via the frozen roc_auc_score implementation.
    roc_auc = float(roc_auc_score(y, s))  # Amendment 11.1 descriptive ROC-AUC.
    # Return both finite ranking metrics.
    return pr_auc, roc_auc  # Metric pair for the result dict.


# Build the shared Audit 1a result shape with the frozen status and descriptive ROC flag.
def _shuffle_result(pr_auc, roc_auc, positives, rows, seed):  # Return the required result dict.
    # Compute the validation fraud rate from unchanged scored labels.
    rate = (positives / rows) if rows else float("nan")  # Validation rate on scored rows only.
    # Compute the 1.5x validation fraud-rate limit matching shuffle_status.
    limit = (VALIDATION_RATE_FACTOR * rate) if rows else float("nan")  # One-sided limit.
    # Apply the frozen section 2 1a PASS/FAIL/INCONCLUSIVE rule.
    status = shuffle_status(pr_auc, positives, rows, factor=VALIDATION_RATE_FACTOR)  # Frozen status decision.
    # Flag ROC-AUC only when it is finite and strictly outside the inclusive [0.4, 0.6] band.
    roc_flag = ROC_FLAG if (math.isfinite(roc_auc) and not (ROC_BAND_LOW <= roc_auc <= ROC_BAND_HIGH)) else None  # Amendment 11.1 descriptive flag.
    # Return the required fields plus unchanged scored-row counts for reporting.
    return {  # Shared Audit 1a result dictionary.
        "pr_auc": float(pr_auc),  # Section 2 1a validation PR-AUC.
        "roc_auc": float(roc_auc),  # Amendment 11.1 descriptive validation ROC-AUC.
        "limit": float(limit),  # 1.5x validation fraud-rate limit.
        "rate": float(rate),  # Validation fraud rate on scored rows.
        "positives": int(positives),  # Unchanged positives among scored rows.
        "rows": int(rows),  # Scored row count.
        "status": status,  # PASS/FAIL/INCONCLUSIVE from shuffle_status.
        "roc_flag": roc_flag,  # "unexplained deviation" or None.
        "seed": int(seed),  # Frozen label-shuffle seed.
    }  # Finish the result dictionary.


# Slice rows from a pandas DataFrame or numpy array using integer positions.
def _take_rows(matrix, indices):  # Return rows in the caller's container style.
    # Prefer pandas positional slicing when the matrix exposes iloc.
    if hasattr(matrix, "iloc"):  # DataFrame branch.
        return matrix.iloc[indices]  # Positional pandas slice.
    # Fall back to numpy positional indexing.
    return np.asarray(matrix)[indices]  # Positional numpy slice.


# Run one seed-2026 shuffled-label holdout diagnostic without touching test rows or saved models.
def shuffle_fit_check(build_estimator, X_train, y_train, X_val, y_val, seed=DEFAULT_SHUFFLE_SEED, window_labels=DEFAULT_WINDOW_LABELS):  # Return Audit 1a holdout metrics and status.
    # Refuse any test-window label before building or fitting any estimator (section 5).
    assert_no_test_rows(window_labels)  # Section 5 no-test guard fires first.
    # Read training labels as a flat integer array without mutating the caller's labels.
    y_train_array = np.asarray(y_train, dtype=int)  # Shuffle source labels.
    # Read unchanged validation labels as a flat integer array.
    y_val_array = np.asarray(y_val, dtype=int)  # Unchanged validation labels.
    # Permute training labels only with a fresh seed-2026 generator.
    y_shuffled = shuffled_labels(y_train_array, seed)  # Section 2 1a training-label permutation.
    # Build a fresh diagnostic estimator from the shuffled training labels and frozen settings.
    estimator = build_estimator(y_shuffled)  # Fresh estimator, never a saved frozen model.
    # Fit and score inside try/finally so the model is always released.
    try:  # Guarantee cleanup on fit or scoring failure.
        # Fit on the shuffled training window only.
        estimator.fit(X_train, y_shuffled)  # Section 2 1a fresh diagnostic fit.
        # Score the unchanged validation window and take positive-class probabilities.
        scores = np.asarray(estimator.predict_proba(X_val), dtype=float)[:, 1]  # Validation-only scores.
    # Delete the fitted diagnostic model and collect memory after scoring.
    finally:  # Cleanup block for the fitted model.
        # Drop the local reference to the fitted model.
        del estimator  # Release the fitted diagnostic estimator.
        # Reclaim memory immediately after scoring.
        gc.collect()  # Section 6 cleanup after the diagnostic fit.
    # Read validation positives from the unchanged labels.
    positives = int(y_val_array.sum())  # Unchanged validation positives.
    # Read validation row count from the unchanged labels.
    rows = int(y_val_array.size)  # Unchanged validation rows.
    # Compute PR-AUC and descriptive ROC-AUC against unchanged validation labels.
    pr_auc, roc_auc = _ranking_metrics(y_val_array, scores)  # Metrics on unchanged validation labels.
    # Build the shared result with the frozen limit and status.
    return _shuffle_result(pr_auc, roc_auc, positives, rows, seed)  # Return required holdout dict.


# Run one seed-2026 Model B out-of-fold label-shuffle diagnostic without touching test rows or saved models.
def shuffle_oof_check(build_estimator, X, y, seed=DEFAULT_SHUFFLE_SEED, window_labels=DEFAULT_WINDOW_LABELS):  # Return Audit 1a OOF metrics and status.
    # Refuse any test-window label before building or fitting any fold estimator (section 5).
    assert_no_test_rows(window_labels)  # Section 5 no-test guard fires first.
    # Read unchanged labels as a flat integer array without mutating the caller's labels.
    y_array = np.asarray(y, dtype=int)  # Unchanged labels for OOF scoring.
    # Read the row count for the frozen expanding-fold splitter.
    row_count = int(y_array.size)  # Total rows in the training window.
    # Build the frozen three expanding time-ordered folds in event order.
    folds = time_ordered_folds(row_count)  # Frozen TimeSeriesSplit(n_splits=3) folds.
    # Allocate out-of-fold scores with NaN in the unscored initial block.
    oof_scores = np.full(row_count, np.nan, dtype=float)  # NaN marks rows without a fold score.
    # Walk every frozen expanding fold in order.
    for train_index, valid_index in folds:  # One fold of the frozen protocol.
        # Shuffle only that fold's training labels with a fresh seed-2026 generator.
        y_fold = shuffled_labels(y_array[train_index], seed)  # Fresh per-fold training-label shuffle.
        # Build a fresh fold diagnostic estimator from the shuffled fold labels.
        estimator = build_estimator(y_fold)  # Fresh fold estimator, never a saved model.
        # Fit and score inside try/finally so each fold model is always released.
        try:  # Guarantee cleanup on fold fit or scoring failure.
            # Fit on the fold's training rows only.
            estimator.fit(_take_rows(X, train_index), y_fold)  # Fold training-window fit.
            # Score the fold's validation rows into positive-class probabilities.
            fold_scores = np.asarray(estimator.predict_proba(_take_rows(X, valid_index)), dtype=float)[:, 1]  # Fold validation-only scores.
        # Delete the fitted fold model and collect memory after scoring.
        finally:  # Cleanup block for the fold model.
            # Drop the local reference to the fitted fold model.
            del estimator  # Release the fitted fold estimator.
            # Reclaim memory after scoring this fold.
            gc.collect()  # Section 6 cleanup after each fold fit.
        # Store fold validation scores positionally in the full OOF array.
        oof_scores[valid_index] = fold_scores  # Keep NaN in the unscored initial block.
    # Drop the NaN unscored initial block before computing any metric.
    keep = np.isfinite(oof_scores)  # Rows that received a finite OOF score.
    # Read unchanged labels on scored rows only.
    scored_labels = y_array[keep]  # Unchanged labels for scored rows.
    # Read finite OOF scores on scored rows only.
    scored_scores = oof_scores[keep]  # OOF scores for scored rows.
    # Count scored rows so the runner can verify the recorded 110,016-row coverage.
    scored_rows = int(scored_labels.size)  # Number of OOF-scored rows.
    # Count unchanged positives among scored rows so the runner can verify 458.
    positives = int(scored_labels.sum())  # Positives among scored rows.
    # Compute PR-AUC and descriptive ROC-AUC against unchanged scored labels.
    pr_auc, roc_auc = _ranking_metrics(scored_labels, scored_scores)  # OOF ranking metrics on unchanged labels.
    # Build the shared result with the scored-row rate and frozen 1.5x limit.
    result = _shuffle_result(pr_auc, roc_auc, positives, scored_rows, seed)  # Shared OOF result fields.
    # Record the number of frozen expanding folds used by the OOF routine.
    result["folds"] = len(folds)  # Frozen fold count (3).
    # Record the scored row count under its explicit reporting key.
    result["scored_rows"] = scored_rows  # Coverage count for the runner (110,016 frozen).
    # Return the completed OOF result dictionary.
    return result  # OOF metrics, counts, status, and descriptive ROC flag.


# Run the A6 v2 declared Model B multi-seed OOF summary using the frozen folds.
def multiseed_oof_check(build_estimator, X, y, seeds=DEFAULT_MULTISEED_SEEDS, window_labels=DEFAULT_WINDOW_LABELS):  # Return seed-2026 row plus multi-seed summary.
    # Refuse any test-window label before any seed's builder or fold fit (section 5).
    assert_no_test_rows(window_labels)  # Section 5 no-test guard fires first.
    # Materialise the requested seed sequence so it can be reported and reused.
    seed_list = [int(seed) for seed in seeds]  # Frozen ordered seed sequence.
    # Require at least one seed to compute a meaningful median and fraction.
    if not seed_list:  # Empty-seed guard.
        # Refuse an empty sequence rather than reporting undefined summary fields.
        raise ValueError("multiseed_oof_check requires at least one seed")  # Invalid seeds.
    # Store each seed's frozen OOF result in order.
    per_seed_results = []  # Seed-ordered OOF results.
    # Walk every configured seed in order so fits stay seed-major.
    for seed in seed_list:  # One frozen OOF pass per seed.
        # Reuse the frozen Model B OOF routine with this seed and unchanged labels.
        per_seed_results.append(shuffle_oof_check(build_estimator, X, y, seed=seed, window_labels=window_labels))  # One seed result.
    # Start from the first (seed-2026) result so existing row fields remain present.
    result = dict(per_seed_results[0])  # Preserve seed-2026 row and status fields.
    # Collect per-seed PR-AUCs in seed order.
    pr_aucs = [float(item["pr_auc"]) for item in per_seed_results]  # Ten per-seed PR-AUCs.
    # Read the shared scored-row limit from the first seed's unchanged folds.
    limit = float(result["limit"])  # Shared 1.5x validation-rate limit.
    # Count seeds whose PR-AUC is strictly above the shared limit.
    above_limit = sum(1 for value in pr_aucs if value > limit)  # Strict above-limit seed count.
    # Compute the fraction of seeds above the limit.
    fraction_above_limit = above_limit / len(pr_aucs)  # Fraction in [0, 1].
    # Record the ordered seeds, per-seed metrics, median, count, fraction, and rule outcome.
    result.update({  # Attach A6 v2 summary fields without disturbing seed-2026 fields.
        "seeds": seed_list,  # Ordered seeds 2026-2035.
        "pr_aucs": pr_aucs,  # Per-seed PR-AUC values.
        "median_pr_auc": float(np.median(pr_aucs)),  # Median of ten PR-AUCs.
        "above_limit": int(above_limit),  # Seeds strictly above limit.
        "fraction_above_limit": float(fraction_above_limit),  # Fraction above limit.
        "rule_outcome": interpret_multiseed(float(fraction_above_limit)),  # Declared interpretation rule.
    })  # Finish multi-seed summary fields.
    # Return the combined seed-2026 row and multi-seed summary.
    return result  # Multi-seed OOF result dictionary.


# Isolate one check so exceptions become INCONCLUSIVE with class and message and are never retried.
def run_isolated(fn, *args):  # Return fn result or section 12.4 INCONCLUSIVE dict.
    # Execute the supplied check exactly once.
    try:  # Section 12.4 exception isolation boundary.
        # Pass through the check's own result unchanged on success.
        return fn(*args)  # Successful check result.
    # Convert any raised exception into an INCONCLUSIVE result for this check only.
    except Exception as exc:  # Isolate every ordinary execution failure.
        # Return the section 12.4 shape with exception class and message.
        return {  # Isolated failure dictionary.
            "status": INCONCLUSIVE,  # Isolated failure cannot PASS.
            "error_class": type(exc).__name__,  # Exception class name.
            "error": str(exc),  # Exception message text.
        }  # Finish the isolated failure dict.
