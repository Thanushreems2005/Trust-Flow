# Purpose: Implement the A7a/A7b Model B OOF null-scorer helper using frozen time-ordered folds, train-fold standardization, random N(0,1) feature weights, the pre-registered q95 rule, and descriptive percentile fields.
# Inputs: In-memory toy or caller-supplied feature matrices and binary labels plus the frozen seed sequence 2026-2225 and frozen v2 reference values only; no file, data, model, artifact, or score I/O occurs here.
# Outputs: 200 per-seed PR-AUC and ROC-AUC values, q05/q50/q75/q95/mean PR-AUC summaries, descriptive percentile ranks for M and the ten v2 shuffled-label values, null ROC-AUC quantiles/rank, the scored-row rate and rate*1.5 limit, and the pre-registered rule outcome text.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_nullscorer tests.test_trust_audit_null_run -v
# Used by: A7a/A7b red/green verification and the declared null-distribution run; this module never fits a model and never uses training labels for scoring.

# Use math for finite checks so undefined inputs and metrics follow the declared guards.
import math  # Standard-library numeric predicate helper.
# Use numpy for feature standardization, random weights, pooled scores, and summaries.
import numpy as np  # Standard repository numeric dependency.
# Use the frozen ranking metrics to compute PR-AUC and ROC-AUC on pooled null scores.
from sklearn.metrics import average_precision_score, roc_auc_score  # Frozen metric implementations.
# Import the recorded Model B expanding-fold routine from the frozen protocol code.
from src.models.model_utils import time_ordered_folds  # Frozen TimeSeriesSplit(n_splits=3) routine.

# Freeze the A7a declared 200-draw seed sequence 2026-2225 inclusive.
DEFAULT_NULL_SEEDS = tuple(range(2026, 2226))  # Frozen A7a null-scorer seed sequence.
# Freeze the v2 shuffled-label logistic median M from the A7a pre-registered rule.
PRE_REGISTERED_MEDIAN = 0.008149906780039682  # A7a frozen comparison median M.
# Freeze the exact rule text when M <= q95.
NULL_RULE_REPRODUCES = "null reproduces; test miscalibrated, leakage not supported"  # A7a <=q95 rule text.
# Freeze the exact rule text when M > q95.
NULL_RULE_ABOVE = "above null; investigate features"  # A7a >q95 rule text.
# Freeze the section 2 1a validation PR-AUC factor of 1.5 times the fraud rate.
VALIDATION_RATE_FACTOR = 1.5  # Frozen one-sided PR-AUC limit multiplier.
# Freeze the section 1 INCONCLUSIVE status used for invalid rule inputs.
INCONCLUSIVE = "INCONCLUSIVE"  # Non-finite rule inputs cannot be classified.
# Freeze the ten v2 shuffled-label Model B logistic PR-AUCs in seed order from the frozen v2 results.
V2_SHUFFLED_LOGISTIC_PR_AUCS = (  # Frozen v2 seeds 2026-2035 PR-AUC values.
    0.012073010704094625,  # v2 seed 2026 logistic PR-AUC.
    0.004135647151026816,  # v2 seed 2027 logistic PR-AUC.
    0.00994723838327449,  # v2 seed 2028 logistic PR-AUC.
    0.004377315510309007,  # v2 seed 2029 logistic PR-AUC.
    0.006352575176804875,  # v2 seed 2030 logistic PR-AUC.
    0.010473536107126773,  # v2 seed 2031 logistic PR-AUC.
    0.00556442902357863,  # v2 seed 2032 logistic PR-AUC.
    0.0038425827850403155,  # v2 seed 2033 logistic PR-AUC.
    0.013578234654624582,  # v2 seed 2034 logistic PR-AUC.
    0.018982284603889087,  # v2 seed 2035 logistic PR-AUC.
)  # Finish the frozen v2 shuffled-label logistic PR-AUC tuple.
# Freeze the v2 seed-2026 Model B logistic ROC-AUC reference used for descriptive percentile ranking.
V2_LOGISTIC_ROC_AUC = 0.6146656501698647  # Frozen v2 seed-2026 logistic ROC-AUC reference.


# Apply the A7a pre-registered q95 rule to a q95 value and the frozen median M.
def interpret_null(q95, median_value=PRE_REGISTERED_MEDIAN):  # Return the declared rule outcome text.
    # Reject booleans and non-numeric inputs before finite comparisons.
    if isinstance(q95, bool) or isinstance(median_value, bool):  # Boolean guard.
        # Invalid rule inputs are inconclusive.
        return INCONCLUSIVE  # Non-numeric boolean input.
    # Convert the q95 operand to float so comparisons are well defined.
    try:  # Numeric conversion boundary.
        # Convert q95 to a plain float.
        q95_value = float(q95)  # Plain q95 scalar.
    # Convert conversion failures into the inconclusive outcome.
    except (TypeError, ValueError):  # Non-numeric q95 branch.
        # Invalid q95 is inconclusive.
        return INCONCLUSIVE  # Non-numeric q95.
    # Convert the median operand to float so comparisons are well defined.
    try:  # Numeric conversion boundary.
        # Convert median_value to a plain float.
        median_number = float(median_value)  # Plain median scalar.
    # Convert conversion failures into the inconclusive outcome.
    except (TypeError, ValueError):  # Non-numeric median branch.
        # Invalid median is inconclusive.
        return INCONCLUSIVE  # Non-numeric median.
    # Require both operands to be finite before applying the pre-registered rule.
    if not math.isfinite(q95_value) or not math.isfinite(median_number):  # Finite guard.
        # Non-finite operands cannot be classified.
        return INCONCLUSIVE  # Undefined comparison operand.
    # Reproduce the null when the frozen median is at or below q95.
    if median_number <= q95_value:  # Inclusive M <= q95 branch.
        # Return the exact pre-registered reproduction outcome.
        return NULL_RULE_REPRODUCES  # A7a pre-registered rule text.
    # Otherwise the median lies strictly above q95.
    return NULL_RULE_ABOVE  # A7a pre-registered rule text.


# Validate and convert caller feature and label inputs without using labels for scoring.
def _clean_inputs(X, y):  # Return float feature matrix and binary integer labels.
    # Convert numeric features to a float array for standardization and scoring.
    try:  # Numeric conversion boundary.
        # Convert the caller feature matrix without retaining caller labels.
        feature_array = np.asarray(X, dtype=float)  # Float feature matrix.
    # Reject non-numeric feature inputs with a clear ValueError.
    except (TypeError, ValueError) as exc:  # Feature conversion failure.
        # Report a stable feature-format error.
        raise ValueError("X must be a numeric 2D array") from exc  # Invalid feature input.
    # Require a two-dimensional feature matrix with rows and features.
    if feature_array.ndim != 2:  # Feature rank guard.
        # Refuse vectors or higher-rank tensors.
        raise ValueError("X must be a two-dimensional array")  # Invalid feature rank.
    # Require at least one row and one feature so folds and weights are defined.
    if feature_array.shape[0] == 0 or feature_array.shape[1] == 0:  # Empty feature guard.
        # Refuse empty matrices before creating folds.
        raise ValueError("X must have at least one row and one feature")  # Empty feature matrix.
    # Refuse any non-finite feature value that would poison standardization.
    if not np.isfinite(feature_array).all():  # Feature NaN/inf guard.
        # Report the non-finite feature failure clearly.
        raise ValueError("X must contain only finite values")  # Invalid feature values.
    # Read caller labels without mutating the caller object.
    label_raw = np.asarray(y)  # Raw caller labels.
    # Require a one-dimensional label vector.
    if label_raw.ndim != 1:  # Label rank guard.
        # Refuse matrix or scalar labels.
        raise ValueError("y must be a one-dimensional array")  # Invalid label rank.
    # Require exactly one label per feature row.
    if label_raw.shape[0] != feature_array.shape[0]:  # Row-count guard.
        # Refuse mismatched feature and label lengths.
        raise ValueError("X and y must have the same number of rows")  # Length mismatch.
    # Convert labels to float for finite and binary checks.
    try:  # Numeric conversion boundary.
        # Convert labels without changing their values.
        label_float = label_raw.astype(float)  # Float label vector for guards.
    # Reject non-numeric label inputs with a clear ValueError.
    except (TypeError, ValueError) as exc:  # Label conversion failure.
        # Report a stable label-format error.
        raise ValueError("y must be numeric binary labels") from exc  # Invalid label input.
    # Refuse NaN or infinite labels before integer conversion.
    if not np.isfinite(label_float).all():  # Label NaN/inf guard.
        # Report the non-finite label failure clearly.
        raise ValueError("y must contain only finite labels")  # Invalid label values.
    # Require only binary 0/1 labels for ranking metrics.
    if not np.isin(label_float, (0.0, 1.0)).all():  # Binary label guard.
        # Refuse multiclass or continuous labels.
        raise ValueError("y must contain only binary 0/1 labels")  # Invalid label values.
    # Return the clean feature matrix and integer labels.
    return feature_array, label_float.astype(int)  # Clean inputs for the null scorer.


# Build frozen folds and pre-standardize each validation block with train-fold mean/std.
def _standardized_folds(feature_array):  # Return list of (valid_index, standardized_valid_block).
    # Build the frozen three expanding time-ordered folds in event order.
    folds = time_ordered_folds(int(feature_array.shape[0]))  # Frozen TimeSeriesSplit(n_splits=3) folds.
    # Store one standardized validation block per frozen fold.
    standardized = []  # Fold-ordered validation blocks.
    # Walk every frozen fold in order.
    for train_index, valid_index in folds:  # One frozen expanding fold.
        # Read the fold's training rows only for feature means.
        train_block = feature_array[train_index]  # Fold training features.
        # Compute per-feature train-fold means.
        mean = train_block.mean(axis=0)  # Train-fold feature means.
        # Compute per-feature train-fold population standard deviations.
        std = train_block.std(axis=0)  # Train-fold feature standard deviations.
        # Use scale one where a train feature has zero variance, matching standard scaling guards.
        safe_std = np.where(std > 0.0, std, 1.0)  # Safe standardization scale.
        # Refuse any non-finite training statistic rather than scoring undefined values.
        if not (np.isfinite(mean).all() and np.isfinite(safe_std).all()):  # Statistic finite guard.
            # Report the fold that produced non-finite statistics.
            raise ValueError("train-fold standardization statistics must be finite")  # Invalid fold statistics.
        # Standardize only the fold's validation rows using train-fold statistics.
        validation_block = (feature_array[valid_index] - mean) / safe_std  # Standardized validation block.
        # Store the validation row positions and their standardized feature block.
        standardized.append((valid_index, validation_block))  # One fold's scoring block.
    # Return the fold list and standardized blocks together for scoring reuse.
    return folds, standardized  # Frozen fold indices and standardized validation blocks.


# Score one draw with N(0,1) feature weights and zero intercept, pooling fold validation rows.
def _pooled_null_scores(standardized_folds, row_count, n_features, seed):  # Return pooled OOF scores.
    # Create an independent generator for this draw's seed so each seed is reproducible alone.
    rng = np.random.default_rng(int(seed))  # Per-seed deterministic generator.
    # Draw one standard-normal weight per feature with zero intercept.
    weights = rng.normal(0.0, 1.0, size=n_features)  # N(0,1) feature weights.
    # Allocate pooled scores with NaN in unscored initial rows.
    oof_scores = np.full(row_count, np.nan, dtype=float)  # Pooled OOF score vector.
    # Walk every standardized fold block in frozen order.
    for valid_index, validation_block in standardized_folds:  # One frozen fold.
        # Score validation rows as a linear combination with zero intercept.
        oof_scores[valid_index] = validation_block @ weights  # Intercept-zero null scores.
    # Return the pooled OOF score vector for this seed.
    return oof_scores  # Pooled null scores for one seed.


# Compute finite PR-AUC and ROC-AUC on pooled null scores and unchanged scored labels.
def _ranking_metrics(labels, scores):  # Return (pr_auc, roc_auc) plain finite floats.
    # Compute PR-AUC with the frozen metric implementation.
    pr_auc = float(average_precision_score(labels, scores))  # Per-draw PR-AUC.
    # Compute ROC-AUC with the frozen metric implementation.
    roc_auc = float(roc_auc_score(labels, scores))  # Per-draw ROC-AUC.
    # Refuse non-finite metrics instead of returning NaN summaries.
    if not math.isfinite(pr_auc) or not math.isfinite(roc_auc):  # Metric finite guard.
        # Report the undefined ranking metric failure.
        raise ValueError("PR-AUC and ROC-AUC must be finite")  # Undefined ranking metric.
    # Return both finite metric values.
    return pr_auc, roc_auc  # Per-draw metric pair.


# Compute the descriptive percentile rank of a finite reference in a non-empty draw array.
def _percentile_rank(values, reference):  # Return the fraction of draws less than or equal to reference.
    # Convert the supplied draws to a float array for comparison.
    array = np.asarray(values, dtype=float)  # Numeric draw array.
    # Require at least one draw before computing an empirical CDF fraction.
    if array.size == 0:  # Empty-draw guard.
        # Refuse an undefined percentile rank.
        raise ValueError("percentile rank requires at least one draw")  # Invalid draw array.
    # Refuse non-finite draws so the comparison is well defined.
    if not np.isfinite(array).all():  # Finite-draw guard.
        # Report the non-finite draw failure.
        raise ValueError("percentile rank draws must be finite")  # Invalid draw array.
    # Reject boolean references before numeric conversion.
    if isinstance(reference, bool):  # Boolean reference guard.
        # Booleans are not reference values for descriptive rank fields.
        raise ValueError("percentile rank reference must be numeric")  # Invalid reference.
    # Convert the reference to a plain float for comparison.
    try:  # Numeric-conversion boundary.
        # Convert the reference value without mutating the caller object.
        reference_value = float(reference)  # Plain float reference.
    # Convert malformed references into a clear ValueError.
    except (TypeError, ValueError) as exc:  # Non-numeric reference branch.
        # Report the malformed reference input.
        raise ValueError("percentile rank reference must be numeric") from exc  # Invalid reference.
    # Require a finite reference before the empirical comparison.
    if not math.isfinite(reference_value):  # Finite-reference guard.
        # Refuse undefined percentile ranks for non-finite references.
        raise ValueError("percentile rank reference must be finite")  # Invalid reference.
    # Return the inclusive empirical CDF fraction in [0, 1].
    return float(np.mean(array <= reference_value))  # Inclusive percentile rank fraction.


# Run the 200-draw Model B OOF null-scorer distribution without fitting any model.
def null_oof_distribution(X, y, seeds=DEFAULT_NULL_SEEDS):  # Return per-seed metrics, summaries, limit, and rule outcome.
    # Validate features and labels and convert them to clean arrays.
    feature_array, label_array = _clean_inputs(X, y)  # Clean feature and label arrays.
    # Materialise the ordered seed sequence as plain integers.
    seed_list = [int(seed) for seed in seeds]  # Ordered per-draw seeds.
    # Require at least one draw to define quantiles and summaries.
    if not seed_list:  # Empty-seed guard.
        # Refuse an empty seed sequence.
        raise ValueError("seeds must contain at least one draw")  # Invalid seeds.
    # Read the total row count for fold construction.
    row_count = int(label_array.size)  # Total rows in y.
    # Build frozen folds and train-fold standardized validation blocks once.
    folds, standardized_folds = _standardized_folds(feature_array)  # Fold indices and standardized blocks.
    # Build the scored-row mask from the frozen fold validation indices only.
    scored_mask = np.zeros(row_count, dtype=bool)  # Scored-row coverage mask.
    # Mark every validation row from every frozen fold as scored.
    for _train_index, valid_index in folds:  # One frozen fold's validation indices.
        # Mark this fold's validation rows.
        scored_mask[valid_index] = True  # Include fold validation rows.
    # Select unchanged labels on scored rows for limit computation and metrics only.
    scored_labels = label_array[scored_mask]  # Unchanged scored-row labels.
    # Count scored rows for coverage reporting.
    scored_rows = int(scored_labels.size)  # Number of OOF-scored rows.
    # Refuse a fold setup that scores no rows.
    if scored_rows == 0:  # Empty scored-row guard.
        # Report the missing scored rows.
        raise ValueError("null scorer produced no scored rows")  # Empty scored coverage.
    # Count unchanged positives among scored rows.
    positives = int(scored_labels.sum())  # Positives among scored rows.
    # Require both classes in scored labels so ranking metrics are defined.
    if positives == 0 or positives == scored_rows:  # Single-class guard.
        # Refuse NaN PR-AUC and ROC-AUC before iterating draws.
        raise ValueError("scored labels must contain both classes")  # Undefined ranking metrics.
    # Collect per-seed PR-AUC values in seed order.
    pr_aucs = []  # Per-draw PR-AUC list.
    # Collect per-seed ROC-AUC values in seed order.
    roc_aucs = []  # Per-draw ROC-AUC list.
    # Walk every configured seed in order.
    for seed in seed_list:  # One null draw seed.
        # Score all folds for this seed using only features and the seed's weights.
        oof_scores = _pooled_null_scores(standardized_folds, row_count, int(feature_array.shape[1]), seed)  # Pooled null scores.
        # Select pooled scores on the frozen scored rows only.
        scored_scores = oof_scores[scored_mask]  # Scored-row null scores.
        # Refuse non-finite pooled scores before metric computation.
        if not np.isfinite(scored_scores).all():  # Pooled-score finite guard.
            # Report the seed that produced non-finite scores.
            raise ValueError(f"null scores must be finite for seed {seed}")  # Invalid pooled scores.
        # Compute PR-AUC and ROC-AUC against unchanged scored labels.
        pr_auc, roc_auc = _ranking_metrics(scored_labels, scored_scores)  # Per-draw ranking metrics.
        # Append this draw's PR-AUC in seed order.
        pr_aucs.append(pr_auc)  # Record PR-AUC.
        # Append this draw's ROC-AUC in seed order.
        roc_aucs.append(roc_auc)  # Record ROC-AUC.
    # Convert PR-AUC draws to an array for deterministic quantiles.
    pr_array = np.asarray(pr_aucs, dtype=float)  # PR-AUC array.
    # Convert ROC-AUC draws to an array for descriptive quantiles and rank.
    roc_array = np.asarray(roc_aucs, dtype=float)  # ROC-AUC array.
    # Compute the 5th, 50th, 75th, and 95th percentiles of the PR-AUC null draws.
    q05, q50, q75, q95 = [float(value) for value in np.quantile(pr_array, [0.05, 0.50, 0.75, 0.95])]  # PR-AUC quantiles.
    # Compute the arithmetic mean of the PR-AUC null draws.
    mean_pr_auc = float(np.mean(pr_array))  # Mean PR-AUC.
    # Compute descriptive PR-AUC percentile ranks for M and each frozen v2 shuffled-label value.
    median_M_percentile = _percentile_rank(pr_array, PRE_REGISTERED_MEDIAN)  # Percentile rank of M.
    # Compute one percentile rank per frozen v2 shuffled-label logistic PR-AUC.
    v2_shuffled_percentiles = [_percentile_rank(pr_array, value) for value in V2_SHUFFLED_LOGISTIC_PR_AUCS]  # Ten v2 ranks.
    # Compute descriptive ROC-AUC quantiles without changing the PR-AUC rule.
    roc_q05, roc_q50, roc_q95 = [float(value) for value in np.quantile(roc_array, [0.05, 0.50, 0.95])]  # ROC-AUC quantiles.
    # Compute the descriptive percentile rank of the frozen v2 logistic ROC-AUC reference.
    roc_reference_percentile = _percentile_rank(roc_array, V2_LOGISTIC_ROC_AUC)  # ROC reference rank.
    # Compute the scored-row fraud rate.
    rate = positives / scored_rows  # Scored-row positive rate.
    # Compute the frozen rate*1.5 PR-AUC limit.
    limit = VALIDATION_RATE_FACTOR * rate  # Frozen 1.5x rate limit.
    # Apply the pre-registered q95 rule using the frozen v2 median M.
    rule_outcome = interpret_null(q95)  # Pre-registered outcome text.
    # Return per-seed metrics, summaries, descriptive fields, limit, coverage, and rule outcome.
    return {  # A7a/A7b null-scorer result dictionary.
        "seeds": seed_list,  # Ordered draw seeds.
        "pr_aucs": [float(value) for value in pr_aucs],  # 200 per-seed PR-AUC values.
        "roc_aucs": [float(value) for value in roc_aucs],  # 200 per-seed ROC-AUC values.
        "q05": q05,  # 5th percentile PR-AUC.
        "q50": q50,  # Median PR-AUC.
        "q75": q75,  # 75th percentile PR-AUC.
        "q95": q95,  # 95th percentile PR-AUC.
        "mean": mean_pr_auc,  # Mean PR-AUC across draws.
        "median_M": float(PRE_REGISTERED_MEDIAN),  # Frozen v2 shuffled-label logistic median M.
        "median_M_percentile": median_M_percentile,  # Inclusive percentile rank of M in null PR-AUCs.
        "v2_shuffled_logistic_pr_aucs": [float(value) for value in V2_SHUFFLED_LOGISTIC_PR_AUCS],  # Ten frozen v2 PR-AUC values.
        "v2_shuffled_logistic_percentiles": v2_shuffled_percentiles,  # Ten inclusive percentile ranks in null PR-AUCs.
        "roc_q05": roc_q05,  # 5th percentile null ROC-AUC.
        "roc_q50": roc_q50,  # Median null ROC-AUC.
        "roc_q95": roc_q95,  # 95th percentile null ROC-AUC.
        "roc_reference": float(V2_LOGISTIC_ROC_AUC),  # Frozen v2 seed-2026 logistic ROC-AUC reference.
        "roc_reference_percentile": roc_reference_percentile,  # Inclusive percentile rank of the ROC reference.
        "rule_reproduces_text": NULL_RULE_REPRODUCES,  # Exact pre-registered M <= q95 outcome text.
        "rule_above_text": NULL_RULE_ABOVE,  # Exact pre-registered M > q95 outcome text.
        "rate": float(rate),  # Scored-row positive rate.
        "limit": float(limit),  # 1.5x scored-row rate limit.
        "rows": scored_rows,  # Number of OOF-scored rows.
        "positives": positives,  # Positives among scored rows.
        "rule_outcome": rule_outcome,  # Pre-registered rule outcome.
    }  # Finish null-scorer result dictionary.
