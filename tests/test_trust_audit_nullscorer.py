# Purpose: Specify the A7a toy contracts for the Model B OOF null-scorer helper before implementation.
# Inputs: Deterministic in-memory toy feature matrices and labels, mocked metric functions, and toy seeds only; no real data, models, artifacts, or score files are opened.
# Outputs: Unittest pass/fail outcomes for 200-draw reproducibility, no-fit scoring, label isolation to metrics, rule branches, and length/NaN guards.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_nullscorer -v
# Used by: A7a red/green verification; this test never runs on real data or calls the audit runner.

# Use inspect to verify the helper exposes no estimator-builder argument.
import inspect  # Standard-library signature inspection.
# Use unittest to match the repository test style.
import unittest  # Standard-library test framework.
# Use unittest.mock to spy on metric calls and forbid estimator fits.
from unittest import mock  # Standard-library mocking helpers.
# Use numpy for deterministic toy arrays and expected null-score calculations.
import numpy as np  # Standard repository numeric dependency.
# Import the new null-scorer module under test; the module is missing in the intended RED state.
from src.audits import trust_audit_nullscorer as nullscorer_module  # Module under test.
# Import the frozen pre-registered rule constants and functions under test.
from src.audits.trust_audit_nullscorer import (  # Load the A7a null-scorer API.
    DEFAULT_NULL_SEEDS,  # Frozen seed sequence 2026-2225.
    NULL_RULE_ABOVE,  # Rule text for M > q95.
    NULL_RULE_REPRODUCES,  # Rule text for M <= q95.
    PRE_REGISTERED_MEDIAN,  # Frozen v2 shuffled-label logistic median M.
    interpret_null,  # Pre-registered rule helper.
    null_oof_distribution,  # Main 200-draw null distribution helper.
)  # Finish importing the null-scorer API.
# Import the frozen expanding-fold helper to build expected toy scored-row indices.
from src.models.model_utils import time_ordered_folds  # Frozen TimeSeriesSplit(n_splits=3) folds.


# Build deterministic toy features and labels with both classes in scored folds.
def _toy_data():  # Return a 96-row toy feature matrix and binary label vector.
    # Create a fixed toy feature generator so every test sees identical features.
    rng = np.random.default_rng(7)  # Deterministic toy feature generator.
    # Build four continuous toy features for 96 rows.
    X = rng.normal(size=(96, 4)).astype(np.float32)  # Toy feature matrix.
    # Mark every sixth row positive so scored folds contain both classes.
    y = np.array([1 if index % 6 == 0 else 0 for index in range(96)], dtype=int)  # Toy binary labels.
    # Return the toy matrix and labels.
    return X, y  # Toy test fixture.


# Hold the A7a null-scorer toy tests.
class NullScorerTests(unittest.TestCase):  # Group null-scorer contract tests.
    # Verify the default 200 draws are reproducible and match per-seed subsets.
    def test_200_draws_reproducible_per_seed(self):  # Reproducibility test.
        # Build the deterministic toy fixture.
        X, y = _toy_data()  # Toy input arrays.
        # Run the default 200-draw null distribution once.
        first = null_oof_distribution(X, y)  # First full toy null run.
        # Run the same default 200-draw null distribution again.
        second = null_oof_distribution(X, y)  # Second full toy null run.
        # Require exactly the frozen seeds 2026-2225 in order.
        self.assertEqual(first["seeds"], list(range(2026, 2226)))  # Default seed sequence.
        # Require the default seed constant to match that sequence.
        self.assertEqual(list(DEFAULT_NULL_SEEDS), list(range(2026, 2226)))  # Frozen seed constant.
        # Require exactly 200 PR-AUC draws.
        self.assertEqual(len(first["pr_aucs"]), 200)  # PR-AUC draw count.
        # Require exactly 200 ROC-AUC draws.
        self.assertEqual(len(first["roc_aucs"]), 200)  # ROC-AUC draw count.
        # Require identical PR-AUC draw arrays across repeated runs.
        np.testing.assert_array_equal(np.asarray(first["pr_aucs"]), np.asarray(second["pr_aucs"]))  # Deterministic PR-AUCs.
        # Require identical ROC-AUC draw arrays across repeated runs.
        np.testing.assert_array_equal(np.asarray(first["roc_aucs"]), np.asarray(second["roc_aucs"]))  # Deterministic ROC-AUCs.
        # Require identical summary statistics across repeated runs.
        for key in ("q05", "q50", "q95", "mean", "limit", "rate", "rows", "positives", "rule_outcome"):  # Summary fields.
            # Compare one summary field exactly.
            self.assertEqual(first[key], second[key], msg=key)  # Deterministic summary field.
        # Require the toy scored-row coverage to match the frozen fold validation rows.
        self.assertEqual(first["rows"], 72)  # Three 24-row validation folds.
        # Require the toy positive count among scored rows.
        self.assertEqual(first["positives"], 12)  # Twelve positives in scored rows.
        # Require the rate*1.5 limit from the scored rows only.
        self.assertAlmostEqual(first["limit"], 1.5 * 12 / 72)  # Frozen limit formula.
        # Run a per-seed subset to prove each seed is generated independently.
        subset = null_oof_distribution(X, y, seeds=(2026, 2035))  # Two-seed subset.
        # Require subset draws to equal the corresponding full-run draws (seed 2035 is index 9).
        self.assertEqual(subset["pr_aucs"], [first["pr_aucs"][0], first["pr_aucs"][9]])  # Per-seed PR-AUC reproducibility.
        # Require subset ROC-AUC draws to equal the corresponding full-run draws.
        self.assertEqual(subset["roc_aucs"], [first["roc_aucs"][0], first["roc_aucs"][9]])  # Per-seed ROC-AUC reproducibility.

    # Verify the helper never accepts or calls an estimator builder or fit method.
    def test_no_builder_or_fit_call(self):  # No-fit test.
        # Build the deterministic toy fixture.
        X, y = _toy_data()  # Toy input arrays.
        # Make any logistic-regression fit call fail immediately.
        with mock.patch("sklearn.linear_model.LogisticRegression.fit", side_effect=AssertionError("fit called")), mock.patch("xgboost.XGBClassifier.fit", side_effect=AssertionError("fit called")):  # Forbid estimator fits.
            # Run a short two-seed toy null distribution.
            result = null_oof_distribution(X, y, seeds=(2026, 2027))  # Null run without fitting.
        # Require the helper returned one draw per supplied seed.
        self.assertEqual(len(result["pr_aucs"]), 2)  # Two-seed output.
        # Inspect the public helper signature for builder arguments.
        parameters = inspect.signature(null_oof_distribution).parameters  # Public parameter names.
        # Require no builder argument of either conventional name.
        self.assertNotIn("builder", parameters)  # No arbitrary builder parameter.
        # Require no build_estimator parameter.
        self.assertNotIn("build_estimator", parameters)  # No estimator factory parameter.

    # Verify labels enter only the metric calls and never affect pooled random scores.
    def test_labels_used_only_in_metric_step(self):  # Label-isolation test.
        # Build the deterministic toy fixture.
        X, y1 = _toy_data()  # First toy labels.
        # Build a second label vector with the same shape but reversed ordering.
        y2 = y1[::-1].copy()  # Different labels in scored rows.
        # Capture every metric call's labels and scores.
        captured = []  # Ordered metric call captures.
        # Replace PR-AUC with a fixed-value spy that captures its inputs.
        def fake_pr(y_true, y_score):  # Toy PR-AUC spy.
            # Store metric name, labels, and scores for later assertions.
            captured.append(("pr", np.asarray(y_true).copy(), np.asarray(y_score).copy()))  # PR call capture.
            # Return a fixed finite value.
            return 0.5  # Fixed PR-AUC.
        # Replace ROC-AUC with a fixed-value spy that captures its inputs.
        def fake_roc(y_true, y_score):  # Toy ROC-AUC spy.
            # Store metric name, labels, and scores for later assertions.
            captured.append(("roc", np.asarray(y_true).copy(), np.asarray(y_score).copy()))  # ROC call capture.
            # Return a fixed finite value.
            return 0.5  # Fixed ROC-AUC.
        # Patch both frozen metric functions for the duration of two toy calls.
        with mock.patch.object(nullscorer_module, "average_precision_score", side_effect=fake_pr), mock.patch.object(nullscorer_module, "roc_auc_score", side_effect=fake_roc):  # Metric boundary spies.
            # Run with the first label vector.
            null_oof_distribution(X, y1, seeds=(2026, 2027))  # First label run.
            # Run with the reversed label vector.
            null_oof_distribution(X, y2, seeds=(2026, 2027))  # Second label run.
        # Require four metric calls per two-seed run.
        self.assertEqual(len(captured), 8)  # Two seeds times two metrics times two runs.
        # Require scores to be identical across the two label vectors for each metric call.
        for first_call, second_call in zip(captured[:4], captured[4:]):  # Pair corresponding calls.
            # Compare the pooled score vectors exactly.
            np.testing.assert_array_equal(first_call[2], second_call[2])  # Scores ignore labels.
        # Build the expected scored-row indices from the frozen folds.
        folds = time_ordered_folds(len(y1))  # Frozen toy folds.
        # Concatenate and sort validation indices to match boolean-mask row order.
        valid_indices = np.sort(np.concatenate([valid_index for _train_index, valid_index in folds]))  # Scored rows.
        # Require the first run's labels to equal y1 on scored rows only.
        np.testing.assert_array_equal(captured[0][1], y1[valid_indices])  # Scored labels only.
        # Require the second run's labels to equal y2 on scored rows only.
        np.testing.assert_array_equal(captured[4][1], y2[valid_indices])  # Scored labels only.
        # Independently compute seed-2026 pooled scores from X only.
        feature_array = np.asarray(X, dtype=float)  # Float feature copy.
        # Create the per-seed random generator.
        rng = np.random.default_rng(2026)  # Seed-2026 generator.
        # Draw one N(0,1) weight per feature with intercept zero.
        weights = rng.normal(0.0, 1.0, size=feature_array.shape[1])  # Random linear weights.
        # Allocate pooled scores with NaN in unscored rows.
        expected_scores = np.full(len(y1), np.nan, dtype=float)  # Expected OOF score vector.
        # Walk every frozen fold and standardize with train-fold mean/std.
        for train_index, valid_index in folds:  # One frozen fold.
            # Compute train-fold feature means.
            mean = feature_array[train_index].mean(axis=0)  # Train-fold mean.
            # Compute train-fold feature population standard deviations.
            std = feature_array[train_index].std(axis=0)  # Train-fold std.
            # Use scale one for zero-variance train features.
            safe_std = np.where(std > 0.0, std, 1.0)  # Safe standardization scale.
            # Score validation rows with intercept zero.
            expected_scores[valid_index] = ((feature_array[valid_index] - mean) / safe_std) @ weights  # Standardized null score.
        # Require the captured seed-2026 PR-AUC scores to match the independent calculation.
        np.testing.assert_allclose(captured[0][2], expected_scores[valid_indices])  # Exact null scoring formula.

    # Verify both pre-registered rule branches at and around the frozen median M.
    def test_rule_outcome_both_branches(self):  # Rule branch test.
        # Require the frozen v2 shuffled-label logistic median constant.
        self.assertEqual(PRE_REGISTERED_MEDIAN, 0.008149906780039682)  # Frozen M value.
        # Require equality M <= q95 to reproduce the null.
        self.assertEqual(interpret_null(PRE_REGISTERED_MEDIAN), NULL_RULE_REPRODUCES)  # Boundary equality branch.
        # Require q95 above M to reproduce the null.
        self.assertEqual(interpret_null(0.01), NULL_RULE_REPRODUCES)  # Reproduces branch.
        # Require q95 below M to reject the null reproduction.
        self.assertEqual(interpret_null(0.005), NULL_RULE_ABOVE)  # Above-null branch.
        # Require non-finite q95 to be inconclusive rather than silently classified.
        self.assertEqual(interpret_null(float("nan")), "INCONCLUSIVE")  # Invalid q95 guard.
        # Build the deterministic toy fixture for helper-level branch checks.
        X, y = _toy_data()  # Toy input arrays.
        # Patch metrics to return a value far above M.
        with mock.patch.object(nullscorer_module, "average_precision_score", return_value=0.01), mock.patch.object(nullscorer_module, "roc_auc_score", return_value=0.5):  # Above-M metrics.
            # Run a one-seed toy null distribution.
            high = null_oof_distribution(X, y, seeds=(2026,))  # High-q95 result.
        # Require the helper's own rule outcome to reproduce the null.
        self.assertEqual(high["rule_outcome"], NULL_RULE_REPRODUCES)  # Helper reproduces branch.
        # Patch metrics to return a value far below M.
        with mock.patch.object(nullscorer_module, "average_precision_score", return_value=0.001), mock.patch.object(nullscorer_module, "roc_auc_score", return_value=0.5):  # Below-M metrics.
            # Run a one-seed toy null distribution.
            low = null_oof_distribution(X, y, seeds=(2026,))  # Low-q95 result.
        # Require the helper's own rule outcome to report above the null.
        self.assertEqual(low["rule_outcome"], NULL_RULE_ABOVE)  # Helper above-null branch.

    # Verify length, non-finite, empty-seed, and undefined-metric guards raise.
    def test_length_and_nan_guards(self):  # Input and metric guards.
        # Build the deterministic toy fixture.
        X, y = _toy_data()  # Toy input arrays.
        # Require a row-count mismatch between X and y to be rejected.
        with self.assertRaises(ValueError):  # Length mismatch guard.
            # Pass labels with one fewer row than features.
            null_oof_distribution(X, y[:-1], seeds=(2026,))  # Mismatched length call.
        # Build a copy with a NaN feature value.
        X_nan = X.copy()  # Mutable toy feature copy.
        # Inject a NaN into one feature cell.
        X_nan[0, 0] = np.nan  # Non-finite feature value.
        # Require non-finite features to be rejected.
        with self.assertRaises(ValueError):  # Feature NaN guard.
            # Pass the NaN-containing toy matrix.
            null_oof_distribution(X_nan, y, seeds=(2026,))  # NaN feature call.
        # Build a float label copy with a NaN label.
        y_nan = y.astype(float)  # Float label copy.
        # Inject a NaN label value.
        y_nan[0] = np.nan  # Non-finite label value.
        # Require non-finite labels to be rejected.
        with self.assertRaises(ValueError):  # Label NaN guard.
            # Pass the NaN-containing toy labels.
            null_oof_distribution(X, y_nan, seeds=(2026,))  # NaN label call.
        # Require a single-class scored label vector to raise instead of returning NaN metrics.
        with self.assertRaises(ValueError):  # Undefined metric guard.
            # Pass all-zero toy labels.
            null_oof_distribution(X, np.zeros_like(y), seeds=(2026,))  # Single-class call.
        # Require an empty seed sequence to be rejected.
        with self.assertRaises(ValueError):  # Empty seeds guard.
            # Pass no seeds.
            null_oof_distribution(X, y, seeds=())  # Empty seed sequence.
        # Require a NaN metric from an underlying metric function to be rejected.
        with mock.patch.object(nullscorer_module, "average_precision_score", return_value=float("nan")), mock.patch.object(nullscorer_module, "roc_auc_score", return_value=0.5):  # NaN PR-AUC metric.
            # Require a ValueError rather than a NaN summary.
            with self.assertRaises(ValueError):  # Metric NaN guard.
                # Run a one-seed toy null distribution with the NaN metric.
                null_oof_distribution(X, y, seeds=(2026,))  # NaN metric call.
