# Purpose: Specify the A3b-3 toy contracts for Audit 1a label-shuffle fits, Model B OOF checks, A6 v2 multi-seed OOF aggregation, isolation, and no-test guards before implementation.
# Inputs: In-memory toy arrays, toy XGBoost classifiers with n_estimators=5, fake builders with fixed scores, and toy window-label lists only; no real data, models, artifacts, or score files are opened.
# Outputs: Unittest pass/fail outcomes for shuffle_fit_check, shuffle_oof_check, and run_isolated.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_shuffle -v
# Used by: A3b-3 red/green verification and the A3 trust-audit runner.

# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use numpy for toy arrays, labels, and deterministic random scores.
import numpy as np  # Standard repository numeric dependency.
# Use the frozen ranking metrics to compute expected toy values.
from sklearn.metrics import average_precision_score, roc_auc_score  # Standard ranking metrics.
# Use a small toy XGBoost classifier for the seeded determinism test.
from xgboost import XGBClassifier  # Repository gradient-boosting dependency.
# Import the A3b-3 helpers under test plus the A6 v2 multi-seed helper; missing symbols are intended RED states before implementation.
from src.audits.trust_audit_shuffle import (  # Load the new shuffle module only.
    multiseed_oof_check,  # Test the A6 v2 Model B multi-seed OOF summary.
    run_isolated,  # Test section 12.4 exception isolation.
    shuffle_fit_check,  # Test section 2 Audit 1a holdout shuffle check.
    shuffle_oof_check,  # Test section 2 Audit 1a Model B OOF check.
)  # Finish importing the shuffle helpers.
# Import the frozen A2b shuffle helper to assert exact seeded label permutations.
from src.audits.trust_audit_guards import shuffled_labels  # Reuse the frozen seed-2026 shuffle.
# Import the frozen time-ordered fold helper used by the Model B OOF routine.
from src.models.model_utils import time_ordered_folds  # Reuse the recorded expanding-fold protocol.
# Import the frozen shuffle status and interpretation rules to compare expected toy outcomes.
from src.audits.trust_audit_core import interpret_multiseed, shuffle_status  # Reuse the section 2 and A6 v2 rules.


# Build a 40-row validation label vector with 8 positives (rate 0.2, limit 0.3).
def _toy_validation_labels():  # Return deterministic toy validation labels.
    # Mark every fifth row as positive so both classes are present.
    return np.array([1 if index % 5 == 0 else 0 for index in range(40)], dtype=int)  # 8 positives in 40 rows.


# Hold fixed validation scores and record the labels passed to fit.
class _FixedScoreBuilder:  # Toy estimator with predictable probabilities.
    # Store the validation scores supplied by a test.
    def __init__(self, scores):  # Build one toy estimator.
        # Copy scores as a flat float array.
        self.scores = np.asarray(scores, dtype=float)  # Fixed positive-class scores.
        # Track the labels the audit passes to fit.
        self.fit_labels = None  # Filled by fit for shuffle assertions.
        # Track fit calls so no-fit guards can be proven.
        self.fit_calls = 0  # Number of fit invocations.

    # Record the shuffled labels without learning anything from the features.
    def fit(self, X, y):  # Toy fit.
        # Copy the fitted labels so later assertions see their exact order.
        self.fit_labels = np.asarray(y, dtype=int).copy()  # Capture fitted labels.
        # Count this fit for guard checks.
        self.fit_calls += 1  # Record one fit call.
        # Return self to mirror sklearn fit chaining.
        return self  # Fitted toy estimator.

    # Return two-column probabilities using the stored validation scores.
    def predict_proba(self, X):  # Toy scoring.
        # Expose positive-class scores as column one.
        return np.column_stack([1.0 - self.scores, self.scores])  # Column one is the positive score.


# Build a toy per-fold estimator whose scores come from the first feature column.
class _ColumnScoreBuilder:  # Toy estimator for OOF fold-slicing checks.
    # Store the shared fit log created by the test.
    def __init__(self, fit_log):  # Build one fold estimator.
        # Keep the log so each fold's training rows and labels are visible.
        self.fit_log = fit_log  # Shared list of (fit_X_column, fitted_y) tuples.

    # Record the fold's rows and shuffled labels.
    def fit(self, X, y):  # Toy fold fit.
        # Record the first feature column and fitted labels for assertions.
        self.fit_log.append((np.asarray(X)[:, 0].copy(), np.asarray(y, dtype=int).copy()))  # Capture fold inputs.
        # Return self for chaining.
        return self  # Fitted fold toy.

    # Return scores taken from the first feature column of the fold rows.
    def predict_proba(self, X):  # Toy fold scoring.
        # Read row scores from the first feature column.
        scores = np.asarray(X)[:, 0]  # Fixed per-row score.
        # Return two columns with scores in the positive-class column.
        return np.column_stack([1.0 - scores, scores])  # Positive column is the row score.


# Hold the Audit 1a holdout label-shuffle tests on toy fixtures.
class ShuffleFitCheckTests(unittest.TestCase):  # Holdout shuffle tests.
    # Verify the same seed twice gives identical toy XGBoost metrics without mutating labels.
    def test_same_seed_twice_with_toy_xgboost_is_deterministic(self):  # Seed determinism test.
        # Build a deterministic 80-row toy matrix.
        rng = np.random.default_rng(11)  # Fixed toy feature generator.
        # Create four toy features.
        X = rng.normal(size=(80, 4)).astype(np.float32)  # Toy feature matrix.
        # Mark every fifth row positive so train and validation have both classes.
        y = np.array([1 if index % 5 == 0 else 0 for index in range(80)], dtype=int)  # Toy labels.
        # Split into toy train and validation windows.
        X_train, X_val = X[:60], X[60:]  # Toy train/validation rows.
        # Split labels with matching rows.
        y_train, y_val = y[:60], y[60:]  # Toy train/validation labels.
        # Keep a copy to prove the shuffle never mutates caller labels.
        y_train_before = y_train.copy()  # Unchanged-label baseline.

        # Build a fresh toy 5-tree XGBoost for each call, mirroring the factory's label-derived weight.
        def build(y_shuffled):  # Return a fresh toy estimator from shuffled labels.
            # Count positives in the shuffled labels.
            positives = int(np.asarray(y_shuffled).sum())  # Toy positive count.
            # Count negatives in the shuffled labels.
            negatives = int(len(y_shuffled) - positives)  # Toy negative count.
            # Compute the label-derived positive weight like the recorded factory.
            scale = (negatives / positives) if positives else 1.0  # Toy scale_pos_weight.
            # Return a deterministic toy gradient-boosted classifier.
            return XGBClassifier(  # Toy 5-tree XGBoost classifier.
                n_estimators=5,  # Small toy tree count required by the test plan.
                max_depth=2,  # Shallow toy trees.
                learning_rate=0.1,  # Fixed toy learning rate.
                subsample=0.9,  # Fixed toy row subsampling.
                colsample_bytree=0.9,  # Fixed toy column subsampling.
                min_child_weight=1,  # Fixed toy leaf weight.
                reg_lambda=1.0,  # Fixed toy L2 penalty.
                scale_pos_weight=float(scale),  # Mirror the factory's label-derived weight.
                objective="binary:logistic",  # Binary probability objective.
                eval_metric="aucpr",  # Recorded ranking metric.
                tree_method="hist",  # Deterministic histogram trees.
                random_state=0,  # Frozen estimator seed.
                n_jobs=1,  # Single-thread determinism for the toy test.
            )  # Finish toy estimator.

        # Run the first seed-2026 shuffle diagnostic.
        first = shuffle_fit_check(build, X_train, y_train, X_val, y_val, seed=2026)  # First toy run.
        # Run the second identical seed-2026 shuffle diagnostic.
        second = shuffle_fit_check(build, X_train, y_train, X_val, y_val, seed=2026)  # Second toy run.
        # Require every reported value to match across the two runs.
        for key in ("pr_auc", "roc_auc", "limit", "rate", "status", "roc_flag", "seed"):  # Compare every reported field.
            # Assert equality for this reported key.
            self.assertEqual(first[key], second[key], msg=key)  # Deterministic repeated result.
        # Require the frozen seed to be reported.
        self.assertEqual(first["seed"], 2026)  # Frozen Audit 1a seed.
        # Require the validation rate to equal positives divided by rows.
        self.assertAlmostEqual(first["rate"], int(y_val.sum()) / len(y_val))  # Toy validation rate.
        # Require the limit to equal 1.5 times the validation rate.
        self.assertAlmostEqual(first["limit"], 1.5 * int(y_val.sum()) / len(y_val))  # Toy 1.5x rate limit.
        # Require the caller's training labels to remain unchanged.
        np.testing.assert_array_equal(y_train, y_train_before)  # No label mutation.

    # Verify a fake builder with perfect validation scores yields FAIL and the ROC flag.
    def test_perfect_val_scores_fail_and_flag_roc(self):  # Perfect-score failure test.
        # Use the 40-row toy validation labels.
        y_val = _toy_validation_labels()  # 40 rows with 8 positives.
        # Build 60 simple training labels.
        y_train = np.array([1 if index % 5 == 0 else 0 for index in range(60)], dtype=int)  # Toy train labels.
        # Build placeholder feature matrices for the fake estimator.
        X_train = np.zeros((60, 2), dtype=np.float32)  # Fake train features.
        # Build placeholder validation features.
        X_val = np.zeros((40, 2), dtype=np.float32)  # Fake validation features.
        # Capture the shuffled labels passed to the builder.
        seen = []  # Builder-observed training labels.

        # Return a fixed-score fake estimator while recording the shuffled labels.
        def build(y_shuffled):  # Fake builder closure.
            # Store a copy of the shuffled labels for permutation assertions.
            seen.append(np.asarray(y_shuffled, dtype=int).copy())  # Record shuffled labels.
            # Return perfect positive scores equal to the unchanged validation labels.
            return _FixedScoreBuilder(y_val.astype(float))  # Perfect validation ranking.

        # Run the shuffle check with perfect validation rankings.
        result = shuffle_fit_check(build, X_train, y_train, X_val, y_val, seed=2026)  # Runner under test.
        # Require FAIL because PR-AUC 1.0 exceeds the 0.3 toy limit.
        self.assertEqual(result["status"], "FAIL")  # Perfect shuffled ranking must fail.
        # Require the reported PR-AUC to equal 1.0.
        self.assertEqual(result["pr_auc"], 1.0)  # Perfect precision-recall AUC.
        # Require the reported ROC-AUC to equal 1.0.
        self.assertEqual(result["roc_auc"], 1.0)  # Perfect ROC-AUC lies above 0.6.
        # Require the descriptive ROC flag from amendment 11.1.
        self.assertEqual(result["roc_flag"], "unexplained deviation")  # Outside [0.4, 0.6].
        # Require the fitted labels to be the exact seed-2026 permutation of train labels.
        np.testing.assert_array_equal(seen[0], shuffled_labels(y_train, 2026))  # Exact seeded shuffle.

    # Verify a fake builder with random validation scores yields PASS and no ROC flag.
    def test_random_scores_pass_without_roc_flag(self):  # Random-score passing test.
        # Use the 40-row toy validation labels.
        y_val = _toy_validation_labels()  # 40 rows with 8 positives.
        # Build 60 simple training labels.
        y_train = np.array([1 if index % 5 == 0 else 0 for index in range(60)], dtype=int)  # Toy train labels.
        # Build placeholder feature matrices for the fake estimator.
        X_train = np.zeros((60, 2), dtype=np.float32)  # Fake train features.
        # Build placeholder validation features.
        X_val = np.zeros((40, 2), dtype=np.float32)  # Fake validation features.
        # Draw deterministic random scores whose toy AP is below the 0.3 limit and ROC is near chance.
        scores = np.random.default_rng(2).random(40)  # Deterministic noise scores.

        # Return a fixed-score fake estimator with the random validation scores.
        def build(y_shuffled):  # Fake builder closure.
            # Return fixed random validation scores.
            return _FixedScoreBuilder(scores)  # Random validation ranking.

        # Run the shuffle check with random validation scores.
        result = shuffle_fit_check(build, X_train, y_train, X_val, y_val, seed=2026)  # Runner under test.
        # Require PASS because the random PR-AUC stays below the 1.5x rate limit.
        self.assertEqual(result["status"], "PASS")  # Random ranking passes the toy limit.
        # Require the reported PR-AUC to match the frozen metric on the toy scores.
        self.assertAlmostEqual(result["pr_auc"], average_precision_score(y_val, scores))  # Reported PR-AUC matches sklearn.
        # Require the reported ROC-AUC to match the frozen metric on the toy scores.
        self.assertAlmostEqual(result["roc_auc"], roc_auc_score(y_val, scores))  # Reported ROC-AUC matches sklearn.
        # Require the reported limit to be 1.5 times the validation rate.
        self.assertAlmostEqual(result["limit"], 1.5 * int(y_val.sum()) / len(y_val))  # Toy limit value.
        # Require no descriptive ROC flag because this toy ROC-AUC stays inside [0.4, 0.6].
        self.assertIsNone(result["roc_flag"])  # No unexplained deviation.

    # Verify an ROC-AUC below 0.4 also sets the descriptive flag.
    def test_low_roc_outside_band_sets_flag(self):  # Low-ROC flag test.
        # Use the 40-row toy validation labels.
        y_val = _toy_validation_labels()  # 40 rows with 8 positives.
        # Build 60 simple training labels.
        y_train = np.array([1 if index % 5 == 0 else 0 for index in range(60)], dtype=int)  # Toy train labels.
        # Build placeholder feature matrices for the fake estimator.
        X_train = np.zeros((60, 2), dtype=np.float32)  # Fake train features.
        # Build placeholder validation features.
        X_val = np.zeros((40, 2), dtype=np.float32)  # Fake validation features.
        # Reverse the perfect labels so the toy ROC-AUC equals 0.0.
        reverse_scores = 1.0 - y_val.astype(float)  # Worst-case reverse ranking.

        # Return a fixed-score fake estimator with reverse validation scores.
        def build(y_shuffled):  # Fake builder closure.
            # Return reverse validation scores.
            return _FixedScoreBuilder(reverse_scores)  # Reverse validation ranking.

        # Run the shuffle check with reverse validation scores.
        result = shuffle_fit_check(build, X_train, y_train, X_val, y_val, seed=2026)  # Runner under test.
        # Require the ROC-AUC to equal 0.0.
        self.assertEqual(result["roc_auc"], 0.0)  # Reverse ranking gives the lowest ROC-AUC.
        # Require the descriptive flag for an ROC-AUC below 0.4.
        self.assertEqual(result["roc_flag"], "unexplained deviation")  # Outside [0.4, 0.6].
        # Require the PR-AUC status to follow the recorded shuffle rule on the reverse scores.
        self.assertEqual(result["status"], shuffle_status(result["pr_auc"], int(y_val.sum()), len(y_val)))  # Status matches core rule.

    # Verify a toy "test" window label raises before any builder call for both OOF and holdout checks.
    def test_test_window_label_raises_before_any_fit(self):  # No-test guard test.
        # Use simple toy arrays.
        y_val = _toy_validation_labels()  # Toy validation labels.
        # Build simple toy training labels.
        y_train = np.zeros(60, dtype=int)  # Toy train labels.
        # Build placeholder feature matrices.
        X_train = np.zeros((60, 1), dtype=np.float32)  # Fake train features.
        # Build placeholder validation features.
        X_val = np.zeros((40, 1), dtype=np.float32)  # Fake validation features.
        # Capture any builder calls to prove the guard fires before fitting.
        fit_builder_calls = []  # Holdout builder call count.

        # Builder that would be called if the no-test guard did not fire first.
        def build(y_shuffled):  # Holdout fake builder.
            # Record that a fit attempt reached the builder.
            fit_builder_calls.append(np.asarray(y_shuffled).copy())  # Record forbidden call.
            # Return a toy estimator if ever reached.
            return _FixedScoreBuilder(np.zeros(40))  # Toy estimator.

        # Require the holdout check to reject a test-window label.
        with self.assertRaises(ValueError):  # Section 5 guard must raise.
            # Pass a window-label list containing the forbidden test label.
            shuffle_fit_check(build, X_train, y_train, X_val, y_val, window_labels=("train", "test"))  # Must refuse.
        # Require no holdout builder call to have occurred.
        self.assertEqual(fit_builder_calls, [])  # Guard fired before any fit.
        # Capture any OOF builder calls to prove the same guard fires there.
        oof_builder_calls = []  # OOF builder call count.

        # Builder that would be called if the OOF guard did not fire first.
        def build_oof(y_fold):  # OOF fake builder.
            # Record that a fit attempt reached the builder.
            oof_builder_calls.append(np.asarray(y_fold).copy())  # Record forbidden call.
            # Return a toy fold estimator if ever reached.
            return _ColumnScoreBuilder([])  # Toy fold estimator.

        # Require the OOF check to reject a test-window label.
        with self.assertRaises(ValueError):  # Section 5 guard must raise.
            # Pass a window-label list containing the forbidden test label.
            shuffle_oof_check(build_oof, np.ones((40, 1)), y_val, window_labels=("test",))  # Must refuse.
        # Require no OOF builder call to have occurred.
        self.assertEqual(oof_builder_calls, [])  # Guard fired before any fold fit.


# Hold the Model B OOF label-shuffle tests on toy fixtures.
class ShuffleOofCheckTests(unittest.TestCase):  # OOF shuffle tests.
    # Verify three folds, dropped NaN initial block, correct scored rows, and unchanged labels on a 40-row toy.
    def test_oof_three_folds_drops_nan_block_and_keeps_labels(self):  # OOF protocol test.
        # Build 40 toy labels with a positive every fourth row.
        y = np.array([1 if index % 4 == 0 else 0 for index in range(40)], dtype=int)  # Toy OOF labels.
        # Keep a copy to prove the caller's labels are not mutated.
        y_before = y.copy()  # Unchanged-label baseline.
        # Draw deterministic toy row scores stored in the first feature column.
        row_scores = np.random.default_rng(4).random(40)  # Deterministic toy scores.
        # Build the two-column toy feature matrix.
        X = np.column_stack([row_scores, np.zeros(40, dtype=float)])  # First column supplies toy scores.
        # Prepare a shared fit log for the fold builders.
        fit_log = []  # Fold-level observed training inputs.

        # Return a fresh toy fold builder that logs each fold's inputs.
        def build(y_fold):  # OOF builder closure.
            # Return a toy estimator that predicts from the first feature column.
            return _ColumnScoreBuilder(fit_log)  # Logging toy fold estimator.

        # Run the seed-2026 OOF shuffle diagnostic on the 40-row toy.
        result = shuffle_oof_check(build, X, y, seed=2026)  # Runner under test.
        # Require the frozen three-fold expanding split.
        expected_folds = time_ordered_folds(40)  # Frozen fold indices for 40 rows.
        # Require the helper to report exactly three folds.
        self.assertEqual(result["folds"], 3)  # Fold count check.
        # Require the frozen splitter to also produce three folds.
        self.assertEqual(len(expected_folds), 3)  # Protocol fold count check.
        # Require one fit per fold.
        self.assertEqual(len(fit_log), 3)  # One toy fit per fold.
        # Collect the fold validation indices that receive OOF scores.
        scored_indices = np.concatenate([valid_index for _, valid_index in expected_folds])  # Scored row indices.
        # Require the unscored initial block to be dropped before metrics.
        self.assertEqual(result["scored_rows"], len(scored_indices))  # Scored row count.
        # Require ten initial rows to remain unscored on a 40-row toy (30 scored).
        self.assertEqual(result["scored_rows"], 30)  # Exact toy scored-row count.
        # Require the scored positives to match unchanged labels on scored rows.
        self.assertEqual(result["positives"], int(y[scored_indices].sum()))  # Positives among scored rows.
        # Require each fold's fitted labels to be the fresh seed-2026 permutation of that fold's train labels.
        for (train_index, _), (logged_x, logged_y) in zip(expected_folds, fit_log):  # Walk folds in order.
            # Require the fold's training rows to be the sliced first feature column.
            np.testing.assert_array_equal(logged_x, X[train_index, 0])  # Fold train slicing check.
            # Require fresh per-fold seed-2026 shuffled labels.
            np.testing.assert_array_equal(logged_y, shuffled_labels(y[train_index], 2026))  # Fold shuffle check.
        # Compute expected PR-AUC on the stored toy scores against unchanged scored labels.
        expected_pr = average_precision_score(y[scored_indices], row_scores[scored_indices])  # Expected toy PR-AUC.
        # Compute expected ROC-AUC on the stored toy scores against unchanged scored labels.
        expected_roc = roc_auc_score(y[scored_indices], row_scores[scored_indices])  # Expected toy ROC-AUC.
        # Require the reported PR-AUC to match the unchanged scored labels.
        self.assertAlmostEqual(result["pr_auc"], expected_pr)  # PR-AUC check.
        # Require the reported ROC-AUC to match the unchanged scored labels.
        self.assertAlmostEqual(result["roc_auc"], expected_roc)  # ROC-AUC check.
        # Require the reported rate to use only scored rows.
        self.assertAlmostEqual(result["rate"], int(y[scored_indices].sum()) / len(scored_indices))  # Scored-row rate.
        # Require the limit to equal 1.5 times the scored-row rate.
        self.assertAlmostEqual(result["limit"], 1.5 * int(y[scored_indices].sum()) / len(scored_indices))  # Scored-row limit.
        # Require the status to match the frozen shuffle rule on scored rows.
        self.assertEqual(result["status"], shuffle_status(expected_pr, int(y[scored_indices].sum()), len(scored_indices)))  # Status check.
        # Require the frozen seed to be reported.
        self.assertEqual(result["seed"], 2026)  # Frozen seed check.
        # Require the caller's labels to remain unchanged.
        np.testing.assert_array_equal(y, y_before)  # No label mutation.


# Hold the A6 v2 Model B multi-seed OOF tests on toy fixtures.
class MultiseedOofCheckTests(unittest.TestCase):  # Multi-seed OOF contract tests.
    # Verify default seeds 2026-2035 reuse the frozen folds and report aggregate statistics.
    def test_default_seeds_report_ten_pr_aucs_median_fraction_and_rule(self):  # Multi-seed shape test.
        # Build 40 toy labels with a positive every fourth row.
        y = np.array([1 if index % 4 == 0 else 0 for index in range(40)], dtype=int)  # Toy OOF labels.
        # Draw deterministic toy row scores stored in the first feature column.
        row_scores = np.random.default_rng(4).random(40)  # Deterministic toy scores.
        # Build the two-column toy feature matrix.
        X = np.column_stack([row_scores, np.zeros(40, dtype=float)])  # First column supplies toy scores.
        # Prepare a shared fit log for the fold builders.
        fit_log = []  # Fold-level observed training inputs.

        # Return a fresh toy fold builder that logs each fold's inputs.
        def build(y_fold):  # OOF builder closure.
            # Return a toy estimator that predicts from the first feature column.
            return _ColumnScoreBuilder(fit_log)  # Logging toy fold estimator.

        # Run the default multi-seed OOF check.
        result = multiseed_oof_check(build, X, y)  # Runner under test.
        # Require the frozen ten-seed sequence in order.
        self.assertEqual(result["seeds"], list(range(2026, 2036)))  # Seeds 2026-2035 inclusive.
        # Require one PR-AUC per seed.
        self.assertEqual(len(result["pr_aucs"]), 10)  # Ten per-seed metrics.
        # Compute the frozen folds once for expected values.
        expected_folds = time_ordered_folds(40)  # Frozen three expanding folds.
        # Collect the scored row indices across folds.
        scored_indices = np.concatenate([valid_index for _, valid_index in expected_folds])  # Scored rows.
        # Compute the expected frozen PR-AUC on the unchanged scored labels.
        expected_pr = average_precision_score(y[scored_indices], row_scores[scored_indices])  # Expected toy PR-AUC.
        # Require every seed's PR-AUC to match the same column-score builder output.
        for value in result["pr_aucs"]:  # Cover all ten seeds.
            # Compare the reported metric with the expected frozen value.
            self.assertAlmostEqual(value, expected_pr)  # Same toy fold scores for every seed.
        # Require the median to be the middle value of the ten PR-AUCs.
        self.assertAlmostEqual(result["median_pr_auc"], float(np.median(result["pr_aucs"])))  # Median check.
        # Require the scored-row rate to use only scored rows.
        self.assertAlmostEqual(result["rate"], int(y[scored_indices].sum()) / len(scored_indices))  # Scored-row rate.
        # Require the limit to be 1.5 times the scored-row fraud rate.
        self.assertAlmostEqual(result["limit"], 1.5 * int(y[scored_indices].sum()) / len(scored_indices))  # Frozen limit.
        # Count expected seeds above the limit from the reported metric values.
        expected_above = sum(1 for value in result["pr_aucs"] if value > result["limit"])  # Strictly above limit.
        # Require the above-limit count to agree with the per-seed PR-AUCs.
        self.assertEqual(result["above_limit"], expected_above)  # Count check.
        # Require the fraction to be the above-limit count divided by ten.
        self.assertAlmostEqual(result["fraction_above_limit"], expected_above / 10)  # Fraction check.
        # Require the frozen interpretation rule outcome for that fraction.
        expected_rule = interpret_multiseed(expected_above / 10)  # Rule outcome check.
        # Compare the reported outcome with the frozen rule.
        self.assertEqual(result["rule_outcome"], expected_rule)  # Rule outcome match.
        # Require the seed-2026 row fields to remain available for existing reporting.
        self.assertEqual(result["seed"], 2026)  # First seed retained.
        # Require one toy fit per seed per fold.
        self.assertEqual(len(fit_log), 30)  # Ten seeds times three folds.
        # Require the first fold of seed 2026 to use the seed-2026 shuffle.
        first_train = expected_folds[0][0]  # First fold training rows.
        # Compare fitted labels for seed 2026.
        np.testing.assert_array_equal(fit_log[0][1], shuffled_labels(y[first_train], 2026))  # Seed-2026 fold shuffle.
        # Require the first fold of the next seed to use a fresh seed-2027 shuffle.
        np.testing.assert_array_equal(fit_log[3][1], shuffled_labels(y[first_train], 2027))  # Seed-2027 fold shuffle.

    # Verify five high and five low seeds yield a 0.50 fraction and the persistent rule outcome.
    def test_five_of_ten_seeds_above_limit_is_persistent(self):  # Multi-seed interpretation integration test.
        # Build 40 toy labels with a positive every fourth row.
        y = np.array([1 if index % 4 == 0 else 0 for index in range(40)], dtype=int)  # Toy OOF labels.
        # Build placeholder features; the fixed-score builder ignores them.
        X = np.zeros((40, 2), dtype=float)  # Placeholder toy features.
        # Compute the frozen fold validation indices for score alignment.
        expected_folds = time_ordered_folds(40)  # Frozen three expanding folds.
        # Track how many fold builders have been created.
        call_log = []  # Builder call counter list.

        # Return a fixed-score estimator that alternates high and low seeds.
        def build(y_fold):  # OOF builder closure.
            # Determine which seed and fold this builder call represents.
            call_index = len(call_log)  # Current call index.
            # Record the call so the next builder advances.
            call_log.append(call_index)  # Advance builder counter.
            # Map the call to its seed index and fold index.
            seed_index, fold_index = divmod(call_index, 3)  # Calls are ordered seed-major.
            # Read the validation rows scored by this fold.
            valid_index = expected_folds[fold_index][1]  # Fold validation rows.
            # Score perfectly for the first five seeds and reverse-score the last five.
            scores = y[valid_index].astype(float) if seed_index < 5 else 1.0 - y[valid_index].astype(float)  # Controlled toy rankings.
            # Return a fixed-score estimator for these validation rows.
            return _FixedScoreBuilder(scores)  # Fold estimator under control.

        # Run the multi-seed check with the controlled builder.
        result = multiseed_oof_check(build, X, y)  # Runner under test.
        # Require the first five PR-AUCs to equal 1.0.
        for value in result["pr_aucs"][:5]:  # High seeds.
            # Compare perfect ranking metric.
            self.assertAlmostEqual(value, 1.0)  # Perfect high seed.
        # Require the last five PR-AUCs to stay below the limit.
        for value in result["pr_aucs"][5:]:  # Low seeds.
            # Compare each reverse ranking to the limit.
            self.assertLess(value, result["limit"])  # Low seed below limit.
        # Require exactly five seeds above the limit.
        self.assertEqual(result["above_limit"], 5)  # Half the seeds exceed the limit.
        # Require a 0.50 fraction above the limit.
        self.assertAlmostEqual(result["fraction_above_limit"], 0.5)  # Fraction check.
        # Require the persistent interpretation rule outcome.
        self.assertEqual(result["rule_outcome"], "persistent, investigate features")  # >= 0.50 rule.

    # Verify a test-window label raises before any multi-seed builder call.
    def test_test_window_label_raises_before_builder_call(self):  # Multi-seed no-test guard test.
        # Build toy labels and features.
        y = np.array([1 if index % 4 == 0 else 0 for index in range(40)], dtype=int)  # Toy labels.
        # Track any builder call to prove the guard fires first.
        calls = []  # Builder call log.

        # Builder that records forbidden calls if ever reached.
        def build(y_fold):  # OOF builder closure.
            # Record the attempted fit.
            calls.append(y_fold)  # Forbidden call marker.
            # Return a toy estimator if reached.
            return _ColumnScoreBuilder([])  # Toy estimator.

        # Require a test-window label to raise ValueError.
        with self.assertRaises(ValueError):  # Section 5 guard.
            # Pass a forbidden test window label.
            multiseed_oof_check(build, np.zeros((40, 1)), y, window_labels=("test",))  # Must refuse.
        # Require no builder call after the guard fires.
        self.assertEqual(calls, [])  # No fold fit attempted.


# Hold the section 12.4 exception-isolation tests.
class RunIsolatedTests(unittest.TestCase):  # Isolation tests.
    # Verify a raised exception becomes INCONCLUSIVE with its class name and is not retried.
    def test_exception_returns_inconclusive_with_class_and_no_retry(self):  # Exception isolation test.
        # Count every call to prove the isolated check is never retried.
        calls = []  # Recorded call arguments.

        # Raise a toy RuntimeError when invoked.
        def boom(*args):  # Failing check function.
            # Record the arguments of this attempt.
            calls.append(args)  # Record one attempt.
            # Raise a toy failure.
            raise RuntimeError("toy failure")  # Toy exception.

        # Run the failing function through the isolation helper.
        result = run_isolated(boom, 1, 2)  # Helper under test.
        # Require the section 12.4 INCONCLUSIVE status.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Exception maps to INCONCLUSIVE.
        # Require the exception class name to be recorded.
        self.assertEqual(result["error_class"], "RuntimeError")  # Class name recorded.
        # Require the exception message to be recorded.
        self.assertIn("toy failure", result["error"])  # Message recorded.
        # Require exactly one attempt because section 6 forbids retrying execution failures.
        self.assertEqual(calls, [(1, 2)])  # No retry.

    # Verify a successful function returns its own result unchanged.
    def test_success_returns_function_result(self):  # Isolation pass-through test.
        # Define a toy check that returns a PASS dictionary.
        def ok(left, right):  # Passing check function.
            # Return a deterministic toy result.
            return {"status": "PASS", "sum": left + right}  # Toy result.

        # Require the helper to return the function result unchanged.
        self.assertEqual(run_isolated(ok, 2, 3), {"status": "PASS", "sum": 5})  # Pass-through check.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run all toy contract tests.
