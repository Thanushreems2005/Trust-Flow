# Purpose: Specify the A3b-4 toy contracts for Audit 3 reference loading, alignment, Model A shortcut fits, and the exploratory Model B OOF mirror.
# Inputs: In-memory toy arrays, temporary toy .npz files under TemporaryDirectory, small pandas frames, and toy XGBoost classifiers with n_estimators=5 only; no real data, models/, or artifacts/ files are opened.
# Outputs: Unittest pass/fail outcomes for reference_from_npz, check_reference_alignment, audit3_model_a, and audit3_model_b_exploratory.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_shortcut -v
# Used by: A3b-4 red/green verification and the A3 trust-audit runner.

# Use unittest to match the repository's existing test style.
import unittest  # Standard-library test framework.
# Use TemporaryDirectory to keep every toy npz under a disposable root.
from tempfile import TemporaryDirectory  # Standard-library temporary directory helper.
# Use Path to create toy npz directories and files under the temporary root.
from pathlib import Path  # Standard-library path wrapper.
# Use numpy for toy arrays, labels, event sequences, and scoring checks.
import numpy as np  # Standard repository numeric dependency.
# Use pandas for small named-column toy frames used by the shortcut checks.
import pandas as pd  # Standard repository dataframe dependency.
# Use average_precision_score to compare reference PR-AUC with the frozen metric.
from sklearn.metrics import average_precision_score  # Frozen ranking metric implementation.
# Use a small toy XGBoost classifier for shortcut fit tests.
from xgboost import XGBClassifier  # Repository gradient-boosting dependency.
# Import the A3b-4 helpers under test; the missing module is the intended RED state.
from src.audits.trust_audit_shortcut import (  # Load the new shortcut module only.
    audit3_model_a,  # Test section 4 and 11.2 Model A shortcut checks.
    audit3_model_b_exploratory,  # Test section 4 exploratory Model B mirror.
    check_reference_alignment,  # Test reference/validation alignment and cross-check.
    reference_from_npz,  # Test the validation-only reference loader.
)  # Finish importing the shortcut helpers.

# Freeze the single allowed relative npz path used by toy reference tests.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Section 5 allowed reference path.
# Freeze the recorded Model A full-model PR-AUC cross-check value.
_RECORDED_PR = 0.5433  # Section 4 recorded full-model validation PR-AUC.
# Freeze the default Model A/B time feature names used by the shortcut checks.
_TIME_COLS = ("hour_of_day", "day_of_week")  # Frozen time-column pair.


# Write one toy npz inside a TemporaryDirectory used as repo_root.
def _write_toy_npz(root, arrays, rel_path=_ALLOWED_NPZ):  # Return the written toy npz path.
    # Build the toy npz path under the temporary repository root.
    target = Path(root) / rel_path  # Join the allowed relative path under the temp root.
    # Create parent directories before writing.
    target.parent.mkdir(parents=True, exist_ok=True)  # Ensure artifacts/policy_study exists.
    # Write only the caller-supplied toy arrays.
    np.savez(target, **arrays)  # Save toy arrays without pickled objects.
    # Return the temporary toy path.
    return target  # Toy archive path for assertions if needed.


# Build a tiny toy builder mirroring the factory's training-label-derived weight.
def _toy_builder():  # Return a toy XGBoost builder that accepts fitted labels.
    # Return a closure so each check receives a fresh estimator.
    def build(y_fit):  # Build one fresh toy estimator from fit labels.
        # Read labels as a flat integer array for the toy positive weight.
        y = np.asarray(y_fit, dtype=int)  # Toy fit labels.
        # Count positives in the toy fit labels.
        positives = int(y.sum())  # Toy positive count.
        # Count negatives in the toy fit labels.
        negatives = int(len(y) - positives)  # Toy negative count.
        # Mirror the factory's label-derived positive weight without inventing a new setting.
        scale = (negatives / positives) if positives else 1.0  # Toy scale_pos_weight.
        # Return a deterministic five-tree toy XGBoost classifier.
        return XGBClassifier(  # Toy 5-tree XGBoost classifier.
            n_estimators=5,  # Small toy tree count required by the test plan.
            max_depth=2,  # Shallow toy trees.
            learning_rate=0.1,  # Fixed toy learning rate.
            subsample=1.0,  # Full toy row subsampling for deterministic checks.
            colsample_bytree=1.0,  # Full toy column subsampling for deterministic checks.
            min_child_weight=1,  # Fixed toy leaf weight.
            reg_lambda=1.0,  # Fixed toy L2 penalty.
            scale_pos_weight=float(scale),  # Mirror the factory's label-derived weight.
            objective="binary:logistic",  # Binary probability objective.
            eval_metric="aucpr",  # Recorded ranking metric.
            tree_method="hist",  # Deterministic histogram trees.
            random_state=0,  # Frozen estimator seed.
            n_jobs=1,  # Single-thread determinism for the toy test.
        )  # Finish toy estimator.
    # Return the toy builder closure.
    return build  # Callable passed to the shortcut functions.


# Build a small frame in which the label is driven by a non-time signal, not time columns.
def _time_irrelevant_frame():  # Return a 120-row frame and labels.
    # Use a fixed toy generator so results are deterministic.
    rng = np.random.default_rng(3)  # Fixed toy feature generator.
    # Create 120 toy rows for a small train/validation split.
    n_rows = 120  # Toy row count.
    # Build the toy frame with time columns and one informative non-time signal.
    frame = pd.DataFrame(  # Small toy feature frame.
        {  # Toy columns.
            "hour_of_day": rng.integers(0, 24, n_rows).astype(float),  # Toy time column.
            "day_of_week": rng.integers(0, 7, n_rows).astype(float),  # Toy time column.
            "signal": rng.normal(size=n_rows),  # Informative non-time signal.
            "noise": rng.normal(size=n_rows),  # Noise column.
        }  # Finish toy columns.
    )  # Finish toy frame.
    # Pick the 85th-percentile signal threshold so the toy validation contains positives.
    threshold = np.quantile(frame["signal"], 0.85)  # Fixed toy signal threshold.
    # Label positive rows by the non-time signal only.
    labels = (frame["signal"].to_numpy() > threshold).astype(int)  # Labels ignore time columns.
    # Return the toy frame and labels.
    return frame, labels  # Toy data pair.


# Build a small frame in which the label is driven by hour_of_day, a time shortcut.
def _hour_driven_frame():  # Return a 120-row frame and labels.
    # Use a different fixed toy generator for the shortcut scenario.
    rng = np.random.default_rng(5)  # Fixed toy feature generator.
    # Create 120 toy rows for a small train/validation split.
    n_rows = 120  # Toy row count.
    # Build the toy frame with time columns and unrelated non-time columns.
    frame = pd.DataFrame(  # Small toy feature frame.
        {  # Toy columns.
            "hour_of_day": rng.integers(0, 24, n_rows).astype(float),  # Shortcut-driving hour column.
            "day_of_week": rng.integers(0, 7, n_rows).astype(float),  # Toy day column.
            "signal": rng.normal(size=n_rows),  # Unrelated non-time signal.
            "noise": rng.normal(size=n_rows),  # Noise column.
        }  # Finish toy columns.
    )  # Finish toy frame.
    # Label rows by a late-hour rule so the time-only model can score perfectly.
    labels = (frame["hour_of_day"].to_numpy() >= 21).astype(int)  # Hour-driven shortcut labels.
    # Return the toy frame and labels.
    return frame, labels  # Toy data pair.


# Split a 120-row toy frame and label vector into 80 train and 40 validation rows.
def _split_toy(frame, labels):  # Return train/validation frames and labels.
    # Slice the first 80 rows as the toy training window.
    X_train = frame.iloc[:80].reset_index(drop=True)  # Toy training features.
    # Slice the last 40 rows as the toy validation window.
    X_val = frame.iloc[80:].reset_index(drop=True)  # Toy validation features.
    # Slice matching training labels without reordering.
    y_train = labels[:80]  # Toy training labels.
    # Slice matching validation labels without reordering.
    y_val = labels[80:]  # Toy validation labels.
    # Return all four windows.
    return X_train, y_train, X_val, y_val  # Train/validation split.


# Hold the Audit 3 reference npz loader and alignment tests on temporary toy files.
class ShortcutReferenceTests(unittest.TestCase):  # Reference loading/alignment tests.
    # Verify a valid validation-only toy npz returns metrics and arrays.
    def test_good_npz_returns_reference_metrics(self):  # Good reference test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Define event sequences, validation steps, labels, and scores with both classes.
            event_sequence = np.array([503, 501, 504, 502], dtype=int)  # Toy event sequence.
            # Keep all steps within the frozen validation range.
            step = np.array([503, 501, 504, 502], dtype=int)  # All in 501-620.
            # Include two positives and two negatives.
            label = np.array([1, 0, 1, 0], dtype=int)  # Toy validation labels.
            # Give scores with imperfect but finite ranking.
            score = np.array([0.8, 0.1, 0.4, 0.3], dtype=float)  # Toy validation scores.
            # Write the allowed toy npz under the temporary root.
            _write_toy_npz(root, {"event_sequence": event_sequence, "step": step, "label": label, "score": score})  # Write toy reference.
            # Load it through the function under test.
            ref = reference_from_npz(root, _ALLOWED_NPZ)  # Loader under test.
            # Require the loader to succeed rather than return INCONCLUSIVE.
            self.assertEqual(ref["status"], "PASS")  # Good reference is usable.
            # Require the frozen average_precision_score metric on toy arrays.
            self.assertAlmostEqual(ref["pr_auc"], average_precision_score(label, score))  # PR-AUC matches metric.
            # Require the reported row count to equal the toy array length.
            self.assertEqual(ref["rows"], 4)  # Toy row count.
            # Require the reported positive count to equal the toy label sum.
            self.assertEqual(ref["positives"], 2)  # Toy positive count.
            # Require the loaded arrays to be returned unchanged.
            np.testing.assert_array_equal(ref["event_sequence"], event_sequence)  # Event sequence preserved.
            # Require the loaded labels to be returned unchanged.
            np.testing.assert_array_equal(ref["label"], label)  # Labels preserved.

    # Verify any other relative npz path raises ValueError before any load.
    def test_wrong_relative_path_raises_value_error(self):  # Path guard test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Require the section 5 allowlist guard to reject a test-score path.
            with self.assertRaises(ValueError):  # Wrong path must raise, not return INCONCLUSIVE.
                # Supply a forbidden relative npz name.
                reference_from_npz(root, "artifacts/policy_study/test_scores_model_a_xgboost.npz")  # Must be rejected.

    # Verify a toy row with step 700 returns INCONCLUSIVE with a test-window reason.
    def test_step_700_returns_inconclusive_with_reason(self):  # Test-step guard test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Write an otherwise valid toy npz containing one forbidden test-window step.
            _write_toy_npz(  # Write the toy archive.
                root,  # Temporary repository root.
                {  # Toy arrays.
                    "event_sequence": np.array([501, 700], dtype=int),  # One validation and one test event.
                    "step": np.array([501, 700], dtype=int),  # Step 700 is in the test window.
                    "label": np.array([0, 1], dtype=int),  # Toy labels.
                    "score": np.array([0.2, 0.8], dtype=float),  # Toy scores.
                },  # Finish toy arrays.
            )  # Finish writing toy npz.
            # Load the invalid toy reference through the function under test.
            result = reference_from_npz(root, _ALLOWED_NPZ)  # Loader must refuse the test step as INCONCLUSIVE.
            # Require INCONCLUSIVE rather than a crash or metric.
            self.assertEqual(result["status"], "INCONCLUSIVE")  # Guard returns INCONCLUSIVE.
            # Require a reason naming the test-window step.
            self.assertIn("test", result["reason"].lower())  # Reason identifies test window.
            # Require no performance metric to be computed and returned for the forbidden row.
            self.assertNotIn("pr_auc", result)  # No audit metric from test rows.

    # Verify a missing required npz array returns INCONCLUSIVE with a reason.
    def test_missing_array_returns_inconclusive(self):  # Missing-key guard test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Write toy arrays but omit the required score array.
            _write_toy_npz(  # Write the incomplete toy archive.
                root,  # Temporary repository root.
                {  # Toy arrays missing score.
                    "event_sequence": np.array([501, 502], dtype=int),  # Toy events.
                    "step": np.array([501, 502], dtype=int),  # Valid toy validation steps.
                    "label": np.array([0, 1], dtype=int),  # Toy labels.
                },  # Finish incomplete arrays.
            )  # Finish writing toy npz.
            # Load the incomplete toy reference through the function under test.
            result = reference_from_npz(root, _ALLOWED_NPZ)  # Loader must report missing score.
            # Require INCONCLUSIVE rather than an uncaught KeyError.
            self.assertEqual(result["status"], "INCONCLUSIVE")  # Missing key is INCONCLUSIVE.
            # Require the reason to name the missing array.
            self.assertIn("score", result["reason"])  # Reason names missing score.

    # Verify aligned reference and validation arrays return a descriptive cross-check.
    def test_alignment_sorts_and_returns_recorded_cross_check(self):  # Alignment success test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Define toy reference arrays in one event order.
            ref_events = np.array([501, 502, 503], dtype=int)  # Reference event order.
            # Give labels keyed by event sequence.
            ref_labels = np.array([1, 0, 1], dtype=int)  # Reference labels.
            # Give scores in the same event order.
            ref_scores = np.array([0.9, 0.2, 0.6], dtype=float)  # Reference scores.
            # Write and load the toy reference.
            _write_toy_npz(root, {"event_sequence": ref_events, "step": ref_events, "label": ref_labels, "score": ref_scores})  # Write toy reference.
            # Obtain the reference dictionary under test.
            ref = reference_from_npz(root, _ALLOWED_NPZ)  # Loader under test.
            # Supply the same events in a different validation order.
            val_events = np.array([503, 501, 502], dtype=int)  # Validation event order differs.
            # Supply validation labels in matching validation order.
            val_labels = np.array([1, 1, 0], dtype=int)  # Labels align after sorting by event.
            # Check alignment with the recorded cross-check passed explicitly as an argument.
            aligned = check_reference_alignment(ref, val_events, val_labels, recorded_pr=0.5)  # Alignment under test.
            # Require alignment to succeed.
            self.assertEqual(aligned["status"], "PASS")  # Matching rows and labels align.
            # Require the cross-check to use the caller-supplied recorded value, not a hidden constant.
            self.assertAlmostEqual(aligned["cross_check"], abs(ref["pr_auc"] - 0.5))  # Descriptive cross-check.

    # Verify an alignment mismatch returns INCONCLUSIVE with a reason.
    def test_alignment_mismatch_returns_inconclusive(self):  # Alignment mismatch test.
        # Create a disposable repository root.
        with TemporaryDirectory() as root:  # Temporary toy repository root.
            # Define toy reference arrays.
            events = np.array([501, 502, 503], dtype=int)  # Toy events.
            # Define toy labels.
            labels = np.array([1, 0, 1], dtype=int)  # Toy labels.
            # Define toy scores.
            scores = np.array([0.9, 0.2, 0.6], dtype=float)  # Toy scores.
            # Write and load the toy reference.
            _write_toy_npz(root, {"event_sequence": events, "step": events, "label": labels, "score": scores})  # Write toy reference.
            # Obtain the reference dictionary under test.
            ref = reference_from_npz(root, _ALLOWED_NPZ)  # Loader under test.
            # Flip one validation label so labels cannot align after sorting.
            mismatched = check_reference_alignment(ref, events, np.array([0, 0, 1], dtype=int))  # Label mismatch.
            # Require INCONCLUSIVE for mismatched labels.
            self.assertEqual(mismatched["status"], "INCONCLUSIVE")  # Label mismatch cannot pass.
            # Require a non-empty reason for the mismatch.
            self.assertTrue(mismatched["reason"])  # Reason is reported.
            # Truncate the validation rows so row counts cannot match.
            short = check_reference_alignment(ref, events[:2], labels[:2])  # Row-count mismatch.
            # Require INCONCLUSIVE for mismatched row counts.
            self.assertEqual(short["status"], "INCONCLUSIVE")  # Row mismatch cannot pass.
            # Require a non-empty reason for the row mismatch.
            self.assertTrue(short["reason"])  # Reason is reported.


# Hold the Audit 3 Model A toy fit tests.
class Audit3ModelATests(unittest.TestCase):  # Model A shortcut tests.
    # Verify irrelevant time columns make both required Model A checks pass.
    def test_time_columns_irrelevant_passes_both(self):  # Required PASS scenario.
        # Build the time-irrelevant toy frame and labels.
        frame, labels = _time_irrelevant_frame()  # Time columns carry no label signal.
        # Split into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(frame, labels)  # Toy train/validation split.
        # Run the required Audit 3 Model A checks with the full-feature toy reference.
        result = audit3_model_a(_toy_builder(), X_train, y_train, X_val, y_val, reference_pr=1.0)  # Required checks under test.
        # Require the no-time check to pass because the signal remains without time columns.
        self.assertEqual(result["no_time_status"], "PASS")  # No-time drop is within 0.20.
        # Require the time-only check to pass because hour/day alone rank poorly.
        self.assertEqual(result["time_only_status"], "PASS")  # Time-only PR-AUC is under 2x rate.
        # Require the aggregate required status to pass.
        self.assertEqual(result["status"], "PASS")  # Both required checks passed.

    # Verify an hour_of_day-driven label fails both required Model A checks.
    def test_hour_driven_label_fails_both(self):  # Required FAIL scenario.
        # Build the hour-driven toy frame and labels.
        frame, labels = _hour_driven_frame()  # Time column drives the label.
        # Split into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(frame, labels)  # Toy train/validation split.
        # Run the required Audit 3 Model A checks with the full-feature toy reference.
        result = audit3_model_a(_toy_builder(), X_train, y_train, X_val, y_val, reference_pr=1.0)  # Required checks under test.
        # Require the no-time check to fail because removing time destroys predictive signal.
        self.assertEqual(result["no_time_status"], "FAIL")  # Relative drop exceeds 0.20.
        # Require the time-only check to fail because hour alone predicts the label too well.
        self.assertEqual(result["time_only_status"], "FAIL")  # Time-only PR-AUC exceeds 2x rate.
        # Require the aggregate required status to fail when either required check fails.
        self.assertEqual(result["status"], "FAIL")  # Any required failure makes overall FAIL.
        # Require the relative drop to exceed the 0.20 section 4 limit.
        self.assertGreater(result["relative_drop"], 0.20)  # Report the raw relative drop.

    # Verify a control gap above 0.05 makes the no-time check INCONCLUSIVE.
    def test_control_gap_above_005_makes_no_time_inconclusive(self):  # Section 11.2 gap test.
        # Build the time-irrelevant toy frame so the full-feature control scores well.
        frame, labels = _time_irrelevant_frame()  # Toy frame with a stable signal.
        # Split into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(frame, labels)  # Toy train/validation split.
        # Pass a deliberately wrong reference PR-AUC far from the toy control score.
        result = audit3_model_a(_toy_builder(), X_train, y_train, X_val, y_val, reference_pr=0.5)  # Control gap exceeds 0.05.
        # Require the no-time check to become INCONCLUSIVE under amendment 11.2.
        self.assertEqual(result["no_time_status"], "INCONCLUSIVE")  # Control gap overrides drop judgment.
        # Require the time-only check to remain independently evaluable and pass.
        self.assertEqual(result["time_only_status"], "PASS")  # Time-only rule is unaffected.
        # Require the aggregate required status to be INCONCLUSIVE when no check failed.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Required status follows aggregation.
        # Require the reported control gap to exceed the frozen 0.05 tolerance.
        self.assertGreater(result["control_gap"], 0.05)  # Report the raw control gap.

    # Verify a missing time column returns INCONCLUSIVE with a reason before fitting.
    def test_missing_time_column_returns_inconclusive_with_reason(self):  # Missing time-column guard test.
        # Build the time-irrelevant toy frame and labels.
        frame, labels = _time_irrelevant_frame()  # Toy frame before dropping a time column.
        # Drop hour_of_day from both feature windows so the requested time column is absent.
        trimmed = frame.drop(columns=["hour_of_day"])  # Missing one required time column.
        # Split into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(trimmed, labels)  # Toy split without hour_of_day.
        # Track builder calls so the test proves the guard fires before any fit.
        builder_calls = []  # Requested builder invocations.

        # Wrap the toy builder to count any call.
        def build(y_fit):  # Counting toy builder.
            # Record one attempted build.
            builder_calls.append(np.asarray(y_fit).copy())  # Count attempted fit preparation.
            # Return the ordinary toy estimator if reached.
            return _toy_builder()(y_fit)  # Unreachable when the guard works.

        # Run the required checks with a missing hour_of_day column.
        result = audit3_model_a(build, X_train, y_train, X_val, y_val, reference_pr=1.0)  # Missing column must be INCONCLUSIVE.
        # Require INCONCLUSIVE rather than an uncaught KeyError.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Missing time column cannot pass.
        # Require the reason to name the missing time column.
        self.assertIn("hour_of_day", result["reason"])  # Reason names missing column.
        # Require no fit to have been attempted after the failed column check.
        self.assertEqual(builder_calls, [])  # Guard fires before any fit.

    # Verify a fit exception becomes INCONCLUSIVE through run_isolated.
    def test_fit_exception_becomes_inconclusive_via_run_isolated(self):  # Section 12.4 isolation test.
        # Define a toy estimator whose fit always raises a distinctive exception.
        class _RaisingEstimator:  # Toy estimator for exception isolation.
            # Raise on fit so the isolated helper must catch it.
            def fit(self, X, y):  # Toy fit failure.
                # Raise a toy RuntimeError with a distinctive message.
                raise RuntimeError("toy fit failure")  # Simulated execution failure.

            # Provide the scoring method signature even though fit never succeeds.
            def predict_proba(self, X):  # Toy scoring signature.
                # Return two-column probabilities if scoring were ever reached.
                return np.column_stack([np.ones(len(X)), np.zeros(len(X))])  # Unreachable toy output.

        # Return a fresh raising estimator on every builder call.
        def build(y_fit):  # Raising toy builder.
            # Ignore labels and return the raising toy estimator.
            return _RaisingEstimator()  # Each isolated fit raises.

        # Build the time-irrelevant toy frame and split it.
        frame, labels = _time_irrelevant_frame()  # Toy frame.
        # Split into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(frame, labels)  # Toy split.
        # Run the required checks and require isolation rather than a crash.
        result = audit3_model_a(build, X_train, y_train, X_val, y_val, reference_pr=1.0)  # Exception must be isolated.
        # Require the required status to be INCONCLUSIVE.
        self.assertEqual(result["status"], "INCONCLUSIVE")  # Fit exceptions cannot pass or fail the rule.
        # Require the exception class and message to be recorded in the reason.
        self.assertIn("RuntimeError", result["reason"])  # Exception class recorded.
        # Require the toy failure message to be preserved.
        self.assertIn("toy fit failure", result["reason"])  # Exception message recorded.


# Hold the Audit 3 exploratory Model B toy fit tests.
class Audit3ModelBExploratoryTests(unittest.TestCase):  # Model B exploratory mirror tests.
    # Verify an exploratory FAIL is labelled exploratory and never changes required PASS.
    def test_exploratory_fail_does_not_change_required_pass(self):  # Exploratory independence test.
        # Build the required PASS scenario on the time-irrelevant frame.
        pass_frame, pass_labels = _time_irrelevant_frame()  # Time columns irrelevant.
        # Split the required frame into toy train and validation windows.
        X_train, y_train, X_val, y_val = _split_toy(pass_frame, pass_labels)  # Required toy split.
        # Compute the required Audit 3 status first.
        required = audit3_model_a(_toy_builder(), X_train, y_train, X_val, y_val, reference_pr=1.0)  # Required checks under test.
        # Require the required result to pass before running the exploratory mirror.
        self.assertEqual(required["status"], "PASS")  # Required checks pass.
        # Build the hour-driven frame so the exploratory time-only OOF check fails.
        shortcut_frame, shortcut_labels = _hour_driven_frame()  # Time column drives labels.
        # Run the exploratory Model B OOF mirror without any shuffling.
        exploratory = audit3_model_b_exploratory(_toy_builder(), shortcut_frame, shortcut_labels, reference_pr=1.0)  # Exploratory mirror under test.
        # Require the exploratory flag to be explicit.
        self.assertIs(exploratory["exploratory"], True)  # Result is labelled exploratory.
        # Require the exploratory time-only check to fail on the hour-driven label.
        self.assertEqual(exploratory["time_only_status"], "FAIL")  # OOF time-only exceeds 2x rate.
        # Require the exploratory own status to report the failure.
        self.assertEqual(exploratory["status"], "FAIL")  # Exploratory status is independent.
        # Require the previously computed required status to remain PASS.
        self.assertEqual(required["status"], "PASS")  # Exploratory failure does not change required status.


# Run the tests when this module is executed directly.
if __name__ == "__main__":  # Direct-execution guard.
    # Start the standard unittest runner.
    unittest.main()  # Run all toy contract tests.
