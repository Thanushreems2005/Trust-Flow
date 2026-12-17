# Purpose: Define the failing-first contract for the P2 threshold-policy strategies.
# Inputs: Tiny in-memory step, score, label, and window-label arrays only; no score file, data file, or model is read.
# Outputs: Unittest pass/fail results for S1-S4, history minimums, causality, metrics, tiers, and window selection.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_strategies -v
# Used by: the P2 implementation in src/policy/strategies.py and the P3-P5 policy rounds.

# Use the repository's unittest style so the file runs under the existing suite command.
import unittest

# Build toy streams and labels without reading any saved artefact.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.policy.strategies import (
    # Assign ALLOW, VERIFY, and HOLD tiers.
    assign_tiers,
    # Compute causal S2 thresholds from past scores only.
    alert_budget_thresholds,
    # Count 24-step blocks with no alert.
    count_zero_alert_blocks,
    # Compute S3 thresholds from delayed labels at block starts.
    delayed_recalibration_thresholds,
    # Pick the oracle threshold closest to the target precision.
    oracle_threshold,
    # Compute precision at one threshold, including the zero-alert NaN rule.
    precision_at_threshold,
    # Convert a possibly NaN precision into the primary gap.
    primary_gap,
    # Build the frozen 1,000-quantile S3 candidate set.
    quantile_candidates,
    # Select rows by their stored window label.
    rows_in_window,
    # Flag scores at or above a fixed threshold.
    static_flags,
)


# Build a stationary toy stream with a fixed number of rows per step.
def _stationary_stream(n_steps=60, rows_per_step=100, seed=2026):
    # Seed the generator so every test run sees the same stream.
    rng = np.random.default_rng(seed)
    # Repeat each step number for its rows.
    steps = np.repeat(np.arange(1, n_steps + 1, dtype=np.int64), rows_per_step)
    # Draw uniform scores in [0, 1).
    scores = rng.random(steps.size)
    # Return the aligned arrays.
    return steps, scores


# Build a toy stream that shifts upward partway through.
def _shifted_stream(n_steps=80, rows_per_step=100, shift_at=40, shift=10.0, seed=7):
    # Seed the generator so the shifted stream is reproducible.
    rng = np.random.default_rng(seed)
    # Repeat each step number for its rows.
    steps = np.repeat(np.arange(1, n_steps + 1, dtype=np.int64), rows_per_step)
    # Draw uniform scores in [0, 1).
    scores = rng.random(steps.size)
    # Add a constant offset after the drift point.
    scores = scores + np.where(steps >= shift_at, shift, 0.0)
    # Return the aligned arrays.
    return steps, scores


# Cover S1, the static frozen threshold.
class StaticPolicyTests(unittest.TestCase):
    # Require the exact at-or-above comparison.
    def test_flags_scores_at_or_above_the_frozen_threshold(self):
        # Build three scores around the threshold.
        scores = np.array([0.4, 0.5, 0.6])
        # Apply the frozen threshold.
        flags = static_flags(scores, 0.5)
        # Require the equality row to count as an alert.
        self.assertEqual(flags.tolist(), [False, True, True])


# Cover S2, the causal alert-budget policy.
class AlertBudgetTests(unittest.TestCase):
    # Require an earlier threshold to be independent of a future score.
    def test_s2_thresholds_are_causal(self):
        # Build a stationary stream with 100 rows per step.
        steps, scores = _stationary_stream()
        # Copy the scores so the future change cannot mutate the baseline.
        changed = scores.copy()
        # Move one late score far above the stream.
        changed[steps == 55] = 999.0
        # Compute thresholds from the unchanged stream.
        baseline = alert_budget_thresholds(
            steps, scores, budget=0.2, w=24, frozen_threshold=0.5
        )
        # Compute thresholds from the stream with the changed future score.
        perturbed = alert_budget_thresholds(
            steps, changed, budget=0.2, w=24, frozen_threshold=0.5
        )
        # Require every step up to the changed step to keep the same threshold.
        self.assertTrue(
            np.array_equal(baseline[steps <= 55], perturbed[steps <= 55])
        )

    # Require the frozen threshold while the past pool is below 500 rows.
    def test_s2_uses_frozen_threshold_below_500_past_rows(self):
        # Build a stationary stream with 100 rows per step.
        steps, scores = _stationary_stream()
        # Compute thresholds with the frozen value 0.42.
        thresholds = alert_budget_thresholds(
            steps, scores, budget=0.2, w=24, frozen_threshold=0.42
        )
        # Require the first five steps (0-400 past rows) to stay frozen.
        self.assertTrue(np.all(thresholds[steps <= 5] == 0.42))
        # Require the sixth step (500 past rows) to leave the frozen value.
        self.assertFalse(np.all(thresholds[steps == 6] == 0.42))

    # Require the alert rate to return near budget after a score shift.
    def test_s2_keeps_alert_rate_near_budget_after_shift(self):
        # Build a stream that shifts up at step 40.
        steps, scores = _shifted_stream()
        # Compute causal thresholds with a 24-step window.
        thresholds = alert_budget_thresholds(
            steps, scores, budget=0.1, w=24, frozen_threshold=0.5
        )
        # Flag rows at or above their own step threshold.
        flags = scores >= thresholds
        # Measure the rate after the window has adapted to the shift.
        late = steps >= 65
        # Compute the observed late alert rate.
        rate = float(flags[late].mean())
        # Require the rate to stay near the 0.10 budget.
        self.assertLessEqual(abs(rate - 0.1), 0.03)

    # Require the S2 trailing pool to cover exactly the W past steps.
    def test_s2_window_includes_step_minus_w_and_excludes_step_minus_w_minus_1(self):
        # Put 500 high scores at step 75 (step - 25) and 500 low scores at step 76 (step - 24).
        steps = np.concatenate(
            [np.full(500, 75, dtype=np.int64), np.full(500, 76, dtype=np.int64), np.full(10, 100, dtype=np.int64)]
        )
        # Make the outside high scores 0.9 and the inside low scores 0.1.
        scores = np.concatenate(
            [np.full(500, 0.9), np.full(500, 0.1), np.full(10, 0.5)]
        )
        # Compute thresholds at step 100 with W = 24.
        thresholds = alert_budget_thresholds(
            steps, scores, budget=0.1, w=24, frozen_threshold=0.42
        )
        # Read the step-100 threshold.
        threshold = float(thresholds[steps == 100][0])
        # Require the step-24 rows to count as the 500-row history and the step-25 rows to stay outside.
        self.assertAlmostEqual(threshold, 0.1)


# Cover S3, the delayed-recalibration policy.
class DelayedRecalibrationTests(unittest.TestCase):
    # Build a 72-step stream with labels that the delay can gate.
    def _labelled_stream(self):
        # Build a stationary stream.
        steps, scores = _stationary_stream(n_steps=72)
        # Seed a separate generator for labels.
        rng = np.random.default_rng(11)
        # Draw a ten-percent positive rate.
        labels = (rng.random(steps.size) < 0.10).astype(np.int64)
        # Return the aligned arrays.
        return steps, scores, labels

    # Require labels newer than the delay to be ignored.
    def test_s3_ignores_labels_newer_than_delay(self):
        # Build the labelled stream.
        steps, scores, labels = self._labelled_stream()
        # Copy the labels so the future change cannot mutate the baseline.
        changed = labels.copy()
        # Flip every label that arrives after the first block's cutoff.
        changed[steps > 25] = 1 - changed[steps > 25]
        # Compute thresholds from the unchanged labels.
        baseline = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            delay=24,
            target_precision=0.5,
            frozen_threshold=0.5,
            block_size=24,
        )
        # Compute thresholds from the labels with the late flips.
        perturbed = delayed_recalibration_thresholds(
            steps,
            changed,
            scores,
            delay=24,
            target_precision=0.5,
            frozen_threshold=0.5,
            block_size=24,
        )
        # Require every threshold to be unchanged because no block can see those labels.
        self.assertTrue(np.array_equal(baseline, perturbed))

    # Require the frozen threshold when the pool has fewer than 20 positives.
    def test_s3_uses_frozen_threshold_below_20_positives(self):
        # Put 600 rows in step 1 and 24 rows in each later step.
        steps = np.concatenate(
            [np.ones(600, dtype=np.int64), np.repeat(np.arange(2, 25, dtype=np.int64), 25)]
        )
        # Give the stream a constant score so only the label count matters.
        scores = np.linspace(0.0, 1.0, steps.size)
        # Put ten positives in step 1 and none later.
        labels = np.zeros(steps.size, dtype=np.int64)
        # Mark the first ten rows as positives.
        labels[:10] = 1
        # Compute thresholds with a zero delay.
        thresholds = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            delay=0,
            target_precision=0.5,
            frozen_threshold=0.42,
            block_size=24,
        )
        # Require the whole first block to stay at the frozen threshold.
        self.assertTrue(np.all(thresholds == 0.42))

    # Require exactly 1,000 sorted quantile candidates.
    def test_quantile_candidates_has_1000_values(self):
        # Build a continuous toy score pool.
        scores = np.linspace(0.0, 1.0, 5000)
        # Build the candidate set.
        candidates = quantile_candidates(scores, n_candidates=1000)
        # Require the fixed candidate count.
        self.assertEqual(len(candidates), 1000)
        # Require ascending order for deterministic tie handling.
        self.assertTrue(np.all(np.diff(candidates) >= 0))
        # Require every candidate to stay inside the observed score range.
        self.assertGreaterEqual(float(candidates.min()), 0.0)
        self.assertLessEqual(float(candidates.max()), 1.0)

    # Require S3 to choose from the quantile candidates of the labelled pool.
    def test_s3_threshold_is_one_of_the_quantile_candidates(self):
        # Build the labelled stream.
        steps, scores, labels = self._labelled_stream()
        # Compute thresholds with a zero delay.
        thresholds = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            delay=0,
            # Lowered from 0.5 because 0.5 is unreachable on this toy stream and would trigger the frozen-threshold rule, covered by its own test.
            target_precision=0.15,
            frozen_threshold=0.5,
            block_size=24,
        )
        # Read the block-start threshold for the second block.
        threshold = float(thresholds[steps == 25][0])
        # Read the labelled pool available at that block start.
        pool = steps <= 25
        # Build the candidate set from that pool.
        candidates = quantile_candidates(scores[pool], n_candidates=1000)
        # Require the chosen threshold to come from the candidate set.
        self.assertTrue(bool(np.isclose(candidates, threshold).any()))

    # Require the threshold to change only at 24-step block starts.
    def test_s3_recomputes_only_at_block_starts(self):
        # Build a 48-step stream with 100 rows per step.
        steps, scores = _stationary_stream(n_steps=48)
        # Seed a separate generator for labels.
        rng = np.random.default_rng(13)
        # Draw a ten-percent positive rate.
        labels = (rng.random(steps.size) < 0.10).astype(np.int64)
        # Compute thresholds with a zero delay.
        thresholds = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            delay=0,
            target_precision=0.5,
            frozen_threshold=0.5,
            block_size=24,
        )
        # Require one constant threshold in the first 24-step block.
        self.assertEqual(len(np.unique(thresholds[steps <= 24])), 1)
        # Require one constant threshold in the second 24-step block.
        self.assertEqual(len(np.unique(thresholds[(steps >= 25) & (steps <= 48)])), 1)

    # Require the frozen threshold when no quantile candidate reaches the target precision.
    def test_s3_uses_frozen_threshold_when_no_candidate_reaches_target(self):
        # Put 600 rows in the first block with 30 positives.
        steps = np.ones(600, dtype=np.int64)
        # Give every row the same score so every candidate has precision 0.05.
        scores = np.full(600, 0.5)
        # Mark the first 30 rows as the only positives.
        labels = np.zeros(600, dtype=np.int64)
        # Set the 30 positives.
        labels[:30] = 1
        # Compute thresholds with a target precision no candidate can reach.
        thresholds = delayed_recalibration_thresholds(
            steps,
            labels,
            scores,
            delay=0,
            target_precision=0.9,
            frozen_threshold=0.42,
            block_size=24,
        )
        # Require the whole block to fall back to the frozen threshold.
        self.assertTrue(np.all(thresholds == 0.42))


# Cover S4, the oracle bound.
class OracleTests(unittest.TestCase):
    # Require the closest-precision threshold with the recall tie-break.
    def test_oracle_picks_closest_precision_then_higher_recall(self):
        # Build four scores with mixed labels.
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        # Make the 0.1 and 0.3 thresholds both reach precision 0.5.
        labels = np.array([0, 1, 1, 0])
        # Ask for the threshold closest to 0.5 precision.
        threshold = oracle_threshold(scores, labels, target_precision=0.5)
        # Require the lower threshold because it has the higher recall at the same distance.
        self.assertEqual(threshold, 0.1)


# Cover precision and the primary gap, including the zero-alert rule.
class MetricTests(unittest.TestCase):
    # Require NaN precision when nothing is flagged.
    def test_precision_is_nan_with_zero_alerts(self):
        # Build two rows that both sit below the threshold.
        labels = np.array([0, 1])
        # Keep both scores below 0.9.
        scores = np.array([0.1, 0.2])
        # Compute precision at a threshold that flags nothing.
        precision = precision_at_threshold(labels, scores, 0.9)
        # Require the undefined value.
        self.assertTrue(np.isnan(precision))

    # Require the zero-alert precision to count as 0 in the primary gap.
    def test_primary_gap_counts_zero_alert_precision_as_zero(self):
        # Treat an undefined precision as zero against a 0.5 target.
        gap = primary_gap(np.nan, 0.5)
        # Require the full target distance.
        self.assertAlmostEqual(gap, 0.5)
        # Require an ordinary precision to keep its absolute distance.
        self.assertAlmostEqual(primary_gap(0.4, 0.5), 0.1)

    # Require the zero-alert block count to use 24-step blocks.
    def test_zero_alert_blocks_are_counted(self):
        # Build two rows in one block.
        steps = np.array([1, 1, 2, 2])
        # Flag one row so the single block is not empty.
        alerts = np.array([True, False, False, False])
        # Require no zero-alert block in that case.
        self.assertEqual(count_zero_alert_blocks(steps, alerts, block_size=24), 0)
        # Flip every row to unflagged.
        none_flagged = np.zeros(4, dtype=bool)
        # Require the single block to be counted.
        self.assertEqual(count_zero_alert_blocks(steps, none_flagged, block_size=24), 1)


# Cover the three-way tier assignment.
class TierTests(unittest.TestCase):
    # Require the top 25% of alerts to be HOLD and the rest to split by flag.
    def test_tiers_split_alerts_and_unflagged_rows(self):
        # Build descending scores so rank order is unambiguous.
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        # Flag the top four rows.
        alerts = np.array([True, True, True, True, False, False, False, False])
        # Assign the three tiers.
        tiers = assign_tiers(scores, alerts)
        # Require the single top alert (25% of four) to be HOLD.
        self.assertEqual(tiers[0], "HOLD")
        # Require the remaining alerts to be VERIFY.
        self.assertEqual(tiers[1:4].tolist(), ["VERIFY", "VERIFY", "VERIFY"])
        # Require every unflagged row to stay ALLOW.
        self.assertEqual(tiers[4:].tolist(), ["ALLOW", "ALLOW", "ALLOW", "ALLOW"])

    # Require the rounded-up HOLD count when 25% is fractional.
    def test_hold_count_rounds_up(self):
        # Build five flagged rows and three unflagged rows.
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        # Flag the top five rows.
        alerts = np.array([True, True, True, True, True, False, False, False])
        # Assign the three tiers.
        tiers = assign_tiers(scores, alerts)
        # Require two HOLD rows because 25% of five rounds up to two.
        self.assertEqual(list(tiers[:2]), ["HOLD", "HOLD"])
        # Require the other alerts to be VERIFY.
        self.assertEqual(list(tiers[2:5]), ["VERIFY", "VERIFY", "VERIFY"])


# Cover row selection by the stored window label.
class WindowSelectionTests(unittest.TestCase):
    # Require hour 3736 to be split by window label, never by step alone.
    def test_window_labels_split_a_shared_hour(self):
        # Put two rows in hour 3736, one from each window.
        steps = np.array([3736, 3736, 4000])
        # Label the shared hour rows explicitly.
        window_labels = np.array(["validation", "test", "validation"])
        # Select the validation rows.
        validation = rows_in_window(window_labels, "validation")
        # Require only the labelled validation rows.
        self.assertEqual(validation.tolist(), [True, False, True])
        # Select the test rows.
        test = rows_in_window(window_labels, "test")
        # Require only the labelled test row, even though its step matches validation.
        self.assertEqual(test.tolist(), [False, True, False])
        # Show that a step-only mask would wrongly include both shared-hour rows.
        self.assertEqual(int((steps == 3736).sum()), 2)


# Guard the direct test entry point.
if __name__ == "__main__":
    # Run every test in this module.
    unittest.main()
