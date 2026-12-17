# Purpose: Define the failing-first contract for the P5a paired block-bootstrap analysis.
# Inputs: Toy step, label, and flag arrays plus a temporary missing raw-results path; no real score or model file is opened.
# Outputs: Unittest pass/fail results for paired resampling, seed determinism, identical-flag zero differences, and the missing-raw guard.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_policy_paired -v
# Used by: the P5a implementation in src/policy/step04_paired.py and the declared post-hoc paired run.

# Use temporary paths so the missing-raw test cannot touch the real artifact tree.
import tempfile

# Use the repository unittest style so this module runs under the existing suite command.
import unittest

# Resolve paths without hard-coding a machine-specific location.
from pathlib import Path

# Build toy arrays for the paired bootstrap.
import numpy as np

# Import the module under test; this import fails first, which is the intended red state.
from src.policy.step04_paired import (
    # The required post-hoc output label.
    POST_HOC_LABEL,
    # Compute paired block-bootstrap differences for one pair of flag sets.
    paired_block_bootstrap,
    # Run the full paired analysis against the committed raw results.
    run_paired,
)


# Build two toy blocks whose per-block A-minus-B differences are all 0.1.
def _toy_paired_arrays():
    # Give block 1 ten rows at step 1.
    block_one_steps = np.ones(10, dtype=np.int64)
    # Give block 2 twenty rows at step 25 so it falls in the next 24-step block.
    block_two_steps = np.full(20, 25, dtype=np.int64)
    # Concatenate the two blocks in time order.
    steps = np.concatenate([block_one_steps, block_two_steps])
    # Mark every toy row positive so precision stays defined.
    labels = np.ones(steps.size, dtype=np.int64)
    # Start with no A flags.
    flags_a = np.zeros(steps.size, dtype=bool)
    # Start with no B flags.
    flags_b = np.zeros(steps.size, dtype=bool)
    # Flag two rows in block 1 for A, an alert rate of 0.2.
    flags_a[:2] = True
    # Flag eight rows in block 2 for A, an alert rate of 0.4.
    flags_a[10:18] = True
    # Flag one row in block 1 for B, an alert rate of 0.1.
    flags_b[:1] = True
    # Flag six rows in block 2 for B, an alert rate of 0.3.
    flags_b[10:16] = True
    # Return the aligned toy arrays.
    return steps, labels, flags_a, flags_b


# Cover the paired bootstrap itself.
class PairedBootstrapTests(unittest.TestCase):
    # Require both policies to use the same resampled blocks so a constant per-block gap stays constant.
    def test_paired_bootstrap_uses_the_same_blocks_for_both_policies(self):
        # Build toy arrays with a constant 0.1 per-block difference.
        steps, labels, flags_a, flags_b = _toy_paired_arrays()
        # Compute the paired differences with the frozen defaults.
        result = paired_block_bootstrap(
            steps, labels, flags_a, flags_b, target_precision=0.5
        )
        # Check both block widths.
        for block in ("block_24", "block_12"):
            # Require the alert-rate difference to stay at the constant 0.1.
            rate = result[block]["alert_rate"]
            # Compare the point difference.
            self.assertAlmostEqual(rate["difference"], 0.1)
            # Require the lower bound to stay at 0.1 under shared blocks.
            self.assertAlmostEqual(rate["lower"], 0.1)
            # Require the upper bound to stay at 0.1 under shared blocks.
            self.assertAlmostEqual(rate["upper"], 0.1)
            # Require the recall difference to stay at the constant 0.1.
            recall = result[block]["recall"]
            # Compare the point difference.
            self.assertAlmostEqual(recall["difference"], 0.1)
            # Require the lower bound to stay at 0.1 under shared blocks.
            self.assertAlmostEqual(recall["lower"], 0.1)
            # Require the upper bound to stay at 0.1 under shared blocks.
            self.assertAlmostEqual(recall["upper"], 0.1)
            # Read the precision difference, which is zero because both flag only positives.
            precision = result[block]["precision"]
            # Require an exact zero point difference.
            self.assertEqual(precision["difference"], 0.0)
            # Require an exact zero lower bound.
            self.assertEqual(precision["lower"], 0.0)
            # Require an exact zero upper bound.
            self.assertEqual(precision["upper"], 0.0)

    # Require the frozen seed to reproduce exactly.
    def test_paired_bootstrap_is_deterministic_for_seed_2026(self):
        # Build toy arrays with a constant 0.1 per-block difference.
        steps, labels, flags_a, flags_b = _toy_paired_arrays()
        # Compute the first paired result.
        first = paired_block_bootstrap(
            steps, labels, flags_a, flags_b, target_precision=0.5
        )
        # Compute the second paired result with the same inputs.
        second = paired_block_bootstrap(
            steps, labels, flags_a, flags_b, target_precision=0.5
        )
        # Require the two runs to agree exactly.
        self.assertEqual(first, second)

    # Require identical flags to produce a zero difference and a zero-width interval.
    def test_identical_flags_give_zero_difference_and_zero_interval(self):
        # Give block 1 ten rows at step 1.
        block_one_steps = np.ones(10, dtype=np.int64)
        # Give block 2 twenty rows at step 25.
        block_two_steps = np.full(20, 25, dtype=np.int64)
        # Concatenate the two blocks in time order.
        steps = np.concatenate([block_one_steps, block_two_steps])
        # Mark every row positive so precision stays defined.
        labels = np.ones(steps.size, dtype=np.int64)
        # Start with no flags.
        flags = np.zeros(steps.size, dtype=bool)
        # Flag one positive row in block 1 so precision is defined.
        flags[0] = True
        # Flag one positive row in block 2 so precision is defined.
        flags[10] = True
        # Compute the paired difference of a flag set against itself.
        result = paired_block_bootstrap(
            steps, labels, flags, flags, target_precision=0.5
        )
        # Check both block widths.
        for block in ("block_24", "block_12"):
            # Check every reported metric.
            for metric in ("primary_gap", "precision", "recall", "alert_rate"):
                # Read the metric entry.
                entry = result[block][metric]
                # Require an exact zero point difference.
                self.assertEqual(entry["difference"], 0.0)
                # Require an exact zero lower bound.
                self.assertEqual(entry["lower"], 0.0)
                # Require an exact zero upper bound.
                self.assertEqual(entry["upper"], 0.0)


# Cover the committed-raw-results guard.
class RawResultsGuardTests(unittest.TestCase):
    # Require the run to refuse before touching any score file when the raw results are absent.
    def test_run_paired_refuses_when_raw_results_are_missing(self):
        # Use a temporary directory for the missing path.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve a raw-results path that does not exist.
            missing = Path(tmp) / "policy-results-raw.json"
            # Require a refusal instead of a silent or partial analysis.
            with self.assertRaises(RuntimeError):
                # Pass only the missing path so the guard must run first.
                run_paired(raw_results_path=missing, artifact_dir=Path(tmp))

    # Require the exact declared post-hoc label.
    def test_post_hoc_label_is_exact(self):
        # Compare the constant with the frozen wording.
        self.assertEqual(
            POST_HOC_LABEL,
            "POST-HOC, declared, on saved flags; not used for selection",
        )


# Guard the direct test entry point.
if __name__ == "__main__":
    # Run every test in this module.
    unittest.main()
