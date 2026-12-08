# Purpose: Test synthetic ATO scenario helpers, shapes, and validation guards.
# Inputs: Small hand-built fixtures and deterministic random seeds.
# Outputs: Unit-test pass/fail results.
# How to run: python -m unittest tests.test_synthetic_ato_scenarios -v
# Used by: the full project test suite and the Round V2-3a acceptance run.

# Use the standard library test framework already used by the project.
import unittest

# Use a seeded random source for deterministic helper tests.
import random

# Use the standard-library median for cohort ID checks.
import statistics

# Build small validation fixtures with pandas.
import pandas as pd

# Use NumPy for the mule-ID AUC test.
import numpy as np

# Import the shared constants used by the assertions.
from src.data.synthetic_ato.config import (
    CUSTOMER_ZIPF_EXPONENT,
    DEFAULT_SEED,
    MAX_NORMAL_TX_PER_STEP,
    MAX_TRANSACTION_AMOUNT,
    MERCHANT_ZIPF_EXPONENT,
    MIN_TRANSACTION_AMOUNT,
    MIXED_SIGNAL_PAIRS,
    OUTPUT_COLUMNS,
    SYNTHETIC_ATO_FILE,
    TEST_END,
    TEST_START,
    TOTAL_CUSTOMERS,
    VALIDATION_END,
    VALIDATION_START,
    VALIDATION_COHORT_SHARE,
)

# Import the canonical account pools and the sampler builder.
from src.data.synthetic_ato.step01_generate_normal_histories import (
    _build_sampler,
    build_account_id_mapping,
    generate_accounts,
)

# Import the ATO helpers under test.
from src.data.synthetic_ato.step02_generate_ato_scenarios import (
    _background_steps,
    _distribute_count,
    _hour_is_outside,
    _lognormal_ratio_amount,
    _normal_amount,
    _ratio_amount,
    _sample_off_hours_steps,
    _split_selected_accounts,
    _steps_from_counts,
    assign_cohorts,
    build_summary,
    generate_ato_account_events,
    generate_lookalike_account_events,
    shuffle_events_within_steps,
    window_label_for_step,
)

# Import the structural validator helper under test.
from src.data.synthetic_ato.validate_ato_dataset import structural_errors


# Build one simple profile used by helper tests.
def _profile():
    # Return a profile with a fixed home window and amount spread.
    return {
        "customer_id": "C000001",
        "primary_type": "PAYMENT",
        "amount_median": 1_000.0,
        "amount_sigma": 0.50,
        "home_window_start": 0,
        "home_window_length": 8,
        "active_prob_in": 0.50,
        "active_prob_out": 0.10,
        "new_recipient_prob": 0.20,
        "favourite_recipients": ["M00001", "M00002"],
    }


# Build one mutable recipient state used by helper tests.
def _state():
    # Return a state with fixed favourites and no prior seen recipients.
    return {
        "favourites": ["M00001", "M00002"],
        "seen": set(),
    }


# Build one small structural fixture with history and one ATO row.
def _make_small_combined():
    # Define a shared set of valid row fields.
    base = {
        "type": "PAYMENT",
        "amount": 100.0,
        "oldbalanceOrg": 10_000.0,
        "newbalanceOrig": 9_900.0,
        "nameDest": "M00001",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 100.0,
        "isFraud": None,
        "isFlaggedFraud": None,
        "dataset_source": "synthetic",
        "recipient_kind": "merchant",
        "ato_signals": "normal",
    }
    # Build the history row at the last history step.
    history_row = dict(base)
    # Set the history identity and labels.
    history_row.update({
        "step": 720,
        "event_sequence": 1,
        "nameOrig": "C000001",
        "isATO": 0,
        "ato_scenario": "normal_history",
        "account_compromised": 0,
        "window": "history",
    })
    # Build the ATO row at the first ATO step.
    ato_row = dict(base)
    # Set the ATO identity, amount, balances, and labels.
    ato_row.update({
        "step": 721,
        "event_sequence": 2,
        "amount": 700.0,
        "oldbalanceOrg": 9_900.0,
        "newbalanceOrig": 9_200.0,
        "nameOrig": "C000002",
        "oldbalanceDest": 100.0,
        "newbalanceDest": 800.0,
        "isATO": 1,
        "ato_scenario": "ato_velocity_burst",
        "account_compromised": 1,
        "window": "validation",
        "recipient_kind": "mule",
        "ato_signals": "velocity",
    })
    # Return the fixture with the required schema.
    return pd.DataFrame([history_row, ato_row], columns=OUTPUT_COLUMNS)


# Compute the raw Mann-Whitney ROC-AUC for the mule-ID leakage test.
def _raw_auc(scores, labels):
    # Convert scores and labels to flat arrays.
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    # Count both classes.
    positive_count = int(labels.sum())
    # Derive the negative count.
    negative_count = int(labels.size - positive_count)
    # Return NaN when one class is absent.
    if positive_count == 0 or negative_count == 0:
        # A one-class AUC is undefined.
        return float("nan")
    # Sort scores with deterministic tie handling.
    order = np.argsort(scores, kind="mergesort")
    # Read the sorted scores.
    sorted_scores = scores[order]
    # Find score groups for tie-aware ranks.
    _, first_positions, counts = np.unique(
        sorted_scores,
        return_index=True,
        return_counts=True,
    )
    # Compute the average one-based rank within each tie group.
    average_ranks = first_positions + (counts + 1.0) / 2.0
    # Expand the group ranks back to rows.
    sorted_ranks = np.repeat(average_ranks, counts)
    # Allocate ranks in the original row order.
    ranks = np.empty(scores.size, dtype=float)
    # Place the sorted ranks back into their original positions.
    ranks[order] = sorted_ranks
    # Return the Mann-Whitney ROC-AUC.
    return float(
        (ranks[labels].sum() - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )


# Test the ATO helpers and validator guards.
class TestSyntheticAtoScenarios(unittest.TestCase):
    # Verify that the cohort split follows a seeded shuffle and configured share.
    def test_split_selected_accounts_uses_seeded_shuffle(self):
        # Build an unordered cohort of 35 accounts.
        accounts = [f"C{index:06d}" for index in range(1, 36)]
        # Shuffle a copy so the helper receives a non-sorted list.
        shuffled = list(accounts)
        # Scramble the input order deterministically.
        random.Random(7).shuffle(shuffled)
        # Split the cohort with the configured share and one fixed seed.
        validation, test = _split_selected_accounts(
            shuffled,
            VALIDATION_COHORT_SHARE,
            random.Random(7),
        )
        # Assert the configured validation count.
        self.assertEqual(len(validation), 14)
        # Assert the configured test count.
        self.assertEqual(len(test), 21)
        # Assert that the two sides are disjoint.
        self.assertEqual(set(validation) & set(test), set())
        # Assert that no account is lost or duplicated.
        self.assertEqual(sorted(validation + test), sorted(accounts))
        # Assert that validation keeps the sorted generation order.
        self.assertEqual(validation, sorted(validation))
        # Assert that test keeps the sorted generation order.
        self.assertEqual(test, sorted(test))
        # Repeat the split with the same seed.
        validation_again, test_again = _split_selected_accounts(
            shuffled,
            VALIDATION_COHORT_SHARE,
            random.Random(7),
        )
        # Assert that the same seed gives the same validation cohort.
        self.assertEqual(validation, validation_again)
        # Assert that the same seed gives the same test cohort.
        self.assertEqual(test, test_again)
        # Split with a different seed.
        validation_other, _ = _split_selected_accounts(
            shuffled,
            VALIDATION_COHORT_SHARE,
            random.Random(8),
        )
        # Assert that a different seed changes the split.
        self.assertNotEqual(validation, validation_other)

    # Verify that the fixed seeded split keeps cohort ID ranges overlapping.
    def test_cohort_split_has_overlapping_id_ranges(self):
        # Build the 2,000 canonical customer IDs.
        accounts = [f"C{index:06d}" for index in range(1, 2001)]
        # Create the same single seeded random source used by step02.
        rng = random.Random(2026)
        # Assign cohorts with the fixed seeded split.
        ato_cohorts, _, _, _ = assign_cohorts(accounts, rng)
        # Collect compromised validation accounts across all scenarios.
        validation = [account for scenario in ato_cohorts.values() for account in scenario["validation"]]
        # Collect compromised test accounts across all scenarios.
        test = [account for scenario in ato_cohorts.values() for account in scenario["test"]]
        # Convert validation IDs to numeric values.
        validation_ids = [int(account[1:]) for account in validation]
        # Convert test IDs to numeric values.
        test_ids = [int(account[1:]) for account in test]
        # Compute the validation-cohort median ID.
        validation_median = statistics.median(validation_ids)
        # Compute the test-cohort median ID.
        test_median = statistics.median(test_ids)
        # Compute the full customer ID range.
        full_range = max(int(account[1:]) for account in accounts) - min(int(account[1:]) for account in accounts)
        # Assert the medians differ by less than 15% of the full ID range.
        self.assertLess(abs(validation_median - test_median), 0.15 * full_range)

    # Verify that mule IDs overlap customer IDs and do not predict mule role.
    def test_mule_ids_overlap_and_do_not_predict_role(self):
        # Build the final relabel mapping with the default seed.
        mapping = build_account_id_mapping(DEFAULT_SEED)
        # Convert relabelled customer IDs to numeric values.
        customer_ids = [
            int(relabelled[1:])
            for canonical, relabelled in mapping.items()
            if int(canonical[1:]) <= TOTAL_CUSTOMERS
        ]
        # Convert relabelled mule IDs to numeric values.
        mule_ids = [
            int(relabelled[1:])
            for canonical, relabelled in mapping.items()
            if int(canonical[1:]) > TOTAL_CUSTOMERS
        ]
        # Assert that the mule range starts inside the customer range.
        self.assertLess(min(mule_ids), max(customer_ids))
        # Assert that the mule range ends inside the customer range.
        self.assertGreater(max(mule_ids), min(customer_ids))
        # Load the generated recipient labels and IDs.
        frame = pd.read_csv(
            SYNTHETIC_ATO_FILE,
            usecols=["window", "nameDest", "recipient_kind"],
        )
        # Keep C-prefixed recipients only.
        recipient_rows = frame[
            frame["nameDest"].astype(str).str.startswith("C")
        ].copy()
        # Extract the numeric recipient ID.
        recipient_rows["id_numeric"] = (
            recipient_rows["nameDest"]
            .astype(str)
            .str.extract(r"([0-9]+)$")[0]
            .astype(float)
        )
        # Check both post-history windows.
        for window in ("validation", "test"):
            # Select this window.
            window_rows = recipient_rows[recipient_rows["window"] == window]
            # Mark mule recipients from the audit column.
            labels = window_rows["recipient_kind"].eq("mule").to_numpy()
            # Compute the raw mule-ID AUC.
            auc = _raw_auc(window_rows["id_numeric"].to_numpy(), labels)
            # Assert that the AUC is close to random.
            self.assertGreaterEqual(auc, 0.40)
            # Assert that the AUC is not above the upper random bound.
            self.assertLessEqual(auc, 0.60)

    # Verify that transaction counts are distributed without empty steps.
    def test_distribute_count_preserves_total_and_minimum(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Distribute 16 events over three steps.
        counts = _distribute_count(16, 3, rng)
        # Assert that the total is unchanged.
        self.assertEqual(sum(counts), 16)
        # Assert that every step receives at least one event.
        self.assertTrue(all(count >= 1 for count in counts))
        # Assert that the duration is preserved.
        self.assertEqual(len(counts), 3)

    # Verify that per-step counts become a chronological step list.
    def test_steps_from_counts_are_chronological(self):
        # Convert three per-step counts into steps.
        steps = _steps_from_counts(721, [2, 1, 3])
        # Assert that the step list is sorted.
        self.assertEqual(steps, sorted(steps))
        # Assert that the total row count is preserved.
        self.assertEqual(len(steps), 6)
        # Assert that the first step is the requested onset.
        self.assertEqual(steps[0], 721)
        # Assert that the last step is the requested end.
        self.assertEqual(steps[-1], 723)

    # Verify that off-hours sampling uses the outside share inside the search span.
    def test_off_hours_sampling_matches_share_and_span(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Read the simple profile.
        profile = _profile()
        # Sample six off-hours rows from step 721.
        steps = _sample_off_hours_steps(721, 6, profile, rng)
        # Assert that every step is inside the configured search span.
        self.assertTrue(all(721 <= step < 721 + 24 for step in steps))
        # Count outside rows.
        outside_count = sum(1 for step in steps if _hour_is_outside(step, profile))
        # Assert that the sample uses the configured 80% outside share.
        self.assertEqual(outside_count, 5)

    # Verify background steps follow profile probabilities and can burst.
    def test_background_steps_follow_profile_probabilities_and_bursts(self):
        # Build a profile with no inside-window activity and full outside activity.
        profile = _profile()
        # Remove the home window so every hour is outside.
        profile["home_window_length"] = 0
        # Disable in-window activity.
        profile["active_prob_in"] = 0.0
        # Enable every out-of-window step.
        profile["active_prob_out"] = 1.0
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Generate 200 post-history steps.
        slots = _background_steps(profile, 8, 207, rng)
        # Assert every slot lies in the requested range.
        self.assertTrue(all(8 <= step <= 207 for step in slots))
        # Assert the slots stay chronological.
        self.assertEqual(slots, sorted(slots))
        # Assert every requested step is active.
        self.assertEqual(set(slots), set(range(8, 208)))
        # Count transactions per step.
        counts = pd.Series(slots).value_counts()
        # Assert that at least one step has more than one transaction.
        self.assertGreater(int((counts > 1).sum()), 0)
        # Assert that the step01 cap is respected.
        self.assertLessEqual(int(counts.max()), MAX_NORMAL_TX_PER_STEP)
        # Build a profile that is active only outside the true home window.
        inside_profile = _profile()
        # Disable in-window activity.
        inside_profile["active_prob_in"] = 0.0
        # Enable every out-of-window step.
        inside_profile["active_prob_out"] = 1.0
        # Create a second deterministic random source.
        inside_rng = random.Random(2026)
        # Generate only in-window steps with in-window activity disabled.
        inside_slots = _background_steps(inside_profile, 0, 7, inside_rng)
        # Assert that no in-window slots are produced.
        self.assertEqual(inside_slots, [])

    # Verify that normal amounts stay bounded and cent-rounded.
    def test_normal_amount_is_bounded(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Draw a batch of normal amounts.
        amounts = [_normal_amount(1_000.0, _profile(), rng) for _ in range(100)]
        # Assert that every amount meets the global lower bound.
        self.assertTrue(all(amount >= MIN_TRANSACTION_AMOUNT for amount in amounts))
        # Assert that every amount meets the global upper bound.
        self.assertTrue(all(amount <= MAX_TRANSACTION_AMOUNT for amount in amounts))
        # Assert that every amount is cent-rounded.
        self.assertTrue(all(round(amount, 2) == amount for amount in amounts))

    # Verify that ratio amounts stay inside their requested band.
    def test_ratio_amount_respects_band(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Draw a batch of ratio amounts.
        amounts = [_ratio_amount(1_000.0, 0.8, 2.0, rng) for _ in range(100)]
        # Assert that every amount respects the band after rounding.
        self.assertTrue(all(800.0 <= amount <= 2_000.0 for amount in amounts))

    # Verify that lognormal ratio amounts respect clipping and the cap.
    def test_lognormal_ratio_amount_respects_clip_and_cap(self):
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Draw a batch with a tight cap.
        amounts = [
            _lognormal_ratio_amount(
                1_000.0,
                3.0,
                0.45,
                1.8,
                12.0,
                rng,
                amount_cap=5_000.0,
            )
            for _ in range(100)
        ]
        # Assert that every amount respects the lower clip.
        self.assertTrue(all(amount >= 1_800.0 for amount in amounts))
        # Assert that every amount respects the cap.
        self.assertTrue(all(amount <= 5_000.0 for amount in amounts))

    # Verify that window labels match the fixed step boundaries.
    def test_window_labels_match_boundaries(self):
        # Assert the last history step.
        self.assertEqual(window_label_for_step(720), "history")
        # Assert the first validation step.
        self.assertEqual(window_label_for_step(VALIDATION_START), "validation")
        # Assert the last validation step.
        self.assertEqual(window_label_for_step(VALIDATION_END), "validation")
        # Assert the first test step.
        self.assertEqual(window_label_for_step(TEST_START), "test")
        # Assert the last test step.
        self.assertEqual(window_label_for_step(TEST_END), "test")

    # Verify that same-step shuffling is deterministic and keeps step order.
    def test_shuffle_events_within_steps_is_deterministic(self):
        # Build three events across two steps.
        events = [
            {"step": 2, "nameOrig": "C1", "nameDest": "M1"},
            {"step": 1, "nameOrig": "C2", "nameDest": "M2"},
            {"step": 2, "nameOrig": "C3", "nameDest": "M3"},
        ]
        # Shuffle with one seed.
        first = shuffle_events_within_steps(events, random.Random(11))
        # Shuffle with the same seed again.
        second = shuffle_events_within_steps(events, random.Random(11))
        # Assert that the order is reproducible.
        self.assertEqual(first, second)
        # Assert that steps remain nondecreasing.
        self.assertEqual([event["step"] for event in first], [1, 2, 2])

    # Verify that mixed unfamiliar off-hours rows carry both signals and hours.
    def test_mixed_unfamiliar_off_hours_rows(self):
        # Create the canonical account pools.
        customers, merchants, mules = generate_accounts()
        # Build the merchant sampler.
        merchant_sampler = _build_sampler(merchants, MERCHANT_ZIPF_EXPONENT)
        # Build the customer sampler.
        customer_sampler = _build_sampler(customers, CUSTOMER_ZIPF_EXPONENT)
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Read the simple profile.
        profile = _profile()
        # Generate the off-hours mixed pair by using its pair index.
        events, onset = generate_ato_account_events(
            "C000001",
            "ato_mixed",
            "validation",
            MIXED_SIGNAL_PAIRS.index(("unfamiliar", "off_hours")),
            profile,
            1_000.0,
            _state(),
            mules,
            set(mules),
            merchant_sampler,
            customer_sampler,
            rng,
        )
        # Assert that the account produced the configured burst range.
        self.assertGreaterEqual(len(events), 6)
        # Assert that the account stayed inside the mixed maximum.
        self.assertLessEqual(len(events), 14)
        # Assert that the mixed pair is recorded on every row.
        self.assertTrue(
            all(event["ato_signals"] == "unfamiliar|off_hours" for event in events)
        )
        # Assert that every row is outside the home window.
        self.assertTrue(all(_hour_is_outside(event["step"], profile) for event in events))
        # Assert that every row is ATO-positive and compromised.
        self.assertTrue(all(event["isATO"] == 1 for event in events))
        # Assert that the onset is inside validation.
        self.assertGreaterEqual(onset, VALIDATION_START)

    # Verify that a large lookalike row is one capped non-ATO row.
    def test_large_amount_lookalike_is_one_capped_row(self):
        # Create the canonical account pools.
        customers, merchants, mules = generate_accounts()
        # Build the merchant sampler.
        merchant_sampler = _build_sampler(merchants, MERCHANT_ZIPF_EXPONENT)
        # Build the customer sampler.
        customer_sampler = _build_sampler(customers, CUSTOMER_ZIPF_EXPONENT)
        # Create one deterministic random source.
        rng = random.Random(2026)
        # Generate one large-amount lookalike account.
        events = generate_lookalike_account_events(
            "C000001",
            "legitimate_large_amount",
            "validation",
            _profile(),
            1_000.0,
            _state(),
            mules,
            set(mules),
            merchant_sampler,
            customer_sampler,
            rng,
        )
        # Assert that exactly one row was produced.
        self.assertEqual(len(events), 1)
        # Assert that the row is not ATO-positive.
        self.assertEqual(events[0]["isATO"], 0)
        # Assert that the row is not compromised.
        self.assertEqual(events[0]["account_compromised"], 0)
        # Assert that the amount respects the normal maximum.
        self.assertLessEqual(events[0]["amount"], MAX_TRANSACTION_AMOUNT)

    # Verify that the summary contains no runtime text.
    def test_summary_is_deterministic_and_has_no_runtime(self):
        # Build a tiny combined frame with one ATO row.
        frame = pd.DataFrame([{
            "isATO": 1,
            "ato_scenario": "ato_velocity_burst",
            "nameOrig": "C000001",
            "window": "validation",
        }])
        # Build the summary text.
        summary = build_summary(frame, 0)
        # Assert that the summary has no runtime field.
        self.assertNotIn("runtime", summary.lower())
        # Assert that the summary is stable across repeated calls.
        self.assertEqual(summary, build_summary(frame, 0))

    # Verify that the structural validator accepts the small valid fixture.
    def test_structural_validator_accepts_small_fixture(self):
        # Build the small combined fixture.
        frame = _make_small_combined()
        # Run the structural checks.
        errors = structural_errors(frame)
        # Assert that no structural error was reported.
        self.assertEqual(errors, [])

    # Verify that the structural validator reports a missing column.
    def test_structural_validator_rejects_missing_column(self):
        # Build the small combined fixture.
        frame = _make_small_combined()
        # Remove one required audit column.
        frame = frame.drop(columns=["recipient_kind"])
        # Run the structural checks.
        errors = structural_errors(frame)
        # Assert that the schema mismatch is reported.
        self.assertTrue(any("Schema mismatch" in error for error in errors))


# Run the tests when this file is executed directly.
if __name__ == "__main__":
    # Start unittest's command-line runner.
    unittest.main()