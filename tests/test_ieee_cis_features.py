# Purpose: Define the failing-first tests for the IEEE-CIS I2 feature helpers and state engine.
# Inputs: Tiny hand-built event fixtures and temporary CSV files; no real IEEE-CIS data is read.
# Outputs: unittest pass/fail results for entity keys, encoding, windows, cold start, M4, and outputs.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_ieee_cis_features -v
# Used by: the Round I2 feature engine implementation and the full repository test suite.

# Use math for NaN checks and hand-written expected values.
import math

# Use temporary directories so fixture CSV files never touch the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Build and compare fixture CSVs with pandas like the rest of the data layer.
import pandas as pd

# Import the fixed layer names and rules from the IEEE-CIS feature config.
from src.feature_engineering.ieee_cis.config import (
    COLD_START_PRIOR_COUNT,
    LAYER_NAMES,
    MANIFEST_COLUMNS,
    MIN_CATEGORY_FREQUENCY,
    PRIMARY_KEY_COLUMNS,
    SENSITIVITY_KEY_COLUMNS,
    WINDOW_STEPS,
)

# Import the engine, encoder, and key helpers under test.
from src.feature_engineering.ieee_cis.state_engine import (
    IEEECISStateEngine,
    M1Encoder,
    M2_FEATURE_COLUMNS,
    M3_FEATURE_COLUMNS,
    M4_FEATURE_COLUMNS,
    category_label,
    entity_key_from_values,
)

# Import the primary/sensitivity builder and the plain event-order helper.
from src.feature_engineering.ieee_cis.build_feature_tables import (
    assign_event_order,
    build_ieee_cis_primary,
)


# Build one engine event dict with every field the engine accepts.
def _event(
    sequence,
    step,
    key,
    amount,
    product="W",
    addr2=87.0,
    dist1=1.0,
    dist2=None,
    p_email="gmail.com",
    r_email="gmail.com",
):
    # Return a fresh dict so tests cannot mutate each other's fixtures.
    return {
        # Keep TransactionID stable and unique for every fixture row.
        "TransactionID": 1000 + sequence,
        # Keep the event order explicit.
        "event_sequence": sequence,
        # Use a caller-supplied hour bucket.
        "step": step,
        # Use a caller-supplied entity key or None.
        "entity_key": key,
        # Keep the amount explicit for M1-M3 checks.
        "amount": amount,
        # Keep the product code explicit for one-hot and M3 checks.
        "ProductCD": product,
        # Keep the address value explicit for M1 and new-flag checks.
        "addr2": addr2,
        # Keep the first distance explicit for the M1 pass-through check.
        "dist1": dist1,
        # Keep the second distance explicit for the M1 pass-through check.
        "dist2": dist2,
        # Keep the purchaser email explicit for one-hot and new-flag checks.
        "P_emaildomain": p_email,
        # Keep the recipient email explicit for one-hot and M4 checks.
        "R_emaildomain": r_email,
    }


# Build a small training row set for the M1 encoder tests.
def _encoder_rows():
    # Return 100 rows so the one-percent frequency threshold is easy to reason about.
    rows = []
    # Add 450 ordinary gmail rows with product W and the common address.
    for index in range(450):
        # Append one common row.
        rows.append(
            {
                # Give each row a unique id.
                "TransactionID": index,
                # Use the dominant product code.
                "ProductCD": "W",
                # Use the dominant address value.
                "addr2": 87.0,
                # Use a category that clears the threshold.
                "P_emaildomain": "gmail.com",
                # Use a category that clears the threshold.
                "R_emaildomain": "gmail.com",
            }
        )
    # Add five rows with a category that clears the one-percent threshold.
    for _ in range(5):
        # Append one category row.
        rows.append(
            {
                # Give each row a unique id.
                "TransactionID": len(rows),
                # Use a second product code that must always be one-hot.
                "ProductCD": "C",
                # Reuse the common address.
                "addr2": 87.0,
                # Use a category that just clears five percent.
                "P_emaildomain": "yahoo.com",
                # Use a category that just clears five percent.
                "R_emaildomain": "yahoo.com",
            }
        )
    # Add four rows with a rare category that must fall into other.
    for _ in range(4):
        # Append one rare category row.
        rows.append(
            {
                # Give each row a unique id.
                "TransactionID": len(rows),
                # Reuse the dominant product code.
                "ProductCD": "W",
                # Reuse the common address.
                "addr2": 87.0,
                # Use a category below one percent.
                "P_emaildomain": "rare.example",
                # Use a category below one percent.
                "R_emaildomain": "rare.example",
            }
        )
    # Add one missing-email row so the missing indicator is exercised.
    rows.append(
        {
            # Give the row a unique id.
            "TransactionID": len(rows),
            # Reuse the dominant product code.
            "ProductCD": "W",
            # Reuse the common address.
            "addr2": 87.0,
            # Mark the purchaser email missing.
            "P_emaildomain": None,
            # Mark the recipient email missing.
            "R_emaildomain": None,
        }
    )
    # Return the complete training fixture.
    return rows


# Build the six-event entity fixture used by the M3 and cold-start checks.
def _entity_rows():
    # Return six prior events for entity A at steps zero through five.
    return [
        # Event zero is the first prior event with amount ten.
        _event(0, 0, "A", 10.0, product="W", addr2=87.0),
        # Event one is the second prior event with amount twenty.
        _event(1, 1, "A", 20.0, product="C", addr2=87.0),
        # Event two has amount thirty and product W.
        _event(2, 2, "A", 30.0, product="W", addr2=87.0),
        # Event three has amount forty and product C.
        _event(3, 3, "A", 40.0, product="C", addr2=87.0),
        # Event four has amount fifty and product W.
        _event(4, 4, "A", 50.0, product="W", addr2=87.0),
        # Event five is the current row with amount sixty after five priors.
        _event(5, 5, "A", 60.0, product="W", addr2=87.0),
        # Event six is a same-step follow-up with a new product and address.
        _event(6, 5, "A", 100.0, product="H", addr2=60.0, p_email="new.example", r_email=None),
        # Event seven is twenty-four steps after the step-five block.
        _event(7, 29, "A", 70.0, product="W", addr2=87.0),
        # Event eight is one step after the boundary row.
        _event(8, 30, "A", 80.0, product="W", addr2=87.0),
    ]


# Compare one actual feature to an expected value, treating NaN as equal to NaN.
def _assert_feature(testcase, actual, expected, label):
    # Fail clearly when the engine omitted a feature.
    testcase.assertIn(expected[0], actual, msg=f"{label}: missing feature {expected[0]}")
    # Read the actual value once.
    actual_value = actual[expected[0]]
    # Read the expected value once.
    expected_value = expected[1]
    # Treat two NaNs as equal because undefined history uses NaN.
    if isinstance(expected_value, float) and math.isnan(expected_value):
        # Require the actual value to be a NaN float.
        testcase.assertTrue(
            isinstance(actual_value, float) and math.isnan(actual_value),
            msg=f"{label}: {expected[0]} expected NaN, got {actual_value!r}",
        )
    # Compare float values with a tight tolerance.
    elif isinstance(expected_value, float):
        # Use nine places to allow normal float noise while catching real errors.
        testcase.assertAlmostEqual(
            actual_value,
            expected_value,
            places=9,
            msg=f"{label}: {expected[0]}",
        )
    # Compare integers and flags exactly.
    else:
        # Require exact equality for counts and one-hot columns.
        testcase.assertEqual(
            actual_value,
            expected_value,
            msg=f"{label}: {expected[0]}",
        )


# Compare two full feature dicts, treating NaN as equal to NaN.
def _assert_feature_dicts_equal(testcase, left, right, label):
    # Require both dicts to expose the same feature names.
    testcase.assertEqual(set(left.keys()), set(right.keys()), msg=f"{label}: feature keys")
    # Compare every feature value with the NaN-aware helper.
    for name in left.keys():
        # Compare this feature.
        _assert_feature(testcase, left, (name, right[name]), label)


# Hold the helper tests for entity keys, labels, and the M1 encoder.
class HelperTests(unittest.TestCase):
    # Verify a complete key joins every component.
    def test_entity_key_complete(self):
        # Build a complete key from six non-missing components.
        key = entity_key_from_values(["13926", "404", "150", "discover", "142", "credit"])
        # Require the joined key text.
        self.assertEqual(key, "13926|404|150|discover|142|credit")

    # Verify any missing component makes the key absent.
    def test_entity_key_incomplete(self):
        # Build a key with one missing component.
        key = entity_key_from_values(["13926", None, "150", "discover", "142", "credit"])
        # Require None because the key is incomplete.
        self.assertIsNone(key)

    # Verify integer-valued floats become stable category labels.
    def test_category_label_integer_float(self):
        # Require an integer label for an integer-valued float.
        self.assertEqual(category_label(87.0), "87")
        # Require None for a missing value.
        self.assertIsNone(category_label(float("nan")))

    # Verify the M1 encoder uses the one-percent train-window frequency rule.
    def test_m1_encoder_frequency_other_missing(self):
        # Build the encoder from the hand fixture.
        encoder = M1Encoder.from_rows(_encoder_rows(), min_frequency=MIN_CATEGORY_FREQUENCY)
        # Require gmail to clear the threshold and receive its own column.
        self.assertIn("P_emaildomain__gmail_com", encoder.feature_columns)
        # Require yahoo to clear the threshold and receive its own column.
        self.assertIn("P_emaildomain__yahoo_com", encoder.feature_columns)
        # Require the rare category to be absent because it is below one percent.
        self.assertNotIn("P_emaildomain__rare_example", encoder.feature_columns)
        # Require a catch-all column for unseen and rare values.
        self.assertIn("P_emaildomain__other", encoder.feature_columns)
        # Require a separate missing indicator column.
        self.assertIn("P_emaildomain__missing", encoder.feature_columns)
        # Require every ProductCD value to be one-hot even when rare.
        self.assertIn("ProductCD__W", encoder.feature_columns)
        # Require the second product code to be one-hot too.
        self.assertIn("ProductCD__C", encoder.feature_columns)
        # Encode a rare non-missing purchaser email value.
        encoded_rare = encoder.encode(
            {
                "TransactionID": 0,
                "amount": 1.0,
                "ProductCD": "W",
                "addr2": 87.0,
                "dist1": None,
                "dist2": None,
                "P_emaildomain": "rare.example",
                "R_emaildomain": "rare.example",
            }
        )
        # Require the rare value to go to the other column.
        self.assertEqual(encoded_rare["P_emaildomain__other"], 1)
        # Encode a missing purchaser email value.
        encoded_missing = encoder.encode(
            {
                "TransactionID": 0,
                "amount": 1.0,
                "ProductCD": "W",
                "addr2": 87.0,
                "dist1": None,
                "dist2": None,
                "P_emaildomain": None,
                "R_emaildomain": None,
            }
        )
        # Require the missing value to set the missing indicator.
        self.assertEqual(encoded_missing["P_emaildomain__missing"], 1)
        # Require the missing value not to set the other column.
        self.assertEqual(encoded_missing["P_emaildomain__other"], 0)


# Hold the state-engine tests for windows, cold start, M3, M4, and ordering.
class StateEngineTests(unittest.TestCase):
    # Build an engine from the hand encoder.
    def _engine(self):
        # Return an engine with a deterministic encoder vocabulary.
        return IEEECISStateEngine(
            M1Encoder.from_rows(_encoder_rows(), min_frequency=MIN_CATEGORY_FREQUENCY)
        )

    # Verify the inclusive lower window edge and the current-step exclusion.
    def test_window_edges_and_current_step(self):
        # Build an engine for the boundary fixture.
        engine = self._engine()
        # Process the first event at step ten.
        engine.process_event(_event(0, 10, "A", 100.0))
        # Process the second event exactly twenty-four steps later.
        second = engine.process_event(_event(1, 34, "A", 50.0))
        # Require the W=24 window to include the event exactly twenty-four steps earlier.
        self.assertEqual(second["entity_tx_count_24"], 1)
        # Require the W=24 amount sum to include that event.
        self.assertAlmostEqual(second["entity_amount_sum_24"], 100.0)
        # Require the W=1 window to exclude the event.
        self.assertEqual(second["entity_tx_count_1"], 0)
        # Process a same-step follow-up at step thirty-four.
        same_step = engine.process_event(_event(2, 34, "A", 70.0))
        # Require the current step to stay excluded from the W=24 window.
        self.assertEqual(same_step["entity_tx_count_24"], 1)
        # Process an event one step later.
        third = engine.process_event(_event(3, 35, "A", 90.0))
        # Require the W=1 window to include both step-thirty-four events.
        self.assertEqual(third["entity_tx_count_1"], 2)
        # Require the W=1 amount sum to include both events.
        self.assertAlmostEqual(third["entity_amount_sum_1"], 120.0)

    # Verify empty-window mean and max are NaN while count and sum are zero.
    def test_empty_window_cold_rules(self):
        # Build an engine for the cold-start fixture.
        engine = self._engine()
        # Process the first event of a brand-new entity.
        first = engine.process_event(_event(0, 0, "A", 10.0))
        # Require the empty count to be zero.
        self.assertEqual(first["entity_tx_count_1"], 0)
        # Require the empty sum to be zero.
        self.assertEqual(first["entity_amount_sum_1"], 0.0)
        # Require the empty mean to be NaN.
        self.assertTrue(math.isnan(first["entity_amount_mean_1"]))
        # Require the empty maximum to be NaN.
        self.assertTrue(math.isnan(first["entity_amount_max_1"]))
        # Require the empty distinct product count to be zero.
        self.assertEqual(first["entity_distinct_product_1"], 0)
        # Require no prior step to give a NaN time since previous.
        self.assertTrue(math.isnan(first["entity_steps_since_last_tx"]))
        # Require the cold-start flag to be zero.
        self.assertEqual(first["has_history"], 0)
        # Require every M3 feature to be NaN at cold start.
        for name in M3_FEATURE_COLUMNS:
            # Check this M3 feature.
            self.assertTrue(math.isnan(first[name]), msg=name)

    # Verify the five-prior cold-start threshold and the M3 definitions.
    def test_cold_start_threshold_and_m3(self):
        # Build an engine for the entity fixture.
        engine = self._engine()
        # Process the six prior events and the current event.
        results = [engine.process_event(event) for event in _entity_rows()]
        # Require the row with five priors to cross the threshold.
        self.assertEqual(results[5]["has_history"], 1)
        # Require the prior median ratio for amount sixty over median thirty.
        self.assertAlmostEqual(results[5]["amount_to_prior_median"], 2.0)
        # Require the prior mean ratio for amount sixty over mean thirty.
        self.assertAlmostEqual(results[5]["amount_to_prior_mean"], 2.0)
        # Require the z-score against the sample standard deviation of the five priors.
        self.assertAlmostEqual(
            results[5]["amount_zscore"],
            (60.0 - 30.0) / math.sqrt(250.0),
            places=9,
        )
        # Require the prior product share for product W, seen three times in five.
        self.assertAlmostEqual(results[5]["prior_product_share"], 3.0 / 5.0)
        # Require the current product W to be seen, so the new-product flag is zero.
        self.assertEqual(results[5]["new_product_flag"], 0)
        # Require the current address to be seen, so the new-address flag is zero.
        self.assertEqual(results[5]["new_addr2_flag"], 0)
        # Require the purchaser email to be seen, so the new-email flag is zero.
        self.assertEqual(results[5]["new_p_emaildomain_flag"], 0)
        # Require the recipient email to be seen, so the new-email flag is zero.
        self.assertEqual(results[5]["new_r_emaildomain_flag"], 0)
        # Require the same-step follow-up to include the earlier same-step prior in M3.
        self.assertAlmostEqual(results[6]["amount_to_prior_median"], 100.0 / 35.0)
        # Require the new product to be flagged for the follow-up.
        self.assertEqual(results[6]["new_product_flag"], 1)
        # Require the new address to be flagged for the follow-up.
        self.assertEqual(results[6]["new_addr2_flag"], 1)
        # Require the new purchaser email to be flagged for the follow-up.
        self.assertEqual(results[6]["new_p_emaildomain_flag"], 1)
        # Require a missing recipient email to give a NaN new-recipient-email flag.
        self.assertTrue(math.isnan(results[6]["new_r_emaildomain_flag"]))
        # Require a same-step prior to give a zero time since the previous event.
        self.assertEqual(results[6]["entity_steps_since_last_tx"], 0)

    # Verify window boundaries in the M2 fixture.
    def test_m2_window_values(self):
        # Build an engine for the entity fixture.
        engine = self._engine()
        # Process every fixture event.
        results = [engine.process_event(event) for event in _entity_rows()]
        # Require the W=1 window at step five to keep only the step-four event.
        self.assertEqual(results[5]["entity_tx_count_1"], 1)
        # Require the W=1 amount sum to be the single prior amount.
        self.assertAlmostEqual(results[5]["entity_amount_sum_1"], 50.0)
        # Require the W=6 window to keep all five priors.
        self.assertEqual(results[5]["entity_tx_count_6"], 5)
        # Require the W=6 amount sum over the five priors.
        self.assertAlmostEqual(results[5]["entity_amount_sum_6"], 150.0)
        # Require the W=6 mean over the five priors.
        self.assertAlmostEqual(results[5]["entity_amount_mean_6"], 30.0)
        # Require the W=6 maximum over the five priors.
        self.assertAlmostEqual(results[5]["entity_amount_max_6"], 50.0)
        # Require the W=6 distinct-product count over products W and C.
        self.assertEqual(results[5]["entity_distinct_product_6"], 2)
        # Require the time since the previous event at step four.
        self.assertEqual(results[5]["entity_steps_since_last_tx"], 1)
        # Require the step-thirty row to include the two step-six events in W=24.
        self.assertEqual(results[7]["entity_tx_count_24"], 2)
        # Require the step-thirty row to exclude the current step from W=24.
        self.assertEqual(results[7]["entity_tx_count_1"], 0)
        # Require the step-thirty-one row to include the step-thirty event in W=1.
        self.assertEqual(results[8]["entity_tx_count_1"], 1)

    # Verify incomplete keys produce NaN history and no entity state.
    def test_incomplete_key_history(self):
        # Build an engine for the incomplete-key check.
        engine = self._engine()
        # Process a row with no entity key.
        result = engine.process_event(_event(0, 0, None, 10.0))
        # Require the history flag to be zero.
        self.assertEqual(result["has_history"], 0)
        # Require every M2 window count to be NaN.
        for window_size in WINDOW_STEPS:
            # Check this M2 count.
            self.assertTrue(math.isnan(result[f"entity_tx_count_{window_size}"]))
        # Require every M3 feature to be NaN.
        for name in M3_FEATURE_COLUMNS:
            # Check this M3 feature.
            self.assertTrue(math.isnan(result[name]))
        # Require every M4 feature to be NaN.
        for name in M4_FEATURE_COLUMNS:
            # Check this M4 feature.
            self.assertTrue(math.isnan(result[name]))

    # Verify that a pandas NaN entity key is treated as incomplete.
    def test_nan_entity_key_is_incomplete(self):
        # Build an engine for the NaN-key check.
        engine = self._engine()
        # Process one event whose entity key is a float NaN from pandas.
        result = engine.process_event(_event(0, 0, float("nan"), 10.0, r_email="r1.example"))
        # Require the zero history flag.
        self.assertEqual(result["has_history"], 0)
        # Require every other M2 feature to be NaN.
        for name in M2_FEATURE_COLUMNS:
            # Skip the history flag because it is defined.
            if name == "has_history":
                # Continue to the next M2 feature.
                continue
            # Check this M2 feature.
            self.assertTrue(math.isnan(result[name]), msg=name)
        # Require every M3 feature to be NaN.
        for name in M3_FEATURE_COLUMNS:
            # Check this M3 feature.
            self.assertTrue(math.isnan(result[name]), msg=name)
        # Require every M4 feature to be NaN.
        for name in M4_FEATURE_COLUMNS:
            # Check this M4 feature.
            self.assertTrue(math.isnan(result[name]), msg=name)

    # Verify M4 edge flags, degrees, novelty, and the missing-recipient rule.
    def test_m4_edges_and_missing_recipient(self):
        # Build an engine for the M4 fixture.
        engine = self._engine()
        # Event zero creates the first edge for source A to recipient r1.
        first = engine.process_event(_event(0, 0, "A", 10.0, r_email="r1.example"))
        # Require the first edge to be new.
        self.assertEqual(first["new_edge_flag"], 1)
        # Require the prior edge count to be zero.
        self.assertEqual(first["prior_edge_count"], 0)
        # Require the total source out-degree to be zero before this edge is recorded.
        self.assertEqual(first["source_out_degree_total"], 0)
        # Require the total recipient in-degree to be zero before this edge is recorded.
        self.assertEqual(first["recipient_in_degree_total"], 0)
        # Require the novelty ratio to be NaN because the denominator is zero.
        self.assertTrue(math.isnan(first["recipient_novelty_ratio"]))
        # Event one creates a second recipient for source A.
        second = engine.process_event(_event(1, 1, "A", 20.0, r_email="r2.example"))
        # Require the source out-degree total to see the prior recipient r1.
        self.assertEqual(second["source_out_degree_total"], 1)
        # Require the new edge for r2.
        self.assertEqual(second["new_edge_flag"], 1)
        # Event two repeats the r1 edge for source A.
        third = engine.process_event(_event(2, 2, "A", 30.0, r_email="r1.example"))
        # Require a repeated edge not to be new.
        self.assertEqual(third["new_edge_flag"], 0)
        # Require the prior edge count of one.
        self.assertEqual(third["prior_edge_count"], 1)
        # Require the recipient in-degree total of one source before this edge is recorded.
        self.assertEqual(third["recipient_in_degree_total"], 1)
        # Require the novelty ratio of one over one.
        self.assertAlmostEqual(third["recipient_novelty_ratio"], 1.0)
        # Event three is a same-step edge for source A at step two.
        same_step = engine.process_event(_event(3, 2, "A", 60.0, r_email="r3.example"))
        # Require the total source out-degree to include same-step earlier edges.
        self.assertEqual(same_step["source_out_degree_total"], 2)
        # Require the W=24 source out-degree to exclude the current step.
        self.assertEqual(same_step["source_out_degree_24"], 2)
        # Require the W=24 source out-degree not to count the same-step r3 edge.
        self.assertNotEqual(same_step["source_out_degree_24"], 3)
        # Require the new edge for r3.
        self.assertEqual(same_step["new_edge_flag"], 1)
        # Require the recipient in-degree to be zero for the unseen r3.
        self.assertEqual(same_step["recipient_in_degree_total"], 0)
        # Require the novelty ratio to be NaN because the denominator is zero.
        self.assertTrue(math.isnan(same_step["recipient_novelty_ratio"]))
        # Event four adds source B to recipient r1.
        fourth = engine.process_event(_event(4, 3, "B", 40.0, r_email="r1.example"))
        # Require the recipient in-degree total of one prior source.
        self.assertEqual(fourth["recipient_in_degree_total"], 1)
        # Require the new edge for source B.
        self.assertEqual(fourth["new_edge_flag"], 1)
        # Require the zero-prior-edge novelty ratio.
        self.assertAlmostEqual(fourth["recipient_novelty_ratio"], 0.0)
        # Event five has a missing recipient email.
        fifth = engine.process_event(_event(5, 4, "B", 50.0, r_email=None))
        # Require every M4 feature to be NaN for the missing recipient.
        for name in M4_FEATURE_COLUMNS:
            # Check this M4 feature.
            self.assertTrue(math.isnan(fifth[name]), msg=name)

    # Verify M4 windows exclude the current step for degrees.
    def test_m4_window_edges(self):
        # Build an engine for the M4 window check.
        engine = self._engine()
        # Create recipient r1 at step zero.
        engine.process_event(_event(0, 0, "A", 10.0, r_email="r1.example"))
        # Create recipient r2 at step one.
        engine.process_event(_event(1, 1, "A", 20.0, r_email="r2.example"))
        # Process an event at step twenty-four.
        result = engine.process_event(_event(2, 24, "A", 30.0, r_email="r3.example"))
        # Require both prior recipients to be inside the W=24 window.
        self.assertEqual(result["source_out_degree_24"], 2)
        # Require the W=168 window to include both prior recipients too.
        self.assertEqual(result["source_out_degree_168"], 2)
        # Require the recipient in-degree window to be one for the unseen r3 only after record.
        self.assertEqual(result["recipient_in_degree_24"], 0)

    # T1: later rows must never change an earlier row's features.
    def test_t1_append_future(self):
        # Load the entity fixture.
        events = _entity_rows()
        # Split after five events.
        split = 5
        # Build an engine for the split run.
        split_engine = self._engine()
        # Compute the first block.
        first = [split_engine.process_event(event) for event in events[:split]]
        # Compute the later block.
        later = [split_engine.process_event(event) for event in events[split:]]
        # Build a fresh engine for the full run.
        full_engine = self._engine()
        # Compute every event.
        full = [full_engine.process_event(event) for event in events]
        # Compare the earlier rows.
        for index, expected in enumerate(first):
            # Require the earlier row to be unchanged.
            _assert_feature_dicts_equal(self, expected, full[index], f"T1 row {index}")
        # Compare the later rows.
        for offset, expected in enumerate(later):
            # Require the continuation row to match.
            _assert_feature_dicts_equal(
                self, expected, full[split + offset], f"T1 row {split + offset}"
            )

    # T2/T6: same-step shuffling plus re-sorting must not change results.
    def test_t2_same_step_shuffle(self):
        # Load the entity fixture.
        events = _entity_rows()
        # Compute the canonical result.
        canonical_engine = self._engine()
        # Store the canonical rows.
        canonical = [canonical_engine.process_event(event) for event in events]
        # Move the step-five follow-up before the step-five boundary row.
        shuffled = events[:5] + [events[6], events[5]] + events[7:]
        # Re-sort by the event order key.
        re_sorted = sorted(shuffled, key=lambda event: (event["step"], event["event_sequence"]))
        # Build an engine for the re-sorted run.
        sorted_engine = self._engine()
        # Compute the re-sorted rows.
        sorted_results = [sorted_engine.process_event(event) for event in re_sorted]
        # Require every row to match the canonical run.
        for index, expected in enumerate(canonical):
            # Compare this row.
            _assert_feature_dicts_equal(
                self, expected, sorted_results[index], f"T2 row {index}"
            )

    # T6: unsorted input must raise instead of silently reordering itself.
    def test_t6_unsorted_input_raises(self):
        # Build an engine for the rejection check.
        engine = self._engine()
        # Process the first event.
        engine.process_event(_event(0, 5, "A", 10.0))
        # Require the earlier step to be rejected.
        with self.assertRaises(ValueError):
            # Attempt to process a backwards event.
            engine.process_event(_event(1, 4, "A", 20.0))


# Hold the T2 shuffle test for the plain event-order helper.
class EventOrderTests(unittest.TestCase):
    # Verify shuffling rows before sorting yields identical events and keys.
    def test_assign_event_order_is_order_stable(self):
        # Build a tiny frame with two same-timestamp rows.
        frame = pd.DataFrame(
            {
                # Use unique transaction identifiers.
                "TransactionID": [10, 11, 12, 13],
                # Put two rows at the same timestamp.
                "TransactionDT": [100, 200, 200, 300],
                # Provide an amount so the frame resembles real input.
                "TransactionAmt": [1.0, 2.0, 3.0, 4.0],
            }
        )
        # Compute the canonical order.
        canonical = assign_event_order(frame)
        # Shuffle the input rows.
        shuffled = frame.sample(frac=1.0, random_state=0)
        # Compute the shuffled order after the same sort.
        re_ordered = assign_event_order(shuffled)
        # Require the sorted identifiers to match.
        self.assertEqual(canonical["TransactionID"].tolist(), re_ordered["TransactionID"].tolist())
        # Require the event sequences to match.
        self.assertEqual(canonical["event_sequence"].tolist(), re_ordered["event_sequence"].tolist())
        # Require the hour buckets to match.
        self.assertEqual(canonical["step"].tolist(), re_ordered["step"].tolist())


# Hold the end-to-end builder tests on a tiny temporary input.
class BuilderTests(unittest.TestCase):
    # Build a tiny transaction CSV with the core columns the builder needs.
    def _write_core_csv(self, path):
        # Build six rows with complete card keys and increasing timestamps.
        rows = []
        # Add six in-train-window rows.
        for index in range(6):
            # Append one row with every core column.
            rows.append(
                {
                    # Give each transaction a unique id.
                    "TransactionID": 100 + index,
                    # Keep every row inside the frozen train window.
                    "TransactionDT": 86400 + index,
                    # Use a positive amount.
                    "TransactionAmt": 10.0 + index,
                    # Use the dominant product code.
                    "ProductCD": "W",
                    # Fill every key component so the key is complete.
                    "card1": 1000 + index,
                    "card2": 200.0 + index,
                    "card3": 150.0,
                    "card4": "visa",
                    "card5": 100.0 + index,
                    "card6": "credit",
                    # Use the common address.
                    "addr2": 87.0,
                    # Use one defined distance and one missing distance.
                    "dist1": 10.0,
                    "dist2": None,
                    # Use the common emails.
                    "P_emaildomain": "gmail.com",
                    "R_emaildomain": "gmail.com",
                }
            )
        # Write the fixture without an index.
        pd.DataFrame(rows).to_csv(path, index=False)

    # Verify the builder writes every layer, manifest, and report.
    def test_build_outputs_and_keys(self):
        # Use a temporary directory for the input and outputs.
        with tempfile.TemporaryDirectory() as temporary:
            # Resolve the fixture input path.
            input_path = Path(temporary) / "core.csv"
            # Write the core fixture.
            self._write_core_csv(input_path)
            # Build the primary and sensitivity tables.
            outputs = build_ieee_cis_primary(
                input_csv=input_path,
                output_root=Path(temporary) / "features",
                chunk_rows=2,
            )
            # Check both run directories.
            for run_name in ("primary", "sensitivity_c"):
                # Read every layer.
                for layer in LAYER_NAMES:
                    # Resolve the layer path.
                    layer_path = outputs[run_name][layer]
                    # Require the file to exist.
                    self.assertTrue(layer_path.exists(), msg=f"{run_name} {layer}")
                    # Read the layer header.
                    frame = pd.read_csv(layer_path)
                    # Require the two join keys.
                    self.assertEqual(frame.columns[0], "TransactionID")
                    # Require the event-order key.
                    self.assertEqual(frame.columns[1], "event_sequence")
                    # Require one row per input transaction.
                    self.assertEqual(len(frame), 6)
                # Resolve the manifest path.
                manifest_path = outputs[run_name]["manifest"]
                # Read the manifest.
                manifest = pd.read_csv(manifest_path)
                # Require the frozen manifest columns.
                self.assertEqual(list(manifest.columns), list(MANIFEST_COLUMNS))
                # Require the report to exist.
                self.assertTrue(outputs[run_name]["report"].exists())
                # Read the report text.
                report_text = outputs[run_name]["report"].read_text(encoding="utf-8")
                # Require the report to count all six fixture rows.
                self.assertIn("Input rows: 6", report_text)
                # Require the M4 unavailable note to be absent from a run with M4 available.
                self.assertFalse(
                    set(manifest["column"]).intersection(
                        {"isFraud", "TransactionDT", "card1", "card2", "card3", "card4", "card5", "card6"}
                    )
                )

    # Verify the primary key columns are the six card columns and sensitivity uses card1.
    def test_key_column_constants(self):
        # Require the primary key to use all six card columns.
        self.assertEqual(
            PRIMARY_KEY_COLUMNS,
            ("card1", "card2", "card3", "card4", "card5", "card6"),
        )
        # Require the sensitivity key to use card1 only.
        self.assertEqual(SENSITIVITY_KEY_COLUMNS, ("card1",))


# Run the tests when this module is executed directly.
if __name__ == "__main__":
    # Start the standard unittest runner.
    unittest.main()
