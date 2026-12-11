# Purpose: Verify the stateful feature engine against append-future, batch-vs-stream, hand-computed, label, and order tests.
# Inputs: Tiny hand-made event fixtures and temporary CSV files; no real PaySim or synthetic_ato data is read.
# Outputs: unittest pass/fail results for T1-T5 from docs/feature-spec.md section 7.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_features_engine -v
# Used by: the F1 leak tests and the full repository test suite.

# Use math for NaN checks and for hand-written log expressions in expected values.
import math

# Use temporary directories so fixture CSV files never touch the repository.
import tempfile

# Use unittest to match the existing repository test style.
import unittest

# Resolve temporary paths with pathlib.
from pathlib import Path

# Build and compare fixture CSVs with pandas like the rest of the data layer.
import pandas as pd

# Import the forbidden label, audit, and balance sets from the engine contract.
from src.feature_engineering.step01_state_engine import (
    FORBIDDEN_BALANCE_KEYS,
    FORBIDDEN_EVENT_KEYS,
    LAYER_FEATURE_COLUMNS,
    StateEngine,
)

# Import the driver and use it for the batch-versus-stream and leak checks.
from src.feature_engineering.step02_build_feature_tables import build_feature_tables

# Import the layer names so the tests loop over exactly the output files the driver writes.
from src.feature_engineering.config import LAYER_NAMES


# Build the 13-event hand fixture used by T1, T3, and T5.
def _events():
    # Return a fresh list so a test cannot mutate another test's fixture.
    return [
        # Event 0: first S1 event to R1, a cold-start CASH_OUT.
        {"step": 1, "event_sequence": 0, "nameOrig": "S1", "nameDest": "R1", "type": "CASH_OUT", "amount": 100.0},
        # Event 1: second S1 event to R1, still cold.
        {"step": 2, "event_sequence": 1, "nameOrig": "S1", "nameDest": "R1", "type": "CASH_OUT", "amount": 100.0},
        # Event 2: third S1 event to R1, still cold.
        {"step": 3, "event_sequence": 2, "nameOrig": "S1", "nameDest": "R1", "type": "CASH_OUT", "amount": 100.0},
        # Event 3: fourth S1 event, first to R2.
        {"step": 4, "event_sequence": 3, "nameOrig": "S1", "nameDest": "R2", "type": "CASH_OUT", "amount": 100.0},
        # Event 4: fifth S1 event to R2.
        {"step": 5, "event_sequence": 4, "nameOrig": "S1", "nameDest": "R2", "type": "CASH_OUT", "amount": 100.0},
        # Event 5: sixth S1 event to R2, the first event with prior_count at the cold threshold.
        {"step": 6, "event_sequence": 5, "nameOrig": "S1", "nameDest": "R2", "type": "CASH_OUT", "amount": 100.0},
        # Event 6: S1 changes to TRANSFER and pays a new R3; W=6 includes steps 5 and 6.
        {"step": 11, "event_sequence": 6, "nameOrig": "S1", "nameDest": "R3", "type": "TRANSFER", "amount": 200.0},
        # Event 7: same-step S1 event to R1; only sender_tx_count_this_step sees event 6.
        {"step": 11, "event_sequence": 7, "nameOrig": "S1", "nameDest": "R1", "type": "TRANSFER", "amount": 50.0},
        # Event 8: first S2 event, a cold start paying R1.
        {"step": 13, "event_sequence": 8, "nameOrig": "S2", "nameDest": "R1", "type": "PAYMENT", "amount": 30.0},
        # Event 9: first S2 event to R2, still cold.
        {"step": 14, "event_sequence": 9, "nameOrig": "S2", "nameDest": "R2", "type": "PAYMENT", "amount": 40.0},
        # Event 10: step 30 makes step 6 exactly 24 steps earlier, the W=24 lower bound.
        {"step": 30, "event_sequence": 10, "nameOrig": "S1", "nameDest": "R2", "type": "CASH_OUT", "amount": 70.0},
        # Event 11: first S3 event, a cold start paying R3.
        {"step": 31, "event_sequence": 11, "nameOrig": "S3", "nameDest": "R3", "type": "DEBIT", "amount": 500.0},
        # Event 12: S2 pays a new R3, exercising recipient burst and cold-start NaNs.
        {"step": 32, "event_sequence": 12, "nameOrig": "S2", "nameDest": "R3", "type": "TRANSFER", "amount": 60.0},
        # Event 13: S1 pays R3 in the same step, exercising recipient_in_degree_this_step.
        {"step": 32, "event_sequence": 13, "nameOrig": "S1", "nameDest": "R3", "type": "CASH_OUT", "amount": 80.0},
    ]


# Compare one actual feature to a hand-written expected value, treating NaN as equal to NaN.
def _assert_features(testcase, actual, expected, label):
    # Check only the expected keys so a test can assert a focused slice of features.
    for name, expected_value in expected.items():
        # Fail clearly when the engine omitted a feature.
        testcase.assertIn(name, actual, msg=f"{label}: missing feature {name}")
        # Read the actual value once.
        actual_value = actual[name]
        # Treat two NaNs as equal because the engine uses NaN for undefined cold-start values.
        if isinstance(expected_value, float) and math.isnan(expected_value):
            # Require the actual value to be a NaN float.
            testcase.assertTrue(
                isinstance(actual_value, float) and math.isnan(actual_value),
                msg=f"{label}: {name} expected NaN, got {actual_value!r}",
            )
        # Compare float values with a tight tolerance for log and ratio arithmetic.
        elif isinstance(expected_value, float):
            # Use twelve decimal places to catch real errors while allowing normal float noise.
            testcase.assertAlmostEqual(
                actual_value,
                expected_value,
                places=12,
                msg=f"{label}: {name}",
            )
        # Compare integers and flags exactly.
        else:
            # Require exact equality for counts and one-hot columns.
            testcase.assertEqual(actual_value, expected_value, msg=f"{label}: {name}")


# Compare two full feature dicts, treating NaN as equal to NaN.
def _assert_feature_dicts_equal(testcase, left, right, label):
    # Require both dicts to expose the same feature names.
    testcase.assertEqual(set(left.keys()), set(right.keys()), msg=f"{label}: feature keys")
    # Compare every feature value with the NaN-aware helper.
    for name in left.keys():
        # Build one-key dicts so the shared helper handles floats, ints, and NaNs.
        _assert_features(testcase, left, {name: right[name]}, label)


# Write a Model B fixture CSV with only the columns the driver should read.
def _write_model_b_csv(path, events, extra_columns=None):
    # Start each row from the six engine fields plus event_sequence.
    rows = [dict(event) for event in events]
    # Add any extra label or balance columns needed for the leak test.
    for column_name, column_value in (extra_columns or {}).items():
        # Give every row the same harmless fixture value.
        for row in rows:
            # Add the extra column value to this row.
            row[column_name] = column_value
    # Choose a stable column order for the fixture CSV.
    columns = [
        "step",
        "event_sequence",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
    ] + list((extra_columns or {}).keys())
    # Write the fixture without an index.
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


# Group the engine's feature output into the four layer row lists for stream comparison.
def _stream_layers(events):
    # Start one engine so state is identical to the batch driver.
    engine = StateEngine()
    # Prepare an empty row list for each layer.
    layer_rows = {layer: [] for layer in LAYER_NAMES}
    # Feed each event one at a time in the same order.
    for event in events:
        # Use only the six allowed engine fields.
        features = engine.process_event(
            {
                "step": event["step"],
                "event_sequence": event["event_sequence"],
                "nameOrig": event["nameOrig"],
                "nameDest": event["nameDest"],
                "type": event["type"],
                "amount": event["amount"],
            }
        )
        # Add the event row to every layer.
        for layer in LAYER_NAMES:
            # Put event_sequence first and feature columns in manifest order.
            layer_rows[layer].append(
                [event["event_sequence"]]
                + [features[name] for name in LAYER_FEATURE_COLUMNS[layer]]
            )
    # Return the stream rows for all layers.
    return layer_rows


# Build a stream DataFrame with the dtypes pandas infers after reading a CSV.
def _stream_frame(layer, rows):
    # Create the frame with the key followed by the layer columns.
    frame = pd.DataFrame(rows, columns=["event_sequence"] + LAYER_FEATURE_COLUMNS[layer])
    # Return the frame; pandas infers CSV dtypes the same way for both sides of the comparison.
    return frame


# Hold the five required F1 leak tests.
class FeatureEngineTests(unittest.TestCase):
    # T1: later rows must never change an earlier row's features.
    def test_t1_append_future_does_not_change_earlier_rows(self) -> None:
        # Load the hand fixture.
        events = _events()
        # Split the fixture after eight events.
        split_index = 8
        # Create one engine for the split run.
        split_engine = StateEngine()
        # Compute the first block.
        first_block = [split_engine.process_event(event) for event in events[:split_index]]
        # Compute the later block with the same engine so state continues.
        later_block = [split_engine.process_event(event) for event in events[split_index:]]
        # Create a fresh engine for the full run.
        full_engine = StateEngine()
        # Compute every event in one run.
        full_block = [full_engine.process_event(event) for event in events]
        # Compare each earlier row with the same row from the full run.
        for index, expected in enumerate(first_block):
            # Check that appending later rows did not change this row.
            _assert_feature_dicts_equal(
                self, expected, full_block[index], f"T1 row {index}"
            )
        # Compare each later row too so the split run equals the full run everywhere.
        for offset, expected in enumerate(later_block):
            # Locate the matching row in the full run.
            full_index = split_index + offset
            # Check that the continuation rows match as well.
            _assert_feature_dicts_equal(
                self, expected, full_block[full_index], f"T1 row {full_index}"
            )

    # T2: the chunked batch driver must match one-event-at-a-time processing exactly.
    def test_t2_batch_equals_stream(self) -> None:
        # Load the hand fixture.
        events = _events()
        # Use a temporary directory for the input CSV and output tables.
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Build the temporary input path.
            input_path = Path(tmp_dir) / "input.csv"
            # Write the fixture as a Model B CSV.
            _write_model_b_csv(input_path, events)
            # Build the feature tables with a tiny chunk size to force chunk boundaries.
            output = build_feature_tables(
                input_path=input_path,
                model="B",
                output_dir=Path(tmp_dir) / "features",
                chunk_rows=5,
            )
            # Build the expected stream rows one event at a time.
            stream_rows = _stream_layers(events)
            # Check every layer.
            for layer in LAYER_NAMES:
                # Read the driver output.
                actual = pd.read_csv(output[layer])
                # Build the expected frame with the same dtypes.
                expected = _stream_frame(layer, stream_rows[layer])
                # Require exactly equal values and dtypes.
                pd.testing.assert_frame_equal(expected, actual, check_exact=True)

    # T3: every feature must match hand-computed values on the tiny fixture.
    def test_t3_hand_computed_fixture(self) -> None:
        # Load the hand fixture.
        events = _events()
        # Run every event through one engine.
        engine = StateEngine()
        # Store each event's features by index.
        results = [engine.process_event(event) for event in events]

        # Event 0 is the first ever event: all baseline-dependent features are cold NaNs.
        expected_first = {
            "sender_prior_count": 0,
            "has_history": 0,
            "sender_tx_count_1": 0,
            "sender_tx_count_6": 0,
            "sender_tx_count_24": 0,
            "sender_tx_count_168": 0,
            "sender_amount_sum_1": 0.0,
            "sender_amount_sum_6": 0.0,
            "sender_amount_sum_24": 0.0,
            "sender_amount_sum_168": 0.0,
            "sender_distinct_recipients_1": 0,
            "sender_distinct_recipients_6": 0,
            "sender_distinct_recipients_24": 0,
            "sender_distinct_recipients_168": 0,
            "sender_tx_count_this_step": 0,
            # No prior sender event means the step gap is undefined.
            "sender_steps_since_last_tx": math.nan,
            # The sender is cold, so the ratio is undefined.
            "amount_to_prior_median": math.nan,
            # The recipient was never paid by S1, so the flag is defined and one.
            "new_recipient_flag": 1,
            # The sender is cold, so the type share is undefined.
            "rare_type_flag": math.nan,
            # The sender is cold, so the hour histogram is baseline-dependent.
            "off_hours_surprisal": math.nan,
            "recipient_in_degree_24h": 0,
            "recipient_in_degree_total": 0,
            # No earlier event to this recipient in this step.
            "recipient_in_degree_this_step": 0,
            "recipient_distinct_senders_total": 0,
            "recipient_age_steps": 0,
            # 0 / (0 / 7 + 1) = 0.
            "recipient_burst_ratio": 0.0,
        }
        # Check the cold-start row.
        _assert_features(self, results[0], expected_first, "T3 row 0")

        # Event 6 has six prior CASH_OUT events of 100, current TRANSFER of 200 at step 11.
        expected_transfer = {
            "amount": 200.0,
            # log1p(200) = ln(1 + 200) = ln(201).
            "log_amount": math.log1p(200.0),
            "type_CASH_IN": 0,
            "type_CASH_OUT": 0,
            "type_DEBIT": 0,
            "type_PAYMENT": 0,
            "type_TRANSFER": 1,
            # 11 mod 24 = 11.
            "hour_of_day": 11,
            # (11 // 24) mod 7 = 0.
            "day_of_week": 0,
            "sender_prior_count": 6,
            # Six prior sender events is at least the cold-start threshold of five.
            "has_history": 1,
            # W=1 window [10, 10] contains no prior S1 event.
            "sender_tx_count_1": 0,
            # W=6 window [5, 10] contains steps 5 and 6, so two events.
            "sender_tx_count_6": 2,
            # W=24 window [-13, 10] contains steps 1-6, so six events.
            "sender_tx_count_24": 6,
            # W=168 also contains steps 1-6, so six events.
            "sender_tx_count_168": 6,
            "sender_amount_sum_1": 0.0,
            # 100 + 100 = 200 in W=6.
            "sender_amount_sum_6": 200.0,
            # Six times 100 = 600 in W=24.
            "sender_amount_sum_24": 600.0,
            # The week window also totals 600.
            "sender_amount_sum_168": 600.0,
            "sender_distinct_recipients_1": 0,
            # Both W=6 events went to R2.
            "sender_distinct_recipients_6": 1,
            # W=24 events went to R1 and R2.
            "sender_distinct_recipients_24": 2,
            "sender_distinct_recipients_168": 2,
            # No earlier same-step event at this point.
            "sender_tx_count_this_step": 0,
            # 11 - 6 = 5.
            "sender_steps_since_last_tx": 5,
            # Prior amounts are six 100s, median 100; 200 / 100 = 2.
            "amount_to_prior_median": 2.0,
            # R3 was never paid by S1 before.
            "new_recipient_flag": 1,
            # TRANSFER prior share is 0 / 6 = 0, below 0.10.
            "rare_type_flag": 1.0,
            # -log((0 + 1) / (6 + 24)) = -log(1/30) = log(30).
            "off_hours_surprisal": math.log(30.0),
            # R3 has no prior incoming event.
            "recipient_in_degree_24h": 0,
            "recipient_in_degree_total": 0,
            # Event 6 is the first event at this step, so no earlier same-step event exists.
            "recipient_in_degree_this_step": 0,
            "recipient_distinct_senders_total": 0,
            "recipient_age_steps": 0,
            # 0 / (0 / 7 + 1) = 0.
            "recipient_burst_ratio": 0.0,
        }
        # Check the full non-cold TRANSFER row.
        _assert_features(self, results[6], expected_transfer, "T3 row 6")

        # Event 7 is the same-step follow-up TRANSFER of 50 at step 11.
        expected_same_step = {
            # The window excludes event 6 because it is in the current step.
            "sender_tx_count_6": 2,
            "sender_amount_sum_6": 200.0,
            "sender_distinct_recipients_6": 1,
            # Event 6 is earlier in the same step, so this-step count is one.
            "sender_tx_count_this_step": 1,
            # The last prior sender step is the same step, so the gap is zero.
            "sender_steps_since_last_tx": 0,
            # Prior amounts are six 100s and one 200; median is 100; 50 / 100 = 0.5.
            "amount_to_prior_median": 0.5,
            # R1 was paid by S1 earlier, so this is not a new recipient.
            "new_recipient_flag": 0,
            # TRANSFER prior share is 1 / 7, above 0.10.
            "rare_type_flag": 0.0,
            # -log((1 + 1) / (7 + 24)) = -log(2/31) = log(15.5).
            "off_hours_surprisal": math.log(15.5),
            # R1 has prior events at steps 1, 2, and 3; all are inside W=24 at step 11.
            "recipient_in_degree_24h": 3,
            "recipient_in_degree_total": 3,
            # The earlier same-step event 6 went to R3, not R1.
            "recipient_in_degree_this_step": 0,
            "recipient_distinct_senders_total": 1,
            # 11 - 1 = 10.
            "recipient_age_steps": 10,
            # 3 / (3 / 7 + 1) = 3 / (10/7) = 2.1.
            "recipient_burst_ratio": 2.1,
        }
        # Check the same-step row.
        _assert_features(self, results[7], expected_same_step, "T3 row 7")

        # Event 10 is S1's CASH_OUT of 70 at step 30, exercising the W=24 lower boundary.
        expected_boundary = {
            "amount": 70.0,
            # log1p(70) = ln(1 + 70) = ln(71).
            "log_amount": math.log1p(70.0),
            "type_CASH_IN": 0,
            "type_CASH_OUT": 1,
            "type_DEBIT": 0,
            "type_PAYMENT": 0,
            "type_TRANSFER": 0,
            # 30 mod 24 = 6.
            "hour_of_day": 6,
            # (30 // 24) mod 7 = 1.
            "day_of_week": 1,
            "sender_prior_count": 8,
            "has_history": 1,
            # W=1 window [29, 29] is empty.
            "sender_tx_count_1": 0,
            # W=6 window [24, 29] is empty.
            "sender_tx_count_6": 0,
            # W=24 window [6, 29] includes step 6 exactly and both step-11 events, so three.
            "sender_tx_count_24": 3,
            # W=168 window [-138, 29] includes all eight prior S1 events.
            "sender_tx_count_168": 8,
            "sender_amount_sum_1": 0.0,
            "sender_amount_sum_6": 0.0,
            # 100 + 200 + 50 = 350 in W=24.
            "sender_amount_sum_24": 350.0,
            # Six 100s plus 200 plus 50 = 850 in W=168.
            "sender_amount_sum_168": 850.0,
            "sender_distinct_recipients_1": 0,
            "sender_distinct_recipients_6": 0,
            # W=24 recipients are R2 (step 6), R3 (step 11), and R1 (step 11).
            "sender_distinct_recipients_24": 3,
            "sender_distinct_recipients_168": 3,
            "sender_tx_count_this_step": 0,
            # 30 - 11 = 19.
            "sender_steps_since_last_tx": 19,
            # Prior amounts sorted are 50, six 100s, 200; the two middle values average to 100; 70 / 100 = 0.7.
            "amount_to_prior_median": 0.7,
            # S1 paid R2 at steps 4, 5, and 6 before.
            "new_recipient_flag": 0,
            # CASH_OUT prior share is 6 / 8 = 0.75, above 0.10.
            "rare_type_flag": 0.0,
            # -log((1 + 1) / (8 + 24)) = -log(2/32) = log(16).
            "off_hours_surprisal": math.log(16.0),
            # R2 prior events at steps 4, 5, 6, and 14; W=24 keeps steps 6 and 14.
            "recipient_in_degree_24h": 2,
            "recipient_in_degree_total": 4,
            # No earlier event to R2 in step 30.
            "recipient_in_degree_this_step": 0,
            # R2 received from S1 and S2.
            "recipient_distinct_senders_total": 2,
            # 30 - 4 = 26.
            "recipient_age_steps": 26,
            # 2 / (4 / 7 + 1) = 2 / (11/7) = 14/11.
            "recipient_burst_ratio": 14.0 / 11.0,
        }
        # Check the window-boundary row.
        _assert_features(self, results[10], expected_boundary, "T3 row 10")

        # Event 12 is S2's cold-start TRANSFER to R3 at step 32.
        expected_cold_recipient = {
            # S2 has two prior events, so the baseline-dependent features stay NaN.
            "sender_prior_count": 2,
            "has_history": 0,
            "amount_to_prior_median": math.nan,
            "rare_type_flag": math.nan,
            "off_hours_surprisal": math.nan,
            # S2 never paid R3 before.
            "new_recipient_flag": 1,
            # S2 prior events at steps 13 and 14 are both inside W=24 at step 32.
            "sender_tx_count_24": 2,
            # 30 + 40 = 70 in W=24.
            "sender_amount_sum_24": 70.0,
            # The two prior recipients are R1 and R2.
            "sender_distinct_recipients_24": 2,
            # 32 - 14 = 18.
            "sender_steps_since_last_tx": 18,
            # R3 prior events at steps 11 and 31 are both inside W=24 at step 32.
            "recipient_in_degree_24h": 2,
            "recipient_in_degree_total": 2,
            # Event 12 is the first event to R3 in step 32, so this-step count is zero.
            "recipient_in_degree_this_step": 0,
            # R3 received from S1 and S3.
            "recipient_distinct_senders_total": 2,
            # 32 - 11 = 21.
            "recipient_age_steps": 21,
            # 2 / (2 / 7 + 1) = 2 / (9/7) = 14/9.
            "recipient_burst_ratio": 14.0 / 9.0,
        }
        # Check the cold-start recipient row.
        _assert_features(self, results[12], expected_cold_recipient, "T3 row 12")

        # Event 13 is S1's same-step CASH_OUT of 80 to R3 at step 32.
        expected_recipient_same_step = {
            "amount": 80.0,
            # log1p(80) = ln(1 + 80) = ln(81).
            "log_amount": math.log1p(80.0),
            "type_CASH_IN": 0,
            "type_CASH_OUT": 1,
            "type_DEBIT": 0,
            "type_PAYMENT": 0,
            "type_TRANSFER": 0,
            # 32 mod 24 = 8.
            "hour_of_day": 8,
            # (32 // 24) mod 7 = 1.
            "day_of_week": 1,
            # S1 had nine prior events through step 30.
            "sender_prior_count": 9,
            "has_history": 1,
            # W=1 window [31, 31] is empty.
            "sender_tx_count_1": 0,
            # W=6 window [26, 31] keeps only the step-30 event.
            "sender_tx_count_6": 1,
            "sender_amount_sum_6": 70.0,
            # W=24 window [8, 31] keeps the two step-11 events and the step-30 event.
            "sender_tx_count_24": 3,
            # 200 + 50 + 70 = 320 in W=24.
            "sender_amount_sum_24": 320.0,
            # W=24 recipients are R3, R1, and R2.
            "sender_distinct_recipients_24": 3,
            # W=168 keeps six 100s, two step-11 events, and the step-30 event.
            "sender_tx_count_168": 9,
            # 600 + 200 + 50 + 70 = 920 in W=168.
            "sender_amount_sum_168": 920.0,
            "sender_distinct_recipients_168": 3,
            # S1 has no earlier event in step 32.
            "sender_tx_count_this_step": 0,
            # 32 - 30 = 2.
            "sender_steps_since_last_tx": 2,
            # Prior amounts are 50, 70, six 100s, and 200; median is 100; 80 / 100 = 0.8.
            "amount_to_prior_median": 0.8,
            # S1 already paid R3 at step 11.
            "new_recipient_flag": 0,
            # CASH_OUT prior share is 7 / 9, above 0.10.
            "rare_type_flag": 0.0,
            # -log((0 + 1) / (9 + 24)) = -log(1/33) = log(33).
            "off_hours_surprisal": math.log(33.0),
            # R3 has windows flushed at steps 11 and 31; both are inside W=24 at step 32.
            "recipient_in_degree_24h": 2,
            # Prior R3 events are steps 11, 31, and the same-step event 12.
            "recipient_in_degree_total": 3,
            # Event 12 was an earlier same-step event to R3.
            "recipient_in_degree_this_step": 1,
            # R3 received from S1, S3, and S2.
            "recipient_distinct_senders_total": 3,
            # 32 - 11 = 21.
            "recipient_age_steps": 21,
            # 2 / (2 / 7 + 1) = 2 / (9/7) = 14/9.
            "recipient_burst_ratio": 14.0 / 9.0,
        }
        # Check the recipient same-step row.
        _assert_features(
            self, results[13], expected_recipient_same_step, "T3 row 13"
        )

    # T4: no label or audit column may appear in an output or manifest, and the engine rejects labels.
    def test_t4_no_label_or_audit_columns(self) -> None:
        # Load the hand fixture.
        events = _events()
        # Build the full forbidden set for output columns, including raw IDs.
        forbidden_columns = (
            set(FORBIDDEN_EVENT_KEYS)
            | set(FORBIDDEN_BALANCE_KEYS)
            | {"nameOrig", "nameDest"}
        )
        # Use a temporary directory for the leak fixture and output tables.
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Build the temporary input path.
            input_path = Path(tmp_dir) / "input.csv"
            # Add every forbidden kind of column with harmless fixture values.
            extra_columns = {
                "isFraud": 0,
                "isFlaggedFraud": 0,
                "isATO": 0,
                "ato_scenario": "normal_history",
                "account_compromised": 0,
                "dataset_source": "synthetic",
                "window": "history",
                "recipient_kind": "favourite",
                "ato_signals": "normal",
                "oldbalanceOrg": 1.0,
                "newbalanceOrig": 2.0,
                "oldbalanceDest": 3.0,
                "newbalanceDest": 4.0,
            }
            # Write a Model B fixture that contains label, audit, and balance columns.
            _write_model_b_csv(input_path, events, extra_columns=extra_columns)
            # Run the driver and get the output paths.
            output = build_feature_tables(
                input_path=input_path,
                model="B",
                output_dir=Path(tmp_dir) / "features",
                chunk_rows=4,
            )
            # Check every layer output for forbidden columns.
            for layer in LAYER_NAMES:
                # Read only the header so the check is explicit.
                header = pd.read_csv(output[layer], nrows=0).columns.tolist()
                # Require the output columns to be disjoint from the forbidden set.
                self.assertTrue(
                    set(header).isdisjoint(forbidden_columns),
                    msg=f"T4 {layer} leaked forbidden columns: {set(header) & forbidden_columns}",
                )
            # Read the manifest.
            manifest = pd.read_csv(output["manifest"])
            # Require every manifest feature name to be disjoint from the forbidden set.
            self.assertTrue(
                set(manifest["column"]).isdisjoint(forbidden_columns),
                msg=f"T4 manifest leaked forbidden columns: {set(manifest['column']) & forbidden_columns}",
            )
            # Build a valid event as the base for the rejection checks.
            base_event = {
                "step": 1,
                "event_sequence": 0,
                "nameOrig": "S1",
                "nameDest": "R1",
                "type": "CASH_OUT",
                "amount": 10.0,
            }
        # Check that every forbidden label or audit key is rejected by the engine.
        for forbidden_key in FORBIDDEN_EVENT_KEYS:
            # Create a fresh engine for this rejection check.
            engine = StateEngine()
            # Copy the valid event and add the forbidden key.
            bad_event = dict(base_event)
            # Add the forbidden label or audit field.
            bad_event[forbidden_key] = 0
            # Require a clear error instead of silently accepting the leak.
            with self.assertRaises(ValueError):
                # Attempt to process the invalid event.
                engine.process_event(bad_event)
        # Check that every forbidden balance key is rejected by the engine.
        for forbidden_key in FORBIDDEN_BALANCE_KEYS:
            # Create a fresh engine for this rejection check.
            engine = StateEngine()
            # Copy the valid event and add the forbidden key.
            bad_event = dict(base_event)
            # Add the forbidden balance field.
            bad_event[forbidden_key] = 0.0
            # Require a clear error instead of silently accepting the leak.
            with self.assertRaises(ValueError):
                # Attempt to process the invalid event.
                engine.process_event(bad_event)

    # T5: same-step shuffling plus re-sorting must not change results, and unsorted input must raise.
    def test_t5_same_step_order(self) -> None:        # Load the hand fixture.
        events = _events()
        # Compute the canonical result first.
        canonical_engine = StateEngine()
        # Store the canonical feature rows.
        canonical = [canonical_engine.process_event(event) for event in events]
        # Swap the two step-11 events to simulate shuffled same-step input order.
        shuffled = events[:6] + [events[7], events[6]] + events[8:]
        # Re-sort by the event order key to undo the same-step shuffle.
        re_sorted = sorted(shuffled, key=lambda event: (event["step"], event["event_sequence"]))
        # Create an engine for the re-sorted run.
        sorted_engine = StateEngine()
        # Compute the re-sorted results.
        sorted_results = [sorted_engine.process_event(event) for event in re_sorted]
        # Require the re-sorted run to match the canonical run exactly.
        for index, expected in enumerate(canonical):
            # Compare each row with the NaN-aware helper.
            _assert_feature_dicts_equal(
                self, expected, sorted_results[index], f"T5 row {index}"
            )
        # Create an engine for the deliberately unsorted run.
        unsorted_engine = StateEngine()
        # Require the engine to reject the same-step order that moves backwards.
        with self.assertRaises(ValueError):
            # Feed the shuffled list without re-sorting.
            for event in shuffled:
                # Process the next out-of-order event.
                unsorted_engine.process_event(event)

    # T6 (F3): exact offline pruning must not change any feature table row.
    def test_t6_pruned_equals_unpruned_model_a(self) -> None:
        # Build a PaySim-style fixture with repeated and single-use accounts.
        events = [
            # Event 0: C0001 pays M0001 once in a non-emitted PAYMENT row.
            {"step": 1, "event_sequence": 0, "nameOrig": "C0001", "nameDest": "M0001", "type": "PAYMENT", "amount": 10.0},
            # Event 1: C0001 appears again, so its sender state must be retained.
            {"step": 2, "event_sequence": 1, "nameOrig": "C0001", "nameDest": "C0002", "type": "TRANSFER", "amount": 20.0},
            # Event 2: C0002 is a one-off sender to the repeated recipient M0001.
            {"step": 2, "event_sequence": 2, "nameOrig": "C0002", "nameDest": "M0001", "type": "CASH_OUT", "amount": 30.0},
            # Event 3: C0001 pays M0001 in the same step as event 2.
            {"step": 2, "event_sequence": 3, "nameOrig": "C0001", "nameDest": "M0001", "type": "CASH_OUT", "amount": 40.0},
            # Event 4: a one-off sender and one-off recipient pair.
            {"step": 3, "event_sequence": 4, "nameOrig": "C0003", "nameDest": "M0002", "type": "TRANSFER", "amount": 50.0},
            # Event 5: C0001 pays a brand-new recipient and is seen for the last time.
            {"step": 4, "event_sequence": 5, "nameOrig": "C0001", "nameDest": "C0004", "type": "CASH_OUT", "amount": 60.0},
            # Event 6: C0002 appears a second time, so its state must be retained too.
            {"step": 5, "event_sequence": 6, "nameOrig": "C0002", "nameDest": "M0001", "type": "TRANSFER", "amount": 70.0},
            # Event 7: a non-emitted DEBIT row keeps the emission filter exercised.
            {"step": 6, "event_sequence": 7, "nameOrig": "C0004", "nameDest": "M0002", "type": "DEBIT", "amount": 80.0},
        ]
        # Use a temporary directory for the fixture and both output trees.
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Build the temporary input path.
            input_path = Path(tmp_dir) / "input.csv"
            # Write the fixture; Model A ignores the event_sequence column.
            _write_model_b_csv(input_path, events)
            # Run the default unpruned path first.
            unpruned = build_feature_tables(
                input_path=input_path,
                model="A",
                output_dir=Path(tmp_dir) / "unpruned",
                chunk_rows=3,
            )
            # Run the exact offline pruning path on the same fixture.
            pruned = build_feature_tables(
                input_path=input_path,
                model="A",
                output_dir=Path(tmp_dir) / "pruned",
                chunk_rows=3,
                prune_state=True,
            )
            # Require every layer file to be byte-for-byte equal in values and dtypes.
            for layer in LAYER_NAMES:
                # Read the unpruned layer table.
                expected = pd.read_csv(unpruned[layer])
                # Read the pruned layer table.
                actual = pd.read_csv(pruned[layer])
                # Compare the full frames exactly.
                pd.testing.assert_frame_equal(
                    expected,
                    actual,
                    check_exact=True,
                    obj=f"T6 {layer}",
                )


# Run the feature tests when this file is executed directly.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
