# Purpose: Verify the K3 model adapter, comparison helper, flag boundary, label-free table reader, and broker commit semantic.
# Inputs: Tiny in-memory fixtures, dummy estimators, temporary feature tables, and K2 broker/scorer classes; no real model is loaded.
# Outputs: unittest pass/fail results for the K3 equivalence gate.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_streaming_equivalence -v
# Used by: the K3 streaming equivalence gate and the full repository test suite.

# Use unittest to match the repository test style.
import unittest

# Use paths to read the fake broker source and temporary files.
from pathlib import Path

# Use numpy for tiny comparison matrices and estimator output.
import numpy as np

# Use pandas only for the dummy estimator's batch frame.
import pandas as pd

# Use temporary directories for the tiny feature-table fixture.
import tempfile

# Use unittest.mock to capture the exact read_csv arguments.
from unittest import mock


# Build a tiny estimator that records the feature order and returns a known probability.
class _OrderingEstimator:
    # Start with no recorded feature columns.
    def __init__(self):
        # Store the columns seen by the last predict_proba call.
        self.columns_seen = None

    # Return a probability based on named columns so column order is observable.
    def predict_proba(self, frame):
        # Record the exact columns and order passed by the adapter.
        self.columns_seen = list(frame.columns)
        # Compute a deterministic probability from the selected two columns.
        probability = (
            frame["sender_prior_count"].to_numpy(dtype=float) * 0.2
            + frame["amount"].to_numpy(dtype=float) * 0.1
        )
        # Stack the complement and probability to match a classifier's predict_proba shape.
        return np.column_stack([1.0 - probability, probability])


# Hold the K3 equivalence tests.
class StreamingEquivalenceTests(unittest.TestCase):
    # Check that the adapter selects features in recorded order and matches a batch row.
    def test_score_adapter_selects_features_in_recorded_order(self):
        # Import the adapter here so the red run reports the missing implementation directly.
        from src.streaming.model_adapter import FrozenModelAdapter

        # Build the dummy estimator that records the DataFrame columns.
        estimator = _OrderingEstimator()
        # Declare the recorded feature order deliberately different from the input mapping order.
        feature_names = ["sender_prior_count", "amount"]
        # Build the adapter with the dummy estimator and threshold.
        adapter = FrozenModelAdapter(estimator, feature_names, threshold=0.5)
        # Supply the features out of order and include an ignored extra key.
        stream_features = {"amount": 10.0, "ignored": 99.0, "sender_prior_count": 2.0}
        # Score the single stream event through the adapter.
        adapter_score = adapter.score_row(stream_features)
        # Build the batch row frame using the recorded feature order.
        batch_row = pd.DataFrame([[2.0, 10.0]], columns=feature_names)
        # Score the same batch row directly with the model.
        batch_score = float(estimator.predict_proba(batch_row)[0, 1])
        # Assert the adapter used the recorded order, not the mapping insertion order.
        self.assertEqual(estimator.columns_seen, feature_names)
        # Assert the adapter score equals the batch model score.
        self.assertEqual(adapter_score, batch_score)

    # Check that the comparison helper passes identical matrices and fails on each mutation.
    def test_compare_helper_passes_identical_and_fails_mutations(self):
        # Import the helper and its mismatch exception from the script module.
        from src.streaming.step01_verify_equivalence import (
            EquivalenceMismatch,
            compare_feature_chunk,
        )

        # Build a tiny expected matrix with a matching NaN position.
        expected = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=float)
        # Build an identical actual matrix.
        actual = expected.copy()
        # Compare the identical matrices and expect no exception.
        result = compare_feature_chunk(expected, actual, ["a", "b"], tolerance=1e-9)
        # Assert both rows and every maximum difference were reported.
        self.assertEqual(result["rows"], 2)
        # Assert the helper reports zero difference for matching values.
        self.assertEqual(result["max_abs_diff"], {"a": 0.0, "b": 0.0})
        # Mutate one finite value by 1e-6 and expect a mismatch.
        changed = expected.copy()
        # Apply a difference above the tolerance.
        changed[0, 0] = 1.0 + 1e-6
        # Assert the helper raises its dedicated mismatch exception.
        with self.assertRaises(EquivalenceMismatch):
            # Compare the mutated matrix.
            compare_feature_chunk(expected, changed, ["a", "b"], tolerance=1e-9)
        # Mutate one NaN position and expect a mismatch.
        nan_changed = expected.copy()
        # Move the NaN to a finite location and make the old location finite.
        nan_changed[0, 0] = np.nan
        # Restore the original NaN cell to a finite value.
        nan_changed[0, 1] = 1.0
        # Assert the helper raises on a NaN-position difference.
        with self.assertRaises(EquivalenceMismatch):
            # Compare the NaN-mismatched matrix.
            compare_feature_chunk(expected, nan_changed, ["a", "b"], tolerance=1e-9)
        # Drop one row and expect a row-count mismatch.
        with self.assertRaises(EquivalenceMismatch):
            # Compare matrices with different row counts.
            compare_feature_chunk(expected, expected[:1], ["a", "b"], tolerance=1e-9)

    # Check that the stream flag rule equals the batch rule at the threshold boundary.
    def test_stream_flag_rule_matches_batch_rule_at_threshold(self):
        # Import the batch flag helper from the equivalence script.
        from src.streaming.step01_verify_equivalence import batch_flag

        # Import the K2 broker, producer, and scorer for the stream side.
        from src.streaming.fake_broker import FakeBroker
        from src.streaming.producer import OrderedProducer
        from src.streaming.scorer import StreamingScorer

        # Use a fixed threshold and test below, exactly at, and above it.
        threshold = 0.5
        # Loop over the three boundary scores.
        for score in (threshold - 1e-9, threshold, threshold + 1e-9):
            # Build a fresh broker so each score publishes one isolated record.
            broker = FakeBroker(["events", "scores"])
            # Build an ordered producer for the event topic.
            producer = OrderedProducer(broker)
            # Publish one valid TRANSFER event.
            producer.publish(
                "events",
                {
                    "step": 1,
                    "event_sequence": 0,
                    "nameOrig": "C1",
                    "nameDest": "C2",
                    "type": "TRANSFER",
                    "amount": 1.0,
                },
            )
            # Build a scorer whose injected score function returns the boundary score.
            scorer = StreamingScorer(
                broker,
                "events",
                "A",
                lambda features, value=score: value,
                threshold,
            )
            # Run the scorer over the single event.
            scorer.run()
            # Read the stream flag published to the scores topic.
            stream_flag = broker.records("scores")[0]["value"]["flag"]
            # Assert the stream flag equals the batch `score >= threshold` rule.
            self.assertEqual(stream_flag, batch_flag(score, threshold))
            # Assert the exact boundary score is flagged true.
            if score == threshold:
                # Check the boundary decision explicitly.
                self.assertTrue(stream_flag)

    # Check that the equivalence feature reader requests only event_sequence and feature columns.
    def test_equivalence_feature_reader_excludes_label_columns(self):
        # Import the script module so pandas can be patched at its module attribute.
        from src.streaming import step01_verify_equivalence as script

        # Create a tiny temporary CSV containing feature columns and forbidden label columns.
        with tempfile.TemporaryDirectory() as temp_dir:
            # Build the temporary feature table path.
            table_path = Path(temp_dir) / "m1_transaction.csv"
            # Write header plus one row with labels and balances present in the file.
            table_path.write_text(
                "event_sequence,amount,log_amount,isFraud,isATO,oldbalanceOrg\n"
                "7,10.0,2.302585,1,1,500.0\n",
                encoding="utf-8",
            )
            # Patch read_csv while delegating to the real pandas reader.
            with mock.patch.object(script.pd, "read_csv", wraps=pd.read_csv) as read_mock:
                # Read the tiny table through the script helper in chunks of one row.
                chunks = list(
                    script.iter_feature_table_chunks(
                        table_path,
                        feature_columns=("amount", "log_amount"),
                        chunk_size=1,
                    )
                )
            # Assert one chunk was yielded.
            self.assertEqual(len(chunks), 1)
            # Assert the read call used the exact label-free column list.
            self.assertEqual(
                read_mock.call_args.kwargs["usecols"],
                ["event_sequence", "amount", "log_amount"],
            )
            # Assert the chunk carries only the requested columns.
            self.assertEqual(list(chunks[0].columns), ["event_sequence", "amount", "log_amount"])

    # Check that the fake broker accepts a lower commit after seek and documents the semantic.
    def test_fake_broker_lower_commit_after_seek_and_header_semantic(self):
        # Import the fake broker under test.
        from src.streaming.fake_broker import FakeBroker

        # Build a broker with one topic.
        broker = FakeBroker(["events"])
        # Append two records to have valid offsets.
        broker.send("events", "k0", {"value": 0})
        # Append the second record.
        broker.send("events", "k1", {"value": 1})
        # Record a committed offset at the later record.
        broker.commit("events", "group-a", 1)
        # Rewind the group to the beginning for a replay.
        broker.seek_to_beginning("events", "group-a")
        # Commit a lower offset after the seek; this must be accepted.
        broker.commit("events", "group-a", 0)
        # Assert the committed offset moved backward.
        self.assertEqual(broker.committed("events", "group-a"), 0)
        # Read the fake broker source text.
        source = Path("src/streaming/fake_broker.py").read_text(encoding="utf-8")
        # Limit the check to the file header before the first blank line after the header block.
        header = source.split("\n\n", 1)[0].lower()
        # Assert the header documents the committed offset as the last processed record.
        self.assertIn("last processed record", header)
        # Assert the header says it is not the next offset to read.
        self.assertIn("not the next offset", header)
