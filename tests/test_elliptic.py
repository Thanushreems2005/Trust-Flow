# Purpose: Define the A19 Elliptic study contract on small toy graphs, including loader assertions, structural features, feature sets, test isolation, one-shot output guard, aggregates-only validation, and whole-step bootstrap.
# Inputs: Toy pandas frames, toy arrays, and temporary paths only; no real Elliptic files are read or scored by these tests.
# Outputs: Unittest pass/fail results that must fail RED before src/elliptic exists and pass GREEN after implementation.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_elliptic -v
# Used by: the A19a elliptic implementation and the full repository test suite.

# Use json to build temporary toy frozen-parameter files for loader tests.
import json

# Use tempfile to create isolated toy output files and directories.
import tempfile

# Use unittest for the repository test style.
import unittest

# Use mock to prove the one-shot guard refuses before any dataset loader work.
from unittest import mock

# Resolve temporary file and directory paths with pathlib.
from pathlib import Path

# Use numpy for toy structural arrays, feature matrices, and bootstrap inputs.
import numpy as np

# Use pandas for small toy Elliptic frames with the real 167-column schema.
import pandas as pd

# Import the Elliptic loader helpers under test; this import fails RED before the implementation exists.
from src.elliptic import loader as elliptic_loader

# Import the structural feature helpers under test.
from src.elliptic import structural as elliptic_structural

# Import the study helpers under test.
from src.elliptic import study as elliptic_study

# Import the one-shot runner under test.
from src.elliptic import step_run_elliptic as elliptic_runner


# Build one toy headerless 167-column feature frame with deterministic values.
def _toy_features(node_ids, time_steps, seed=7):
    # Create a deterministic random generator for toy feature values.
    rng = np.random.default_rng(seed)
    # Allocate one float matrix with the observed 167 headerless columns.
    matrix = rng.normal(size=(len(node_ids), elliptic_loader.EXPECTED_FEATURE_COLUMNS))
    # Write the node ids into column zero.
    matrix[:, 0] = np.asarray(node_ids, dtype=float)
    # Write the time steps into column one.
    matrix[:, 1] = np.asarray(time_steps, dtype=float)
    # Return the headerless toy frame in the real positional schema.
    return pd.DataFrame(matrix)


# Build one toy class frame with allowed codes and matching node ids.
def _toy_classes(node_ids, labels):
    # Return a two-column class table in the real header order.
    return pd.DataFrame({"txId": list(node_ids), "class": list(labels)})


# Build one toy directed edgelist frame in the real header order.
def _toy_edges(edges):
    # Return a two-column edge table with the requested ordered pairs.
    return pd.DataFrame(edges, columns=["txId1", "txId2"])


# Build the toy nodes and edges used by the structural-feature tests.
def _structural_toy_frames(labels=None):
    # Put six nodes at step one and one node at step two so cross-step edges can be checked.
    node_ids = [1, 2, 3, 4, 5, 6, 7]
    # Name the step-one nodes A-D plus E, U and the step-two node F by position.
    time_steps = [1, 1, 1, 1, 1, 1, 2]
    # Give every node an allowed label by default.
    if labels is None:
        # Mark all nodes licit for structural-only checks.
        labels = ["2"] * len(node_ids)
    # Build the node table with optional label and unknown-marker columns.
    nodes = pd.DataFrame(
        {
            "txId": node_ids,
            "time_step": time_steps,
            "class": list(labels),
        }
    )
    # Build same-step edges: A->B, A->C, B->D, C->D, E->A, C->B, U->E and cross-step A->F.
    edges = _toy_edges(
        [
            (1, 2),
            (1, 3),
            (2, 4),
            (3, 4),
            (5, 1),
            (3, 2),
            (6, 5),
            (1, 7),
        ]
    )
    # Return the toy node and edge frames.
    return nodes, edges


# Cover the loader schema assertions and label handling on toy frames.
class EllipticLoaderTests(unittest.TestCase):
    # Require valid toy frames to pass every schema assertion.
    def test_valid_toy_frames_pass_schema_assertions(self):
        # Build two toy feature rows in the real 167-column headerless shape.
        features = _toy_features([10, 11], [1, 30])
        # Build allowed class codes including unknown.
        classes = _toy_classes([10, 11], ["1", "unknown"])
        # Build one valid directed edge between the toy nodes.
        edges = _toy_edges([(10, 11)])
        # Validate each toy frame through its public loader assertion helper.
        checked_features = elliptic_loader.validate_feature_frame(features)
        # Validate the toy class frame.
        checked_classes = elliptic_loader.validate_class_frame(classes)
        # Validate the toy edge frame.
        checked_edges = elliptic_loader.validate_edge_frame(edges)
        # Validate the cross-file id contract for the toy dataset.
        elliptic_loader.validate_dataset(checked_features, checked_classes, checked_edges)
        # Require the validated frames to preserve the toy row counts and schema widths.
        self.assertEqual(checked_features.shape, (2, 167))
        # Require the class frame to keep both columns.
        self.assertEqual(list(checked_classes.columns), ["txId", "class"])
        # Require the edge frame to keep both columns.
        self.assertEqual(list(checked_edges.columns), ["txId1", "txId2"])

    # Require malformed shapes, labels, steps, and edges to raise instead of passing silently.
    def test_loader_rejects_wrong_shape_bad_class_and_bad_edges(self):
        # Build one valid toy feature frame as the starting point.
        features = _toy_features([10, 11], [1, 2])
        # Wrong feature width must be refused.
        with self.assertRaises(ValueError):
            # Drop one column to simulate a schema drift.
            elliptic_loader.validate_feature_frame(features.iloc[:, :-1])
        # Duplicate node ids must be refused.
        duplicate_features = features.copy()
        # Repeat the first node id in the second row.
        duplicate_features.iloc[1, 0] = 10
        # Require duplicate-id refusal.
        with self.assertRaises(ValueError):
            # Validate the duplicated feature frame.
            elliptic_loader.validate_feature_frame(duplicate_features)
        # Out-of-range time steps must be refused.
        bad_step_features = features.copy()
        # Set an impossible step 50.
        bad_step_features.iloc[0, 1] = 50
        # Require step-range refusal.
        with self.assertRaises(ValueError):
            # Validate the out-of-range feature frame.
            elliptic_loader.validate_feature_frame(bad_step_features)
        # Unsupported class codes must be refused.
        with self.assertRaises(ValueError):
            # Validate a class frame containing code 3.
            elliptic_loader.validate_class_frame(_toy_classes([10, 11], ["1", "3"]))
        # Self-loop edges must be refused.
        with self.assertRaises(ValueError):
            # Validate a self-loop toy edge.
            elliptic_loader.validate_edge_frame(_toy_edges([(10, 10)]))
        # Duplicate directed edges must be refused.
        with self.assertRaises(ValueError):
            # Validate a repeated toy edge.
            elliptic_loader.validate_edge_frame(_toy_edges([(10, 11), (10, 11)]))
        # Edges to nodes absent from the feature table must be refused.
        with self.assertRaises(ValueError):
            # Validate a dataset whose edge endpoint 99 is unknown.
            elliptic_loader.validate_dataset(
                features,
                _toy_classes([10, 11], ["1", "2"]),
                _toy_edges([(10, 99)]),
            )

    # Require only labelled nodes to be encoded for scoring while unknown stays unscored.
    def test_label_encoding_keeps_unknown_unscored(self):
        # Build a toy class frame with illicit, licit, and unknown codes.
        classes = _toy_classes([10, 11, 12], ["1", "2", "unknown"])
        # Encode labels through the public helper.
        encoded = elliptic_loader.encode_binary_labels(classes)
        # Require illicit code 1 to map to positive 1.
        self.assertEqual(encoded.loc[encoded["txId"] == 10, "label"].iloc[0], 1.0)
        # Require licit code 2 to map to negative 0.
        self.assertEqual(encoded.loc[encoded["txId"] == 11, "label"].iloc[0], 0.0)
        # Require unknown to be excluded from labelled training/scoring rows.
        self.assertTrue(
            np.isnan(encoded.loc[encoded["txId"] == 12, "label"].iloc[0])
        )
        # Require the labelled-only mask to keep exactly two of three nodes.
        self.assertEqual(int(encoded["is_labelled"].sum()), 2)
        # Require class 3 to raise at encoding time too.
        with self.assertRaises(ValueError):
            # Encode an unsupported class code.
            elliptic_loader.encode_binary_labels(
                _toy_classes([10, 11], ["1", "3"])
            )

    # Require frozen XGBoost params to be read exactly and drift to be refused.
    def test_frozen_params_loader_reads_exact_toy_json_and_rejects_drift(self):
        # Build one temporary JSON file with the fixed Model A params contract.
        payload = {"xgboost": {"params": dict(elliptic_loader.EXPECTED_XGBOOST_PARAMS)}}
        # Use a temporary directory so no repository file is touched.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary params path.
            path = Path(tmp) / "dev_selection.json"
            # Write the exact params JSON.
            path.write_text(json.dumps(payload), encoding="utf-8")
            # Require the loader to return the exact frozen parameter dictionary.
            self.assertEqual(
                elliptic_loader.load_frozen_xgboost_params(path),
                elliptic_loader.EXPECTED_XGBOOST_PARAMS,
            )
            # Build a drifted payload with one changed value.
            drifted = {"xgboost": {"params": dict(elliptic_loader.EXPECTED_XGBOOST_PARAMS)}}
            # Change max_depth to simulate hidden tuning drift.
            drifted["xgboost"]["params"]["max_depth"] = 7
            # Write the drifted JSON.
            path.write_text(json.dumps(drifted), encoding="utf-8")
            # Require a mismatch to raise instead of tuning silently.
            with self.assertRaises(ValueError):
                # Read the drifted params file.
                elliptic_loader.load_frozen_xgboost_params(path)


# Cover each of the six structural features on one toy same-step graph.
class StructuralFeatureTests(unittest.TestCase):
    # Require exact in-degree, out-degree, undirected degree, two-hop, and mean neighbour degrees.
    def test_each_structural_feature_on_toy_same_step_graph(self):
        # Build the toy nodes and edges with one cross-step edge.
        nodes, edges = _structural_toy_frames()
        # Compute all six structural features for every toy node.
        result = elliptic_structural.compute_structural_features(nodes, edges)
        # Index the result by node id for readable assertions.
        indexed = result.set_index("txId")
        # Record the expected six feature values for nodes 1-7.
        expected = {
            1: (1, 2, 3, 2, 1.0, 1.5),
            2: (2, 1, 3, 0, 1.0, 0.0),
            3: (1, 2, 3, 1, 1.0, 0.5),
            4: (2, 0, 2, 0, 1.5, 0.0),
            5: (1, 1, 2, 2, 0.0, 2.0),
            6: (0, 1, 1, 1, 0.0, 1.0),
            7: (0, 0, 0, 0, 0.0, 0.0),
        }
        # Check every expected node and feature value.
        for node_id, values in expected.items():
            # Walk the six structural column names in fixed order.
            for column, value in zip(elliptic_structural.STRUCTURAL_COLUMNS, values):
                # Use subTest so a failure names the node and feature.
                with self.subTest(node_id=node_id, column=column):
                    # Require the exact numeric value.
                    self.assertAlmostEqual(
                        float(indexed.loc[node_id, column]),
                        float(value),
                        places=12,
                    )

    # Require structural features to ignore labels and cross-step edges.
    def test_structural_features_ignore_labels_and_cross_step_edges(self):
        # Build toy nodes with one label assignment.
        nodes_a, edges = _structural_toy_frames(labels=["1", "2", "unknown", "1", "2", "1", "2"])
        # Build the same toy nodes with different labels.
        nodes_b = nodes_a.copy()
        # Change every class code to a different allowed value where possible.
        nodes_b["class"] = ["2", "1", "unknown", "2", "1", "2", "1"]
        # Compute features for both label assignments.
        features_a = elliptic_structural.compute_structural_features(nodes_a, edges)
        # Compute features for the changed labels.
        features_b = elliptic_structural.compute_structural_features(nodes_b, edges)
        # Require identical structural columns despite label changes.
        pd.testing.assert_frame_equal(features_a, features_b)
        # Build a nodes-only frame with no class column at all.
        nodes_no_label = nodes_a[["txId", "time_step"]].copy()
        # Compute features without any label column present.
        features_no_label = elliptic_structural.compute_structural_features(
            nodes_no_label, edges
        )
        # Require the same structural output when labels are absent.
        pd.testing.assert_frame_equal(features_a, features_no_label)
        # Require the cross-step node 7 to have zero same-step structural features.
        row_7 = features_a.set_index("txId").loc[7]
        # Check every structural feature is zero for the cross-step-only node.
        for column in elliptic_structural.STRUCTURAL_COLUMNS:
            # Cross-step edge 1->7 must not contribute within step 2.
            self.assertEqual(float(row_7[column]), 0.0)


# Cover feature-set dimensions, label exclusion, metrics, and isolation helpers.
class FeatureSetAndIsolationTests(unittest.TestCase):
    # Require the four feature sets to have the fixed widths and contain no label columns.
    def test_feature_sets_have_expected_sizes_and_no_label(self):
        # Build three toy nodes at step one.
        features = _toy_features([1, 2, 3], [1, 1, 1])
        # Build toy node and edge frames for structural features.
        nodes = pd.DataFrame(
            {"txId": [1, 2, 3], "time_step": [1, 1, 1], "class": ["1", "2", "unknown"]}
        )
        # Build a tiny same-step graph among all three nodes including unknown.
        edges = _toy_edges([(1, 2), (2, 3)])
        # Compute structural features for the toy graph.
        structural = elliptic_structural.compute_structural_features(nodes, edges)
        # Build the four feature matrices through the public feature-set builder.
        matrices, names = elliptic_study.build_feature_matrices(features, structural)
        # Record the expected width for each feature set key.
        expected_widths = {"a": 93, "b": 99, "c": 165, "d": 171}
        # Check each feature matrix shape and name count.
        for key, width in expected_widths.items():
            # Require exactly three toy rows and the fixed width.
            self.assertEqual(matrices[key].shape, (3, width))
            # Require one feature name per matrix column.
            self.assertEqual(len(names[key]), width)
            # Require no label-like feature name.
            self.assertFalse(
                any(
                    ("label" in name.lower()) or ("class" in name.lower())
                    for name in names[key]
                )
            )
        # Change a separate class frame to prove it never enters feature assembly.
        first_classes = _toy_classes([1, 2, 3], ["1", "2", "unknown"])
        # Build a different class frame.
        second_classes = _toy_classes([1, 2, 3], ["2", "1", "1"])
        # Feature builders do not accept labels, so class code changes cannot alter matrices.
        self.assertNotEqual(
            list(first_classes["class"]), list(second_classes["class"])
        )
        # Rebuild the matrices after the class change to confirm equality.
        matrices_again, _ = elliptic_study.build_feature_matrices(features, structural)
        # Require every feature matrix to be unchanged.
        for key in expected_widths:
            # Use exact array equality for the toy matrices.
            np.testing.assert_array_equal(matrices[key], matrices_again[key])

    # Require test steps 35-49 to raise unless the explicit final stage is enabled.
    def test_test_steps_are_unreachable_before_final_stage(self):
        # Build a toy step vector spanning all three windows.
        steps = np.array([1, 29, 30, 34, 35, 42, 43, 49], dtype=int)
        # Require train selection to keep only steps 1-29.
        train_idx = elliptic_loader.select_split_indices(steps, "train")
        # Check exact selected positions.
        self.assertEqual(list(train_idx), [0, 1])
        # Require validation selection to keep only steps 30-34.
        val_idx = elliptic_loader.select_split_indices(steps, "validation")
        # Check exact selected positions.
        self.assertEqual(list(val_idx), [2, 3])
        # Require selecting test steps before the final stage to raise.
        with self.assertRaises(ValueError):
            # Omit final_stage to simulate premature test access.
            elliptic_loader.select_split_indices(steps, "test")
        # Require explicit final-stage selection to return only test positions.
        test_idx = elliptic_loader.select_split_indices(steps, "test", final_stage=True)
        # Check exact final test positions.
        self.assertEqual(list(test_idx), [4, 5, 6, 7])
        # Require the development-stage guard to reject any test step.
        with self.assertRaises(ValueError):
            # Include test step 35 in a development scoring call.
            elliptic_loader.assert_development_steps(np.array([29, 35]), "validation")
        # Require the same guard to accept development-only steps.
        self.assertIsNone(
            elliptic_loader.assert_development_steps(np.array([1, 29, 30, 34]), "validation")
        )

    # Require the threshold rule and metric helper to behave on a toy validation set.
    def test_validation_threshold_and_metrics_on_toy_scores(self):
        # Build toy validation labels and scores with three tied low negatives and two high positives.
        y_val = np.array([0, 0, 0, 1, 1], dtype=int)
        # Tie the negatives so the all-positive threshold misses precision 0.50 and the selected threshold is exact.
        val_scores = np.array([0.10, 0.10, 0.10, 0.80, 0.90], dtype=float)
        # Choose the validation threshold with precision target 0.50 and max recall.
        threshold, rule = elliptic_study.choose_validation_threshold(y_val, val_scores)
        # Require a finite threshold and a non-empty rule string.
        self.assertTrue(np.isfinite(threshold))
        # Require the precision target wording from the fixed rule.
        self.assertIn("precision>=0.50", rule)
        # Compute metrics at that threshold on the toy data.
        metrics = elliptic_study.compute_binary_metrics(y_val, val_scores, threshold)
        # Require perfect ranking on this tiny toy example.
        self.assertAlmostEqual(metrics["pr_auc"], 1.0, places=12)
        # Require perfect ROC-AUC on this tiny toy example.
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=12)
        # Require precision and recall at the threshold to be perfect here.
        self.assertAlmostEqual(metrics["precision"], 1.0, places=12)
        # Require perfect recall as well.
        self.assertAlmostEqual(metrics["recall"], 1.0, places=12)


# Cover one-shot output guards and aggregate-only JSON validation.
class RunnerGuardTests(unittest.TestCase):
    # Require an existing output file to stop the runner before loading any data.
    def test_one_shot_guard_refuses_existing_output_before_loader(self):
        # Create a temporary directory for the toy output file.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve an output path that already exists.
            target = Path(tmp) / "elliptic-raw.json"
            # Write placeholder bytes to simulate a completed prior run.
            target.write_text("{}", encoding="utf-8")
            # Patch the loader to fail if the runner tries to read data first.
            with mock.patch.object(
                elliptic_runner,
                "load_elliptic_data",
                side_effect=AssertionError("runner loaded data before one-shot guard"),
            ):
                # Require the runner to refuse overwrite with RuntimeError.
                with self.assertRaises(RuntimeError):
                    # Call the runner with the existing temporary output.
                    elliptic_runner.run_study(output_path=target)
            # Require the direct output-absent helper to refuse the existing path too.
            with self.assertRaises(RuntimeError):
                # Call the guard directly.
                elliptic_runner.assert_output_absent(target)

    # Require aggregate output validation to reject lists longer than 1,000.
    def test_aggregates_only_rejects_list_over_1000(self):
        # A list of exactly 1,000 items is allowed.
        self.assertIsNone(elliptic_runner.assert_aggregates_only({"ok": list(range(1000))}))
        # A list of 1,001 items must be refused.
        with self.assertRaises(ValueError):
            # Validate an oversized toy list.
            elliptic_runner.assert_aggregates_only({"bad": list(range(1001))})
        # Nested oversized lists must also be refused.
        with self.assertRaises(ValueError):
            # Hide the oversized list one level deeper.
            elliptic_runner.assert_aggregates_only({"nested": {"bad": list(range(1001))}})


# Cover whole-time-step bootstrap resampling, paired differences, and verdict logic.
class BootstrapTests(unittest.TestCase):
    # Require every sampled step to include all of its original rows.
    def test_expand_step_indices_includes_all_rows_of_sampled_steps(self):
        # Build toy steps where step 1 has three rows and steps 2 and 3 have two rows.
        steps = np.array([1, 1, 1, 2, 2, 3, 3], dtype=int)
        # Ask for a draw that samples step 2 twice and step 1 once.
        indices = elliptic_study.expand_step_indices(steps, np.array([2, 2, 1]))
        # Require three rows for step 2 twice plus three rows for step 1 once.
        self.assertEqual(len(indices), 7)
        # Read the sampled steps in returned row order.
        sampled_steps = steps[indices]
        # Require step 2 to appear exactly four times.
        self.assertEqual(int(np.sum(sampled_steps == 2)), 4)
        # Require step 1 to appear exactly three times.
        self.assertEqual(int(np.sum(sampled_steps == 1)), 3)
        # Require step 3 to be absent from this draw.
        self.assertEqual(int(np.sum(sampled_steps == 3)), 0)

    # Require paired bootstrap to be deterministic, step-based, and paired.
    def test_paired_step_bootstrap_is_deterministic_and_resamples_whole_steps(self):
        # Build five toy test steps with four rows per step and both classes in every step.
        steps = np.repeat(np.arange(35, 40, dtype=int), 4)
        # Give each step two negative labels followed by two positive labels.
        y_true = np.tile(np.array([0, 0, 1, 1], dtype=int), 5)
        # Build a weaker score vector with one positive ranked below one negative in each step.
        scores_weak = np.tile(np.array([0.10, 0.70, 0.40, 0.80], dtype=float), 5)
        # Build a stronger score vector where positives are clearly higher.
        scores_strong = np.tile(np.array([0.05, 0.20, 0.80, 0.95], dtype=float), 5)
        # Run the paired whole-step bootstrap with a small toy draw count.
        first = elliptic_study.paired_step_bootstrap(
            y_true,
            scores_strong,
            scores_weak,
            steps,
            resamples=200,
            seed=2026,
        )
        # Run the same call again to test determinism.
        second = elliptic_study.paired_step_bootstrap(
            y_true,
            scores_strong,
            scores_weak,
            steps,
            resamples=200,
            seed=2026,
        )
        # Require deterministic identical bootstrap summaries for the same seed.
        self.assertEqual(first, second)
        # Require all toy draws to be valid because every step has both classes.
        self.assertEqual(first["valid_resamples"], 200)
        # Require no skipped draws in this balanced toy design.
        self.assertEqual(first["skipped_resamples"], 0)
        # Require the stronger model to have a positive full-data PR-AUC difference.
        self.assertGreater(first["point_estimate"], 0.0)
        # Require the stored CI bounds to bracket the point estimate in order.
        self.assertLessEqual(first["ci_low"], first["ci_high"])
        # Require the seed to be recorded in the aggregate result.
        self.assertEqual(first["seed"], 2026)
        # Require the resample count to be recorded.
        self.assertEqual(first["resamples"], 200)

    # Require the fixed verdict rule to demand positive point gain and strictly positive CI.
    def test_verdict_requires_positive_ci_both_contrasts(self):
        # Build one supported contrast summary.
        supported = {
            "point_estimate": 0.05,
            "ci_low": 0.01,
            "ci_high": 0.09,
        }
        # Require the supported toy contrast to pass.
        self.assertTrue(elliptic_study.paired_gain_supported(supported))
        # Build a contrast whose CI includes zero.
        includes_zero = {
            "point_estimate": 0.05,
            "ci_low": -0.01,
            "ci_high": 0.09,
        }
        # Require an interval including zero to fail.
        self.assertFalse(elliptic_study.paired_gain_supported(includes_zero))
        # Build a contrast with a negative point gain despite excluding zero.
        negative = {
            "point_estimate": -0.05,
            "ci_low": -0.09,
            "ci_high": -0.01,
        }
        # Require a negative gain to fail.
        self.assertFalse(elliptic_study.paired_gain_supported(negative))
        # Build two model summaries whose four contrasts are all supported.
        per_model = {
            "xgboost": {"b_minus_a": supported, "d_minus_c": supported},
            "logistic": {"b_minus_a": supported, "d_minus_c": supported},
        }
        # Require the overall verdict to be SUPPORTED in this case.
        self.assertEqual(
            elliptic_study.decide_graph_verdict(per_model)["label"],
            "SUPPORTED",
        )
        # Weaken one contrast so the overall verdict must fail.
        per_model["logistic"]["d_minus_c"] = includes_zero
        # Require the overall verdict to become NOT SUPPORTED.
        self.assertEqual(
            elliptic_study.decide_graph_verdict(per_model)["label"],
            "NOT SUPPORTED",
        )


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
