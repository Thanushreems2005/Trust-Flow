# Purpose: Define the failing-first contract for the A12a GraphSAGE baseline (guards, graph features, sparse mean aggregation, neighbor cap, seed determinism, and aggregate-only one-shot output).
# Inputs: Toy in-memory pandas edge frames, toy node features/pairs, temporary output paths, and no PaySim test-window rows or data/models writes.
# Outputs: Unittest pass/fail results for window time safety, test-step rejection, label-free node features, sparse mean aggregation, neighbor cap, deterministic toy training, one-shot output guard, and aggregates-only JSON.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_graphsage -v
# Used by: the A12a implementation in src/graphsage/graph_build.py, src/graphsage/sage_model.py, and src/graphsage/step_run_graphsage.py.

# Use contextlib to suppress expected runner stdout inside tests.
import contextlib

# Use io to capture runner stdout inside tests.
import io

# Use json to read frozen recorded feature-contract artifacts.
import json

# Use math for expected log1p feature values.
import math

# Use tempfile for a temporary one-shot output path.
import tempfile

# Use unittest to match the repository test style.
import unittest

# Use mock to isolate toy runner tests from real data and frozen artifact hashing.
from unittest import mock

# Resolve temporary paths without hard-coding machine locations.
from pathlib import Path

# Use numpy for array comparisons.
import numpy as np

# Use pandas for toy edge DataFrames.
import pandas as pd

# Use scipy.sparse to confirm the neighbor matrix is sparse.
from scipy import sparse

# Resolve frozen repository artifacts from this test file location.
REPO_ROOT = Path(__file__).resolve().parents[1]


# Write tiny dev-only Model A feature layers and raw rows for merge-path regression tests.
def _write_toy_dev_model_a_inputs(root):
    # Read the frozen manifest column and layer definitions.
    manifest = pd.read_csv(REPO_ROOT / 'data' / 'features' / 'model_a' / 'manifest.csv')
    # Read the frozen graph-ablation 27-feature selection from dev_selection.
    selected = json.loads(
        (REPO_ROOT / 'models' / 'model_a' / 'dev_selection.json').read_text(encoding='utf-8')
    )['features']
    # Identify the frozen all-NaN training columns.
    all_nan = {'amount_to_prior_median', 'rare_type_flag', 'off_hours_surprisal'}
    # Create a temporary feature directory.
    feature_dir = Path(root) / 'features'
    feature_dir.mkdir(parents=True)
    # Write the frozen manifest unchanged except for its temporary location.
    manifest.to_csv(feature_dir / 'manifest.csv', index=False)
    # Write one tiny layer CSV per manifest layer with two dev rows.
    for layer, group in manifest.groupby('layer', sort=False):
        # Start with aligned zero-based event keys.
        data = {'event_sequence': [0, 1]}
        # Add every manifest column for this layer.
        for column in group['column'].tolist():
            # Keep all-NaN columns all-NaN on train.
            if column in all_nan:
                # Use NaN for both toy rows.
                data[column] = [np.nan, np.nan]
            # Keep selected columns non-constant with two values.
            elif column in selected:
                # Use distinct numeric values.
                data[column] = [1.0, 2.0]
            # Keep dropped constant columns constant.
            else:
                # Use the same value on both rows.
                data[column] = [0.0, 0.0]
        # Write the toy layer table.
        pd.DataFrame(data).to_csv(feature_dir / f'{layer}.csv', index=False)
    # Write tiny dev-only raw rows with the real PaySim columns needed by load_dev_raw.
    raw_path = Path(root) / 'raw_dev.csv'
    # Use only train steps 1 and 2 and allowed Model A types.
    pd.DataFrame(
        {
            'step': [1, 2],
            'type': ['TRANSFER', 'CASH_OUT'],
            'nameOrig': ['A', 'C'],
            'nameDest': ['B', 'D'],
            'amount': [10.0, 20.0],
            'isFraud': [0, 1],
        }
    ).to_csv(raw_path, index=False)
    # Return both temporary paths.
    return feature_dir, raw_path


# Build a tiny aligned Model A frame covering requested dev steps with unseen boundary recipients.
def _toy_model_a_frame(steps):
    # Read the frozen manifest feature columns and layer definitions.
    manifest = pd.read_csv(REPO_ROOT / 'data' / 'features' / 'model_a' / 'manifest.csv')
    # Read the frozen 27 selected features.
    selected = json.loads(
        (REPO_ROOT / 'models' / 'model_a' / 'dev_selection.json').read_text(encoding='utf-8')
    )['features']
    # Identify the frozen all-NaN training columns.
    all_nan = {'amount_to_prior_median', 'rare_type_flag', 'off_hours_surprisal'}
    # Materialize steps as an ordered list.
    step_values = [int(value) for value in steps]
    # Count toy rows.
    row_count = len(step_values)
    # Build sender IDs unique per toy row.
    senders = [f'S{index}' for index in range(row_count)]
    # Use unseen recipients at the 121 and 180 boundaries and cycle ordinary recipients elsewhere.
    recipients = [
        f'UNSEEN_RECIP_{step}' if step in (121, 180) else f'R{index % 4}'
        for index, step in enumerate(step_values)
    ]
    # Build the base toy frame with dev-only steps, allowed edge types, and both labels.
    data = {
        'event_sequence': list(range(row_count)),
        'step': step_values,
        'type': ['TRANSFER' if index % 2 == 0 else 'CASH_OUT' for index in range(row_count)],
        'nameOrig': senders,
        'nameDest': recipients,
        'label': [index % 2 for index in range(row_count)],
    }
    # Add every manifest feature in manifest order.
    for column in manifest['column'].tolist():
        # Keep the frozen all-NaN columns all-NaN on the toy train rows.
        if column in all_nan:
            # Use NaN for every toy row.
            data[column] = [np.nan for _ in range(row_count)]
        # Keep selected columns non-constant across toy rows.
        elif column in selected:
            # Use a distinct positive value per row.
            data[column] = [float(index + 1) for index in range(row_count)]
        # Keep dropped constant columns constant.
        else:
            # Use the same zero value for every toy row.
            data[column] = [0.0 for _ in range(row_count)]
    # Return the toy frame and frozen manifest feature order.
    return pd.DataFrame(data), manifest['column'].tolist()


# Cover row alignment across windows, boundary steps, and unseen accounts.
class RowAlignmentRegressionTests(unittest.TestCase):
    # Require toy full-pipeline set (c) training and validation rows to match their labels.
    def test_toy_pipeline_aligns_set_c_rows_and_labels_across_windows(self):
        # Import the runner and frozen windows inside the test.
        from src.graphsage.graph_build import ALL_WINDOWS
        from src.graphsage import step_run_graphsage as runner

        # Choose toy steps covering every window including partial and boundary steps.
        steps = [
            1,
            60,
            61,
            120,
            121,
            180,
            181,
            240,
            241,
            300,
            301,
            360,
            361,
            420,
            421,
            480,
            481,
            500,
            501,
            560,
            561,
            620,
        ]
        # Build the toy aligned feature frame and manifest column list.
        frame, feature_columns = _toy_model_a_frame(steps)
        # Require every frozen window to contain at least one toy row.
        window_total = 0
        # Walk every frozen window in order.
        for start, end in ALL_WINDOWS:
            # Count toy rows in this inclusive window.
            count = int(frame['step'].between(start, end).sum())
            # Require a non-empty window fixture.
            self.assertGreater(count, 0)
            # Accumulate covered rows.
            window_total += count
        # Require window coverage to equal the full toy frame without drops or duplicates.
        self.assertEqual(window_total, len(frame))
        # Require boundary steps around train, partial, and validation windows.
        for boundary_step in (120, 121, 180, 181, 480, 481, 500, 501, 560, 561, 620):
            # Check each boundary step exists in the toy fixture.
            self.assertIn(boundary_step, set(frame['step']))
        # Require recipients unseen before the validation boundary to exist in later windows.
        self.assertIn('UNSEEN_RECIP_121', set(frame['nameDest']))
        self.assertIn('UNSEEN_RECIP_180', set(frame['nameDest']))
        # Use a temporary one-shot output path so the test never writes docs/.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary raw JSON path.
            raw_path = Path(tmp) / 'graphsage-raw.json'
            # Capture runner stdout for cleaner test output.
            captured = io.StringIO()
            # Isolate the runner from real data reads, frozen joblib hashing, and the real gate.
            with mock.patch.object(
                runner,
                'load_dev_model_a',
                return_value=(frame.copy(), list(feature_columns), None),
            ), mock.patch.object(runner, 'RAW_PATH', raw_path), mock.patch.object(
                runner,
                'sha256_file',
                return_value='a' * 64,
            ), mock.patch.object(
                runner,
                'BOOTSTRAP_RESAMPLES',
                20,
            ), mock.patch.object(
                runner,
                'check_gate',
                return_value={
                    'recorded_pr_auc': 0.0,
                    'recomputed_pr_auc': 0.0,
                    'abs_diff': 0.0,
                    'tolerance': 1e-3,
                    'passed': True,
                },
            ), contextlib.redirect_stdout(captured):
                # Run the full toy pipeline; before the fix this raises the row/label mismatch.
                runner.main()
            # Require the toy full run to create only its temporary raw output.
            self.assertTrue(raw_path.exists())
            # Require alignment diagnostics in captured output.
            self.assertIn('alignment', captured.getvalue())


# Cover the dev-only --smoke CLI path and its no-docs-write contract.
class SmokeModeTests(unittest.TestCase):
    # Require --smoke to run the toy pipeline end to end without writing docs/ or touching the guard.
    def test_smoke_flag_writes_nothing_to_docs(self):
        # Import the runner inside the test.
        from src.graphsage import step_run_graphsage as runner

        # Choose toy steps inside the smoke train 1-120 and check 121-180 ranges.
        frame, feature_columns = _toy_model_a_frame([1, 60, 61, 120, 121, 140, 160, 180])
        # Snapshot the real docs directory listing before smoke runs.
        docs_before = sorted(path.name for path in (REPO_ROOT / 'docs').iterdir())
        # Use a temporary docs directory with an existing sentinel raw file.
        with tempfile.TemporaryDirectory() as tmp:
            # Create a temporary docs directory.
            docs_dir = Path(tmp) / 'docs'
            docs_dir.mkdir()
            # Create an existing sentinel raw file to prove smoke bypasses the one-shot guard.
            raw_path = docs_dir / 'graphsage-raw.json'
            raw_path.write_text('sentinel', encoding='utf-8')
            # Capture smoke stdout for row-count, shape, and timing checks.
            captured = io.StringIO()
            # Patch only the data loader and docs target; all other smoke stages run for real.
            with mock.patch.object(
                runner,
                'load_dev_model_a',
                side_effect=lambda feature_dir, raw_path, max_step=620: (
                    frame.copy(),
                    list(feature_columns),
                    None,
                ),
            ) as load_mock, mock.patch.object(
                runner,
                'RAW_PATH',
                raw_path,
            ), mock.patch.object(
                runner,
                'check_gate',
                side_effect=AssertionError('smoke must skip the reproduction gate'),
            ), contextlib.redirect_stdout(captured):
                # Run the smoke CLI path.
                runner.main(['--smoke'])
            # Require the loader to receive the smoke-only max step 180.
            self.assertEqual(load_mock.call_args.kwargs.get('max_step'), 180)
            # Require the sentinel raw file to remain byte-for-byte unchanged.
            self.assertEqual(raw_path.read_text(encoding='utf-8'), 'sentinel')
            # Require no extra files to appear in the temporary docs directory.
            self.assertEqual([path.name for path in docs_dir.iterdir()], ['graphsage-raw.json'])
        # Require the real docs directory listing to remain unchanged.
        self.assertEqual(docs_before, sorted(path.name for path in (REPO_ROOT / 'docs').iterdir()))
        # Require smoke output to identify mode, epochs, row counts, shapes, and runtime.
        text = captured.getvalue()
        self.assertIn('mode=smoke', text)
        self.assertIn('epochs=2', text)
        self.assertIn('rows=', text)
        self.assertIn('shape=', text)
        self.assertIn('seconds=', text)


# Cover the manifest/raw merge collision and exact frozen feature-column contract.
class FeatureColumnContractTests(unittest.TestCase):
    # Require loading dev rows to preserve the manifest amount feature name and derive both sets.
    def test_dev_merge_preserves_amount_feature_column(self):
        # Import the dev loader and feature-set derivation inside the test.
        from src.graphsage.graph_build import derive_feature_sets, load_dev_model_a

        # Build tiny temporary feature and raw inputs.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary Model A fixture.
            feature_dir, raw_path = _write_toy_dev_model_a_inputs(tmp)
            # Load the merged dev frame through the real loader path.
            frame, feature_columns, _manifest = load_dev_model_a(feature_dir, raw_path)
            # Reproduce the original failure by deriving features without any repaired frame.
            features_27, features_21, removed_graph, _dropped = derive_feature_sets(
                frame,
                feature_columns,
            )
        # Require the manifest amount feature to survive the raw join without pandas suffixes.
        self.assertIn('amount', frame.columns)
        self.assertNotIn('amount_x', frame.columns)
        self.assertNotIn('amount_y', frame.columns)
        # Require the exact expected feature counts.
        self.assertEqual(len(features_27), 27)
        self.assertEqual(len(features_21), 21)
        self.assertEqual(len(removed_graph), 6)

    # Require derived 27- and 21-feature lists to match the recorded graph-ablation feature contract exactly.
    def test_derived_feature_lists_match_graph_ablation_contract(self):
        # Import the dev loader and feature-set derivation inside the test.
        from src.graphsage.graph_build import derive_feature_sets, load_dev_model_a

        # Read the recorded graph-ablation raw JSON counts and six removed graph features.
        ablation = json.loads(
            (REPO_ROOT / 'docs' / 'graph-ablation-raw.json').read_text(encoding='utf-8')
        )
        # Read the exact frozen 27-feature order used by the graph-ablation run.
        recorded_full = json.loads(
            (REPO_ROOT / 'models' / 'model_a' / 'dev_selection.json').read_text(encoding='utf-8')
        )['features']
        # Read the six graph features recorded in docs/graph-ablation-raw.json.
        recorded_graph = list(ablation['graph_features'])
        # Build the exact recorded ablated order by removing those six graph features.
        recorded_ablated = [name for name in recorded_full if name not in set(recorded_graph)]
        # Read the recorded full, ablated, and dropped feature counts.
        counts = ablation['results']['model_a']['estimators']['xgboost']['feature_counts']
        # Require the recorded counts to agree with the raw JSON graph-feature list and frozen full list.
        self.assertEqual(counts['full'], len(recorded_full))
        self.assertEqual(counts['ablated'], len(recorded_ablated))
        self.assertEqual(counts['dropped'], len(recorded_graph))
        # Build tiny temporary feature and raw inputs.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve the temporary Model A fixture.
            feature_dir, raw_path = _write_toy_dev_model_a_inputs(tmp)
            # Load the frame and manifest column order through the real loader path.
            frame, feature_columns, _manifest = load_dev_model_a(feature_dir, raw_path)
            # Derive the feature sets through the shared Model A selection and ablation helpers.
            features_27, features_21, removed_graph, _dropped = derive_feature_sets(
                frame,
                feature_columns,
            )
        # Require exact ordered equality with the recorded full 27-feature list.
        self.assertEqual(features_27, recorded_full)
        # Require exact ordered equality with the recorded ablated 21-feature list.
        self.assertEqual(features_21, recorded_ablated)
        # Require exact ordered equality with the six graph features in docs/graph-ablation-raw.json.
        self.assertEqual(removed_graph, recorded_graph)


# Cover the test-step and time-safety guards plus graph-only node features.
class GuardAndFeatureTests(unittest.TestCase):
    # Require test steps 621-743 to raise while dev steps pass.
    def test_test_step_guard_raises(self):
        # Import the guard inside the test so a missing module is a clean RED failure.
        from src.graphsage.graph_build import assert_no_test_steps

        # Allow development train and validation steps.
        self.assertIsNone(assert_no_test_steps([1, 500, 501, 620]))
        # Reject the first forbidden test step.
        with self.assertRaises(ValueError):
            assert_no_test_steps([1, 621])
        # Reject the last forbidden test step.
        with self.assertRaises(ValueError):
            assert_no_test_steps([743])
        # Reject a mixed list containing any forbidden test step.
        with self.assertRaises(ValueError):
            assert_no_test_steps([10, 620, 700])

    # Require an edge step at or after window start to raise and earlier edges to pass.
    def test_window_time_safety_assert(self):
        # Import the window guard inside the test.
        from src.graphsage.graph_build import assert_window_time_safe

        # Allow edges strictly before the validation window start.
        self.assertIsNone(assert_window_time_safe([1, 500], 501))
        # Allow an empty historical graph for the first train window.
        self.assertIsNone(assert_window_time_safe([], 1))
        # Reject an edge at the window start.
        with self.assertRaises(ValueError):
            assert_window_time_safe([501], 501)
        # Reject an edge after the window start.
        with self.assertRaises(ValueError):
            assert_window_time_safe([1, 560], 560)
        # Reject non-finite edge steps.
        with self.assertRaises(ValueError):
            assert_window_time_safe([float('nan')], 501)

    # Require node features to use only the five graph-only columns and ignore extra label/balance columns.
    def test_no_label_column_in_node_features(self):
        # Import graph feature helpers inside the test.
        from src.graphsage.graph_build import (
            FORBIDDEN_NODE_FEATURE_COLUMNS,
            NODE_FEATURE_COLUMNS,
            build_node_features,
        )

        # Require the exact five graph-only node feature names in spec order.
        self.assertEqual(
            tuple(NODE_FEATURE_COLUMNS),
            (
                'in_degree',
                'out_degree',
                'log_sum_amount_in',
                'log_sum_amount_out',
                'distinct_counterparties',
            ),
        )
        # Require labels, balances, and raw IDs to stay out of the node feature contract.
        forbidden = {'label', 'isFraud', 'isFlaggedFraud', 'nameOrig', 'nameDest'}
        forbidden.update(
            {'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest'}
        )
        self.assertTrue(forbidden.issubset(set(FORBIDDEN_NODE_FEATURE_COLUMNS)))
        self.assertTrue(set(NODE_FEATURE_COLUMNS).isdisjoint(forbidden))
        # Build toy edges with extra label and balance columns that must be ignored.
        edges = pd.DataFrame(
            {
                'step': [1, 2],
                'type': ['TRANSFER', 'CASH_OUT'],
                'nameOrig': ['A', 'A'],
                'nameDest': ['B', 'B'],
                'amount': [10.0, 5.0],
                'label': [1, 0],
                'oldbalanceOrg': [100.0, 90.0],
            }
        )
        # Build sorted node features from the toy edges.
        nodes, features = build_node_features(edges)
        # Require sorted node IDs.
        self.assertEqual(list(nodes), ['A', 'B'])
        # Require exactly five graph-only columns.
        self.assertEqual(features.shape, (2, 5))
        # Require node A to have two outgoing edges, one counterparty, and log1p amount sum 15.
        np.testing.assert_allclose(
            features[0].astype(float),
            [0.0, 2.0, 0.0, math.log1p(15.0), 1.0],
            rtol=0.0,
            atol=1e-6,
        )
        # Require node B to have two incoming edges, one counterparty, and log1p amount sum 15.
        np.testing.assert_allclose(
            features[1].astype(float),
            [2.0, 0.0, math.log1p(15.0), 0.0, 1.0],
            rtol=0.0,
            atol=1e-6,
        )


# Cover sparse mean aggregation, neighbor cap, and deterministic toy training.
class SageModelTests(unittest.TestCase):
    # Require sparse row-normalized neighbor means to match a toy dense calculation.
    def test_sparse_mean_aggregator_on_toy_graph(self):
        # Import graph and model helpers inside the test.
        from src.graphsage.graph_build import build_neighbor_matrix
        from src.graphsage.sage_model import mean_aggregate_sparse
        import torch

        # Build a line A-B-C plus an isolated D using dev steps only.
        edges = pd.DataFrame(
            {
                'step': [1, 2],
                'nameOrig': ['A', 'B'],
                'nameDest': ['B', 'C'],
                'amount': [1.0, 2.0],
            }
        )
        # Build the capped row-normalized sparse neighbor matrix including isolated D.
        nodes, neighbor_matrix = build_neighbor_matrix(
            edges,
            node_ids=['A', 'B', 'C', 'D'],
        )
        # Require deterministic sorted node order.
        self.assertEqual(list(nodes), ['A', 'B', 'C', 'D'])
        # Require a scipy sparse matrix of the expected square shape.
        self.assertTrue(sparse.issparse(neighbor_matrix))
        self.assertEqual(neighbor_matrix.shape, (4, 4))
        # Build toy node features for the four nodes.
        features = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, 4.0]],
            dtype=torch.float32,
        )
        # Aggregate neighbor means through the sparse matrix.
        aggregated = mean_aggregate_sparse(features, neighbor_matrix)
        # Expect A=mean(B), B=mean(A,C), C=mean(B), and isolated D=zero.
        expected = torch.tensor(
            [[0.0, 1.0], [1.5, 1.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float32,
        )
        # Compare the sparse result with the toy dense expectation.
        self.assertTrue(
            torch.allclose(aggregated, expected, rtol=0.0, atol=1e-6)
        )

    # Require every row of the neighbor matrix to retain at most 15 neighbors.
    def test_neighbor_cap_limits_each_row(self):
        # Import the neighbor matrix builder inside the test.
        from src.graphsage.graph_build import build_neighbor_matrix

        # Build a hub with 30 distinct leaves to exceed the cap.
        rows = []
        for index in range(30):
            rows.append(
                {
                    'step': 1,
                    'nameOrig': 'HUB',
                    'nameDest': f'L{index:02d}',
                    'amount': 1.0,
                }
            )
        # Build the capped neighbor matrix.
        nodes, neighbor_matrix = build_neighbor_matrix(
            pd.DataFrame(rows),
            neighbor_cap=15,
            seed=2026,
        )
        # Require all 31 toy accounts to be represented.
        self.assertEqual(len(nodes), 31)
        # Count nonzeros per row after the cap and normalization.
        per_row = np.asarray(neighbor_matrix.getnnz(axis=1)).reshape(-1)
        # Require no row to exceed the 15-neighbor cap.
        self.assertLessEqual(int(per_row.max()), 15)
        # Require the hub row to be capped at exactly 15 neighbors.
        hub_index = list(nodes).index('HUB')
        self.assertEqual(int(per_row[hub_index]), 15)
        # Require another call with the same seed to produce the same sparse matrix.
        _nodes_again, matrix_again = build_neighbor_matrix(
            pd.DataFrame(rows),
            neighbor_cap=15,
            seed=2026,
        )
        self.assertEqual((neighbor_matrix != matrix_again).nnz, 0)

    # Require fixed seed 2026 to reproduce identical toy training losses and embeddings.
    def test_seed_determinism(self):
        # Import graph and model helpers inside the test.
        from src.graphsage.graph_build import build_neighbor_matrix, build_node_features
        from src.graphsage.sage_model import train_link_prediction
        import torch

        # Build a small connected toy graph with dev steps only.
        edges = pd.DataFrame(
            {
                'step': [1, 1, 2, 2, 3],
                'nameOrig': ['A', 'B', 'C', 'D', 'B'],
                'nameDest': ['B', 'C', 'D', 'A', 'D'],
                'amount': [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        # Build node features and the capped sparse neighbor matrix.
        nodes, features = build_node_features(edges)
        _nodes2, neighbor_matrix = build_neighbor_matrix(edges, node_ids=nodes)
        # Define toy positive directed pairs from the toy graph.
        positive_pairs = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [1, 3]], dtype=torch.long)
        # Run the same toy deterministic training twice with seed 2026.
        _model1, losses1, embeddings1 = train_link_prediction(
            torch.tensor(features, dtype=torch.float32),
            neighbor_matrix,
            positive_pairs,
            epochs=2,
            learning_rate=0.01,
            seed=2026,
        )
        # Repeat with identical inputs and seed.
        _model2, losses2, embeddings2 = train_link_prediction(
            torch.tensor(features, dtype=torch.float32),
            neighbor_matrix,
            positive_pairs,
            epochs=2,
            learning_rate=0.01,
            seed=2026,
        )
        # Require identical loss sequences.
        self.assertEqual(len(losses1), 2)
        self.assertEqual(len(losses2), 2)
        self.assertTrue(np.allclose(losses1, losses2, rtol=0.0, atol=1e-7))
        # Require identical output embeddings.
        self.assertEqual(tuple(embeddings1.shape), (4, 16))
        self.assertTrue(
            torch.allclose(embeddings1, embeddings2, rtol=0.0, atol=1e-7)
        )


# Cover one-shot output refusal and aggregate-only JSON validation.
class OutputGuardTests(unittest.TestCase):
    # Require the runner output guard to refuse an existing raw JSON path.
    def test_one_shot_output_guard(self):
        # Import the guard inside the test.
        from src.graphsage.step_run_graphsage import assert_output_absent

        # Use a temporary output path.
        with tempfile.TemporaryDirectory() as tmp:
            # Resolve a path that does not exist yet.
            target = Path(tmp) / 'graphsage-raw.json'
            # Require an absent output to pass the guard.
            self.assertIsNone(assert_output_absent(target))
            # Create the output file to simulate a previous run.
            target.write_text('{}', encoding='utf-8')
            # Require an existing output to refuse a second run.
            with self.assertRaises(RuntimeError):
                assert_output_absent(target)

    # Require aggregate-only validation to reject oversized row-level lists.
    def test_aggregates_only_json(self):
        # Import the aggregate-only validator inside the test.
        from src.graphsage.step_run_graphsage import assert_aggregates_only

        # Allow a nested aggregate payload with only short lists.
        payload = {
            'metrics': {'pr_auc': 0.5, 'rows': 86155},
            'features': ['f1', 'f2', 'f3'],
            'nested': {'values': [1, 2, 3]},
        }
        # Require a normal aggregate payload to pass.
        self.assertIsNone(assert_aggregates_only(payload, max_list=10))
        # Build a payload containing a row-level-sized list.
        bad = {'rows': list(range(11))}
        # Require any list longer than the allowed aggregate bound to raise.
        with self.assertRaises(ValueError):
            assert_aggregates_only(bad, max_list=10)
        # Require nested oversized lists to raise too.
        nested_bad = {'outer': {'inner': [0, 1, 2, 3, 4]}}
        with self.assertRaises(ValueError):
            assert_aggregates_only(nested_bad, max_list=4)


# Run the unittest module directly when invoked as a script.
if __name__ == '__main__':
    # Use unittest's default runner.
    unittest.main()
