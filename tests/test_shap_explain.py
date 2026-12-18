# Purpose: Define the failing-first contract for the S3 native SHAP explainers and reason codes.
# Inputs: Tiny in-memory toy matrices and toy models trained inside the tests, plus configs/reason_codes.json; no real feature table, data file, or model is read.
# Outputs: Unittest pass/fail results for tree and linear additivity, determinism, reason codes, layer totals, forbidden fields, config coverage, and sampling.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_shap_explain -v
# Used by: the S3 implementation in src/models/shap_explain.py and the S4 SHAP results round.

# Use the repository's unittest style so the file runs under the existing test command.
import unittest

# Read the committed reason-code map from the repository config path.
import json

# Resolve the config path relative to this test file.
from pathlib import Path

# Build toy matrices, labels, and deterministic random data without external files.
import numpy as np

# Use pandas frames so toy models receive named feature columns.
import pandas as pd

# Build the toy logistic pipeline with the same imputer, scaler, and logistic estimator structure.
from sklearn.impute import SimpleImputer

# Fit the toy linear classifier.
from sklearn.linear_model import LogisticRegression

# Assemble the toy preprocessing and classifier pipeline.
from sklearn.pipeline import Pipeline

# Standardise toy features inside the toy pipeline.
from sklearn.preprocessing import StandardScaler

# Fit the small toy tree ensemble and compute native margins for additivity.
from xgboost import DMatrix
from xgboost import XGBClassifier

# Import the module under test; this import fails first, which is the intended red state.
from src.models.shap_explain import (
    # Audit field names against the forbidden output list.
    assert_no_forbidden_output_fields,
    # Aggregate feature mean absolute SHAP totals by layer.
    layer_totals,
    # Compute analytic linear SHAP contributions and base value.
    linear_shap_contributions,
    # Draw deterministic no-replacement row indices.
    sample_row_indices,
    # Select positive reason codes and the no-positive fallback.
    top_reason_codes,
    # Compute native exact TreeSHAP contributions and base value.
    tree_shap_contributions,
    # Require every feature name to have a reason-code line.
    validate_reason_codes,
)

# List all 35 feature names from the frozen feature contract.
EXPECTED_FEATURES = [
    "amount",
    "log_amount",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
    "hour_of_day",
    "day_of_week",
    "sender_prior_count",
    "has_history",
    "sender_tx_count_1",
    "sender_amount_sum_1",
    "sender_distinct_recipients_1",
    "sender_tx_count_6",
    "sender_amount_sum_6",
    "sender_distinct_recipients_6",
    "sender_tx_count_24",
    "sender_amount_sum_24",
    "sender_distinct_recipients_24",
    "sender_tx_count_168",
    "sender_amount_sum_168",
    "sender_distinct_recipients_168",
    "sender_tx_count_this_step",
    "sender_steps_since_last_tx",
    "amount_to_prior_median",
    "new_recipient_flag",
    "rare_type_flag",
    "off_hours_surprisal",
    "recipient_in_degree_24h",
    "recipient_in_degree_total",
    "recipient_in_degree_this_step",
    "recipient_distinct_senders_total",
    "recipient_age_steps",
    "recipient_burst_ratio",
]


# Build a small deterministic toy feature frame and binary target.
def _toy_data(n_rows=160, seed=7):
    # Seed the generator so every toy model and split is reproducible.
    rng = np.random.default_rng(seed)
    # Draw four numeric feature columns.
    values = rng.normal(size=(n_rows, 4))
    # Name the columns like real feature names for readability.
    frame = pd.DataFrame(
        values,
        columns=["amount", "log_amount", "hour_of_day", "day_of_week"],
    )
    # Add missing values in one column to exercise the pipeline imputer.
    frame.loc[frame.index[:8], "hour_of_day"] = np.nan
    # Build a simple linear log-odds signal from three columns.
    logits = 1.3 * np.nan_to_num(frame["amount"].to_numpy()) - 0.7 * frame["log_amount"].to_numpy() + 0.2 * np.nan_to_num(frame["hour_of_day"].to_numpy())
    # Draw binary labels from the signal.
    labels = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    # Force one row of each class so both toy estimators can fit.
    labels[0] = 0
    labels[1] = 1
    # Return the feature frame and target array.
    return frame, labels


# Fit a small XGBoost toy model inside the test.
def _toy_tree_model():
    # Build the toy frame and target.
    frame, labels = _toy_data()
    # Create a tiny deterministic tree ensemble.
    model = XGBClassifier(
        n_estimators=5,
        max_depth=2,
        learning_rate=0.2,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=0,
        n_jobs=1,
    )
    # Fit the tree model on toy rows only.
    model.fit(frame, labels)
    # Return the trained toy model and data.
    return model, frame, labels


# Fit a small logistic toy pipeline inside the test.
def _toy_linear_model():
    # Build the toy frame and target.
    frame, labels = _toy_data()
    # Build the same imputer, scaler, and logistic structure as the real pipeline.
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=0,
                ),
            ),
        ]
    )
    # Fit the toy pipeline on toy rows only.
    pipeline.fit(frame, labels)
    # Return the trained toy pipeline and data.
    return pipeline, frame, labels


# Cover native tree SHAP additivity and determinism.
class TreeShapTests(unittest.TestCase):
    # Require contributions plus base to equal the XGBoost margin within 1e-4.
    def test_tree_contributions_plus_base_equal_margin(self):
        # Fit the tiny toy tree ensemble.
        model, frame, _ = _toy_tree_model()
        # Build a small evaluation slice from toy rows.
        x_eval = frame.iloc[:20].copy()
        # Compute native exact TreeSHAP contributions and base value.
        contributions, base_value = tree_shap_contributions(model, x_eval)
        # Require one contribution column per feature.
        self.assertEqual(contributions.shape, x_eval.shape)
        # Compute raw margins with the same native booster.
        margins = model.get_booster().predict(DMatrix(x_eval), output_margin=True)
        # Compute the additive reconstruction.
        reconstructed = contributions.sum(axis=1) + base_value
        # Measure the maximum absolute additivity error.
        max_error = float(np.max(np.abs(reconstructed - margins)))
        # Require the measured error to meet the tree tolerance.
        self.assertLessEqual(max_error, 1e-4)
        # Require row-wise agreement at the same tolerance.
        np.testing.assert_allclose(reconstructed, margins, atol=1e-4, rtol=0.0)

    # Require repeated native tree SHAP runs on the same input to be identical.
    def test_tree_contributions_are_deterministic(self):
        # Fit the tiny toy tree ensemble.
        model, frame, _ = _toy_tree_model()
        # Build a small evaluation slice from toy rows.
        x_eval = frame.iloc[:15].copy()
        # Compute the first explanation.
        first_contributions, first_base = tree_shap_contributions(model, x_eval)
        # Compute a second explanation on the same input.
        second_contributions, second_base = tree_shap_contributions(model, x_eval)
        # Require exact array equality on repeat.
        np.testing.assert_array_equal(first_contributions, second_contributions)
        # Require exact base value equality on repeat.
        self.assertEqual(first_base, second_base)


# Cover analytic linear SHAP additivity and determinism.
class LinearShapTests(unittest.TestCase):
    # Require contributions plus base to equal decision_function within 1e-6.
    def test_linear_contributions_plus_base_equal_decision_function(self):
        # Fit the tiny toy logistic pipeline.
        pipeline, frame, _ = _toy_linear_model()
        # Build a small evaluation slice from toy rows.
        x_eval = frame.iloc[:20].copy()
        # Draw a small toy background without replacement.
        background = frame.iloc[40:80].copy()
        # Compute analytic linear SHAP contributions and base value.
        contributions, base_value = linear_shap_contributions(pipeline, x_eval, background)
        # Require one contribution column per feature.
        self.assertEqual(contributions.shape, x_eval.shape)
        # Compute the model decision function after imputer and scaler.
        margins = pipeline.decision_function(x_eval)
        # Compute the additive reconstruction.
        reconstructed = contributions.sum(axis=1) + base_value
        # Measure the maximum absolute additivity error.
        max_error = float(np.max(np.abs(reconstructed - margins)))
        # Require the measured error to meet the linear tolerance.
        self.assertLessEqual(max_error, 1e-6)
        # Require row-wise agreement at the same tolerance.
        np.testing.assert_allclose(reconstructed, margins, atol=1e-6, rtol=0.0)

    # Require repeated analytic linear SHAP runs on the same input to be identical.
    def test_linear_contributions_are_deterministic(self):
        # Fit the tiny toy logistic pipeline.
        pipeline, frame, _ = _toy_linear_model()
        # Build a small evaluation slice from toy rows.
        x_eval = frame.iloc[:15].copy()
        # Build a small toy background.
        background = frame.iloc[40:80].copy()
        # Compute the first explanation.
        first_contributions, first_base = linear_shap_contributions(pipeline, x_eval, background)
        # Compute a second explanation on the same input.
        second_contributions, second_base = linear_shap_contributions(pipeline, x_eval, background)
        # Require exact array equality on repeat.
        np.testing.assert_array_equal(first_contributions, second_contributions)
        # Require exact base value equality on repeat.
        self.assertEqual(first_base, second_base)


# Cover reason-code selection and the no-positive fallback.
class ReasonCodeTests(unittest.TestCase):
    # Build a tiny reason map for synthetic feature names.
    def _reason_map(self):
        # Return one line per synthetic feature.
        return {
            "f0": "Feature zero line.",
            "f1": "Feature one line.",
            "f2": "Feature two line.",
            "f3": "Feature three line.",
        }

    # Require top 3 selection to keep only positive contributors in descending order.
    def test_top_reason_codes_use_only_positive_contributors(self):
        # Use the synthetic feature names.
        names = ["f0", "f1", "f2", "f3"]
        # Build a row with three positive values and one negative value.
        row = np.array([0.5, 0.2, -0.7, 0.1])
        # Select the reason codes.
        result = top_reason_codes(row, names, self._reason_map(), top_k=3)
        # Require the normal positive status.
        self.assertEqual(result["status"], "POSITIVE_CONTRIBUTORS")
        # Require exactly three positive contributors.
        self.assertEqual(len(result["reason_codes"]), 3)
        # Require descending positive order and no negative feature.
        self.assertEqual([item["feature"] for item in result["reason_codes"]], ["f0", "f1", "f3"])
        # Require each item to carry its mapped plain-English reason.
        self.assertEqual(result["reason_codes"][0]["reason"], "Feature zero line.")
        # Require all reported contributions to be strictly positive.
        self.assertTrue(all(item["shap_value"] > 0.0 for item in result["reason_codes"]))

    # Require fewer than three positive contributors to be returned as those that exist.
    def test_top_reason_codes_allow_fewer_than_three_positives(self):
        # Use the synthetic feature names.
        names = ["f0", "f1", "f2", "f3"]
        # Build a row with only one positive value.
        row = np.array([0.5, -0.2, -0.7, 0.0])
        # Select the reason codes.
        result = top_reason_codes(row, names, self._reason_map(), top_k=3)
        # Require the normal positive status.
        self.assertEqual(result["status"], "POSITIVE_CONTRIBUTORS")
        # Require only the single positive contributor.
        self.assertEqual(len(result["reason_codes"]), 1)
        # Require the positive feature to be selected.
        self.assertEqual(result["reason_codes"][0]["feature"], "f0")

    # Require no-positive rows to emit the sentinel plus the largest absolute contributor.
    def test_top_reason_codes_no_positive_contributor_fallback(self):
        # Use the synthetic feature names.
        names = ["f0", "f1", "f2", "f3"]
        # Build a row with no positive values and a largest absolute value at f1.
        row = np.array([-0.2, -0.7, -0.1, 0.0])
        # Select the reason codes.
        result = top_reason_codes(row, names, self._reason_map(), top_k=3)
        # Require the no-positive sentinel status.
        self.assertEqual(result["status"], "NO_POSITIVE_CONTRIBUTOR")
        # Require exactly one fallback entry.
        self.assertEqual(len(result["reason_codes"]), 1)
        # Require the largest absolute contributor feature.
        self.assertEqual(result["reason_codes"][0]["feature"], "f1")
        # Require the mapped reason line for that feature.
        self.assertEqual(result["reason_codes"][0]["reason"], "Feature one line.")
        # Require the recorded value to be the signed negative contribution.
        self.assertAlmostEqual(result["reason_codes"][0]["shap_value"], -0.7)


# Cover the committed reason-code map and the undefined-feature guard.
class ReasonCodeConfigTests(unittest.TestCase):
    # Load the committed reason-code map.
    def _load_map(self):
        # Resolve the repository root from this test file.
        root = Path(__file__).resolve().parents[1]
        # Read the committed JSON map.
        return json.loads((root / "configs" / "reason_codes.json").read_text(encoding="utf-8"))

    # Require one non-empty plain-English line for all 35 frozen features.
    def test_every_feature_has_a_reason_line(self):
        # Load the committed map.
        reason_map = self._load_map()
        # Require exactly the 35 expected feature keys.
        self.assertEqual(set(reason_map), set(EXPECTED_FEATURES))
        # Require every line to be a non-empty string.
        self.assertTrue(all(isinstance(value, str) and value.strip() for value in reason_map.values()))
        # Require no label, balance, or account-ID wording in any reason line.
        forbidden_terms = ("label", "balance", "isfraud", "isato", "nameorig", "namedest", "oldbalance", "newbalance")
        # Check every line against the forbidden terms.
        for value in reason_map.values():
            lowered = value.lower()
            # Require every forbidden term to be absent.
            self.assertFalse(any(term in lowered for term in forbidden_terms))
        # Require the map validator to accept all 35 features.
        validate_reason_codes(reason_map, EXPECTED_FEATURES)

    # Require a missing feature definition to block validation.
    def test_missing_reason_line_blocks(self):
        # Load the committed map.
        reason_map = self._load_map()
        # Remove one feature to simulate an undefined feature.
        del reason_map["amount"]
        # Require validation to fail with ValueError.
        with self.assertRaises(ValueError):
            # Validate against the full expected feature list.
            validate_reason_codes(reason_map, EXPECTED_FEATURES)


# Cover layer aggregation totals.
class LayerTotalTests(unittest.TestCase):
    # Require layer totals to sum to the overall feature total.
    def test_layer_totals_sum_to_overall_total(self):
        # Define synthetic feature names across the four layers.
        names = ["f_m1a", "f_m1b", "f_m2a", "f_m3a", "f_m4a"]
        # Define mean absolute SHAP per feature.
        mean_abs = np.array([0.5, 0.25, 0.75, 0.0, 0.1])
        # Map every feature to its layer.
        layer_by_feature = {
            "f_m1a": "m1_transaction",
            "f_m1b": "m1_transaction",
            "f_m2a": "m2_velocity",
            "f_m3a": "m3_behaviour",
            "f_m4a": "m4_graph",
        }
        # Aggregate the feature values by layer.
        totals = layer_totals(mean_abs, names, layer_by_feature)
        # Require all four fixed layers to be present.
        self.assertEqual(set(totals), {"m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph"})
        # Require the M1 total to match the sum of its feature values.
        self.assertAlmostEqual(totals["m1_transaction"], 0.75)
        # Require the layer totals to sum to the overall feature total.
        self.assertAlmostEqual(sum(totals.values()), float(mean_abs.sum()))


# Cover forbidden output-field auditing.
class ForbiddenFieldTests(unittest.TestCase):
    # Require clean field lists to pass and forbidden fields to fail.
    def test_forbidden_output_fields_are_rejected(self):
        # Require a clean feature list to pass the audit.
        assert_no_forbidden_output_fields(["amount", "log_amount", "m1_transaction"])
        # Check every required forbidden field name.
        for bad_field in ("label", "isFraud", "isATO", "oldbalanceOrg", "newbalanceDest", "nameOrig", "nameDest"):
            # Require the audit to raise on the forbidden field.
            with self.assertRaises(ValueError):
                # Trigger the audit with one forbidden field.
                assert_no_forbidden_output_fields(["amount", bad_field])


# Cover deterministic no-replacement sampling.
class SamplingTests(unittest.TestCase):
    # Require deterministic sampling without replacement.
    def test_sampling_is_deterministic_and_without_replacement(self):
        # Draw the 5,000-row sample twice with the frozen seed.
        first = sample_row_indices(20000, 5000, seed=2026)
        # Draw the same request a second time.
        second = sample_row_indices(20000, 5000, seed=2026)
        # Require exact repeat equality.
        np.testing.assert_array_equal(first, second)
        # Require the requested sample size.
        self.assertEqual(len(first), 5000)
        # Require no duplicate row indices.
        self.assertEqual(len(np.unique(first)), 5000)
        # Require all indices inside the row range.
        self.assertTrue(bool(np.all((first >= 0) & (first < 20000))))

    # Require the default seed to be 2026 for the background draw size too.
    def test_background_sampling_is_deterministic_without_replacement(self):
        # Draw the 2,000-row background twice with the frozen seed.
        first = sample_row_indices(10000, 2000, seed=2026)
        # Draw the same request a second time.
        second = sample_row_indices(10000, 2000, seed=2026)
        # Require exact repeat equality.
        np.testing.assert_array_equal(first, second)
        # Require the requested background size.
        self.assertEqual(len(first), 2000)
        # Require no duplicate background row indices.
        self.assertEqual(len(np.unique(first)), 2000)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
