# Purpose: Provide pure, toy-testable native SHAP contribution, reason-code, layer-total, sampling, and forbidden-field helpers.
# Inputs: In-memory numpy arrays, feature-name lists, fitted in-memory model or pipeline objects, layer maps, and reason-code maps only; no file reads.
# Outputs: Contribution matrices, base values, reason-code dictionaries, layer totals, sampled row indices, and validation results or errors.
# How to run: Imported by tests/test_shap_explain.py and later by the S3 explanation runner.
# Used by: The S2 SHAP test contract, the S3 explanation runner, and the S4 SHAP results round.

# Use numpy for array math and the seeded no-replacement sampler.
import numpy as np

# Use xgboost for the native pred_contribs path and its in-memory DMatrix wrapper.
import xgboost as xgb

# Define the four fixed layer names in manifest order.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Define the frozen set of forbidden output field names from the model input policy.
FORBIDDEN_OUTPUT_FIELDS = frozenset(
    {
        "event_sequence",
        "label",
        "step",
        "window",
        "isFraud",
        "isFlaggedFraud",
        "isATO",
        "ato_scenario",
        "dataset_source",
        "account_compromised",
        "ato_signals",
        "nameOrig",
        "nameDest",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    }
)

# Build a lowercase forbidden-name set once for case-insensitive field checks.
_FORBIDDEN_LOWER = frozenset(name.lower() for name in FORBIDDEN_OUTPUT_FIELDS)


# Compute native exact XGBoost TreeSHAP contributions and the base value from a fitted estimator.
def tree_shap_contributions(estimator, x_values):
    # Read the underlying booster from an XGBoost estimator or accept a booster directly.
    booster = estimator.get_booster() if hasattr(estimator, "get_booster") else estimator
    # Wrap the in-memory feature matrix without reading any file.
    dmatrix = xgb.DMatrix(x_values)
    # Request exact native tree contributions with the base value in the final column.
    raw_contributions = booster.predict(dmatrix, pred_contribs=True)
    # Convert the result to a float array for stable arithmetic.
    contributions_with_base = np.asarray(raw_contributions, dtype=float)
    # Reject unexpected shapes before splitting the base column.
    if contributions_with_base.ndim != 2 or contributions_with_base.shape[1] < 2:
        # Explain the required feature-plus-base output shape.
        raise ValueError("tree contributions must be a 2-D array with features plus a base column")
    # Keep every feature column except the final base-value column.
    feature_contributions = contributions_with_base[:, :-1].copy()
    # Read the final column as the row base values.
    base_values = contributions_with_base[:, -1]
    # Take the single base value expected for a frozen tree estimator.
    base_value = float(base_values[0])
    # Return the feature contributions and scalar base value.
    return feature_contributions, base_value


# Compute analytic linear SHAP contributions and the base value for a fitted preprocessing pipeline and logistic model.
def linear_shap_contributions(pipeline, x_values, background):
    # Read the fitted imputer step from the in-memory pipeline.
    imputer = pipeline.named_steps["imputer"]
    # Read the fitted scaler step from the in-memory pipeline.
    scaler = pipeline.named_steps["scaler"]
    # Read the fitted logistic classifier from the in-memory pipeline.
    model = pipeline.named_steps["model"]
    # Apply the fitted imputer and scaler to the explained rows first.
    x_processed = np.asarray(scaler.transform(imputer.transform(x_values)), dtype=float)
    # Apply the same fitted imputer and scaler to the background rows.
    background_processed = np.asarray(scaler.transform(imputer.transform(background)), dtype=float)
    # Read the logistic coefficients as a flat float vector.
    coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
    # Read the scalar logistic intercept.
    intercept = float(np.ravel(model.intercept_)[0])
    # Reject a coefficient and feature width mismatch before multiplying.
    if coefficients.size != x_processed.shape[1]:
        # Explain the required matching coefficient and feature count.
        raise ValueError("coefficient count does not match the preprocessed feature count")
    # Compute the background mean in preprocessed feature space.
    background_mean = background_processed.mean(axis=0)
    # Compute analytic linear SHAP as coefficient times deviation from the background mean.
    contributions = (x_processed - background_mean) * coefficients
    # Define the base value so contributions plus base equal the decision function.
    base_value = intercept + float(np.dot(coefficients, background_mean))
    # Return the feature contributions and scalar base value.
    return contributions, base_value


# Validate that every requested feature has a non-empty plain-English reason line.
def validate_reason_codes(reason_codes, feature_names):
    # Reject a non-mapping reason-code object before checking features.
    if not isinstance(reason_codes, dict):
        # Explain the required mapping shape.
        raise ValueError("reason codes must be a mapping from feature name to text")
    # Collect features with no reason-code entry.
    missing = [name for name in feature_names if name not in reason_codes]
    # Stop when any feature has no written reason line.
    if missing:
        # Name the missing features for an actionable failure.
        raise ValueError(f"missing reason codes for features: {missing}")
    # Collect features whose reason-code entry is empty or not text.
    empty = [
        name
        for name in feature_names
        if not isinstance(reason_codes[name], str) or not reason_codes[name].strip()
    ]
    # Stop when any feature has an empty reason line.
    if empty:
        # Name the empty reason-code features for an actionable failure.
        raise ValueError(f"empty reason codes for features: {empty}")
    # Return None when every requested feature has a valid reason line.
    return None


# Select the top positive SHAP contributors for one alert, with the no-positive fallback.
def top_reason_codes(contributions_row, feature_names, reason_codes, top_k=3):
    # Flatten the single-row contribution values into a float vector.
    values = np.asarray(contributions_row, dtype=float).reshape(-1)
    # Copy the ordered feature names into a list for indexing.
    names = list(feature_names)
    # Reject a contribution vector and feature-name length mismatch.
    if values.size != len(names):
        # Explain the required matching lengths.
        raise ValueError("contribution length does not match the feature name count")
    # Require every feature in this row to have a valid written reason line.
    validate_reason_codes(reason_codes, names)
    # Collect indices with strictly positive contributions.
    positive_indices = [index for index, value in enumerate(values) if value > 0.0]
    # Sort positive contributors by descending value and then original feature order.
    positive_indices.sort(key=lambda index: (-float(values[index]), index))
    # Keep at most the requested number of positive contributors.
    selected_indices = positive_indices[: max(0, int(top_k))]
    # Choose the status and fallback when no positive contributor exists.
    if selected_indices:
        # Mark the normal positive-contributor case.
        status = "POSITIVE_CONTRIBUTORS"
    else:
        # Mark the no-positive fallback case.
        status = "NO_POSITIVE_CONTRIBUTOR"
        # Choose the largest absolute contributor as the single fallback feature.
        selected_indices = [int(np.argmax(np.abs(values)))] if values.size else []
    # Build one reason-code record per selected feature.
    selected_codes = [
        {
            "feature": names[index],
            "reason": reason_codes[names[index]],
            "shap_value": float(values[index]),
        }
        for index in selected_indices
    ]
    # Return the status and ordered reason-code records.
    return {"status": status, "reason_codes": selected_codes}


# Aggregate per-feature mean absolute SHAP values into the four fixed layers.
def layer_totals(mean_abs_values, feature_names, feature_to_layer):
    # Flatten the mean absolute SHAP values into a float vector.
    values = np.asarray(mean_abs_values, dtype=float).reshape(-1)
    # Copy the ordered feature names into a list for indexing.
    names = list(feature_names)
    # Reject a values and feature-name length mismatch.
    if values.size != len(names):
        # Explain the required matching lengths.
        raise ValueError("mean absolute SHAP length does not match the feature name count")
    # Initialise every fixed layer total to zero so all four layers are reported.
    totals = {layer: 0.0 for layer in LAYER_NAMES}
    # Walk every feature and its mean absolute SHAP value.
    for name, value in zip(names, values):
        # Read the declared layer for this feature from the map.
        layer = feature_to_layer.get(name)
        # Reject a feature with no declared layer.
        if layer is None:
            # Name the feature missing from the map.
            raise ValueError(f"feature has no layer mapping: {name}")
        # Reject an unknown layer name.
        if layer not in totals:
            # Name the feature and unknown layer.
            raise ValueError(f"feature {name} has unknown layer: {layer}")
        # Add this feature's value into its layer total.
        totals[layer] += float(value)
    # Return the per-layer totals.
    return totals


# Draw deterministic row indices without replacement using the frozen 2026 seed.
def deterministic_sample(row_count, sample_size, seed=2026):
    # Convert sizes to ints so array shapes and errors are predictable.
    row_count_int = int(row_count)
    # Convert the requested sample size to an int.
    sample_size_int = int(sample_size)
    # Reject impossible sampling sizes.
    if row_count_int < 0 or sample_size_int < 0 or sample_size_int > row_count_int:
        # Explain the valid sampling bounds.
        raise ValueError("sample size must be between zero and the row count")
    # Build the frozen generator with the requested seed.
    rng = np.random.default_rng(int(seed))
    # Draw rows without replacement in deterministic order for this seed.
    return rng.choice(row_count_int, size=sample_size_int, replace=False)


# Provide the test-contract name for deterministic no-replacement row sampling.
def sample_row_indices(row_count, sample_size, seed=2026):
    # Delegate to the single seeded sampler so randomness stays in one place.
    return deterministic_sample(row_count, sample_size, seed=seed)


# Raise when any forbidden label, balance, account-ID, or audit field appears in an output field list.
def assert_no_forbidden_output_fields(field_names):
    # Accept one field name, a field mapping, or an iterable of field names.
    if isinstance(field_names, str):
        # Wrap a single field name in a list.
        fields = [field_names]
    elif isinstance(field_names, dict):
        # Inspect the keys of an output mapping.
        fields = list(field_names.keys())
    else:
        # Copy the iterable of field names into a list.
        fields = list(field_names)
    # Collect any forbidden field names found in the output list.
    rejected = []
    # Check every candidate output field name.
    for field in fields:
        # Lowercase the field name for case-insensitive comparison.
        lowered = str(field).lower()
        # Match exact forbidden names and balance-column prefixes.
        if lowered in _FORBIDDEN_LOWER or lowered.startswith("oldbalance") or lowered.startswith("newbalance"):
            # Record the offending field name.
            rejected.append(field)
    # Stop when at least one forbidden field is present.
    if rejected:
        # Name the offending fields for an actionable failure.
        raise ValueError(f"forbidden output fields present: {rejected}")
    # Return None when no forbidden field is present.
    return None
