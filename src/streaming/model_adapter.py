# Purpose: Load frozen K3 models without label-joining loaders and score ordered stream feature mappings.
# Inputs: An estimator, ordered feature names, threshold, or a model name and artifact directory for frozen loading.
# Outputs: Per-row and per-chunk probabilities and a threshold-compatible adapter for the K3 equivalence script.
# How to run: Imported by tests/test_streaming_equivalence.py and src/streaming/step01_verify_equivalence.py.
# Used by: the K3 streaming equivalence gate and later frozen-model scoring rounds.

# Use JSON to read the frozen feature order and threshold selections.
import json

# Use pathlib to resolve artifact and selection paths.
from pathlib import Path

# Use joblib to load the frozen estimator directly without the label-joining loaders.
import joblib

# Use pandas to preserve named feature columns and recorded order.
import pandas as pd


# Map each supported model label to its frozen estimator name and artifact file.
_MODEL_FILES = {
    "A": ("xgboost", "final_xgboost.joblib"),
    "B": ("logistic", "final_logistic.joblib"),
}


# Wrap one frozen estimator with the exact recorded feature order and threshold.
class FrozenModelAdapter:
    # Store the estimator, recorded feature order, and frozen threshold.
    def __init__(self, estimator, feature_names, threshold):
        # Keep the ordered feature names as a tuple so later mutations cannot reorder scoring.
        names = tuple(str(name) for name in feature_names)
        # Reject an empty feature contract instead of building an unusable one-row frame.
        if not names:
            # Raise a clear error for missing recorded features.
            raise ValueError("feature_names must contain at least one feature")
        # Reject duplicate names because the model matrix must have one column per feature.
        if len(set(names)) != len(names):
            # Raise a clear error for ambiguous feature order.
            raise ValueError("feature_names must be unique")
        # Store the frozen estimator loaded by the caller.
        self.estimator = estimator
        # Store the exact order used by the trained model.
        self.feature_names = names
        # Store the frozen decision threshold as a float.
        self.threshold = float(threshold)

    # Build a feature-order frame from a list of feature mappings.
    def _frame_from_mappings(self, rows):
        # Build one ordered frame with only the recorded feature columns.
        return pd.DataFrame(
            [{name: row[name] for name in self.feature_names} for row in rows],
            columns=list(self.feature_names),
        )

    # Build a feature-order frame from a DataFrame or mapping iterable.
    def _select_frame(self, rows):
        # Preserve named columns when the caller already supplies a DataFrame.
        if isinstance(rows, pd.DataFrame):
            # Check for a missing recorded feature before selecting columns.
            missing = [name for name in self.feature_names if name not in rows.columns]
            # Raise a clear error naming every missing feature.
            if missing:
                # Report the missing feature names.
                raise KeyError(f"missing feature columns: {missing}")
            # Select columns by recorded order and copy so caller mutations cannot leak in.
            return rows.loc[:, list(self.feature_names)].copy()
        # Build an ordered frame from mapping rows otherwise.
        return self._frame_from_mappings(rows)

    # Return probabilities from one already ordered frame.
    def _predict_frame(self, frame):
        # Ask the frozen estimator for positive-class probabilities.
        probabilities = self.estimator.predict_proba(frame)
        # Return the positive-class column as a one-dimensional float array.
        return probabilities[:, 1].astype(float)

    # Score one feature mapping through the recorded feature order.
    def score_row(self, features):
        # Build a one-row frame with the recorded order.
        frame = self._frame_from_mappings([features])
        # Return the positive-class probability as a Python float.
        return float(self._predict_frame(frame)[0])

    # Score many feature mappings or a feature DataFrame through the recorded order.
    def score_rows(self, rows):
        # Select the recorded columns from either a DataFrame or mapping iterable.
        frame = self._select_frame(rows)
        # Return the positive-class probabilities in row order.
        return self._predict_frame(frame)


# Load one frozen model directly by joblib and assert threshold mirror equality.
def load_frozen_model(model_name, artifact_dir):
    # Normalise the model label for case-insensitive calls.
    key = str(model_name).upper()
    # Reject any model without a frozen deployment artifact mapping.
    if key not in _MODEL_FILES:
        # Name the supported model labels in the error.
        raise ValueError(f"unsupported model name: {model_name!r}")
    # Resolve the estimator key and filename for this model.
    estimator_key, estimator_file = _MODEL_FILES[key]
    # Resolve the artifact directory once.
    directory = Path(artifact_dir)
    # Load the selection file that stores the frozen feature order and threshold.
    with (directory / "dev_selection.json").open(encoding="utf-8") as handle:
        # Parse the selection JSON.
        selection = json.load(handle)
    # Load the final results file that mirrors the frozen threshold.
    with (directory / "final_results.json").open(encoding="utf-8") as handle:
        # Parse the final results JSON.
        final_results = json.load(handle)
    # Read the ordered feature list from the selection file.
    feature_names = list(selection["features"])
    # Read the selected threshold for this estimator.
    threshold = float(selection[estimator_key]["threshold"])
    # Read the mirrored threshold from the final results file.
    mirrored = float(final_results["estimators"][estimator_key]["threshold"])
    # Reject a mismatch instead of silently choosing one threshold.
    if threshold != mirrored:
        # Report both values for an actionable failure.
        raise ValueError(
            f"{key} threshold mismatch: selection={threshold} final_results={mirrored}"
        )
    # Load the estimator directly with joblib so label-joining loaders are never called.
    estimator = joblib.load(directory / estimator_file)
    # Read the model's fitted feature order when the estimator exposes one.
    fitted_order = getattr(estimator, "feature_names_in_", None)
    # Compare fitted names with the recorded order when available.
    if fitted_order is not None:
        # Normalize fitted names to plain strings for comparison.
        fitted_names = [str(name) for name in fitted_order]
        # Reject a mismatch so the adapter cannot silently reorder the model input.
        if fitted_names != feature_names:
            # Raise a clear mismatch error.
            raise ValueError(f"{key} feature order does not match dev_selection.json")
    # Return the adapter bound to the frozen model and threshold.
    return FrozenModelAdapter(estimator, feature_names, threshold)
