# Purpose: Provide the stateful API scoring service, config-driven tier rule, in-memory or optionally journaled streaming state, and descriptive top-3 SHAP reasons.
# Inputs: A loaded two-model registry from src/api/model_loader.py, validated six-field events, and an optional EventJournal plus key bytes; state stays in memory unless the optional journal is enabled.
# Outputs: /health metadata, per-request scores, frozen thresholds, flags, tier labels, and top-3 signed-SHAP feature entries with descriptive non-causal reason text.
# How to run: Imported by src/api/app.py and tests/test_api_service.py; uses StateEngine.process_event and existing SHAP contribution helpers.
# Used by: the A13a FastAPI scoring service and the A24c opt-in persistence wiring.

# Use finite checks for the pure tier function.
import math

# Use locks so concurrent requests cannot race the in-memory StateEngine state.
import threading

# Use numpy for the SHAP contribution row conversion and finite checks.
import numpy as np

# Use pandas for the one-row ordered feature frame passed to frozen models and SHAP helpers.
import pandas as pd

# Reuse the journal's HMAC token function so live and replay engines see identical account tokens.
from src.api.journal import _token_for

# Reuse the existing streaming state engine used by the K2-K6 streaming scorer.
from src.feature_engineering.step01_state_engine import StateEngine

# Reuse the existing six-field event contract validator from src/streaming/event_contract.py.
from src.streaming.event_contract import validate_event

# Reuse the existing SHAP contribution and top-reason helpers so API explanations stay consistent with the SHAP runner.
from src.models.shap_explain import (
    linear_shap_contributions,
    top_reason_codes,
    tree_shap_contributions,
)

# Repeat a Model B row to the 20-row shape of the dev-batch parity contract for bitwise-equal linear scores.
PARITY_BATCH_ROWS = 20


# Build one six-field event whose account IDs are deterministic journal tokens.
def _tokenized_event(journal_key_bytes, event):
    # Return a new mapping so the validated request event is never mutated.
    return {
        # Preserve the validated step value.
        "step": event["step"],
        # Preserve the validated event sequence.
        "event_sequence": event["event_sequence"],
        # Replace the sender with the same keyed token stored by EventJournal.
        "nameOrig": _token_for(journal_key_bytes, event["nameOrig"]),
        # Replace the recipient with the same keyed token stored by EventJournal.
        "nameDest": _token_for(journal_key_bytes, event["nameDest"]),
        # Preserve the validated transaction type.
        "type": event["type"],
        # Preserve the validated amount value.
        "amount": event["amount"],
    }


# Map each supported model key to its in-memory streaming engine and last accepted sequence.
class ScoringService:
    # Capture the loaded model registry, optional journal, and fresh in-memory engines for this process.
    def __init__(self, models, journal=None, journal_key=None):
        # Store a shallow copy of the two-model registry.
        self.models = dict(models)
        # Keep the optional journal reference; None preserves the original in-memory-only behavior.
        self.journal = journal
        # Keep key bytes only when a journal is enabled so live tokenization matches replay.
        if journal is not None:
            # Require non-empty byte key material when the journal is enabled.
            if not isinstance(journal_key, (bytes, bytearray)) or not journal_key:
                # Reject missing key material before any replay can run.
                raise ValueError("journal_key must be non-empty bytes when journal is enabled")
            # Store an immutable key copy for live HMAC tokenization.
            self._journal_key_bytes = bytes(journal_key)
        else:
            # Leave key bytes unset when no journal is enabled.
            self._journal_key_bytes = None
        # Create one fresh state engine per model so each model stream keeps its own state.
        self.engines = {key: StateEngine() for key in self.models}
        # Track the last accepted event sequence per model to reject duplicate or backward events.
        self.last_sequences = {key: -1 for key in self.models}
        # Create one reentrant lock per model to serialize state updates and scoring.
        self.locks = {key: threading.RLock() for key in self.models}
        # Rebuild journaled feature state and sequence guards without scoring or SQLite writes.
        self._replay_journal()

    # Rebuild feature state and sequence guards from the optional journal in stored id order.
    def _replay_journal(self):
        # Do nothing when the journal is disabled so behavior matches the original service.
        if self.journal is None:
            # Return without reading or writing SQLite.
            return
        # Replay each model key against its own independent engine and sequence guard.
        for key in self.models:
            # Read rows for this model in id order and validate every stored row.
            for event in self.journal.replay(key):
                # Read the stored sequence used by the live duplicate/backward guard.
                sequence = int(event["event_sequence"])
                # Skip a sequence the live guard would have rejected before journal append.
                if sequence <= self.last_sequences[key]:
                    # Continue to the next stored row without changing state.
                    continue
                # Replay through the public engine path only and skip rows the engine rejects.
                try:
                    # Feed the already-tokenized journal event directly to the engine.
                    self.engines[key].process_event(event)
                # Mirror live behavior for engine-rejected rows without updating the sequence guard.
                except ValueError:
                    # Skip engine-rejected rows; no scoring, monitor, or store write occurs.
                    continue
                # Set the sequence guard only after the engine accepts the event, exactly as live does.
                self.last_sequences[key] = sequence

    # Return the /health response dictionary with names, hashes, and loaded=true.
    def health(self):
        # Build the hashes dictionary in fixed model-key order.
        hashes = {
            key: self.models[key].sha256 for key in ("a", "b")
        }
        # Add the verified Model B IF hash when the watchdog is loaded.
        if self.models["b"].if_sha256 is not None:
            # Report the IF hash under the b_if key.
            hashes["b_if"] = self.models["b"].if_sha256
        # Build the names and hashes dictionaries in fixed model-key order.
        health_body = {
            "status": "ok",
            "loaded": True,
            "model_names": {
                key: self.models[key].name for key in ("a", "b")
            },
            "hashes": hashes,
        }
        # Return the response dictionary.
        return health_body

    # Refuse an unsupported model key with a dedicated error for the app to map to 400.
    def is_supported_model(self, model_key):
        # Return whether the normalized model key exists in the registry.
        return str(model_key).strip().lower() in self.models

    # Score one validated event for one model and update that model's in-memory state.
    def score_event(self, model_key, event):
        # Normalise the model key before lookups.
        key = str(model_key).strip().lower()
        # Require a loaded model before touching state.
        if key not in self.models:
            # Raise a value error for an unsupported model key.
            raise ValueError(f"unknown model: {model_key!r}")
        # Validate the event through the existing contract before locking or state updates.
        validated_event = validate_event(event)
        # Lock this model so state updates and sequence checks are atomic.
        with self.locks[key]:
            # Read the event sequence used for duplicate and order checks.
            sequence = int(validated_event["event_sequence"])
            # Reject repeated or backward sequences before StateEngine can advance or double-count state.
            if sequence <= self.last_sequences[key]:
                # Raise a value error so the app returns 422 for invalid input.
                raise ValueError(
                    f"event_sequence must increase monotonically per model: got {sequence} "
                    f"after {self.last_sequences[key]}"
                )
            # Journal the validated raw event before any engine state can change.
            if self.journal is not None:
                # Persist the row and commit before the engine updates in-memory state.
                self.journal.append(key, validated_event)
                # Build the tokenized event so the live engine sees the same tokens as replay.
                engine_event = _tokenized_event(self._journal_key_bytes, validated_event)
            else:
                # Preserve the original raw event path when the journal is disabled.
                engine_event = validated_event
            # Compute features through the public StateEngine path; state advances inside this call.
            features = self.engines[key].process_event(engine_event)
            # Remember the accepted sequence after the engine succeeds.
            self.last_sequences[key] = sequence
            # Read the loaded model metadata for this key.
            model = self.models[key]
            # Score the prior-state feature mapping through the frozen adapter's recorded feature order.
            score_value = _score_features(model, features)
            # Compute the frozen threshold flag with the inclusive score >= threshold rule.
            flagged = bool(score_value >= model.threshold)
            # Map the score to the fixed HOLD/VERIFY/ALLOW tier using the config hold cut.
            tier = assign_tier(score_value, model.threshold, model.hold_cut)
            # Compute the descriptive top-3 signed SHAP feature entries for this scored row.
            top3_reasons = explain_top3_reasons(model, features)
            # Build the logistic /score response body without any watchdog fields yet.
            response_body = {
                "score": score_value,
                "threshold": float(model.threshold),
                "flagged": flagged,
                "tier": tier,
                "top3_reasons": top3_reasons,
            }
            # Add the Model B shadow watchdog without changing any logistic output field.
            if key == "b":
                # Compute the shadow watchdog object when the IF estimator is loaded.
                watchdog = _score_if_shadow(model, features)
                # Attach the watchdog only when the IF estimator is present.
                if watchdog is not None:
                    # Add the shadow watchdog response object.
                    response_body["watchdog"] = watchdog
            # Return the response body.
            return response_body


# Map one score to the fixed HOLD, VERIFY, or ALLOW tier from the frozen threshold and config hold cut.
def assign_tier(score, threshold, hold_cut):
    # Convert all three values to floats for consistent comparisons.
    score_value = float(score)
    # Read the frozen threshold as float.
    threshold_value = float(threshold)
    # Read the config-driven hold cut as float.
    hold_cut_value = float(hold_cut)
    # Reject non-finite inputs before applying the rule.
    if not (
        math.isfinite(score_value)
        and math.isfinite(threshold_value)
        and math.isfinite(hold_cut_value)
    ):
        # Raise a clear value error for non-finite tier inputs.
        raise ValueError("score, threshold, and hold_cut must be finite")
    # Assign HOLD when the score reaches the fixed hold cut.
    if score_value >= hold_cut_value:
        # Return the HOLD tier label.
        return "HOLD"
    # Assign VERIFY when the score reaches the threshold but stays below the hold cut.
    if score_value >= threshold_value:
        # Return the VERIFY tier label.
        return "VERIFY"
    # Assign ALLOW when the score sits below the frozen threshold.
    return "ALLOW"


# Score one ordered feature mapping with the frozen IF estimator in shadow mode.
def _score_if_shadow(model, features):
    # Return None when the IF estimator is not loaded for this model.
    if model.if_model is None:
        # Signal that no shadow watchdog object should be attached.
        return None
    # Read the frozen ordered IF feature names.
    feature_names = list(model.if_features)
    # Require the recorded IF feature names to be present.
    if not feature_names:
        # Stop clearly if the IF feature contract was not loaded.
        raise RuntimeError("Model B IF feature names are not loaded")
    # Build one ordered feature row using recorded median fill for missing values.
    row = {}
    # Walk every IF feature in frozen order.
    for name in feature_names:
        # Read the streaming feature value when present.
        value = features.get(name, np.nan)
        # Detect missing or NaN values before median fill.
        if value is None or bool(pd.isna(value)):
            # Fill missing values with the recorded history median.
            value = model.if_median_fill[name]
        # Store the filled value under the exact IF feature name.
        row[name] = value
    # Build the one-row float32 frame exactly as the batch IF path does.
    row_frame = pd.DataFrame([row], columns=feature_names).astype(np.float32)
    # Compute the frozen IF anomaly score as -score_samples.
    score_value = float(-model.if_model.score_samples(row_frame)[0])
    # Require a finite IF anomaly score before returning it.
    if not math.isfinite(score_value):
        # Stop clearly if the IF estimator produced a non-finite score.
        raise RuntimeError("Model B IF shadow score is not finite")
    # Return the shadow watchdog object with the fixed-cut would_alert flag.
    return {
        "score": score_value,
        "would_alert": bool(score_value >= float(model.if_cut)),
        "mode": "shadow",
    }


# Score one ordered feature mapping with the frozen adapter and exact dev-batch parity for Model B.
def _score_features(model, features):
    # Keep Model A on the existing single-row XGBoost path, which is row-count independent here.
    if model.key == "a":
        # Return the frozen adapter probability as a Python float.
        return float(model.adapter.score_row(features))
    # Build the ordered one-row feature frame for the linear pipeline.
    row_frame = _ordered_row_frame(model, features)
    # Repeat the single row to a fixed 20-row block so the linear pipeline uses the same BLAS path as the 20-row dev batch.
    parity_frame = pd.concat(
        [row_frame] * PARITY_BATCH_ROWS,
        ignore_index=True,
    )
    # Score the repeated block through the frozen adapter and return the first (the event's) probability.
    return float(model.adapter.score_rows(parity_frame)[0])


# Build the ordered one-row feature frame expected by the frozen model and SHAP helpers.
def _ordered_row_frame(model, features):
    # Read the frozen feature order from the adapter.
    feature_names = list(model.adapter.feature_names)
    # Build one row using only the recorded feature columns in exact order.
    row_frame = pd.DataFrame(
        [{name: features[name] for name in feature_names}],
        columns=feature_names,
    )
    # Return the ordered one-row frame.
    return row_frame


# Compute the top three signed SHAP feature contributions with descriptive reason text.
def explain_top3_reasons(model, features):
    # Build the ordered one-row frame shared by scoring and explanation.
    row_frame = _ordered_row_frame(model, features)
    # Choose the existing SHAP path by the frozen model type.
    if model.key == "a":
        # Use native exact TreeSHAP for the frozen XGBoost model.
        contributions, _base = tree_shap_contributions(model.adapter.estimator, row_frame)
    else:
        # Require the frozen linear SHAP background for the logistic pipeline.
        if model.background is None:
            # Stop clearly if the background was not loaded at startup.
            raise RuntimeError("Model B linear SHAP background is not loaded")
        # Use analytic linear SHAP for the frozen logistic pipeline and background.
        contributions, _base = linear_shap_contributions(
            model.adapter.estimator,
            row_frame,
            model.background,
        )
    # Read the single-row contributions as a flat float vector.
    values = np.asarray(contributions, dtype=float).reshape(-1)
    # Read the ordered feature names for the existing top-reason helper.
    feature_names = [str(name) for name in model.adapter.feature_names]
    # Reject a length mismatch before selecting reasons.
    if values.size != len(feature_names):
        # Report the unexpected SHAP shape.
        raise RuntimeError("SHAP contribution length does not match feature count")
    # Reuse the existing top-reason helper so positive-contributor ordering and fallback stay consistent with SHAP outputs.
    selected = top_reason_codes(
        values,
        feature_names,
        model.reason_codes,
        top_k=3,
    )
    # Return the descriptive signed-SHAP feature entries exactly as the shared helper builds them.
    return selected["reason_codes"]
