# Purpose: Provide per-model rolling alert-volume monitors for the A13b API.
# Inputs: DEV-only baseline alert rates from configs/api_monitor.json and per-event flagged booleans from /score.
# Outputs: Per-model status, alert_rate, baseline_rate, window_size, fallback_recommended snapshots; fallback_recommended is a flag only and does not implement the S2 policy.
# How to run: Imported by src/api/scoring.py, src/api/app.py, and tests/test_api_monitor_store.py.
# Used by: GET /monitor and POST /score monitor updates in the A13b FastAPI service.
# Note: The 0.5x-2x band is a design choice from the rolling-backtest alert-volume spread (0.16x to 5x). It is not a tuned or validated value.

# Use math for finite validation of rates and multipliers.
import math

# Use threading so concurrent requests update and read one monitor safely.
import threading

# Use deque to retain only the last N scored event outcomes.
from collections import deque

# Keep the frozen rolling window length of 1000 scored events.
WINDOW_SIZE = 1000

# Keep the frozen warm-up threshold of 200 scored events.
WARMING_UP_MIN_EVENTS = 200

# Keep the frozen low-band multiplier of 0.5 times the DEV baseline rate.
LOW_MULTIPLIER = 0.5

# Keep the frozen high-band multiplier of 2.0 times the DEV baseline rate.
HIGH_MULTIPLIER = 2.0


# Keep the recent flagged outcomes and report the current alert-volume status.
class AlertMonitor:
    # Validate the baseline and thresholds and allocate the bounded rolling deque.
    def __init__(
        self,
        baseline_rate,
        window_size=WINDOW_SIZE,
        min_events=WARMING_UP_MIN_EVENTS,
        low_multiplier=LOW_MULTIPLIER,
        high_multiplier=HIGH_MULTIPLIER,
    ):
        # Reject boolean baselines before converting to float.
        if isinstance(baseline_rate, bool):
            # Raise a clear value error for a boolean baseline.
            raise ValueError("baseline_rate must be a finite number in (0, 1]")
        # Convert the baseline to float for comparisons.
        baseline_value = float(baseline_rate)
        # Require a finite positive baseline at or below one.
        if not math.isfinite(baseline_value) or baseline_value <= 0.0 or baseline_value > 1.0:
            # Report the invalid baseline range.
            raise ValueError("baseline_rate must be a finite number in (0, 1]")
        # Reject boolean window lengths before int conversion.
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
            # Report the invalid rolling-window length.
            raise ValueError("window_size must be a positive integer")
        # Reject boolean warm-up thresholds before int conversion.
        if isinstance(min_events, bool) or not isinstance(min_events, int) or min_events < 0:
            # Report the invalid warm-up event count.
            raise ValueError("min_events must be a non-negative integer")
        # Require a warm-up threshold no larger than the rolling window.
        if min_events > window_size:
            # Report the impossible warm-up and window combination.
            raise ValueError("min_events must be at or below window_size")
        # Reject boolean low multipliers before float conversion.
        if isinstance(low_multiplier, bool):
            # Report the invalid low-band multiplier type.
            raise ValueError("low_multiplier must be a finite positive number")
        # Convert the low multiplier to float for comparisons.
        low_value = float(low_multiplier)
        # Reject boolean high multipliers before float conversion.
        if isinstance(high_multiplier, bool):
            # Report the invalid high-band multiplier type.
            raise ValueError("high_multiplier must be a finite positive number")
        # Convert the high multiplier to float for comparisons.
        high_value = float(high_multiplier)
        # Require finite positive multipliers.
        if not math.isfinite(low_value) or low_value <= 0.0 or not math.isfinite(high_value) or high_value <= 0.0:
            # Report the invalid multiplier range.
            raise ValueError("low_multiplier and high_multiplier must be finite positive numbers")
        # Require the low band to sit below the high band.
        if low_value >= high_value:
            # Report the reversed band configuration.
            raise ValueError("low_multiplier must be below high_multiplier")
        # Store the validated DEV baseline rate.
        self.baseline_rate = baseline_value
        # Store the configured maximum number of events retained.
        self.max_window_size = int(window_size)
        # Store the validated warm-up event threshold.
        self.min_events = int(min_events)
        # Store the validated low multiplier.
        self.low_multiplier = low_value
        # Store the validated high multiplier.
        self.high_multiplier = high_value
        # Retain only the latest outcome booleans with the fixed deque cap.
        self._events = deque(maxlen=self.max_window_size)
        # Protect deque updates and snapshot reads for concurrent requests.
        self._lock = threading.RLock()

    # Record one scored event outcome as flagged or not flagged.
    def record(self, flagged):
        # Serialize the append against snapshot reads.
        with self._lock:
            # Store a plain bool so arithmetic and comparisons stay simple.
            self._events.append(bool(flagged))
        # Return None because record only updates in-memory state.
        return None

    # Build the per-model monitor snapshot required by GET /monitor.
    def snapshot(self):
        # Serialize the read against concurrent appends.
        with self._lock:
            # Count the currently retained events in the rolling window.
            count = len(self._events)
            # Count the retained flagged events in the same window.
            flagged_count = sum(1 for value in self._events if value)
        # Compute the observed alert rate with an empty-window zero default.
        alert_rate = (flagged_count / count) if count else 0.0
        # Check WARMING_UP before LOW or HIGH so tiny windows never trigger bands.
        if count < self.min_events:
            # Mark streams below the 200-event warm-up threshold.
            status = "WARMING_UP"
        # Check LOW with a strict below comparison at 0.5x baseline.
        elif alert_rate < self.low_multiplier * self.baseline_rate:
            # Mark alert rates strictly below the low band.
            status = "LOW"
        # Check HIGH with a strict above comparison at 2x baseline.
        elif alert_rate > self.high_multiplier * self.baseline_rate:
            # Mark alert rates strictly above the high band.
            status = "HIGH"
        # Fall back to OK when the rate is inside the inclusive band.
        else:
            # Mark in-band streams OK.
            status = "OK"
        # Return exactly the five documented monitor fields.
        return {
            "status": status,
            "alert_rate": float(alert_rate),
            "baseline_rate": float(self.baseline_rate),
            "window_size": int(count),
            "fallback_recommended": bool(status == "HIGH"),
        }


# Build the separate Model B shadow monitor from the validated IF cut config.
def build_shadow_monitor(if_cut_config):
    # Require a mapping payload from configs/api_if_cut.json.
    if not isinstance(if_cut_config, dict):
        # Report the missing IF cut config mapping.
        raise ValueError("IF cut config must be a mapping")
    # Read the recorded validation sanity alert rate as the shadow baseline.
    baseline = if_cut_config.get("validation_alert_rate")
    # Fall back to the frozen alert fraction only when the sanity rate is zero.
    if baseline is None or float(baseline) <= 0.0:
        # Read the frozen alert fraction from the same config.
        baseline = if_cut_config.get("alert_fraction")
    # Require a baseline value before constructing the monitor.
    if baseline is None:
        # Report the missing baseline field.
        raise ValueError("IF cut config missing validation_alert_rate and alert_fraction")
    # Construct the shadow monitor with the config baseline.
    return AlertMonitor(baseline)


# Build one AlertMonitor per supported model from the validated monitor config.
def build_monitors(monitor_config):
    # Require a model mapping in the validated config.
    models = monitor_config.get("models") if isinstance(monitor_config, dict) else None
    # Stop when the monitor config does not have a model mapping.
    if not isinstance(models, dict):
        # Report the missing models mapping.
        raise ValueError("monitor config must contain a models object")
    # Require exactly the two supported model keys.
    if set(models) != {"a", "b"}:
        # Report the invalid model key set.
        raise ValueError("monitor config models must contain exactly 'a' and 'b'")
    # Map each model key to a fresh monitor using its DEV baseline.
    monitors = {}
    # Walk both model keys in fixed order.
    for key in ("a", "b"):
        # Read the model's baseline rate from the config entry.
        entry = models[key]
        # Require the baseline rate field before constructing the monitor.
        if not isinstance(entry, dict) or "baseline_rate" not in entry:
            # Report the missing baseline field.
            raise ValueError(f"monitor config entry {key!r} missing baseline_rate")
        # Construct the per-model monitor with the config baseline.
        monitors[key] = AlertMonitor(entry["baseline_rate"])
    # Return the initialized monitor mapping.
    return monitors
