# Purpose: Hold the fixed feature-window and threshold settings from docs/feature-spec.md as named constants.
# Inputs: None; every value is a module constant copied from the feature spec.
# Outputs: Window sizes, cold-start thresholds, smoothing values, type categories, and emitted-type settings.
# How to run: Imported by src/feature_engineering/step01_state_engine.py, src/feature_engineering/step02_build_feature_tables.py, and tests.
# Used by: the stateful feature engine, the feature-table builder, and tests/test_features_engine.py.

# The spec defines four sender windows in steps; keep each size as its own named constant.
WINDOW_1 = 1

# The six-step window supports short-term velocity checks in the spec.
WINDOW_6 = 6

# The 24-step window matches one day of hourly steps in the spec.
WINDOW_24 = 24

# The 168-step window matches one week of hourly steps in the spec.
WINDOW_168 = 168

# Keep the canonical ascending order so every loop and manifest row is deterministic.
WINDOW_STEPS = (WINDOW_1, WINDOW_6, WINDOW_24, WINDOW_168)

# The spec defines cold start as fewer than five prior sender transactions.
COLD_START_PRIOR_COUNT = 5

# The spec marks a type as rare when its prior sender share is below ten percent.
RARE_TYPE_SHARE_THRESHOLD = 0.10

# The spec smooths off-hours surprisal with the 24 hourly bins in the denominator.
OFF_HOURS_SMOOTHING = 24

# The spec uses 24 hourly steps per day for hour_of_day and the hour histogram.
HOURS_PER_DAY = 24

# The spec uses seven days per week for day_of_week.
DAYS_PER_WEEK = 7

# The burst-ratio denominator divides the 168-step count by seven days.
BURST_SCALE_DAYS = 7

# The spec derives day_of_week from whole days, so one day is 24 steps.
STEPS_PER_DAY = 24

# Fix the type vocabulary so both models always emit the same one-hot columns.
TYPE_CATEGORIES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

# The spec emits only TRANSFER and CASH_OUT rows for Model A, while still processing all rows.
MODEL_A_EMITTED_TYPES = ("TRANSFER", "CASH_OUT")

# The recipient side only needs the 24-step and 168-step windows from the spec.
RECIPIENT_WINDOW_STEPS = (WINDOW_24, WINDOW_168)

# The layer names are fixed by the output contract so file names and manifests match.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# The manifest column names are fixed by section 5 of the feature spec.
MANIFEST_COLUMNS = ("column", "layer", "formula", "cold-start rule", "dtype")
