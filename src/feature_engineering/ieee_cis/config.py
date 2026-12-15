# Purpose: Hold the frozen IEEE-CIS I2 feature settings from docs/ieee-cis-validation-spec.md Amendment 4.
# Inputs: None; every value is a module constant copied from the frozen spec and its amendments.
# Outputs: Window sizes, key columns, category rules, layer names, vendor column groups, and audit sets.
# How to run: Imported by the IEEE-CIS state engine, builder, verification helpers, and tests.
# Used by: the Round I2 IEEE-CIS feature build and the full repository test suite.

# Define the four frozen lookback windows in hour steps.
WINDOW_1 = 1

# Define the six-step window.
WINDOW_6 = 6

# Define the one-day window.
WINDOW_24 = 24

# Define the one-week window.
WINDOW_168 = 168

# Keep the windows in canonical ascending order so every loop is deterministic.
WINDOW_STEPS = (WINDOW_1, WINDOW_6, WINDOW_24, WINDOW_168)

# Define the M4 graph degree windows from Amendment 4.
GRAPH_WINDOW_STEPS = (WINDOW_24, WINDOW_168)

# Define the cold-start threshold copied from docs/feature-spec.md.
COLD_START_PRIOR_COUNT = 5

# Define the minimum train-window category frequency for M1 one-hot columns.
MIN_CATEGORY_FREQUENCY = 0.01

# Define the step size in seconds, so one step is one hour.
STEP_SECONDS = 3600

# Define the frozen train-window end timestamp.
TRAIN_END_TRANSACTION_DT = 11093712

# Define the frozen validation-window end timestamp.
VALIDATION_END_TRANSACTION_DT = 13452421

# Define the frozen window labels in temporal order.
WINDOW_NAMES = ("train", "validation", "test")

# Define the primary entity key columns from Amendment 1.
PRIMARY_KEY_COLUMNS = ("card1", "card2", "card3", "card4", "card5", "card6")

# Define the sensitivity entity key columns from Amendment 1.
SENSITIVITY_KEY_COLUMNS = ("card1",)

# Define the separator used to join key components into one proxy key.
ENTITY_KEY_SEPARATOR = "|"

# Define the categorical M1 columns that receive one-hot encoding.
M1_CATEGORICAL_COLUMNS = ("ProductCD", "addr2", "P_emaildomain", "R_emaildomain")

# Define the numeric M1 columns that pass through unchanged.
M1_NUMERIC_COLUMNS = ("amount", "log_amount", "dist1", "dist2")

# Define the categorical M1 columns that receive other and missing columns.
M1_OTHER_MISSING_COLUMNS = ("addr2", "P_emaildomain", "R_emaildomain")

# Define the four output layer names from the frozen output contract.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Define the frozen manifest columns.
MANIFEST_COLUMNS = ("column", "layer", "formula", "cold-start rule", "dtype")

# Define the join-key columns carried by every output table.
JOIN_KEY_COLUMNS = ("TransactionID", "event_sequence")

# Define the core transaction columns the feature builder reads.
CORE_COLUMNS = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
)

# Define the vendor C columns exactly as the frozen spec lists them.
VENDOR_C_COLUMNS = tuple(f"C{index}" for index in range(1, 15))

# Define the vendor D columns exactly as the frozen spec lists them.
VENDOR_D_COLUMNS = tuple(f"D{index}" for index in range(1, 16))

# Define the vendor M columns exactly as the frozen spec lists them.
VENDOR_M_COLUMNS = tuple(f"M{index}" for index in range(1, 10))

# Define the vendor V columns exactly as the frozen spec lists them.
VENDOR_V_COLUMNS = tuple(f"V{index}" for index in range(1, 340))

# Concatenate the vendor groups in the frozen spec order.
VENDOR_COLUMNS = VENDOR_C_COLUMNS + VENDOR_D_COLUMNS + VENDOR_M_COLUMNS + VENDOR_V_COLUMNS

# Define the label column so feature construction can reject it.
LABEL_COLUMN = "isFraud"

# Define the raw identifiers and audit columns forbidden as model inputs.
FORBIDDEN_EXACT = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "TransactionID",
        "TransactionDT",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "DeviceInfo",
        "DeviceType",
        "id_30",
        "id_31",
        "id_33",
    }
)

# Define case-insensitive substrings that mark a feature name as target-like.
TARGET_LIKE_SUBSTRINGS = ("fraud", "target", "label", "is_", "ground_truth", "outcome")

# Define the M4 availability threshold from the frozen spec.
M4_MINIMUM_USABLE_SHARE = 0.20

# Define the univariate AUC flag thresholds from the frozen spec.
AUC_HIGH_FLAG = 0.90

# Define the low-end univariate AUC flag threshold from the frozen spec.
AUC_LOW_FLAG = 0.10

# Define the independent-recompute sample size from the Round I2 brief.
INDEPENDENT_SAMPLE_SIZE = 50000

# Define the independent-recompute seed from the Round I2 brief.
INDEPENDENT_SAMPLE_SEED = 0

# Define the default transaction input path.
DEFAULT_INPUT_PATH = "data/external/ieee_cis/train_transaction.csv"

# Define the default output root for every IEEE-CIS feature directory.
DEFAULT_OUTPUT_ROOT = "data/features/ieee_cis"

# Define the default chunk size for the builder read loop.
DEFAULT_CHUNK_ROWS = 50000
