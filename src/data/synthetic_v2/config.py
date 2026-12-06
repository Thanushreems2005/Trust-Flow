# Purpose: Hold synthetic v2 paths, counts, probabilities, and time-window settings.
# Inputs: None; values are module constants.
# Outputs: Reusable paths and numeric/configuration constants.
# How to run: Imported by the v2 generator, validator, and tests.
# Used by: all modules under src/data/synthetic_v2.

# Import Path so paths work from any working directory.
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

# Resolve the repository root from this file under src/data/synthetic_v2.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Keep all v2 generated files separate from the v1 baseline.
SYNTHETIC_V2_DATA_DIR = PROJECT_ROOT / "data" / "synthetic_v2"

# Store customer ground-truth profiles beside the normal history.
CUSTOMER_PROFILES_FILE = SYNTHETIC_V2_DATA_DIR / "customer_profiles.csv"

# Store the normal-history CSV beside the profiles.
NORMAL_HISTORY_FILE = SYNTHETIC_V2_DATA_DIR / "normal_account_histories.csv"


# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

# Use one default seed for the normal-history generator; chosen by the authors.
DEFAULT_SEED = 2026

# Run acceptance checks for these seeds as required by A13.
ACCEPTANCE_SEEDS = (2026, 2027, 2028)

# Measure post-warm-up novelty only above this step; chosen by the authors.
WARM_UP_STEPS = 240


# ---------------------------------------------------------
# ACCOUNT COUNTS
# ---------------------------------------------------------

# Number of customer senders in v2; chosen by the authors.
TOTAL_CUSTOMERS = 2_000

# Number of merchant recipients; chosen by the authors.
MERCHANT_COUNT = 250

# Number of dedicated mule receiving accounts; chosen by the authors.
MULE_COUNT = 25

# Number of future compromised senders; chosen by the authors.
COMPROMISED_ACCOUNT_COUNT = 200

# Number of non-compromised accounts used for hard negatives; chosen by the authors.
LOOKALIKE_ACCOUNT_COUNT = 500


# ---------------------------------------------------------
# TIME WINDOWS
# ---------------------------------------------------------

# Normal history ends here; longer than v1's 168 as required by the brief.
HISTORY_STEPS = 720

# Validation window starts after history; derived from HISTORY_STEPS.
VALIDATION_START = HISTORY_STEPS + 1

# Validation window length; chosen by the authors.
VALIDATION_STEPS = 336

# Validation window ends here; derived from start and length.
VALIDATION_END = VALIDATION_START + VALIDATION_STEPS - 1

# Test window starts after validation; derived from VALIDATION_END.
TEST_START = VALIDATION_END + 1

# Test window length; chosen by the authors.
TEST_STEPS = 504

# Test window ends here; derived from start and length.
TEST_END = TEST_START + TEST_STEPS - 1

# Total dataset length; derived from the three windows.
TOTAL_STEPS = HISTORY_STEPS + VALIDATION_STEPS + TEST_STEPS

# ATO cannot start before full history exists; derived from HISTORY_STEPS.
ATO_START_MIN_STEP = HISTORY_STEPS + 1

# Longest ATO sequence; set by the low-and-slow scenario.
MAX_ATO_DURATION_STEPS = 30


# ---------------------------------------------------------
# TRANSACTION TYPES
# ---------------------------------------------------------

# Keep the v1 PaySim transaction type names so later features work on both.
TRANSACTION_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
]

# Global fallback type weights; reuses the v1 configured mix.
GLOBAL_TYPE_PROBABILITIES = [0.55, 0.25, 0.15, 0.05]

# Primary-type assignment weights; chosen by the authors.
PRIMARY_TYPE_PROBABILITIES = [0.50, 0.30, 0.15, 0.05]

# Share of transactions that use the customer's primary type; chosen by the authors.
PRIMARY_TYPE_SHARE = 0.70


# ---------------------------------------------------------
# NORMAL RECIPIENTS
# ---------------------------------------------------------

# Minimum favourite recipients per customer; chosen by the authors.
FAVOURITE_COUNT_MIN = 5

# Maximum favourite recipients per customer; chosen by the authors.
FAVOURITE_COUNT_MAX = 12

# Share of favourites that are merchants; chosen by the authors.
FAVOURITE_MERCHANT_SHARE = 0.40

# Minimum per-customer new-recipient probability; set inside the brief's 10-25% band.
NEW_RECIPIENT_PROB_MIN = 0.12

# Maximum per-customer new-recipient probability; set inside the brief's 10-25% band.
NEW_RECIPIENT_PROB_MAX = 0.20

# Probability that a newly used recipient is added to the favourite list; chosen by the authors.
NEW_RECIPIENT_ADDED_FAVOURITE_PROB = 0.30

# Share of new-recipient choices sent to mules; chosen by the authors.
NORMAL_MULE_TRAFFIC_SHARE = 0.02

# Merchant popularity Zipf exponent; chosen by the authors.
MERCHANT_ZIPF_EXPONENT = 1.1

# Customer-recipient popularity Zipf exponent; chosen by the authors.
CUSTOMER_ZIPF_EXPONENT = 0.8


# ---------------------------------------------------------
# NORMAL AMOUNTS
# ---------------------------------------------------------

# Base amount median; chosen by the authors.
BASE_AMOUNT_MEDIAN = 5_000

# Log-space spread for per-customer medians; chosen by the authors.
CUSTOMER_MEDIAN_LOG_SIGMA = 0.60

# Minimum per-customer median; chosen by the authors.
CUSTOMER_MEDIAN_MIN = 500

# Maximum per-customer median; chosen by the authors.
CUSTOMER_MEDIAN_MAX = 12_000

# Minimum per-customer amount sigma; chosen by the authors.
CUSTOMER_AMOUNT_SIGMA_MIN = 0.45

# Maximum per-customer amount sigma; chosen by the authors.
CUSTOMER_AMOUNT_SIGMA_MAX = 0.90

# Minimum transaction amount; chosen by the authors.
MIN_TRANSACTION_AMOUNT = 50

# Maximum transaction amount; chosen by the authors.
MAX_TRANSACTION_AMOUNT = 50_000


# ---------------------------------------------------------
# NORMAL HOURS AND ACTIVITY
# ---------------------------------------------------------

# Earliest home-window start hour; chosen by the authors.
HOME_WINDOW_START_MIN = 0

# Latest home-window start hour; chosen by the authors.
HOME_WINDOW_START_MAX = 23

# Minimum home-window length in hours; chosen by the authors.
HOME_WINDOW_LENGTH_MIN = 6

# Maximum home-window length in hours; chosen by the authors.
HOME_WINDOW_LENGTH_MAX = 12

# Minimum in-window per-step activity probability; chosen by the authors.
ACTIVE_PROB_IN_MIN = 0.30

# Maximum in-window per-step activity probability; chosen by the authors.
ACTIVE_PROB_IN_MAX = 0.60

# Minimum out-of-window per-step activity probability; chosen by the authors.
ACTIVE_PROB_OUT_MIN = 0.01

# Maximum out-of-window per-step activity probability; chosen by the authors.
ACTIVE_PROB_OUT_MAX = 0.04

# Extra same-step transactions Poisson lambda; chosen by the authors.
BATCH_EXTRA_POISSON_LAMBDA = 0.20

# Cap normal transactions per sender per step; set above 1 to defeat v1's trivial velocity rule.
MAX_NORMAL_TX_PER_STEP = 4

# Minimum normal-history transactions per customer; chosen by the authors.
MIN_NORMAL_TX_PER_CUSTOMER = 60


# ---------------------------------------------------------
# BALANCES
# ---------------------------------------------------------

# Minimum initial customer balance; chosen by the authors.
MIN_INITIAL_BALANCE = 8_000_000

# Maximum initial customer balance; chosen by the authors.
MAX_INITIAL_BALANCE = 9_000_000

# Reserve ratio; reuses the v1 reserve rule.
RESERVED_BALANCE_RATIO = 0.40

# Balance comparison tolerance; reuses the v1 tolerance.
BALANCE_TOLERANCE = 0.02

# Currency rounding precision; chosen by the authors.
CENT_PRECISION = 2


# ---------------------------------------------------------
# OUTPUT SCHEMA
# ---------------------------------------------------------

# Keep the 16 v1 columns in their original order so later features work on both datasets.
V1_COLUMNS = [
    "step",
    "event_sequence",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
    "isATO",
    "ato_scenario",
    "dataset_source",
    "account_compromised",
]

# Append the v2 audit columns after the v1 schema.
AUDIT_COLUMNS = [
    "window",
    "recipient_kind",
    "ato_signals",
]

# Export the v1 columns first and the audit columns last.
OUTPUT_COLUMNS = V1_COLUMNS + AUDIT_COLUMNS

# Customer profile columns used by step02 and by audit checks.
PROFILE_COLUMNS = [
    "customer_id",
    "primary_type",
    "amount_median",
    "amount_sigma",
    "home_window_start",
    "home_window_length",
    "active_prob_in",
    "active_prob_out",
    "new_recipient_prob",
    "favourite_recipients",
]
