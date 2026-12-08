# Purpose: Hold synthetic ATO paths, counts, probabilities, and time-window settings.
# Inputs: None; values are module constants.
# Outputs: Reusable paths and numeric/configuration constants.
# How to run: Imported by the synthetic ATO generator, validator, and tests.
# Used by: all modules under src/data/synthetic_ato.

# Import Path so paths work from any working directory.
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

# Resolve the repository root from this file under src/data/synthetic_ato.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Keep generated files under data/synthetic_ato.
SYNTHETIC_ATO_DATA_DIR = PROJECT_ROOT / "data" / "synthetic_ato"

# Store customer ground-truth profiles beside the normal history.
CUSTOMER_PROFILES_FILE = SYNTHETIC_ATO_DATA_DIR / "customer_profiles.csv"

# Store the normal-history CSV beside the profiles.
NORMAL_HISTORY_FILE = SYNTHETIC_ATO_DATA_DIR / "normal_account_histories.csv"

# Store the combined history, background, ATO, and lookalike dataset.
SYNTHETIC_ATO_FILE = SYNTHETIC_ATO_DATA_DIR / "synthetic_ato_transactions.csv"

# Store the human-readable combined dataset summary.
SYNTHETIC_ATO_SUMMARY_FILE = SYNTHETIC_ATO_DATA_DIR / "synthetic_ato_summary.txt"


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

# Number of customer senders in synthetic_ato; chosen by the authors.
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

# Latest validation onset; derived as validation end minus the maximum duration.
ATO_START_MAX_VALIDATION = VALIDATION_END - MAX_ATO_DURATION_STEPS

# Latest test onset; derived as test end minus the maximum duration.
ATO_START_MAX_TEST = TEST_END - MAX_ATO_DURATION_STEPS

# Share of each sorted cohort assigned to validation; chosen by the authors.
VALIDATION_COHORT_SHARE = 0.40

# Use the same fixed temporal split for lookalike cohorts; chosen by the authors.
LOOKALIKE_VALIDATION_SHARE = VALIDATION_COHORT_SHARE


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
# ATO SCENARIOS
# ---------------------------------------------------------

# Number of compromised senders in the velocity cohort; chosen by the authors.
ATO_VELOCITY_ACCOUNTS = 35

# Number of compromised senders in the amount-deviation cohort; chosen by the authors.
ATO_AMOUNT_ACCOUNTS = 30

# Number of compromised senders in the unfamiliar-recipient cohort; chosen by the authors.
ATO_UNFAMILIAR_ACCOUNTS = 35

# Number of compromised senders in the type-deviation cohort; chosen by the authors.
ATO_TYPE_ACCOUNTS = 25

# Number of compromised senders in the off-hours cohort; chosen by the authors.
ATO_OFF_HOURS_ACCOUNTS = 25

# Number of compromised senders in the low-and-slow cohort; chosen by the authors.
ATO_LOW_SLOW_ACCOUNTS = 20

# Number of compromised senders in the mixed-signal cohort; chosen by the authors.
ATO_MIXED_ACCOUNTS = 30

# Scenario ordering and cohort sizes; derived from the per-scenario account counts.
ATO_SCENARIO_COUNTS = {
    "ato_velocity_burst": ATO_VELOCITY_ACCOUNTS,
    "ato_amount_deviation": ATO_AMOUNT_ACCOUNTS,
    "ato_unfamiliar_recipient": ATO_UNFAMILIAR_ACCOUNTS,
    "ato_transaction_type_deviation": ATO_TYPE_ACCOUNTS,
    "ato_off_hours": ATO_OFF_HOURS_ACCOUNTS,
    "ato_low_and_slow": ATO_LOW_SLOW_ACCOUNTS,
    "ato_mixed": ATO_MIXED_ACCOUNTS,
}

# Minimum velocity-scenario transactions; set to overlap the normal per-step maximum.
VELOCITY_TX_MIN = 4

# Maximum velocity-scenario transactions; chosen by the authors.
VELOCITY_TX_MAX = 16

# Minimum velocity-scenario duration; chosen by the authors.
VELOCITY_DURATION_MIN = 1

# Maximum velocity-scenario duration; chosen by the authors.
VELOCITY_DURATION_MAX = 3

# Minimum amount-deviation transactions; chosen by the authors.
AMOUNT_TX_MIN = 3

# Maximum amount-deviation transactions; chosen by the authors.
AMOUNT_TX_MAX = 10

# Median of the lognormal amount-ratio draw; reduce amount-feature separability so ATO amounts overlap the normal upper tail, as the spec requires.
AMOUNT_RATIO_LOG_MEDIAN = 2.2

# Sigma of the lognormal amount-ratio draw; chosen by the authors.
AMOUNT_RATIO_LOG_SIGMA = 0.45

# Minimum amount ratio; set to overlap the normal upper tail.
AMOUNT_RATIO_MIN = 1.8

# Maximum amount ratio; chosen by the authors.
AMOUNT_RATIO_MAX = 12.0

# Minimum unfamiliar-recipient transactions; chosen by the authors.
UNFAMILIAR_TX_MIN = 4

# Maximum unfamiliar-recipient transactions; chosen by the authors.
UNFAMILIAR_TX_MAX = 12

# Share of unfamiliar payments sent to the mule pool; chosen by the authors.
UNFAMILIAR_MULE_SHARE = 0.75

# Minimum unfamiliar-recipient duration; chosen by the authors.
UNFAMILIAR_DURATION_MIN = 1

# Maximum unfamiliar-recipient duration; chosen by the authors.
UNFAMILIAR_DURATION_MAX = 5

# Minimum unfamiliar payment amount ratio; chosen by the authors.
UNFAMILIAR_AMOUNT_RATIO_MIN = 0.8

# Maximum unfamiliar payment amount ratio; chosen by the authors.
UNFAMILIAR_AMOUNT_RATIO_MAX = 2.0

# Minimum type-deviation transactions; chosen by the authors.
TYPE_TX_MIN = 3

# Maximum type-deviation transactions; chosen by the authors.
TYPE_TX_MAX = 8

# Share of type-deviation rows that use a non-primary type; chosen by the authors.
TYPE_NON_PRIMARY_SHARE = 0.80

# Minimum type-deviation amount ratio; chosen by the authors.
TYPE_AMOUNT_RATIO_MIN = 0.8

# Maximum type-deviation amount ratio; chosen by the authors.
TYPE_AMOUNT_RATIO_MAX = 2.0

# Minimum off-hours transactions; chosen by the authors.
OFF_HOURS_TX_MIN = 3

# Maximum off-hours transactions; chosen by the authors.
OFF_HOURS_TX_MAX = 8

# Share of off-hours rows outside the home window; chosen by the authors.
OFF_HOURS_OUTSIDE_SHARE = 0.80

# Minimum off-hours amount ratio; chosen by the authors.
OFF_HOURS_AMOUNT_RATIO_MIN = 0.8

# Maximum off-hours amount ratio; chosen by the authors.
OFF_HOURS_AMOUNT_RATIO_MAX = 2.0

# Number of hours searched when placing off-hours rows; chosen by the authors.
OFF_HOURS_SEARCH_SPAN = 24

# Minimum low-and-slow transactions; chosen by the authors.
LOW_SLOW_TX_MIN = 4

# Maximum low-and-slow transactions; chosen by the authors.
LOW_SLOW_TX_MAX = 10

# Minimum low-and-slow duration; chosen by the authors.
LOW_SLOW_DURATION_MIN = 10

# Maximum low-and-slow duration; chosen by the authors.
LOW_SLOW_DURATION_MAX = 30

# Minimum low-and-slow amount ratio; chosen by the authors.
LOW_SLOW_AMOUNT_RATIO_MIN = 0.6

# Maximum low-and-slow amount ratio; chosen by the authors.
LOW_SLOW_AMOUNT_RATIO_MAX = 1.8

# Share of low-and-slow rows sent to favourites; chosen by the authors.
LOW_SLOW_FAVOURITE_SHARE = 0.60

# Minimum mixed-scenario transactions; chosen by the authors.
MIXED_TX_MIN = 6

# Maximum mixed-scenario transactions; chosen by the authors.
MIXED_TX_MAX = 14

# Minimum mixed-scenario duration; chosen by the authors.
MIXED_DURATION_MIN = 1

# Maximum mixed-scenario duration; chosen by the authors.
MIXED_DURATION_MAX = 5

# Mixed signal pairs in the fixed audit order; derived from the six signal types.
MIXED_SIGNAL_PAIRS = (
    ("velocity", "amount"),
    ("velocity", "unfamiliar"),
    ("amount", "unfamiliar"),
    ("unfamiliar", "off_hours"),
    ("unfamiliar", "type"),
    ("type", "off_hours"),
)

# Number of mixed signal pairs; derived from the tuple above.
MIXED_SIGNAL_PAIR_COUNT = len(MIXED_SIGNAL_PAIRS)

# Labels for the seven malicious scenarios; derived from the scenario-count map.
ATO_SCENARIO_LABELS = tuple(ATO_SCENARIO_COUNTS)


# ---------------------------------------------------------
# LOOKALIKE SCENARIOS
# ---------------------------------------------------------

# Number of lookalike accounts in the velocity scenario; chosen by the authors.
LEGIT_VELOCITY_ACCOUNTS = 120

# Number of lookalike accounts in the large-amount scenario; chosen by the authors.
LEGIT_LARGE_ACCOUNTS = 120

# Number of lookalike accounts in the new-recipient scenario; chosen by the authors.
LEGIT_NEW_ACCOUNTS = 120

# Number of lookalike accounts in the type-variation scenario; chosen by the authors.
LEGIT_TYPE_ACCOUNTS = 80

# Number of lookalike accounts in the off-hours scenario; chosen by the authors.
LEGIT_OFF_HOURS_ACCOUNTS = 60

# Lookalike scenario ordering and cohort sizes; derived from the counts above.
LOOKALIKE_SCENARIO_COUNTS = {
    "legitimate_velocity": LEGIT_VELOCITY_ACCOUNTS,
    "legitimate_large_amount": LEGIT_LARGE_ACCOUNTS,
    "legitimate_new_recipients": LEGIT_NEW_ACCOUNTS,
    "legitimate_type_variation": LEGIT_TYPE_ACCOUNTS,
    "legitimate_off_hours": LEGIT_OFF_HOURS_ACCOUNTS,
}

# Labels for the five lookalike scenarios; derived from the lookalike-count map.
LOOKALIKE_SCENARIO_LABELS = tuple(LOOKALIKE_SCENARIO_COUNTS)

# Minimum lookalike velocity transactions; chosen by the authors.
LEGIT_VELOCITY_TX_MIN = 4

# Maximum lookalike velocity transactions; chosen by the authors.
LEGIT_VELOCITY_TX_MAX = 8

# Minimum lookalike velocity duration; chosen by the authors.
LEGIT_VELOCITY_DURATION_MIN = 1

# Maximum lookalike velocity duration; chosen by the authors.
LEGIT_VELOCITY_DURATION_MAX = 2

# Median of the large-amount lognormal ratio; chosen by the authors.
LEGIT_LARGE_RATIO_LOG_MEDIAN = 4.0

# Sigma of the large-amount lognormal ratio; chosen by the authors.
LEGIT_LARGE_RATIO_LOG_SIGMA = 0.5

# Minimum large-amount ratio; set to overlap normal and ATO amount tails.
LEGIT_LARGE_RATIO_MIN = 2.0

# Maximum large-amount ratio; chosen by the authors.
LEGIT_LARGE_RATIO_MAX = 10.0

# Minimum new-recipient lookalike transactions; chosen by the authors.
LEGIT_NEW_TX_MIN = 3

# Maximum new-recipient lookalike transactions; chosen by the authors.
LEGIT_NEW_TX_MAX = 6

# Share of new-recipient lookalike rows sent to mules; chosen by the authors.
LEGIT_NEW_MULE_SHARE = 0.10

# Minimum type-variation lookalike transactions; chosen by the authors.
LEGIT_TYPE_TX_MIN = 2

# Maximum type-variation lookalike transactions; chosen by the authors.
LEGIT_TYPE_TX_MAX = 4

# Minimum off-hours lookalike transactions; chosen by the authors.
LEGIT_OFF_HOURS_TX_MIN = 3

# Maximum off-hours lookalike transactions; chosen by the authors.
LEGIT_OFF_HOURS_TX_MAX = 5


# ---------------------------------------------------------
# BACKGROUND AND LABELS
# ---------------------------------------------------------

# Label used for ordinary post-history background rows.
BACKGROUND_SCENARIO = "background_activity"

# Label used for normal-history rows.
NORMAL_SCENARIO = "normal_history"

# Signal label used for ordinary background rows.
BACKGROUND_SIGNAL = "background"

# Signal label used for legitimate lookalike rows.
LOOKALIKE_SIGNAL = "lookalike"

# Signal label used for normal-history rows.
NORMAL_SIGNAL = "normal"

# Signal label used for the low-and-slow scenario.
LOW_SLOW_SIGNAL = "low_slow"


# ---------------------------------------------------------
# ACCEPTANCE THRESHOLDS
# ---------------------------------------------------------

# Minimum distinct ATO amount ratios for A5; set by the brief.
A5_MIN_DISTINCT_RATIOS = 20

# Minimum ATO amount-ratio coefficient of variation for A5; set by the brief.
A5_MIN_CV = 0.15

# Minimum ATO amount-ratio interquartile range for A5; set by the brief.
A5_MIN_IQR = 0.5

# Minimum total lookalike rows for A6; set by the brief.
A6_MIN_TOTAL_LOOKALIKE = 800

# Minimum lookalike rows per scenario for A6; set by the brief.
A6_MIN_PER_SCENARIO = 100

# Minimum distinct compromised senders into the mule pool for A7; set by the brief.
A7_MIN_COMPROMISED_MULE_SENDERS = 40

# Minimum share of mule-pool rows from non-ATO senders for A7; set by the brief.
A7_MIN_NON_ATO_MULE_SHARE = 0.05

# Minimum positive ATO rows per scenario per window for A10; set by the brief.
A10_MIN_ROWS_PER_SCENARIO_WINDOW = 20

# Minimum distinct mixed signal pairs for A11; set by the brief.
A11_MIN_SIGNAL_PAIRS = 3

# Allowed outside-home-window share gap for A14; set by the Round V2-3d brief.
A14_OUTSIDE_SHARE_TOLERANCE = 0.03

# Allowed sender-step burst share gap for A14; set by the Round V2-3d brief.
A14_SENDER_STEP_SHARE_TOLERANCE = 0.03

# Allowed relative activity-rate gap for A14; set by the Round V2-3d brief.
A14_ACTIVITY_RATE_TOLERANCE = 0.20

# Minimum post-warm-up normal novelty for A1; set by the brief's 10-25% band.
A1_POST_WARMUP_LOW = 0.10

# Maximum post-warm-up normal novelty for A1; set by the brief's 10-25% band.
A1_POST_WARMUP_HIGH = 0.25

# Minimum maximum normal transactions per sender-step for A2; set by the brief.
A2_MIN_MAX_PER_SENDER_STEP = 2

# Minimum sender-steps with at least two normal transactions for A2; set by the brief.
A2_MIN_SENDER_STEPS = 100

# Minimum p90/p10 ratio of realised per-customer median amounts for A3; set by the brief.
A3_MIN_MEDIAN_RATIO = 3.0

# Minimum merchant recipient in-degree Gini for A4; set by the brief.
A4_MIN_MERCHANT_GINI = 0.50

# Informational original test ROC-AUC ceiling for every A8 scenario-feature pair; retained for the A8 table.
A8_ROC_AUC_MAX = 0.90

# Amended test ROC-AUC ceiling for every A8 scenario-feature pair; set by the Round V2-3c amendment.
A8_ROC_AUC_AMENDED_MAX = 0.95

# Amended test PR-AUC ceiling for every A8 scenario-feature pair; set by the Round V2-3c amendment.
A8_PR_AUC_MAX = 0.50

# Informational original minimum best test ROC-AUC for every A8 scenario; retained for reporting.
A8_ROC_AUC_MIN_SIGNAL = 0.60

# Amended minimum best single-feature test ROC-AUC for every A8 scenario; set by the Round V2-3e amendment.
A8B_MIN_BEST_SINGLE_ROC_AUC = 0.55

# Amended minimum logistic test ROC-AUC for every A8 scenario; set by the Round V2-3e amendment.
A8B_MIN_LOGISTIC_ROC_AUC = 0.65

# Bootstrap resample count for the informational A8b standard error; set by the Round V2-3e brief.
A8B_BOOTSTRAP_RESAMPLES = 200

# Bootstrap seed for the informational A8b standard error; set by the Round V2-3e brief.
A8B_BOOTSTRAP_SEED = 2026

# L2 penalty for the A8 logistic fit; chosen by the authors, reason not recorded.
LOGISTIC_L2_PENALTY = 1.0

# Learning rate for the A8 logistic fit; chosen by the authors, reason not recorded.
LOGISTIC_LEARNING_RATE = 0.1

# Iteration count for the A8 logistic fit; chosen by the authors, reason not recorded.
LOGISTIC_ITERATIONS = 1_000

# Prior-share threshold used by the observable rare-type and off-hours flags.
RARE_PRIOR_SHARE_THRESHOLD = 0.10

# Total runtime limit for the A13 seed-stability run; set by the Round V2-3c brief.
A13_RUNTIME_LIMIT_SECONDS = 1800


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

# Append the synthetic ATO audit columns after the v1 schema.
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
