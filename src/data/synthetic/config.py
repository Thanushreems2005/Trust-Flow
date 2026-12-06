# Purpose: Hold the shared settings that control synthetic normal-history generation.
# Inputs: None; values are module constants.
# Outputs: Reusable paths and numeric/configuration constants.
# How to run: Imported by the synthetic generation and validation modules.
# Used by: step01_generate_normal_histories.py and validate_normal_histories.py.

from pathlib import Path


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

# Repository root in filesystem coordinates; parents[3] walks up from src/data/synthetic.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Output directory for generated synthetic CSV files.
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

# Fixed seed so generated histories are reproducible; 42 is the project's chosen convention.
RANDOM_SEED = 42


# ---------------------------------------------------------
# ACCOUNT CONFIGURATION
# ---------------------------------------------------------

# Number of customer accounts; 1,000 keeps generation quick while still giving enough scale.
TOTAL_ACCOUNTS = 1_000

# Number of future ATO accounts; 100 is ten percent of the customer population.
COMPROMISED_ACCOUNT_COUNT = 100

# Number of merchant recipients; 100 keeps merchant destinations separate from customers.
MERCHANT_COUNT = 100


# ---------------------------------------------------------
# NORMAL HISTORY CONFIGURATION
# ---------------------------------------------------------

# Length of normal history in hourly steps; 168 hours equals seven days.
NORMAL_HISTORY_HOURS = 168

# First active-period step; starts immediately after normal history.
ACTIVE_PERIOD_START = NORMAL_HISTORY_HOURS + 1

# Last active-period step; 192 gives a 24-step active window after normal history.
ACTIVE_PERIOD_END = 192

# Earliest allowed ATO onset; starts with the active period.
ATO_START_MIN_STEP = ACTIVE_PERIOD_START

# Latest allowed ATO onset; leaves at least five hourly steps before ACTIVE_PERIOD_END.
ATO_START_MAX_STEP = 187

# Minimum normal transactions per customer; 20 gives enough history without crowding 168 hours.
MIN_NORMAL_TRANSACTIONS = 20

# Maximum normal transactions per customer; 40 caps history density and spending.
MAX_NORMAL_TRANSACTIONS = 40


# ---------------------------------------------------------
# TRANSACTION CONFIGURATION
# ---------------------------------------------------------

# PaySim transaction types; these names match the raw dataset schema.
TRANSACTION_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
]

# Configured type mix summing to 1.0; approximates a normal transaction profile.
TRANSACTION_TYPE_PROBABILITIES = [
    0.55,
    0.25,
    0.15,
    0.05,
]

# Measured from normal_account_histories.csv and conditioned on type.
MERCHANT_RECIPIENT_PROBABILITIES = {
    # Share of PAYMENT transactions sent to a merchant; measured from the normal history.
    "PAYMENT": 0.092651,
    # Share of TRANSFER transactions sent to a merchant; measured from the normal history.
    "TRANSFER": 0.092922,
    # Share of CASH_OUT transactions sent to a merchant; measured from the normal history.
    "CASH_OUT": 0.088672,
    # Share of DEBIT transactions sent to a merchant; measured from the normal history.
    "DEBIT": 0.095528,
}


# ---------------------------------------------------------
# TRANSACTION AMOUNT CONFIGURATION
# ---------------------------------------------------------

# Median normal amount in currency units; 5,000 centers the lognormal distribution.
NORMAL_AMOUNT_MEDIAN = 5_000

# Lognormal sigma in log-space; 0.7 gives moderate spread without extreme outliers.
NORMAL_AMOUNT_SIGMA = 0.7

# Smallest normal amount in currency units; 50 avoids trivial transactions.
MIN_TRANSACTION_AMOUNT = 50

# Largest normal amount in currency units; 50,000 keeps background spending bounded.
MAX_TRANSACTION_AMOUNT = 50_000


# ---------------------------------------------------------
# ACCOUNT BALANCE CONFIGURATION
# ---------------------------------------------------------

# Preserve the existing 500,000 balance range while setting a minimum
# post-history reserve for the worst supported active-period outflow:
# 18 pre-onset background transactions at 50,000 plus five ATO transactions
# at 125,000 equals 1,525,000. The additional 50,000 is one maximum-size
# background transaction of headroom. With a 40% reserve, 4,000,000 initial
# balance leaves 1,600,000 after the maximum normal-history spending budget.
MIN_INITIAL_BALANCE = 4_000_000

# Largest initial balance in currency units; 4,500,000 keeps the same 500,000 range.
MAX_INITIAL_BALANCE = 4_500_000

# Preserve 40% of the initial balance during normal history.
RESERVED_BALANCE_RATIO = 0.40


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

# Output path for the generated normal-history CSV.
NORMAL_HISTORY_FILE = (
    SYNTHETIC_DATA_DIR / "normal_account_histories.csv"
)
