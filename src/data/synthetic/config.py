# Purpose: Hold the shared settings that control synthetic data generation.
# Inputs: None; values are module constants.
# Outputs: Reusable paths and numeric/configuration constants.
# How to run: Imported by the synthetic generation, validation, and diagnostic modules.
# Used by: all modules under src/data/synthetic.

from pathlib import Path


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

# Repository root in filesystem coordinates; parents[3] walks up from src/data/synthetic.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Output directory for generated synthetic CSV files.
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

# Fixed seed for reproducible generation; value chosen by the authors, reason not recorded.
RANDOM_SEED = 42


# ---------------------------------------------------------
# ACCOUNT CONFIGURATION
# ---------------------------------------------------------

# Number of customer accounts; chosen by the authors, reason not recorded.
TOTAL_ACCOUNTS = 1_000

# Number of future ATO accounts; chosen by the authors, reason not recorded.
COMPROMISED_ACCOUNT_COUNT = 100

# Number of merchant recipient accounts; chosen by the authors, reason not recorded.
MERCHANT_COUNT = 100


# ---------------------------------------------------------
# NORMAL HISTORY CONFIGURATION
# ---------------------------------------------------------

# Length of normal history in hourly steps; 168 hours equals seven days, but why seven days was chosen is not recorded.
NORMAL_HISTORY_HOURS = 168

# First active-period step; starts immediately after normal history.
ACTIVE_PERIOD_START = NORMAL_HISTORY_HOURS + 1

# Last active-period step; sets a 24-step active period, but why 24 steps was chosen is not recorded.
ACTIVE_PERIOD_END = 192

# Earliest allowed ATO onset; starts with the active period.
ATO_START_MIN_STEP = ACTIVE_PERIOD_START

# Latest allowed ATO onset; leaves room for a six-step ATO sequence to finish by ACTIVE_PERIOD_END.
ATO_START_MAX_STEP = 187

# Minimum normal transactions per customer; chosen by the authors, reason not recorded.
MIN_NORMAL_TRANSACTIONS = 20

# Maximum normal transactions per customer; chosen by the authors, reason not recorded.
MAX_NORMAL_TRANSACTIONS = 40


# ---------------------------------------------------------
# TRANSACTION CONFIGURATION
# ---------------------------------------------------------

# PaySim transaction type names used by the synthetic data.
TRANSACTION_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
]

# Configured transaction-type weights summing to 1.0; chosen by the authors, not fitted to PaySim, and the reason for these values is not recorded.
TRANSACTION_TYPE_PROBABILITIES = [
    0.55,
    0.25,
    0.15,
    0.05,
]

# Measured from normal_account_histories.csv and conditioned on type.
MERCHANT_RECIPIENT_PROBABILITIES = {
    # Measured share of PAYMENT transactions sent to a merchant.
    "PAYMENT": 0.092651,
    # Measured share of TRANSFER transactions sent to a merchant.
    "TRANSFER": 0.092922,
    # Measured share of CASH_OUT transactions sent to a merchant.
    "CASH_OUT": 0.088672,
    # Measured share of DEBIT transactions sent to a merchant.
    "DEBIT": 0.095528,
}


# ---------------------------------------------------------
# TRANSACTION AMOUNT CONFIGURATION
# ---------------------------------------------------------

# Median normal amount in currency units; chosen by the authors, reason not recorded.
NORMAL_AMOUNT_MEDIAN = 5_000

# Lognormal sigma in log space; chosen by the authors, reason not recorded.
NORMAL_AMOUNT_SIGMA = 0.7

# Minimum normal amount in currency units; chosen by the authors, reason not recorded.
MIN_TRANSACTION_AMOUNT = 50

# Maximum normal amount in currency units; chosen by the authors, reason not recorded.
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

# Largest initial balance in currency units; pairs with MIN_INITIAL_BALANCE to preserve the existing 500,000 range.
MAX_INITIAL_BALANCE = 4_500_000

# Reserve ratio applied to each initial balance; value chosen by the authors, reason not recorded.
RESERVED_BALANCE_RATIO = 0.40


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

# Output path for the generated normal-history CSV.
NORMAL_HISTORY_FILE = (
    SYNTHETIC_DATA_DIR / "normal_account_histories.csv"
)
