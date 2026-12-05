
from pathlib import Path


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

RANDOM_SEED = 42


# ---------------------------------------------------------
# ACCOUNT CONFIGURATION
# ---------------------------------------------------------

TOTAL_ACCOUNTS = 1_000

COMPROMISED_ACCOUNT_COUNT = 100

MERCHANT_COUNT = 100


# ---------------------------------------------------------
# NORMAL HISTORY CONFIGURATION
# ---------------------------------------------------------

NORMAL_HISTORY_HOURS = 168

ACTIVE_PERIOD_START = NORMAL_HISTORY_HOURS + 1

ACTIVE_PERIOD_END = 192

ATO_START_MIN_STEP = ACTIVE_PERIOD_START

ATO_START_MAX_STEP = 187

MIN_NORMAL_TRANSACTIONS = 20

MAX_NORMAL_TRANSACTIONS = 40


# ---------------------------------------------------------
# TRANSACTION CONFIGURATION
# ---------------------------------------------------------

TRANSACTION_TYPES = [
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
]

TRANSACTION_TYPE_PROBABILITIES = [
    0.55,
    0.25,
    0.15,
    0.05,
]

# Measured from normal_account_histories.csv and conditioned on type.
MERCHANT_RECIPIENT_PROBABILITIES = {
    "PAYMENT": 0.092651,
    "TRANSFER": 0.092922,
    "CASH_OUT": 0.088672,
    "DEBIT": 0.095528,
}


# ---------------------------------------------------------
# TRANSACTION AMOUNT CONFIGURATION
# ---------------------------------------------------------

NORMAL_AMOUNT_MEDIAN = 5_000

NORMAL_AMOUNT_SIGMA = 0.7

MIN_TRANSACTION_AMOUNT = 50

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

MAX_INITIAL_BALANCE = 4_500_000

# Preserve 40% of the initial balance during normal history.
RESERVED_BALANCE_RATIO = 0.40


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

NORMAL_HISTORY_FILE = (
    SYNTHETIC_DATA_DIR / "normal_account_histories.csv"
)
