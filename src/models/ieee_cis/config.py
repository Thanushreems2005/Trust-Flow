# Purpose: Hold the frozen IEEE-CIS Round I3a loader paths, split guards, and estimator grids.
# Inputs: None; every value is copied from docs/ieee-cis-validation-spec.md sections 3, 6, 10, and 15.
# Outputs: Config names, window cut points, forbidden feature names, artifact paths, and fixed grids.
# How to run: Imported by the IEEE-CIS guarded loaders, development helpers, and stage runner.
# Used by: Round I3a guard tests, validation-only model development, and the results documentation.

# Use the Cartesian product to build the frozen estimator grids deterministically.
from itertools import product

# Resolve repository paths from this file location.
from pathlib import Path

# Define the three and only three Round I3a configuration names.
CONFIG_NAMES = ("primary", "sensitivity_c", "secondary_vendor")

# Define the frozen window names in temporal order.
WINDOW_NAMES = ("train", "validation", "test")

# Define the train-window end timestamp from the frozen split.
TRAIN_END_TRANSACTION_DT = 11093712

# Define the validation-window end timestamp from the frozen split.
VALIDATION_END_TRANSACTION_DT = 13452421

# Define the protocol hour bucket divisor.
STEP_SECONDS = 3600

# Define the raw IEEE-CIS transaction input path relative to the repository root.
DEFAULT_INPUT_PATH = "data/external/ieee_cis/train_transaction.csv"

# Define the frozen feature-table root relative to the repository root.
DEFAULT_FEATURE_ROOT = "data/features/ieee_cis"

# Define the gitignored IEEE-CIS model artifact root relative to the repository root.
DEFAULT_ARTIFACT_ROOT = "models/ieee_cis"

# Define the primary feature-table directory name.
PRIMARY_DIRECTORY = "primary"

# Define the sensitivity-C feature-table directory name.
SENSITIVITY_DIRECTORY = "sensitivity_c"

# Define the vendor feature-table directory name.
VENDOR_DIRECTORY = "vendor"

# Define the four primary and sensitivity layer names in order.
LAYER_NAMES = ("m1_transaction", "m2_velocity", "m3_behaviour", "m4_graph")

# Define the cumulative layer ablation labels in their required order.
LAYER_ABLATION_NAMES = ("M1", "M1+M2", "M1+M2+M3", "M1+M2+M3+M4")

# Define the vendor-only layer name used by the vendor manifest.
VENDOR_LAYER_NAME = "vendor"

# Define the estimator names used by the frozen artifact files.
ESTIMATOR_NAMES = ("logistic", "xgboost", "isolation_forest")

# Define columns that must never enter any IEEE-CIS model matrix.
FORBIDDEN_FEATURE_NAMES = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "TransactionID",
        "TransactionDT",
        "event_sequence",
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
        "label",
        "window",
        "step",
    }
)

# Define case-insensitive substrings that mark a feature name as target-like.
TARGET_LIKE_SUBSTRINGS = ("fraud", "target", "label", "is_", "ground_truth", "outcome")

# Define the deterministic random seed used by every estimator and shuffle.
RANDOM_STATE = 0

# Define the ten label-shuffle seeds required by section 12 and Amendment 3.
LABEL_SHUFFLE_SEEDS = tuple(range(10))

# Define the frozen logistic C grid from section 10.
LOGISTIC_C_VALUES = (0.01, 0.1, 1.0, 10.0)

# Build one logistic candidate per C value.
LOGISTIC_CANDIDATES = tuple({"C": value} for value in LOGISTIC_C_VALUES)

# Define the frozen XGBoost grid dimensions from section 10.
XGBOOST_N_ESTIMATORS = (100, 300, 500)
XGBOOST_MAX_DEPTH = (3, 6)
XGBOOST_LEARNING_RATE = (0.05, 0.10)
XGBOOST_SUBSAMPLE = (0.8, 1.0)
XGBOOST_COLSAMPLE_BYTREE = (0.8, 1.0)
XGBOOST_MIN_CHILD_WEIGHT = (1, 5)

# Build the full frozen XGBoost Cartesian grid in a stable order.
XGBOOST_CANDIDATES = tuple(
    {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "min_child_weight": min_child_weight,
    }
    for n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight in product(
        XGBOOST_N_ESTIMATORS,
        XGBOOST_MAX_DEPTH,
        XGBOOST_LEARNING_RATE,
        XGBOOST_SUBSAMPLE,
        XGBOOST_COLSAMPLE_BYTREE,
        XGBOOST_MIN_CHILD_WEIGHT,
    )
)

# Define the frozen Isolation Forest grid dimensions from section 10.
ISOLATION_FOREST_N_ESTIMATORS = (200, 500)
ISOLATION_FOREST_MAX_SAMPLES = (0.5, 0.8)
ISOLATION_FOREST_CONTAMINATION = (0.01, 0.035, 0.05)

# Build the full frozen Isolation Forest Cartesian grid in a stable order.
ISOLATION_FOREST_CANDIDATES = tuple(
    {
        "n_estimators": n_estimators,
        "max_samples": max_samples,
        "contamination": contamination,
    }
    for n_estimators, max_samples, contamination in product(
        ISOLATION_FOREST_N_ESTIMATORS,
        ISOLATION_FOREST_MAX_SAMPLES,
        ISOLATION_FOREST_CONTAMINATION,
    )
)

# Keep the XGBoost scale_pos_weight fixed at one as required by section 10.
XGBOOST_SCALE_POS_WEIGHT = 1.0

# Keep the Isolation Forest max_features fixed at one as required by section 10.
ISOLATION_FOREST_MAX_FEATURES = 1.0

# Resolve the repository root as three levels above src/models/ieee_cis/config.py.
REPO_ROOT = Path(__file__).resolve().parents[3]

# Resolve the default raw input path.
INPUT_PATH = REPO_ROOT / DEFAULT_INPUT_PATH

# Resolve the default feature-table root.
FEATURE_ROOT = REPO_ROOT / DEFAULT_FEATURE_ROOT

# Resolve the default artifact root.
ARTIFACT_ROOT = REPO_ROOT / DEFAULT_ARTIFACT_ROOT

# Resolve the append-only development run log.
DEV_RUN_LOG_PATH = ARTIFACT_ROOT / "dev_runs.jsonl"

# Resolve the combined development results path.
DEV_RESULTS_PATH = ARTIFACT_ROOT / "dev_results.json"
