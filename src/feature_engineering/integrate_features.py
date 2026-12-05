
"""Integrate sender and recipient features for TrustFlow."""

from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

OUTPUT_FILE = FEATURE_DIR / "integrated_ato_features.csv"


# --------------------------------------------------
# 2. Define input files
# --------------------------------------------------

INPUT_FILES = {
    "sender_historical": "sender_historical_features.csv",
    "sender_velocity": "sender_velocity_features.csv",
    "recipient_historical": "recipient_historical_features.csv",
    "recipient_velocity": "recipient_velocity_features.csv",
    "sender_transaction_type": "sender_transaction_type_features.csv",
}


# Original transaction columns shared by all datasets.
BASE_COLUMNS = [
    "step",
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


# Expected engineered feature columns.
EXPECTED_FEATURES = {
    "sender_historical": [
        "sender_previous_count",
        "sender_previous_total_amount",
        "sender_previous_average_amount",
        "sender_previous_median_amount",
        "sender_previous_max_amount",
        "sender_amount_to_average_ratio",
        "sender_amount_to_median_ratio",
        "sender_amount_exceeds_max",
    ],

    "sender_velocity": [
        "sender_previous_count_1h",
        "sender_previous_count_6h",
        "sender_previous_count_24h",
        "sender_previous_amount_1h",
        "sender_previous_amount_6h",
        "sender_previous_amount_24h",
    ],

    "recipient_historical": [
        "recipient_previous_count",
        "recipient_previous_total_amount",
        "recipient_previous_average_amount",
        "recipient_previous_unique_senders",
    ],

    "recipient_velocity": [
        "recipient_previous_count_1h",
        "recipient_previous_count_6h",
        "recipient_previous_count_24h",
        "recipient_previous_amount_1h",
        "recipient_previous_amount_6h",
        "recipient_previous_amount_24h",
    ],

    "sender_transaction_type": [
        "sender_previous_payment_count",
        "sender_previous_transfer_count",
        "sender_previous_cash_out_count",
        "sender_previous_debit_count",
        "sender_transaction_type_unseen",
        "sender_transaction_type_frequency",
    ],
}

FEATURE_COLUMN_NAMES = {
    column
    for columns in EXPECTED_FEATURES.values()
    for column in columns
}


def _original_transaction_columns(
    dataset: pd.DataFrame,
) -> list[str]:
    """Return original columns, including optional sequence and extra metadata."""

    missing_columns = set(BASE_COLUMNS) - set(dataset.columns)
    if missing_columns:
        raise ValueError(
            "Missing required original transaction columns: "
            f"{sorted(missing_columns)}"
        )

    columns = list(BASE_COLUMNS)
    if "event_sequence" in dataset.columns:
        columns.append("event_sequence")

    extra_columns = sorted(
        set(dataset.columns)
        - set(columns)
        - FEATURE_COLUMN_NAMES
    )
    columns.extend(extra_columns)
    return columns


def _validate_event_sequence(dataset: pd.DataFrame) -> None:
    """Validate optional event sequence metadata before using it as identity."""

    if "event_sequence" not in dataset.columns:
        return

    sequence = dataset["event_sequence"]
    if (
        pd.api.types.is_bool_dtype(sequence.dtype)
        or not pd.api.types.is_numeric_dtype(sequence.dtype)
    ):
        raise TypeError("'event_sequence' must be numeric.")

    if sequence.isnull().any():
        raise ValueError("'event_sequence' cannot contain missing values.")

    if sequence.duplicated().any():
        raise ValueError("'event_sequence' values must be unique.")

    for value in sequence:
        numeric_value = float(value)
        if (
            not pd.notna(numeric_value)
            or numeric_value <= 0
            or not numeric_value.is_integer()
        ):
            raise ValueError(
                "'event_sequence' must contain positive whole numbers."
            )


# --------------------------------------------------
# 3. Load feature datasets
# --------------------------------------------------

def load_feature_datasets() -> dict[str, pd.DataFrame]:
    """Load all five generated feature datasets."""

    datasets = {}

    print("Loading feature datasets...")

    for name, filename in INPUT_FILES.items():

        file_path = FEATURE_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {file_path}"
            )

        dataset = pd.read_csv(file_path)

        if dataset.empty:
            raise ValueError(
                f"Feature dataset is empty: {filename}"
            )

        if dataset.columns.duplicated().any():
            raise ValueError(
                f"Duplicate columns found in {filename}."
            )

        datasets[name] = dataset

        print(
            f"Loaded {filename}: "
            f"{len(dataset):,} rows"
        )

    return datasets


# --------------------------------------------------
# 4. Create transaction identity keys
# --------------------------------------------------

def create_transaction_keys(
    dataset: pd.DataFrame,
) -> pd.MultiIndex:
    """
    Create exact identity keys from original transaction columns.

    event_sequence distinguishes otherwise identical transactions. If it is
    absent, indistinguishable duplicate rows cannot be aligned safely.
    """

    if dataset.columns.duplicated().any():
        raise ValueError("Cannot create transaction keys from duplicate columns.")

    _validate_event_sequence(dataset)
    transaction_columns = _original_transaction_columns(dataset)
    keys = pd.MultiIndex.from_frame(dataset[transaction_columns])

    if not keys.is_unique:
        if "event_sequence" not in dataset.columns:
            raise ValueError(
                "Transaction alignment is ambiguous: duplicate original "
                "transactions require event_sequence."
            )
        raise ValueError(
            "Transaction identities are not unique, including event_sequence."
        )

    return keys


# --------------------------------------------------
# 5. Align datasets using original transactions
# --------------------------------------------------

def align_feature_datasets(
    datasets: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    Reorder feature datasets to match the reference transaction order.

    The sender historical dataset is used as the reference.
    No feature values are recalculated or modified.
    """

    print("\nAligning datasets using transaction identities...")

    reference = datasets["sender_historical"]

    reference_keys = create_transaction_keys(reference)
    reference_columns = _original_transaction_columns(reference)
    reference_has_sequence = "event_sequence" in reference.columns

    aligned_datasets = {
        "sender_historical": reference
    }

    for name, current in datasets.items():

        if name == "sender_historical":
            continue

        if len(current) != len(reference):
            raise ValueError(
                f"Row count mismatch in {name}: "
                f"expected {len(reference)}, received {len(current)}."
            )

        if ("event_sequence" in current.columns) != reference_has_sequence:
            raise ValueError(
                f"event_sequence availability differs between the reference "
                f"dataset and {name}."
            )

        current_columns = _original_transaction_columns(current)
        if set(current_columns) != set(reference_columns):
            raise ValueError(
                f"Original transaction columns differ in {name}."
            )

        current_keys = create_transaction_keys(current)

        # Find the position of every reference transaction
        # inside the current dataset.
        positions = current_keys.get_indexer(reference_keys)

        if (positions == -1).any():
            missing_count = int((positions == -1).sum())

            raise ValueError(
                f"{name} does not contain all reference transactions. "
                f"Missing transaction identities: {missing_count}."
            )

        # Reorder the current dataset to reference transaction order.
        aligned = current.iloc[positions].reset_index(drop=True)

        aligned_datasets[name] = aligned

        print(
            f"PASS - {name}: transaction order aligned"
        )

    return aligned_datasets


# --------------------------------------------------
# 6. Validate original transaction alignment
# --------------------------------------------------

def validate_alignment(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Ensure all datasets contain identical original transactions."""

    reference = datasets["sender_historical"].reset_index(drop=True)
    reference_columns = _original_transaction_columns(reference)
    reference_keys = create_transaction_keys(reference)
    reference_has_sequence = "event_sequence" in reference.columns

    for name, current in datasets.items():

        current = current.reset_index(drop=True)

        if ("event_sequence" in current.columns) != reference_has_sequence:
            raise ValueError(
                f"event_sequence availability differs in {name}."
            )

        current_columns = _original_transaction_columns(current)
        if set(current_columns) != set(reference_columns):
            raise ValueError(
                f"{name} has different original transaction columns."
            )

        if len(current) != len(reference):
            raise ValueError(
                f"Row count mismatch in {name}."
            )

        current_keys = create_transaction_keys(current)
        if not current_keys.equals(reference_keys):
            raise ValueError(
                f"Transaction sequence differs from the reference in {name}."
            )

        try:
            assert_frame_equal(
                reference[reference_columns],
                current[reference_columns],
                check_dtype=False,
                check_exact=True,
            )

        except AssertionError as error:
            raise ValueError(
                f"Transaction alignment failed for {name}."
            ) from error

        print(
            f"PASS - {name}: original transaction values match"
        )


# --------------------------------------------------
# 7. Validate and extract engineered feature columns
# --------------------------------------------------

def extract_feature_columns(
    datasets: dict[str, pd.DataFrame],
) -> list[pd.DataFrame]:
    """Extract only newly generated feature columns."""

    feature_frames = []

    for name, expected_columns in EXPECTED_FEATURES.items():

        dataset = datasets[name]

        missing = (
            set(expected_columns) - set(dataset.columns)
        )

        if missing:
            raise ValueError(
                f"{name} is missing features: "
                f"{sorted(missing)}"
            )

        feature_frames.append(
            dataset[expected_columns].reset_index(drop=True).copy()
        )

        print(
            f"PASS - {name}: "
            f"{len(expected_columns)} feature columns"
        )

    return feature_frames


# --------------------------------------------------
# 8. Integrate transaction data and features
# --------------------------------------------------

def integrate_features(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Combine original transactions and all engineered features."""

    print("\nIntegrating feature datasets...")

    reference = datasets["sender_historical"].reset_index(drop=True)
    validate_alignment(datasets)
    original_columns = _original_transaction_columns(reference)

    feature_frames = extract_feature_columns(datasets)

    result = pd.concat(
        [
            reference[original_columns].copy(),
            *feature_frames,
        ],
        axis=1,
        verify_integrity=True,
    )

    if result.columns.duplicated().any():
        raise ValueError(
            "Duplicate columns detected."
        )

    expected_feature_count = sum(
        len(columns)
        for columns in EXPECTED_FEATURES.values()
    )

    expected_column_count = (
        len(original_columns)
        + expected_feature_count
    )

    if len(result) != len(reference):
        raise ValueError(
            "Integrated row count mismatch."
        )

    if len(result.columns) != expected_column_count:
        raise ValueError(
            "Integrated column count mismatch. "
            f"Expected {expected_column_count}, "
            f"received {len(result.columns)}."
        )

    print("Feature integration successful.")

    return result


# --------------------------------------------------
# 9. Save integrated dataset
# --------------------------------------------------

def save_integrated_dataset(
    result: pd.DataFrame,
) -> None:
    """Save the final integrated feature dataset."""

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved integrated dataset to:\n{OUTPUT_FILE}"
    )


# --------------------------------------------------
# 10. Display integration summary
# --------------------------------------------------

def display_summary(
    result: pd.DataFrame,
) -> None:
    """Display information about the integrated dataset."""

    print("\n========== INTEGRATION SUMMARY ==========")

    print(f"Total transactions: {len(result):,}")
    print(f"Total columns: {len(result.columns)}")

    print(
        "\nOriginal transaction columns:",
        len(_original_transaction_columns(result)),
    )

    total_features = sum(
        len(columns)
        for columns in EXPECTED_FEATURES.values()
    )

    print(
        "Engineered feature columns:",
        total_features,
    )

    print("\nFeature breakdown:")

    for name, columns in EXPECTED_FEATURES.items():
        print(f"{name}: {len(columns)}")

    print("\nDuplicate columns:")
    print(result.columns.duplicated().sum())

    feature_columns = [
        column
        for columns in EXPECTED_FEATURES.values()
        for column in columns
    ]

    print("\nMissing values in engineered features:")

    print(
        result[feature_columns]
        .isna()
        .sum()
        .to_string()
    )


# --------------------------------------------------
# 11. Main execution
# --------------------------------------------------

def main() -> None:
    """Execute the complete feature integration process."""

    datasets = load_feature_datasets()

    # First, match transactions across all five datasets.
    datasets = align_feature_datasets(datasets)

    print("\nValidating original transaction alignment...")

    # Then verify that every original transaction field matches.
    validate_alignment(datasets)

    result = integrate_features(datasets)

    display_summary(result)

    save_integrated_dataset(result)

    print(
        "\nTrustFlow feature integration completed!"
    )


if __name__ == "__main__":
    main()
