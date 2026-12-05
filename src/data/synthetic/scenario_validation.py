
"""Validate the generated synthetic ATO dataset."""

import numpy as np
import pandas as pd

from src.data.synthetic.config import (
    TRANSACTION_TYPES,
    NORMAL_HISTORY_FILE,
    SYNTHETIC_DATA_DIR,
    NORMAL_HISTORY_HOURS,
    ACTIVE_PERIOD_START,
    ACTIVE_PERIOD_END,
    ATO_START_MIN_STEP,
    ATO_START_MAX_STEP,
    MERCHANT_RECIPIENT_PROBABILITIES,
)


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

DATASET_FILE = (
    SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"
)


# ---------------------------------------------------------
# EXPECTED SCENARIO COUNTS
# ---------------------------------------------------------

EXPECTED_ATO_TRANSACTIONS = 725

EXPECTED_LEGITIMATE_TRANSACTIONS = 80

EXPECTED_SCENARIO_TRANSACTIONS = 805

EXPECTED_ATO_ACCOUNTS = 100

EXPECTED_LEGITIMATE_ACCOUNTS = 40

TOLERANCE = 0.02

EXPECTED_SCENARIO_COUNTS = {
    "ato_velocity_burst": 300,
    "ato_amount_deviation": 125,
    "ato_unfamiliar_recipient": 150,
    "ato_transaction_type_deviation": 150,
    "legitimate_velocity": 30,
    "legitimate_large_amount": 10,
    "legitimate_new_recipients": 30,
    "legitimate_type_variation": 10,
}

ATO_SCENARIOS = {
    scenario for scenario in EXPECTED_SCENARIO_COUNTS
    if scenario.startswith("ato_")
}

LEGITIMATE_SCENARIOS = (
    set(EXPECTED_SCENARIO_COUNTS) - ATO_SCENARIOS
)

BACKGROUND_LABEL = "background_activity"


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def load_data():

    dataset = pd.read_csv(DATASET_FILE)

    normal_history = pd.read_csv(NORMAL_HISTORY_FILE)

    return dataset, normal_history


def _ordered_by_event_sequence(dataframe):
    """Return whether rows are in the canonical event processing order."""

    if not {"step", "event_sequence"}.issubset(dataframe.columns):
        return False

    ordered = dataframe.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
    return ordered.index.tolist() == dataframe.index.tolist()


def validate_event_sequences(dataset, normal_history):
    """Validate unique, contiguous event sequences and CSV ordering."""

    print("\n===== EVENT SEQUENCE VALIDATION =====")

    def valid_sequence(dataframe):
        if "event_sequence" not in dataframe.columns:
            return False

        sequence = pd.to_numeric(
            dataframe["event_sequence"],
            errors="coerce",
        )
        if sequence.isna().any() or sequence.duplicated().any():
            return False

        values = sequence.to_numpy(dtype=float)
        if (
            not np.isfinite(values).all()
            or not (values > 0).all()
            or not (values % 1 == 0).all()
        ):
            return False

        if values.size == 0 or values.max() > len(dataframe):
            return False

        return set(sequence.astype("int64")) == set(
            range(1, len(dataframe) + 1)
        )

    normal_rows = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    checks = {
        "Combined event_sequence is unique and contiguous":
            valid_sequence(dataset),
        "Normal-history event_sequence is unique and contiguous":
            valid_sequence(normal_history),
        "Combined rows are ordered by (step, event_sequence)":
            _ordered_by_event_sequence(dataset),
        "Normal-history rows are ordered by (step, event_sequence)":
            _ordered_by_event_sequence(normal_history),
        "Combined normal-history sequences match the history CSV":
            (
                "event_sequence" in normal_rows.columns
                and "event_sequence" in normal_history.columns
                and normal_rows["event_sequence"].tolist()
                == normal_history["event_sequence"].tolist()
            ),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    return all(checks.values())


# ---------------------------------------------------------
# BASIC VALIDATION
# ---------------------------------------------------------

def validate_basic_counts(dataset, normal_history):

    print("\n===== BASIC DATASET VALIDATION =====")

    normal_count = int(
        (dataset["ato_scenario"] == "normal_history").sum()
    )

    scenario_rows = dataset[
        dataset["ato_scenario"].isin(EXPECTED_SCENARIO_COUNTS)
    ]
    scenario_count = len(scenario_rows)

    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]

    ato_count = int(
        (dataset["isATO"] == 1).sum()
    )

    legitimate_count = int(
        (
            dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS)
            & dataset["isATO"].eq(0)
        ).sum()
    )

    checks = {
        "Normal history count":
            normal_count == len(normal_history),

        "Scenario transaction count":
            scenario_count == EXPECTED_SCENARIO_TRANSACTIONS,

        "Ordinary background activity exists":
            not background.empty,

        "No unknown scenario labels":
            dataset["ato_scenario"].isin(
                set(EXPECTED_SCENARIO_COUNTS)
                | {"normal_history", BACKGROUND_LABEL}
            ).all(),

        "ATO transaction count":
            ato_count == EXPECTED_ATO_TRANSACTIONS,

        "Legitimate lookalike count":
            legitimate_count == EXPECTED_LEGITIMATE_TRANSACTIONS,

        "Total includes scenario and background rows":
            len(dataset) == (
                len(normal_history)
                + EXPECTED_SCENARIO_TRANSACTIONS
                + len(background)
            ),

        "PaySim fraud labels remain null":
            dataset["isFraud"].isna().all(),

        "PaySim flagged fraud labels remain null":
            dataset["isFlaggedFraud"].isna().all(),
    }

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    return all(checks.values())


# ---------------------------------------------------------
# ACCOUNT VALIDATION
# ---------------------------------------------------------

def validate_accounts(dataset):

    print("\n===== ACCOUNT VALIDATION =====")

    compromised_accounts = dataset.loc[
        dataset["account_compromised"] == 1,
        "nameOrig",
    ].nunique()

    scenario_ato_accounts = dataset.loc[
        dataset["isATO"] == 1,
        "nameOrig",
    ].nunique()

    scenario_legitimate_accounts = dataset.loc[
        dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS),
        "nameOrig",
    ].nunique()

    checks = {
        "100 compromised accounts":
            compromised_accounts == EXPECTED_ATO_ACCOUNTS,

        "100 accounts participate in ATO scenarios":
            scenario_ato_accounts == EXPECTED_ATO_ACCOUNTS,

        "40 accounts participate in legitimate scenarios":
            scenario_legitimate_accounts == EXPECTED_LEGITIMATE_ACCOUNTS,

        "ATO accounts are marked compromised":
            (
                dataset.loc[
                    dataset["isATO"] == 1,
                    "account_compromised",
                ] == 1
            ).all(),

        "Legitimate scenario accounts are not compromised":
            (
                dataset.loc[
                    dataset["ato_scenario"].isin(
                        LEGITIMATE_SCENARIOS
                    ),
                    "account_compromised",
                ] == 0
            ).all(),
    }

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    return all(checks.values())


# ---------------------------------------------------------
# SCENARIO COUNT VALIDATION
# ---------------------------------------------------------

def validate_scenario_counts(dataset):

    print("\n===== SCENARIO DISTRIBUTION =====")

    passed_all = True

    scenario_rows = dataset[
        dataset["ato_scenario"].isin(EXPECTED_SCENARIO_COUNTS)
    ]

    actual = scenario_rows["ato_scenario"].value_counts()

    for scenario, expected_count in EXPECTED_SCENARIO_COUNTS.items():

        actual_count = int(
            actual.get(scenario, 0)
        )

        passed = actual_count == expected_count

        print(
            f"{'PASS' if passed else 'FAIL'} - "
            f"{scenario}: {actual_count}/{expected_count}"
        )

        passed_all = passed_all and passed

    unexpected = dataset.loc[
        ~dataset["ato_scenario"].isin(
            set(EXPECTED_SCENARIO_COUNTS)
            | {"normal_history", BACKGROUND_LABEL}
        ),
        "ato_scenario",
    ].unique()

    if len(unexpected):
        print(f"FAIL - Unexpected scenario labels: {unexpected.tolist()}")
        passed_all = False

    return passed_all


# ---------------------------------------------------------
# VELOCITY VALIDATION
# ---------------------------------------------------------

def validate_velocity(dataset):

    print("\n===== VELOCITY VALIDATION =====")

    velocity = dataset[
        dataset["ato_scenario"] == "ato_velocity_burst"
    ]

    counts = velocity.groupby("nameOrig").size()

    same_hour = (
        velocity.groupby("nameOrig")["step"].nunique() == 1
    )

    ato_passed = (
        len(counts) == 25
        and (counts == 12).all()
        and same_hour.all()
    )

    legitimate = dataset[
        dataset["ato_scenario"] == "legitimate_velocity"
    ]

    legitimate_counts = legitimate.groupby(
        "nameOrig"
    ).size()

    legitimate_passed = (
        len(legitimate_counts) == 10
        and (legitimate_counts == 3).all()
        and (
            legitimate.groupby("nameOrig")["step"].nunique() == 1
        ).all()
    )

    print(
        f"{'PASS' if ato_passed else 'FAIL'} - "
        "ATO velocity: 25 accounts with 12 transactions in one hour"
    )

    print(
        f"{'PASS' if legitimate_passed else 'FAIL'} - "
        "Legitimate velocity: 10 accounts with 3 transactions in one hour"
    )

    return ato_passed and legitimate_passed


# ---------------------------------------------------------
# AMOUNT DEVIATION VALIDATION
# ---------------------------------------------------------

def validate_amount_deviation(dataset):

    print("\n===== AMOUNT DEVIATION VALIDATION =====")

    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    deviation = dataset[
        dataset["ato_scenario"] == "ato_amount_deviation"
    ]

    historical_medians = normal.groupby(
        "nameOrig"
    )["amount"].median()

    if (
        len(deviation) != EXPECTED_SCENARIO_COUNTS["ato_amount_deviation"]
        or not deviation["nameOrig"].isin(
            historical_medians.index
        ).all()
    ):
        print("FAIL - Amount-deviation rows lack complete history.")
        return False

    ratios = []

    for row in deviation.itertuples(index=False):

        median = historical_medians[row.nameOrig]

        ratios.append(
            row.amount / median
        )

    ratios = np.array(ratios)

    passed = (
        len(ratios) == 125
        and (ratios >= 2.5 - 1e-10).all()
    )

    print(
        f"Minimum deviation ratio: {ratios.min():.6f}x"
    )

    print(
        f"Median deviation ratio: {np.median(ratios):.6f}x"
    )

    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "All ATO amount deviations are at least 2.5x historical median"
    )

    return passed


# ---------------------------------------------------------
# UNFAMILIAR RECIPIENT VALIDATION
# ---------------------------------------------------------

def validate_unfamiliar_recipients(dataset):

    print("\n===== UNFAMILIAR RECIPIENT VALIDATION =====")

    if not {"event_sequence", "step"}.issubset(dataset.columns):
        print("FAIL - event_sequence is required for novelty replay.")
        return False

    unfamiliar = dataset[
        dataset["ato_scenario"] == "ato_unfamiliar_recipient"
    ]

    seen_by_sender = {}
    unseen = 0
    replay = dataset.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )

    for row in replay.itertuples(index=False):
        seen = seen_by_sender.setdefault(row.nameOrig, set())

        if row.ato_scenario == "ato_unfamiliar_recipient":
            if row.nameDest not in seen:
                unseen += 1

        seen.add(row.nameDest)

    passed = len(unfamiliar) == 150 and unseen == 150

    print(
        f"Previously unseen recipients: {unseen}/{len(unfamiliar)}"
    )

    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "Every unfamiliar recipient is unseen at its event position"
    )

    return passed


# ---------------------------------------------------------
# TRANSACTION TYPE VALIDATION
# ---------------------------------------------------------

def validate_transaction_type_deviation(dataset):

    print("\n===== TRANSACTION TYPE VALIDATION =====")

    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    deviation = dataset[
        dataset["ato_scenario"] == "ato_transaction_type_deviation"
    ]

    historical_counts = (
        normal.groupby("nameOrig")["type"]
        .value_counts()
        .unstack(fill_value=0)
    )

    historical_counts = historical_counts.reindex(
        columns=TRANSACTION_TYPES,
        fill_value=0,
    )

    passed_accounts = 0

    for account, group in deviation.groupby("nameOrig"):

        counts = historical_counts.loc[account]

        least_used_type = min(
            TRANSACTION_TYPES,
            key=lambda transaction_type: (
                counts[transaction_type],
                transaction_type,
            ),
        )

        selected_types = set(group["type"])

        dominant_count = counts.max()

        selected_count = counts[least_used_type]

        if (
            selected_types == {least_used_type}
            and selected_count < dominant_count
        ):
            passed_accounts += 1

    passed = (
        len(deviation) == 150
        and passed_accounts == 25
    )

    print(
        f"Accounts using their least-used historical type: "
        f"{passed_accounts}/25"
    )

    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "ATO type deviation uses the least-used transaction type"
    )

    return passed


def validate_background_activity(dataset, normal_history):
    """Validate active-period background and compromised-account cutoff."""

    print("\n===== BACKGROUND ACTIVITY VALIDATION =====")

    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]
    active = dataset[
        dataset["step"].between(
            ACTIVE_PERIOD_START,
            ACTIVE_PERIOD_END,
        )
    ]
    ato = dataset[dataset["isATO"] == 1]

    compromised_accounts = set(
        normal_history.loc[
            normal_history["account_compromised"] == 1,
            "nameOrig",
        ]
    )
    onset = ato.groupby("nameOrig")["step"].min()

    compromised_background = background[
        background["nameOrig"].isin(compromised_accounts)
    ]
    compromised_onset = compromised_background["nameOrig"].map(onset)

    no_post_onset_background = (
        compromised_onset.notna()
        & compromised_background["step"].lt(compromised_onset)
    ).all()

    checks = {
        "Background transactions exist during active period":
            not background.empty
            and background["step"].between(
                ACTIVE_PERIOD_START,
                ACTIVE_PERIOD_END,
            ).all()
            and set(background["step"].unique())
            == set(range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1)),
        "Background events have isATO = 0":
            background["isATO"].eq(0).all(),
        "Background rows have consistent account metadata":
            not background.empty
            and bool(
                background.apply(
                    lambda row: int(row["account_compromised"])
                    == int(row["nameOrig"] in compromised_accounts),
                    axis=1,
                ).all()
            ),
        "Compromised accounts have no background at or after ATO onset":
            no_post_onset_background,
        "Active period contains both ATO and non-ATO events":
            set(active["step"].unique())
            == set(range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1))
            and active.groupby("step")["isATO"].nunique().eq(2).all(),
        "ATO events start within configured onset range":
            not ato.empty
            and ato.groupby("nameOrig")["step"].min().between(
                ATO_START_MIN_STEP,
                ATO_START_MAX_STEP,
            ).all(),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    return all(checks.values())


def validate_recipient_classes(dataset, normal_history):
    """Check recipient identities and type-conditioned class sampling."""

    print("\n===== RECIPIENT CLASS VALIDATION =====")

    valid_senders = dataset["nameOrig"].map(
        lambda value: isinstance(value, str) and value.startswith("C")
    )
    valid_recipients = dataset["nameDest"].map(
        lambda value: (
            isinstance(value, str)
            and value.startswith(("C", "M"))
        )
    )
    checks = {
        "Sender and recipient are never the same account":
            dataset["nameOrig"].ne(dataset["nameDest"]).all(),
        "Sender IDs are customer accounts":
            valid_senders.all(),
        "Recipient IDs identify customers or merchants":
            valid_recipients.all(),
        "Configured probabilities cover every transaction type":
            set(MERCHANT_RECIPIENT_PROBABILITIES)
            == set(TRANSACTION_TYPES),
    }

    normal_rows = normal_history
    active_rows = dataset[
        dataset["step"].between(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END)
    ]
    for transaction_type, expected_rate in (
        MERCHANT_RECIPIENT_PROBABILITIES.items()
    ):
        rows = normal_rows[
            normal_rows["type"] == transaction_type
        ]
        if rows.empty:
            checks[
                f"{transaction_type} normal-history recipient sample"
            ] = False
            continue

        merchant_rate = rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).mean()
        both_classes_seen = rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).nunique() == 2
        rate_matches = abs(merchant_rate - expected_rate) <= TOLERANCE
        checks[
            f"{transaction_type} merchant rate "
            f"({merchant_rate:.4%}, expected {expected_rate:.4%})"
        ] = rate_matches and both_classes_seen

        active_type_rows = active_rows[
            active_rows["type"] == transaction_type
        ]
        active_count = len(active_type_rows)
        if active_count < 30:
            checks[
                f"{transaction_type} active-period recipient sample"
            ] = False
            continue

        active_merchant_rate = active_type_rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).mean()
        sampling_tolerance = max(
            TOLERANCE,
            3 * np.sqrt(
                expected_rate * (1 - expected_rate) / active_count
            ),
        )
        checks[
            f"{transaction_type} active-period merchant rate "
            f"({active_merchant_rate:.4%}, expected {expected_rate:.4%})"
        ] = (
            abs(active_merchant_rate - expected_rate)
            <= sampling_tolerance
        )

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    return all(checks.values())


# ---------------------------------------------------------
# BALANCE VALIDATION
# ---------------------------------------------------------

def validate_balances(dataset):

    print("\n===== BALANCE VALIDATION =====")

    sender_arithmetic = np.isclose(
        dataset["oldbalanceOrg"] - dataset["amount"],
        dataset["newbalanceOrig"],
        atol=TOLERANCE,
    )

    recipient_arithmetic = np.isclose(
        dataset["oldbalanceDest"] + dataset["amount"],
        dataset["newbalanceDest"],
        atol=TOLERANCE,
    )

    sender_nonnegative = (
        dataset["oldbalanceOrg"] >= 0
    ) & (
        dataset["newbalanceOrig"] >= 0
    )

    recipient_nonnegative = (
        dataset["oldbalanceDest"] >= 0
    ) & (
        dataset["newbalanceDest"] >= 0
    )

    checks = {
        "Sender balance arithmetic":
            sender_arithmetic.all(),

        "Recipient balance arithmetic":
            recipient_arithmetic.all(),

        "Sender balances nonnegative":
            sender_nonnegative.all(),

        "Recipient balances nonnegative":
            recipient_nonnegative.all(),

        "No self-transfers":
            dataset["nameOrig"].ne(dataset["nameDest"]).all(),
    }

    continuity_valid = "event_sequence" in dataset.columns
    if continuity_valid:
        ordered = dataset.sort_values(
            ["step", "event_sequence"],
            kind="mergesort",
        )
        current_balances = {}

        for row in ordered.itertuples(index=False):
            if (
                row.nameOrig in current_balances
                and not np.isclose(
                    row.oldbalanceOrg,
                    current_balances[row.nameOrig],
                    atol=TOLERANCE,
                    rtol=0,
                )
            ):
                continuity_valid = False
                break

            if (
                row.nameDest in current_balances
                and not np.isclose(
                    row.oldbalanceDest,
                    current_balances[row.nameDest],
                    atol=TOLERANCE,
                    rtol=0,
                )
            ):
                continuity_valid = False
                break

            current_balances[row.nameOrig] = row.newbalanceOrig
            current_balances[row.nameDest] = row.newbalanceDest

    checks["Sender/recipient balance continuity"] = continuity_valid

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    return all(checks.values())


# ---------------------------------------------------------
# CHRONOLOGY VALIDATION
# ---------------------------------------------------------

def validate_chronology(dataset, normal_history=None):

    print("\n===== CHRONOLOGY VALIDATION =====")

    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    scenarios = dataset[
        dataset["ato_scenario"].isin(
            set(EXPECTED_SCENARIO_COUNTS) | {BACKGROUND_LABEL}
        )
    ]

    history_end = normal["step"].max()

    scenario_start = scenarios["step"].min()

    checks = {
        "Normal history spans steps 1-168":
            normal["step"].min() == 1
            and history_end == NORMAL_HISTORY_HOURS,
        "Active-period events stay within steps 169-192":
            not scenarios.empty
            and scenarios["step"].between(
                ACTIVE_PERIOD_START,
                ACTIVE_PERIOD_END,
            ).all(),
        "First active event starts at step 169":
            scenario_start == ACTIVE_PERIOD_START,
        "No event exceeds step 192":
            dataset["step"].max() == ACTIVE_PERIOD_END,
        "ATO events finish by step 192":
            dataset.loc[
                dataset["isATO"] == 1,
                "step",
            ].max() <= ACTIVE_PERIOD_END,
    }

    if normal_history is not None:
        checks["Normal-history CSV spans steps 1-168"] = (
            normal_history["step"].min() == 1
            and normal_history["step"].max() == NORMAL_HISTORY_HOURS
        )

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    print(
        f"Normal history ends at step: {history_end}; "
        f"active events begin at step: {scenario_start}"
    )

    return all(checks.values())


def validate_labels_and_metadata(dataset):
    """Validate event ground truth and non-target metadata."""

    print("\n===== LABEL AND METADATA VALIDATION =====")

    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]
    legitimate = dataset[
        dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS)
    ]
    ato = dataset[dataset["ato_scenario"].isin(ATO_SCENARIOS)]

    checks = {
        "ATO scenario rows have isATO = 1":
            ato["isATO"].eq(1).all(),
        "Legitimate lookalikes have isATO = 0":
            legitimate["isATO"].eq(0).all(),
        "Background transactions have isATO = 0":
            background["isATO"].eq(0).all(),
        "ATO accounts are marked compromised":
            ato["account_compromised"].eq(1).all(),
        "Legitimate lookalikes are not compromised":
            legitimate["account_compromised"].eq(0).all(),
        "Normal history has isATO = 0":
            dataset.loc[
                dataset["ato_scenario"] == "normal_history",
                "isATO",
            ].eq(0).all(),
        "Account compromise metadata is stable per sender":
            dataset.groupby("nameOrig")[
                "account_compromised"
            ].nunique().le(1).all(),
        "isFraud remains null":
            dataset["isFraud"].isna().all(),
        "isFlaggedFraud remains null":
            dataset["isFlaggedFraud"].isna().all(),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    return all(checks.values())


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 60)

    print("TRUSTFLOW - SYNTHETIC ATO VALIDATION")

    print("=" * 60)

    dataset, normal_history = load_data()

    print(
        f"\nLoaded transactions: {len(dataset):,}"
    )

    checks = [
        validate_event_sequences(dataset, normal_history),
        validate_basic_counts(dataset, normal_history),
        validate_accounts(dataset),
        validate_scenario_counts(dataset),
        validate_velocity(dataset),
        validate_amount_deviation(dataset),
        validate_unfamiliar_recipients(dataset),
        validate_transaction_type_deviation(dataset),
        validate_background_activity(dataset, normal_history),
        validate_recipient_classes(dataset, normal_history),
        validate_labels_and_metadata(dataset),
        validate_balances(dataset),
        validate_chronology(dataset, normal_history),
    ]

    print("\n" + "=" * 60)

    if all(checks):

        print("ALL VALIDATION CHECKS PASSED")

    else:

        print("SOME VALIDATION CHECKS FAILED")

    print("=" * 60)

    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
