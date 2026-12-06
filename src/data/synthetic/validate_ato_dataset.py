# Purpose: Validate the generated synthetic ATO dataset against its scenario plan.
# Inputs: synthetic_ato_transactions.csv and normal_account_histories.csv.
# Outputs: Printed PASS/FAIL checks; exits nonzero on failure; writes no files.
# How to run: python -m src.data.synthetic.validate_ato_dataset
# Used by: developers and pipeline checks after ATO scenario generation.

"""Validate the generated synthetic ATO dataset."""

# Import numpy for finite-value, array, and comparison checks.
import numpy as np
# Import pandas to load and inspect the generated CSVs.
import pandas as pd

# Import the shared settings that define valid periods and sampling.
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

# Canonical combined dataset produced by step02.
DATASET_FILE = (
    SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"
)


# ---------------------------------------------------------
# EXPECTED SCENARIO COUNTS
# ---------------------------------------------------------

# Expected malicious transaction total from the scenario plan.
EXPECTED_ATO_TRANSACTIONS = 725

# Expected legitimate lookalike total from the scenario plan.
EXPECTED_LEGITIMATE_TRANSACTIONS = 80

# Expected active-period scenario total.
EXPECTED_SCENARIO_TRANSACTIONS = 805

# Expected number of accounts used by malicious scenarios.
EXPECTED_ATO_ACCOUNTS = 100

# Expected number of accounts used by legitimate scenarios.
EXPECTED_LEGITIMATE_ACCOUNTS = 40

# Tolerance for balance arithmetic and recipient-rate comparisons; chosen by authors, reason not recorded.
TOLERANCE = 0.02

# Expected row count for every scenario label.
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

# Malicious scenario labels are the ato_ prefixed keys.
ATO_SCENARIOS = {
    scenario for scenario in EXPECTED_SCENARIO_COUNTS
    if scenario.startswith("ato_")
}

# Legitimate labels are every planned scenario that is not malicious.
LEGITIMATE_SCENARIOS = (
    set(EXPECTED_SCENARIO_COUNTS) - ATO_SCENARIOS
)

# Label used for ordinary active-period background rows.
BACKGROUND_LABEL = "background_activity"


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

# Load the combined dataset and the normal-history input.
def load_data():

    # Read the generated combined dataset.
    dataset = pd.read_csv(DATASET_FILE)

    # Read the normal history used to build it.
    normal_history = pd.read_csv(NORMAL_HISTORY_FILE)

    return dataset, normal_history


# Check whether rows are in the canonical event order.
def _ordered_by_event_sequence(dataframe):
    """Return whether rows are in the canonical event processing order."""

    # Ordering cannot be checked without both key columns.
    if not {"step", "event_sequence"}.issubset(dataframe.columns):
        return False

    # Sort a copy by the required keys.
    ordered = dataframe.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
    # Compare row positions without changing the caller's frame.
    return ordered.index.tolist() == dataframe.index.tolist()


# Validate sequence uniqueness, contiguity, and CSV ordering.
def validate_event_sequences(dataset, normal_history):
    """Validate unique, contiguous event sequences and CSV ordering."""

    # Print a clear section heading.
    print("\n===== EVENT SEQUENCE VALIDATION =====")

    # Define a reusable sequence validator for both files.
    def valid_sequence(dataframe):
        # A missing sequence column makes the check fail.
        if "event_sequence" not in dataframe.columns:
            return False

        # Coerce sequence values to numbers so bad values become missing.
        sequence = pd.to_numeric(
            dataframe["event_sequence"],
            errors="coerce",
        )
        # Reject missing or duplicate sequence values.
        if sequence.isna().any() or sequence.duplicated().any():
            return False

        # Convert to float for vectorized value checks.
        values = sequence.to_numpy(dtype=float)
        # Require finite, positive, whole-number sequence values.
        if (
            not np.isfinite(values).all()
            or not (values > 0).all()
            or not (values % 1 == 0).all()
        ):
            return False

        # Reject empty sequences and values beyond the row count.
        if values.size == 0 or values.max() > len(dataframe):
            return False

        # Require a contiguous 1..N sequence.
        return set(sequence.astype("int64")) == set(
            range(1, len(dataframe) + 1)
        )

    # Select normal-history rows from the combined dataset.
    normal_rows = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    # Record each event-sequence and ordering check.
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

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    # All checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# BASIC VALIDATION
# ---------------------------------------------------------

# Validate headline row counts, labels, and provenance.
def validate_basic_counts(dataset, normal_history):

    print("\n===== BASIC DATASET VALIDATION =====")

    # Count normal-history rows in the combined dataset.
    normal_count = int(
        (dataset["ato_scenario"] == "normal_history").sum()
    )

    # Select rows belonging to planned scenarios.
    scenario_rows = dataset[
        dataset["ato_scenario"].isin(EXPECTED_SCENARIO_COUNTS)
    ]
    # Count planned scenario rows.
    scenario_count = len(scenario_rows)

    # Select ordinary background rows.
    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]

    # Count malicious rows.
    ato_count = int(
        (dataset["isATO"] == 1).sum()
    )

    # Count legitimate scenario rows with isATO=0.
    legitimate_count = int(
        (
            dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS)
            & dataset["isATO"].eq(0)
        ).sum()
    )

    # Record the basic count and label checks.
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

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    # All basic checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# ACCOUNT VALIDATION
# ---------------------------------------------------------

# Validate account participation and compromise metadata.
def validate_accounts(dataset):

    print("\n===== ACCOUNT VALIDATION =====")

    # Count accounts marked compromised.
    compromised_accounts = dataset.loc[
        dataset["account_compromised"] == 1,
        "nameOrig",
    ].nunique()

    # Count accounts used by malicious scenarios.
    scenario_ato_accounts = dataset.loc[
        dataset["isATO"] == 1,
        "nameOrig",
    ].nunique()

    # Count accounts used by legitimate scenarios.
    scenario_legitimate_accounts = dataset.loc[
        dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS),
        "nameOrig",
    ].nunique()

    # Record the account checks.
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

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    # All account checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# SCENARIO COUNT VALIDATION
# ---------------------------------------------------------

# Validate the row count for every scenario label.
def validate_scenario_counts(dataset):

    print("\n===== SCENARIO DISTRIBUTION =====")

    # Track whether every scenario count matched.
    passed_all = True

    # Select planned scenario rows.
    scenario_rows = dataset[
        dataset["ato_scenario"].isin(EXPECTED_SCENARIO_COUNTS)
    ]

    # Count rows for each scenario.
    actual = scenario_rows["ato_scenario"].value_counts()

    # Compare every planned scenario against its expected count.
    for scenario, expected_count in EXPECTED_SCENARIO_COUNTS.items():

        # Read the actual count, defaulting to zero.
        actual_count = int(
            actual.get(scenario, 0)
        )

        # Compare actual and expected counts.
        passed = actual_count == expected_count

        # Print the scenario count result.
        print(
            f"{'PASS' if passed else 'FAIL'} - "
            f"{scenario}: {actual_count}/{expected_count}"
        )

        # Keep the overall result false if any scenario fails.
        passed_all = passed_all and passed

    # Find scenario labels outside the plan and background label.
    unexpected = dataset.loc[
        ~dataset["ato_scenario"].isin(
            set(EXPECTED_SCENARIO_COUNTS)
            | {"normal_history", BACKGROUND_LABEL}
        ),
        "ato_scenario",
    ].unique()

    # Report unexpected labels and fail the section.
    if len(unexpected):
        print(f"FAIL - Unexpected scenario labels: {unexpected.tolist()}")
        passed_all = False

    # Return the overall scenario-count result.
    return passed_all


# ---------------------------------------------------------
# VELOCITY VALIDATION
# ---------------------------------------------------------

# Validate the velocity scenario shapes.
def validate_velocity(dataset):

    print("\n===== VELOCITY VALIDATION =====")

    # Select malicious velocity-burst rows.
    velocity = dataset[
        dataset["ato_scenario"] == "ato_velocity_burst"
    ]

    # Count transactions per account.
    counts = velocity.groupby("nameOrig").size()

    # Check whether each account uses one step for the burst.
    same_hour = (
        velocity.groupby("nameOrig")["step"].nunique() == 1
    )

    # Require 25 accounts, 12 events each, and one step per account.
    ato_passed = (
        len(counts) == 25
        and (counts == 12).all()
        and same_hour.all()
    )

    # Select legitimate velocity rows.
    legitimate = dataset[
        dataset["ato_scenario"] == "legitimate_velocity"
    ]

    # Count legitimate velocity events per account.
    legitimate_counts = legitimate.groupby(
        "nameOrig"
    ).size()

    # Require 10 accounts, 3 events each, and one step per account.
    legitimate_passed = (
        len(legitimate_counts) == 10
        and (legitimate_counts == 3).all()
        and (
            legitimate.groupby("nameOrig")["step"].nunique() == 1
        ).all()
    )

    # Print the malicious velocity result.
    print(
        f"{'PASS' if ato_passed else 'FAIL'} - "
        "ATO velocity: 25 accounts with 12 transactions in one hour"
    )

    # Print the legitimate velocity result.
    print(
        f"{'PASS' if legitimate_passed else 'FAIL'} - "
        "Legitimate velocity: 10 accounts with 3 transactions in one hour"
    )

    # Both velocity checks must pass.
    return ato_passed and legitimate_passed


# ---------------------------------------------------------
# AMOUNT DEVIATION VALIDATION
# ---------------------------------------------------------

# Validate amount-deviation ratios against historical medians.
def validate_amount_deviation(dataset):

    print("\n===== AMOUNT DEVIATION VALIDATION =====")

    # Select normal-history rows for historical medians.
    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    # Select amount-deviation rows.
    deviation = dataset[
        dataset["ato_scenario"] == "ato_amount_deviation"
    ]

    # Compute each sender's historical median amount.
    historical_medians = normal.groupby(
        "nameOrig"
    )["amount"].median()

    # Stop if deviation rows lack history or the expected count.
    if (
        len(deviation) != EXPECTED_SCENARIO_COUNTS["ato_amount_deviation"]
        or not deviation["nameOrig"].isin(
            historical_medians.index
        ).all()
    ):
        print("FAIL - Amount-deviation rows lack complete history.")
        return False

    # Collect the ratio for each deviation row.
    ratios = []

    # Walk each deviation row in file order.
    for row in deviation.itertuples(index=False):

        # Read the sender's historical median.
        median = historical_medians[row.nameOrig]

        # Compute the amount-to-median ratio.
        ratios.append(
            row.amount / median
        )

    # Convert the ratios to a NumPy array for summary checks.
    ratios = np.array(ratios)

    # Require the planned count and a ratio of at least 2.5.
    passed = (
        len(ratios) == 125
        and (ratios >= 2.5 - 1e-10).all()
    )

    # Print the smallest deviation ratio.
    print(
        f"Minimum deviation ratio: {ratios.min():.6f}x"
    )

    # Print the median deviation ratio.
    print(
        f"Median deviation ratio: {np.median(ratios):.6f}x"
    )

    # Print the pass/fail result.
    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "All ATO amount deviations are at least 2.5x historical median"
    )

    # Return the amount-deviation result.
    return passed


# ---------------------------------------------------------
# UNFAMILIAR RECIPIENT VALIDATION
# ---------------------------------------------------------

# Validate that unfamiliar-recipient events were unseen when processed.
def validate_unfamiliar_recipients(dataset):

    print("\n===== UNFAMILIAR RECIPIENT VALIDATION =====")

    # Novelty replay needs event order and step.
    if not {"event_sequence", "step"}.issubset(dataset.columns):
        print("FAIL - event_sequence is required for novelty replay.")
        return False

    # Select unfamiliar-recipient rows.
    unfamiliar = dataset[
        dataset["ato_scenario"] == "ato_unfamiliar_recipient"
    ]

    # Track recipients already seen by each sender.
    seen_by_sender = {}
    # Count unfamiliar events that were genuinely unseen.
    unseen = 0
    # Replay the full dataset in event order.
    replay = dataset.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )

    # Walk events in the same order used for generation.
    for row in replay.itertuples(index=False):
        # Read or create the sender's seen-recipient set.
        seen = seen_by_sender.setdefault(row.nameOrig, set())

        # Check novelty only for the unfamiliar-recipient scenario.
        if row.ato_scenario == "ato_unfamiliar_recipient":
            # Count the event when its recipient is still unseen.
            if row.nameDest not in seen:
                unseen += 1

        # Mark the recipient as seen for later events.
        seen.add(row.nameDest)

    # Require 150 rows and 150 unseen recipients at their event positions.
    passed = len(unfamiliar) == 150 and unseen == 150

    # Print how many unfamiliar recipients were unseen.
    print(
        f"Previously unseen recipients: {unseen}/{len(unfamiliar)}"
    )

    # Print the pass/fail result.
    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "Every unfamiliar recipient is unseen at its event position"
    )

    # Return the unfamiliar-recipient result.
    return passed


# ---------------------------------------------------------
# TRANSACTION TYPE VALIDATION
# ---------------------------------------------------------

# Validate that type-deviation events use each sender's least-used type.
def validate_transaction_type_deviation(dataset):

    print("\n===== TRANSACTION TYPE VALIDATION =====")

    # Select normal-history rows for historical type counts.
    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    # Select type-deviation rows.
    deviation = dataset[
        dataset["ato_scenario"] == "ato_transaction_type_deviation"
    ]

    # Count each sender's historical transaction types.
    historical_counts = (
        normal.groupby("nameOrig")["type"]
        .value_counts()
        .unstack(fill_value=0)
    )

    # Keep all configured types, filling missing counts with zero.
    historical_counts = historical_counts.reindex(
        columns=TRANSACTION_TYPES,
        fill_value=0,
    )

    # Count accounts that satisfy the type-deviation rule.
    passed_accounts = 0

    # Check each sender in the deviation scenario.
    for account, group in deviation.groupby("nameOrig"):

        # Read this sender's historical type counts.
        counts = historical_counts.loc[account]

        # Choose the least-used type, breaking ties by type name.
        least_used_type = min(
            TRANSACTION_TYPES,
            key=lambda transaction_type: (
                counts[transaction_type],
                transaction_type,
            ),
        )

        # Read the types used by this sender's deviation events.
        selected_types = set(group["type"])

        # Read the sender's largest historical type count.
        dominant_count = counts.max()

        # Read the historical count for the least-used type.
        selected_count = counts[least_used_type]

        # Require only the least-used type and a strict minority count.
        if (
            selected_types == {least_used_type}
            and selected_count < dominant_count
        ):
            # Count the sender when the rule holds.
            passed_accounts += 1

    # Require 150 rows and 25 compliant accounts.
    passed = (
        len(deviation) == 150
        and passed_accounts == 25
    )

    # Print how many accounts satisfied the rule.
    print(
        f"Accounts using their least-used historical type: "
        f"{passed_accounts}/25"
    )

    # Print the pass/fail result.
    print(
        f"{'PASS' if passed else 'FAIL'} - "
        "ATO type deviation uses the least-used transaction type"
    )

    # Return the type-deviation result.
    return passed


# Validate active-period background activity and compromise cutoff.
def validate_background_activity(dataset, normal_history):
    """Validate active-period background and compromised-account cutoff."""

    # Print a clear section heading.
    print("\n===== BACKGROUND ACTIVITY VALIDATION =====")

    # Select ordinary background rows.
    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]
    # Select all active-period rows.
    active = dataset[
        dataset["step"].between(
            ACTIVE_PERIOD_START,
            ACTIVE_PERIOD_END,
        )
    ]
    # Select malicious rows.
    ato = dataset[dataset["isATO"] == 1]

    # Read the future compromised accounts from normal-history metadata.
    compromised_accounts = set(
        normal_history.loc[
            normal_history["account_compromised"] == 1,
            "nameOrig",
        ]
    )
    # Find each ATO account's first ATO step.
    onset = ato.groupby("nameOrig")["step"].min()

    # Select background rows from compromised accounts.
    compromised_background = background[
        background["nameOrig"].isin(compromised_accounts)
    ]
    # Map each compromised sender to its ATO onset.
    compromised_onset = compromised_background["nameOrig"].map(onset)

    # Background must stop before each compromised account's onset.
    no_post_onset_background = (
        compromised_onset.notna()
        & compromised_background["step"].lt(compromised_onset)
    ).all()

    # Record the background and onset checks.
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

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    # All background checks must pass.
    return all(checks.values())


# Validate sender/recipient identity classes and merchant sampling.
def validate_recipient_classes(dataset, normal_history):
    """Check recipient identities and type-conditioned class sampling."""

    # Print a clear section heading.
    print("\n===== RECIPIENT CLASS VALIDATION =====")

    # Sender IDs must be customer accounts.
    valid_senders = dataset["nameOrig"].map(
        lambda value: isinstance(value, str) and value.startswith("C")
    )
    # Recipient IDs must be customers or merchants.
    valid_recipients = dataset["nameDest"].map(
        lambda value: (
            isinstance(value, str)
            and value.startswith(("C", "M"))
        )
    )
    # Record the identity and probability-coverage checks.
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

    # Use normal history to verify measured merchant rates.
    normal_rows = normal_history
    # Use active rows to verify sampled merchant rates.
    active_rows = dataset[
        dataset["step"].between(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END)
    ]
    # Check the expected merchant rate for each transaction type.
    for transaction_type, expected_rate in (
        MERCHANT_RECIPIENT_PROBABILITIES.items()
    ):
        # Select normal-history rows of this type.
        rows = normal_rows[
            normal_rows["type"] == transaction_type
        ]
        # Fail the type when normal history lacks it.
        if rows.empty:
            checks[
                f"{transaction_type} normal-history recipient sample"
            ] = False
            continue

        # Measure the merchant share in normal history.
        merchant_rate = rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).mean()
        # Require both merchant and customer recipients to appear.
        both_classes_seen = rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).nunique() == 2
        # Compare the measured normal-history rate with the configured rate.
        rate_matches = abs(merchant_rate - expected_rate) <= TOLERANCE
        # Record the normal-history rate check.
        checks[
            f"{transaction_type} merchant rate "
            f"({merchant_rate:.4%}, expected {expected_rate:.4%})"
        ] = rate_matches and both_classes_seen

        # Select active-period rows of this type.
        active_type_rows = active_rows[
            active_rows["type"] == transaction_type
        ]
        # Count active rows for sampling stability.
        active_count = len(active_type_rows)
        # Require enough active rows to judge the sampled rate.
        if active_count < 30:
            checks[
                f"{transaction_type} active-period recipient sample"
            ] = False
            continue

        # Measure the merchant share in active-period rows.
        active_merchant_rate = active_type_rows["nameDest"].map(
            lambda value: isinstance(value, str)
            and value.startswith("M")
        ).mean()
        # Allow a wider tolerance for small active-period samples.
        sampling_tolerance = max(
            TOLERANCE,
            3 * np.sqrt(
                expected_rate * (1 - expected_rate) / active_count
            ),
        )
        # Record the active-period rate check.
        checks[
            f"{transaction_type} active-period merchant rate "
            f"({active_merchant_rate:.4%}, expected {expected_rate:.4%})"
        ] = (
            abs(active_merchant_rate - expected_rate)
            <= sampling_tolerance
        )

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    # All recipient-class checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# BALANCE VALIDATION
# ---------------------------------------------------------

# Validate balance arithmetic and continuity across the dataset.
def validate_balances(dataset):

    print("\n===== BALANCE VALIDATION =====")

    # Check sender opening minus amount equals closing.
    sender_arithmetic = np.isclose(
        dataset["oldbalanceOrg"] - dataset["amount"],
        dataset["newbalanceOrig"],
        atol=TOLERANCE,
    )

    # Check recipient opening plus amount equals closing.
    recipient_arithmetic = np.isclose(
        dataset["oldbalanceDest"] + dataset["amount"],
        dataset["newbalanceDest"],
        atol=TOLERANCE,
    )

    # Require nonnegative sender opening and closing balances.
    sender_nonnegative = (
        dataset["oldbalanceOrg"] >= 0
    ) & (
        dataset["newbalanceOrig"] >= 0
    )

    # Require nonnegative recipient opening and closing balances.
    recipient_nonnegative = (
        dataset["oldbalanceDest"] >= 0
    ) & (
        dataset["newbalanceDest"] >= 0
    )

    # Record the arithmetic and nonnegativity checks.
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

    # Continuity can only be checked when event order exists.
    continuity_valid = "event_sequence" in dataset.columns
    # Only run continuity when sequence values are available.
    if continuity_valid:
        # Sort into the same order used for processing.
        ordered = dataset.sort_values(
            ["step", "event_sequence"],
            kind="mergesort",
        )
        # Track each account's latest known balance.
        current_balances = {}

        # Walk rows in processing order.
        for row in ordered.itertuples(index=False):
            # Check sender continuity against the latest known sender balance.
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

            # Check recipient continuity against the latest known recipient balance.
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

            # Update both accounts after a valid row.
            current_balances[row.nameOrig] = row.newbalanceOrig
            current_balances[row.nameDest] = row.newbalanceDest

    # Record the continuity result.
    checks["Sender/recipient balance continuity"] = continuity_valid

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} - {name}"
        )

    # All balance checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# CHRONOLOGY VALIDATION
# ---------------------------------------------------------

# Validate normal-history and active-period time boundaries.
def validate_chronology(dataset, normal_history=None):

    print("\n===== CHRONOLOGY VALIDATION =====")

    # Select normal-history rows.
    normal = dataset[
        dataset["ato_scenario"] == "normal_history"
    ]

    # Select planned scenario and background rows.
    scenarios = dataset[
        dataset["ato_scenario"].isin(
            set(EXPECTED_SCENARIO_COUNTS) | {BACKGROUND_LABEL}
        )
    ]

    # Read the last normal-history step.
    history_end = normal["step"].max()

    # Read the first active-period scenario step.
    scenario_start = scenarios["step"].min()

    # Record the chronology checks.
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

    # Also check the separate normal-history input when supplied.
    if normal_history is not None:
        checks["Normal-history CSV spans steps 1-168"] = (
            normal_history["step"].min() == 1
            and normal_history["step"].max() == NORMAL_HISTORY_HOURS
        )

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    # Print the transition from normal history to active events.
    print(
        f"Normal history ends at step: {history_end}; "
        f"active events begin at step: {scenario_start}"
    )

    # All chronology checks must pass.
    return all(checks.values())


# Validate target labels and non-target metadata.
def validate_labels_and_metadata(dataset):
    """Validate event ground truth and non-target metadata."""

    print("\n===== LABEL AND METADATA VALIDATION =====")

    # Select background rows.
    background = dataset[
        dataset["ato_scenario"] == BACKGROUND_LABEL
    ]
    # Select legitimate lookalike rows.
    legitimate = dataset[
        dataset["ato_scenario"].isin(LEGITIMATE_SCENARIOS)
    ]
    # Select malicious scenario rows.
    ato = dataset[dataset["ato_scenario"].isin(ATO_SCENARIOS)]

    # Record the label and metadata checks.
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

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    # All label and metadata checks must pass.
    return all(checks.values())


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

# Run every validator section and exit on failure.
def main():

    # Print a clear banner.
    print("=" * 60)

    print("TRUSTFLOW - SYNTHETIC ATO VALIDATION")

    print("=" * 60)

    # Load both input files once.
    dataset, normal_history = load_data()

    # Report the combined dataset size.
    print(
        f"\nLoaded transactions: {len(dataset):,}"
    )

    # Run every validation section in dependency order.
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

    # Print a closing separator.
    print("\n" + "=" * 60)

    # Report full success only when every section passed.
    if all(checks):

        print("ALL VALIDATION CHECKS PASSED")

    # Report failure when any section failed.
    else:

        print("SOME VALIDATION CHECKS FAILED")

    # Print the closing separator.
    print("=" * 60)

    # Exit nonzero so automated checks fail.
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    # Run validation only when this file is executed directly.
    main()
