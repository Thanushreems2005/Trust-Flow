
"""Generate controlled ATO scenarios and legitimate lookalike activity."""

import math
import random
from numbers import Integral

import pandas as pd

from src.data.synthetic.config import (
    RANDOM_SEED,
    NORMAL_HISTORY_FILE,
    SYNTHETIC_DATA_DIR,
    NORMAL_HISTORY_HOURS,
    ACTIVE_PERIOD_START,
    ACTIVE_PERIOD_END,
    ATO_START_MIN_STEP,
    ATO_START_MAX_STEP,
    MERCHANT_COUNT,
    TRANSACTION_TYPE_PROBABILITIES,
    TRANSACTION_TYPES,
    NORMAL_AMOUNT_SIGMA,
    MIN_TRANSACTION_AMOUNT,
    MAX_TRANSACTION_AMOUNT,
    MERCHANT_RECIPIENT_PROBABILITIES,
)


# ---------------------------------------------------------
# SCENARIO CONFIGURATION
# ---------------------------------------------------------

FIRST_POST_HISTORY_STEP = ACTIVE_PERIOD_START

ATO_ACCOUNTS_PER_SCENARIO = 25

VELOCITY_TRANSACTION_COUNT = 12

AMOUNT_DEVIATION_TRANSACTION_COUNT = 5

AMOUNT_DEVIATION_MULTIPLIER = 2.5

MAX_AMOUNT_DEVIATION = 125_000

UNFAMILIAR_RECIPIENT_TRANSACTION_COUNT = 6

TYPE_DEVIATION_TRANSACTION_COUNT = 6

LEGITIMATE_ACCOUNTS_PER_SCENARIO = 10

VELOCITY_TRANSACTION_AMOUNT = 5_000
ATO_STANDARD_TRANSACTION_AMOUNT = 4_000
LEGITIMATE_TRANSACTION_AMOUNT = 2_000
MAX_LEGITIMATE_LARGE_AMOUNT = 75_000

EXPECTED_ATO_TRANSACTIONS = 725
EXPECTED_LEGITIMATE_TRANSACTIONS = 80
EXPECTED_ATO_SCENARIO_COUNTS = {
    "ato_velocity_burst": 300,
    "ato_amount_deviation": 125,
    "ato_unfamiliar_recipient": 150,
    "ato_transaction_type_deviation": 150,
}
EXPECTED_LEGITIMATE_SCENARIO_COUNTS = {
    "legitimate_velocity": 30,
    "legitimate_large_amount": 10,
    "legitimate_new_recipients": 30,
    "legitimate_type_variation": 10,
}
MAX_SCENARIO_SPENDING = {
    "ato_velocity_burst":
        VELOCITY_TRANSACTION_COUNT * VELOCITY_TRANSACTION_AMOUNT,
    "ato_amount_deviation":
        AMOUNT_DEVIATION_TRANSACTION_COUNT * MAX_AMOUNT_DEVIATION,
    "ato_unfamiliar_recipient":
        UNFAMILIAR_RECIPIENT_TRANSACTION_COUNT * ATO_STANDARD_TRANSACTION_AMOUNT,
    "ato_transaction_type_deviation":
        TYPE_DEVIATION_TRANSACTION_COUNT * ATO_STANDARD_TRANSACTION_AMOUNT,
    "legitimate_velocity":
        3 * LEGITIMATE_TRANSACTION_AMOUNT,
    "legitimate_large_amount":
        MAX_LEGITIMATE_LARGE_AMOUNT,
    "legitimate_new_recipients":
        3 * LEGITIMATE_TRANSACTION_AMOUNT,
    "legitimate_type_variation":
        LEGITIMATE_TRANSACTION_AMOUNT,
}


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

OUTPUT_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"

SUMMARY_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_summary.txt"


# ---------------------------------------------------------
# RANDOM SEED
# ---------------------------------------------------------

def _get_rng(rng=None):
    """Use a caller-owned generator or a fresh seeded generator."""
    return rng if rng is not None else random.Random(RANDOM_SEED)


# ---------------------------------------------------------
# LOAD NORMAL HISTORY
# ---------------------------------------------------------

def load_normal_history():
    """Load and validate the previously generated normal history."""

    history = pd.read_csv(NORMAL_HISTORY_FILE)

    required_columns = {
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
        "isATO",
        "ato_scenario",
        "account_compromised",
    }

    missing = required_columns - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if history.empty:
        raise ValueError("Normal history is empty.")

    if history[list(required_columns)].isnull().any().any():
        raise ValueError(
            "Normal history contains missing required values."
        )

    if (history["newbalanceOrig"] < 0).any():
        raise ValueError(
            "Normal history contains negative sender balances."
        )

    if (history["newbalanceDest"] < 0).any():
        raise ValueError(
            "Normal history contains negative recipient balances."
        )

    if history["step"].max() >= FIRST_POST_HISTORY_STEP:
        raise ValueError(
            "Normal history overlaps the post-history period."
        )

    if history["event_sequence"].duplicated().any():
        raise ValueError(
            "Normal history event_sequence values must be unique."
        )
    if not pd.api.types.is_integer_dtype(history["event_sequence"]):
        raise ValueError(
            "Normal history event_sequence values must be integers."
        )
    if history["event_sequence"].le(0).any():
        raise ValueError(
            "Normal history event_sequence values must be positive."
        )
    if history["event_sequence"].tolist() != list(
        range(1, len(history) + 1)
    ):
        raise ValueError(
            "Normal history event_sequence values must be contiguous "
            "with no gaps."
        )

    expected_order = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).index
    if not expected_order.equals(history.index):
        raise ValueError(
            "Normal history must be exported in its balance-processing "
            "order: (step, event_sequence)."
        )

    if history["ato_scenario"].ne("normal_history").any():
        raise ValueError(
            "Normal history contains unexpected scenario labels."
        )

    if history["isATO"].ne(0).any():
        raise ValueError(
            "Normal history must not contain ATO transactions."
        )

    return history


# ---------------------------------------------------------
# ACCOUNT HISTORY
# ---------------------------------------------------------

def build_account_histories(history):
    """Collect each sender's historical behavioural information."""

    account_histories = {}

    for account, group in history.groupby("nameOrig"):

        account_histories[account] = {
            "transactions": group.copy(),
            "recipients": set(group["nameDest"]),
            "median_amount": float(group["amount"].median()),
            "type_counts": group["type"].value_counts().to_dict(),
        }

    return account_histories


# ---------------------------------------------------------
# ACCOUNT BALANCE RECONSTRUCTION
# ---------------------------------------------------------

def reconstruct_balances(history):
    """
    Reconstruct the latest known balance of every account.

    The normal history is already generated chronologically.
    Preserve its existing row order when reconstructing balances.
    """

    balances = {}
    expected_order = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).index
    if not expected_order.equals(history.index):
        raise ValueError(
            "Cannot reconstruct balances: normal history is not in "
            "(step, event_sequence) order."
        )

    for row in history.itertuples(index=False):

        if row.nameOrig == row.nameDest:
            raise ValueError(
                f"Self-transfer found at event_sequence "
                f"{row.event_sequence}."
            )

        sender_old_value = float(row.oldbalanceOrg)
        sender_new_value = float(row.newbalanceOrig)
        recipient_old_value = float(row.oldbalanceDest)
        recipient_new_value = float(row.newbalanceDest)
        amount_value = float(row.amount)
        if not all(
            math.isfinite(value)
            for value in (
                sender_old_value,
                sender_new_value,
                recipient_old_value,
                recipient_new_value,
                amount_value,
            )
        ):
            raise ValueError(
                f"Non-finite balance or amount at event_sequence "
                f"{row.event_sequence}."
            )
        if any(
            value < 0
            for value in (
                sender_old_value,
                sender_new_value,
                recipient_old_value,
                recipient_new_value,
            )
        ):
            raise ValueError(
                f"Negative balance at event_sequence {row.event_sequence}."
            )
        if amount_value <= 0:
            raise ValueError(
                f"Transaction amount must be positive at event_sequence "
                f"{row.event_sequence}."
            )

        sender_old = round(sender_old_value, 2)
        sender_new = round(sender_new_value, 2)
        recipient_old = round(recipient_old_value, 2)
        recipient_new = round(recipient_new_value, 2)
        amount = round(amount_value, 2)

        if not all(
            math.isclose(value, round(value, 2), rel_tol=0.0, abs_tol=1e-9)
            for value in (
                sender_old_value,
                sender_new_value,
                recipient_old_value,
                recipient_new_value,
                amount_value,
            )
        ):
            raise ValueError(
                f"Balances and amount must use cent precision at "
                f"event_sequence {row.event_sequence}."
            )

        if sender_old < 0 or recipient_old < 0:
            raise ValueError(
                f"Negative opening balance at event_sequence "
                f"{row.event_sequence}."
            )

        if row.nameOrig in balances:
            if round(balances[row.nameOrig], 2) != sender_old:
                raise ValueError(
                    f"Sender balance discontinuity for {row.nameOrig} "
                    f"at event_sequence {row.event_sequence}."
                )
        else:
            balances[row.nameOrig] = sender_old

        if row.nameDest in balances:
            if round(balances[row.nameDest], 2) != recipient_old:
                raise ValueError(
                    f"Recipient balance discontinuity for {row.nameDest} "
                    f"at event_sequence {row.event_sequence}."
                )
        else:
            balances[row.nameDest] = recipient_old

        if round(sender_old - amount, 2) != sender_new:
            raise ValueError(
                f"Sender balance arithmetic mismatch at event_sequence "
                f"{row.event_sequence}."
            )

        if round(recipient_old + amount, 2) != recipient_new:
            raise ValueError(
                f"Recipient balance arithmetic mismatch at event_sequence "
                f"{row.event_sequence}."
            )
        if sender_new < 0 or recipient_new < 0:
            raise ValueError(
                f"Negative closing balance at event_sequence "
                f"{row.event_sequence}."
            )

        balances[row.nameOrig] = sender_new
        balances[row.nameDest] = recipient_new

    return balances


# ---------------------------------------------------------
# EVENT CREATION
# ---------------------------------------------------------

def create_event(
    account,
    recipient,
    step,
    transaction_type,
    amount,
    scenario,
    event_order,
    is_ato,
    account_compromised,
    requires_unfamiliar_recipient=False,
):
    """Create a scenario event before balance processing."""

    return {
        "step": step,
        "type": transaction_type,
        "amount": round(float(amount), 2),
        "nameOrig": account,
        "nameDest": recipient,
        "isATO": is_ato,
        "ato_scenario": scenario,
        "dataset_source": "synthetic",
        "account_compromised": int(account_compromised),
        "_event_order": event_order,
        "_requires_unfamiliar_recipient": requires_unfamiliar_recipient,
    }


# ---------------------------------------------------------
# ATO SCENARIO GENERATION
# ---------------------------------------------------------

def sample_recipient(
    transaction_type,
    account,
    customer_accounts,
    merchant_accounts,
    rng,
    excluded_recipients=None,
):
    """Sample a recipient using the measured type-specific class rate."""

    excluded_recipients = excluded_recipients or set()
    merchant_probability = MERCHANT_RECIPIENT_PROBABILITIES[
        transaction_type
    ]

    if rng.random() < merchant_probability:
        candidates = [
            recipient
            for recipient in merchant_accounts
            if recipient != account
            and recipient not in excluded_recipients
        ]
        recipient_class = "merchant"
    else:
        candidates = [
            recipient
            for recipient in customer_accounts
            if recipient != account
            and recipient not in excluded_recipients
        ]
        recipient_class = "customer"

    if not candidates:
        raise ValueError(
            f"No eligible {recipient_class} recipient for {account} "
            f"and transaction type {transaction_type}."
        )

    return rng.choice(candidates)


def assign_ato_start_steps(scenario_groups, rng):
    """Spread each scenario cohort across the configured onset range."""

    start_step_count = ATO_START_MAX_STEP - ATO_START_MIN_STEP + 1
    start_steps_by_account = {}

    for accounts in scenario_groups.values():
        start_steps = [
            ATO_START_MIN_STEP + index % start_step_count
            for index in range(len(accounts))
        ]
        rng.shuffle(start_steps)

        for account, start_step in zip(accounts, start_steps):
            start_steps_by_account[account] = start_step

    return start_steps_by_account


def build_ato_scenario_groups(compromised_accounts):
    """Keep the existing 25-account allocation for each ATO scenario."""

    compromised_accounts = sorted(compromised_accounts)
    if len(compromised_accounts) != ATO_ACCOUNTS_PER_SCENARIO * 4:
        raise ValueError("Expected exactly 100 compromised accounts.")

    return {
        "velocity_burst": compromised_accounts[0:25],
        "amount_deviation": compromised_accounts[25:50],
        "unfamiliar_recipient": compromised_accounts[50:75],
        "transaction_type_deviation": compromised_accounts[75:100],
    }


def generate_ato_events(
    compromised_accounts,
    account_histories,
    merchant_accounts,
    customer_accounts=None,
    rng=None,
    ato_start_steps=None,
):
    """Generate four controlled ATO behavioural scenarios."""

    rng = _get_rng(rng)
    customer_accounts = customer_accounts or sorted(account_histories)

    events = []

    event_order = 0

    scenario_groups = build_ato_scenario_groups(compromised_accounts)

    if ato_start_steps is None:
        ato_start_steps = assign_ato_start_steps(
            scenario_groups,
            rng,
        )

    for scenario, accounts in scenario_groups.items():

        for account in accounts:

            account_history = account_histories[account]

            # ---------------------------------------------
            # 1. VELOCITY BURST
            # ---------------------------------------------

            if scenario == "velocity_burst":

                recipient = sample_recipient(
                    "TRANSFER",
                    account,
                    customer_accounts,
                    merchant_accounts,
                    rng,
                )

                for _ in range(VELOCITY_TRANSACTION_COUNT):

                    event_order += 1

                    events.append(
                        create_event(
                            account=account,
                            recipient=recipient,
                            step=ato_start_steps[account],
                            transaction_type="TRANSFER",
                            amount=VELOCITY_TRANSACTION_AMOUNT,
                            scenario="ato_velocity_burst",
                            event_order=event_order,
                            is_ato=1,
                            account_compromised=True,
                        )
                    )

            # ---------------------------------------------
            # 2. AMOUNT DEVIATION
            # ---------------------------------------------

            elif scenario == "amount_deviation":

                median_amount = account_history["median_amount"]

                requested_amount = math.ceil(
                    median_amount
                    * AMOUNT_DEVIATION_MULTIPLIER
                    * 100
                ) / 100

                if requested_amount > MAX_AMOUNT_DEVIATION:
                    raise ValueError(
                        f"Requested amount deviation exceeds "
                        f"the configured maximum for {account}: "
                        f"{requested_amount:.2f}"
                    )

                for index in range(AMOUNT_DEVIATION_TRANSACTION_COUNT):

                    event_order += 1

                    recipient = sample_recipient(
                        "TRANSFER",
                        account,
                        customer_accounts,
                        merchant_accounts,
                        rng,
                    )

                    events.append(
                        create_event(
                            account=account,
                            recipient=recipient,
                            step=ato_start_steps[account] + index,
                            transaction_type="TRANSFER",
                            amount=requested_amount,
                            scenario="ato_amount_deviation",
                            event_order=event_order,
                            is_ato=1,
                            account_compromised=True,
                        )
                    )

            # ---------------------------------------------
            # 3. UNFAMILIAR RECIPIENT
            # ---------------------------------------------

            elif scenario == "unfamiliar_recipient":

                for index in range(
                    UNFAMILIAR_RECIPIENT_TRANSACTION_COUNT
                ):

                    event_order += 1

                    events.append(
                        create_event(
                            account=account,
                            recipient=None,
                            step=ato_start_steps[account] + index,
                            transaction_type="TRANSFER",
                            amount=ATO_STANDARD_TRANSACTION_AMOUNT,
                            scenario="ato_unfamiliar_recipient",
                            event_order=event_order,
                            is_ato=1,
                            account_compromised=True,
                            requires_unfamiliar_recipient=True,
                        )
                    )

            # ---------------------------------------------
            # 4. TRANSACTION-TYPE DEVIATION
            # ---------------------------------------------

            elif scenario == "transaction_type_deviation":

                unusual_type = min(
                    TRANSACTION_TYPES,
                    key=lambda transaction_type: (
                        account_history["type_counts"].get(
                            transaction_type,
                            0,
                        ),
                        transaction_type,
                    ),
                )

                for index in range(TYPE_DEVIATION_TRANSACTION_COUNT):

                    event_order += 1

                    recipient = sample_recipient(
                        unusual_type,
                        account,
                        customer_accounts,
                        merchant_accounts,
                        rng,
                    )

                    events.append(
                        create_event(
                            account=account,
                            recipient=recipient,
                            step=ato_start_steps[account] + index,
                            transaction_type=unusual_type,
                            amount=ATO_STANDARD_TRANSACTION_AMOUNT,
                            scenario="ato_transaction_type_deviation",
                            event_order=event_order,
                            is_ato=1,
                            account_compromised=True,
                        )
                    )

    return events, scenario_groups


# ---------------------------------------------------------
# LEGITIMATE LOOKALIKE GENERATION
# ---------------------------------------------------------

def generate_legitimate_events(
    legitimate_accounts,
    account_histories,
    merchant_accounts,
    customer_accounts=None,
    rng=None,
):
    """Generate legitimate transactions that resemble suspicious activity."""

    rng = _get_rng(rng)
    customer_accounts = customer_accounts or sorted(account_histories)

    events = []

    event_order = 100_000

    legitimate_accounts = sorted(legitimate_accounts)

    if len(legitimate_accounts) != 40:
        raise ValueError(
            "Expected exactly 40 legitimate comparison accounts."
        )

    scenario_groups = {
        "legitimate_velocity": legitimate_accounts[0:10],
        "legitimate_large_amount": legitimate_accounts[10:20],
        "legitimate_new_recipients": legitimate_accounts[20:30],
        "legitimate_type_variation": legitimate_accounts[30:40],
    }

    for scenario, accounts in scenario_groups.items():

        for account in accounts:

            account_history = account_histories[account]

            # ---------------------------------------------
            # 1. LEGITIMATE VELOCITY
            # ---------------------------------------------

            if scenario == "legitimate_velocity":

                recipient = sample_recipient(
                    "PAYMENT",
                    account,
                    customer_accounts,
                    merchant_accounts,
                    rng,
                )

                for _ in range(3):

                    event_order += 1

                    events.append(
                        create_event(
                            account,
                            recipient,
                            FIRST_POST_HISTORY_STEP,
                            "PAYMENT",
                            LEGITIMATE_TRANSACTION_AMOUNT,
                            "legitimate_velocity",
                            event_order,
                            is_ato=0,
                            account_compromised=False,
                        )
                    )

            # ---------------------------------------------
            # 2. LEGITIMATE LARGE AMOUNT
            # ---------------------------------------------

            elif scenario == "legitimate_large_amount":

                requested_amount = min(
                    account_history["median_amount"] * 2.0,
                    MAX_LEGITIMATE_LARGE_AMOUNT,
                )

                event_order += 1

                events.append(
                    create_event(
                        account,
                        sample_recipient(
                            "TRANSFER",
                            account,
                            customer_accounts,
                            merchant_accounts,
                            rng,
                        ),
                        FIRST_POST_HISTORY_STEP,
                        "TRANSFER",
                        requested_amount,
                        "legitimate_large_amount",
                        event_order,
                        is_ato=0,
                        account_compromised=False,
                    )
                )

            # ---------------------------------------------
            # 3. LEGITIMATE NEW RECIPIENTS
            # ---------------------------------------------

            elif scenario == "legitimate_new_recipients":

                for index in range(3):

                    event_order += 1

                    events.append(
                        create_event(
                            account,
                            None,
                            FIRST_POST_HISTORY_STEP + index,
                            "PAYMENT",
                            LEGITIMATE_TRANSACTION_AMOUNT,
                            "legitimate_new_recipients",
                            event_order,
                            is_ato=0,
                            account_compromised=False,
                            requires_unfamiliar_recipient=True,
                        )
                    )

            # ---------------------------------------------
            # 4. LEGITIMATE TYPE VARIATION
            # ---------------------------------------------

            elif scenario == "legitimate_type_variation":

                used_types = account_history["type_counts"]

                alternate_types = [
                    transaction_type
                    for transaction_type in TRANSACTION_TYPES
                    if used_types.get(transaction_type, 0) == 0
                ]

                if alternate_types:

                    selected_type = alternate_types[0]

                else:

                    selected_type = min(
                        TRANSACTION_TYPES,
                        key=lambda transaction_type: (
                            used_types.get(transaction_type, 0),
                            transaction_type,
                        ),
                    )

                event_order += 1

                events.append(
                    create_event(
                        account,
                        sample_recipient(
                            selected_type,
                            account,
                            customer_accounts,
                            merchant_accounts,
                            rng,
                        ),
                        FIRST_POST_HISTORY_STEP,
                        selected_type,
                        LEGITIMATE_TRANSACTION_AMOUNT,
                        "legitimate_type_variation",
                        event_order,
                        is_ato=0,
                        account_compromised=False,
                    )
                )

    return events, scenario_groups


# ---------------------------------------------------------
# ORDINARY ACTIVE-PERIOD BACKGROUND
# ---------------------------------------------------------

def generate_background_events(
    customer_accounts,
    merchant_accounts,
    account_histories,
    compromised_accounts,
    ato_start_steps,
    rng=None,
):
    """Generate ordinary activity at each sender's observed history rate."""

    rng = _get_rng(rng)
    compromised_accounts = set(compromised_accounts)
    missing_onsets = compromised_accounts - set(ato_start_steps)
    if missing_onsets:
        raise ValueError(
            "Missing ATO onset steps for compromised accounts: "
            f"{sorted(missing_onsets)[:5]}"
        )
    events = []
    event_order = 0

    for account in sorted(customer_accounts):
        account_history = account_histories[account]
        history_rate = (
            len(account_history["transactions"])
            / NORMAL_HISTORY_HOURS
        )
        ato_start = ato_start_steps.get(account)

        for step in range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1):
            if (
                account in compromised_accounts
                and ato_start is not None
                and step >= ato_start
            ):
                continue

            if rng.random() >= history_rate:
                continue

            transaction_type = rng.choices(
                TRANSACTION_TYPES,
                weights=TRANSACTION_TYPE_PROBABILITIES,
                k=1,
            )[0]
            recipient = sample_recipient(
                transaction_type,
                account,
                customer_accounts,
                merchant_accounts,
                rng,
            )
            amount = rng.lognormvariate(
                math.log(max(account_history["median_amount"], 1.0)),
                NORMAL_AMOUNT_SIGMA,
            )
            amount = round(
                min(
                    max(amount, MIN_TRANSACTION_AMOUNT),
                    MAX_TRANSACTION_AMOUNT,
                ),
                2,
            )
            event_order += 1
            events.append(
                create_event(
                    account=account,
                    recipient=recipient,
                    step=step,
                    transaction_type=transaction_type,
                    amount=amount,
                    scenario="background_activity",
                    event_order=event_order,
                    is_ato=0,
                    account_compromised=(
                        account in compromised_accounts
                    ),
                )
            )

    return events


def validate_balance_capacity(
    balances,
    account_histories,
    ato_groups,
    legitimate_groups,
    ato_start_steps,
):
    """Reserve worst-case active-period outflow against actual balances.

    The background generator emits at most one transaction per customer
    and active step, each capped by MAX_TRANSACTION_AMOUNT. No future
    recipient inflows are counted, making this a conservative check.
    """

    scenario_by_account = {}
    for group_name, accounts in ato_groups.items():
        scenario_label = f"ato_{group_name}"
        for account in accounts:
            scenario_by_account[account] = scenario_label

    ato_accounts = {
        account
        for accounts in ato_groups.values()
        for account in accounts
    }
    if set(ato_start_steps) != ato_accounts:
        raise ValueError(
            "ATO onset assignments must cover exactly the ATO accounts."
        )

    for scenario_label, accounts in legitimate_groups.items():
        for account in accounts:
            if account in scenario_by_account:
                raise ValueError(
                    f"{account} cannot belong to both an ATO and "
                    "legitimate scenario."
                )
            scenario_by_account[account] = scenario_label

    active_step_count = ACTIVE_PERIOD_END - ACTIVE_PERIOD_START + 1
    required_balances = {}

    for account in account_histories:
        scenario_label = scenario_by_account.get(account)

        if scenario_label in EXPECTED_ATO_SCENARIO_COUNTS:
            if account not in ato_start_steps:
                raise ValueError(
                    f"Missing ATO onset for capacity check: {account}."
                )
            if not (
                ATO_START_MIN_STEP
                <= ato_start_steps[account]
                <= ATO_START_MAX_STEP
            ):
                raise ValueError(
                    f"ATO onset for {account} is outside the configured "
                    "start range."
                )
            background_steps = (
                ato_start_steps[account] - ACTIVE_PERIOD_START
            )
        else:
            background_steps = active_step_count

        if background_steps < 0:
            raise ValueError(
                f"Invalid background period for {account}: "
                f"{background_steps} steps."
            )

        required_balance = (
            background_steps * MAX_TRANSACTION_AMOUNT
            + MAX_SCENARIO_SPENDING.get(scenario_label, 0)
        )
        required_balances[account] = required_balance

        if account not in balances:
            raise ValueError(
                f"Missing post-history balance for {account}."
            )

        actual_balance = round(float(balances[account]), 2)
        if actual_balance < round(required_balance, 2):
            raise ValueError(
                f"Insufficient post-history capacity for {account}: "
                f"{actual_balance:.2f} available, "
                f"{required_balance:.2f} required for the worst-case "
                "background and scenario outflow."
            )

    return required_balances


def assign_event_sequences(
    events,
    account_histories,
    customer_accounts,
    merchant_accounts,
    first_sequence,
    rng=None,
):
    """Randomize same-step ties, resolve unfamiliar recipients, and sequence."""

    rng = _get_rng(rng)
    if not isinstance(first_sequence, Integral) or isinstance(
        first_sequence,
        bool,
    ):
        raise ValueError("first_sequence must be a positive integer.")
    first_sequence = int(first_sequence)
    if first_sequence < 1:
        raise ValueError("first_sequence must be a positive integer.")

    events_by_step = {}

    for event in events:
        step = int(event["step"])
        if not ACTIVE_PERIOD_START <= step <= ACTIVE_PERIOD_END:
            raise ValueError(
                f"Scenario event step {step} is outside the configured "
                f"active period."
            )
        if event["isATO"] not in (0, 1):
            raise ValueError(
                f"Invalid isATO label for event at step {step}."
            )
        events_by_step.setdefault(step, []).append(event)

    # Shuffle each step without using labels or scenario types as sort keys.
    scheduled_events = []
    for step in sorted(events_by_step):
        same_step_events = events_by_step[step]
        rng.shuffle(same_step_events)
        scheduled_events.extend(same_step_events)

    seen_recipients = {
        account: set(details["recipients"])
        for account, details in account_histories.items()
    }

    for event_sequence, event in enumerate(
        scheduled_events,
        start=first_sequence,
    ):
        account = event["nameOrig"]
        already_seen = seen_recipients.setdefault(account, set())

        if event["_requires_unfamiliar_recipient"]:
            recipient = sample_recipient(
                event["type"],
                account,
                customer_accounts,
                merchant_accounts,
                rng,
                excluded_recipients=already_seen,
            )
            event["nameDest"] = recipient
            if recipient in already_seen:
                raise ValueError(
                    f"Unfamiliar-recipient constraint failed for "
                    f"{account} at step {event['step']}."
                )

        if event["nameDest"] is None:
            raise ValueError(
                f"Recipient was not assigned for {account} at "
                f"step {event['step']}."
            )
        if account == event["nameDest"]:
            raise ValueError(
                f"Self-transfer is not allowed for {account} at "
                f"step {event['step']}."
            )

        already_seen.add(event["nameDest"])
        event["event_sequence"] = event_sequence
        event["_event_order"] = event_sequence
        del event["_requires_unfamiliar_recipient"]

    return scheduled_events


# ---------------------------------------------------------
# PROCESS EVENTS
# ---------------------------------------------------------

def process_events(events, balances):
    """
    Process scenario events in a deterministic chronological order.

    The event order is retained in the output so balance continuity
    can be validated against the exact order used for processing.
    """

    for account, balance in balances.items():
        balance_value = float(balance)
        if not math.isfinite(balance_value) or balance_value < 0:
            raise ValueError(
                f"Opening balance for {account} must be finite and "
                "nonnegative."
            )
        rounded_balance = round(balance_value, 2)
        if not math.isclose(
            balance_value,
            rounded_balance,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Opening balance for {account} must be rounded to cents."
            )
        balances[account] = rounded_balance

    processed_rows = []

    events = sorted(
        events,
        key=lambda event: (
            event["step"],
            event["event_sequence"],
        ),
    )

    event_sequences = [event["event_sequence"] for event in events]
    if any(
        isinstance(sequence, bool)
        or not isinstance(sequence, Integral)
        or sequence < 1
        for sequence in event_sequences
    ):
        raise ValueError(
            "Scenario event_sequence values must be positive integers."
        )
    if len(event_sequences) != len(set(event_sequences)):
        raise ValueError("Scenario event_sequence values must be unique.")

    for event in events:

        account = event["nameOrig"]
        recipient = event["nameDest"]
        amount_value = float(event["amount"])
        if not math.isfinite(amount_value) or amount_value <= 0:
            raise ValueError(
                f"Invalid transaction amount for {account} at "
                f"step {event['step']}."
            )
        amount = round(amount_value, 2)
        if not math.isclose(
            amount_value,
            amount,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Transaction amount for {account} must be rounded to cents."
            )

        if account == recipient:
            raise ValueError(
                f"Self-transfer is not allowed for {account} at "
                f"step {event['step']}."
            )

        if account not in balances:
            raise ValueError(
                f"Missing sender balance for {account}."
            )

        if recipient not in balances:
            balances[recipient] = 0.0

        sender_old_balance = round(balances[account], 2)
        recipient_old_balance = round(balances[recipient], 2)

        if amount > sender_old_balance:
            raise ValueError(
                f"Insufficient balance for {account} "
                f"in {event['ato_scenario']}: "
                f"needs {amount:.2f}, "
                f"available {sender_old_balance:.2f}."
            )

        sender_new_balance = round(sender_old_balance - amount, 2)
        recipient_new_balance = round(recipient_old_balance + amount, 2)

        if sender_new_balance < 0:
            raise ValueError(
                f"Negative sender balance for {account}."
            )
        if recipient_new_balance < 0:
            raise ValueError(
                f"Negative recipient balance for {recipient}."
            )

        balances[account] = sender_new_balance
        balances[recipient] = recipient_new_balance

        processed_rows.append(
            {
                "step": event["step"],
                "event_sequence": event["event_sequence"],
                "type": event["type"],
                "amount": round(amount, 2),
                "nameOrig": account,
                "oldbalanceOrg": round(sender_old_balance, 2),
                "newbalanceOrig": round(sender_new_balance, 2),
                "nameDest": recipient,
                "oldbalanceDest": round(recipient_old_balance, 2),
                "newbalanceDest": round(recipient_new_balance, 2),
                "isFraud": None,
                "isFlaggedFraud": None,
                "isATO": event["isATO"],
                "ato_scenario": event["ato_scenario"],
                "dataset_source": event["dataset_source"],
                "account_compromised": event["account_compromised"],
            }
        )

    return pd.DataFrame(processed_rows)


# ---------------------------------------------------------
# FINAL DATASET ORDERING
# ---------------------------------------------------------

def combine_and_order_history(history, scenario_df):
    """
    Combine history and scenarios without destroying event order.

    Balance processing and export use the same (step, event_sequence) order.
    """

    combined = pd.concat(
        [history, scenario_df],
        ignore_index=True,
    )

    combined = combined.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).reset_index(drop=True)

    if combined["event_sequence"].duplicated().any():
        raise ValueError(
            "Combined dataset contains duplicate event_sequence values."
        )
    if not pd.api.types.is_integer_dtype(combined["event_sequence"]):
        raise ValueError(
            "Combined event_sequence values must be integers."
        )
    if combined["event_sequence"].le(0).any():
        raise ValueError(
            "Combined event_sequence values must be positive."
        )
    if combined["event_sequence"].tolist() != list(
        range(1, len(combined) + 1)
    ):
        raise ValueError(
            "Combined dataset event_sequence values must be contiguous "
            "with no gaps."
        )

    return combined


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

def write_summary(
    combined,
    scenario_df,
    ato_groups,
    legitimate_groups,
):
    """Write a summary of the generated dataset."""

    normal_count = int(
        (combined["ato_scenario"] == "normal_history").sum()
    )

    ato_count = int(
        (scenario_df["isATO"] == 1).sum()
    )

    legitimate_count = int(
        scenario_df["ato_scenario"].isin(
            EXPECTED_LEGITIMATE_SCENARIO_COUNTS
        ).sum()
    )
    background_count = int(
        (scenario_df["ato_scenario"] == "background_activity").sum()
    )

    lines = [
        "===== TRUSTFLOW SYNTHETIC ATO SUMMARY =====",
        "",
        f"Total transactions: {len(combined):,}",
        f"Normal history transactions: {normal_count:,}",
        f"Post-history scenario transactions: {len(scenario_df):,}",
        f"Ordinary background transactions: {background_count:,}",
        f"ATO transactions: {ato_count:,}",
        f"Legitimate lookalike transactions: {legitimate_count:,}",
        "",
        "ATO scenario account groups:",
    ]

    for scenario, accounts in ato_groups.items():
        lines.append(f"{scenario}: {len(accounts)} accounts")

    lines.extend(
        [
            "",
            "Legitimate scenario account groups:",
        ]
    )

    for scenario, accounts in legitimate_groups.items():
        lines.append(f"{scenario}: {len(accounts)} accounts")

    lines.extend(
        [
            "",
            "Scenario transaction distribution:",
        ]
    )

    for scenario, count in scenario_df[
        "ato_scenario"
    ].value_counts().items():
        lines.append(f"{scenario}: {count}")

    summary_text = "\n".join(lines)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    print("\n" + summary_text)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    SYNTHETIC_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = random.Random(RANDOM_SEED)

    print("Loading normal account histories...")

    history = load_normal_history()

    print("Building account histories...")

    account_histories = build_account_histories(history)

    compromised_accounts = set(
        history.loc[
            history["account_compromised"] == 1,
            "nameOrig",
        ].unique()
    )

    non_compromised_accounts = sorted(
        set(history["nameOrig"].unique())
        - compromised_accounts
    )

    if len(compromised_accounts) != (
        ATO_ACCOUNTS_PER_SCENARIO * 4
    ):
        raise ValueError(
            "Expected exactly 100 compromised accounts."
        )

    if len(non_compromised_accounts) < (
        LEGITIMATE_ACCOUNTS_PER_SCENARIO * 4
    ):
        raise ValueError(
            "At least 40 non-compromised accounts are required."
        )

    legitimate_accounts = rng.sample(
        non_compromised_accounts,
        LEGITIMATE_ACCOUNTS_PER_SCENARIO * 4,
    )

    customer_accounts = sorted(history["nameOrig"].unique())
    merchant_accounts = [
        f"M{index:05d}"
        for index in range(1, MERCHANT_COUNT + 1)
    ]

    ato_groups = build_ato_scenario_groups(compromised_accounts)
    ato_start_steps = assign_ato_start_steps(ato_groups, rng)

    print("Generating ATO events...")

    ato_events, ato_groups = generate_ato_events(
        compromised_accounts,
        account_histories,
        merchant_accounts,
        customer_accounts=customer_accounts,
        rng=rng,
        ato_start_steps=ato_start_steps,
    )

    print("Generating legitimate lookalike events...")

    legitimate_events, legitimate_groups = (
        generate_legitimate_events(
            legitimate_accounts,
            account_histories,
            merchant_accounts,
            customer_accounts=customer_accounts,
            rng=rng,
        )
    )

    print("Generating ordinary active-period background...")

    background_events = generate_background_events(
        customer_accounts,
        merchant_accounts,
        account_histories,
        compromised_accounts,
        ato_start_steps,
        rng=rng,
    )

    all_events = ato_events + legitimate_events + background_events

    print(f"Planned ATO events: {len(ato_events):,}")
    print(f"Planned legitimate events: {len(legitimate_events):,}")
    print(f"Planned background events: {len(background_events):,}")

    print("Reconstructing latest account balances...")

    balances = reconstruct_balances(history)

    print("Checking worst-case balance capacity...")

    validate_balance_capacity(
        balances,
        account_histories,
        ato_groups,
        legitimate_groups,
        ato_start_steps,
    )

    print("Scheduling all active-period events...")

    scheduled_events = assign_event_sequences(
        all_events,
        account_histories,
        customer_accounts,
        merchant_accounts,
        first_sequence=int(history["event_sequence"].max()) + 1,
        rng=rng,
    )

    print("Processing events in unified sequence...")

    scenario_df = process_events(
        scheduled_events,
        balances,
    )

    scenario_counts = scenario_df["ato_scenario"].value_counts().to_dict()
    for scenario, expected_count in EXPECTED_ATO_SCENARIO_COUNTS.items():
        if scenario_counts.get(scenario, 0) != expected_count:
            raise ValueError(
                f"Unexpected count for {scenario}: "
                f"{scenario_counts.get(scenario, 0)}."
            )

    for scenario, expected_count in (
        EXPECTED_LEGITIMATE_SCENARIO_COUNTS.items()
    ):
        if scenario_counts.get(scenario, 0) != expected_count:
            raise ValueError(
                f"Unexpected count for {scenario}: "
                f"{scenario_counts.get(scenario, 0)}."
            )

    expected_scenarios = (
        set(EXPECTED_ATO_SCENARIO_COUNTS)
        | set(EXPECTED_LEGITIMATE_SCENARIO_COUNTS)
        | {"background_activity"}
    )
    unknown_scenarios = set(scenario_counts) - expected_scenarios
    if unknown_scenarios:
        raise ValueError(
            f"Unexpected active-period scenarios: "
            f"{sorted(unknown_scenarios)}."
        )

    ato_mask = scenario_df["ato_scenario"].isin(
        EXPECTED_ATO_SCENARIO_COUNTS
    )
    if scenario_df.loc[ato_mask, "isATO"].ne(1).any():
        raise ValueError("Only malicious ATO scenario events may have isATO=1.")

    if int(scenario_df["isATO"].sum()) != EXPECTED_ATO_TRANSACTIONS:
        raise ValueError(
            "Generated ATO count does not match the plan."
        )
    if int(ato_mask.sum()) != EXPECTED_ATO_TRANSACTIONS:
        raise ValueError("ATO scenario row count does not match the plan.")

    expected_lookalike_scenarios = set(
        EXPECTED_LEGITIMATE_SCENARIO_COUNTS
    )
    lookalike_mask = scenario_df["ato_scenario"].isin(
        expected_lookalike_scenarios
    )
    if int(lookalike_mask.sum()) != EXPECTED_LEGITIMATE_TRANSACTIONS:
        raise ValueError(
            "Generated legitimate transaction count does not match the plan."
        )

    if scenario_df.loc[lookalike_mask, "isATO"].ne(0).any():
        raise ValueError("Legitimate lookalikes must have isATO=0.")
    if scenario_df.loc[lookalike_mask, "account_compromised"].ne(0).any():
        raise ValueError(
            "Legitimate lookalike accounts must not be compromised."
        )

    background_mask = scenario_df["ato_scenario"].eq(
        "background_activity"
    )
    if not background_mask.any():
        raise ValueError("No ordinary active-period background was generated.")
    if scenario_df.loc[background_mask, "isATO"].ne(0).any():
        raise ValueError("Ordinary background events must have isATO=0.")

    if scenario_df.loc[background_mask, "account_compromised"].ne(
        scenario_df.loc[background_mask, "nameOrig"].isin(
            compromised_accounts
        ).astype(int)
    ).any():
        raise ValueError(
            "Background account_compromised metadata is inconsistent."
        )

    ato_start_by_account = (
        scenario_df.loc[ato_mask]
        .groupby("nameOrig")["step"]
        .min()
    )
    if len(ato_start_by_account) != ATO_ACCOUNTS_PER_SCENARIO * 4:
        raise ValueError("ATO activity must use exactly 100 compromised accounts.")
    if scenario_df.loc[ato_mask, "account_compromised"].ne(1).any():
        raise ValueError("ATO scenario accounts must be marked compromised.")
    if not ato_start_by_account.between(
        ATO_START_MIN_STEP,
        ATO_START_MAX_STEP,
    ).all():
        raise ValueError("An ATO start falls outside steps 169–187.")
    if scenario_df.loc[ato_mask, "step"].max() > ACTIVE_PERIOD_END:
        raise ValueError("An ATO scenario exceeds step 192.")

    if (
        scenario_df["isFraud"].notna().any()
        or scenario_df["isFlaggedFraud"].notna().any()
    ):
        raise ValueError(
            "isFraud and isFlaggedFraud must remain null for synthetic events."
        )

    for step in range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1):
        step_events = scenario_df.loc[scenario_df["step"] == step]
        if not step_events["isATO"].eq(1).any():
            raise ValueError(
                f"Active step {step} has no ATO-positive transactions."
            )
        if not step_events["isATO"].eq(0).any():
            raise ValueError(
                f"Active step {step} has no ATO-negative transactions."
            )

    compromised_background = scenario_df.loc[
        background_mask
        & scenario_df["nameOrig"].isin(compromised_accounts)
    ]
    for row in compromised_background.itertuples(index=False):
        if row.step >= ato_start_steps[row.nameOrig]:
            raise ValueError(
                f"Background activity continued after ATO onset for "
                f"{row.nameOrig}."
            )

    print("Combining transactions while preserving event order...")

    combined = combine_and_order_history(
        history,
        scenario_df,
    )

    if (
        combined["isFraud"].notna().any()
        or combined["isFlaggedFraud"].notna().any()
    ):
        raise ValueError(
            "isFraud and isFlaggedFraud must remain null in the dataset."
        )

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    write_summary(
        combined,
        scenario_df,
        ato_groups,
        legitimate_groups,
    )

    print(f"\nSaved synthetic dataset to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
