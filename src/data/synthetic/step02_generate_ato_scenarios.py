# Purpose: Generate ATO, legitimate lookalike, and ordinary active-period events.
# Inputs: data/synthetic/normal_account_histories.csv and shared config constants.
# Outputs: data/synthetic/synthetic_ato_transactions.csv and synthetic_ato_summary.txt.
# How to run: python -m src.data.synthetic.step02_generate_ato_scenarios
# Used by: validate_ato_dataset.py and the feature-building steps.

"""Generate controlled ATO scenarios and legitimate lookalike activity."""

# Import math for lognormal amounts, rounding, and finite-value checks.
import math
# Import random for seeded scenario sampling.
import random
# Import Integral so sequence values can be type-checked.
from numbers import Integral
# Import argparse and Path for the input and output options.
import argparse
from pathlib import Path

# Import pandas to load history and build the combined dataset.
import pandas as pd

# Import shared scenario settings from config.py.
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

# First active-period step; scenario rows must start here or later.
FIRST_POST_HISTORY_STEP = ACTIVE_PERIOD_START

# Four malicious scenarios share the 100 compromised accounts evenly.
ATO_ACCOUNTS_PER_SCENARIO = 25

# Burst size used by the velocity scenario and checked by the validator.
VELOCITY_TRANSACTION_COUNT = 12

# Number of transfers in each amount-deviation scenario.
AMOUNT_DEVIATION_TRANSACTION_COUNT = 5

# Minimum ratio to the sender's historical median amount; why 2.5 was chosen is not recorded.
AMOUNT_DEVIATION_MULTIPLIER = 2.5

# Hard cap for amount-deviation transfers; why 125,000 was chosen is not recorded.
MAX_AMOUNT_DEVIATION = 125_000

# Number of transfers in each unfamiliar-recipient scenario.
UNFAMILIAR_RECIPIENT_TRANSACTION_COUNT = 6

# Number of transfers in each type-deviation scenario.
TYPE_DEVIATION_TRANSACTION_COUNT = 6

# Legitimate accounts per lookalike scenario; four scenarios use 40 accounts.
LEGITIMATE_ACCOUNTS_PER_SCENARIO = 10

# Fixed amount used by the velocity scenarios; why 5,000 was chosen is not recorded.
VELOCITY_TRANSACTION_AMOUNT = 5_000
# Fixed amount used by most ATO scenarios; why 4,000 was chosen is not recorded.
ATO_STANDARD_TRANSACTION_AMOUNT = 4_000
# Fixed amount used by most legitimate scenarios; why 2,000 was chosen is not recorded.
LEGITIMATE_TRANSACTION_AMOUNT = 2_000
# Cap for the legitimate large-amount scenario; why 75,000 was chosen is not recorded.
MAX_LEGITIMATE_LARGE_AMOUNT = 75_000

# Expected malicious transaction total; derived from the scenario constants above.
EXPECTED_ATO_TRANSACTIONS = 725
# Expected legitimate lookalike total; derived from the scenario constants above.
EXPECTED_LEGITIMATE_TRANSACTIONS = 80
# Expected transaction count for each malicious scenario.
EXPECTED_ATO_SCENARIO_COUNTS = {
    "ato_velocity_burst": 300,
    "ato_amount_deviation": 125,
    "ato_unfamiliar_recipient": 150,
    "ato_transaction_type_deviation": 150,
}
# Expected transaction count for each legitimate lookalike scenario.
EXPECTED_LEGITIMATE_SCENARIO_COUNTS = {
    "legitimate_velocity": 30,
    "legitimate_large_amount": 10,
    "legitimate_new_recipients": 30,
    "legitimate_type_variation": 10,
}
# Worst-case scenario outflow used by the balance-capacity check.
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

# Canonical combined output written by this generator.
OUTPUT_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"

# Human-readable summary written beside the dataset.
SUMMARY_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_summary.txt"


# ---------------------------------------------------------
# RANDOM SEED
# ---------------------------------------------------------

# Return a caller-owned random source, or a fresh seeded one for reproducibility.
def _get_rng(rng=None):
    """Use a caller-owned generator or a fresh seeded generator."""
    return rng if rng is not None else random.Random(RANDOM_SEED)


# ---------------------------------------------------------
# LOAD NORMAL HISTORY
# ---------------------------------------------------------

# Load the normal history and reject files that cannot support this step.
def load_normal_history(normal_input=NORMAL_HISTORY_FILE):
    """Load and validate the previously generated normal history."""

    # Read the previous generation output.
    history = pd.read_csv(normal_input)

    # Columns this generator needs from the normal-history file.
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

    # Find required columns that are absent.
    missing = required_columns - set(history.columns)

    # Stop before later checks if the schema is incomplete.
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # A history with no rows cannot supply behavioural baselines.
    if history.empty:
        raise ValueError("Normal history is empty.")

    # Reject missing values in columns used for behaviour and balances.
    if history[list(required_columns)].isnull().any().any():
        raise ValueError(
            "Normal history contains missing required values."
        )

    # Reject negative sender balances before they can fund new events.
    if (history["newbalanceOrig"] < 0).any():
        raise ValueError(
            "Normal history contains negative sender balances."
        )

    # Reject negative recipient balances before they can receive new events.
    if (history["newbalanceDest"] < 0).any():
        raise ValueError(
            "Normal history contains negative recipient balances."
        )

    # Keep normal history strictly before the active period.
    if history["step"].max() >= FIRST_POST_HISTORY_STEP:
        raise ValueError(
            "Normal history overlaps the post-history period."
        )

    # Each event needs one unique sequence value.
    if history["event_sequence"].duplicated().any():
        raise ValueError(
            "Normal history event_sequence values must be unique."
        )
    # Sequence values must be integers, not floats or strings.
    if not pd.api.types.is_integer_dtype(history["event_sequence"]):
        raise ValueError(
            "Normal history event_sequence values must be integers."
        )
    # Sequence values must be positive.
    if history["event_sequence"].le(0).any():
        raise ValueError(
            "Normal history event_sequence values must be positive."
        )
    # Sequence values must be contiguous so joins stay reliable.
    if history["event_sequence"].tolist() != list(
        range(1, len(history) + 1)
    ):
        raise ValueError(
            "Normal history event_sequence values must be contiguous "
            "with no gaps."
        )

    # Check that the file is already in balance-processing order.
    expected_order = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).index
    # Reject files that would reconstruct balances in a different order.
    if not expected_order.equals(history.index):
        raise ValueError(
            "Normal history must be exported in its balance-processing "
            "order: (step, event_sequence)."
        )

    # The input should contain only normal-history scenario rows.
    if history["ato_scenario"].ne("normal_history").any():
        raise ValueError(
            "Normal history contains unexpected scenario labels."
        )

    # Normal history must not contain ATO-positive rows.
    if history["isATO"].ne(0).any():
        raise ValueError(
            "Normal history must not contain ATO transactions."
        )

    # Return the validated history.
    return history


# ---------------------------------------------------------
# ACCOUNT HISTORY
# ---------------------------------------------------------

# Build per-account behaviour summaries used to create realistic scenarios.
def build_account_histories(history):
    """Collect each sender's historical behavioural information."""

    account_histories = {}

    # Group once so each account's history is reused by every scenario check.
    for account, group in history.groupby("nameOrig"):

        # Keep the raw rows, seen recipients, median amount, and type counts.
        account_histories[account] = {
            "transactions": group.copy(),
            "recipients": set(group["nameDest"]),
            "median_amount": float(group["amount"].median()),
            "type_counts": group["type"].value_counts().to_dict(),
        }

    # Return the per-account history map.
    return account_histories


# ---------------------------------------------------------
# ACCOUNT BALANCE RECONSTRUCTION
# ---------------------------------------------------------

# Rebuild the latest balance of every sender and recipient.
def reconstruct_balances(history):
    """
    Reconstruct the latest known balance of every account.

    The normal history is already generated chronologically.
    Preserve its existing row order when reconstructing balances.
    """

    # Start from no known balances.
    balances = {}
    # Confirm the input order matches the order used to process balances.
    expected_order = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).index
    # Stop if balance continuity cannot be trusted.
    if not expected_order.equals(history.index):
        raise ValueError(
            "Cannot reconstruct balances: normal history is not in "
            "(step, event_sequence) order."
        )

    # Walk the history in its exported processing order.
    for row in history.itertuples(index=False):

        # Self-transfers would not change balances and are invalid here.
        if row.nameOrig == row.nameDest:
            raise ValueError(
                f"Self-transfer found at event_sequence "
                f"{row.event_sequence}."
            )

        # Convert the four balance fields and amount to floats for validation.
        sender_old_value = float(row.oldbalanceOrg)
        sender_new_value = float(row.newbalanceOrig)
        recipient_old_value = float(row.oldbalanceDest)
        recipient_new_value = float(row.newbalanceDest)
        amount_value = float(row.amount)
        # Reject NaN or infinite values before doing arithmetic.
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
        # Reject negative balances before applying later events.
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
        # A non-positive transaction amount cannot be processed.
        if amount_value <= 0:
            raise ValueError(
                f"Transaction amount must be positive at event_sequence "
                f"{row.event_sequence}."
            )

        # Round every value to cents before comparing or updating balances.
        sender_old = round(sender_old_value, 2)
        sender_new = round(sender_new_value, 2)
        recipient_old = round(recipient_old_value, 2)
        recipient_new = round(recipient_new_value, 2)
        amount = round(amount_value, 2)

        # Reject inputs that were not already cent-rounded.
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

        # Recheck opening balances after rounding.
        if sender_old < 0 or recipient_old < 0:
            raise ValueError(
                f"Negative opening balance at event_sequence "
                f"{row.event_sequence}."
            )

        # Verify sender continuity when this account has appeared before.
        if row.nameOrig in balances:
            if round(balances[row.nameOrig], 2) != sender_old:
                raise ValueError(
                    f"Sender balance discontinuity for {row.nameOrig} "
                    f"at event_sequence {row.event_sequence}."
                )
        else:
            balances[row.nameOrig] = sender_old

        # Verify recipient continuity when this account has appeared before.
        if row.nameDest in balances:
            if round(balances[row.nameDest], 2) != recipient_old:
                raise ValueError(
                    f"Recipient balance discontinuity for {row.nameDest} "
                    f"at event_sequence {row.event_sequence}."
                )
        else:
            balances[row.nameDest] = recipient_old

        # Verify that the sender closing balance equals opening minus amount.
        if round(sender_old - amount, 2) != sender_new:
            raise ValueError(
                f"Sender balance arithmetic mismatch at event_sequence "
                f"{row.event_sequence}."
            )

        # Verify that the recipient closing balance equals opening plus amount.
        if round(recipient_old + amount, 2) != recipient_new:
            raise ValueError(
                f"Recipient balance arithmetic mismatch at event_sequence "
                f"{row.event_sequence}."
            )
        # Reject negative closing balances.
        if sender_new < 0 or recipient_new < 0:
            raise ValueError(
                f"Negative closing balance at event_sequence "
                f"{row.event_sequence}."
            )

        # Store the latest balances for later continuity checks.
        balances[row.nameOrig] = sender_new
        balances[row.nameDest] = recipient_new

    return balances


# ---------------------------------------------------------
# EVENT CREATION
# ---------------------------------------------------------

# Create a scenario event before any balance is changed.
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

    # Return the event payload; private fields are removed before export.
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

# Choose a recipient class using the measured type-specific merchant rate.
def sample_recipient(
    transaction_type,
    account,
    customer_accounts,
    merchant_accounts,
    rng,
    excluded_recipients=None,
):
    """Sample a recipient using the measured type-specific class rate."""

    # Treat a missing exclusion set as empty.
    excluded_recipients = excluded_recipients or set()
    # Read the measured merchant share for this transaction type.
    merchant_probability = MERCHANT_RECIPIENT_PROBABILITIES[
        transaction_type
    ]

    # Route a merchant share of events to merchant candidates.
    if rng.random() < merchant_probability:
        # Keep merchants that are not the sender or already excluded.
        candidates = [
            recipient
            for recipient in merchant_accounts
            if recipient != account
            and recipient not in excluded_recipients
        ]
        recipient_class = "merchant"
    # Otherwise route the event to customer candidates.
    else:
        candidates = [
            recipient
            for recipient in customer_accounts
            if recipient != account
            and recipient not in excluded_recipients
        ]
        recipient_class = "customer"

    # Stop clearly when no eligible recipient exists.
    if not candidates:
        raise ValueError(
            f"No eligible {recipient_class} recipient for {account} "
            f"and transaction type {transaction_type}."
        )

    # Choose one recipient from the eligible class.
    return rng.choice(candidates)


# Spread each scenario cohort across the allowed onset steps.
def assign_ato_start_steps(scenario_groups, rng):
    """Spread each scenario cohort across the configured onset range."""

    # Count how many distinct onset steps are available.
    start_step_count = ATO_START_MAX_STEP - ATO_START_MIN_STEP + 1
    # Map every compromised account to one onset step.
    start_steps_by_account = {}

    # Assign onset steps separately for each scenario cohort.
    for accounts in scenario_groups.values():
        # Cycle through the allowed steps, then shuffle the assignment.
        start_steps = [
            ATO_START_MIN_STEP + index % start_step_count
            for index in range(len(accounts))
        ]
        # Shuffle so accounts are not tied to a fixed onset position.
        rng.shuffle(start_steps)

        # Pair each account with its shuffled onset step.
        for account, start_step in zip(accounts, start_steps):
            start_steps_by_account[account] = start_step

    # Return the account-to-onset map.
    return start_steps_by_account


# Partition compromised accounts into the four ATO scenario groups.
def build_ato_scenario_groups(compromised_accounts):
    """Keep the existing 25-account allocation for each ATO scenario."""

    # Sort first so the partition is deterministic.
    compromised_accounts = sorted(compromised_accounts)
    # The scenario design expects exactly four groups of 25 accounts.
    if len(compromised_accounts) != ATO_ACCOUNTS_PER_SCENARIO * 4:
        raise ValueError("Expected exactly 100 compromised accounts.")

    # Return fixed-size, non-overlapping account groups.
    return {
        "velocity_burst": compromised_accounts[0:25],
        "amount_deviation": compromised_accounts[25:50],
        "unfamiliar_recipient": compromised_accounts[50:75],
        "transaction_type_deviation": compromised_accounts[75:100],
    }


# Generate the four malicious ATO scenarios.
def generate_ato_events(
    compromised_accounts,
    account_histories,
    merchant_accounts,
    customer_accounts=None,
    rng=None,
    ato_start_steps=None,
):
    """Generate four controlled ATO behavioural scenarios."""

    # Resolve the random source before generating events.
    rng = _get_rng(rng)
    # Default to all history senders when no separate customer list is supplied.
    customer_accounts = customer_accounts or sorted(account_histories)

    # Collect all scenario events before scheduling.
    events = []

    # Give events a temporary order before sequence assignment.
    event_order = 0

    # Build the four account groups used by the scenario branches.
    scenario_groups = build_ato_scenario_groups(compromised_accounts)

    # Reuse caller-supplied onset steps when provided.
    if ato_start_steps is None:
        ato_start_steps = assign_ato_start_steps(
            scenario_groups,
            rng,
        )

    # Generate one scenario group at a time.
    for scenario, accounts in scenario_groups.items():

        # Generate each account's events within its scenario.
        for account in accounts:

            # Reuse this sender's historical behaviour.
            account_history = account_histories[account]

            # ---------------------------------------------
            # 1. VELOCITY BURST
            # ---------------------------------------------

            # Velocity burst: repeated transfers at one step.
            if scenario == "velocity_burst":

                # Use one recipient for the whole burst.
                recipient = sample_recipient(
                    "TRANSFER",
                    account,
                    customer_accounts,
                    merchant_accounts,
                    rng,
                )

                # Emit the configured number of burst transfers.
                for _ in range(VELOCITY_TRANSACTION_COUNT):

                    event_order += 1

                    # Add each burst event with the shared onset step.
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

            # Amount deviation: repeated transfers above the sender's median.
            elif scenario == "amount_deviation":

                # Read the sender's historical median amount.
                median_amount = account_history["median_amount"]

                # Round the ratio-based amount up to cents so it stays above the threshold.
                requested_amount = math.ceil(
                    median_amount
                    * AMOUNT_DEVIATION_MULTIPLIER
                    * 100
                ) / 100

                # Respect the configured amount cap.
                if requested_amount > MAX_AMOUNT_DEVIATION:
                    raise ValueError(
                        f"Requested amount deviation exceeds "
                        f"the configured maximum for {account}: "
                        f"{requested_amount:.2f}"
                    )

                # Emit the configured number of deviation transfers.
                for index in range(AMOUNT_DEVIATION_TRANSACTION_COUNT):

                    event_order += 1

                    # Draw a recipient for each deviation transfer.
                    recipient = sample_recipient(
                        "TRANSFER",
                        account,
                        customer_accounts,
                        merchant_accounts,
                        rng,
                    )

                    # Add each deviation event on consecutive steps.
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

            # Unfamiliar recipient: repeated transfers to recipients not seen before.
            elif scenario == "unfamiliar_recipient":

                # Emit the configured number of unfamiliar-recipient transfers.
                for index in range(
                    UNFAMILIAR_RECIPIENT_TRANSACTION_COUNT
                ):

                    event_order += 1

                    # Leave the recipient unset so sequencing can enforce novelty.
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

            # Type deviation: use the sender's least-used transaction type.
            elif scenario == "transaction_type_deviation":

                # Find the least-used type, breaking ties by type name.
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

                # Emit the configured number of type-deviation transfers.
                for index in range(TYPE_DEVIATION_TRANSACTION_COUNT):

                    event_order += 1

                    # Use the unusual type when sampling a recipient class.
                    recipient = sample_recipient(
                        unusual_type,
                        account,
                        customer_accounts,
                        merchant_accounts,
                        rng,
                    )

                    # Add each type-deviation event on consecutive steps.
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

    # Return the malicious events and the account groups.
    return events, scenario_groups


# ---------------------------------------------------------
# LEGITIMATE LOOKALIKE GENERATION
# ---------------------------------------------------------

# Generate legitimate activity that resembles the malicious patterns.
def generate_legitimate_events(
    legitimate_accounts,
    account_histories,
    merchant_accounts,
    customer_accounts=None,
    rng=None,
):
    """Generate legitimate transactions that resemble suspicious activity."""

    # Resolve the random source before generating events.
    rng = _get_rng(rng)
    # Default to all history senders when no separate customer list is supplied.
    customer_accounts = customer_accounts or sorted(account_histories)

    # Collect all legitimate events before scheduling.
    events = []

    # Start legitimate event order high enough to avoid malicious-event collisions.
    event_order = 100_000

    # Sort first so the partition is deterministic.
    legitimate_accounts = sorted(legitimate_accounts)

    # The design expects exactly 40 legitimate comparison accounts.
    if len(legitimate_accounts) != 40:
        raise ValueError(
            "Expected exactly 40 legitimate comparison accounts."
        )

    # Partition legitimate accounts into four fixed-size groups.
    scenario_groups = {
        "legitimate_velocity": legitimate_accounts[0:10],
        "legitimate_large_amount": legitimate_accounts[10:20],
        "legitimate_new_recipients": legitimate_accounts[20:30],
        "legitimate_type_variation": legitimate_accounts[30:40],
    }

    # Generate one lookalike scenario at a time.
    for scenario, accounts in scenario_groups.items():

        # Generate each account's events within its scenario.
        for account in accounts:

            # Reuse this sender's historical behaviour.
            account_history = account_histories[account]

            # ---------------------------------------------
            # 1. LEGITIMATE VELOCITY
            # ---------------------------------------------

            # Legitimate velocity: repeated payments in one step.
            if scenario == "legitimate_velocity":

                # Use one recipient for the small burst.
                recipient = sample_recipient(
                    "PAYMENT",
                    account,
                    customer_accounts,
                    merchant_accounts,
                    rng,
                )

                # Emit three rapid payments, matching the validator.
                for _ in range(3):

                    event_order += 1

                    # Add each rapid payment at the first active step.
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

            # Legitimate large amount: a high but capped transfer.
            elif scenario == "legitimate_large_amount":

                # Cap the transfer at twice the sender median or the configured maximum.
                requested_amount = min(
                    account_history["median_amount"] * 2.0,
                    MAX_LEGITIMATE_LARGE_AMOUNT,
                )

                # Advance the legitimate event order.
                event_order += 1

                # Add the large transfer at the first active step.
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

            # Legitimate new recipients: payments to recipients not seen before.
            elif scenario == "legitimate_new_recipients":

                # Emit three novelty payments, matching the validator.
                for index in range(3):

                    event_order += 1

                    # Leave the recipient unset so sequencing can enforce novelty.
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

            # Legitimate type variation: use a type the sender has not used.
            elif scenario == "legitimate_type_variation":

                # Read the sender's historical type counts.
                used_types = account_history["type_counts"]

                # Find transaction types absent from the sender's history.
                alternate_types = [
                    transaction_type
                    for transaction_type in TRANSACTION_TYPES
                    if used_types.get(transaction_type, 0) == 0
                ]

                # Prefer an unused type when one exists.
                if alternate_types:

                    # Use the first unused type in configured order.
                    selected_type = alternate_types[0]

                # Otherwise fall back to the least-used type.
                else:

                    # Find the least-used type, breaking ties by type name.
                    selected_type = min(
                        TRANSACTION_TYPES,
                        key=lambda transaction_type: (
                            used_types.get(transaction_type, 0),
                            transaction_type,
                        ),
                    )

                # Advance the legitimate event order.
                event_order += 1

                # Add the type-variation event at the first active step.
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

    # Return the legitimate events and the account groups.
    return events, scenario_groups


# ---------------------------------------------------------
# ORDINARY ACTIVE-PERIOD BACKGROUND
# ---------------------------------------------------------

# Generate ordinary background activity for the active period.
def generate_background_events(
    customer_accounts,
    merchant_accounts,
    account_histories,
    compromised_accounts,
    ato_start_steps,
    rng=None,
):
    """Generate ordinary activity at each sender's observed history rate."""

    # Resolve the random source before generating background events.
    rng = _get_rng(rng)
    # Keep a set for fast compromised-account checks.
    compromised_accounts = set(compromised_accounts)
    # Every compromised account must have an ATO onset.
    missing_onsets = compromised_accounts - set(ato_start_steps)
    if missing_onsets:
        raise ValueError(
            "Missing ATO onset steps for compromised accounts: "
            f"{sorted(missing_onsets)[:5]}"
        )
    # Collect background events before scheduling.
    events = []
    # Number background events independently of scenario events.
    event_order = 0

    # Generate background activity for every customer.
    for account in sorted(customer_accounts):
        # Reuse this sender's historical behaviour.
        account_history = account_histories[account]
        # Estimate the sender's per-step activity rate from normal history.
        history_rate = (
            len(account_history["transactions"])
            / NORMAL_HISTORY_HOURS
        )
        # Read the compromised account's ATO onset, if any.
        ato_start = ato_start_steps.get(account)

        # Visit every active-period step.
        for step in range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1):
            # Stop background activity for a compromised account at ATO onset.
            if (
                account in compromised_accounts
                and ato_start is not None
                and step >= ato_start
            ):
                continue

            # Sample activity at the sender's historical hourly rate.
            if rng.random() >= history_rate:
                continue

            # Draw a transaction type from the configured normal mix.
            transaction_type = rng.choices(
                TRANSACTION_TYPES,
                weights=TRANSACTION_TYPE_PROBABILITIES,
                k=1,
            )[0]
            # Sample a recipient using the measured type-specific merchant rate.
            recipient = sample_recipient(
                transaction_type,
                account,
                customer_accounts,
                merchant_accounts,
                rng,
            )
            # Draw a background amount around the sender's historical median.
            amount = rng.lognormvariate(
                math.log(max(account_history["median_amount"], 1.0)),
                NORMAL_AMOUNT_SIGMA,
            )
            # Clamp and round the amount to the normal range and to cents.
            amount = round(
                min(
                    max(amount, MIN_TRANSACTION_AMOUNT),
                    MAX_TRANSACTION_AMOUNT,
                ),
                2,
            )
            # Advance the background event order.
            event_order += 1
            # Add the background event to the event list.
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

    # Return all background events.
    return events


# Reserve worst-case active-period outflow against actual balances.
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

    # Map each scenario account to its scenario label.
    scenario_by_account = {}
    # Record malicious scenario membership first.
    for group_name, accounts in ato_groups.items():
        scenario_label = f"ato_{group_name}"
        for account in accounts:
            scenario_by_account[account] = scenario_label

    # Collect all accounts that need an ATO onset.
    ato_accounts = {
        account
        for accounts in ato_groups.values()
        for account in accounts
    }
    # Require one onset assignment for every ATO account.
    if set(ato_start_steps) != ato_accounts:
        raise ValueError(
            "ATO onset assignments must cover exactly the ATO accounts."
        )

    # Record legitimate scenario membership and reject overlaps.
    for scenario_label, accounts in legitimate_groups.items():
        for account in accounts:
            if account in scenario_by_account:
                raise ValueError(
                    f"{account} cannot belong to both an ATO and "
                    "legitimate scenario."
                )
            scenario_by_account[account] = scenario_label

    # Count the active-period steps available for background activity.
    active_step_count = ACTIVE_PERIOD_END - ACTIVE_PERIOD_START + 1
    # Store the worst-case balance requirement per account.
    required_balances = {}

    # Check every account that participated in normal history.
    for account in account_histories:
        # Read this account's scenario label, if it has one.
        scenario_label = scenario_by_account.get(account)

        # Malicious accounts only need background capacity before their onset.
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
            # Background steps stop just before the ATO onset.
            background_steps = (
                ato_start_steps[account] - ACTIVE_PERIOD_START
            )
        # Non-ATO accounts can receive background activity for the whole active period.
        else:
            background_steps = active_step_count

        # Reject an onset that leaves a negative background period.
        if background_steps < 0:
            raise ValueError(
                f"Invalid background period for {account}: "
                f"{background_steps} steps."
            )

        # Combine worst-case background outflow with scenario outflow.
        required_balance = (
            background_steps * MAX_TRANSACTION_AMOUNT
            + MAX_SCENARIO_SPENDING.get(scenario_label, 0)
        )
        required_balances[account] = required_balance

        # The account must have a known post-history balance.
        if account not in balances:
            raise ValueError(
                f"Missing post-history balance for {account}."
            )

        # Round the available balance to cents before comparison.
        actual_balance = round(float(balances[account]), 2)
        # Stop when the actual balance cannot cover the reserve.
        if actual_balance < round(required_balance, 2):
            raise ValueError(
                f"Insufficient post-history capacity for {account}: "
                f"{actual_balance:.2f} available, "
                f"{required_balance:.2f} required for the worst-case "
                "background and scenario outflow."
            )

    # Return the computed requirements for reporting or debugging.
    return required_balances


# Randomize same-step ties, resolve novel recipients, and assign sequence numbers.
def assign_event_sequences(
    events,
    account_histories,
    customer_accounts,
    merchant_accounts,
    first_sequence,
    rng=None,
):
    """Randomize same-step ties, resolve unfamiliar recipients, and sequence."""

    # Resolve the random source before scheduling.
    rng = _get_rng(rng)
    # Reject bools and non-integers because sequence values must be positive integers.
    if not isinstance(first_sequence, Integral) or isinstance(
        first_sequence,
        bool,
    ):
        raise ValueError("first_sequence must be a positive integer.")
    first_sequence = int(first_sequence)
    if first_sequence < 1:
        raise ValueError("first_sequence must be a positive integer.")

    # Group events by step so same-step ties can be shuffled.
    events_by_step = {}

    # Validate and bucket each event.
    for event in events:
        # Normalize the step to an integer for range checks.
        step = int(event["step"])
        # Reject scenario events outside the active period.
        if not ACTIVE_PERIOD_START <= step <= ACTIVE_PERIOD_END:
            raise ValueError(
                f"Scenario event step {step} is outside the configured "
                f"active period."
            )
        # Require a binary ATO label.
        if event["isATO"] not in (0, 1):
            raise ValueError(
                f"Invalid isATO label for event at step {step}."
            )
        # Add the event to its step bucket.
        events_by_step.setdefault(step, []).append(event)

    # Shuffle each step without using labels or scenario types as sort keys.
    # Shuffle each step without using labels or scenario types as sort keys.
    # Start the scheduled event list.
    scheduled_events = []
    # Process steps in ascending order.
    for step in sorted(events_by_step):
        # Read the events that share this step.
        same_step_events = events_by_step[step]
        # Shuffle within the step to avoid systematic label ordering.
        rng.shuffle(same_step_events)
        # Append the shuffled events to the schedule.
        scheduled_events.extend(same_step_events)

    # Seed each sender's seen-recipient set from normal history.
    seen_recipients = {
        account: set(details["recipients"])
        for account, details in account_histories.items()
    }

    # Assign sequence values in the scheduled order.
    for event_sequence, event in enumerate(
        scheduled_events,
        start=first_sequence,
    ):
        # Read the sender for this event.
        account = event["nameOrig"]
        # Read or create the sender's seen-recipient set.
        already_seen = seen_recipients.setdefault(account, set())

        # Resolve recipients for events that require novelty.
        if event["_requires_unfamiliar_recipient"]:
            # Sample a recipient not already seen by this sender.
            recipient = sample_recipient(
                event["type"],
                account,
                customer_accounts,
                merchant_accounts,
                rng,
                excluded_recipients=already_seen,
            )
            # Store the resolved recipient on the event.
            event["nameDest"] = recipient
            # Confirm that the novelty constraint held.
            if recipient in already_seen:
                raise ValueError(
                    f"Unfamiliar-recipient constraint failed for "
                    f"{account} at step {event['step']}."
                )

        # Reject events whose recipient was never assigned.
        if event["nameDest"] is None:
            raise ValueError(
                f"Recipient was not assigned for {account} at "
                f"step {event['step']}."
            )
        # Reject self-transfers before sequencing the event.
        if account == event["nameDest"]:
            raise ValueError(
                f"Self-transfer is not allowed for {account} at "
                f"step {event['step']}."
            )

        # Record the recipient as seen for later events.
        already_seen.add(event["nameDest"])
        # Assign the sequence value used for ordering.
        event["event_sequence"] = event_sequence
        # Keep the temporary event order aligned with the final sequence.
        event["_event_order"] = event_sequence
        # Remove the temporary novelty flag before export.
        del event["_requires_unfamiliar_recipient"]

    # Return events in final processing order.
    return scheduled_events


# ---------------------------------------------------------
# PROCESS EVENTS
# ---------------------------------------------------------

# Apply all scenario events in deterministic chronological order.
def process_events(events, balances):
    """
    Process scenario events in a deterministic chronological order.

    The event order is retained in the output so balance continuity
    can be validated against the exact order used for processing.
    """

    # Validate every opening balance before processing events.
    for account, balance in balances.items():
        # Convert to float for arithmetic and comparisons.
        balance_value = float(balance)
        # Reject NaN, infinite, or negative opening balances.
        if not math.isfinite(balance_value) or balance_value < 0:
            raise ValueError(
                f"Opening balance for {account} must be finite and "
                "nonnegative."
            )
        # Round to cents before using the balance.
        rounded_balance = round(balance_value, 2)
        # Reject balances that were not already cent-rounded.
        if not math.isclose(
            balance_value,
            rounded_balance,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Opening balance for {account} must be rounded to cents."
            )
        # Store the validated opening balance.
        balances[account] = rounded_balance

    # Collect the final exported rows.
    processed_rows = []

    # Sort by step and sequence so processing is deterministic.
    events = sorted(
        events,
        key=lambda event: (
            event["step"],
            event["event_sequence"],
        ),
    )

    # Extract sequence values for validation.
    event_sequences = [event["event_sequence"] for event in events]
    # Require positive integer sequence values.
    if any(
        isinstance(sequence, bool)
        or not isinstance(sequence, Integral)
        or sequence < 1
        for sequence in event_sequences
    ):
        raise ValueError(
            "Scenario event_sequence values must be positive integers."
        )
    # Require unique sequence values.
    if len(event_sequences) != len(set(event_sequences)):
        raise ValueError("Scenario event_sequence values must be unique.")

    # Process each event in sorted order.
    for event in events:

        # Read the sender for this event.
        account = event["nameOrig"]
        # Read the recipient for this event.
        recipient = event["nameDest"]
        # Convert the amount to float before validation.
        amount_value = float(event["amount"])
        # Reject non-finite or non-positive amounts.
        if not math.isfinite(amount_value) or amount_value <= 0:
            raise ValueError(
                f"Invalid transaction amount for {account} at "
                f"step {event['step']}."
            )
        # Round the amount to cents.
        amount = round(amount_value, 2)
        # Reject amounts that were not already cent-rounded.
        if not math.isclose(
            amount_value,
            amount,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Transaction amount for {account} must be rounded to cents."
            )

        # Reject self-transfers.
        if account == recipient:
            raise ValueError(
                f"Self-transfer is not allowed for {account} at "
                f"step {event['step']}."
            )

        # The sender must already have a balance from history or earlier events.
        if account not in balances:
            raise ValueError(
                f"Missing sender balance for {account}."
            )

        # Create a zero balance for a first-time recipient.
        if recipient not in balances:
            balances[recipient] = 0.0

        # Read both opening balances and round them to cents.
        sender_old_balance = round(balances[account], 2)
        recipient_old_balance = round(balances[recipient], 2)

        # Reject transfers larger than the sender can afford.
        if amount > sender_old_balance:
            raise ValueError(
                f"Insufficient balance for {account} "
                f"in {event['ato_scenario']}: "
                f"needs {amount:.2f}, "
                f"available {sender_old_balance:.2f}."
            )

        # Compute both closing balances.
        sender_new_balance = round(sender_old_balance - amount, 2)
        recipient_new_balance = round(recipient_old_balance + amount, 2)

        # Reject negative closing balances.
        if sender_new_balance < 0:
            raise ValueError(
                f"Negative sender balance for {account}."
            )
        if recipient_new_balance < 0:
            raise ValueError(
                f"Negative recipient balance for {recipient}."
            )

        # Update both accounts immediately so later events see the change.
        balances[account] = sender_new_balance
        balances[recipient] = recipient_new_balance

        # Record the processed row with before/after balances and labels.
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

    # Return all processed scenario rows as a DataFrame.
    return pd.DataFrame(processed_rows)


# ---------------------------------------------------------
# FINAL DATASET ORDERING
# ---------------------------------------------------------

# Combine normal history and active-period rows without losing event order.
def combine_and_order_history(history, scenario_df):
    """
    Combine history and scenarios without destroying event order.

    Balance processing and export use the same (step, event_sequence) order.
    """

    # Concatenate both datasets while ignoring their original indexes.
    combined = pd.concat(
        [history, scenario_df],
        ignore_index=True,
    )

    # Use the same ordering that balance processing used.
    combined = combined.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).reset_index(drop=True)

    # Require globally unique event sequence values.
    if combined["event_sequence"].duplicated().any():
        raise ValueError(
            "Combined dataset contains duplicate event_sequence values."
        )
    # Require integer sequence values after concatenation.
    if not pd.api.types.is_integer_dtype(combined["event_sequence"]):
        raise ValueError(
            "Combined event_sequence values must be integers."
        )
    # Require positive sequence values.
    if combined["event_sequence"].le(0).any():
        raise ValueError(
            "Combined event_sequence values must be positive."
        )
    # Require one contiguous sequence across the combined dataset.
    if combined["event_sequence"].tolist() != list(
        range(1, len(combined) + 1)
    ):
        raise ValueError(
            "Combined dataset event_sequence values must be contiguous "
            "with no gaps."
        )

    # Return the combined, ordered dataset.
    return combined


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

# Write the human-readable generation summary.
def write_summary(
    combined,
    scenario_df,
    ato_groups,
    legitimate_groups,
    summary_file,
):
    """Write a summary of the generated dataset."""

    # Count normal-history rows in the combined dataset.
    normal_count = int(
        (combined["ato_scenario"] == "normal_history").sum()
    )

    # Count malicious ATO rows.
    ato_count = int(
        (scenario_df["isATO"] == 1).sum()
    )

    # Count legitimate lookalike rows.
    legitimate_count = int(
        scenario_df["ato_scenario"].isin(
            EXPECTED_LEGITIMATE_SCENARIO_COUNTS
        ).sum()
    )
    # Count ordinary background rows.
    background_count = int(
        (scenario_df["ato_scenario"] == "background_activity").sum()
    )

    # Build the summary text line by line.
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

    # List the malicious account groups.
    for scenario, accounts in ato_groups.items():
        lines.append(f"{scenario}: {len(accounts)} accounts")

    # Start the legitimate group section.
    lines.extend(
        [
            "",
            "Legitimate scenario account groups:",
        ]
    )

    # List the legitimate account groups.
    for scenario, accounts in legitimate_groups.items():
        lines.append(f"{scenario}: {len(accounts)} accounts")

    # Start the scenario transaction section.
    lines.extend(
        [
            "",
            "Scenario transaction distribution:",
        ]
    )

    # List every scenario label and its row count.
    for scenario, count in scenario_df[
        "ato_scenario"
    ].value_counts().items():
        lines.append(f"{scenario}: {count}")

    # Join the summary lines into one string.
    summary_text = "\n".join(lines)

    # Write the summary file beside the dataset.
    summary_file.write_text(
        summary_text,
        encoding="utf-8",
    )

    # Echo the summary to the console.
    print("\n" + summary_text)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

# Parse the input and output options without running generation.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate ATO and legitimate active-period scenarios.",
    )
    parser.add_argument(
        "--normal-input",
        type=Path,
        default=NORMAL_HISTORY_FILE,
        help="Normal-history CSV produced by step01.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SYNTHETIC_DATA_DIR,
        help="Directory for the ATO CSV and summary text.",
    )
    return parser.parse_args(argv)


# Run the complete active-period generation pipeline.
def main(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir
    normal_input = args.normal_input
    output_file = output_dir / OUTPUT_FILE.name
    summary_file = output_dir / SUMMARY_FILE.name

    # Ensure the synthetic output directory exists.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create one seeded random source for the whole run.
    rng = random.Random(RANDOM_SEED)

    print("Loading normal account histories...")

    # Load and validate the normal-history input.
    history = load_normal_history(normal_input)

    print("Building account histories...")

    # Build per-account behaviour summaries.
    account_histories = build_account_histories(history)

    # Read the future compromised accounts from normal-history metadata.
    compromised_accounts = set(
        history.loc[
            history["account_compromised"] == 1,
            "nameOrig",
        ].unique()
    )

    # Collect non-compromised accounts for legitimate comparison scenarios.
    non_compromised_accounts = sorted(
        set(history["nameOrig"].unique())
        - compromised_accounts
    )

    # The scenario design expects exactly 100 compromised accounts.
    if len(compromised_accounts) != (
        ATO_ACCOUNTS_PER_SCENARIO * 4
    ):
        raise ValueError(
            "Expected exactly 100 compromised accounts."
        )

    # The lookalike design expects at least 40 non-compromised accounts.
    if len(non_compromised_accounts) < (
        LEGITIMATE_ACCOUNTS_PER_SCENARIO * 4
    ):
        raise ValueError(
            "At least 40 non-compromised accounts are required."
        )

    # Sample the legitimate comparison accounts once.
    legitimate_accounts = rng.sample(
        non_compromised_accounts,
        LEGITIMATE_ACCOUNTS_PER_SCENARIO * 4,
    )

    # Use all history senders as the customer recipient pool.
    customer_accounts = sorted(history["nameOrig"].unique())
    # Rebuild the merchant ID pool from the configured count.
    merchant_accounts = [
        f"M{index:05d}"
        for index in range(1, MERCHANT_COUNT + 1)
    ]

    # Partition compromised accounts into the four ATO groups.
    ato_groups = build_ato_scenario_groups(compromised_accounts)
    # Assign each compromised account an ATO onset step.
    ato_start_steps = assign_ato_start_steps(ato_groups, rng)

    print("Generating ATO events...")

    # Generate malicious ATO events.
    ato_events, ato_groups = generate_ato_events(
        compromised_accounts,
        account_histories,
        merchant_accounts,
        customer_accounts=customer_accounts,
        rng=rng,
        ato_start_steps=ato_start_steps,
    )

    print("Generating legitimate lookalike events...")

    # Generate legitimate lookalike events.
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

    # Generate ordinary active-period background events.
    background_events = generate_background_events(
        customer_accounts,
        merchant_accounts,
        account_histories,
        compromised_accounts,
        ato_start_steps,
        rng=rng,
    )

    # Combine all active-period events before scheduling.
    all_events = ato_events + legitimate_events + background_events

    print(f"Planned ATO events: {len(ato_events):,}")
    print(f"Planned legitimate events: {len(legitimate_events):,}")
    print(f"Planned background events: {len(background_events):,}")

    print("Reconstructing latest account balances...")

    # Reconstruct the latest balance of every account from history.
    balances = reconstruct_balances(history)

    print("Checking worst-case balance capacity...")

    # Check that balances can cover worst-case active-period outflow.
    validate_balance_capacity(
        balances,
        account_histories,
        ato_groups,
        legitimate_groups,
        ato_start_steps,
    )

    print("Scheduling all active-period events...")

    # Shuffle same-step ties and assign sequence values.
    scheduled_events = assign_event_sequences(
        all_events,
        account_histories,
        customer_accounts,
        merchant_accounts,
        first_sequence=int(history["event_sequence"].max()) + 1,
        rng=rng,
    )

    print("Processing events in unified sequence...")

    # Apply all active-period events and build the scenario DataFrame.
    scenario_df = process_events(
        scheduled_events,
        balances,
    )

    # Count generated rows for each scenario.
    scenario_counts = scenario_df["ato_scenario"].value_counts().to_dict()
    # Verify every malicious scenario count.
    for scenario, expected_count in EXPECTED_ATO_SCENARIO_COUNTS.items():
        if scenario_counts.get(scenario, 0) != expected_count:
            raise ValueError(
                f"Unexpected count for {scenario}: "
                f"{scenario_counts.get(scenario, 0)}."
            )

    # Verify every legitimate scenario count.
    for scenario, expected_count in (
        EXPECTED_LEGITIMATE_SCENARIO_COUNTS.items()
    ):
        if scenario_counts.get(scenario, 0) != expected_count:
            raise ValueError(
                f"Unexpected count for {scenario}: "
                f"{scenario_counts.get(scenario, 0)}."
            )

    # Build the set of allowed scenario labels.
    expected_scenarios = (
        set(EXPECTED_ATO_SCENARIO_COUNTS)
        | set(EXPECTED_LEGITIMATE_SCENARIO_COUNTS)
        | {"background_activity"}
    )
    # Reject any scenario label that the pipeline did not plan.
    unknown_scenarios = set(scenario_counts) - expected_scenarios
    if unknown_scenarios:
        raise ValueError(
            f"Unexpected active-period scenarios: "
            f"{sorted(unknown_scenarios)}."
        )

    # Identify malicious scenario rows.
    ato_mask = scenario_df["ato_scenario"].isin(
        EXPECTED_ATO_SCENARIO_COUNTS
    )
    # Only malicious rows may carry isATO=1.
    if scenario_df.loc[ato_mask, "isATO"].ne(1).any():
        raise ValueError("Only malicious ATO scenario events may have isATO=1.")

    # Verify the total malicious transaction count.
    if int(scenario_df["isATO"].sum()) != EXPECTED_ATO_TRANSACTIONS:
        raise ValueError(
            "Generated ATO count does not match the plan."
        )
    # Verify the malicious scenario row count.
    if int(ato_mask.sum()) != EXPECTED_ATO_TRANSACTIONS:
        raise ValueError("ATO scenario row count does not match the plan.")

    # Identify legitimate lookalike scenarios.
    expected_lookalike_scenarios = set(
        EXPECTED_LEGITIMATE_SCENARIO_COUNTS
    )
    # Select legitimate lookalike rows.
    lookalike_mask = scenario_df["ato_scenario"].isin(
        expected_lookalike_scenarios
    )
    # Verify the legitimate transaction count.
    if int(lookalike_mask.sum()) != EXPECTED_LEGITIMATE_TRANSACTIONS:
        raise ValueError(
            "Generated legitimate transaction count does not match the plan."
        )

    # Legitimate lookalikes must have isATO=0.
    if scenario_df.loc[lookalike_mask, "isATO"].ne(0).any():
        raise ValueError("Legitimate lookalikes must have isATO=0.")
    # Legitimate lookalike accounts must not be compromised.
    if scenario_df.loc[lookalike_mask, "account_compromised"].ne(0).any():
        raise ValueError(
            "Legitimate lookalike accounts must not be compromised."
        )

    # Identify ordinary background rows.
    background_mask = scenario_df["ato_scenario"].eq(
        "background_activity"
    )
    # Require at least some background activity.
    if not background_mask.any():
        raise ValueError("No ordinary active-period background was generated.")
    # Background rows must have isATO=0.
    if scenario_df.loc[background_mask, "isATO"].ne(0).any():
        raise ValueError("Ordinary background events must have isATO=0.")

    # Background account_compromised metadata must match account membership.
    if scenario_df.loc[background_mask, "account_compromised"].ne(
        scenario_df.loc[background_mask, "nameOrig"].isin(
            compromised_accounts
        ).astype(int)
    ).any():
        raise ValueError(
            "Background account_compromised metadata is inconsistent."
        )

    # Find each ATO account's first active-period step.
    ato_start_by_account = (
        scenario_df.loc[ato_mask]
        .groupby("nameOrig")["step"]
        .min()
    )
    # ATO activity must use exactly 100 compromised accounts.
    if len(ato_start_by_account) != ATO_ACCOUNTS_PER_SCENARIO * 4:
        raise ValueError("ATO activity must use exactly 100 compromised accounts.")
    # ATO scenario rows must be marked compromised.
    if scenario_df.loc[ato_mask, "account_compromised"].ne(1).any():
        raise ValueError("ATO scenario accounts must be marked compromised.")
    # ATO onsets must stay inside the configured range.
    if not ato_start_by_account.between(
        ATO_START_MIN_STEP,
        ATO_START_MAX_STEP,
    ).all():
        raise ValueError("An ATO start falls outside steps 169–187.")
    # ATO scenarios must finish by the active-period end.
    if scenario_df.loc[ato_mask, "step"].max() > ACTIVE_PERIOD_END:
        raise ValueError("An ATO scenario exceeds step 192.")

    # PaySim fraud labels must stay null for synthetic events.
    if (
        scenario_df["isFraud"].notna().any()
        or scenario_df["isFlaggedFraud"].notna().any()
    ):
        raise ValueError(
            "isFraud and isFlaggedFraud must remain null for synthetic events."
        )

    # Every active step must contain both ATO-positive and ATO-negative rows.
    for step in range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1):
        # Read the events at this step.
        step_events = scenario_df.loc[scenario_df["step"] == step]
        # Require at least one malicious row at this step.
        if not step_events["isATO"].eq(1).any():
            raise ValueError(
                f"Active step {step} has no ATO-positive transactions."
            )
        # Require at least one non-malicious row at this step.
        if not step_events["isATO"].eq(0).any():
            raise ValueError(
                f"Active step {step} has no ATO-negative transactions."
            )

    # Find background activity for compromised accounts.
    compromised_background = scenario_df.loc[
        background_mask
        & scenario_df["nameOrig"].isin(compromised_accounts)
    ]
    # Check each compromised background row against its ATO onset.
    for row in compromised_background.itertuples(index=False):
        # Background activity must stop before the account's ATO onset.
        if row.step >= ato_start_steps[row.nameOrig]:
            raise ValueError(
                f"Background activity continued after ATO onset for "
                f"{row.nameOrig}."
            )

    # Combine history and active-period rows while preserving event order.
    print("Combining transactions while preserving event order...")

    # Merge both datasets and validate the combined sequence.
    combined = combine_and_order_history(
        history,
        scenario_df,
    )

    # Recheck that PaySim fraud labels remain null after combining.
    if (
        combined["isFraud"].notna().any()
        or combined["isFlaggedFraud"].notna().any()
    ):
        raise ValueError(
            "isFraud and isFlaggedFraud must remain null in the dataset."
        )

    # Write the canonical combined dataset.
    combined.to_csv(
        output_file,
        index=False,
    )

    # Write the human-readable summary.
    write_summary(
        combined,
        scenario_df,
        ato_groups,
        legitimate_groups,
        summary_file,
    )

    # Report where the dataset was saved.
    print(f"\nSaved synthetic dataset to:\n{output_file}")


if __name__ == "__main__":
    main()
