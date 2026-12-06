
"""Generate normal transaction histories for synthetic accounts."""

import math
import random

import pandas as pd

from src.data.synthetic.config import (
    RANDOM_SEED,
    SYNTHETIC_DATA_DIR,
    NORMAL_HISTORY_FILE,
    TOTAL_ACCOUNTS,
    COMPROMISED_ACCOUNT_COUNT,
    MERCHANT_COUNT,
    NORMAL_HISTORY_HOURS,
    MIN_NORMAL_TRANSACTIONS,
    MAX_NORMAL_TRANSACTIONS,
    TRANSACTION_TYPES,
    TRANSACTION_TYPE_PROBABILITIES,
    NORMAL_AMOUNT_MEDIAN,
    NORMAL_AMOUNT_SIGMA,
    MIN_TRANSACTION_AMOUNT,
    MAX_TRANSACTION_AMOUNT,
    MIN_INITIAL_BALANCE,
    MAX_INITIAL_BALANCE,
    RESERVED_BALANCE_RATIO,
    MERCHANT_RECIPIENT_PROBABILITIES,
)


# ---------------------------------------------------------
# RANDOM GENERATORS
# ---------------------------------------------------------

def _get_rng(rng=None):
    """Use a caller-owned generator or a fresh seeded generator."""
    return rng if rng is not None else random.Random(RANDOM_SEED)


# ---------------------------------------------------------
# ACCOUNT GENERATION
# ---------------------------------------------------------

def generate_accounts(rng=None):
    """Create customer accounts, merchant accounts and compromised accounts."""

    rng = _get_rng(rng)

    customer_accounts = [
        f"C{i:06d}"
        for i in range(1, TOTAL_ACCOUNTS + 1)
    ]

    merchant_accounts = [
        f"M{i:05d}"
        for i in range(1, MERCHANT_COUNT + 1)
    ]

    compromised_accounts = set(
        rng.sample(
            customer_accounts,
            COMPROMISED_ACCOUNT_COUNT,
        )
    )

    return (
        customer_accounts,
        merchant_accounts,
        compromised_accounts,
    )


# ---------------------------------------------------------
# INITIAL BALANCE GENERATION
# ---------------------------------------------------------

def generate_initial_balances(customer_accounts, rng=None):
    """Assign an initial balance to every customer account."""

    rng = _get_rng(rng)

    initial_balances = {}

    for account in customer_accounts:

        initial_balances[account] = rng.randint(
            MIN_INITIAL_BALANCE,
            MAX_INITIAL_BALANCE,
        )

    return initial_balances


# ---------------------------------------------------------
# TRANSACTION AMOUNT GENERATION
# ---------------------------------------------------------

def generate_transaction_amount(
    remaining_budget,
    remaining_transactions,
    rng=None,
):
    """
    Generate a transaction amount within the sender's
    remaining normal-history spending budget.

    The budget is calculated from the initial balance after
    preserving the configured reserve.
    """

    rng = _get_rng(rng)

    if remaining_transactions <= 0:
        raise ValueError(
            "Remaining transaction count must be positive."
        )

    if remaining_budget < 0:
        raise ValueError(
            "Transaction spending budget cannot be negative."
        )

    maximum_affordable_amount = (
        remaining_budget / remaining_transactions
    )

    if maximum_affordable_amount < MIN_TRANSACTION_AMOUNT:
        raise ValueError(
            "Insufficient spending capacity for the remaining "
            "normal transactions."
        )

    # Floor the per-transaction budget to cents so rounding cannot cause
    # cumulative normal-history spending to exceed its reserved budget.
    maximum_affordable_amount = (
        math.floor(maximum_affordable_amount * 100 + 1e-9) / 100
    )
    if maximum_affordable_amount < MIN_TRANSACTION_AMOUNT:
        raise ValueError(
            "Insufficient cent-level spending capacity for the remaining "
            "normal transactions."
        )

    amount = rng.lognormvariate(
        math.log(NORMAL_AMOUNT_MEDIAN),
        NORMAL_AMOUNT_SIGMA,
    )

    amount = min(
        amount,
        MAX_TRANSACTION_AMOUNT,
        maximum_affordable_amount,
    )

    amount = max(
        amount,
        MIN_TRANSACTION_AMOUNT,
    )

    amount = round(amount, 2)
    if amount > maximum_affordable_amount:
        raise ValueError(
            "Rounded transaction amount exceeds the remaining budget."
        )

    return amount


# ---------------------------------------------------------
# TRANSACTION PLAN GENERATION
# ---------------------------------------------------------

def generate_transaction_plans(
    customer_accounts,
    merchant_accounts,
    initial_balances,
    rng=None,
):
    """
    Generate transaction plans without updating account balances.

    All plans are collected first. Actual balance updates happen
    later in chronological order.
    """

    rng = _get_rng(rng)

    planned_events = []

    account_remaining_budgets = {}

    event_order = 0

    for account in customer_accounts:

        initial_balance = initial_balances[account]

        reserved_balance = (
            initial_balance * RESERVED_BALANCE_RATIO
        )

        spending_budget = (
            initial_balance - reserved_balance
        )

        account_remaining_budgets[account] = spending_budget

        transaction_count = rng.randint(
            MIN_NORMAL_TRANSACTIONS,
            MAX_NORMAL_TRANSACTIONS,
        )

        # Each account has at most one transaction per hour.
        steps = sorted(
            rng.sample(
                range(1, NORMAL_HISTORY_HOURS + 1),
                transaction_count,
            )
        )

        for index, step in enumerate(steps):

            remaining_transactions = (
                transaction_count - index
            )

            amount = generate_transaction_amount(
                remaining_budget=account_remaining_budgets[account],
                remaining_transactions=remaining_transactions,
                rng=rng,
            )

            account_remaining_budgets[account] -= amount

            transaction_type = rng.choices(
                TRANSACTION_TYPES,
                weights=TRANSACTION_TYPE_PROBABILITIES,
                k=1,
            )[0]

            merchant_probability = MERCHANT_RECIPIENT_PROBABILITIES[
                transaction_type
            ]

            if rng.random() < merchant_probability:
                recipient = rng.choice(merchant_accounts)
            else:
                if not any(
                    candidate != account
                    for candidate in customer_accounts
                ):
                    raise ValueError(
                        f"No other customer recipient is available for "
                        f"{account}."
                    )
                recipient = rng.choice(customer_accounts)
                while recipient == account:
                    recipient = rng.choice(customer_accounts)

            event_order += 1

            planned_events.append(
                {
                    "step": step,
                    "type": transaction_type,
                    "amount": amount,
                    "nameOrig": account,
                    "nameDest": recipient,
                    "_event_order": event_order,
                }
            )

    return planned_events


# ---------------------------------------------------------
# CHRONOLOGICAL TRANSACTION PROCESSING
# ---------------------------------------------------------

def process_transactions(
    planned_events,
    initial_balances,
    compromised_accounts,
):
    """
    Process all planned transactions chronologically.

    Both sender and recipient balances are updated from the
    same shared balance dictionary.
    """

    account_balances = {}
    for account, balance in initial_balances.items():
        balance_value = float(balance)
        if not math.isfinite(balance_value) or balance_value < 0:
            raise ValueError(
                f"Initial balance for {account} must be finite and "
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
                f"Initial balance for {account} must be rounded to cents."
            )
        account_balances[account] = rounded_balance

    # Merchants begin with zero balance.
    for event in planned_events:

        recipient = event["nameDest"]

        if recipient not in account_balances:
            account_balances[recipient] = 0.0

    # This is the critical correction:
    # process events in chronological order rather than
    # generating all events for one sender at a time.
    planned_events = sorted(
        planned_events,
        key=lambda event: (
            event["step"],
            event["_event_order"],
        ),
    )

    transactions = []

    for event_sequence, event in enumerate(planned_events, start=1):

        sender = event["nameOrig"]

        recipient = event["nameDest"]

        amount_value = float(event["amount"])
        if not math.isfinite(amount_value) or amount_value <= 0:
            raise ValueError(
                f"Invalid transaction amount for {sender} at "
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
                f"Transaction amount for {sender} must be rounded to cents."
            )

        if sender == recipient:
            raise ValueError(
                f"Self-transfer is not allowed for {sender} at "
                f"step {event['step']}."
            )

        sender_old_balance = round(account_balances[sender], 2)

        recipient_old_balance = round(account_balances[recipient], 2)

        if amount > sender_old_balance:
            raise ValueError(
                f"Insufficient balance for {sender} at "
                f"step {event['step']}."
            )

        sender_new_balance = round(sender_old_balance - amount, 2)

        recipient_new_balance = round(recipient_old_balance + amount, 2)

        if sender_new_balance < 0:
            raise ValueError(
                f"Negative sender balance for {sender}."
            )
        if recipient_new_balance < 0:
            raise ValueError(
                f"Negative recipient balance for {recipient}."
            )

        # Update both accounts immediately.
        account_balances[sender] = sender_new_balance

        account_balances[recipient] = recipient_new_balance

        transactions.append(
            {
                "step": event["step"],
                "event_sequence": event_sequence,
                "type": event["type"],
                "amount": round(amount, 2),
                "nameOrig": sender,
                "oldbalanceOrg": round(sender_old_balance, 2),
                "newbalanceOrig": round(sender_new_balance, 2),
                "nameDest": recipient,
                "oldbalanceDest": round(recipient_old_balance, 2),
                "newbalanceDest": round(recipient_new_balance, 2),
                "isFraud": None,
                "isFlaggedFraud": None,
                "isATO": 0,
                "ato_scenario": "normal_history",
                "dataset_source": "synthetic",
                "account_compromised": int(
                    sender in compromised_accounts
                ),
            }
        )

    for account, initial_balance in initial_balances.items():
        minimum_closing_balance = round(
            float(initial_balance) * RESERVED_BALANCE_RATIO,
            2,
        )
        if round(account_balances[account], 2) < minimum_closing_balance:
            raise ValueError(
                f"Normal-history spending exceeded the reserved balance "
                f"for {account}."
            )

    history = pd.DataFrame(transactions)

    return history


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

def print_summary(history, compromised_accounts):

    print("\n===== NORMAL HISTORY GENERATION =====")

    print(
        f"Total transactions: {len(history):,}"
    )

    print(
        f"Customer accounts: {history['nameOrig'].nunique():,}"
    )

    print(
        f"Compromised accounts: {len(compromised_accounts):,}"
    )

    print(
        f"Time steps: {history['step'].min()} - "
        f"{history['step'].max()}"
    )

    print(
        f"Minimum sender closing balance: "
        f"{history['newbalanceOrig'].min():,.2f}"
    )

    print(
        f"Maximum sender closing balance: "
        f"{history['newbalanceOrig'].max():,.2f}"
    )

    print("\nTransaction type distribution:")

    print(
        history["type"].value_counts()
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    SYNTHETIC_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Generating accounts...")

    rng = random.Random(RANDOM_SEED)

    (
        customer_accounts,
        merchant_accounts,
        compromised_accounts,
    ) = generate_accounts(rng)

    print("Generating initial balances...")

    initial_balances = generate_initial_balances(
        customer_accounts,
        rng,
    )

    print("Generating transaction plans...")

    planned_events = generate_transaction_plans(
        customer_accounts,
        merchant_accounts,
        initial_balances,
        rng,
    )

    print(
        f"Planned transactions: {len(planned_events):,}"
    )

    print("Processing transactions chronologically...")

    history = process_transactions(
        planned_events,
        initial_balances,
        compromised_accounts,
    )

    history = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).reset_index(drop=True)

    history.to_csv(
        NORMAL_HISTORY_FILE,
        index=False,
    )

    print_summary(
        history,
        compromised_accounts,
    )

    print(
        f"\nSaved normal history to:\n{NORMAL_HISTORY_FILE}"
    )


if __name__ == "__main__":
    main()
