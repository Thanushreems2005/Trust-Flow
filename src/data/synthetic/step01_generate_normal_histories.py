# Purpose: Generate normal synthetic histories that precede ATO activity.
# Inputs: Shared constants from src/data/synthetic/config.py.
# Outputs: data/synthetic/normal_account_histories.csv and printed summary.
# How to run: python -m src.data.synthetic.step01_generate_normal_histories
# Used by: the later ATO scenario steps; validation reads the CSV it writes.

"""Generate normal transaction histories for synthetic accounts."""

# Import math for lognormal amounts, cent rounding, and finite-value checks.
import math
# Import random for seeded account selection and transaction planning.
import random
# Import argparse and Path for the output-directory option.
import argparse
from pathlib import Path

# Import pandas to build and write the history table.
import pandas as pd

# Import every generation setting from the shared config module.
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

# Keep one random source per run so callers can reproduce or share the stream.
def _get_rng(rng=None):
    """Use a caller-owned generator or a fresh seeded generator."""
    # Reuse the caller's generator when supplied; otherwise create a reproducible one.
    return rng if rng is not None else random.Random(RANDOM_SEED)


# ---------------------------------------------------------
# ACCOUNT GENERATION
# ---------------------------------------------------------

# Build stable customer IDs, merchant IDs, and the future compromised set.
def generate_accounts(rng=None):
    """Create customer accounts, merchant accounts and compromised accounts."""

    # Resolve the random source before making any selections.
    rng = _get_rng(rng)

    # Zero-pad customer IDs so lexical order matches numeric order.
    customer_accounts = [
        f"C{i:06d}"
        for i in range(1, TOTAL_ACCOUNTS + 1)
    ]

    # Zero-pad merchant IDs and keep them in a separate namespace.
    merchant_accounts = [
        f"M{i:05d}"
        for i in range(1, MERCHANT_COUNT + 1)
    ]

    # Choose future ATO accounts now so normal history can carry the metadata.
    compromised_accounts = set(
        rng.sample(
            customer_accounts,
            COMPROMISED_ACCOUNT_COUNT,
        )
    )

    # Return all three account groups in a stable order.
    return (
        customer_accounts,
        merchant_accounts,
        compromised_accounts,
    )


# ---------------------------------------------------------
# INITIAL BALANCE GENERATION
# ---------------------------------------------------------

# Give every customer enough starting balance to fund normal history and reserve.
def generate_initial_balances(customer_accounts, rng=None):
    """Assign an initial balance to every customer account."""

    # Resolve the random source before drawing balances.
    rng = _get_rng(rng)

    # Start an account-to-balance mapping.
    initial_balances = {}

    # Assign one bounded initial balance per customer.
    for account in customer_accounts:

        # Draw an integer amount from the configured balance range.
        initial_balances[account] = rng.randint(
            MIN_INITIAL_BALANCE,
            MAX_INITIAL_BALANCE,
        )

    # Return the completed balance mapping.
    return initial_balances


# ---------------------------------------------------------
# TRANSACTION AMOUNT GENERATION
# ---------------------------------------------------------

# Draw one amount while respecting the sender's remaining spending budget.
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

    # Resolve the random source before drawing the amount.
    rng = _get_rng(rng)

    # Guard against a caller passing no remaining slots.
    if remaining_transactions <= 0:
        raise ValueError(
            "Remaining transaction count must be positive."
        )

    # Guard against a caller passing a negative budget.
    if remaining_budget < 0:
        raise ValueError(
            "Transaction spending budget cannot be negative."
        )

    # Spread the remaining budget across the remaining transactions.
    maximum_affordable_amount = (
        remaining_budget / remaining_transactions
    )

    # Fail before drawing an amount that could not meet the configured minimum.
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
    # Recheck the cent-level floor because it can fall below the minimum amount.
    if maximum_affordable_amount < MIN_TRANSACTION_AMOUNT:
        raise ValueError(
            "Insufficient cent-level spending capacity for the remaining "
            "normal transactions."
        )

    # Draw from a lognormal distribution so normal amounts are right-skewed.
    amount = rng.lognormvariate(
        math.log(NORMAL_AMOUNT_MEDIAN),
        NORMAL_AMOUNT_SIGMA,
    )

    # Cap the draw by both the configured maximum and the affordable budget.
    amount = min(
        amount,
        MAX_TRANSACTION_AMOUNT,
        maximum_affordable_amount,
    )

    # Lift the draw to the configured minimum amount.
    amount = max(
        amount,
        MIN_TRANSACTION_AMOUNT,
    )

    # Round to cents because the output is a currency amount.
    amount = round(amount, 2)
    # Make sure cent rounding did not push the amount over budget.
    if amount > maximum_affordable_amount:
        raise ValueError(
            "Rounded transaction amount exceeds the remaining budget."
        )

    # Return the validated amount.
    return amount


# ---------------------------------------------------------
# TRANSACTION PLAN GENERATION
# ---------------------------------------------------------

# Build ordered transaction plans before changing any balances.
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

    # Resolve the random source before planning.
    rng = _get_rng(rng)

    # Collect every planned event before processing balances.
    planned_events = []

    # Track each customer's remaining normal-history spending budget.
    account_remaining_budgets = {}

    # Give each event a stable tie-breaker for same-step ordering.
    event_order = 0

    # Plan one customer's normal history at a time.
    for account in customer_accounts:

        # Read this customer's starting balance.
        initial_balance = initial_balances[account]

        # Keep part of the initial balance untouched by normal spending.
        reserved_balance = (
            initial_balance * RESERVED_BALANCE_RATIO
        )

        # Spend only the portion above the reserve.
        spending_budget = (
            initial_balance - reserved_balance
        )

        # Store the budget so later draws for this account can respect it.
        account_remaining_budgets[account] = spending_budget

        # Draw the number of normal transactions for this customer.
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

        # Plan each selected step in chronological order.
        for index, step in enumerate(steps):

            # Count this transaction and the remaining ones for budgeting.
            remaining_transactions = (
                transaction_count - index
            )

            # Draw an amount that leaves enough budget for later transactions.
            amount = generate_transaction_amount(
                remaining_budget=account_remaining_budgets[account],
                remaining_transactions=remaining_transactions,
                rng=rng,
            )

            # Reduce the customer's budget after planning this amount.
            account_remaining_budgets[account] -= amount

            # Draw a transaction type using the configured normal mix.
            transaction_type = rng.choices(
                TRANSACTION_TYPES,
                weights=TRANSACTION_TYPE_PROBABILITIES,
                k=1,
            )[0]

            # Look up the measured merchant share for this transaction type.
            merchant_probability = MERCHANT_RECIPIENT_PROBABILITIES[
                transaction_type
            ]

            # Route a measured share of transactions to merchants.
            if rng.random() < merchant_probability:
                recipient = rng.choice(merchant_accounts)
            else:
                # Avoid a self-transfer when no other customer exists.
                if not any(
                    candidate != account
                    for candidate in customer_accounts
                ):
                    raise ValueError(
                        f"No other customer recipient is available for "
                        f"{account}."
                    )
                # Choose a customer and retry when the sender was selected.
                recipient = rng.choice(customer_accounts)
                while recipient == account:
                    recipient = rng.choice(customer_accounts)

            # Advance the stable event order for tie-breaking.
            event_order += 1

            # Store the planned event without touching balances yet.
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

    # Return all plans for chronological processing.
    return planned_events


# ---------------------------------------------------------
# CHRONOLOGICAL TRANSACTION PROCESSING
# ---------------------------------------------------------

# Apply planned transactions in time order so balances stay continuous.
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

    # Start a validated balance map for every customer.
    account_balances = {}
    # Validate each initial balance before it can be used in transfers.
    for account, balance in initial_balances.items():
        # Convert to float because arithmetic and JSON/CSV output expect numbers.
        balance_value = float(balance)
        # Reject non-finite or negative starting balances.
        if not math.isfinite(balance_value) or balance_value < 0:
            raise ValueError(
                f"Initial balance for {account} must be finite and "
                "nonnegative."
            )
        # Round to cents because all transaction values are currency amounts.
        rounded_balance = round(balance_value, 2)
        # Reject inputs that were not already cent-rounded.
        if not math.isclose(
            balance_value,
            rounded_balance,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Initial balance for {account} must be rounded to cents."
            )
        # Store the validated balance.
        account_balances[account] = rounded_balance

    # Merchants begin with zero balance.
    for event in planned_events:

        # Read the recipient before creating a missing merchant balance.
        recipient = event["nameDest"]

        # Add merchant recipients to the shared balance map at zero.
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

    # Collect the final transaction rows.
    transactions = []

    # Process every event in chronological order.
    for event_sequence, event in enumerate(planned_events, start=1):

        # Read the sender for this event.
        sender = event["nameOrig"]

        # Read the recipient for this event.
        recipient = event["nameDest"]

        # Convert the amount to float before validation.
        amount_value = float(event["amount"])
        # Reject non-finite or non-positive amounts.
        if not math.isfinite(amount_value) or amount_value <= 0:
            raise ValueError(
                f"Invalid transaction amount for {sender} at "
                f"step {event['step']}."
            )
        # Round to cents before applying the transfer.
        amount = round(amount_value, 2)
        # Reject amounts that were not already cent-rounded.
        if not math.isclose(
            amount_value,
            amount,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Transaction amount for {sender} must be rounded to cents."
            )

        # Reject self-transfers because they would leave balances unchanged.
        if sender == recipient:
            raise ValueError(
                f"Self-transfer is not allowed for {sender} at "
                f"step {event['step']}."
            )

        # Round the sender's opening balance to cents.
        sender_old_balance = round(account_balances[sender], 2)

        # Round the recipient's opening balance to cents.
        recipient_old_balance = round(account_balances[recipient], 2)

        # Reject an amount larger than the sender can afford.
        if amount > sender_old_balance:
            raise ValueError(
                f"Insufficient balance for {sender} at "
                f"step {event['step']}."
            )

        # Compute the sender's balance after the transfer.
        sender_new_balance = round(sender_old_balance - amount, 2)

        # Compute the recipient's balance after the transfer.
        recipient_new_balance = round(recipient_old_balance + amount, 2)

        # Reject any negative sender balance caused by arithmetic.
        if sender_new_balance < 0:
            raise ValueError(
                f"Negative sender balance for {sender}."
            )
        # Reject any negative recipient balance caused by arithmetic.
        if recipient_new_balance < 0:
            raise ValueError(
                f"Negative recipient balance for {recipient}."
            )

        # Update both accounts immediately.
        account_balances[sender] = sender_new_balance

        account_balances[recipient] = recipient_new_balance

        # Record the processed transaction with its before/after balances.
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

    # Verify that normal spending never ate into the configured reserve.
    for account, initial_balance in initial_balances.items():
        # Calculate the minimum allowed closing balance for this account.
        minimum_closing_balance = round(
            float(initial_balance) * RESERVED_BALANCE_RATIO,
            2,
        )
        # Fail if the closing balance fell below the reserve.
        if round(account_balances[account], 2) < minimum_closing_balance:
            raise ValueError(
                f"Normal-history spending exceeded the reserved balance "
                f"for {account}."
            )

    # Convert the transaction rows into a DataFrame.
    history = pd.DataFrame(transactions)

    # Return the completed normal history.
    return history


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

# Print a compact run summary for the generation command.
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

# Parse the output-directory option without running generation.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate normal synthetic histories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SYNTHETIC_DATA_DIR,
        help="Directory for the normal-history CSV.",
    )
    return parser.parse_args(argv)


# Run the full normal-history pipeline and write the CSV.
def main(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir
    output_file = output_dir / NORMAL_HISTORY_FILE.name

    # Ensure the output directory exists before writing.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Generating accounts...")

    # Create one seeded generator so every stage shares the same random stream.
    rng = random.Random(RANDOM_SEED)

    # Generate customer, merchant, and future compromised account lists.
    (
        customer_accounts,
        merchant_accounts,
        compromised_accounts,
    ) = generate_accounts(rng)

    print("Generating initial balances...")

    # Assign a starting balance to every customer.
    initial_balances = generate_initial_balances(
        customer_accounts,
        rng,
    )

    print("Generating transaction plans...")

    # Plan all normal transactions before changing balances.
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

    # Apply the plans in step order and build the history table.
    history = process_transactions(
        planned_events,
        initial_balances,
        compromised_accounts,
    )

    # Sort by the same keys used during processing and reset the row index.
    history = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).reset_index(drop=True)

    # Write the normal-history dataset without the DataFrame index.
    history.to_csv(
        output_file,
        index=False,
    )

    # Print a summary of the generated history.
    print_summary(
        history,
        compromised_accounts,
    )

    # Report where the output was saved.
    print(
        f"\nSaved normal history to:\n{output_file}"
    )


# Run generation only when this file is executed directly.
if __name__ == "__main__":
    main()
