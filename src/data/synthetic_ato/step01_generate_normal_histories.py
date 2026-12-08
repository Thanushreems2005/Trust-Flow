# Purpose: Generate synthetic ATO customer profiles and normal account histories.
# Inputs: Constants from src/data/synthetic_ato/config.py and command-line options.
# Outputs: data/synthetic_ato/normal_account_histories.csv and data/synthetic_ato/customer_profiles.csv.
# How to run: python -m src.data.synthetic_ato.step01_generate_normal_histories --output-dir data/synthetic_ato --seed 2026
# Used by: the synthetic ATO validator, the later step02 generator, and tests/test_synthetic_ato_normal.py.

# Parse command-line options without touching any file.
import argparse

# Use bisect for fast weighted sampling from precomputed cumulative weights.
import bisect

# Use math for lognormal draws, cent rounding, and finite checks.
import math

# Use one seeded random source for reproducible profiles and transactions.
import random

# Measure the generation runtime so the run can report it.
import time

# Resolve input and output paths with pathlib.
from pathlib import Path

# Build and write DataFrames with pandas, matching the v1 CSV workflow.
import pandas as pd

# Import all synthetic ATO settings from the shared config module.
from src.data.synthetic_ato.config import (
    ACTIVE_PROB_IN_MAX,
    ACTIVE_PROB_IN_MIN,
    ACTIVE_PROB_OUT_MAX,
    ACTIVE_PROB_OUT_MIN,
    BASE_AMOUNT_MEDIAN,
    BATCH_EXTRA_POISSON_LAMBDA,
    CENT_PRECISION,
    COMPROMISED_ACCOUNT_COUNT,
    CUSTOMER_AMOUNT_SIGMA_MAX,
    CUSTOMER_AMOUNT_SIGMA_MIN,
    CUSTOMER_MEDIAN_LOG_SIGMA,
    CUSTOMER_MEDIAN_MAX,
    CUSTOMER_MEDIAN_MIN,
    CUSTOMER_PROFILES_FILE,
    CUSTOMER_ZIPF_EXPONENT,
    DEFAULT_SEED,
    FAVOURITE_COUNT_MAX,
    FAVOURITE_COUNT_MIN,
    FAVOURITE_MERCHANT_SHARE,
    GLOBAL_TYPE_PROBABILITIES,
    HISTORY_STEPS,
    HOME_WINDOW_LENGTH_MAX,
    HOME_WINDOW_LENGTH_MIN,
    HOME_WINDOW_START_MAX,
    HOME_WINDOW_START_MIN,
    MAX_INITIAL_BALANCE,
    MAX_NORMAL_TX_PER_STEP,
    MAX_TRANSACTION_AMOUNT,
    MERCHANT_COUNT,
    MERCHANT_ZIPF_EXPONENT,
    MIN_INITIAL_BALANCE,
    MIN_NORMAL_TX_PER_CUSTOMER,
    MIN_TRANSACTION_AMOUNT,
    MULE_COUNT,
    NEW_RECIPIENT_ADDED_FAVOURITE_PROB,
    NEW_RECIPIENT_PROB_MAX,
    NEW_RECIPIENT_PROB_MIN,
    NORMAL_HISTORY_FILE,
    NORMAL_MULE_TRAFFIC_SHARE,
    OUTPUT_COLUMNS,
    PRIMARY_TYPE_PROBABILITIES,
    PRIMARY_TYPE_SHARE,
    PROFILE_COLUMNS,
    RESERVED_BALANCE_RATIO,
    SYNTHETIC_ATO_DATA_DIR,
    TOTAL_CUSTOMERS,
    TRANSACTION_TYPES,
)


# Cap retries when a weighted draw repeatedly lands on an already-seen recipient.
MAX_SAMPLE_ATTEMPTS = 1_000


# ---------------------------------------------------------
# SMALL HELPERS
# ---------------------------------------------------------

# Draw a Poisson count using the Knuth algorithm because random.Random lacks Poisson.
def _poisson(rng, lam):
    # Precompute the threshold from the requested mean.
    limit = math.exp(-lam)
    # Start with zero events.
    count = 0
    # Start the product of uniform draws at one.
    product = 1.0
    # Keep drawing until the product falls below the threshold.
    while product > limit:
        # Count one more event.
        count += 1
        # Multiply by a fresh uniform draw.
        product *= rng.random()
    # Remove the final count that pushed the product below the threshold.
    return count - 1


# Return whether an hour lies inside a wrapping home window.
def _hour_in_window(hour, start, length):
    # Use modulo arithmetic so windows that cross midnight still work.
    return (hour - start) % 24 < length


# Build a Zipf-weighted sampler with precomputed cumulative weights.
def _build_sampler(items, exponent):
    # Copy items into a sorted list so iteration and ranks are deterministic.
    ordered_items = sorted(items)
    # Start the cumulative weight list.
    cumulative = []
    # Start the running total.
    total = 0.0
    # Add one Zipf weight per item, ranked by sorted position.
    for rank in range(len(ordered_items)):
        # Use rank plus one so the first item has weight one.
        weight = 1.0 / ((rank + 1) ** exponent)
        # Advance the running total.
        total += weight
        # Store the cumulative weight after this item.
        cumulative.append(total)
    # Return the sampler parts used by the draw helper.
    return {
        # Keep the sorted items so fallback scans are deterministic.
        "items": ordered_items,
        # Keep the cumulative weights for bisect lookups.
        "cumulative": cumulative,
        # Keep the total weight for scaling uniform draws.
        "total": total,
    }


# Draw one item from a precomputed weighted sampler.
def _sample_weighted(sampler, rng):
    # Scale a uniform draw into the sampler's total weight range.
    target = rng.random() * sampler["total"]
    # Find the first cumulative weight that reaches the target.
    index = bisect.bisect_right(sampler["cumulative"], target)
    # Clamp the index in case floating-point rounding puts it past the end.
    if index >= len(sampler["items"]):
        # Use the last item as the safe fallback.
        index = len(sampler["items"]) - 1
    # Return the selected item.
    return sampler["items"][index]


# Draw an unseen recipient from a sampler, excluding the sender when provided.
def _sample_unseen(sampler, sender, seen, rng):
    # Try a bounded number of weighted draws before falling back to a scan.
    for _ in range(MAX_SAMPLE_ATTEMPTS):
        # Draw one candidate using the sampler's popularity weights.
        candidate = _sample_weighted(sampler, rng)
        # Reject the sender because self-transfers are not allowed.
        if candidate == sender:
            # Retry with another draw.
            continue
        # Reject recipients this sender has already used.
        if candidate in seen:
            # Retry with another draw.
            continue
        # Return the first acceptable candidate.
        return candidate
    # Fall back to a deterministic scan when weighted draws keep failing.
    for candidate in sampler["items"]:
        # Skip the sender.
        if candidate == sender:
            # Move to the next candidate.
            continue
        # Skip recipients already seen by this sender.
        if candidate in seen:
            # Move to the next candidate.
            continue
        # Return the first acceptable candidate in sorted order.
        return candidate
    # Return None so callers can try a different recipient class.
    return None


# Draw a new ordinary recipient, choosing merchant or customer by the favourite merchant share.
def _sample_new_ordinary(customer, seen, merchant_sampler, customer_sampler, rng):
    # Use the same merchant share as favourites so new recipients are not a special case.
    if rng.random() < FAVOURITE_MERCHANT_SHARE:
        # Try to draw an unseen merchant.
        recipient = _sample_unseen(merchant_sampler, None, seen, rng)
        # Return the merchant when one is available.
        if recipient is not None:
            # Return the selected merchant.
            return recipient
    # Try to draw an unseen customer while excluding the sender.
    recipient = _sample_unseen(customer_sampler, customer, seen, rng)
    # Return the customer when one is available.
    if recipient is not None:
        # Return the selected customer.
        return recipient
    # Stop clearly when no ordinary recipient exists.
    raise ValueError(f"No new ordinary recipient is available for {customer}.")


# Draw an unseen mule from the dedicated mule pool.
def _sample_new_mule(rng, mule_accounts, seen):
    # Build the unseen mule list in sorted order for deterministic choice.
    candidates = [mule for mule in mule_accounts if mule not in seen]
    # Return None when every mule has already been used by this sender.
    if not candidates:
        # Signal the caller to fall back to an ordinary recipient.
        return None
    # Choose one unseen mule uniformly.
    return rng.choice(candidates)


# Map a recipient to the audit recipient kind.
def _classify_recipient(recipient, mule_set):
    # Mark dedicated mules first because their IDs look like customer IDs.
    if recipient in mule_set:
        # Return the mule audit label.
        return "mule"
    # Mark merchant IDs next because they use the M prefix.
    if recipient.startswith("M"):
        # Return the merchant audit label.
        return "merchant"
    # Treat every other favourite or familiar recipient as a customer favourite.
    return "favourite"


# ---------------------------------------------------------
# ACCOUNT GENERATION
# ---------------------------------------------------------

# Build canonical customer IDs, merchant IDs, and dedicated mule IDs.
def generate_accounts():
    # Create customer-style IDs in ascending order.
    customer_accounts = [f"C{index:06d}" for index in range(1, TOTAL_CUSTOMERS + 1)]
    # Create merchant IDs in ascending order.
    merchant_accounts = [f"M{index:05d}" for index in range(1, MERCHANT_COUNT + 1)]
    # Put mules after the ordinary customers but keep the same C-prefixed format.
    mule_accounts = [
        f"C{index:06d}"
        for index in range(TOTAL_CUSTOMERS + 1, TOTAL_CUSTOMERS + MULE_COUNT + 1)
    ]
    # Return all three pools in stable order.
    return customer_accounts, merchant_accounts, mule_accounts


# Build the final seeded relabel mapping for all customer and mule IDs.
def build_account_id_mapping(seed=DEFAULT_SEED):
    # Build the full shared customer-and-mule numeric ID space.
    account_id_numbers = list(range(1, TOTAL_CUSTOMERS + MULE_COUNT + 1))
    # Use a separate seeded stream so the main generator RNG is untouched.
    id_rng = random.Random(seed)
    # Permute the full ID space so popularity rank does not follow the ID.
    id_rng.shuffle(account_id_numbers)
    # Keep the first block for the canonical mule IDs.
    mule_numbers = account_id_numbers[:MULE_COUNT]
    # Keep the remaining block for the canonical customer IDs.
    customer_numbers = account_id_numbers[MULE_COUNT:]
    # Start the canonical-to-relabelled map.
    mapping = {}
    # Map canonical customer IDs in order to the seeded customer block.
    for canonical, relabelled in zip(
        range(1, TOTAL_CUSTOMERS + 1),
        customer_numbers,
    ):
        # Store the relabelled customer ID.
        mapping[f"C{canonical:06d}"] = f"C{relabelled:06d}"
    # Map canonical mule IDs to the seeded mule block.
    for canonical, relabelled in zip(
        range(TOTAL_CUSTOMERS + 1, TOTAL_CUSTOMERS + MULE_COUNT + 1),
        mule_numbers,
    ):
        # Store the relabelled mule ID.
        mapping[f"C{canonical:06d}"] = f"C{relabelled:06d}"
    # Return the complete mapping.
    return mapping


# Invert the final relabel mapping for step02's canonical internal work.
def invert_account_id_mapping(mapping):
    # Return the reverse canonical-to-relabelled map.
    return {relabelled: canonical for canonical, relabelled in mapping.items()}


# Relabel customer and mule IDs in a DataFrame without touching other IDs.
def relabel_account_ids(frame, mapping):
    # Copy the frame so callers keep their original object.
    relabelled = frame.copy()
    # Relabel both sender and recipient columns.
    for column in ("nameOrig", "nameDest"):
        # Keep merchant and other non-customer IDs unchanged.
        relabelled[column] = relabelled[column].map(mapping).fillna(relabelled[column])
    # Return the relabelled frame.
    return relabelled


# Assign one initial balance to every customer.
def generate_initial_balances(customer_accounts, rng):
    # Build the balance map in customer order.
    balances = {}
    # Draw one bounded balance per customer.
    for customer in customer_accounts:
        # Store an integer balance inside the configured range.
        balances[customer] = rng.randint(MIN_INITIAL_BALANCE, MAX_INITIAL_BALANCE)
    # Return the complete balance map.
    return balances


# ---------------------------------------------------------
# PROFILE GENERATION
# ---------------------------------------------------------

# Build one customer profile and its initial favourite list.
def _build_profile(customer, customer_sampler, merchant_sampler, rng):
    # Choose the customer's preferred transaction type.
    primary_type = rng.choices(
        TRANSACTION_TYPES,
        weights=PRIMARY_TYPE_PROBABILITIES,
        k=1,
    )[0]
    # Draw a per-customer median around the base median in log space.
    amount_median = BASE_AMOUNT_MEDIAN * math.exp(
        rng.gauss(0.0, CUSTOMER_MEDIAN_LOG_SIGMA)
    )
    # Clip the median to the configured range.
    amount_median = min(max(amount_median, CUSTOMER_MEDIAN_MIN), CUSTOMER_MEDIAN_MAX)
    # Draw the customer's own log-space amount spread.
    amount_sigma = rng.uniform(CUSTOMER_AMOUNT_SIGMA_MIN, CUSTOMER_AMOUNT_SIGMA_MAX)
    # Draw the start of the customer's home hour window.
    home_window_start = rng.randint(HOME_WINDOW_START_MIN, HOME_WINDOW_START_MAX)
    # Draw the length of the home hour window.
    home_window_length = rng.randint(HOME_WINDOW_LENGTH_MIN, HOME_WINDOW_LENGTH_MAX)
    # Draw the in-window per-step activity probability.
    active_prob_in = rng.uniform(ACTIVE_PROB_IN_MIN, ACTIVE_PROB_IN_MAX)
    # Draw the out-of-window per-step activity probability.
    active_prob_out = rng.uniform(ACTIVE_PROB_OUT_MIN, ACTIVE_PROB_OUT_MAX)
    # Draw the customer's new-recipient probability inside the acceptance band.
    new_recipient_prob = rng.uniform(NEW_RECIPIENT_PROB_MIN, NEW_RECIPIENT_PROB_MAX)
    # Draw how many favourite recipients this customer starts with.
    favourite_count = rng.randint(FAVOURITE_COUNT_MIN, FAVOURITE_COUNT_MAX)
    # Start the favourite list in the order the favourites are drawn.
    favourites = []
    # Track chosen favourites so this customer does not get duplicates.
    chosen_favourites = set()
    # Draw each favourite one at a time.
    while len(favourites) < favourite_count:
        # Decide whether this favourite is a merchant or a customer.
        if rng.random() < FAVOURITE_MERCHANT_SHARE:
            # Draw an unseen merchant as the favourite.
            favourite = _sample_unseen(merchant_sampler, None, chosen_favourites, rng)
        else:
            # Draw an unseen customer as the favourite while excluding the sender.
            favourite = _sample_unseen(customer_sampler, customer, chosen_favourites, rng)
        # Stop clearly if a pool is unexpectedly exhausted.
        if favourite is None:
            # Raise because every customer needs a full favourite list.
            raise ValueError(f"No favourite recipient is available for {customer}.")
        # Add the favourite to the ordered list.
        favourites.append(favourite)
        # Record the favourite so later draws do not repeat it.
        chosen_favourites.add(favourite)
    # Return the complete profile used by normal-history planning.
    return {
        # Keep the customer ID for writing the profile CSV.
        "customer_id": customer,
        # Keep the primary type for type sampling.
        "primary_type": primary_type,
        # Keep the per-customer amount median.
        "amount_median": amount_median,
        # Keep the per-customer amount sigma.
        "amount_sigma": amount_sigma,
        # Keep the home window start.
        "home_window_start": home_window_start,
        # Keep the home window length.
        "home_window_length": home_window_length,
        # Keep the in-window activity probability.
        "active_prob_in": active_prob_in,
        # Keep the out-of-window activity probability.
        "active_prob_out": active_prob_out,
        # Keep the new-recipient probability.
        "new_recipient_prob": new_recipient_prob,
        # Keep the ordered favourite list; it can grow during planning.
        "favourite_recipients": favourites,
    }


# Simulate the steps at which a customer acts during normal history.
def _simulate_activity(profile, rng):
    # Start with no active steps.
    slots = []
    # Visit every normal-history step in order.
    for step in range(1, HISTORY_STEPS + 1):
        # Map the step to an hour of day using the spec rule.
        hour = step % 24
        # Check whether the hour lies inside the customer's home window.
        if _hour_in_window(hour, profile["home_window_start"], profile["home_window_length"]):
            # Use the in-window activity probability.
            activity_probability = profile["active_prob_in"]
        else:
            # Use the out-of-window activity probability.
            activity_probability = profile["active_prob_out"]
        # Skip the step when the customer is inactive.
        if rng.random() >= activity_probability:
            # Move to the next step.
            continue
        # Draw one plus a Poisson extra so normal data can burst above one transaction.
        transaction_count = 1 + _poisson(rng, BATCH_EXTRA_POISSON_LAMBDA)
        # Cap the count so normal behaviour stays below the ATO burst range.
        transaction_count = min(transaction_count, MAX_NORMAL_TX_PER_STEP)
        # Add the step once per transaction at this step.
        for _ in range(transaction_count):
            # Record the step; the slot list keeps multiple transactions at one step.
            slots.append(step)
    # Return the chronological slot list.
    return slots


# Draw one transaction type using the customer's primary type preference.
def _draw_type(profile, rng):
    # Use the primary type for the configured share of transactions.
    if rng.random() < PRIMARY_TYPE_SHARE:
        # Return the customer's preferred type.
        return profile["primary_type"]
    # Otherwise draw from the global mix.
    return rng.choices(
        TRANSACTION_TYPES,
        weights=GLOBAL_TYPE_PROBABILITIES,
        k=1,
    )[0]


# Draw one amount while respecting the sender's remaining spending budget.
def _draw_amount(profile, remaining_budget, remaining_transactions, rng):
    # Stop clearly when the caller has no slots left.
    if remaining_transactions <= 0:
        # Raise because the remaining count must be positive.
        raise ValueError("Remaining transaction count must be positive.")
    # Stop clearly when the budget has gone negative.
    if remaining_budget < 0:
        # Raise because a negative budget cannot fund more transactions.
        raise ValueError("Remaining spending budget cannot be negative.")
    # Spread the remaining budget across the remaining transactions.
    maximum_affordable = remaining_budget / remaining_transactions
    # Floor the affordable amount to cents before drawing.
    maximum_affordable = math.floor(maximum_affordable * 100 + 1e-9) / 100
    # Stop clearly when the budget cannot fund even the minimum amount.
    if maximum_affordable < MIN_TRANSACTION_AMOUNT:
        # Raise because the profile cannot be funded safely.
        raise ValueError("Insufficient spending capacity for normal history.")
    # Draw from the customer's own lognormal amount profile.
    amount = rng.lognormvariate(math.log(profile["amount_median"]), profile["amount_sigma"])
    # Cap by the global maximum and by what the remaining budget can afford.
    amount = min(amount, MAX_TRANSACTION_AMOUNT, maximum_affordable)
    # Lift the draw to the configured minimum amount.
    amount = max(amount, MIN_TRANSACTION_AMOUNT)
    # Round to cents because the output is a currency amount.
    amount = round(amount, CENT_PRECISION)
    # Protect against cent rounding pushing the amount over budget.
    if amount > maximum_affordable:
        # Set the amount to the maximum affordable value.
        amount = maximum_affordable
    # Return the validated amount.
    return amount


# Plan one customer's normal-history events without changing balances yet.
def _plan_customer_events(customer, profile, slots, initial_balance, merchant_sampler,
                          customer_sampler, mule_accounts, mule_set, rng, event_order):
    # Spend only the portion above the reserve so v1 continuity rules still hold.
    remaining_budget = float(initial_balance) * (1.0 - RESERVED_BALANCE_RATIO)
    # Start from the current ordered favourite list.
    favourites = list(profile["favourite_recipients"])
    # Seed the seen set with favourites so generated new recipients are truly novel.
    seen = set(favourites)
    # Collect this customer's planned events.
    events = []
    # Visit each activity slot in chronological order.
    for index, step in enumerate(slots):
        # Count this transaction and the remaining ones for budgeting.
        remaining_transactions = len(slots) - index
        # Draw an amount that leaves enough budget for later transactions.
        amount = _draw_amount(profile, remaining_budget, remaining_transactions, rng)
        # Reduce the budget after planning this amount.
        remaining_budget -= amount
        # Draw the transaction type from the customer's preferred mix.
        transaction_type = _draw_type(profile, rng)
        # Decide whether this transaction goes to a new recipient.
        if rng.random() < profile["new_recipient_prob"]:
            # Send a small share of new-recipient choices to the mule pool.
            if rng.random() < NORMAL_MULE_TRAFFIC_SHARE:
                # Try to draw an unseen mule.
                recipient = _sample_new_mule(rng, mule_accounts, seen)
                # Mark the recipient kind as mule when one was found.
                if recipient is not None:
                    # Record the mule audit label.
                    recipient_kind = "mule"
                else:
                    # Fall back to an ordinary new recipient when all mules are seen.
                    recipient = _sample_new_ordinary(
                        customer,
                        seen,
                        merchant_sampler,
                        customer_sampler,
                        rng,
                    )
                    # Record the ordinary new-recipient audit label.
                    recipient_kind = "new"
            else:
                # Draw an ordinary unseen merchant or customer.
                recipient = _sample_new_ordinary(
                    customer,
                    seen,
                    merchant_sampler,
                    customer_sampler,
                    rng,
                )
                # Record the ordinary new-recipient audit label.
                recipient_kind = "new"
            # Record the recipient as seen for later transactions.
            seen.add(recipient)
            # Sometimes promote the new recipient to the favourite list.
            if rng.random() < NEW_RECIPIENT_ADDED_FAVOURITE_PROB:
                # Add the recipient to the ordered favourite list.
                favourites.append(recipient)
        else:
            # Pay a favourite recipient for the non-new share.
            recipient = rng.choice(favourites)
            # Classify the favourite using the mule and merchant audit rules.
            recipient_kind = _classify_recipient(recipient, mule_set)
        # Advance the stable global tie-breaker.
        event_order += 1
        # Store the planned event without touching balances yet.
        events.append({
            # Keep the step for chronological processing.
            "step": step,
            # Keep the transaction type.
            "type": transaction_type,
            # Keep the planned amount.
            "amount": amount,
            # Keep the sender.
            "nameOrig": customer,
            # Keep the recipient.
            "nameDest": recipient,
            # Keep the audit recipient kind.
            "recipient_kind": recipient_kind,
            # Keep the tie-breaker for same-step ordering.
            "_event_order": event_order,
        })
    # Return the events and the next global tie-breaker.
    return events, event_order


# ---------------------------------------------------------
# BALANCE PROCESSING
# ---------------------------------------------------------

# Apply planned events in chronological order so balances stay continuous.
def _process_events(planned_events, initial_balances, customer_accounts,
                    merchant_accounts, mule_accounts, compromised_accounts):
    # Sort events by step and then by the stable planning tie-breaker.
    planned_events = sorted(
        planned_events,
        key=lambda event: (event["step"], event["_event_order"]),
    )
    # Start the balance map with every customer's initial balance.
    balances = {}
    # Copy customer balances in sorted order for deterministic iteration.
    for account in sorted(initial_balances):
        # Store the balance as a float for arithmetic.
        balances[account] = float(initial_balances[account])
    # Add every merchant at zero because recipients start with no funds.
    for merchant in merchant_accounts:
        # Store the merchant opening balance.
        balances[merchant] = 0.0
    # Add every mule at zero because mules only receive.
    for mule in mule_accounts:
        # Store the mule opening balance.
        balances[mule] = 0.0
    # Collect processed transaction rows.
    rows = []
    # Process each event in final chronological order.
    for event_sequence, event in enumerate(planned_events, start=1):
        # Read the sender.
        sender = event["nameOrig"]
        # Read the recipient.
        recipient = event["nameDest"]
        # Convert the amount to float before validation.
        amount_value = float(event["amount"])
        # Reject non-finite or non-positive amounts.
        if not math.isfinite(amount_value) or amount_value <= 0:
            # Raise because the row cannot be processed safely.
            raise ValueError(f"Invalid amount for {sender} at step {event['step']}.")
        # Round the amount to cents.
        amount = round(amount_value, CENT_PRECISION)
        # Reject amounts that were not already cent-rounded.
        if not math.isclose(amount_value, amount, rel_tol=0.0, abs_tol=1e-9):
            # Raise because the output must use cent precision.
            raise ValueError(f"Amount for {sender} is not cent-rounded.")
        # Reject self-transfers because they would leave balances unchanged.
        if sender == recipient:
            # Raise because v1 continuity rules forbid self-transfers.
            raise ValueError(f"Self-transfer for {sender} at step {event['step']}.")
        # Read and round the sender's opening balance.
        sender_old = round(balances[sender], CENT_PRECISION)
        # Read and round the recipient's opening balance.
        recipient_old = round(balances[recipient], CENT_PRECISION)
        # Reject amounts larger than the sender can afford.
        if amount > sender_old:
            # Raise because the sender cannot fund the transaction.
            raise ValueError(f"Insufficient balance for {sender} at step {event['step']}.")
        # Compute the sender's closing balance.
        sender_new = round(sender_old - amount, CENT_PRECISION)
        # Compute the recipient's closing balance.
        recipient_new = round(recipient_old + amount, CENT_PRECISION)
        # Reject a negative sender balance.
        if sender_new < 0:
            # Raise because balances must stay nonnegative.
            raise ValueError(f"Negative sender balance for {sender}.")
        # Reject a negative recipient balance.
        if recipient_new < 0:
            # Raise because balances must stay nonnegative.
            raise ValueError(f"Negative recipient balance for {recipient}.")
        # Update the sender immediately so later events see the change.
        balances[sender] = sender_new
        # Update the recipient immediately so later events see the change.
        balances[recipient] = recipient_new
        # Append the exported row with all v1 and audit columns.
        rows.append({
            # Keep the event step.
            "step": event["step"],
            # Keep the contiguous processing sequence.
            "event_sequence": event_sequence,
            # Keep the transaction type.
            "type": event["type"],
            # Keep the cent-rounded amount.
            "amount": amount,
            # Keep the sender.
            "nameOrig": sender,
            # Record the sender's opening balance.
            "oldbalanceOrg": sender_old,
            # Record the sender's closing balance.
            "newbalanceOrig": sender_new,
            # Keep the recipient.
            "nameDest": recipient,
            # Record the recipient's opening balance.
            "oldbalanceDest": recipient_old,
            # Record the recipient's closing balance.
            "newbalanceDest": recipient_new,
            # Keep the PaySim fraud label null for synthetic rows.
            "isFraud": None,
            # Keep the PaySim flagged label null for synthetic rows.
            "isFlaggedFraud": None,
            # Mark normal-history rows as non-ATO.
            "isATO": 0,
            # Use the v1 normal-history scenario label.
            "ato_scenario": "normal_history",
            # Mark the row as synthetic.
            "dataset_source": "synthetic",
            # Record whether the sender is a future compromised account.
            "account_compromised": int(sender in compromised_accounts),
            # Record the fixed history window.
            "window": "history",
            # Record the audit recipient kind.
            "recipient_kind": event["recipient_kind"],
            # Record that this row is ordinary normal activity.
            "ato_signals": "normal",
        })
    # Verify that normal spending never ate into the reserve.
    for account in sorted(initial_balances):
        # Compute the minimum allowed closing balance.
        minimum_closing = round(
            float(initial_balances[account]) * RESERVED_BALANCE_RATIO,
            CENT_PRECISION,
        )
        # Fail if the closing balance fell below the reserve.
        if round(balances[account], CENT_PRECISION) < minimum_closing:
            # Raise because the balance rules were violated.
            raise ValueError(f"Normal spending exceeded the reserve for {account}.")
    # Convert the rows into a DataFrame with the required column order.
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# ---------------------------------------------------------
# FILE WRITING
# ---------------------------------------------------------

# Write one row per customer with the ground-truth profile.
def _write_profiles(profiles, output_file, mapping):
    # Build profile rows in sorted customer order.
    rows = []
    # Visit every customer profile deterministically.
    for customer in sorted(profiles):
        # Read the profile for this customer.
        profile = profiles[customer]
        # Map every favourite recipient through the final relabel mapping.
        favourite_recipients = [
            mapping.get(favourite, favourite)
            for favourite in profile["favourite_recipients"]
        ]
        # Append one profile row with the spec fields.
        rows.append({
            # Keep the relabelled customer ID.
            "customer_id": mapping.get(customer, customer),
            # Keep the primary type.
            "primary_type": profile["primary_type"],
            # Keep the amount median.
            "amount_median": profile["amount_median"],
            # Keep the amount sigma.
            "amount_sigma": profile["amount_sigma"],
            # Keep the home window start.
            "home_window_start": profile["home_window_start"],
            # Keep the home window length.
            "home_window_length": profile["home_window_length"],
            # Keep the in-window activity probability.
            "active_prob_in": profile["active_prob_in"],
            # Keep the out-of-window activity probability.
            "active_prob_out": profile["active_prob_out"],
            # Keep the new-recipient probability.
            "new_recipient_prob": profile["new_recipient_prob"],
            # Serialize the relabelled favourite list with a pipe separator.
            "favourite_recipients": "|".join(favourite_recipients),
        })
    # Build the profile DataFrame with the declared column order.
    profile_frame = pd.DataFrame(rows, columns=PROFILE_COLUMNS)
    # Write the profiles without the DataFrame index.
    profile_frame.to_csv(output_file, index=False)


# Print a compact run summary.
def _print_summary(history, profiles, elapsed_seconds):
    # Count transactions per sender for a spread check.
    sender_counts = history.groupby("nameOrig").size()
    # Print the headline counts.
    print("\n===== SYNTHETIC ATO NORMAL HISTORY =====")
    # Report the total row count.
    print(f"Total transactions: {len(history):,}")
    # Report the customer count.
    print(f"Customer accounts: {len(profiles):,}")
    # Report the minimum transactions for any customer.
    print(f"Minimum transactions per customer: {int(sender_counts.min())}")
    # Report the maximum transactions for any customer.
    print(f"Maximum transactions per customer: {int(sender_counts.max())}")
    # Report the median transactions per customer.
    print(f"Median transactions per customer: {sender_counts.median():.1f}")
    # Report the step range.
    print(f"Time steps: {history['step'].min()} - {history['step'].max()}")
    # Report the minimum closing sender balance.
    print(f"Minimum sender closing balance: {history['newbalanceOrig'].min():,.2f}")
    # Report transaction types.
    print("\nTransaction type distribution:")
    # Print the type counts.
    print(history["type"].value_counts())
    # Report audit recipient kinds.
    print("\nRecipient kind distribution:")
    # Print the recipient kind counts.
    print(history["recipient_kind"].value_counts())
    # Report the measured runtime.
    print(f"\nRuntime: {elapsed_seconds:.2f} seconds")


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

# Parse options without running generation.
def parse_args(argv=None):
    # Create the synthetic ATO normal-history argument parser.
    parser = argparse.ArgumentParser(description="Generate synthetic ATO normal histories.")
    # Let callers choose the output directory.
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SYNTHETIC_ATO_DATA_DIR,
        help="Directory for the profile and normal-history CSVs.",
    )
    # Let callers choose the seed for A13 and reproducibility checks.
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default {DEFAULT_SEED}).",
    )
    # Return the parsed arguments.
    return parser.parse_args(argv)


# Run profile generation, normal-history generation, and file writing.
def main(argv=None):
    # Parse command-line options.
    args = parse_args(argv)
    # Start the runtime clock.
    start_time = time.perf_counter()
    # Resolve the output directory from the options.
    output_dir = args.output_dir
    # Create the output directory before writing any file.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Resolve the normal-history output file in the chosen directory.
    history_file = output_dir / NORMAL_HISTORY_FILE.name
    # Resolve the customer-profile output file in the chosen directory.
    profiles_file = output_dir / CUSTOMER_PROFILES_FILE.name
    # Create the single seeded random stream for the whole run.
    rng = random.Random(args.seed)
    # Build the customer, merchant, and mule ID pools.
    customer_accounts, merchant_accounts, mule_accounts = generate_accounts()
    # Keep mules in a set for fast audit classification.
    mule_set = set(mule_accounts)
    # Choose the future compromised accounts once so normal rows can carry metadata.
    compromised_accounts = set(
        rng.sample(customer_accounts, COMPROMISED_ACCOUNT_COUNT)
    )
    # Assign one initial balance to every customer.
    initial_balances = generate_initial_balances(customer_accounts, rng)
    # Build the merchant popularity sampler once.
    merchant_sampler = _build_sampler(merchant_accounts, MERCHANT_ZIPF_EXPONENT)
    # Build the customer-recipient popularity sampler once.
    customer_sampler = _build_sampler(customer_accounts, CUSTOMER_ZIPF_EXPONENT)
    # Store the final profile for every customer.
    profiles = {}
    # Store the activity slots for every customer.
    activities = {}
    # Build and validate each profile until it has enough normal activity.
    for customer in customer_accounts:
        # Retry profile simulation until the minimum transaction count is reached.
        while True:
            # Draw a fresh profile for this customer.
            profile = _build_profile(
                customer,
                customer_sampler,
                merchant_sampler,
                rng,
            )
            # Simulate this profile's activity across the history window.
            slots = _simulate_activity(profile, rng)
            # Stop retrying once the customer has enough transactions.
            if len(slots) >= MIN_NORMAL_TX_PER_CUSTOMER:
                # Exit the retry loop.
                break
        # Keep the accepted profile.
        profiles[customer] = profile
        # Keep the accepted activity slots.
        activities[customer] = slots
    # Collect every planned event before changing balances.
    planned_events = []
    # Start the global same-step tie-breaker.
    event_order = 0
    # Plan each customer's events in customer order.
    for customer in customer_accounts:
        # Plan this customer's events and advance the tie-breaker.
        customer_events, event_order = _plan_customer_events(
            customer,
            profiles[customer],
            activities[customer],
            initial_balances[customer],
            merchant_sampler,
            customer_sampler,
            mule_accounts,
            mule_set,
            rng,
            event_order,
        )
        # Add the customer's events to the global list.
        planned_events.extend(customer_events)
    # Apply all events chronologically and build the history table.
    history = _process_events(
        planned_events,
        initial_balances,
        customer_accounts,
        merchant_accounts,
        mule_accounts,
        compromised_accounts,
    )
    # Sort by the same keys used for processing and reset the row index.
    history = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).reset_index(drop=True)
    # Build the final seeded relabel mapping once at write time.
    mapping = build_account_id_mapping(args.seed)
    # Relabel the written history without changing the internal canonical IDs.
    history_out = relabel_account_ids(history, mapping)
    # Write the normal-history CSV without the DataFrame index.
    history_out.to_csv(history_file, index=False)
    # Write the customer-profile CSV without the DataFrame index.
    _write_profiles(profiles, profiles_file, mapping)
    # Stop the runtime clock.
    elapsed_seconds = time.perf_counter() - start_time
    # Print the run summary.
    _print_summary(history_out, profiles, elapsed_seconds)
    # Report where the normal history was saved.
    print(f"\nSaved normal history to:\n{history_file}")
    # Report where the customer profiles were saved.
    print(f"Saved customer profiles to:\n{profiles_file}")


# Run generation only when this file is executed directly.
if __name__ == "__main__":
    # Start the command-line run.
    main()
