# Purpose: Generate synthetic ATO, lookalike, and post-history background rows.
# Inputs: normal_account_histories.csv, customer_profiles.csv, config constants, and CLI options.
# Outputs: synthetic_ato_transactions.csv and synthetic_ato_summary.txt.
# How to run: python -m src.data.synthetic_ato.step02_generate_ato_scenarios --normal-input data/synthetic_ato/normal_account_histories.csv --output-dir data/synthetic_ato --seed 2026
# Used by: validate_ato_dataset.py, later diagnostics, and tests/test_synthetic_ato_ato.py.

# Parse the input, output, and seed options without touching any file.
import argparse

# Use math for lognormal draws, rounding, and finite-value checks.
import math

# Use one seeded random source for the entire run.
import random

# Measure the runtime so the run can report it.
import time

# Resolve the input and output paths with pathlib.
from pathlib import Path

# Build and write DataFrames with pandas.
import pandas as pd

# Import the shared synthetic ATO constants used by this generator.
from src.data.synthetic_ato.config import (
    # Import the latest validation onset bound.
    ATO_START_MAX_VALIDATION,
    # Import the latest test onset bound.
    ATO_START_MAX_TEST,
    # Import the scenario ordering and account counts.
    ATO_SCENARIO_COUNTS,
    # Import the scenario labels in fixed order.
    ATO_SCENARIO_LABELS,
    # Import the amount-deviation ratio log median.
    AMOUNT_RATIO_LOG_MEDIAN,
    # Import the amount-deviation ratio log sigma.
    AMOUNT_RATIO_LOG_SIGMA,
    # Import the amount-deviation ratio maximum.
    AMOUNT_RATIO_MAX,
    # Import the amount-deviation ratio minimum.
    AMOUNT_RATIO_MIN,
    # Import the amount-deviation transaction maximum.
    AMOUNT_TX_MAX,
    # Import the amount-deviation transaction minimum.
    AMOUNT_TX_MIN,
    # Import the validator balance tolerance for reconstruction checks.
    BALANCE_TOLERANCE,
    # Import the step01 extra-transactions Poisson mean.
    BATCH_EXTRA_POISSON_LAMBDA,
    # Import the background scenario label.
    BACKGROUND_SCENARIO,
    # Import the background signal label.
    BACKGROUND_SIGNAL,
    # Import the currency precision.
    CENT_PRECISION,
    # Import the expected compromised-account count.
    COMPROMISED_ACCOUNT_COUNT,
    # Import the profile filename used beside the normal-history input.
    CUSTOMER_PROFILES_FILE,
    # Import the customer-recipient popularity exponent.
    CUSTOMER_ZIPF_EXPONENT,
    # Import the default seed.
    DEFAULT_SEED,
    # Import the fixed history length for observed activity rates.
    HISTORY_STEPS,
    # Import the lookalike large-amount log median.
    LEGIT_LARGE_RATIO_LOG_MEDIAN,
    # Import the lookalike large-amount log sigma.
    LEGIT_LARGE_RATIO_LOG_SIGMA,
    # Import the lookalike large-amount ratio maximum.
    LEGIT_LARGE_RATIO_MAX,
    # Import the lookalike large-amount ratio minimum.
    LEGIT_LARGE_RATIO_MIN,
    # Import the lookalike new-recipient mule share.
    LEGIT_NEW_MULE_SHARE,
    # Import the lookalike new-recipient maximum.
    LEGIT_NEW_TX_MAX,
    # Import the lookalike new-recipient minimum.
    LEGIT_NEW_TX_MIN,
    # Import the lookalike off-hours maximum.
    LEGIT_OFF_HOURS_TX_MAX,
    # Import the lookalike off-hours minimum.
    LEGIT_OFF_HOURS_TX_MIN,
    # Import the lookalike account counts and ordering.
    LOOKALIKE_SCENARIO_COUNTS,
    # Import the lookalike scenario labels in fixed order.
    LOOKALIKE_SCENARIO_LABELS,
    # Import the lookalike validation split share.
    LOOKALIKE_VALIDATION_SHARE,
    # Import the lookalike signal label.
    LOOKALIKE_SIGNAL,
    # Import the lookalike type-variation maximum.
    LEGIT_TYPE_TX_MAX,
    # Import the lookalike type-variation minimum.
    LEGIT_TYPE_TX_MIN,
    # Import the lookalike velocity duration maximum.
    LEGIT_VELOCITY_DURATION_MAX,
    # Import the lookalike velocity duration minimum.
    LEGIT_VELOCITY_DURATION_MIN,
    # Import the lookalike velocity transaction maximum.
    LEGIT_VELOCITY_TX_MAX,
    # Import the lookalike velocity transaction minimum.
    LEGIT_VELOCITY_TX_MIN,
    # Import the low-and-slow amount ratio maximum.
    LOW_SLOW_AMOUNT_RATIO_MAX,
    # Import the low-and-slow amount ratio minimum.
    LOW_SLOW_AMOUNT_RATIO_MIN,
    # Import the low-and-slow duration maximum.
    LOW_SLOW_DURATION_MAX,
    # Import the low-and-slow duration minimum.
    LOW_SLOW_DURATION_MIN,
    # Import the low-and-slow favourite share.
    LOW_SLOW_FAVOURITE_SHARE,
    # Import the low-and-slow signal label.
    LOW_SLOW_SIGNAL,
    # Import the low-and-slow transaction maximum.
    LOW_SLOW_TX_MAX,
    # Import the low-and-slow transaction minimum.
    LOW_SLOW_TX_MIN,
    # Import the global maximum transaction amount.
    MAX_TRANSACTION_AMOUNT,
    # Import the step01 normal per-step transaction cap.
    MAX_NORMAL_TX_PER_STEP,
    # Import the merchant popularity exponent.
    MERCHANT_ZIPF_EXPONENT,
    # Import the global minimum transaction amount.
    MIN_TRANSACTION_AMOUNT,
    # Import the mixed duration maximum.
    MIXED_DURATION_MAX,
    # Import the mixed duration minimum.
    MIXED_DURATION_MIN,
    # Import the mixed signal pairs in audit order.
    MIXED_SIGNAL_PAIRS,
    # Import the mixed transaction maximum.
    MIXED_TX_MAX,
    # Import the mixed transaction minimum.
    MIXED_TX_MIN,
    # Import the added-favourite probability for newly used recipients.
    NEW_RECIPIENT_ADDED_FAVOURITE_PROB,
    # Import the normal mule-traffic share.
    NORMAL_MULE_TRAFFIC_SHARE,
    # Import the normal-history scenario label.
    NORMAL_SCENARIO,
    # Import the off-hours amount ratio maximum.
    OFF_HOURS_AMOUNT_RATIO_MAX,
    # Import the off-hours amount ratio minimum.
    OFF_HOURS_AMOUNT_RATIO_MIN,
    # Import the off-hours outside share.
    OFF_HOURS_OUTSIDE_SHARE,
    # Import the off-hours search span.
    OFF_HOURS_SEARCH_SPAN,
    # Import the off-hours transaction maximum.
    OFF_HOURS_TX_MAX,
    # Import the off-hours transaction minimum.
    OFF_HOURS_TX_MIN,
    # Import the exact output column order.
    OUTPUT_COLUMNS,
    # Import the combined output filename.
    SYNTHETIC_ATO_FILE,
    # Import the combined summary filename.
    SYNTHETIC_ATO_SUMMARY_FILE,
    # Import the default synthetic ATO output directory.
    SYNTHETIC_ATO_DATA_DIR,
    # Import the last test step.
    TEST_END,
    # Import the first test step.
    TEST_START,
    # Import the configured transaction types.
    TRANSACTION_TYPES,
    # Import the type-deviation amount ratio maximum.
    TYPE_AMOUNT_RATIO_MAX,
    # Import the type-deviation amount ratio minimum.
    TYPE_AMOUNT_RATIO_MIN,
    # Import the non-primary type share.
    TYPE_NON_PRIMARY_SHARE,
    # Import the type-deviation transaction maximum.
    TYPE_TX_MAX,
    # Import the type-deviation transaction minimum.
    TYPE_TX_MIN,
    # Import the unfamiliar amount ratio maximum.
    UNFAMILIAR_AMOUNT_RATIO_MAX,
    # Import the unfamiliar amount ratio minimum.
    UNFAMILIAR_AMOUNT_RATIO_MIN,
    # Import the unfamiliar duration maximum.
    UNFAMILIAR_DURATION_MAX,
    # Import the unfamiliar duration minimum.
    UNFAMILIAR_DURATION_MIN,
    # Import the unfamiliar mule share.
    UNFAMILIAR_MULE_SHARE,
    # Import the unfamiliar transaction maximum.
    UNFAMILIAR_TX_MAX,
    # Import the unfamiliar transaction minimum.
    UNFAMILIAR_TX_MIN,
    # Import the validation cohort share.
    VALIDATION_COHORT_SHARE,
    # Import the last validation step.
    VALIDATION_END,
    # Import the first validation step.
    VALIDATION_START,
    # Import the velocity duration maximum.
    VELOCITY_DURATION_MAX,
    # Import the velocity duration minimum.
    VELOCITY_DURATION_MIN,
    # Import the velocity transaction maximum.
    VELOCITY_TX_MAX,
    # Import the velocity transaction minimum.
    VELOCITY_TX_MIN,
)

# Import reusable normal-behaviour helpers from step01 instead of duplicating them.
from src.data.synthetic_ato.step01_generate_normal_histories import (
    # Reuse the Zipf sampler builder for merchant and customer recipient pools.
    _build_sampler,
    # Reuse the recipient-kind audit classifier.
    _classify_recipient,
    # Reuse the preferred-type draw for normal-looking rows.
    _draw_type,
    # Reuse the wrapping home-window check for off-hours logic.
    _hour_in_window,
    # Reuse the step01 Poisson draw for extra transactions per active step.
    _poisson,
    # Reuse the unseen-mule draw for unfamiliar and lookalike rows.
    _sample_new_mule,
    # Reuse the unseen-ordinary draw for new-recipient rows.
    _sample_new_ordinary,
    # Reuse the canonical account pools so internal IDs stay identical to step01.
    generate_accounts,
    # Reuse the final seeded ID mapping so written IDs match step01.
    build_account_id_mapping,
    # Reuse the inverse mapping so step02 works on canonical IDs internally.
    invert_account_id_mapping,
    # Reuse the final relabel helper for the combined CSV.
    relabel_account_ids,
)


# Define the velocity signal name used by single and mixed scenarios.
SIGNAL_VELOCITY = "velocity"

# Define the amount signal name used by single and mixed scenarios.
SIGNAL_AMOUNT = "amount"

# Define the unfamiliar signal name used by single and mixed scenarios.
SIGNAL_UNFAMILIAR = "unfamiliar"

# Define the off-hours signal name used by single and mixed scenarios.
SIGNAL_OFF_HOURS = "off_hours"

# Define the type signal name used by single and mixed scenarios.
SIGNAL_TYPE = "type"


# ---------------------------------------------------------
# INPUT LOADING AND VALIDATION
# ---------------------------------------------------------

# Load the normal history and the profile file that sits beside it.
def load_inputs(normal_input):
    # Resolve the normal-history path from the option.
    normal_path = Path(normal_input)
    # Resolve the profile path from the normal-history directory.
    profile_path = normal_path.parent / CUSTOMER_PROFILES_FILE.name
    # Stop clearly when the normal-history file is missing.
    if not normal_path.exists():
        # Raise because step02 cannot run without normal history.
        raise FileNotFoundError(f"Normal history not found: {normal_path}")
    # Stop clearly when the profile file is missing.
    if not profile_path.exists():
        # Raise because step02 needs the profile ground truth for behaviour.
        raise FileNotFoundError(f"Customer profiles not found: {profile_path}")
    # Read the normal-history CSV.
    history = pd.read_csv(normal_path)
    # Read the customer-profile CSV.
    profiles = pd.read_csv(profile_path)
    # Stop clearly when the normal history is empty.
    if history.empty:
        # Raise because no normal behaviour can be learned from an empty file.
        raise ValueError("Normal history is empty.")
    # Stop clearly when the profile file is empty.
    if profiles.empty:
        # Raise because the generator needs one profile per customer.
        raise ValueError("Customer profiles are empty.")
    # Require every output column in the normal-history input.
    missing_history_columns = [
        column for column in OUTPUT_COLUMNS if column not in history.columns
    ]
    # Stop clearly when the history schema is incomplete.
    if missing_history_columns:
        # Raise with the missing column names.
        raise ValueError(
            f"Normal history missing columns: {missing_history_columns}"
        )
    # Require the profile identity and behaviour columns used by step02.
    required_profile_columns = [
        "customer_id",
        "primary_type",
        "amount_median",
        "amount_sigma",
        "home_window_start",
        "home_window_length",
        "new_recipient_prob",
        "favourite_recipients",
    ]
    # Find profile columns that are absent.
    missing_profile_columns = [
        column for column in required_profile_columns
        if column not in profiles.columns
    ]
    # Stop clearly when the profile schema is incomplete.
    if missing_profile_columns:
        # Raise with the missing column names.
        raise ValueError(
            f"Customer profiles missing columns: {missing_profile_columns}"
        )
    # Keep history rows strictly inside the history window.
    if history["step"].min() < 1 or history["step"].max() > HISTORY_STEPS:
        # Raise because post-history steps must be generated by step02.
        raise ValueError("Normal history steps must stay inside 1-720.")
    # Require unique event sequence values in the normal history.
    if history["event_sequence"].duplicated().any():
        # Raise because duplicate sequences would break global ordering.
        raise ValueError("Normal history event_sequence must be unique.")
    # Require contiguous event sequence values from one to the row count.
    if history["event_sequence"].tolist() != list(range(1, len(history) + 1)):
        # Raise because step02 extends the sequence from its maximum value.
        raise ValueError("Normal history event_sequence must be contiguous.")
    # Require the normal history to be in its processing order.
    expected_order = history.sort_values(
        ["step", "event_sequence"],
        kind="stable",
    ).index
    # Stop when the CSV order does not match the processing order.
    if not expected_order.equals(history.index):
        # Raise because balances cannot be reconstructed from a reordered file.
        raise ValueError("Normal history must be ordered by (step, event_sequence).")
    # Require normal-history labels only.
    if history["ato_scenario"].ne(NORMAL_SCENARIO).any():
        # Raise because step02 expects an all-normal input.
        raise ValueError("Normal history contains unexpected scenario labels.")
    # Require all normal rows to be ATO-negative.
    if pd.to_numeric(history["isATO"], errors="coerce").ne(0).any():
        # Raise because normal history must not contain ATO positives.
        raise ValueError("Normal history must have isATO=0 for every row.")
    # Return the validated inputs.
    return history, profiles


# Build the in-memory profile map used by scenario generation.
def build_profile_map(profiles_frame):
    # Start with no profiles.
    profiles = {}
    # Visit profiles in sorted customer order.
    for row in profiles_frame.sort_values("customer_id").itertuples(index=False):
        # Split the pipe-separated favourite list into an ordered list.
        favourites = [
            favourite
            for favourite in str(row.favourite_recipients).split("|")
            if favourite
        ]
        # Stop clearly when a profile has no favourites.
        if not favourites:
            # Raise because normal recipient reuse needs a favourite list.
            raise ValueError(f"No favourites for {row.customer_id}.")
        # Store the profile in the generator's expected shape.
        profiles[row.customer_id] = {
            # Keep the customer ID.
            "customer_id": row.customer_id,
            # Keep the primary type.
            "primary_type": row.primary_type,
            # Keep the profile amount median for reference and capacity checks.
            "amount_median": float(row.amount_median),
            # Keep the profile amount sigma for normal-looking amounts.
            "amount_sigma": float(row.amount_sigma),
            # Keep the home window start.
            "home_window_start": int(row.home_window_start),
            # Keep the home window length.
            "home_window_length": int(row.home_window_length),
            # Keep the in-window activity probability for background generation.
            "active_prob_in": float(row.active_prob_in),
            # Keep the out-of-window activity probability for background generation.
            "active_prob_out": float(row.active_prob_out),
            # Keep the new-recipient probability.
            "new_recipient_prob": float(row.new_recipient_prob),
            # Keep the ordered favourite list.
            "favourite_recipients": favourites,
        }
    # Return the profile map.
    return profiles


# Build the observed normal-history summaries used by every scenario.
def build_account_histories(history):
    # Start with no account histories.
    account_histories = {}
    # Group by sender in sorted order for deterministic iteration.
    for account, group in history.groupby("nameOrig", sort=True):
        # Order the group by the original event sequence.
        ordered_group = group.sort_values("event_sequence", kind="stable")
        # Store the observed median, seen recipients, type counts, and row count.
        account_histories[account] = {
            # Keep the ordered rows for later audit.
            "rows": ordered_group.copy(),
            # Keep the recipient set for novelty checks.
            "recipients": set(ordered_group["nameDest"]),
            # Use the observed normal-history median, not the profile median.
            "median_amount": float(ordered_group["amount"].median()),
            # Keep observed type counts for normal type drawing.
            "type_counts": ordered_group["type"].value_counts().to_dict(),
            # Keep the observed transaction count for the background rate.
            "transaction_count": int(len(ordered_group)),
        }
    # Return the account-history map.
    return account_histories


# Build the mutable recipient state used during post-history generation.
def build_states(profiles, account_histories):
    # Start with no states.
    states = {}
    # Visit customers in sorted order.
    for account in sorted(profiles):
        # Require a normal-history summary for every profiled customer.
        if account not in account_histories:
            # Raise because scenario generation needs observed behaviour.
            raise ValueError(f"No normal history for customer {account}.")
        # Store this sender's ordered favourites and seen recipients.
        states[account] = {
            # Copy the favourite list so post-history additions do not alter profiles.
            "favourites": list(profiles[account]["favourite_recipients"]),
            # Seed seen recipients from normal history.
            "seen": set(account_histories[account]["recipients"]),
        }
    # Return the mutable state map.
    return states


# Reconstruct every account's latest balance from normal history.
def reconstruct_balances(history):
    # Start with no known balances.
    balances = {}
    # Walk history in its exported processing order.
    for row in history.itertuples(index=False):
        # Reject self-transfers before updating balances.
        if row.nameOrig == row.nameDest:
            # Raise because self-transfers are not allowed.
            raise ValueError(
                f"Self-transfer in history at event {row.event_sequence}."
            )
        # Convert sender opening balance to float.
        sender_old = float(row.oldbalanceOrg)
        # Convert sender closing balance to float.
        sender_new = float(row.newbalanceOrig)
        # Convert recipient opening balance to float.
        recipient_old = float(row.oldbalanceDest)
        # Convert recipient closing balance to float.
        recipient_new = float(row.newbalanceDest)
        # Convert amount to float.
        amount = float(row.amount)
        # Reject non-finite history values.
        if not all(
            math.isfinite(value)
            for value in (sender_old, sender_new, recipient_old, recipient_new, amount)
        ):
            # Raise because balance arithmetic cannot trust non-finite values.
            raise ValueError(
                f"Non-finite history value at event {row.event_sequence}."
            )
        # Round sender opening to cents.
        sender_old = round(sender_old, CENT_PRECISION)
        # Round sender closing to cents.
        sender_new = round(sender_new, CENT_PRECISION)
        # Round recipient opening to cents.
        recipient_old = round(recipient_old, CENT_PRECISION)
        # Round recipient closing to cents.
        recipient_new = round(recipient_new, CENT_PRECISION)
        # Round the amount to cents.
        amount = round(amount, CENT_PRECISION)
        # Check sender continuity against the latest known balance.
        if (
            row.nameOrig in balances
            and abs(balances[row.nameOrig] - sender_old) > BALANCE_TOLERANCE
        ):
            # Raise because the history ledger is discontinuous.
            raise ValueError(
                f"Sender balance discontinuity for {row.nameOrig}."
            )
        # Check recipient continuity against the latest known balance.
        if (
            row.nameDest in balances
            and abs(balances[row.nameDest] - recipient_old) > BALANCE_TOLERANCE
        ):
            # Raise because the history ledger is discontinuous.
            raise ValueError(
                f"Recipient balance discontinuity for {row.nameDest}."
            )
        # Check sender arithmetic.
        if abs((sender_old - amount) - sender_new) > BALANCE_TOLERANCE:
            # Raise because the sender balance equation failed.
            raise ValueError(f"Sender arithmetic failure for {row.nameOrig}.")
        # Check recipient arithmetic.
        if abs((recipient_old + amount) - recipient_new) > BALANCE_TOLERANCE:
            # Raise because the recipient balance equation failed.
            raise ValueError(f"Recipient arithmetic failure for {row.nameDest}.")
        # Reject negative closing balances.
        if sender_new < 0 or recipient_new < 0:
            # Raise because balances must stay nonnegative.
            raise ValueError("Negative balance in normal history.")
        # Store the latest sender balance.
        balances[row.nameOrig] = sender_new
        # Store the latest recipient balance.
        balances[row.nameDest] = recipient_new
    # Return the final history balances.
    return balances


# ---------------------------------------------------------
# RECIPIENT HELPERS
# ---------------------------------------------------------

# Remember a newly used recipient and sometimes add it to the favourite list.
def _remember_new_recipient(state, recipient, rng):
    # Record the recipient as seen for later novelty checks.
    state["seen"].add(recipient)
    # Sometimes promote the new recipient to a favourite.
    if rng.random() < NEW_RECIPIENT_ADDED_FAVOURITE_PROB:
        # Add the recipient only when it is not already a favourite.
        if recipient not in state["favourites"]:
            # Append the recipient to the ordered favourite list.
            state["favourites"].append(recipient)


# Draw a normal recipient using step01's favourite and novelty behaviour.
def _sample_normal_recipient(account, profile, state, mule_accounts, mule_set,
                             merchant_sampler, customer_sampler, rng):
    # Decide whether this row uses a new recipient.
    if rng.random() < profile["new_recipient_prob"]:
        # Route the normal mule share to the shared mule pool.
        if rng.random() < NORMAL_MULE_TRAFFIC_SHARE:
            # Try to draw an unseen mule.
            recipient = _sample_new_mule(rng, mule_accounts, state["seen"])
            # Use the mule when one is available.
            if recipient is not None:
                # Remember the mule for later novelty checks.
                _remember_new_recipient(state, recipient, rng)
                # Return the recipient and its audit kind.
                return recipient, "mule"
        # Draw an ordinary unseen merchant or customer.
        recipient = _sample_new_ordinary(
            account,
            state["seen"],
            merchant_sampler,
            customer_sampler,
            rng,
        )
        # Remember the new ordinary recipient.
        _remember_new_recipient(state, recipient, rng)
        # Return the recipient and its audit kind.
        return recipient, "new"
    # Reuse one of this sender's favourites.
    recipient = rng.choice(state["favourites"])
    # Classify the favourite for the audit column.
    return recipient, _classify_recipient(recipient, mule_set)


# Draw an unseen ordinary recipient for unfamiliar or lookalike rows.
def _sample_unseen_ordinary(account, state, merchant_sampler, customer_sampler, rng):
    # Draw a recipient this sender has never paid.
    recipient = _sample_new_ordinary(
        account,
        state["seen"],
        merchant_sampler,
        customer_sampler,
        rng,
    )
    # Remember the new recipient.
    _remember_new_recipient(state, recipient, rng)
    # Return the recipient and its audit kind.
    return recipient, "new"


# Draw an unfamiliar recipient using the mule share and ordinary fallback.
def _sample_unfamiliar_recipient(account, state, mule_accounts, mule_set,
                                 merchant_sampler, customer_sampler, rng):
    # Route the unfamiliar mule share to the mule pool.
    if rng.random() < UNFAMILIAR_MULE_SHARE:
        # Try to draw an unseen mule.
        recipient = _sample_new_mule(rng, mule_accounts, state["seen"])
        # Fall back to any mule when every mule has already been seen.
        if recipient is None:
            # Choose a deterministic mule from the sorted pool.
            recipient = rng.choice(sorted(mule_accounts))
        # Remember the mule for later novelty checks.
        _remember_new_recipient(state, recipient, rng)
        # Return the recipient and its audit kind.
        return recipient, "mule"
    # Send the remaining unfamiliar share to an unseen ordinary recipient.
    return _sample_unseen_ordinary(
        account,
        state,
        merchant_sampler,
        customer_sampler,
        rng,
    )


# Draw a low-and-slow recipient using the favourite share.
def _sample_low_slow_recipient(account, state, mule_set, merchant_sampler,
                               customer_sampler, rng):
    # Reuse favourites for the configured low-and-slow share.
    if rng.random() < LOW_SLOW_FAVOURITE_SHARE:
        # Pick one favourite from the ordered list.
        recipient = rng.choice(state["favourites"])
        # Classify the favourite for the audit column.
        return recipient, _classify_recipient(recipient, mule_set)
    # Send the remaining rows to unseen ordinary recipients.
    return _sample_unseen_ordinary(
        account,
        state,
        merchant_sampler,
        customer_sampler,
        rng,
    )


# Draw a lookalike new recipient with the lookalike mule share.
def _sample_lookalike_new_recipient(account, state, mule_accounts, merchant_sampler,
                                    customer_sampler, rng):
    # Route the lookalike mule share to the mule pool.
    if rng.random() < LEGIT_NEW_MULE_SHARE:
        # Try to draw an unseen mule.
        recipient = _sample_new_mule(rng, mule_accounts, state["seen"])
        # Fall back to any mule when every mule has been seen.
        if recipient is None:
            # Choose a deterministic mule from the sorted pool.
            recipient = rng.choice(sorted(mule_accounts))
        # Remember the mule for later novelty checks.
        _remember_new_recipient(state, recipient, rng)
        # Return the recipient and its audit kind.
        return recipient, "mule"
    # Send the remaining lookalike rows to unseen ordinary recipients.
    return _sample_unseen_ordinary(
        account,
        state,
        merchant_sampler,
        customer_sampler,
        rng,
    )


# ---------------------------------------------------------
# AMOUNT HELPERS
# ---------------------------------------------------------

# Draw a normal-looking amount around the observed normal-history median.
def _normal_amount(observed_median, profile, rng):
    # Protect the log against a non-positive median.
    median = max(float(observed_median), MIN_TRANSACTION_AMOUNT)
    # Draw from the customer's observed median and profile log spread.
    amount = rng.lognormvariate(math.log(median), profile["amount_sigma"])
    # Clip to the global normal range.
    amount = min(max(amount, MIN_TRANSACTION_AMOUNT), MAX_TRANSACTION_AMOUNT)
    # Return the cent-rounded amount.
    return round(amount, CENT_PRECISION)


# Draw an amount as a uniform multiple of the observed median.
def _ratio_amount(observed_median, ratio_min, ratio_max, rng):
    # Draw a ratio inside the requested band.
    ratio = rng.uniform(ratio_min, ratio_max)
    # Convert the ratio into a cent-rounded currency amount.
    amount = round(float(observed_median) * ratio, CENT_PRECISION)
    # Return an amount that is never below the global minimum.
    return max(amount, MIN_TRANSACTION_AMOUNT)


# Draw an amount using a clipped lognormal ratio of the observed median.
def _lognormal_ratio_amount(observed_median, log_median, log_sigma,
                            ratio_min, ratio_max, rng, amount_cap=None):
    # Draw the ratio from a lognormal around the configured median.
    ratio = rng.lognormvariate(math.log(log_median), log_sigma)
    # Clip the ratio to the configured band.
    ratio = min(max(ratio, ratio_min), ratio_max)
    # Convert the ratio into a cent-rounded currency amount.
    amount = round(float(observed_median) * ratio, CENT_PRECISION)
    # Apply the optional amount cap.
    if amount_cap is not None:
        # Cap the amount at the requested maximum.
        amount = min(amount, amount_cap)
    # Return an amount that is never below the global minimum.
    return max(amount, MIN_TRANSACTION_AMOUNT)


# ---------------------------------------------------------
# TYPE HELPERS
# ---------------------------------------------------------

# Pick a non-primary type for type-deviation rows.
def _non_primary_type(profile, rng):
    # Build the non-primary type list in configured order.
    non_primary_types = [
        transaction_type
        for transaction_type in TRANSACTION_TYPES
        if transaction_type != profile["primary_type"]
    ]
    # Stop clearly when the non-primary list is empty.
    if not non_primary_types:
        # Raise because type deviation needs an alternative type.
        raise ValueError("No non-primary transaction type is available.")
    # Choose one non-primary type uniformly.
    return rng.choice(non_primary_types)


# Choose a type using the configured non-primary share.
def _type_with_non_primary_share(profile, rng, non_primary_share):
    # Use a non-primary type for the configured share.
    if rng.random() < non_primary_share:
        # Return a non-primary type.
        return _non_primary_type(profile, rng)
    # Use the sender's primary type for the remaining share.
    return profile["primary_type"]


# ---------------------------------------------------------
# STEP SCHEDULING HELPERS
# ---------------------------------------------------------

# Return whether an hour is outside the sender's home window.
def _hour_is_outside(step, profile):
    # Convert the step to the spec's hour-of-day mapping.
    hour = step % 24
    # Return the negation of the home-window test.
    return not _hour_in_window(
        hour,
        profile["home_window_start"],
        profile["home_window_length"],
    )


# Distribute a transaction count across consecutive steps.
def _distribute_count(count, duration, rng):
    # Require at least one event.
    if count < 1:
        # Raise because every scenario needs transactions.
        raise ValueError("Transaction count must be positive.")
    # Require enough steps to place at least one event per step.
    if duration < 1 or duration > count:
        # Raise because the distribution would be undefined.
        raise ValueError("Duration must be between one and the transaction count.")
    # Start with one event on every step.
    counts = [1] * duration
    # Add the remaining events one at a time.
    for _ in range(count - duration):
        # Pick one step uniformly.
        index = rng.randrange(duration)
        # Add one event to that step.
        counts[index] += 1
    # Return the per-step counts.
    return counts


# Convert per-step counts into a chronological step list.
def _steps_from_counts(start, counts):
    # Start with no steps.
    steps = []
    # Visit each step count in order.
    for offset, count in enumerate(counts):
        # Add the step once per event.
        for _ in range(count):
            # Append the step value.
            steps.append(start + offset)
    # Return the chronological step list.
    return steps


# Sample distinct steps from a consecutive window.
def _sample_distinct_steps(start, duration, count, rng):
    # Require the sample size to fit inside the duration.
    if count > duration:
        # Raise because distinct steps cannot exceed the window length.
        raise ValueError("Distinct step count cannot exceed duration.")
    # Choose the requested number of distinct steps.
    steps = rng.sample(range(start, start + duration), count)
    # Return the selected steps in chronological order.
    return sorted(steps)


# Sample steps inside the home window while forcing the onset step.
def _sample_home_window_steps(start, duration, count, profile, rng):
    # Collect eligible in-window steps.
    eligible = [
        step
        for step in range(start, start + duration)
        if _hour_in_window(
            step % 24,
            profile["home_window_start"],
            profile["home_window_length"],
        )
    ]
    # Require the onset itself to be in-window.
    if start not in eligible:
        # Raise because onset planning should have chosen an in-window step.
        raise ValueError("Low-and-slow onset must be inside the home window.")
    # Remove the forced onset from the optional pool.
    optional = [step for step in eligible if step != start]
    # Require at least one optional step.
    if not optional:
        # Raise because the window has no room after the forced onset.
        raise ValueError("No optional in-window step for low-and-slow rows.")
    # Sample the remaining steps with replacement so long tails can repeat a step.
    selected = [start]
    # Add one optional step per remaining row.
    for _ in range(count - 1):
        # Choose one eligible step in the window.
        selected.append(rng.choice(optional))
    # Return the selected steps in chronological order.
    return sorted(selected)


# Sample off-hours steps with the configured outside share.
def _sample_off_hours_steps(start, count, profile, rng):
    # Round the outside share to a whole number of rows.
    outside_count = int(round(count * OFF_HOURS_OUTSIDE_SHARE))
    # Keep at least one outside row.
    outside_count = max(1, outside_count)
    # Keep at least one inside row.
    outside_count = min(outside_count, count - 1)
    # Derive the inside row count.
    inside_count = count - outside_count
    # Bound the search span to the configured window.
    search_steps = list(range(start, start + OFF_HOURS_SEARCH_SPAN))
    # Split eligible steps into outside and inside pools.
    outside_steps = [step for step in search_steps if _hour_is_outside(step, profile)]
    # Build the inside pool.
    inside_steps = [
        step for step in search_steps if not _hour_is_outside(step, profile)
    ]
    # Require enough outside steps.
    if len(outside_steps) < outside_count:
        # Raise because the outside share cannot be met.
        raise ValueError("Not enough off-hours steps for the ATO scenario.")
    # Require enough inside steps.
    if len(inside_steps) < inside_count:
        # Raise because the inside share cannot be met.
        raise ValueError("Not enough in-window steps for the off-hours scenario.")
    # Start the selected step list.
    selected = []
    # Force the onset into the pool that matches its hour.
    if _hour_is_outside(start, profile):
        # Add the onset to the outside rows.
        selected.append(start)
        # Remove the onset from the outside pool.
        outside_steps = [step for step in outside_steps if step != start]
        # Reduce the remaining outside selections.
        outside_remaining = outside_count - 1
    else:
        # Add the onset to the inside rows.
        selected.append(start)
        # Remove the onset from the inside pool.
        inside_steps = [step for step in inside_steps if step != start]
        # Reduce the remaining inside selections.
        inside_count -= 1
        # The outside rows are all still to choose.
        outside_remaining = outside_count
    # Add the remaining outside steps.
    selected.extend(rng.sample(outside_steps, outside_remaining))
    # Add the remaining inside steps.
    selected.extend(rng.sample(inside_steps, inside_count))
    # Return the selected steps in chronological order.
    return sorted(selected)


# Find an onset whose following steps are all outside the home window.
def _choose_outside_onset(low, high, duration, profile, rng):
    # Collect candidate starts where every step is outside.
    candidates = [
        start
        for start in range(low, high + 1)
        if all(
            _hour_is_outside(start + offset, profile)
            for offset in range(duration)
        )
    ]
    # Require at least one candidate.
    if not candidates:
        # Raise because an outside burst cannot fit in this window.
        raise ValueError("No outside-hours onset is available.")
    # Choose one candidate uniformly.
    return rng.choice(candidates)


# ---------------------------------------------------------
# COHORT ASSIGNMENT
# ---------------------------------------------------------

# Split a selected cohort into validation and test accounts by a seeded shuffle.
def _split_selected_accounts(selected_accounts, validation_share, rng):
    # Sort first so the result does not depend on the caller's list order.
    ordered_accounts = sorted(selected_accounts)
    # Randomise the cohort with the run's single seeded random source.
    rng.shuffle(ordered_accounts)
    # Compute the validation count with truncation so the split is deterministic.
    validation_count = int(len(ordered_accounts) * validation_share)
    # Return sorted lists so generation order stays unchanged.
    return sorted(ordered_accounts[:validation_count]), sorted(ordered_accounts[validation_count:])


# Assign every compromised and lookalike account to a scenario and window.
def assign_cohorts(customer_accounts, rng):
    # Copy the customer pool so the caller's list is not mutated.
    eligible_accounts = list(customer_accounts)
    # Shuffle the pool once so cohort membership is seed-dependent.
    rng.shuffle(eligible_accounts)
    # Count the compromised accounts required by the scenario map.
    ato_total = sum(ATO_SCENARIO_COUNTS.values())
    # Count the lookalike accounts required by the scenario map.
    lookalike_total = sum(LOOKALIKE_SCENARIO_COUNTS.values())
    # Require the configured total to match the brief.
    if ato_total != COMPROMISED_ACCOUNT_COUNT:
        # Raise because the scenario counts must sum to the compromised total.
        raise ValueError("ATO scenario counts do not match COMPROMISED_ACCOUNT_COUNT.")
    # Require enough distinct customers for both cohorts.
    if ato_total + lookalike_total > len(eligible_accounts):
        # Raise because compromised and lookalike accounts must be disjoint.
        raise ValueError("Not enough customers for disjoint ATO and lookalike cohorts.")
    # Take the compromised accounts from the front of the shuffled pool.
    compromised_selected = eligible_accounts[:ato_total]
    # Take the lookalike accounts from the next disjoint slice.
    lookalike_selected = eligible_accounts[ato_total:ato_total + lookalike_total]
    # Start with no ATO cohort mapping.
    ato_cohorts = {}
    # Track the consumed compromised slice position.
    ato_offset = 0
    # Assign each ATO scenario in fixed label order.
    for scenario in ATO_SCENARIO_LABELS:
        # Read this scenario's account count.
        count = ATO_SCENARIO_COUNTS[scenario]
        # Take this scenario's slice from the shuffled compromised pool.
        selected = compromised_selected[ato_offset:ato_offset + count]
        # Advance the compromised slice position.
        ato_offset += count
        # Split the scenario cohort by the seeded shuffle.
        validation_accounts, test_accounts = _split_selected_accounts(
            selected,
            VALIDATION_COHORT_SHARE,
            rng,
        )
        # Store both windows for this scenario.
        ato_cohorts[scenario] = {
            "validation": validation_accounts,
            "test": test_accounts,
        }
    # Start with no lookalike cohort mapping.
    lookalike_cohorts = {}
    # Track the consumed lookalike slice position.
    lookalike_offset = 0
    # Assign each lookalike scenario in fixed label order.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Read this scenario's account count.
        count = LOOKALIKE_SCENARIO_COUNTS[scenario]
        # Take this scenario's slice from the shuffled lookalike pool.
        selected = lookalike_selected[lookalike_offset:lookalike_offset + count]
        # Advance the lookalike slice position.
        lookalike_offset += count
        # Split the scenario cohort by the seeded shuffle.
        validation_accounts, test_accounts = _split_selected_accounts(
            selected,
            LOOKALIKE_VALIDATION_SHARE,
            rng,
        )
        # Store both windows for this scenario.
        lookalike_cohorts[scenario] = {
            "validation": validation_accounts,
            "test": test_accounts,
        }
    # Return the cohort maps and the disjoint account sets.
    return ato_cohorts, lookalike_cohorts, set(compromised_selected), set(lookalike_selected)


# Return the start and end step for a named window.
def _window_bounds(window_label):
    # Use the validation window when requested.
    if window_label == "validation":
        # Return the validation bounds.
        return VALIDATION_START, VALIDATION_END
    # Use the test window when requested.
    if window_label == "test":
        # Return the test bounds.
        return TEST_START, TEST_END
    # Raise for any unsupported window label.
    raise ValueError(f"Unknown window: {window_label}")


# Return the CSV window label for a step.
def window_label_for_step(step):
    # Mark steps inside the normal-history window.
    if 1 <= step <= HISTORY_STEPS:
        # Return the history label.
        return "history"
    # Mark steps inside the validation window.
    if VALIDATION_START <= step <= VALIDATION_END:
        # Return the validation label.
        return "validation"
    # Mark steps inside the test window.
    if TEST_START <= step <= TEST_END:
        # Return the test label.
        return "test"
    # Raise because post-history generation must stay inside a known window.
    raise ValueError(f"Step {step} is outside the post-history windows.")


# ---------------------------------------------------------
# ONSET PLANNING
# ---------------------------------------------------------

# Choose a home-window onset that leaves at least two in-window steps.
def _choose_home_onset(low, high, duration, count, profile, rng):
    # Collect candidate starts with at least two in-window steps.
    candidates = []
    # Visit every allowed onset in order.
    for start in range(low, high + 1):
        # Skip starts outside the home window.
        if not _hour_in_window(
            start % 24,
            profile["home_window_start"],
            profile["home_window_length"],
        ):
            # Move to the next onset.
            continue
        # Count in-window steps in this candidate window.
        in_window = sum(
            1
            for step in range(start, start + duration)
            if _hour_in_window(
                step % 24,
                profile["home_window_start"],
                profile["home_window_length"],
            )
        )
        # Keep the start only when at least two in-window steps exist.
        if in_window >= 2:
            # Record the valid start.
            candidates.append(start)
    # Require at least one valid onset.
    if not candidates:
        # Raise because the home window cannot hold this scenario.
        raise ValueError("No home-window onset is available.")
    # Choose one valid onset uniformly.
    return rng.choice(candidates)


# Plan the onset for one ATO account after its duration is known.
def _plan_ato_onset(scenario, window_label, duration, count, profile, rng, pair=()):
    # Read the window bounds.
    window_start, _ = _window_bounds(window_label)
    # Read the latest allowed onset for the window.
    if window_label == "validation":
        # Use the validation bound.
        latest_onset = ATO_START_MAX_VALIDATION
    else:
        # Use the test bound.
        latest_onset = ATO_START_MAX_TEST
    # Choose an outside block for off-hours scenarios and off-hours mixed pairs.
    if scenario == "ato_off_hours" or "off_hours" in pair:
        # Require mixed off-hours steps to stay outside for the full duration.
        outside_duration = duration if "off_hours" in pair else 1
        # Require the onset block to be outside the home window.
        return _choose_outside_onset(
            window_start,
            latest_onset,
            outside_duration,
            profile,
            rng,
        )
    # Choose an in-window onset for the low-and-slow scenario.
    if scenario == "ato_low_and_slow":
        # Require enough in-window steps for the low-and-slow rows.
        return _choose_home_onset(
            window_start,
            latest_onset,
            duration,
            count,
            profile,
            rng,
        )
    # Use a uniform onset for the remaining scenarios.
    return rng.randint(window_start, latest_onset)


# Select the scenario duration and transaction count.
def _ato_shape(scenario, rng):
    # Handle the velocity burst scenario.
    if scenario == "ato_velocity_burst":
        # Draw the transaction count.
        count = rng.randint(VELOCITY_TX_MIN, VELOCITY_TX_MAX)
        # Draw a short burst duration.
        duration = rng.randint(VELOCITY_DURATION_MIN, VELOCITY_DURATION_MAX)
        # Keep the duration within the transaction count.
        return count, min(duration, count)
    # Handle the amount-deviation scenario.
    if scenario == "ato_amount_deviation":
        # Draw the transaction count.
        count = rng.randint(AMOUNT_TX_MIN, AMOUNT_TX_MAX)
        # Use one transaction per consecutive step because the spec gives no duration.
        return count, count
    # Handle the unfamiliar-recipient scenario.
    if scenario == "ato_unfamiliar_recipient":
        # Draw the transaction count.
        count = rng.randint(UNFAMILIAR_TX_MIN, UNFAMILIAR_TX_MAX)
        # Draw the configured duration.
        duration = rng.randint(UNFAMILIAR_DURATION_MIN, UNFAMILIAR_DURATION_MAX)
        # Keep the duration within the transaction count.
        return count, min(duration, count)
    # Handle the type-deviation scenario.
    if scenario == "ato_transaction_type_deviation":
        # Draw the transaction count.
        count = rng.randint(TYPE_TX_MIN, TYPE_TX_MAX)
        # Use one transaction per consecutive step because the spec gives no duration.
        return count, count
    # Handle the off-hours scenario.
    if scenario == "ato_off_hours":
        # Draw the transaction count.
        count = rng.randint(OFF_HOURS_TX_MIN, OFF_HOURS_TX_MAX)
        # The search span is handled separately, so duration is the count.
        return count, count
    # Handle the low-and-slow scenario.
    if scenario == "ato_low_and_slow":
        # Draw the transaction count.
        count = rng.randint(LOW_SLOW_TX_MIN, LOW_SLOW_TX_MAX)
        # Draw the long duration.
        duration = rng.randint(LOW_SLOW_DURATION_MIN, LOW_SLOW_DURATION_MAX)
        # Keep the duration long enough for distinct in-window steps.
        return count, max(duration, count)
    # Handle the mixed scenario.
    if scenario == "ato_mixed":
        # Draw the transaction count.
        count = rng.randint(MIXED_TX_MIN, MIXED_TX_MAX)
        # Draw the short duration.
        duration = rng.randint(MIXED_DURATION_MIN, MIXED_DURATION_MAX)
        # Keep the duration within the transaction count.
        return count, min(duration, count)
    # Raise for an unknown scenario label.
    raise ValueError(f"Unknown ATO scenario: {scenario}")


# Build the chronological steps for one ATO account.
def _ato_steps(scenario, start, count, duration, profile, rng):
    # Place off-hours rows with the configured outside share.
    if scenario == "ato_off_hours":
        # Sample the mixed outside/inside steps.
        return _sample_off_hours_steps(start, count, profile, rng)
    # Place low-and-slow rows on distinct in-window steps.
    if scenario == "ato_low_and_slow":
        # Sample the distinct in-window steps.
        return _sample_home_window_steps(start, duration, count, profile, rng)
    # Distribute all other scenarios across consecutive steps.
    return _steps_from_counts(start, _distribute_count(count, duration, rng))


# Return the fixed single-scenario signal label.
def _single_signal(scenario):
    # Map each single scenario to its signal label.
    signal_by_scenario = {
        "ato_velocity_burst": SIGNAL_VELOCITY,
        "ato_amount_deviation": SIGNAL_AMOUNT,
        "ato_unfamiliar_recipient": SIGNAL_UNFAMILIAR,
        "ato_transaction_type_deviation": SIGNAL_TYPE,
        "ato_off_hours": SIGNAL_OFF_HOURS,
        "ato_low_and_slow": LOW_SLOW_SIGNAL,
    }
    # Return the configured signal.
    return signal_by_scenario[scenario]


# Build one event dictionary with the audit fields needed later.
def _make_event(step, sender, recipient, amount, transaction_type, recipient_kind,
                scenario, signals, is_ato, compromised):
    # Return the event in a small, explicit shape.
    return {
        # Keep the event step for ordering.
        "step": int(step),
        # Keep the sender account.
        "nameOrig": sender,
        # Keep the recipient account.
        "nameDest": recipient,
        # Keep the cent-rounded amount.
        "amount": float(amount),
        # Keep the transaction type.
        "type": transaction_type,
        # Keep the audit recipient kind.
        "recipient_kind": recipient_kind,
        # Keep the scenario label.
        "ato_scenario": scenario,
        # Keep the signal label or mixed signal pair.
        "ato_signals": signals,
        # Keep the ATO label.
        "isATO": int(is_ato),
        # Keep the compromised-account label.
        "account_compromised": int(compromised),
    }


# ---------------------------------------------------------
# ATO EVENT GENERATION
# ---------------------------------------------------------

# Generate all ATO events for one compromised account.
def generate_ato_account_events(account, scenario, window_label, cohort_index,
                                profile, observed_median, state, mule_accounts,
                                mule_set, merchant_sampler, customer_sampler, rng):
    # Draw the transaction count and duration for this account.
    count, duration = _ato_shape(scenario, rng)
    # Select the mixed signal pair by cohort index so every pair is reused evenly.
    if scenario == "ato_mixed":
        # Cycle through the fixed pair list.
        pair = MIXED_SIGNAL_PAIRS[cohort_index % len(MIXED_SIGNAL_PAIRS)]
        # Join the pair in its configured order.
        signals = "|".join(pair)
    else:
        # Use the single scenario signal.
        pair = ()
        # Read the fixed signal label.
        signals = _single_signal(scenario)
    # Plan the onset for the scenario, window, and mixed pair.
    start = _plan_ato_onset(
        scenario,
        window_label,
        duration,
        count,
        profile,
        rng,
        pair,
    )
    # Build the chronological step list.
    steps = _ato_steps(scenario, start, count, duration, profile, rng)
    # Start with no events.
    events = []
    # Generate one event for each scheduled step.
    for step in steps:
        # Choose the recipient according to the scenario.
        if scenario == "ato_unfamiliar_recipient" or "unfamiliar" in pair:
            # Draw an unfamiliar recipient.
            recipient, recipient_kind = _sample_unfamiliar_recipient(
                account,
                state,
                mule_accounts,
                mule_set,
                merchant_sampler,
                customer_sampler,
                rng,
            )
        elif scenario == "ato_low_and_slow":
            # Draw a low-and-slow recipient.
            recipient, recipient_kind = _sample_low_slow_recipient(
                account,
                state,
                mule_set,
                merchant_sampler,
                customer_sampler,
                rng,
            )
        else:
            # Draw a normal recipient.
            recipient, recipient_kind = _sample_normal_recipient(
                account,
                profile,
                state,
                mule_accounts,
                mule_set,
                merchant_sampler,
                customer_sampler,
                rng,
            )
        # Choose the amount according to the scenario.
        if scenario in {"ato_amount_deviation", "ato_mixed"} or "amount" in pair:
            # Draw an amount from the amount-deviation distribution.
            amount = _lognormal_ratio_amount(
                observed_median,
                AMOUNT_RATIO_LOG_MEDIAN,
                AMOUNT_RATIO_LOG_SIGMA,
                AMOUNT_RATIO_MIN,
                AMOUNT_RATIO_MAX,
                rng,
            )
        elif scenario in {
            "ato_unfamiliar_recipient",
            "ato_transaction_type_deviation",
            "ato_off_hours",
        }:
            # Draw a bounded ratio amount for the single scenarios.
            amount = _ratio_amount(
                observed_median,
                UNFAMILIAR_AMOUNT_RATIO_MIN,
                UNFAMILIAR_AMOUNT_RATIO_MAX,
                rng,
            )
        elif scenario == "ato_low_and_slow":
            # Draw a low-and-slow amount ratio.
            amount = _ratio_amount(
                observed_median,
                LOW_SLOW_AMOUNT_RATIO_MIN,
                LOW_SLOW_AMOUNT_RATIO_MAX,
                rng,
            )
        else:
            # Draw a normal-looking amount.
            amount = _normal_amount(observed_median, profile, rng)
        # Choose the type according to the scenario.
        if scenario == "ato_transaction_type_deviation" or "type" in pair:
            # Use a non-primary type for every mixed type-signal row.
            non_primary_share = 1.0 if scenario == "ato_mixed" else TYPE_NON_PRIMARY_SHARE
            # Draw the type with the configured non-primary share.
            transaction_type = _type_with_non_primary_share(
                profile,
                rng,
                non_primary_share,
            )
        else:
            # Draw a normal-looking type.
            transaction_type = _draw_type(profile, rng)
        # Append the event with all audit labels.
        events.append(
            _make_event(
                step,
                account,
                recipient,
                amount,
                transaction_type,
                recipient_kind,
                scenario,
                signals,
                1,
                1,
            )
        )
    # Return the events and the onset used for background truncation.
    return events, start


# ---------------------------------------------------------
# LOOKALIKE EVENT GENERATION
# ---------------------------------------------------------

# Select the lookalike transaction count and duration.
def _lookalike_shape(scenario, rng):
    # Handle the velocity lookalike.
    if scenario == "legitimate_velocity":
        # Draw the transaction count.
        count = rng.randint(LEGIT_VELOCITY_TX_MIN, LEGIT_VELOCITY_TX_MAX)
        # Draw the lookalike duration.
        duration = rng.randint(
            LEGIT_VELOCITY_DURATION_MIN,
            LEGIT_VELOCITY_DURATION_MAX,
        )
        # Keep the duration within the transaction count.
        return count, min(duration, count)
    # Handle the large-amount lookalike.
    if scenario == "legitimate_large_amount":
        # Use exactly one row.
        return 1, 1
    # Handle the new-recipient lookalike.
    if scenario == "legitimate_new_recipients":
        # Draw the transaction count.
        count = rng.randint(LEGIT_NEW_TX_MIN, LEGIT_NEW_TX_MAX)
        # Use one row per consecutive step.
        return count, count
    # Handle the type-variation lookalike.
    if scenario == "legitimate_type_variation":
        # Draw the transaction count.
        count = rng.randint(LEGIT_TYPE_TX_MIN, LEGIT_TYPE_TX_MAX)
        # Use one row per consecutive step.
        return count, count
    # Handle the off-hours lookalike.
    if scenario == "legitimate_off_hours":
        # Draw the transaction count.
        count = rng.randint(LEGIT_OFF_HOURS_TX_MIN, LEGIT_OFF_HOURS_TX_MAX)
        # Use one row per consecutive step.
        return count, count
    # Raise for an unknown lookalike label.
    raise ValueError(f"Unknown lookalike scenario: {scenario}")


# Generate all lookalike events for one non-compromised account.
def generate_lookalike_account_events(account, scenario, window_label, profile,
                                      observed_median, state, mule_accounts,
                                      mule_set, merchant_sampler,
                                      customer_sampler, rng):
    # Draw the lookalike transaction count and duration.
    count, duration = _lookalike_shape(scenario, rng)
    # Read the window bounds.
    window_start, window_end = _window_bounds(window_label)
    # Read the latest allowed onset for the window.
    latest_onset = (
        ATO_START_MAX_VALIDATION
        if window_label == "validation"
        else ATO_START_MAX_TEST
    )
    # Keep the onset inside the actual window.
    latest_onset = min(latest_onset, window_end - duration + 1)
    # Require a non-empty onset range.
    if latest_onset < window_start:
        # Raise because the lookalike sequence cannot fit in the window.
        raise ValueError("No lookalike onset is available in the window.")
    # Select an outside block for off-hours lookalikes.
    if scenario == "legitimate_off_hours":
        # Require every consecutive lookalike step to be outside.
        start = _choose_outside_onset(
            window_start,
            latest_onset,
            duration,
            profile,
            rng,
        )
        # Build consecutive outside steps.
        steps = list(range(start, start + duration))
    else:
        # Choose a uniform onset for other lookalikes.
        start = rng.randint(window_start, latest_onset)
        # Distribute rows across consecutive steps.
        steps = _steps_from_counts(start, _distribute_count(count, duration, rng))
    # Start with no events.
    events = []
    # Generate one event for each scheduled step.
    for step in steps:
        # Choose the recipient according to the lookalike scenario.
        if scenario == "legitimate_new_recipients":
            # Draw a new recipient with the lookalike mule share.
            recipient, recipient_kind = _sample_lookalike_new_recipient(
                account,
                state,
                mule_accounts,
                merchant_sampler,
                customer_sampler,
                rng,
            )
        else:
            # Draw a normal recipient.
            recipient, recipient_kind = _sample_normal_recipient(
                account,
                profile,
                state,
                mule_accounts,
                mule_set,
                merchant_sampler,
                customer_sampler,
                rng,
            )
        # Choose the amount according to the lookalike scenario.
        if scenario == "legitimate_large_amount":
            # Draw a clipped large amount capped at the normal maximum.
            amount = _lognormal_ratio_amount(
                observed_median,
                LEGIT_LARGE_RATIO_LOG_MEDIAN,
                LEGIT_LARGE_RATIO_LOG_SIGMA,
                LEGIT_LARGE_RATIO_MIN,
                LEGIT_LARGE_RATIO_MAX,
                rng,
                amount_cap=MAX_TRANSACTION_AMOUNT,
            )
        else:
            # Draw a normal-looking amount.
            amount = _normal_amount(observed_median, profile, rng)
        # Choose the type according to the lookalike scenario.
        if scenario == "legitimate_type_variation":
            # Use a non-primary type for every type-variation row.
            transaction_type = _non_primary_type(profile, rng)
        else:
            # Draw a normal-looking type.
            transaction_type = _draw_type(profile, rng)
        # Append the event with lookalike audit labels.
        events.append(
            _make_event(
                step,
                account,
                recipient,
                amount,
                transaction_type,
                recipient_kind,
                scenario,
                LOOKALIKE_SIGNAL,
                0,
                0,
            )
        )
    # Return the lookalike events.
    return events


# ---------------------------------------------------------
# BACKGROUND EVENT GENERATION
# ---------------------------------------------------------

# Build post-history activity slots with step01's per-customer model.
def _background_steps(profile, first_step, last_step, rng):
    # Start with no activity slots.
    slots = []
    # Return immediately when the requested range is empty.
    if last_step < first_step:
        # Return the empty slot list.
        return slots
    # Visit every requested post-history step in chronological order.
    for step in range(first_step, last_step + 1):
        # Map the step to an hour of day using the spec rule.
        hour = step % 24
        # Use the profile's in-window probability inside the true home window.
        if _hour_in_window(
            hour,
            profile["home_window_start"],
            profile["home_window_length"],
        ):
            # Read the in-window activity probability.
            activity_probability = profile["active_prob_in"]
        else:
            # Read the out-of-window activity probability.
            activity_probability = profile["active_prob_out"]
        # Skip the step when the customer is inactive.
        if rng.random() >= activity_probability:
            # Move to the next step.
            continue
        # Draw one plus a Poisson extra, matching step01.
        transaction_count = 1 + _poisson(rng, BATCH_EXTRA_POISSON_LAMBDA)
        # Apply the same normal per-step cap as step01.
        transaction_count = min(transaction_count, MAX_NORMAL_TX_PER_STEP)
        # Add the step once per transaction at this step.
        slots.extend([step] * transaction_count)
    # Return the chronological slot list.
    return slots


# Generate ordinary post-history background rows for every customer.
def generate_background_events(customer_accounts, profiles, account_histories,
                               states, mule_accounts, mule_set, merchant_sampler,
                               customer_sampler, compromised_set, onset_by_account,
                               rng):
    # Start with no background events.
    events = []
    # Visit every customer in sorted order.
    for account in sorted(customer_accounts):
        # Read the customer's profile.
        profile = profiles[account]
        # Read the first ATO step for compromised accounts.
        ato_onset = onset_by_account.get(account)
        # Start background activity at the first post-history step.
        first_step = VALIDATION_START
        # Default background activity to the last test step.
        last_step = TEST_END
        # Stop background activity before the first ATO step for compromised accounts.
        if ato_onset is not None:
            # Keep only steps strictly before the ATO onset.
            last_step = min(last_step, ato_onset - 1)
        # Build activity slots with the same model used by step01.
        steps = _background_steps(profile, first_step, last_step, rng)
        # Visit every activity slot in chronological order.
        for step in steps:
            # Draw a normal recipient.
            recipient, recipient_kind = _sample_normal_recipient(
                account,
                profile,
                states[account],
                mule_accounts,
                mule_set,
                merchant_sampler,
                customer_sampler,
                rng,
            )
            # Draw a normal-looking amount.
            amount = _normal_amount(
                account_histories[account]["median_amount"],
                profile,
                rng,
            )
            # Draw a normal-looking type.
            transaction_type = _draw_type(profile, rng)
            # Append the background event.
            events.append(
                _make_event(
                    step,
                    account,
                    recipient,
                    amount,
                    transaction_type,
                    recipient_kind,
                    BACKGROUND_SCENARIO,
                    BACKGROUND_SIGNAL,
                    0,
                    int(account in compromised_set),
                )
            )
    # Return the background events.
    return events


# ---------------------------------------------------------
# PROCESSING AND OUTPUT
# ---------------------------------------------------------

# Copy recipient state so ATO, lookalike, and background generation stay independent.
def copy_states(states):
    # Start with an empty copied map.
    copied = {}
    # Visit customers in sorted order.
    for account in sorted(states):
        # Copy the favourite list and seen set for this account.
        copied[account] = {
            # Keep an independent favourite list.
            "favourites": list(states[account]["favourites"]),
            # Keep an independent seen set.
            "seen": set(states[account]["seen"]),
        }
    # Return the copied state map.
    return copied


# Shuffle events inside each step while keeping the step order fixed.
def shuffle_events_within_steps(events, rng):
    # Group events by step in ascending step order.
    grouped = {}
    # Visit events in a deterministic initial order.
    for event in sorted(
        events,
        key=lambda item: (item["step"], item["nameOrig"], item["nameDest"]),
    ):
        # Add the event to its step bucket.
        grouped.setdefault(event["step"], []).append(event)
    # Start the ordered event list.
    ordered = []
    # Visit steps in ascending order.
    for step in sorted(grouped):
        # Copy the bucket so shuffling does not alter the grouped map.
        bucket = list(grouped[step])
        # Shuffle same-step events with the seeded RNG.
        rng.shuffle(bucket)
        # Append the shuffled bucket to the final order.
        ordered.extend(bucket)
    # Return the globally ordered events.
    return ordered


# Convert post-history events into exported rows and update balances.
def process_post_events(history, events, balances, rng):
    # Shuffle same-step events while preserving chronological steps.
    ordered_events = shuffle_events_within_steps(events, rng)
    # Start event numbering after the normal-history maximum.
    next_sequence = int(history["event_sequence"].max()) + 1
    # Start with no exported rows.
    rows = []
    # Process every post-history event in its final order.
    for event in ordered_events:
        # Read the sender.
        sender = event["nameOrig"]
        # Read the recipient.
        recipient = event["nameDest"]
        # Require a known sender balance.
        if sender not in balances:
            # Raise because every post-history sender must have a history balance.
            raise ValueError(f"Unknown sender balance for {sender}.")
        # Read the recipient balance, defaulting unseen recipients to zero.
        recipient_old = round(float(balances.get(recipient, 0.0)), CENT_PRECISION)
        # Read and round the sender opening balance.
        sender_old = round(float(balances[sender]), CENT_PRECISION)
        # Read and round the event amount.
        amount = round(float(event["amount"]), CENT_PRECISION)
        # Reject non-finite or non-positive amounts.
        if not math.isfinite(amount) or amount <= 0:
            # Raise because the row cannot be processed safely.
            raise ValueError(f"Invalid amount for {sender} at step {event['step']}.")
        # Reject self-transfers.
        if sender == recipient:
            # Raise because self-transfers are forbidden.
            raise ValueError(f"Self-transfer for {sender} at step {event['step']}.")
        # Reject amounts larger than the sender can afford.
        if amount > sender_old:
            # Drop only filler background rows because they are not scenario targets.
            if event["ato_scenario"] == BACKGROUND_SCENARIO:
                # Move to the next event without consuming an event sequence.
                continue
            # Raise because ATO and lookalike rows must not be silently changed.
            raise ValueError(
                f"Insufficient balance for {sender} at step {event['step']}: "
                f"amount={amount}, balance={sender_old}, "
                f"scenario={event['ato_scenario']}."
            )
        # Compute the sender closing balance.
        sender_new = round(sender_old - amount, CENT_PRECISION)
        # Compute the recipient closing balance.
        recipient_new = round(recipient_old + amount, CENT_PRECISION)
        # Reject a negative sender balance.
        if sender_new < 0:
            # Raise because balances must stay nonnegative.
            raise ValueError(f"Negative sender balance for {sender}.")
        # Reject a negative recipient balance.
        if recipient_new < 0:
            # Raise because balances must stay nonnegative.
            raise ValueError(f"Negative recipient balance for {recipient}.")
        # Update the sender balance before the next event is processed.
        balances[sender] = sender_new
        # Update the recipient balance before the next event is processed.
        balances[recipient] = recipient_new
        # Append the exported row with all v1 and audit columns.
        rows.append({
            # Keep the event step.
            "step": int(event["step"]),
            # Keep the contiguous processing sequence.
            "event_sequence": next_sequence,
            # Keep the transaction type.
            "type": event["type"],
            # Keep the cent-rounded amount.
            "amount": amount,
            # Keep the sender.
            "nameOrig": sender,
            # Record the sender opening balance.
            "oldbalanceOrg": sender_old,
            # Record the sender closing balance.
            "newbalanceOrig": sender_new,
            # Keep the recipient.
            "nameDest": recipient,
            # Record the recipient opening balance.
            "oldbalanceDest": recipient_old,
            # Record the recipient closing balance.
            "newbalanceDest": recipient_new,
            # Keep the PaySim fraud label null for synthetic rows.
            "isFraud": None,
            # Keep the PaySim flagged label null for synthetic rows.
            "isFlaggedFraud": None,
            # Keep the ATO label.
            "isATO": int(event["isATO"]),
            # Keep the scenario label.
            "ato_scenario": event["ato_scenario"],
            # Mark every row as synthetic.
            "dataset_source": "synthetic",
            # Keep the compromised-account label.
            "account_compromised": int(event["account_compromised"]),
            # Record the window label.
            "window": window_label_for_step(event["step"]),
            # Record the audit recipient kind.
            "recipient_kind": event["recipient_kind"],
            # Record the single signal or mixed pair.
            "ato_signals": event["ato_signals"],
        })
        # Advance the global event sequence.
        next_sequence += 1
    # Convert the rows to a DataFrame with the required schema.
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


# Build a deterministic human-readable summary of the combined dataset.
def build_summary(combined, history_rows):
    # Count all rows.
    total_rows = int(len(combined))
    # Count post-history rows.
    post_rows = total_rows - history_rows
    # Count validation rows.
    validation_rows = int((combined["window"] == "validation").sum())
    # Count test rows.
    test_rows = int((combined["window"] == "test").sum())
    # Count all ATO rows.
    ato_rows = int((combined["isATO"] == 1).sum())
    # Count distinct ATO senders.
    ato_accounts = int(combined.loc[combined["isATO"] == 1, "nameOrig"].nunique())
    # Count distinct lookalike senders.
    lookalike_accounts = int(
        combined.loc[
            combined["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS),
            "nameOrig",
        ].nunique()
    )
    # Count deliberate lookalike rows.
    lookalike_rows = int(
        combined["ato_scenario"].isin(LOOKALIKE_SCENARIO_LABELS).sum()
    )
    # Start the summary lines.
    lines = [
        # Keep the legacy title and omit runtime so existing summary hashes stay stable.
        "Synthetic v2 combined dataset summary",
        # Report the total row count.
        f"total_rows={total_rows}",
        # Report the history row count.
        f"history_rows={history_rows}",
        # Report the post-history row count.
        f"post_history_rows={post_rows}",
        # Report the validation row count.
        f"validation_rows={validation_rows}",
        # Report the test row count.
        f"test_rows={test_rows}",
        # Report the ATO row count.
        f"ato_rows={ato_rows}",
        # Report the compromised-account count.
        f"ato_accounts={ato_accounts}",
        # Report the lookalike row count.
        f"lookalike_rows={lookalike_rows}",
        # Report the lookalike account count.
        f"lookalike_accounts={lookalike_accounts}",
        # Add a blank line before scenarios.
        "",
        # Add the ATO scenario heading.
        "ATO rows by scenario and window",
    ]
    # Report each ATO scenario in fixed order.
    for scenario in ATO_SCENARIO_LABELS:
        # Select this scenario's ATO rows.
        scenario_rows = combined.loc[
            (combined["ato_scenario"] == scenario) & (combined["isATO"] == 1)
        ]
        # Count validation rows for this scenario.
        validation_count = int((scenario_rows["window"] == "validation").sum())
        # Count test rows for this scenario.
        test_count = int((scenario_rows["window"] == "test").sum())
        # Add the scenario counts.
        lines.append(
            f"{scenario}: validation={validation_count}, test={test_count}, "
            f"total={len(scenario_rows)}"
        )
    # Add a blank line before lookalikes.
    lines.append("")
    # Add the lookalike heading.
    lines.append("Lookalike rows by scenario")
    # Report each lookalike scenario in fixed order.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Count rows for this lookalike scenario.
        count = int((combined["ato_scenario"] == scenario).sum())
        # Add the lookalike count.
        lines.append(f"{scenario}: rows={count}")
    # Add a trailing newline to the summary.
    return "\n".join(lines) + "\n"


# Write the combined CSV and deterministic summary.
def write_outputs(combined, summary_text, output_dir):
    # Resolve the output directory.
    output_path = Path(output_dir)
    # Create the output directory when needed.
    output_path.mkdir(parents=True, exist_ok=True)
    # Resolve the combined CSV path.
    csv_path = output_path / SYNTHETIC_ATO_FILE.name
    # Resolve the summary path.
    summary_path = output_path / SYNTHETIC_ATO_SUMMARY_FILE.name
    # Write the combined CSV without the pandas index.
    combined.to_csv(csv_path, index=False)
    # Write the deterministic summary with UTF-8 encoding.
    summary_path.write_text(summary_text, encoding="utf-8")
    # Return both paths for the caller's report.
    return csv_path, summary_path


# Generate the full combined dataset and write both outputs.
def run(normal_input, output_dir, seed):
    # Record the start time for the console report only.
    started = time.perf_counter()
    # Load and validate the normal history and profiles.
    history, profiles_frame = load_inputs(normal_input)
    # Build the final seeded ID mapping used by step01 at write time.
    mapping = build_account_id_mapping(seed)
    # Build the inverse mapping so step02 works on canonical IDs internally.
    inverse_mapping = invert_account_id_mapping(mapping)
    # Restore canonical sender and recipient IDs in the loaded history.
    history = relabel_account_ids(history, inverse_mapping)
    # Restore canonical customer IDs and favourites in the loaded profiles.
    profiles_frame = profiles_frame.copy()
    # Map the customer ID back to its canonical value.
    profiles_frame["customer_id"] = (
        profiles_frame["customer_id"]
        .map(inverse_mapping)
        .fillna(profiles_frame["customer_id"])
    )
    # Map each favourite recipient back to its canonical value.
    profiles_frame["favourite_recipients"] = profiles_frame[
        "favourite_recipients"
    ].map(
        lambda value: "|".join(
            inverse_mapping.get(favourite, favourite)
            for favourite in str(value).split("|")
            if favourite
        )
    )
    # Build the profile map.
    profiles = build_profile_map(profiles_frame)
    # Summarize observed normal behaviour for every sender.
    account_histories = build_account_histories(history)
    # Build the base recipient state.
    base_states = build_states(profiles, account_histories)
    # Reconstruct the history closing balances.
    balances = reconstruct_balances(history)
    # Create the canonical customer, merchant, and mule pools.
    customer_accounts, merchant_accounts, mule_accounts = generate_accounts()
    # Require every profiled customer to exist in the canonical pool.
    if set(profiles) != set(customer_accounts):
        # Raise because scenario generation needs one profile per customer.
        raise ValueError("Profiles do not match the canonical customer pool.")
    # Build the mule set for audit classification.
    mule_set = set(mule_accounts)
    # Build the merchant recipient sampler.
    merchant_sampler = _build_sampler(merchant_accounts, MERCHANT_ZIPF_EXPONENT)
    # Build the customer recipient sampler.
    customer_sampler = _build_sampler(customer_accounts, CUSTOMER_ZIPF_EXPONENT)
    # Create one seeded random source for the entire run.
    rng = random.Random(seed)
    # Assign disjoint compromised and lookalike cohorts.
    ato_cohorts, lookalike_cohorts, compromised_set, lookalike_set = assign_cohorts(
        customer_accounts,
        rng,
    )
    # Require compromised and lookalike cohorts to stay disjoint.
    if compromised_set & lookalike_set:
        # Raise because the spec forbids overlapping cohorts.
        raise ValueError("Compromised and lookalike cohorts overlap.")
    # Create independent state copies for each event family.
    ato_states = copy_states(base_states)
    # Create the lookalike state copy.
    lookalike_states = copy_states(base_states)
    # Create the background state copy.
    background_states = copy_states(base_states)
    # Start with no post-history events.
    post_events = []
    # Track the first ATO step for every compromised account.
    onset_by_account = {}
    # Generate ATO events by scenario and window.
    for scenario in ATO_SCENARIO_LABELS:
        # Visit validation before test so the cohort split stays fixed.
        for window_label in ("validation", "test"):
            # Read this scenario-window account list.
            accounts = ato_cohorts[scenario][window_label]
            # Visit accounts in sorted cohort order.
            for cohort_index, account in enumerate(accounts):
                # Read the account profile.
                profile = profiles[account]
                # Read the observed normal-history median.
                observed_median = account_histories[account]["median_amount"]
                # Generate this account's ATO events.
                account_events, onset = generate_ato_account_events(
                    account,
                    scenario,
                    window_label,
                    cohort_index,
                    profile,
                    observed_median,
                    ato_states[account],
                    mule_accounts,
                    mule_set,
                    merchant_sampler,
                    customer_sampler,
                    rng,
                )
                # Record the onset used by background truncation.
                onset_by_account[account] = onset
                # Add the account events to the post-history list.
                post_events.extend(account_events)
    # Generate lookalike events by scenario and window.
    for scenario in LOOKALIKE_SCENARIO_LABELS:
        # Visit validation before test so the cohort split stays fixed.
        for window_label in ("validation", "test"):
            # Read this scenario-window account list.
            accounts = lookalike_cohorts[scenario][window_label]
            # Visit accounts in sorted cohort order.
            for account in accounts:
                # Read the account profile.
                profile = profiles[account]
                # Read the observed normal-history median.
                observed_median = account_histories[account]["median_amount"]
                # Generate this account's lookalike events.
                post_events.extend(
                    generate_lookalike_account_events(
                        account,
                        scenario,
                        window_label,
                        profile,
                        observed_median,
                        lookalike_states[account],
                        mule_accounts,
                        mule_set,
                        merchant_sampler,
                        customer_sampler,
                        rng,
                    )
                )
    # Generate ordinary background rows for every eligible customer.
    post_events.extend(
        generate_background_events(
            customer_accounts,
            profiles,
            account_histories,
            background_states,
            mule_accounts,
            mule_set,
            merchant_sampler,
            customer_sampler,
            compromised_set,
            onset_by_account,
            rng,
        )
    )
    # Process post-history events into rows and update balances.
    post_frame = process_post_events(history, post_events, balances, rng)
    # Combine history and post-history rows in global order.
    combined = pd.concat([history, post_frame], ignore_index=True)
    # Require the combined row count to match the two source counts.
    if len(combined) != len(history) + len(post_frame):
        # Raise because a concatenation unexpectedly dropped rows.
        raise ValueError("Combined row count does not match source row counts.")
    # Require the combined steps to be chronological.
    if not combined["step"].is_monotonic_increasing:
        # Raise because the output must be ordered by step.
        raise ValueError("Combined dataset is not ordered by step.")
    # Require unique and contiguous event sequence values.
    expected_sequences = list(range(1, len(combined) + 1))
    # Stop when the global sequence is broken.
    if combined["event_sequence"].tolist() != expected_sequences:
        # Raise because later features rely on the global sequence.
        raise ValueError("Combined event_sequence is not contiguous.")
    # Build the deterministic summary text.
    summary_text = build_summary(combined, len(history))
    # Apply the final seeded relabel mapping only at write time.
    combined_out = relabel_account_ids(combined, mapping)
    # Write both output files.
    csv_path, summary_path = write_outputs(combined_out, summary_text, output_dir)
    # Measure the runtime for the console only.
    elapsed = time.perf_counter() - started
    # Return the frames, paths, and runtime for reporting.
    return combined, post_frame, csv_path, summary_path, elapsed


# Parse command-line options and run the generator.
def main(argv=None):
    # Create the argument parser.
    parser = argparse.ArgumentParser(
        description="Generate synthetic ATO, lookalike, and background rows."
    )
    # Add the normal-history input option.
    parser.add_argument(
        "--normal-input",
        default=str(SYNTHETIC_ATO_DATA_DIR / "normal_account_histories.csv"),
        help="Path to normal_account_histories.csv.",
    )
    # Add the output-directory option.
    parser.add_argument(
        "--output-dir",
        default=str(SYNTHETIC_ATO_DATA_DIR),
        help="Directory for synthetic_ato_transactions.csv and its summary.",
    )
    # Add the seed option.
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed for the single random source.",
    )
    # Parse the options.
    args = parser.parse_args(argv)
    # Run the generator.
    combined, post_frame, csv_path, summary_path, elapsed = run(
        args.normal_input,
        args.output_dir,
        args.seed,
    )
    # Report the row counts and output paths.
    print(f"Combined rows: {len(combined):,}")
    # Report the post-history row count.
    print(f"Post-history rows: {len(post_frame):,}")
    # Report the combined CSV path.
    print(f"Wrote: {csv_path}")
    # Report the summary path.
    print(f"Wrote: {summary_path}")
    # Report the runtime without writing it into the summary file.
    print(f"Runtime: {elapsed:.2f}s")
    # Return success.
    return 0


# Run the CLI when this module is executed directly.
if __name__ == "__main__":
    # Exit with the generator's status.
    raise SystemExit(main())
