# Purpose: Provide one stateful engine that emits every M1-M4 feature from state before each event, then updates state.
# Inputs: One event dict at a time with exactly step, event_sequence, nameOrig, nameDest, type, and amount.
# Outputs: A dict of all M1-M4 features plus module-level feature metadata used by the manifest.
# How to run: Import StateEngine and call process_event(event) for each event in (step, event_sequence) order.
# Used by: src/feature_engineering/step02_build_feature_tables.py and tests/test_features_engine.py.

# Use bisect for the expanding sorted amount list and the prior median rule from the spec.
import bisect

# Use math for log amount, the prior median average, and the off-hours surprisal.
import math

# Use deque so old window entries leave in constant amortised time.
from collections import deque

# Import every fixed setting from the shared feature config.
from src.feature_engineering.config import (
    BURST_SCALE_DAYS,
    COLD_START_PRIOR_COUNT,
    DAYS_PER_WEEK,
    HOURS_PER_DAY,
    LAYER_NAMES,
    OFF_HOURS_SMOOTHING,
    RARE_TYPE_SHARE_THRESHOLD,
    RECIPIENT_WINDOW_STEPS,
    STEPS_PER_DAY,
    TYPE_CATEGORIES,
    WINDOW_24,
    WINDOW_168,
    WINDOW_STEPS,
)

# The engine accepts only these six keys; balances, labels, and audit columns are rejected.
ALLOWED_EVENT_KEYS = frozenset(
    {"step", "event_sequence", "nameOrig", "nameDest", "type", "amount"}
)

# Name the label and audit columns so an accidental label input gets a clear error.
FORBIDDEN_EVENT_KEYS = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "isATO",
        "ato_scenario",
        "account_compromised",
        "dataset_source",
        "window",
        "recipient_kind",
        "ato_signals",
    }
)

# Name the balance columns so an accidental leak input also gets a clear error.
FORBIDDEN_BALANCE_KEYS = frozenset(
    {"oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}
)


# Track one sender window with entries, a running amount sum, and per-recipient counts.
class _SenderWindow:
    # Remove the per-instance __dict__ because PaySim creates millions of these windows.
    __slots__ = ("_events", "amount_sum", "_recipient_counts")

    # Start empty with a zero sum and no recipients.
    def __init__(self) -> None:
        # Keep (step, amount, recipient) in arrival order so the oldest entry is at the left.
        self._events = deque()
        # Keep the amount sum incrementally so a window sum is O(1).
        self.amount_sum = 0.0
        # Keep per-recipient counts so distinct recipients is O(1).
        self._recipient_counts = {}

    # Add one prior event to this window.
    def append(self, step: int, amount: float, recipient: str) -> None:
        # Store the event so it can be evicted later.
        self._events.append((step, amount, recipient))
        # Update the running amount sum.
        self.amount_sum += amount
        # Count the recipient so distinct-recipient queries stay O(1).
        self._recipient_counts[recipient] = self._recipient_counts.get(recipient, 0) + 1

    # Drop every entry older than the inclusive lower bound of the window.
    def evict_before(self, min_step: int) -> None:
        # Walk from the oldest entry while it falls outside the window.
        while self._events and self._events[0][0] < min_step:
            # Remove the oldest event and read its amount and recipient.
            _, amount, recipient = self._events.popleft()
            # Remove its amount from the running sum.
            self.amount_sum -= amount
            # Decrement the recipient count for distinct-recipient queries.
            remaining = self._recipient_counts[recipient] - 1
            # Keep the key only while at least one event still uses it.
            if remaining:
                # Store the reduced count.
                self._recipient_counts[recipient] = remaining
            else:
                # Drop the recipient when its last window event leaves.
                del self._recipient_counts[recipient]

    # Return the number of prior events in this window.
    def count(self) -> int:
        # The deque length is the window transaction count.
        return len(self._events)

    # Return the number of distinct prior recipients in this window.
    def distinct_recipients(self) -> int:
        # The number of live recipient keys is the distinct count.
        return len(self._recipient_counts)


# Track one recipient window as a queue of prior step values.
class _RecipientWindow:
    # Remove the per-instance __dict__ because PaySim creates millions of these windows.
    __slots__ = ("_steps",)

    # Start empty.
    def __init__(self) -> None:
        # Keep only step values because recipient windows need counts, not amounts.
        self._steps = deque()

    # Add one prior recipient event step.
    def append(self, step: int) -> None:
        # Store the step so it can be evicted later.
        self._steps.append(step)

    # Drop every entry older than the inclusive lower bound of the window.
    def evict_before(self, min_step: int) -> None:
        # Remove old steps from the left in amortised O(1) time.
        while self._steps and self._steps[0] < min_step:
            # Discard the oldest step.
            self._steps.popleft()

    # Return the number of prior recipient events in this window.
    def count(self) -> int:
        # The deque length is the window in-degree count.
        return len(self._steps)


# Hold all per-sender order-prior state and the four sender windows.
class _SenderState:
    # Remove the per-instance __dict__ because PaySim creates millions of sender states.
    __slots__ = (
        "prior_count",
        "last_step",
        "sorted_amounts",
        "type_counts",
        "hour_counts",
        "recipients_ever",
        "windows",
        "pending_step",
        "pending_events",
    )

    # Start a brand-new sender with empty history.
    def __init__(self) -> None:
        # Count every prior sender event, including earlier same-step events.
        self.prior_count = 0
        # Remember the last prior sender step for sender_steps_since_last_tx.
        self.last_step = None
        # Keep prior amounts sorted so the expanding prior median uses bisect.
        self.sorted_amounts = []
        # Count prior uses of each transaction type for the rare-type share.
        self.type_counts = {}
        # Count prior events in each hour bin for off-hours surprisal.
        self.hour_counts = [0] * HOURS_PER_DAY
        # Remember every recipient the sender ever paid for new_recipient_flag.
        self.recipients_ever = set()
        # Create window trackers lazily so single-event senders never allocate them.
        self.windows = None
        # Remember which step the pending same-step buffer belongs to.
        self.pending_step = None
        # Buffer same-step events so windows can exclude them until the step advances.
        self.pending_events = []

    # Prepare the sender for an event at the given step.
    def prepare_step(self, step: int) -> None:
        # Flush the old same-step buffer only after the event step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older events into the window trackers.
            self._flush_pending()
        # Start a fresh same-step buffer whenever the step changes.
        if self.pending_step != step:
            # Record the new step for this-step counting.
            self.pending_step = step
            # Reset the buffer because the previous step is now fully prior.
            self.pending_events = []
        # Evict entries only after at least one window has been created.
        if self.windows is not None:
            # Walk every existing window tracker.
            for window_size, window in self.windows.items():
                # Keep steps from step - window_size through step - 1.
                window.evict_before(step - window_size)

    # Move the buffered same-step events into every window tracker.
    def _flush_pending(self) -> None:
        # Do nothing when the sender has no buffered prior events.
        if not self.pending_events:
            # Return without creating windows for a single-event sender.
            return
        # Create the four window trackers only when a prior event must be stored.
        if self.windows is None:
            # Build one window tracker per window size from the spec.
            self.windows = {
                window_size: _SenderWindow() for window_size in WINDOW_STEPS
            }
        # Replay each buffered event in its original order.
        for pending_step, pending_amount, pending_recipient in self.pending_events:
            # Add the event to every sender window.
            for window in self.windows.values():
                # Store the event in this window.
                window.append(pending_step, pending_amount, pending_recipient)
        # Clear the buffer after the step has advanced.
        self.pending_events = []

    # Return the median of prior sender amounts.
    def prior_median(self) -> float:
        # Count the prior amounts to choose the median rule.
        count = len(self.sorted_amounts)
        # Use the middle value when the count is odd.
        if count % 2 == 1:
            # Return the middle sorted amount as a float.
            return float(self.sorted_amounts[count // 2])
        # Average the two middle values when the count is even.
        midpoint = count // 2
        # Return the two-value average.
        return (self.sorted_amounts[midpoint - 1] + self.sorted_amounts[midpoint]) / 2.0

    # Update order-prior state after features for the current event are computed.
    def record(self, step: int, amount: float, tx_type: str, recipient: str, hour: int) -> None:
        # Count this event as prior for all later events.
        self.prior_count += 1
        # Remember this step as the latest prior step.
        self.last_step = step
        # Insert this amount into the sorted list for future medians.
        bisect.insort(self.sorted_amounts, amount)
        # Count this type for future rare-type shares.
        self.type_counts[tx_type] = self.type_counts.get(tx_type, 0) + 1
        # Count this hour for future off-hours surprisal.
        self.hour_counts[hour] += 1
        # Remember this recipient for future new-recipient flags.
        self.recipients_ever.add(recipient)
        # Buffer this event so windows include it only after the step advances.
        self.pending_events.append((step, amount, recipient))


# Hold all per-recipient order-prior state and the recipient windows.
class _RecipientState:
    # Remove the per-instance __dict__ because PaySim creates millions of recipient states.
    __slots__ = (
        "in_degree_total",
        "senders_ever",
        "first_seen_step",
        "windows",
        "pending_step",
        "pending_steps",
    )

    # Start a brand-new recipient with empty history.
    def __init__(self) -> None:
        # Count every prior incoming transaction, including earlier same-step events.
        self.in_degree_total = 0
        # Remember every distinct prior sender for the total distinct-sender feature.
        self.senders_ever = set()
        # Remember the first step this account was seen as a recipient.
        self.first_seen_step = None
        # Create recipient window trackers lazily so single-event recipients never allocate them.
        self.windows = None
        # Remember which step the pending same-step buffer belongs to.
        self.pending_step = None
        # Buffer same-step steps so windows can exclude them until the step advances.
        self.pending_steps = []

    # Prepare the recipient for an event at the given step.
    def prepare_step(self, step: int) -> None:
        # Flush the old same-step buffer only after the event step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older steps into the window trackers.
            self._flush_pending()
        # Start a fresh same-step buffer whenever the step changes.
        if self.pending_step != step:
            # Record the new step for this-step exclusion.
            self.pending_step = step
            # Reset the buffer because the previous step is now fully prior.
            self.pending_steps = []
        # Evict entries only after at least one window has been created.
        if self.windows is not None:
            # Walk every existing window tracker.
            for window_size, window in self.windows.items():
                # Keep steps from step - window_size through step - 1.
                window.evict_before(step - window_size)

    # Move the buffered same-step steps into every recipient window.
    def _flush_pending(self) -> None:
        # Do nothing when the recipient has no buffered prior events.
        if not self.pending_steps:
            # Return without creating windows for a single-event recipient.
            return
        # Create the recipient window trackers only when a prior event must be stored.
        if self.windows is None:
            # Build one window tracker per recipient window from the spec.
            self.windows = {
                window_size: _RecipientWindow()
                for window_size in RECIPIENT_WINDOW_STEPS
            }
        # Replay each buffered step in its original order.
        for pending_step in self.pending_steps:
            # Add the step to every recipient window.
            for window in self.windows.values():
                # Store the step in this window.
                window.append(pending_step)
        # Clear the buffer after the step has advanced.
        self.pending_steps = []

    # Update order-prior state after features for the current event are computed.
    def record(self, step: int, sender: str) -> None:
        # Count this event as prior for all later events.
        self.in_degree_total += 1
        # Remember this sender for future distinct-sender counts.
        self.senders_ever.add(sender)
        # Remember the first step this account was seen as a recipient.
        if self.first_seen_step is None:
            # Store the first observed step only once.
            self.first_seen_step = step
        # Buffer this step so windows include it only after the step advances.
        self.pending_steps.append(step)


# Build the manifest rows in the exact feature order used by the layer tables.
def _build_feature_specs():
    # Start with an empty ordered list.
    specs = []
    # M1 amount is the raw transaction amount from the spec.
    specs.append(("amount", "m1_transaction", "amount", "none", "float64"))
    # M1 log_amount is the natural log of one plus the amount from the amended spec.
    specs.append(
        ("log_amount", "m1_transaction", "log1p(amount)", "none", "float64")
    )
    # M1 emits one fixed one-hot column for each transaction type.
    for type_name in TYPE_CATEGORIES:
        # Add the one-hot column with the spec formula and a stable integer dtype.
        specs.append(
            (
                f"type_{type_name}",
                "m1_transaction",
                "one-hot encoding of type",
                "none",
                "int8",
            )
        )
    # M1 hour_of_day is the step modulo 24 from the spec.
    specs.append(("hour_of_day", "m1_transaction", "step mod 24", "none", "int64"))
    # M1 day_of_week is whole days modulo 7 from the spec.
    specs.append(
        ("day_of_week", "m1_transaction", "(step div 24) mod 7", "none", "int64")
    )
    # M2 sender_prior_count counts every prior sender event.
    specs.append(
        (
            "sender_prior_count",
            "m2_velocity",
            "number of prior sender transactions",
            "none",
            "int64",
        )
    )
    # M2 has_history is the cold-start flag for at least five prior sender events.
    specs.append(
        (
            "has_history",
            "m2_velocity",
            "prior sender transactions >= 5",
            "none (flag)",
            "int8",
        )
    )
    # M2 emits three window features for each of the four window sizes.
    for window_size in WINDOW_STEPS:
        # Count prior sender events inside this window.
        specs.append(
            (
                f"sender_tx_count_{window_size}",
                "m2_velocity",
                f"prior sender transactions in window {window_size}",
                "none",
                "int64",
            )
        )
        # Sum prior sender amounts inside this window.
        specs.append(
            (
                f"sender_amount_sum_{window_size}",
                "m2_velocity",
                f"sum of prior sender amounts in window {window_size}",
                "none",
                "float64",
            )
        )
        # Count distinct prior recipients inside this window.
        specs.append(
            (
                f"sender_distinct_recipients_{window_size}",
                "m2_velocity",
                f"distinct prior recipients of the sender in window {window_size}",
                "none",
                "int64",
            )
        )
    # M2 sender_tx_count_this_step counts earlier events in the same step.
    specs.append(
        (
            "sender_tx_count_this_step",
            "m2_velocity",
            "sender transactions earlier in the same step",
            "none",
            "int64",
        )
    )
    # M2 sender_steps_since_last_tx is the gap from the previous sender step.
    specs.append(
        (
            "sender_steps_since_last_tx",
            "m2_velocity",
            "current step minus the sender's last prior transaction step",
            "none",
            "float64",
        )
    )
    # M3 amount_to_prior_median is the amount divided by the expanding prior median.
    specs.append(
        (
            "amount_to_prior_median",
            "m3_behaviour",
            "amount / expanding prior median of the sender",
            "NaN if cold",
            "float64",
        )
    )
    # M3 new_recipient_flag is defined even during cold start.
    specs.append(
        (
            "new_recipient_flag",
            "m3_behaviour",
            "1 if the sender never paid this recipient before, else 0",
            "defined also when cold",
            "int8",
        )
    )
    # M3 rare_type_flag compares the prior type share with the ten percent threshold.
    specs.append(
        (
            "rare_type_flag",
            "m3_behaviour",
            "1 if the sender's prior share of this type is below 10%, else 0",
            "NaN if cold",
            "float64",
        )
    )
    # M3 off_hours_surprisal uses the smoothed prior hour count.
    specs.append(
        (
            "off_hours_surprisal",
            "m3_behaviour",
            "-log((count of sender's prior transactions at this hour_of_day + 1) / (sender prior count + 24))",
            "NaN if cold",
            "float64",
        )
    )
    # M4 recipient_in_degree_24h counts prior incoming events in the last 24 steps.
    specs.append(
        (
            "recipient_in_degree_24h",
            "m4_graph",
            "prior transactions to the recipient in the last 24 steps",
            "none",
            "int64",
        )
    )
    # M4 recipient_in_degree_total counts every prior incoming event.
    specs.append(
        (
            "recipient_in_degree_total",
            "m4_graph",
            "prior transactions to the recipient",
            "none",
            "int64",
        )
    )
    # M4 recipient_in_degree_this_step counts earlier same-step incoming events.
    specs.append(
        (
            "recipient_in_degree_this_step",
            "m4_graph",
            "number of earlier same-step events to this recipient, in (step, event_sequence) order",
            "none",
            "int64",
        )
    )
    # M4 recipient_distinct_senders_total counts distinct prior incoming senders.
    specs.append(
        (
            "recipient_distinct_senders_total",
            "m4_graph",
            "distinct prior senders to the recipient",
            "none",
            "int64",
        )
    )
    # M4 recipient_age_steps is the age since the recipient was first seen.
    specs.append(
        (
            "recipient_age_steps",
            "m4_graph",
            "current step minus the first step the recipient was seen as a recipient; 0 if never",
            "none",
            "int64",
        )
    )
    # M4 recipient_burst_ratio compares the day window with the week window.
    specs.append(
        (
            "recipient_burst_ratio",
            "m4_graph",
            "recipient_in_degree_24h / (recipient prior transactions in the last 168 steps / 7 + 1)",
            "none",
            "float64",
        )
    )
    # Return the ordered manifest rows.
    return specs


# Freeze the ordered manifest metadata for the driver and tests.
FEATURE_SPECS = _build_feature_specs()

# Derive each layer's ordered feature columns from the same manifest metadata.
LAYER_FEATURE_COLUMNS = {
    layer: [spec[0] for spec in FEATURE_SPECS if spec[1] == layer]
    for layer in LAYER_NAMES
}


# Return log1p(amount) so a zero amount maps to zero as required by the amended spec.
def _log_amount(amount: float) -> float:
    # Apply the natural log of one plus the amount.
    return math.log1p(amount)


# Normalise an account identifier without losing the difference between strings and encoded ints.
def _normalise_account_id(value):
    # Keep string identifiers unchanged for the default unpruned path.
    if isinstance(value, str):
        # Return the identifier as-is.
        return value
    # Convert encoded integer identifiers to a plain Python int.
    return int(value)


# Provide the single stateful engine required by the feature spec.
class StateEngine:
    # Remove the per-instance __dict__ because the engine holds only a few state fields.
    __slots__ = (
        "_senders",
        "_recipients",
        "_last_key",
        "_keep_senders",
        "_keep_recipients",
        "_sender_remaining",
        "_recipient_remaining",
    )

    # Start with no senders, no recipients, and no previous event key.
    def __init__(
        self,
        keep_senders=None,
        keep_recipients=None,
        sender_remaining=None,
        recipient_remaining=None,
    ) -> None:
        # Keep one sender state per nameOrig.
        self._senders = {}
        # Keep one recipient state per nameDest.
        self._recipients = {}
        # Remember the last (step, event_sequence) so out-of-order input is rejected.
        self._last_key = None
        # Remember which senders must keep state; None means the unpruned default.
        self._keep_senders = keep_senders
        # Remember which recipients must keep state; None means the unpruned default.
        self._keep_recipients = keep_recipients
        # Keep per-sender remaining occurrence counters for offline freeing.
        self._sender_remaining = sender_remaining
        # Keep per-recipient remaining occurrence counters for offline freeing.
        self._recipient_remaining = recipient_remaining

    # Validate and extract the six allowed event fields.
    def _read_event(self, event):
        # Find any required keys that are missing from the event.
        missing_keys = ALLOWED_EVENT_KEYS - set(event.keys())
        # Fail clearly when the caller omits a required field.
        if missing_keys:
            # Name the missing keys in the error.
            raise ValueError(f"event is missing required columns: {sorted(missing_keys)}")
        # Find any extra keys, which may be labels, audits, or balances.
        extra_keys = set(event.keys()) - ALLOWED_EVENT_KEYS
        # Fail clearly when the caller passes anything outside the contract.
        if extra_keys:
            # Split the extras into known forbidden groups for a useful message.
            label_extras = sorted(extra_keys & FORBIDDEN_EVENT_KEYS)
            # Split out the balance extras too.
            balance_extras = sorted(extra_keys & FORBIDDEN_BALANCE_KEYS)
            # Report the forbidden groups when any are present.
            if label_extras or balance_extras:
                # Raise with the exact forbidden column names.
                raise ValueError(
                    "event contains forbidden label/audit or balance columns: "
                    f"labels={label_extras}, balances={balance_extras}"
                )
            # Reject any other extra key because the contract allows only six fields.
            raise ValueError(f"event contains unsupported columns: {sorted(extra_keys)}")
        # Parse the step as an integer for order checks and windows.
        step = int(event["step"])
        # Parse the event sequence as an integer for order checks.
        event_sequence = int(event["event_sequence"])
        # Read the sender identifier, keeping encoded integers as integers.
        name_orig = _normalise_account_id(event["nameOrig"])
        # Read the recipient identifier, keeping encoded integers as integers.
        name_dest = _normalise_account_id(event["nameDest"])
        # Read the transaction type as a string.
        tx_type = str(event["type"])
        # Read the amount as a float for all amount features.
        amount = float(event["amount"])
        # Return the parsed tuple to the caller.
        return step, event_sequence, name_orig, name_dest, tx_type, amount

    # Get or create the sender state for this nameOrig.
    def _sender_for(self, name_orig):
        # Look up existing sender state.
        sender = self._senders.get(name_orig)
        # Create empty state the first time this sender appears.
        if sender is None:
            # Build a fresh sender state.
            sender = _SenderState()
            # Store it only when this sender will be read again or pruning is disabled.
            if self._keep_senders is None or name_orig in self._keep_senders:
                # Store it for later events.
                self._senders[name_orig] = sender
        # Return the sender state.
        return sender

    # Get or create the recipient state for this nameDest.
    def _recipient_for(self, name_dest):
        # Look up existing recipient state.
        recipient = self._recipients.get(name_dest)
        # Create empty state the first time this recipient appears.
        if recipient is None:
            # Build a fresh recipient state.
            recipient = _RecipientState()
            # Store it only when this recipient will be read again or pruning is disabled.
            if self._keep_recipients is None or name_dest in self._keep_recipients:
                # Store it for later events.
                self._recipients[name_dest] = recipient
        # Return the recipient state.
        return recipient

    # Free a pruned sender right after its last occurrence in the sender role.
    def _release_sender(self, name_orig) -> None:
        # Do nothing unless the offline pruning counters were supplied.
        if self._sender_remaining is None:
            # Keep the unpruned default unchanged.
            return
        # Read how many sender occurrences remain for this account.
        remaining = self._sender_remaining.get(name_orig)
        # Do nothing for a single-occurrence account, which was never stored.
        if remaining is None:
            # Return without touching the shared state.
            return
        # Count the occurrence that was just processed.
        remaining -= 1
        # Drop the state when no occurrence remains.
        if remaining <= 0:
            # Forget the counter so the dict does not grow.
            del self._sender_remaining[name_orig]
            # Free the sender state right after its last occurrence.
            self._senders.pop(name_orig, None)
        else:
            # Store the reduced remaining counter.
            self._sender_remaining[name_orig] = remaining

    # Free a pruned recipient right after its last occurrence in the recipient role.
    def _release_recipient(self, name_dest) -> None:
        # Do nothing unless the offline pruning counters were supplied.
        if self._recipient_remaining is None:
            # Keep the unpruned default unchanged.
            return
        # Read how many recipient occurrences remain for this account.
        remaining = self._recipient_remaining.get(name_dest)
        # Do nothing for a single-occurrence account, which was never stored.
        if remaining is None:
            # Return without touching the shared state.
            return
        # Count the occurrence that was just processed.
        remaining -= 1
        # Drop the state when no occurrence remains.
        if remaining <= 0:
            # Forget the counter so the dict does not grow.
            del self._recipient_remaining[name_dest]
            # Free the recipient state right after its last occurrence.
            self._recipients.pop(name_dest, None)
        else:
            # Store the reduced remaining counter.
            self._recipient_remaining[name_dest] = remaining

    # Compute every M1-M4 feature from state before the event, then update state.
    def process_event(self, event):
        # Validate the event shape and extract the six allowed fields.
        step, event_sequence, name_orig, name_dest, tx_type, amount = self._read_event(
            event
        )
        # Reject any event that moves backwards in (step, event_sequence) order.
        if self._last_key is not None and (step, event_sequence) < self._last_key:
            # Name both keys so the caller can see the ordering violation.
            raise ValueError(
                "out-of-order input: (step, event_sequence) must be non-decreasing; "
                f"got {(step, event_sequence)} after {self._last_key}"
            )
        # Remember this key as the latest processed event.
        self._last_key = (step, event_sequence)
        # Fetch the sender state and advance its windows to the current step.
        sender = self._sender_for(name_orig)
        # Flush older same-step events, reset the buffer, and evict old window entries.
        sender.prepare_step(step)
        # Fetch the recipient state and advance its windows to the current step.
        recipient = self._recipient_for(name_dest)
        # Flush older same-step events, reset the buffer, and evict old window entries.
        recipient.prepare_step(step)
        # Compute the hour bin used by M1 and by the off-hours feature.
        hour_of_day = step % HOURS_PER_DAY
        # Compute the weekday index used by M1.
        day_of_week = (step // STEPS_PER_DAY) % DAYS_PER_WEEK
        # Start the feature dict with the M1 amount value.
        features = {"amount": amount}
        # Add the M1 log amount value.
        features["log_amount"] = _log_amount(amount)
        # Add one fixed one-hot column for each transaction type.
        for type_name in TYPE_CATEGORIES:
            # Set the current type's column to one and every other type column to zero.
            features[f"type_{type_name}"] = 1 if tx_type == type_name else 0
        # Add the M1 hour-of-day value.
        features["hour_of_day"] = hour_of_day
        # Add the M1 day-of-week value.
        features["day_of_week"] = day_of_week
        # Add the M2 prior sender event count.
        features["sender_prior_count"] = sender.prior_count
        # Add the M2 cold-start history flag.
        features["has_history"] = 1 if sender.prior_count >= COLD_START_PRIOR_COUNT else 0
        # Add each sender window count, amount sum, and distinct-recipient count.
        for window_size in WINDOW_STEPS:
            # Read lazily created windows, or use None when the sender has no prior event.
            window = (
                sender.windows[window_size] if sender.windows is not None else None
            )
            # Use zeroes for every window feature when no prior event exists.
            if window is None:
                # Add the empty-window transaction count.
                features[f"sender_tx_count_{window_size}"] = 0
                # Add the empty-window amount sum.
                features[f"sender_amount_sum_{window_size}"] = 0.0
                # Add the empty-window distinct-recipient count.
                features[f"sender_distinct_recipients_{window_size}"] = 0
            else:
                # Add the prior sender transaction count for this window.
                features[f"sender_tx_count_{window_size}"] = window.count()
                # Add the prior sender amount sum for this window.
                features[f"sender_amount_sum_{window_size}"] = window.amount_sum
                # Add the distinct prior recipient count for this window.
                features[f"sender_distinct_recipients_{window_size}"] = (
                    window.distinct_recipients()
                )
        # Add the count of earlier sender events in the same step.
        features["sender_tx_count_this_step"] = len(sender.pending_events)
        # Add the step gap from the last prior sender event, or NaN when there is none.
        if sender.last_step is None:
            # Use NaN because the gap is undefined without a prior event.
            features["sender_steps_since_last_tx"] = float("nan")
        else:
            # Subtract the last prior step from the current step.
            features["sender_steps_since_last_tx"] = step - sender.last_step
        # Determine whether the sender is in cold start before any current-event update.
        is_cold = sender.prior_count < COLD_START_PRIOR_COUNT
        # Add the amount ratio only when the sender is not cold and the median is nonzero.
        if is_cold:
            # Use NaN for every baseline-dependent cold-start feature.
            features["amount_to_prior_median"] = float("nan")
        else:
            # Compute the expanding prior median from the sorted prior amounts.
            prior_median = sender.prior_median()
            # Use NaN when a zero prior median makes the ratio undefined.
            if prior_median == 0:
                # Record the zero-median decision in the output.
                features["amount_to_prior_median"] = float("nan")
            else:
                # Divide the current amount by the prior median.
                features["amount_to_prior_median"] = amount / prior_median
        # Add the new-recipient flag even during cold start.
        features["new_recipient_flag"] = (
            0 if name_dest in sender.recipients_ever else 1
        )
        # Add the rare-type flag, or NaN when the sender is cold.
        if is_cold:
            # Use NaN because the prior type share is baseline-dependent.
            features["rare_type_flag"] = float("nan")
        else:
            # Compute the prior share of the current transaction type.
            type_share = sender.type_counts.get(tx_type, 0) / sender.prior_count
            # Mark the type rare only when the share is below the spec threshold.
            features["rare_type_flag"] = (
                1.0 if type_share < RARE_TYPE_SHARE_THRESHOLD else 0.0
            )
        # Add the off-hours surprisal, or NaN when the sender is cold.
        if is_cold:
            # Use NaN because the prior hour histogram is baseline-dependent.
            features["off_hours_surprisal"] = float("nan")
        else:
            # Read the smoothed prior count for this hour.
            smoothed_hour_count = sender.hour_counts[hour_of_day] + 1
            # Use the spec denominator of prior count plus 24 hourly bins.
            smoothed_prior_count = sender.prior_count + OFF_HOURS_SMOOTHING
            # Apply the negative log from the spec formula.
            features["off_hours_surprisal"] = -math.log(
                smoothed_hour_count / smoothed_prior_count
            )
        # Add the recipient 24-step in-degree, or zero when no window exists yet.
        features["recipient_in_degree_24h"] = (
            recipient.windows[WINDOW_24].count()
            if recipient.windows is not None
            else 0
        )
        # Add the total prior recipient in-degree.
        features["recipient_in_degree_total"] = recipient.in_degree_total
        # Add the count of earlier same-step events to this recipient.
        features["recipient_in_degree_this_step"] = len(recipient.pending_steps)
        # Add the distinct prior sender count for the recipient.
        features["recipient_distinct_senders_total"] = len(recipient.senders_ever)
        # Add the recipient age, or zero when the recipient was never seen before.
        if recipient.first_seen_step is None:
            # Use zero for a never-seen recipient as required by the spec.
            features["recipient_age_steps"] = 0
        else:
            # Subtract the first seen step from the current step.
            features["recipient_age_steps"] = step - recipient.first_seen_step
        # Read the recipient 168-step in-degree, or zero when no window exists yet.
        recipient_in_degree_168 = (
            recipient.windows[WINDOW_168].count()
            if recipient.windows is not None
            else 0
        )
        # Compute the smoothed week-window denominator from the spec.
        burst_denominator = (
            recipient_in_degree_168 / BURST_SCALE_DAYS + 1
        )
        # Divide the day-window in-degree by the smoothed week-window denominator.
        features["recipient_burst_ratio"] = (
            features["recipient_in_degree_24h"] / burst_denominator
        )
        # Update sender order-prior state only after all features are computed.
        sender.record(step, amount, tx_type, name_dest, hour_of_day)
        # Update recipient order-prior state only after all features are computed.
        recipient.record(step, name_orig)
        # Free the sender after its last offline occurrence in the sender role.
        self._release_sender(name_orig)
        # Free the recipient after its last offline occurrence in the recipient role.
        self._release_recipient(name_dest)
        # Return every M1-M4 feature for the driver and tests.
        return features
