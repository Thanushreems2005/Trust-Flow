# Purpose: Provide one stateful engine that emits the frozen IEEE-CIS M1-M4 features from state before each event.
# Inputs: One event dict at a time with a transaction id, event order, hour bucket, entity key, and raw fields.
# Outputs: A dict of all M1-M4 features plus manifest rows for the configured encoder vocabulary.
# How to run: Import IEEECISStateEngine and call process_event(event) for each event in (step, event_sequence) order.
# Used by: src/feature_engineering/ieee_cis/build_feature_tables.py, verify.py, and the IEEE-CIS feature tests.

# Use bisect for the expanding sorted amount list and the prior median rule.
import bisect

# Use heapq for the sliding window maximum with lazy deletion.
import heapq

# Use math for log1p, NaN checks, and the sample standard deviation.
import math

# Use deque so old window entries leave in constant amortised time.
from collections import Counter, deque

# Use regular expressions to sanitise category names into portable column names.
import re

# Import every frozen setting from the IEEE-CIS feature config.
from src.feature_engineering.ieee_cis.config import (
    COLD_START_PRIOR_COUNT,
    ENTITY_KEY_SEPARATOR,
    GRAPH_WINDOW_STEPS,
    LAYER_NAMES,
    M1_CATEGORICAL_COLUMNS,
    M1_OTHER_MISSING_COLUMNS,
    MIN_CATEGORY_FREQUENCY,
    WINDOW_STEPS,
)

# The engine accepts exactly these event keys; labels and raw keys are rejected.
ALLOWED_EVENT_KEYS = frozenset(
    {
        "TransactionID",
        "event_sequence",
        "step",
        "entity_key",
        "amount",
        "ProductCD",
        "addr2",
        "dist1",
        "dist2",
        "P_emaildomain",
        "R_emaildomain",
    }
)

# Name the label and raw columns so an accidental leak input gets a clear error.
FORBIDDEN_EVENT_KEYS = frozenset(
    {
        "isFraud",
        "isFlaggedFraud",
        "TransactionDT",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "DeviceInfo",
        "DeviceType",
        "id_30",
        "id_31",
        "id_33",
    }
)


# Return True when a value is missing, covering None and floating NaN without pandas.
def _is_missing(value) -> bool:
    # Treat None as missing.
    if value is None:
        # Return the missing result.
        return True
    # Try the floating-point NaN test for numeric values.
    try:
        # Use math.isnan for Python and numpy floating values.
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        # Treat every other type as present.
        return False


# Convert a raw category value into a stable label string, or None when missing.
def category_label(value):
    # Treat a missing value as no label.
    if _is_missing(value):
        # Return None so the encoder can route the row to the missing column.
        return None
    # Try to read the value as a float so integer-valued numbers get stable labels.
    try:
        # Convert numeric-like values to float.
        number = float(value)
    except (TypeError, ValueError):
        # Keep non-numeric strings unchanged.
        return str(value)
    # Treat a NaN float as missing.
    if math.isnan(number):
        # Return None for the missing value.
        return None
    # Use an integer label for integer-valued numbers such as address ids.
    if number.is_integer():
        # Return the integer text without a trailing decimal point.
        return str(int(number))
    # Return the float text for non-integer numeric values.
    return str(number)


# Sanitise a category label into letters, digits, and underscores for a column name.
def _sanitize_label(label) -> str:
    # Replace every run of unsupported characters with one underscore.
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", str(label)).strip("_")
    # Fall back to a readable token when the label has no usable characters.
    return cleaned or "value"


# Join complete key components into a proxy key, or return None when any part is missing.
def entity_key_from_values(values):
    # Convert each component to a stable label.
    labels = [category_label(value) for value in values]
    # A single missing component means the row has no entity.
    if any(label is None for label in labels):
        # Return None so the engine treats the row as having no entity.
        return None
    # Join the component labels into one deterministic key string.
    return ENTITY_KEY_SEPARATOR.join(labels)


# Build the fixed M2 manifest rows from the frozen definitions.
def _build_m2_specs():
    # Start with the cold-start history flag.
    specs = [
        (
            "has_history",
            "m2_velocity",
            "entity prior transactions >= 5",
            "0 when fewer than 5 prior",
            "int8",
        )
    ]
    # Add every windowed count, amount aggregate, and distinct product count.
    for window_size in WINDOW_STEPS:
        # Count prior entity transactions inside this window.
        specs.append(
            (
                f"entity_tx_count_{window_size}",
                "m2_velocity",
                f"prior entity transaction count in window {window_size}",
                "0 when the window is empty or the key is incomplete",
                "float64",
            )
        )
        # Sum prior entity amounts inside this window.
        specs.append(
            (
                f"entity_amount_sum_{window_size}",
                "m2_velocity",
                f"sum of prior entity amounts in window {window_size}",
                "0 when the window is empty or the key is incomplete",
                "float64",
            )
        )
        # Average prior entity amounts inside this window.
        specs.append(
            (
                f"entity_amount_mean_{window_size}",
                "m2_velocity",
                f"mean of prior entity amounts in window {window_size}",
                "NaN when the window is empty or the key is incomplete",
                "float64",
            )
        )
        # Take the maximum prior entity amount inside this window.
        specs.append(
            (
                f"entity_amount_max_{window_size}",
                "m2_velocity",
                f"maximum prior entity amount in window {window_size}",
                "NaN when the window is empty or the key is incomplete",
                "float64",
            )
        )
        # Count distinct prior products inside this window.
        specs.append(
            (
                f"entity_distinct_product_{window_size}",
                "m2_velocity",
                f"distinct prior entity ProductCD values in window {window_size}",
                "0 when the window is empty or the key is incomplete",
                "float64",
            )
        )
    # Add the time since the previous entity transaction in hours.
    specs.append(
        (
            "entity_steps_since_last_tx",
            "m2_velocity",
            "current step minus the entity's last prior transaction step",
            "NaN when the entity has no prior transaction or the key is incomplete",
            "float64",
        )
    )
    # Return the ordered M2 rows.
    return specs


# Build the fixed M3 manifest rows from the frozen definitions.
def _build_m3_specs():
    # Return every behaviour feature in a stable order.
    return [
        (
            "amount_to_prior_median",
            "m3_behaviour",
            "amount / prior entity median",
            "NaN when fewer than 5 prior or the prior median is 0",
            "float64",
        ),
        (
            "amount_to_prior_mean",
            "m3_behaviour",
            "amount / prior entity mean",
            "NaN when fewer than 5 prior or the prior mean is 0",
            "float64",
        ),
        (
            "amount_zscore",
            "m3_behaviour",
            "(amount - prior entity mean) / prior entity sample standard deviation",
            "NaN when fewer than 5 prior or the sample standard deviation is 0",
            "float64",
        ),
        (
            "new_product_flag",
            "m3_behaviour",
            "1 if ProductCD is non-missing and unseen in strictly earlier history, else 0",
            "NaN when ProductCD is missing or fewer than 5 prior",
            "float64",
        ),
        (
            "new_addr2_flag",
            "m3_behaviour",
            "1 if addr2 is non-missing and unseen in strictly earlier history, else 0",
            "NaN when addr2 is missing or fewer than 5 prior",
            "float64",
        ),
        (
            "new_r_emaildomain_flag",
            "m3_behaviour",
            "1 if R_emaildomain is non-missing and unseen in strictly earlier history, else 0",
            "NaN when R_emaildomain is missing or fewer than 5 prior",
            "float64",
        ),
        (
            "new_p_emaildomain_flag",
            "m3_behaviour",
            "1 if P_emaildomain is non-missing and unseen in strictly earlier history, else 0",
            "NaN when P_emaildomain is missing or fewer than 5 prior",
            "float64",
        ),
        (
            "prior_product_share",
            "m3_behaviour",
            "share of prior entity transactions with the current ProductCD",
            "NaN when fewer than 5 prior",
            "float64",
        ),
    ]


# Build the fixed M4 manifest rows from the frozen definitions.
def _build_m4_specs():
    # Return every graph feature in a stable order.
    return [
        (
            "source_out_degree_24",
            "m4_graph",
            "distinct recipient nodes reached by the source in the prior 24 steps",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "source_out_degree_168",
            "m4_graph",
            "distinct recipient nodes reached by the source in the prior 168 steps",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "source_out_degree_total",
            "m4_graph",
            "distinct recipient nodes ever reached by the source before this event",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "recipient_in_degree_24",
            "m4_graph",
            "distinct source nodes that reached the recipient in the prior 24 steps",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "recipient_in_degree_168",
            "m4_graph",
            "distinct source nodes that reached the recipient in the prior 168 steps",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "recipient_in_degree_total",
            "m4_graph",
            "distinct source nodes that ever reached the recipient before this event",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "new_edge_flag",
            "m4_graph",
            "1 if the source-to-recipient edge never appeared in strictly earlier history, else 0",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "prior_edge_count",
            "m4_graph",
            "number of strictly earlier transactions on the same source-to-recipient edge",
            "NaN when R_emaildomain or the entity key is missing",
            "float64",
        ),
        (
            "recipient_novelty_ratio",
            "m4_graph",
            "prior_edge_count / recipient_in_degree_total",
            "NaN when R_emaildomain or the entity key is missing, or the denominator is 0",
            "float64",
        ),
    ]


# Freeze the fixed M2, M3, and M4 manifest rows.
M2_SPECS = _build_m2_specs()

# Freeze the fixed M3 manifest rows.
M3_SPECS = _build_m3_specs()

# Freeze the fixed M4 manifest rows.
M4_SPECS = _build_m4_specs()

# Derive the ordered M2 feature names.
M2_FEATURE_COLUMNS = tuple(spec[0] for spec in M2_SPECS)

# Derive the ordered M3 feature names.
M3_FEATURE_COLUMNS = tuple(spec[0] for spec in M3_SPECS)

# Derive the ordered M4 feature names.
M4_FEATURE_COLUMNS = tuple(spec[0] for spec in M4_SPECS)


# Remove duplicate column names by appending a stable numeric suffix.
def _unique_column_name(base_name, used_names) -> str:
    # Use the base name when it is still free.
    if base_name not in used_names:
        # Reserve the base name.
        used_names.add(base_name)
        # Return the accepted name.
        return base_name
    # Find the next free numeric suffix.
    suffix = 2
    # Increase the suffix until the name is free.
    while f"{base_name}_{suffix}" in used_names:
        # Advance the suffix.
        suffix += 1
    # Build the final unique name.
    final_name = f"{base_name}_{suffix}"
    # Reserve the final name.
    used_names.add(final_name)
    # Return the accepted name.
    return final_name


# Learn the train-window M1 one-hot vocabulary and encode M1 rows from it.
class M1Encoder:
    # Store the learned vocabulary, column maps, feature order, and manifest rows.
    __slots__ = (
        "vocab",
        "feature_columns",
        "m1_specs",
        "_vocab_columns",
        "_other_columns",
        "_missing_columns",
        "_column_groups",
    )

    # Build an encoder from an explicit vocabulary and column layout.
    def __init__(self, vocab, feature_columns, m1_specs, vocab_columns, other_columns, missing_columns, column_groups):
        # Keep the ordered vocabulary per categorical column.
        self.vocab = vocab
        # Keep the ordered M1 feature column names.
        self.feature_columns = tuple(feature_columns)
        # Keep the ordered M1 manifest rows.
        self.m1_specs = tuple(m1_specs)
        # Keep the label-to-column map per categorical column.
        self._vocab_columns = vocab_columns
        # Keep the other column name per categorical column.
        self._other_columns = other_columns
        # Keep the missing column name per categorical column.
        self._missing_columns = missing_columns
        # Keep every generated column per categorical column for zero initialisation.
        self._column_groups = column_groups

    # Learn the vocabulary from counted category labels.
    @classmethod
    def _from_counts(cls, counts_by_column, total_rows, min_frequency):
        # Keep one vocabulary and column group per categorical column.
        vocab = {}
        # Keep the label-to-column maps.
        vocab_columns = {}
        # Keep the other column names.
        other_columns = {}
        # Keep the missing column names.
        missing_columns = {}
        # Keep the generated column groups.
        column_groups = {}
        # Keep every used column name to avoid collisions after sanitising.
        used_names = set()
        # Build the numeric M1 columns first.
        feature_columns = ["amount", "log_amount"]
        # Build the M1 manifest rows for the numeric fields.
        m1_specs = [
            ("amount", "m1_transaction", "TransactionAmt", "none", "float64"),
            ("log_amount", "m1_transaction", "log1p(TransactionAmt)", "none", "float64"),
        ]
        # Learn each categorical column in the frozen order.
        for column_name in M1_CATEGORICAL_COLUMNS:
            # Read this column's label counts.
            counts = counts_by_column.get(column_name, Counter())
            # Sort labels by descending count then label for deterministic columns.
            ordered_labels = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            # ProductCD keeps every train value; the other columns keep values at or above the threshold.
            if column_name == "ProductCD":
                # Keep every label seen in the train window.
                kept_labels = [label for label, _ in ordered_labels]
            else:
                # Keep only labels whose train share clears the one-percent threshold.
                kept_labels = [
                    label
                    for label, count in ordered_labels
                    if total_rows > 0 and (count / total_rows) >= min_frequency
                ]
            # Keep the ordered labels for the report and tests.
            vocab[column_name] = tuple(kept_labels)
            # Build the label-to-column map for this column.
            label_map = {}
            # Keep every generated column name for this column.
            group = []
            # Add one column per kept label.
            for label in kept_labels:
                # Build the portable base name.
                base_name = f"{column_name}__{_sanitize_label(label)}"
                # Make the name unique across the whole M1 layer.
                column = _unique_column_name(base_name, used_names)
                # Map the label to its column.
                label_map[label] = column
                # Add the column to the group.
                group.append(column)
                # Add the column to the ordered feature list.
                feature_columns.append(column)
                # Add one manifest row for this category.
                m1_specs.append(
                    (
                        column,
                        "m1_transaction",
                        f"one-hot of {column_name} category {label}",
                        "0 or 1, defined whenever the value is present",
                        "int8",
                    )
                )
            # Store the label map.
            vocab_columns[column_name] = label_map
            # Add other and missing columns for the non-ProductCD categorical fields.
            if column_name in M1_OTHER_MISSING_COLUMNS:
                # Build the other column name.
                other_column = _unique_column_name(f"{column_name}__other", used_names)
                # Build the missing column name.
                missing_column = _unique_column_name(f"{column_name}__missing", used_names)
                # Add the other column.
                group.append(other_column)
                # Add the missing column.
                group.append(missing_column)
                # Add the other column to the feature list.
                feature_columns.append(other_column)
                # Add the missing column to the feature list.
                feature_columns.append(missing_column)
                # Add the other manifest row.
                m1_specs.append(
                    (
                        other_column,
                        "m1_transaction",
                        f"1 for seen {column_name} values outside the train vocabulary or unseen in train",
                        "0 or 1, defined whenever the value is present",
                        "int8",
                    )
                )
                # Add the missing manifest row.
                m1_specs.append(
                    (
                        missing_column,
                        "m1_transaction",
                        f"1 when {column_name} is missing",
                        "0 or 1, defined whenever the value is missing",
                        "int8",
                    )
                )
            else:
                # ProductCD has no other or missing column.
                other_column = None
                # ProductCD has no missing column.
                missing_column = None
            # Store the other column for this categorical field.
            other_columns[column_name] = other_column
            # Store the missing column for this categorical field.
            missing_columns[column_name] = missing_column
            # Store the full generated group.
            column_groups[column_name] = tuple(group)
            # Insert dist1 and dist2 after addr2 in the frozen M1 order.
            if column_name == "addr2":
                # Add the two distance features after the address group.
                feature_columns.extend(["dist1", "dist2"])
                # Add the distance manifest rows.
                m1_specs.extend(
                    [
                        ("dist1", "m1_transaction", "dist1 passthrough", "none", "float64"),
                        ("dist2", "m1_transaction", "dist2 passthrough", "none", "float64"),
                    ]
                )
        # Return the assembled encoder.
        return cls(
            vocab=vocab,
            feature_columns=feature_columns,
            m1_specs=m1_specs,
            vocab_columns=vocab_columns,
            other_columns=other_columns,
            missing_columns=missing_columns,
            column_groups=column_groups,
        )

    # Learn the vocabulary from an iterable of row mappings.
    @classmethod
    def from_rows(cls, rows, min_frequency=MIN_CATEGORY_FREQUENCY):
        # Start one counter per categorical column.
        counts_by_column = {column_name: Counter() for column_name in M1_CATEGORICAL_COLUMNS}
        # Count the training rows.
        total_rows = 0
        # Walk every training row once.
        for row in rows:
            # Count this row.
            total_rows += 1
            # Count each categorical label.
            for column_name in M1_CATEGORICAL_COLUMNS:
                # Read the stable label or None.
                label = category_label(row.get(column_name))
                # Count only present labels.
                if label is not None:
                    # Increment this label's count.
                    counts_by_column[column_name][label] += 1
        # Build the encoder from the counts.
        return cls._from_counts(counts_by_column, total_rows, min_frequency)

    # Learn the vocabulary from a pandas training frame.
    @classmethod
    def from_frame(cls, frame, min_frequency=MIN_CATEGORY_FREQUENCY):
        # Count the training rows.
        total_rows = int(len(frame))
        # Start one counter per categorical column.
        counts_by_column = {}
        # Count each categorical column with a vectorised map.
        for column_name in M1_CATEGORICAL_COLUMNS:
            # Convert this column to stable labels.
            labels = frame[column_name].map(category_label)
            # Count the present labels.
            counts_by_column[column_name] = Counter(labels.dropna().tolist())
        # Build the encoder from the counts.
        return cls._from_counts(counts_by_column, total_rows, min_frequency)

    # Encode one row into the full M1 feature dict.
    def encode(self, row):
        # Start the result with the numeric M1 fields.
        result = {}
        # Read the raw amount and keep NaN as NaN.
        amount = float(row["amount"]) if not _is_missing(row.get("amount")) else float("nan")
        # Emit the raw amount.
        result["amount"] = amount
        # Emit log1p(amount) or NaN.
        result["log_amount"] = math.log1p(amount) if not math.isnan(amount) else float("nan")
        # Emit the first distance unchanged.
        result["dist1"] = float(row["dist1"]) if not _is_missing(row.get("dist1")) else float("nan")
        # Emit the second distance unchanged.
        result["dist2"] = float(row["dist2"]) if not _is_missing(row.get("dist2")) else float("nan")
        # Encode each categorical column.
        for column_name in M1_CATEGORICAL_COLUMNS:
            # Zero every column in this categorical group first.
            for column in self._column_groups[column_name]:
                # Initialise the one-hot value to zero.
                result[column] = 0
            # Read the stable label or None.
            label = category_label(row.get(column_name))
            # Route the value to the missing, vocabulary, or other column.
            if label is None:
                # Read the missing column name.
                missing_column = self._missing_columns[column_name]
                # Set the missing indicator when the column exists.
                if missing_column is not None:
                    # Mark the value as missing.
                    result[missing_column] = 1
            elif label in self._vocab_columns[column_name]:
                # Set the matching vocabulary column.
                result[self._vocab_columns[column_name][label]] = 1
            else:
                # Read the other column name.
                other_column = self._other_columns[column_name]
                # Set the other indicator when the column exists.
                if other_column is not None:
                    # Mark the value as other.
                    result[other_column] = 1
        # Return the full M1 dict.
        return result


# Track one entity sliding window with amounts, products, and a lazy maximum heap.
class _EntityWindow:
    # Remove the per-instance dict because many windows are created.
    __slots__ = ("_events", "amount_sum", "_product_counts", "_amount_counts", "_max_heap")

    # Start an empty window.
    def __init__(self) -> None:
        # Keep (step, amount, product) in arrival order.
        self._events = deque()
        # Keep the running amount sum.
        self.amount_sum = 0.0
        # Count products for the distinct-product query.
        self._product_counts = {}
        # Count live amounts so the lazy maximum heap can drop stale entries.
        self._amount_counts = {}
        # Keep a min-heap of negative amounts for the maximum.
        self._max_heap = []

    # Add one prior event to this window.
    def append(self, step, amount, product) -> None:
        # Store the event so it can be evicted later.
        self._events.append((step, amount, product))
        # Update the running amount sum.
        self.amount_sum += amount
        # Count the product.
        self._product_counts[product] = self._product_counts.get(product, 0) + 1
        # Count the amount.
        self._amount_counts[amount] = self._amount_counts.get(amount, 0) + 1
        # Push the negative amount for the maximum query.
        heapq.heappush(self._max_heap, -amount)

    # Drop every event older than the inclusive lower window bound.
    def evict_before(self, min_step) -> None:
        # Remove old events from the left while they fall outside the window.
        while self._events and self._events[0][0] < min_step:
            # Read and remove the oldest event.
            _, amount, product = self._events.popleft()
            # Remove its amount from the running sum.
            self.amount_sum -= amount
            # Decrement the product count and drop the key when it reaches zero.
            remaining_product = self._product_counts[product] - 1
            # Keep or drop the product key.
            if remaining_product:
                # Store the reduced product count.
                self._product_counts[product] = remaining_product
            else:
                # Drop the product key when it leaves the window.
                del self._product_counts[product]
            # Decrement the amount count and drop the key when it reaches zero.
            remaining_amount = self._amount_counts[amount] - 1
            # Keep or drop the amount key.
            if remaining_amount:
                # Store the reduced amount count.
                self._amount_counts[amount] = remaining_amount
            else:
                # Drop the amount key when it leaves the window.
                del self._amount_counts[amount]

    # Return the number of prior events in the window.
    def count(self) -> int:
        # The queue length is the window count.
        return len(self._events)

    # Return the number of distinct products in the window.
    def distinct_products(self) -> int:
        # The number of live product keys is the distinct count.
        return len(self._product_counts)

    # Return the maximum amount in the window, or NaN when the window is empty.
    def max_amount(self):
        # Drop stale heap entries whose amount no longer occurs in the window.
        while self._max_heap and self._amount_counts.get(-self._max_heap[0], 0) == 0:
            # Remove the stale maximum entry.
            heapq.heappop(self._max_heap)
        # Return NaN when no event remains.
        if not self._max_heap:
            # Return the empty-window value.
            return float("nan")
        # Return the current maximum amount.
        return float(-self._max_heap[0])


# Track one entity's order-prior state and its four sliding windows.
class _EntityState:
    # Remove the per-instance dict because many entity states are created.
    __slots__ = (
        "prior_count",
        "last_step",
        "amount_sum",
        "amount_sq_sum",
        "sorted_amounts",
        "product_counts",
        "products_ever",
        "addr2_ever",
        "p_email_ever",
        "r_email_ever",
        "windows",
        "pending_step",
        "pending_events",
    )

    # Start a brand-new entity with empty history.
    def __init__(self) -> None:
        # Count strictly earlier entity transactions, including earlier same-step rows.
        self.prior_count = 0
        # Remember the last prior entity step.
        self.last_step = None
        # Keep the running amount sum for the prior mean.
        self.amount_sum = 0.0
        # Keep the running amount-square sum for the prior sample standard deviation.
        self.amount_sq_sum = 0.0
        # Keep prior amounts sorted for the expanding median.
        self.sorted_amounts = []
        # Count prior product uses for the prior product share.
        self.product_counts = {}
        # Remember every prior product for the new-product flag.
        self.products_ever = set()
        # Remember every prior addr2 label for the new-address flag.
        self.addr2_ever = set()
        # Remember every prior purchaser email label.
        self.p_email_ever = set()
        # Remember every prior recipient email label.
        self.r_email_ever = set()
        # Create window trackers lazily so single-event entities never allocate them.
        self.windows = None
        # Remember which step the pending same-step buffer belongs to.
        self.pending_step = None
        # Buffer same-step events so windows exclude the current step.
        self.pending_events = []

    # Advance the windows to the current step.
    def prepare_step(self, step) -> None:
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older events into the window trackers.
            self._flush_pending()
        # Start a fresh buffer whenever the step changes.
        if self.pending_step != step:
            # Record the new step.
            self.pending_step = step
            # Reset the buffer because the previous step is now fully prior.
            self.pending_events = []
        # Evict old entries only when windows already exist.
        if self.windows is not None:
            # Walk every window size.
            for window_size, window in self.windows.items():
                # Keep steps from step - window_size through step - 1.
                window.evict_before(step - window_size)

    # Move buffered same-step events into every window.
    def _flush_pending(self) -> None:
        # Do nothing when no prior event is buffered.
        if not self.pending_events:
            # Return without creating windows for a single-event entity.
            return
        # Create the window trackers only when a prior event must be stored.
        if self.windows is None:
            # Build one window per frozen window size.
            self.windows = {window_size: _EntityWindow() for window_size in WINDOW_STEPS}
        # Replay every buffered event in order.
        for pending_step, pending_amount, pending_product in self.pending_events:
            # Add the event to every window.
            for window in self.windows.values():
                # Store the event in this window.
                window.append(pending_step, pending_amount, pending_product)
        # Clear the buffer after the step has advanced.
        self.pending_events = []

    # Return the prior median amount.
    def prior_median(self):
        # Count the prior amounts.
        count = len(self.sorted_amounts)
        # Return NaN when no prior amount exists.
        if count == 0:
            # Return the undefined value.
            return float("nan")
        # Use the middle value when the count is odd.
        if count % 2 == 1:
            # Return the middle sorted amount.
            return float(self.sorted_amounts[count // 2])
        # Average the two middle values when the count is even.
        midpoint = count // 2
        # Return the two-value average.
        return (self.sorted_amounts[midpoint - 1] + self.sorted_amounts[midpoint]) / 2.0

    # Update order-prior state after features for the current event are computed.
    def record(self, step, amount, product, addr2_label, p_label, r_label) -> None:
        # Count this event as prior for every later event.
        self.prior_count += 1
        # Remember this step as the latest prior step.
        self.last_step = step
        # Add the amount to the running sum.
        self.amount_sum += amount
        # Add the squared amount to the running square sum.
        self.amount_sq_sum += amount * amount
        # Insert the amount into the sorted list for future medians.
        bisect.insort(self.sorted_amounts, amount)
        # Count the product for future shares.
        self.product_counts[product] = self.product_counts.get(product, 0) + 1
        # Remember the product for future new-product flags.
        self.products_ever.add(product)
        # Remember a present address value.
        if addr2_label is not None:
            # Add the address label to the seen set.
            self.addr2_ever.add(addr2_label)
        # Remember a present purchaser email.
        if p_label is not None:
            # Add the purchaser email label to the seen set.
            self.p_email_ever.add(p_label)
        # Remember a present recipient email.
        if r_label is not None:
            # Add the recipient email label to the seen set.
            self.r_email_ever.add(r_label)
        # Buffer the event so windows include it only after the step advances.
        self.pending_events.append((step, amount, product))


# Track one distinct-value sliding window for graph degrees.
class _DistinctWindow:
    # Remove the per-instance dict because many graph windows are created.
    __slots__ = ("_events", "_counts")

    # Start an empty distinct-value window.
    def __init__(self) -> None:
        # Keep (step, value) in arrival order.
        self._events = deque()
        # Count live values for the distinct query.
        self._counts = {}

    # Add one value to the window.
    def append(self, step, value) -> None:
        # Store the event so it can be evicted later.
        self._events.append((step, value))
        # Count the value.
        self._counts[value] = self._counts.get(value, 0) + 1

    # Drop every event older than the inclusive lower window bound.
    def evict_before(self, min_step) -> None:
        # Remove old events from the left.
        while self._events and self._events[0][0] < min_step:
            # Read and remove the oldest event.
            _, value = self._events.popleft()
            # Decrement the value count.
            remaining = self._counts[value] - 1
            # Keep or drop the value key.
            if remaining:
                # Store the reduced count.
                self._counts[value] = remaining
            else:
                # Drop the value when it leaves the window.
                del self._counts[value]

    # Return the number of distinct live values.
    def distinct(self) -> int:
        # The number of live keys is the distinct count.
        return len(self._counts)


# Track one source's total recipients and graph windows.
class _SourceState:
    # Remove the per-instance dict because many source states are created.
    __slots__ = ("total_recipients", "windows", "pending_step", "pending_events")

    # Start a brand-new source with no recipients.
    def __init__(self) -> None:
        # Remember every recipient ever reached for the total out-degree.
        self.total_recipients = set()
        # Create graph windows lazily.
        self.windows = None
        # Remember which step the pending buffer belongs to.
        self.pending_step = None
        # Buffer same-step edges so graph windows exclude the current step.
        self.pending_events = []

    # Advance the graph windows to the current step.
    def prepare_step(self, step) -> None:
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older edges into the windows.
            self._flush_pending()
        # Start a fresh buffer whenever the step changes.
        if self.pending_step != step:
            # Record the new step.
            self.pending_step = step
            # Reset the same-step buffer.
            self.pending_events = []
        # Evict old entries only when windows already exist.
        if self.windows is not None:
            # Walk every graph window size.
            for window_size, window in self.windows.items():
                # Keep steps from step - window_size through step - 1.
                window.evict_before(step - window_size)

    # Move buffered same-step edges into every graph window.
    def _flush_pending(self) -> None:
        # Do nothing when no edge is buffered.
        if not self.pending_events:
            # Return without allocating windows.
            return
        # Create the graph windows only when a prior edge must be stored.
        if self.windows is None:
            # Build one window per frozen graph window size.
            self.windows = {window_size: _DistinctWindow() for window_size in GRAPH_WINDOW_STEPS}
        # Replay every buffered edge in order.
        for pending_step, pending_recipient in self.pending_events:
            # Add the edge to every graph window.
            for window in self.windows.values():
                # Store the recipient in this window.
                window.append(pending_step, pending_recipient)
        # Clear the buffer after the step has advanced.
        self.pending_events = []

    # Update order-prior graph state after features for the current event are computed.
    def record(self, step, recipient) -> None:
        # Remember the recipient for the total out-degree.
        self.total_recipients.add(recipient)
        # Buffer the edge so windows include it only after the step advances.
        self.pending_events.append((step, recipient))


# Track one recipient's total sources and graph windows.
class _RecipientState:
    # Remove the per-instance dict because many recipient states are created.
    __slots__ = ("total_sources", "windows", "pending_step", "pending_events")

    # Start a brand-new recipient with no sources.
    def __init__(self) -> None:
        # Remember every source ever seen for the total in-degree.
        self.total_sources = set()
        # Create graph windows lazily.
        self.windows = None
        # Remember which step the pending buffer belongs to.
        self.pending_step = None
        # Buffer same-step edges so graph windows exclude the current step.
        self.pending_events = []

    # Advance the graph windows to the current step.
    def prepare_step(self, step) -> None:
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older edges into the windows.
            self._flush_pending()
        # Start a fresh buffer whenever the step changes.
        if self.pending_step != step:
            # Record the new step.
            self.pending_step = step
            # Reset the same-step buffer.
            self.pending_events = []
        # Evict old entries only when windows already exist.
        if self.windows is not None:
            # Walk every graph window size.
            for window_size, window in self.windows.items():
                # Keep steps from step - window_size through step - 1.
                window.evict_before(step - window_size)

    # Move buffered same-step edges into every graph window.
    def _flush_pending(self) -> None:
        # Do nothing when no edge is buffered.
        if not self.pending_events:
            # Return without allocating windows.
            return
        # Create the graph windows only when a prior edge must be stored.
        if self.windows is None:
            # Build one window per frozen graph window size.
            self.windows = {window_size: _DistinctWindow() for window_size in GRAPH_WINDOW_STEPS}
        # Replay every buffered edge in order.
        for pending_step, pending_source in self.pending_events:
            # Add the edge to every graph window.
            for window in self.windows.values():
                # Store the source in this window.
                window.append(pending_step, pending_source)
        # Clear the buffer after the step has advanced.
        self.pending_events = []

    # Update order-prior graph state after features for the current event are computed.
    def record(self, step, source) -> None:
        # Remember the source for the total in-degree.
        self.total_sources.add(source)
        # Buffer the edge so windows include it only after the step advances.
        self.pending_events.append((step, source))


# Build an all-NaN feature dict for a list of feature names.
def _nan_features(names):
    # Map every feature name to NaN.
    return {name: float("nan") for name in names}


# Provide the single stateful IEEE-CIS engine required by the frozen feature definitions.
class IEEECISStateEngine:
    # Remove the per-instance dict because the engine holds only a few state fields.
    __slots__ = (
        "encoder",
        "layer_columns",
        "_entities",
        "_sources",
        "_recipients",
        "_edge_counts",
        "_last_key",
    )

    # Start with no entity, source, recipient, or edge state.
    def __init__(self, encoder: M1Encoder) -> None:
        # Keep the learned M1 encoder.
        self.encoder = encoder
        # Expose the ordered feature columns for each layer.
        self.layer_columns = {
            "m1_transaction": encoder.feature_columns,
            "m2_velocity": M2_FEATURE_COLUMNS,
            "m3_behaviour": M3_FEATURE_COLUMNS,
            "m4_graph": M4_FEATURE_COLUMNS,
        }
        # Keep one entity state per complete proxy key.
        self._entities = {}
        # Keep one source state per complete proxy key used in the graph.
        self._sources = {}
        # Keep one recipient state per non-missing R_emaildomain value.
        self._recipients = {}
        # Count strictly earlier transactions per (source, recipient) edge.
        self._edge_counts = {}
        # Remember the last (step, event_sequence) so out-of-order input is rejected.
        self._last_key = None

    # Return the ordered manifest rows for all four layers.
    def manifest_rows(self):
        # Combine the learned M1 rows with the fixed M2-M4 rows.
        return list(self.encoder.m1_specs) + list(M2_SPECS) + list(M3_SPECS) + list(M4_SPECS)

    # Validate and extract every allowed event field.
    def _read_event(self, event):
        # Find any required keys that are missing.
        missing_keys = ALLOWED_EVENT_KEYS - set(event.keys())
        # Fail clearly when a required field is omitted.
        if missing_keys:
            # Name the missing keys in the error.
            raise ValueError(f"event is missing required columns: {sorted(missing_keys)}")
        # Find any extra keys, which may be labels or raw identifiers.
        extra_keys = set(event.keys()) - ALLOWED_EVENT_KEYS
        # Fail clearly when anything outside the contract is passed.
        if extra_keys:
            # Split the extras into known forbidden columns for a useful message.
            forbidden = sorted(extra_keys & FORBIDDEN_EVENT_KEYS)
            # Report the forbidden columns when any are present.
            if forbidden:
                # Raise with the exact forbidden column names.
                raise ValueError(f"event contains forbidden columns: {forbidden}")
            # Reject any other extra key because the contract is exact.
            raise ValueError(f"event contains unsupported columns: {sorted(extra_keys)}")
        # Parse the step as an integer.
        step = int(event["step"])
        # Parse the event sequence as an integer.
        event_sequence = int(event["event_sequence"])
        # Read the transaction id for the output key only.
        transaction_id = int(event["TransactionID"])
        # Read the complete entity key or None.
        entity_key = event["entity_key"]
        # Read the amount as a float.
        amount = float(event["amount"])
        # Read the product code as text.
        product = str(event["ProductCD"])
        # Convert the address to a stable label or None.
        addr2_label = category_label(event.get("addr2"))
        # Convert the purchaser email to a stable label or None.
        p_label = category_label(event.get("P_emaildomain"))
        # Convert the recipient email to a stable label or None.
        r_label = category_label(event.get("R_emaildomain"))
        # Return the parsed tuple.
        return (
            step,
            event_sequence,
            transaction_id,
            entity_key,
            amount,
            product,
            addr2_label,
            p_label,
            r_label,
        )

    # Get or create the entity state for a complete key.
    def _entity_for(self, entity_key):
        # Look up existing entity state.
        entity = self._entities.get(entity_key)
        # Create empty state the first time this entity appears.
        if entity is None:
            # Build a fresh entity state.
            entity = _EntityState()
            # Store it for later events.
            self._entities[entity_key] = entity
        # Return the entity state.
        return entity

    # Get or create the source state for a complete key.
    def _source_for(self, entity_key):
        # Look up existing source state.
        source = self._sources.get(entity_key)
        # Create empty state the first time this source appears.
        if source is None:
            # Build a fresh source state.
            source = _SourceState()
            # Store it for later events.
            self._sources[entity_key] = source
        # Return the source state.
        return source

    # Get or create the recipient state for a recipient label.
    def _recipient_for(self, recipient):
        # Look up existing recipient state.
        recipient_state = self._recipients.get(recipient)
        # Create empty state the first time this recipient appears.
        if recipient_state is None:
            # Build a fresh recipient state.
            recipient_state = _RecipientState()
            # Store it for later events.
            self._recipients[recipient] = recipient_state
        # Return the recipient state.
        return recipient_state

    # Compute the M2 velocity features for one complete-key event.
    def _m2_features(self, entity, step):
        # Build the result with the cold-start flag.
        features = {"has_history": 1 if entity.prior_count >= COLD_START_PRIOR_COUNT else 0}
        # Add each window's count, sum, mean, maximum, and distinct product count.
        for window_size in WINDOW_STEPS:
            # Read the lazily created window, or None when no prior event exists.
            window = entity.windows.get(window_size) if entity.windows is not None else None
            # Read the window count.
            count = window.count() if window is not None else 0
            # Emit the window count.
            features[f"entity_tx_count_{window_size}"] = float(count)
            # Emit the window amount sum.
            features[f"entity_amount_sum_{window_size}"] = (
                float(window.amount_sum) if window is not None else 0.0
            )
            # Emit the window mean or NaN when the window is empty.
            features[f"entity_amount_mean_{window_size}"] = (
                float(window.amount_sum / count) if count > 0 else float("nan")
            )
            # Emit the window maximum or NaN when the window is empty.
            features[f"entity_amount_max_{window_size}"] = (
                window.max_amount() if window is not None and count > 0 else float("nan")
            )
            # Emit the distinct product count.
            features[f"entity_distinct_product_{window_size}"] = float(
                window.distinct_products() if window is not None else 0
            )
        # Emit the time since the previous entity transaction in hours.
        features["entity_steps_since_last_tx"] = (
            float(step - entity.last_step) if entity.last_step is not None else float("nan")
        )
        # Return the M2 feature dict.
        return features

    # Compute the M3 behaviour features for one complete-key event.
    def _m3_features(self, entity, amount, product, addr2_label, p_label, r_label):
        # Start from an all-NaN result.
        features = _nan_features(M3_FEATURE_COLUMNS)
        # Read the number of prior entity transactions in strict event order.
        prior_count = entity.prior_count
        # Every baseline-dependent feature needs at least the cold-start threshold.
        if prior_count < COLD_START_PRIOR_COUNT:
            # Return the cold-start NaNs.
            return features
        # Compute the prior median.
        prior_median = entity.prior_median()
        # Compute the prior mean.
        prior_mean = entity.amount_sum / prior_count
        # Compute the prior sample variance with ddof=1.
        variance = (entity.amount_sq_sum - prior_count * prior_mean * prior_mean) / (prior_count - 1)
        # Clamp tiny negative values caused by floating-point cancellation.
        variance = max(variance, 0.0)
        # Compute the prior sample standard deviation.
        prior_std = math.sqrt(variance)
        # Emit the ratio to the prior median when the median is non-zero.
        if prior_median != 0:
            # Divide the amount by the prior median.
            features["amount_to_prior_median"] = amount / prior_median
        # Emit the ratio to the prior mean when the mean is non-zero.
        if prior_mean != 0:
            # Divide the amount by the prior mean.
            features["amount_to_prior_mean"] = amount / prior_mean
        # Emit the z-score when the sample standard deviation is non-zero.
        if prior_std > 0:
            # Centre and scale the amount.
            features["amount_zscore"] = (amount - prior_mean) / prior_std
        # Emit the new-product flag when the current product is present.
        if product is not None:
            # Mark unseen products.
            features["new_product_flag"] = 0.0 if product in entity.products_ever else 1.0
        # Emit the new-address flag only for a present address.
        if addr2_label is not None:
            # Mark unseen addresses.
            features["new_addr2_flag"] = 0.0 if addr2_label in entity.addr2_ever else 1.0
        # Emit the new-recipient-email flag only for a present value.
        if r_label is not None:
            # Mark unseen recipient emails.
            features["new_r_emaildomain_flag"] = 0.0 if r_label in entity.r_email_ever else 1.0
        # Emit the new-purchaser-email flag only for a present value.
        if p_label is not None:
            # Mark unseen purchaser emails.
            features["new_p_emaildomain_flag"] = 0.0 if p_label in entity.p_email_ever else 1.0
        # Emit the prior product share.
        features["prior_product_share"] = entity.product_counts.get(product, 0) / prior_count
        # Return the M3 feature dict.
        return features

    # Compute the M4 graph features for one complete-key event.
    def _m4_features(self, entity_key, step, r_label):
        # Start from an all-NaN result because a missing recipient creates no edge.
        features = _nan_features(M4_FEATURE_COLUMNS)
        # Return NaNs immediately when the recipient email is missing.
        if r_label is None:
            # Return the no-edge NaNs.
            return features
        # Look up the source state, which may not exist yet.
        source = self._sources.get(entity_key)
        # Look up the recipient state, which may not exist yet.
        recipient = self._recipient_for(r_label) if r_label in self._recipients else None
        # Advance the source windows when the source already exists.
        if source is not None:
            # Flush older same-step edges and evict old entries.
            source.prepare_step(step)
            # Emit the total source out-degree.
            features["source_out_degree_total"] = float(len(source.total_recipients))
            # Emit the 24-step and 168-step source out-degrees.
            for window_size in GRAPH_WINDOW_STEPS:
                # Read the lazily created graph window.
                window = source.windows.get(window_size) if source.windows is not None else None
                # Emit the distinct recipient count or zero.
                features[f"source_out_degree_{window_size}"] = float(
                    window.distinct() if window is not None else 0
                )
        else:
            # Emit zero source degrees when the source has no prior edge.
            features["source_out_degree_total"] = 0.0
            # Emit zero source window degrees.
            for window_size in GRAPH_WINDOW_STEPS:
                # Store the empty-window value.
                features[f"source_out_degree_{window_size}"] = 0.0
        # Advance the recipient windows when the recipient already exists.
        if recipient is not None:
            # Flush older same-step edges and evict old entries.
            recipient.prepare_step(step)
            # Emit the total recipient in-degree.
            features["recipient_in_degree_total"] = float(len(recipient.total_sources))
            # Emit the 24-step and 168-step recipient in-degrees.
            for window_size in GRAPH_WINDOW_STEPS:
                # Read the lazily created graph window.
                window = recipient.windows.get(window_size) if recipient.windows is not None else None
                # Emit the distinct source count or zero.
                features[f"recipient_in_degree_{window_size}"] = float(
                    window.distinct() if window is not None else 0
                )
        else:
            # Emit zero recipient degrees when the recipient has no prior edge.
            features["recipient_in_degree_total"] = 0.0
            # Emit zero recipient window degrees.
            for window_size in GRAPH_WINDOW_STEPS:
                # Store the empty-window value.
                features[f"recipient_in_degree_{window_size}"] = 0.0
        # Count strictly earlier transactions on this edge.
        prior_edge_count = self._edge_counts.get((entity_key, r_label), 0)
        # Emit the prior edge count.
        features["prior_edge_count"] = float(prior_edge_count)
        # Emit the new-edge flag.
        features["new_edge_flag"] = 1.0 if prior_edge_count == 0 else 0.0
        # Emit the recipient novelty ratio when the denominator is non-zero.
        if features["recipient_in_degree_total"] > 0:
            # Divide the prior edge count by the recipient in-degree.
            features["recipient_novelty_ratio"] = (
                prior_edge_count / features["recipient_in_degree_total"]
            )
        # Return the M4 feature dict.
        return features

    # Compute every M1-M4 feature from state before the event, then update state.
    def process_event(self, event):
        # Validate the event shape and extract the allowed fields.
        (
            step,
            event_sequence,
            transaction_id,
            entity_key,
            amount,
            product,
            addr2_label,
            p_label,
            r_label,
        ) = self._read_event(event)
        # Reject any event that moves backwards in (step, event_sequence) order.
        if self._last_key is not None and (step, event_sequence) < self._last_key:
            # Name both keys so the caller can see the ordering violation.
            raise ValueError(
                "out-of-order input: (step, event_sequence) must be non-decreasing; "
                f"got {(step, event_sequence)} after {self._last_key}"
            )
        # Remember this key as the latest processed event.
        self._last_key = (step, event_sequence)
        # Encode every M1 feature from the current row.
        features = self.encoder.encode(
            {
                "TransactionID": transaction_id,
                "amount": amount,
                "ProductCD": event["ProductCD"],
                "addr2": event.get("addr2"),
                "dist1": event.get("dist1"),
                "dist2": event.get("dist2"),
                "P_emaildomain": event.get("P_emaildomain"),
                "R_emaildomain": event.get("R_emaildomain"),
            }
        )
        # A row with an incomplete key (None or NaN from pandas) has no entity history.
        if _is_missing(entity_key):
            # Add the zero cold-start flag.
            features["has_history"] = 0
            # Add NaN for every M2 feature except the history flag.
            features.update(_nan_features([name for name in M2_FEATURE_COLUMNS if name != "has_history"]))
            # Add NaN for every M3 feature.
            features.update(_nan_features(M3_FEATURE_COLUMNS))
            # Add NaN for every M4 feature because no edge is created.
            features.update(_nan_features(M4_FEATURE_COLUMNS))
            # Return the feature dict without updating any history state.
            return features
        # Fetch or create the entity state.
        entity = self._entity_for(entity_key)
        # Advance the entity windows to the current step.
        entity.prepare_step(step)
        # Compute M2 from the pre-event entity state.
        features.update(self._m2_features(entity, step))
        # Compute M3 from the pre-event entity state.
        features.update(self._m3_features(entity, amount, product, addr2_label, p_label, r_label))
        # Compute M4 from the pre-event graph state.
        features.update(self._m4_features(entity_key, step, r_label))
        # Update the entity order-prior state and same-step buffer.
        entity.record(step, amount, product, addr2_label, p_label, r_label)
        # Update graph state only when the row has a recipient and therefore an edge.
        if r_label is not None:
            # Fetch or create the source state.
            source = self._source_for(entity_key)
            # Advance the source windows, which is idempotent after the query.
            source.prepare_step(step)
            # Record the recipient for total and window degrees.
            source.record(step, r_label)
            # Fetch or create the recipient state.
            recipient = self._recipient_for(r_label)
            # Advance the recipient windows, which is idempotent after the query.
            recipient.prepare_step(step)
            # Record the source for total and window degrees.
            recipient.record(step, entity_key)
            # Increment the strictly prior edge count for future rows.
            edge_key = (entity_key, r_label)
            # Store the incremented edge count.
            self._edge_counts[edge_key] = self._edge_counts.get(edge_key, 0) + 1
        # Return every M1-M4 feature for the driver and tests.
        return features
