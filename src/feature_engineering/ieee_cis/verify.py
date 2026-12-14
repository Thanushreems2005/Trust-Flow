# Purpose: Provide independent recompute, feature-name audit, and single-feature AUC helpers for IEEE-CIS I2.
# Inputs: The sorted core transaction frame, the frozen feature tables, and the train-window labels only.
# Outputs: Recompute mismatch counts, name-audit violations, and a full per-feature train AUC table.
# How to run: python -m src.feature_engineering.ieee_cis.verify --input data/external/ieee_cis/train_transaction.csv
# Used by: the Round I2 leak checks and docs/ieee-cis-features.md.

# Parse command-line options without touching any file.
import argparse

# Use bisect for the expanding sorted prior-amount list in the naive recompute.
import bisect

# Use hashlib for the frozen feature-table SHA-256 record.
import hashlib

# Use a heap for the lazy window maximum in the naive recompute.
import heapq

# Use math for NaN and finite checks in the naive recompute.
import math

# Use a deque for the sliding windows in the naive recompute.
from collections import deque

# Resolve output paths with pathlib.
from pathlib import Path

# Use numpy for the independent recompute arrays and sampling.
import numpy as np

# Read and compare feature tables with pandas.
import pandas as pd

# Use the frozen AUC flag thresholds and the audit sets.
from src.feature_engineering.ieee_cis.config import (
    AUC_HIGH_FLAG,
    AUC_LOW_FLAG,
    COLD_START_PRIOR_COUNT,
    CORE_COLUMNS,
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_ROOT,
    FORBIDDEN_EXACT,
    GRAPH_WINDOW_STEPS,
    INDEPENDENT_SAMPLE_SEED,
    INDEPENDENT_SAMPLE_SIZE,
    LAYER_NAMES,
    PRIMARY_KEY_COLUMNS,
    SENSITIVITY_KEY_COLUMNS,
    TARGET_LIKE_SUBSTRINGS,
    WINDOW_STEPS,
)

# Import the builder order helper and the key builder used to reconstruct keys.
from src.feature_engineering.ieee_cis.build_feature_tables import assign_event_order

# Import the encoder and category helper used by the independent recompute.
from src.feature_engineering.ieee_cis.state_engine import (
    M1Encoder,
    M2_FEATURE_COLUMNS,
    M3_FEATURE_COLUMNS,
    M4_FEATURE_COLUMNS,
    category_label,
    entity_key_from_values,
)

# Use scikit-learn for the univariate ROC-AUC scan.
from sklearn.metrics import roc_auc_score


# Return True when a scalar value is missing.
def _is_missing(value) -> bool:
    # Treat None as missing.
    if value is None:
        # Return the missing result.
        return True
    # Try the floating NaN test.
    try:
        # Use math.isnan for numeric values.
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        # Treat every other type as present.
        return False


# Audit feature names against the frozen forbidden set and target-like substrings.
def audit_feature_names(columns):
    # Normalise the input to a list of column names.
    names = [str(column) for column in columns]
    # Collect exact forbidden names and any raw id_ string field.
    forbidden_exact = sorted(
        name for name in names if name in FORBIDDEN_EXACT or name.startswith("id_")
    )
    # Collect names containing a target-like substring.
    target_like = sorted(
        name
        for name in names
        if any(substring in name.lower() for substring in TARGET_LIKE_SUBSTRINGS)
    )
    # Return both audit groups.
    return {"forbidden_exact": forbidden_exact, "target_like": target_like}


# Compute the univariate ROC-AUC table for every feature in a frame.
def single_feature_auc_table(features, labels):
    # Read the labels as a numpy array.
    y = np.asarray(labels)
    # Start one row per feature.
    rows = []
    # Walk every feature column in order.
    for column_name in features.columns:
        # Read the feature as a float array.
        x = pd.to_numeric(features[column_name], errors="coerce").to_numpy(dtype=float)
        # Keep rows where the feature and label are both present.
        mask = np.isfinite(x) & ~pd.isna(y)
        # Count the used rows.
        n_used = int(mask.sum())
        # Compute an AUC only when both classes remain.
        if n_used > 0 and np.unique(y[mask]).size > 1:
            # Use the standard ROC-AUC definition.
            auc = float(roc_auc_score(y[mask], x[mask]))
        else:
            # Use NaN when the AUC is not defined.
            auc = float("nan")
        # Flag strong features in either direction.
        flagged = bool(
            np.isfinite(auc) and (auc >= AUC_HIGH_FLAG or auc <= AUC_LOW_FLAG)
        )
        # Store this feature's result.
        rows.append((column_name, auc, n_used, flagged))
    # Return the ordered AUC table.
    return pd.DataFrame(rows, columns=["feature", "auc", "n_used", "flagged"])


# Compare two aligned feature frames with NaN-aware tolerance.
def compare_feature_frames(expected, naive):
    # Reset both indexes so the comparison is positional.
    left = expected.reset_index(drop=True)
    # Reset the naive index too.
    right = naive.reset_index(drop=True)
    # Use the feature columns shared by both frames in expected order.
    columns = [column for column in left.columns if column in right.columns]
    # Count mismatched feature values.
    mismatch_count = 0
    # Keep the mismatched row positions.
    mismatch_rows = set()
    # Keep a few concrete mismatches for the report.
    examples = []
    # Compare each shared feature column.
    for column_name in columns:
        # Read the expected values.
        expected_values = left[column_name].to_numpy()
        # Read the actual naive values.
        actual_values = right[column_name].to_numpy()
        # Find missing values on each side.
        expected_missing = pd.isna(expected_values)
        # Find missing values on the naive side.
        actual_missing = pd.isna(actual_values)
        # Match rows where both sides are missing.
        both_missing = expected_missing & actual_missing
        # Match rows where both sides are present and close.
        expected_number = pd.to_numeric(pd.Series(expected_values), errors="coerce").to_numpy()
        # Convert the naive side to numbers too.
        actual_number = pd.to_numeric(pd.Series(actual_values), errors="coerce").to_numpy()
        # Compare present numeric values with a tight tolerance.
        close = np.isclose(
            expected_number,
            actual_number,
            rtol=1e-6,
            atol=1e-9,
            equal_nan=True,
        )
        # Collect the mismatched positions.
        mismatched = ~(both_missing | close)
        # Count the mismatched values.
        mismatch_count += int(mismatched.sum())
        # Collect the mismatched row positions.
        for position in np.flatnonzero(mismatched).tolist():
            # Remember this row as mismatched.
            mismatch_rows.add(int(position))
            # Keep only a few examples to bound the report size.
            if len(examples) < 20:
                # Store the concrete mismatch.
                examples.append(
                    (
                        int(position),
                        column_name,
                        expected_values[position],
                        actual_values[position],
                    )
                )
    # Return the comparison summary.
    return {
        "mismatch_count": int(mismatch_count),
        "mismatch_row_count": int(len(mismatch_rows)),
        "examples": examples,
    }


# Track one prior-amount window with sum, distinct products, and a lazy maximum heap.
class _NaiveAmountWindow:
    # Remove the per-instance dict because many windows are created.
    __slots__ = ("events", "amount_sum", "product_counts", "amount_counts", "max_heap")

    # Start an empty amount window.
    def __init__(self):
        # Keep (step, amount, product) in arrival order.
        self.events = deque()
        # Keep the running amount sum.
        self.amount_sum = 0.0
        # Count products for the distinct-product query.
        self.product_counts = {}
        # Count live amounts so the lazy maximum heap can drop stale entries.
        self.amount_counts = {}
        # Keep a min-heap of negative amounts for the maximum.
        self.max_heap = []

    # Add one prior event to the window.
    def add(self, step, amount, product):
        # Append the event in arrival order.
        self.events.append((step, amount, product))
        # Add the amount to the running sum.
        self.amount_sum += amount
        # Count the product in the window.
        self.product_counts[product] = self.product_counts.get(product, 0) + 1
        # Count the amount for stale-heap pruning.
        self.amount_counts[amount] = self.amount_counts.get(amount, 0) + 1
        # Push the negated amount for the lazy maximum.
        heapq.heappush(self.max_heap, -amount)

    # Drop every event older than the inclusive lower window bound.
    def evict_before(self, min_step):
        # Remove old events from the left while they fall outside the window.
        while self.events and self.events[0][0] < min_step:
            # Read and remove the oldest event.
            _, amount, product = self.events.popleft()
            # Remove its amount from the running sum.
            self.amount_sum -= amount
            # Decrement the product count and drop the key when it reaches zero.
            remaining_product = self.product_counts[product] - 1
            # Keep or drop the product key.
            if remaining_product:
                # Store the reduced product count.
                self.product_counts[product] = remaining_product
            else:
                # Drop the product key.
                del self.product_counts[product]
            # Decrement the amount count and drop the key when it reaches zero.
            remaining_amount = self.amount_counts[amount] - 1
            # Keep or drop the amount key.
            if remaining_amount:
                # Store the reduced amount count.
                self.amount_counts[amount] = remaining_amount
            else:
                # Drop the amount key.
                del self.amount_counts[amount]

    # Return the number of prior events in the window.
    def count(self):
        # The queue length is the window count.
        return len(self.events)

    # Return the number of distinct products in the window.
    def distinct_products(self):
        # The number of live product keys is the distinct count.
        return len(self.product_counts)

    # Return the maximum amount in the window, or None when the window is empty.
    def max_amount(self):
        # Drop stale heap entries whose amount no longer occurs in the window.
        while self.max_heap and self.amount_counts.get(-self.max_heap[0], 0) == 0:
            # Remove the stale maximum entry.
            heapq.heappop(self.max_heap)
        # Return the live maximum or None.
        return -self.max_heap[0] if self.max_heap else None


# Track one distinct-value sliding graph window for the independent recompute.
class _NaiveDistinctWindow:
    # Remove the per-instance dict because many graph windows are created.
    __slots__ = ("events", "counts")

    # Start an empty distinct-value window.
    def __init__(self):
        # Keep (step, value) in arrival order.
        self.events = deque()
        # Count live values for the distinct query.
        self.counts = {}

    # Add one prior edge endpoint to the window.
    def add(self, step, value):
        # Append the edge endpoint in arrival order.
        self.events.append((step, value))
        # Count the value in the window.
        self.counts[value] = self.counts.get(value, 0) + 1

    # Drop every edge endpoint older than the inclusive lower window bound.
    def evict_before(self, min_step):
        # Remove old endpoints from the left.
        while self.events and self.events[0][0] < min_step:
            # Read and remove the oldest endpoint.
            _, value = self.events.popleft()
            # Decrement the value count and drop the key when it reaches zero.
            remaining = self.counts[value] - 1
            # Keep or drop the value key.
            if remaining:
                # Store the reduced value count.
                self.counts[value] = remaining
            else:
                # Drop the value key.
                del self.counts[value]

    # Return the number of distinct live values.
    def distinct(self):
        # The number of live keys is the distinct count.
        return len(self.counts)


# Track one entity's order-prior state for the independent recompute.
class _NaiveEntityState:
    # Remove the per-instance dict because many entity states are created.
    __slots__ = (
        "prior_count",
        "amount_sum",
        "amount_sq_sum",
        "sorted_amounts",
        "product_counts",
        "products_ever",
        "addr2_ever",
        "p_email_ever",
        "r_email_ever",
        "last_step",
        "pending_step",
        "pending",
        "windows",
    )

    # Start an empty entity state.
    def __init__(self):
        # Count prior transactions.
        self.prior_count = 0
        # Keep the running amount sum for the prior mean.
        self.amount_sum = 0.0
        # Keep the running amount-square sum for the prior sample deviation.
        self.amount_sq_sum = 0.0
        # Keep prior amounts sorted for the expanding median.
        self.sorted_amounts = []
        # Count prior products for the prior product share.
        self.product_counts = {}
        # Remember prior products for the new-product flag.
        self.products_ever = set()
        # Remember present prior addresses.
        self.addr2_ever = set()
        # Remember present prior purchaser emails.
        self.p_email_ever = set()
        # Remember present prior recipient emails.
        self.r_email_ever = set()
        # Remember the latest prior step.
        self.last_step = None
        # Track the step of the pending same-step buffer.
        self.pending_step = None
        # Buffer same-step events so windows include them only after the step advances.
        self.pending = []
        # Create one amount window per frozen window size.
        self.windows = {window_size: _NaiveAmountWindow() for window_size in WINDOW_STEPS}

    # Advance the windows to the current step.
    def prepare_step(self, step):
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older events into the window trackers.
            for pending_step, amount, product in self.pending:
                # Add the buffered event to every window.
                for window in self.windows.values():
                    # Store the buffered event in this window.
                    window.add(pending_step, amount, product)
            # Clear the flushed same-step buffer.
            self.pending = []
        # Remember the current step for the same-step buffer.
        self.pending_step = step
        # Evict every event older than the inclusive lower window bound.
        for window_size, window in self.windows.items():
            # Keep steps from step - window_size through step - 1.
            window.evict_before(step - window_size)

    # Update order-prior state after the current event's features are computed.
    def record(self, step, amount, product, addr2_label, p_label, r_label):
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
        self.pending.append((step, amount, product))


# Track one source's edge state for the independent recompute.
class _NaiveSourceState:
    # Remove the per-instance dict because many source states are created.
    __slots__ = ("total_recipients", "pending_step", "pending", "windows")

    # Start an empty source state.
    def __init__(self):
        # Keep the distinct prior recipients.
        self.total_recipients = set()
        # Track the step of the pending same-step buffer.
        self.pending_step = None
        # Buffer same-step edges so windows include them only after the step advances.
        self.pending = []
        # Create one graph window per frozen graph window size.
        self.windows = {window_size: _NaiveDistinctWindow() for window_size in GRAPH_WINDOW_STEPS}

    # Advance the graph windows to the current step.
    def prepare_step(self, step):
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older edges into the window trackers.
            for pending_step, recipient in self.pending:
                # Add the buffered edge to every graph window.
                for window in self.windows.values():
                    # Store the buffered edge in this window.
                    window.add(pending_step, recipient)
            # Clear the flushed same-step buffer.
            self.pending = []
        # Remember the current step for the same-step buffer.
        self.pending_step = step
        # Evict every edge older than the inclusive lower window bound.
        for window_size, window in self.windows.items():
            # Keep steps from step - window_size through step - 1.
            window.evict_before(step - window_size)

    # Update source state after the current event's features are computed.
    def record(self, step, recipient):
        # Remember the recipient for the total out-degree.
        self.total_recipients.add(recipient)
        # Buffer the edge so windows include it only after the step advances.
        self.pending.append((step, recipient))


# Track one recipient's edge state for the independent recompute.
class _NaiveRecipientState:
    # Remove the per-instance dict because many recipient states are created.
    __slots__ = ("total_sources", "pending_step", "pending", "windows")

    # Start an empty recipient state.
    def __init__(self):
        # Keep the distinct prior sources.
        self.total_sources = set()
        # Track the step of the pending same-step buffer.
        self.pending_step = None
        # Buffer same-step edges so windows include them only after the step advances.
        self.pending = []
        # Create one graph window per frozen graph window size.
        self.windows = {window_size: _NaiveDistinctWindow() for window_size in GRAPH_WINDOW_STEPS}

    # Advance the graph windows to the current step.
    def prepare_step(self, step):
        # Flush the old same-step buffer only after the step advances.
        if self.pending_step is not None and self.pending_step != step:
            # Move buffered older edges into the window trackers.
            for pending_step, source in self.pending:
                # Add the buffered edge to every graph window.
                for window in self.windows.values():
                    # Store the buffered edge in this window.
                    window.add(pending_step, source)
            # Clear the flushed same-step buffer.
            self.pending = []
        # Remember the current step for the same-step buffer.
        self.pending_step = step
        # Evict every edge older than the inclusive lower window bound.
        for window_size, window in self.windows.items():
            # Keep steps from step - window_size through step - 1.
            window.evict_before(step - window_size)

    # Update recipient state after the current event's features are computed.
    def record(self, step, source):
        # Remember the source for the total in-degree.
        self.total_sources.add(source)
        # Buffer the edge so windows include it only after the step advances.
        self.pending.append((step, source))


# Compute the M2 feature dict from pre-event entity state.
def _naive_m2_features(entity, step):
    # Start an empty feature dict.
    features = {}
    # Use cold-start values when the entity has no prior event.
    if entity is None:
        # Add the zero history flag.
        features["has_history"] = 0
        # Walk every frozen window.
        for window_size in WINDOW_STEPS:
            # Add the empty-window count.
            features[f"entity_tx_count_{window_size}"] = 0.0
            # Add the empty-window amount sum.
            features[f"entity_amount_sum_{window_size}"] = 0.0
            # Add the empty-window mean.
            features[f"entity_amount_mean_{window_size}"] = float("nan")
            # Add the empty-window maximum.
            features[f"entity_amount_max_{window_size}"] = float("nan")
            # Add the empty-window distinct product count.
            features[f"entity_distinct_product_{window_size}"] = 0.0
        # Add the no-prior time since the last transaction.
        features["entity_steps_since_last_tx"] = float("nan")
        # Return the cold-start features.
        return features
    # Add the history flag from the frozen cold-start threshold.
    features["has_history"] = 1 if entity.prior_count >= COLD_START_PRIOR_COUNT else 0
    # Walk every frozen window.
    for window_size in WINDOW_STEPS:
        # Read the pre-event window.
        window = entity.windows[window_size]
        # Count the window events.
        count = window.count()
        # Add the window count.
        features[f"entity_tx_count_{window_size}"] = float(count)
        # Add the window amount sum.
        features[f"entity_amount_sum_{window_size}"] = float(window.amount_sum) if count else 0.0
        # Add the window mean or NaN.
        features[f"entity_amount_mean_{window_size}"] = float(window.amount_sum / count) if count else float("nan")
        # Read the window maximum.
        maximum = window.max_amount()
        # Add the window maximum or NaN.
        features[f"entity_amount_max_{window_size}"] = float(maximum) if maximum is not None else float("nan")
        # Add the distinct product count.
        features[f"entity_distinct_product_{window_size}"] = float(window.distinct_products())
    # Add the time since the previous entity transaction.
    features["entity_steps_since_last_tx"] = (
        float(step - entity.last_step) if entity.last_step is not None else float("nan")
    )
    # Return the M2 feature dict.
    return features


# Compute the M3 feature dict from pre-event entity state.
def _naive_m3_features(entity, amount, product, addr2_label, p_label, r_label):
    # Start from an all-NaN result.
    features = {name: float("nan") for name in M3_FEATURE_COLUMNS}
    # Require the cold-start prior count.
    if entity is None or entity.prior_count < COLD_START_PRIOR_COUNT:
        # Return the cold-start NaNs.
        return features
    # Read the prior count.
    prior_count = entity.prior_count
    # Compute the prior median from the sorted prior amounts.
    midpoint = prior_count // 2
    # Use the middle value for an odd count.
    if prior_count % 2:
        # Read the single middle amount.
        median = float(entity.sorted_amounts[midpoint])
    else:
        # Average the two middle amounts.
        median = (entity.sorted_amounts[midpoint - 1] + entity.sorted_amounts[midpoint]) / 2.0
    # Compute the prior mean.
    mean = entity.amount_sum / prior_count
    # Compute the prior sample variance with ddof=1.
    variance = (entity.amount_sq_sum - prior_count * mean * mean) / (prior_count - 1)
    # Clamp tiny negative values caused by floating-point cancellation.
    variance = max(variance, 0.0)
    # Compute the prior sample standard deviation.
    std = math.sqrt(variance)
    # Add the median ratio when the median is non-zero.
    if median != 0:
        # Divide the amount by the median.
        features["amount_to_prior_median"] = amount / median
    # Add the mean ratio when the mean is non-zero.
    if mean != 0:
        # Divide the amount by the mean.
        features["amount_to_prior_mean"] = amount / mean
    # Add the z-score when the standard deviation is non-zero.
    if std > 0:
        # Centre and scale the amount.
        features["amount_zscore"] = (amount - mean) / std
    # Add the new-product flag only for a present product.
    if product is not None:
        # Mark unseen products.
        features["new_product_flag"] = 0.0 if product in entity.products_ever else 1.0
    # Add the new-address flag only for a present address.
    if addr2_label is not None:
        # Mark unseen addresses.
        features["new_addr2_flag"] = 0.0 if addr2_label in entity.addr2_ever else 1.0
    # Add the new-recipient-email flag only for a present value.
    if r_label is not None:
        # Mark unseen recipient emails.
        features["new_r_emaildomain_flag"] = 0.0 if r_label in entity.r_email_ever else 1.0
    # Add the new-purchaser-email flag only for a present value.
    if p_label is not None:
        # Mark unseen purchaser emails.
        features["new_p_emaildomain_flag"] = 0.0 if p_label in entity.p_email_ever else 1.0
    # Add the prior product share.
    features["prior_product_share"] = entity.product_counts.get(product, 0) / prior_count
    # Return the M3 feature dict.
    return features


# Compute the M4 feature dict from pre-event graph state.
def _naive_m4_features(entity_key, step, r_label, sources, recipients, edge_counts):
    # Start from an all-NaN result because a missing recipient creates no edge.
    features = {name: float("nan") for name in M4_FEATURE_COLUMNS}
    # Return NaNs immediately when the recipient email is missing.
    if r_label is None:
        # Return the no-edge NaNs.
        return features
    # Look up the source state, which may not exist yet.
    source = sources.get(entity_key)
    # Advance the source windows when the source already exists.
    if source is None:
        # Emit zero source degrees when the source has no prior edge.
        features["source_out_degree_total"] = 0.0
        # Walk every graph window.
        for window_size in GRAPH_WINDOW_STEPS:
            # Store the empty-window value.
            features[f"source_out_degree_{window_size}"] = 0.0
    else:
        # Flush older same-step edges and evict old entries.
        source.prepare_step(step)
        # Emit the total source out-degree.
        features["source_out_degree_total"] = float(len(source.total_recipients))
        # Walk every graph window.
        for window_size in GRAPH_WINDOW_STEPS:
            # Emit the distinct recipient count.
            features[f"source_out_degree_{window_size}"] = float(source.windows[window_size].distinct())
    # Look up the recipient state, which may not exist yet.
    recipient = recipients.get(r_label)
    # Advance the recipient windows when the recipient already exists.
    if recipient is None:
        # Emit zero recipient degrees when the recipient has no prior edge.
        features["recipient_in_degree_total"] = 0.0
        # Walk every graph window.
        for window_size in GRAPH_WINDOW_STEPS:
            # Store the empty-window value.
            features[f"recipient_in_degree_{window_size}"] = 0.0
    else:
        # Flush older same-step edges and evict old entries.
        recipient.prepare_step(step)
        # Emit the total recipient in-degree.
        features["recipient_in_degree_total"] = float(len(recipient.total_sources))
        # Walk every graph window.
        for window_size in GRAPH_WINDOW_STEPS:
            # Emit the distinct source count.
            features[f"recipient_in_degree_{window_size}"] = float(recipient.windows[window_size].distinct())
    # Count strictly earlier transactions on this edge.
    prior_edge_count = edge_counts.get((entity_key, r_label), 0)
    # Emit the prior edge count.
    features["prior_edge_count"] = float(prior_edge_count)
    # Emit the new-edge flag.
    features["new_edge_flag"] = 1.0 if prior_edge_count == 0 else 0.0
    # Emit the recipient novelty ratio when the denominator is non-zero.
    if features["recipient_in_degree_total"] > 0:
        # Divide the prior edge count by the recipient in-degree.
        features["recipient_novelty_ratio"] = prior_edge_count / features["recipient_in_degree_total"]
    # Return the M4 feature dict.
    return features


# Independently recompute every feature in one forward sweep over the event order.
def naive_feature_frame(sorted_frame, positions, key_column, encoder):
    # Reset the frame index so positions are row numbers.
    frame = sorted_frame.reset_index(drop=True)
    # Read the amount array.
    amounts = frame["amount"].to_numpy(dtype=float)
    # Read the hour-bucket array.
    steps = frame["step"].to_numpy(dtype=np.int64)
    # Read the raw product array.
    products = frame["ProductCD"].to_numpy(dtype=object)
    # Convert the address values to stable labels.
    addr2_labels = np.asarray([category_label(value) for value in frame["addr2"].to_numpy()], dtype=object)
    # Convert the purchaser emails to stable labels.
    p_labels = np.asarray([category_label(value) for value in frame["P_emaildomain"].to_numpy()], dtype=object)
    # Convert the recipient emails to stable labels.
    r_labels = np.asarray([category_label(value) for value in frame["R_emaildomain"].to_numpy()], dtype=object)
    # Read the entity key array.
    keys = frame[key_column].to_numpy(dtype=object)
    # Build the set of requested positions.
    wanted = set(int(position) for position in positions)
    # Start one entity state per seen complete key.
    entities = {}
    # Start one source state per seen complete key with an edge.
    sources = {}
    # Start one recipient state per seen recipient label.
    recipients = {}
    # Count edge repeats for the prior-edge feature.
    edge_counts = {}
    # Start one feature row per requested position.
    rows = []
    # Walk every row in event order.
    for position in range(len(frame)):
        # Read the current step.
        step = int(steps[position])
        # Read the current amount.
        amount = float(amounts[position])
        # Read the current product value.
        product = products[position]
        # Read the current entity key.
        key = keys[position]
        # Read the current address, purchaser, and recipient labels.
        addr2_label = addr2_labels[position]
        # Read the purchaser label.
        p_label = p_labels[position]
        # Read the recipient label.
        r_label = r_labels[position]
        # Compute features only for requested positions.
        if position in wanted:
            # Build the M1 row mapping for the encoder.
            m1_row = {
                "amount": amount,
                "ProductCD": frame["ProductCD"].iloc[position],
                "addr2": frame["addr2"].iloc[position],
                "dist1": frame["dist1"].iloc[position],
                "dist2": frame["dist2"].iloc[position],
                "P_emaildomain": frame["P_emaildomain"].iloc[position],
                "R_emaildomain": frame["R_emaildomain"].iloc[position],
            }
            # Encode every M1 feature from the same learned vocabulary.
            features = encoder.encode(m1_row)
            # Use the NaN history rules when the key is incomplete.
            if _is_missing(key):
                # Add the zero history flag.
                features["has_history"] = 0
                # Add NaN for every other M2 feature.
                features.update({name: float("nan") for name in M2_FEATURE_COLUMNS if name != "has_history"})
                # Add NaN for every M3 feature.
                features.update({name: float("nan") for name in M3_FEATURE_COLUMNS})
                # Add NaN for every M4 feature.
                features.update({name: float("nan") for name in M4_FEATURE_COLUMNS})
            else:
                # Read the pre-event entity state.
                entity = entities.get(key)
                # Advance the entity windows to the current step.
                if entity is not None:
                    # Flush older same-step events and evict old entries.
                    entity.prepare_step(step)
                # Add every M2 feature.
                features.update(_naive_m2_features(entity, step))
                # Add every M3 feature.
                features.update(_naive_m3_features(entity, amount, product, addr2_label, p_label, r_label))
                # Add every M4 feature.
                features.update(_naive_m4_features(key, step, r_label, sources, recipients, edge_counts))
            # Store this recomputed row.
            rows.append(features)
        # Incomplete keys do not update any history state.
        if _is_missing(key):
            # Continue to the next row.
            continue
        # Fetch or create the entity state.
        entity = entities.get(key)
        # Create the state on first use.
        if entity is None:
            # Build an empty entity state.
            entity = _NaiveEntityState()
            # Store the state for later rows.
            entities[key] = entity
        # Advance the entity windows to the current step.
        entity.prepare_step(step)
        # Record the entity totals and same-step buffer.
        entity.record(step, amount, product, addr2_label, p_label, r_label)
        # Update graph state only when the row has a recipient.
        if r_label is not None:
            # Fetch or create the source state.
            source = sources.get(key)
            # Create the state on first use.
            if source is None:
                # Build an empty source state.
                source = _NaiveSourceState()
                # Store the state for later rows.
                sources[key] = source
            # Advance the source windows.
            source.prepare_step(step)
            # Record the recipient for the source degrees.
            source.record(step, r_label)
            # Fetch or create the recipient state.
            recipient = recipients.get(r_label)
            # Create the state on first use.
            if recipient is None:
                # Build an empty recipient state.
                recipient = _NaiveRecipientState()
                # Store the state for later rows.
                recipients[r_label] = recipient
            # Advance the recipient windows.
            recipient.prepare_step(step)
            # Record the source for the recipient degrees.
            recipient.record(step, key)
            # Increment the strictly prior edge count for future rows.
            edge_counts[(key, r_label)] = edge_counts.get((key, r_label), 0) + 1
    # Return the recomputed frame in request order.
    return pd.DataFrame(rows)


# Load and merge every layer of one run into a single feature frame.
def load_run_features(run_dir):
    # Start one frame per layer.
    frames = []
    # Walk every layer in order.
    for layer in LAYER_NAMES:
        # Read the layer table.
        frame = pd.read_csv(Path(run_dir) / f"{layer}.csv")
        # Use the event order as the row key.
        frame = frame.set_index("event_sequence")
        # Add this layer's features.
        frames.append(frame)
    # Merge the layers by event order.
    merged = pd.concat(frames, axis=1)
    # Drop a duplicated TransactionID column, keeping the first.
    merged = merged.loc[:, ~merged.columns.duplicated()]
    # Restore the event order as a column.
    return merged.reset_index()


# Compute the SHA-256 hash of one file.
def sha256_file(path):
    # Start a new hash object.
    digest = hashlib.sha256()
    # Read the file in bounded blocks.
    with Path(path).open("rb") as handle:
        # Read the first block.
        block = handle.read(1024 * 1024)
        # Keep reading until the file ends.
        while block:
            # Add the block to the hash.
            digest.update(block)
            # Read the next block.
            block = handle.read(1024 * 1024)
    # Return the hex digest.
    return digest.hexdigest()


# Independent recompute for a random sample and the resulting mismatch summary.
def run_independent_recompute(sorted_frame, feature_frame, key_column, encoder, sample_size=INDEPENDENT_SAMPLE_SIZE, seed=INDEPENDENT_SAMPLE_SEED):
    # Read the total row count.
    total_rows = len(sorted_frame)
    # Bound the sample size by the available rows.
    draw_size = min(int(sample_size), int(total_rows))
    # Seed the sample generator.
    generator = np.random.default_rng(int(seed))
    # Draw positions without replacement and sort them for cache-friendly work.
    positions = np.sort(generator.choice(total_rows, size=draw_size, replace=False))
    # Recompute every feature for the sampled positions.
    naive = naive_feature_frame(sorted_frame, positions, key_column, encoder)
    # Select the matching engine rows in event order.
    expected = feature_frame.iloc[positions].reset_index(drop=True)
    # Compare the engine and naive outputs.
    summary = compare_feature_frames(expected, naive)
    # Add the sampled position count to the summary.
    summary["sample_size"] = int(draw_size)
    # Return the recompute summary.
    return summary


# Load only train-window labels in bounded chunks and align them to the feature row order.
def train_labels_for_order(input_csv, ordered_frame):
    # Collect the train-window transaction identifiers only.
    train_ids = set(
        ordered_frame.loc[ordered_frame["window"] == "train", "TransactionID"].astype(np.int64).tolist()
    )
    # Prepare the retained train-label chunks.
    retained = []
    # Read only the label and transaction id columns in bounded chunks.
    for chunk in pd.read_csv(input_csv, usecols=["TransactionID", "isFraud"], chunksize=100000):
        # Keep only rows belonging to the train window.
        keep = chunk["TransactionID"].isin(train_ids)
        # Skip a chunk with no train rows.
        if not bool(keep.any()):
            # Continue without retaining any validation or test label.
            continue
        # Select the train rows only.
        selected = chunk.loc[keep, ["TransactionID", "isFraud"]].copy()
        # Require the retained train labels to remain numeric.
        selected["isFraud"] = pd.to_numeric(selected["isFraud"], errors="raise").astype(np.int64)
        # Retain the train rows only.
        retained.append(selected)
    # Build a transaction-id to label map from the retained train labels.
    if retained:
        # Combine the retained chunks.
        labels = pd.concat(retained, ignore_index=True)
        # Refuse duplicate train transaction identifiers.
        if bool(labels["TransactionID"].duplicated().any()):
            # Report the duplicate key problem.
            raise RuntimeError("train label reader found duplicate TransactionID values")
        # Build the map.
        label_map = labels.set_index("TransactionID")["isFraud"]
    else:
        # Use an empty map when no train row exists.
        label_map = pd.Series(dtype=np.int64)
    # Refuse a train-label count mismatch before the AUC scan.
    if len(label_map) != len(train_ids):
        # Report the missing train labels.
        raise RuntimeError(
            f"train label join mismatch: expected={len(train_ids):,} found={len(label_map):,}"
        )
    # Align the labels to the event order.
    aligned = ordered_frame["TransactionID"].astype(np.int64).map(label_map)
    # Return the aligned label series.
    return aligned


# Run the full verification suite and write a text report beside the features.
def run_verification(input_csv=DEFAULT_INPUT_PATH, output_root=DEFAULT_OUTPUT_ROOT, sample_size=INDEPENDENT_SAMPLE_SIZE, seed=INDEPENDENT_SAMPLE_SEED):
    # Read the core transaction columns without the label by default.
    core = pd.read_csv(input_csv, usecols=list(CORE_COLUMNS))
    # Sort into the frozen event order.
    ordered = assign_event_order(core)
    # Add the amount alias expected by the naive recompute.
    ordered["amount"] = ordered["TransactionAmt"]
    # Build the primary key A column.
    ordered["key_a"] = [
        entity_key_from_values(values)
        for values in ordered[list(PRIMARY_KEY_COLUMNS)].itertuples(index=False, name=None)
    ]
    # Build the sensitivity key C column.
    ordered["key_c"] = [
        entity_key_from_values([values[0]])
        for values in ordered[list(SENSITIVITY_KEY_COLUMNS)].itertuples(index=False, name=None)
    ]
    # Select the train window rows for the M1 vocabulary.
    train_frame = ordered[ordered["window"] == "train"]
    # Learn the encoder on the train window only.
    encoder = M1Encoder.from_frame(train_frame)
    # Resolve the primary feature directory.
    primary_dir = Path(output_root) / "primary"
    # Resolve the sensitivity feature directory.
    sensitivity_dir = Path(output_root) / "sensitivity_c"
    # Resolve the vendor feature directory.
    vendor_dir = Path(output_root) / "vendor"
    # Load the merged primary features.
    primary_features = load_run_features(primary_dir)
    # Load the merged sensitivity features.
    sensitivity_features = load_run_features(sensitivity_dir)
    # Load the vendor features.
    vendor_features = pd.read_csv(vendor_dir / "vendor.csv")
    # Recompute the primary sample.
    primary_recompute = run_independent_recompute(ordered, primary_features, "key_a", encoder, sample_size, seed)
    # Recompute the sensitivity sample with the same seed.
    sensitivity_recompute = run_independent_recompute(ordered, sensitivity_features, "key_c", encoder, sample_size, seed)
    # Audit the primary manifest feature names.
    primary_manifest = pd.read_csv(primary_dir / "manifest.csv")
    # Audit the sensitivity manifest feature names.
    sensitivity_manifest = pd.read_csv(sensitivity_dir / "manifest.csv")
    # Audit the vendor manifest feature names.
    vendor_manifest = pd.read_csv(vendor_dir / "manifest.csv")
    # Run the name audit on the primary features.
    primary_names = audit_feature_names(primary_manifest["column"].tolist())
    # Run the name audit on the sensitivity features.
    sensitivity_names = audit_feature_names(sensitivity_manifest["column"].tolist())
    # Run the name audit on the vendor features.
    vendor_names = audit_feature_names(vendor_manifest["column"].tolist())
    # Align the train labels to the event order.
    aligned_labels = train_labels_for_order(input_csv, ordered)
    # Select the train-window rows.
    train_mask = (ordered["window"] == "train").to_numpy()
    # Build the primary train feature frame without the join keys.
    primary_auc_frame = primary_features.loc[train_mask].drop(columns=["TransactionID", "event_sequence"])
    # Build the primary train labels.
    primary_auc_labels = aligned_labels.loc[train_mask].to_numpy()
    # Compute the primary AUC table.
    primary_auc = single_feature_auc_table(primary_auc_frame, primary_auc_labels)
    # Build the vendor train feature frame without the join keys.
    vendor_auc_frame = vendor_features.loc[train_mask].drop(columns=["TransactionID", "event_sequence"])
    # Compute the vendor AUC table.
    vendor_auc = single_feature_auc_table(vendor_auc_frame, primary_auc_labels)
    # Add a layer label to the primary AUC table.
    primary_auc.insert(0, "run", "primary")
    # Add a layer label to the vendor AUC table.
    vendor_auc.insert(0, "run", "vendor")
    # Concatenate the AUC tables.
    auc_table = pd.concat([primary_auc, vendor_auc], ignore_index=True)
    # Sort the strongest features by distance from chance.
    auc_table["distance"] = (auc_table["auc"] - 0.5).abs()
    # Select the top ten strongest single-feature AUCs.
    top_ten = auc_table.sort_values("distance", ascending=False).head(10)
    # Start the report lines.
    lines = [
        "# IEEE-CIS I2 verification report",
        "",
        f"Input: {input_csv}",
        f"Rows: {len(ordered):,}",
        "",
        "## Independent recompute",
        f"primary sample_size: {primary_recompute['sample_size']:,}",
        f"primary mismatch_count: {primary_recompute['mismatch_count']:,}",
        f"primary mismatch_row_count: {primary_recompute['mismatch_row_count']:,}",
        f"sensitivity_c sample_size: {sensitivity_recompute['sample_size']:,}",
        f"sensitivity_c mismatch_count: {sensitivity_recompute['mismatch_count']:,}",
        f"sensitivity_c mismatch_row_count: {sensitivity_recompute['mismatch_row_count']:,}",
        "",
        "## Feature-name audit",
        f"primary forbidden_exact: {primary_names['forbidden_exact']}",
        f"primary target_like: {primary_names['target_like']}",
        f"sensitivity_c forbidden_exact: {sensitivity_names['forbidden_exact']}",
        f"sensitivity_c target_like: {sensitivity_names['target_like']}",
        f"vendor forbidden_exact: {vendor_names['forbidden_exact']}",
        f"vendor target_like: {vendor_names['target_like']}",
        "",
        "## Full single-feature train AUC table",
        "run | feature | auc | n_used | flagged",
    ]
    # Add every AUC row.
    for row in auc_table.itertuples(index=False):
        # Format the AUC with six decimals or NA.
        auc_text = f"{row.auc:.6f}" if np.isfinite(row.auc) else "NA"
        # Add the AUC row.
        lines.append(f"{row.run} | {row.feature} | {auc_text} | {int(row.n_used)} | {bool(row.flagged)}")
    # Add the top-ten summary.
    lines.extend(["", "## Top 10 single-feature train AUCs by distance from 0.5", "run | feature | auc | flagged"])
    # Add the top-ten rows.
    for row in top_ten.itertuples(index=False):
        # Format the AUC with six decimals or NA.
        auc_text = f"{row.auc:.6f}" if np.isfinite(row.auc) else "NA"
        # Add the top-ten row.
        lines.append(f"{row.run} | {row.feature} | {auc_text} | {bool(row.flagged)}")
    # End with a newline.
    lines.append("")
    # Write the verification report.
    report_path = Path(output_root) / "verification_report.txt"
    # Write the report text.
    report_path.write_text("\n".join(lines), encoding="utf-8")
    # Return the structured results for printing and documentation.
    return {
        "primary_recompute": primary_recompute,
        "sensitivity_recompute": sensitivity_recompute,
        "primary_names": primary_names,
        "sensitivity_names": sensitivity_names,
        "vendor_names": vendor_names,
        "auc_table": auc_table,
        "top_ten": top_ten,
        "report_path": report_path,
    }


# Parse the command-line interface for the verification run.
def _parse_args(argv=None):
    # Create the argument parser with the module purpose.
    parser = argparse.ArgumentParser(description="Run the IEEE-CIS I2 verification suite.")
    # Accept the input transaction CSV path.
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input transaction CSV path.")
    # Accept the output root.
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root for the feature runs.")
    # Accept the independent-recompute sample size.
    parser.add_argument("--sample-size", type=int, default=INDEPENDENT_SAMPLE_SIZE, help="Recompute sample size.")
    # Accept the independent-recompute seed.
    parser.add_argument("--seed", type=int, default=INDEPENDENT_SAMPLE_SEED, help="Recompute seed.")
    # Return the parsed options.
    return parser.parse_args(argv)


# Provide the console entry point.
def main(argv=None) -> None:
    # Parse the command-line options.
    args = _parse_args(argv)
    # Run the verification suite.
    result = run_verification(args.input, args.output_root, args.sample_size, args.seed)
    # Print the primary recompute summary.
    print("primary recompute:", result["primary_recompute"]["mismatch_count"])
    # Print the sensitivity recompute summary.
    print("sensitivity_c recompute:", result["sensitivity_recompute"]["mismatch_count"])
    # Print the top ten AUC features.
    print(result["top_ten"].to_string(index=False))
    # Print the report path.
    print("report:", result["report_path"])


# Run the CLI only when this module is executed directly.
if __name__ == "__main__":
    # Start the command-line workflow.
    main()
