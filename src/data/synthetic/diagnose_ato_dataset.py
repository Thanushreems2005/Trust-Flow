# Purpose: Produce detailed diagnostic reports for the synthetic ATO dataset.
# Inputs: data/synthetic/synthetic_ato_transactions.csv and shared config constants.
# Outputs: printed diagnostics and CSV reports under data/synthetic/diagnostics.
# How to run: python -m src.data.synthetic.diagnose_ato_dataset
# Used by: manual review after ATO generation; this module is not part of validation.
"""Comprehensive diagnostic investigation of the synthetic ATO dataset."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.synthetic.config import (
    NORMAL_HISTORY_HOURS,
    ACTIVE_PERIOD_START,
    ACTIVE_PERIOD_END,
    MERCHANT_RECIPIENT_PROBABILITIES,
)


# =========================================================
# CONFIGURATION
# =========================================================

# Repository root in filesystem coordinates.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Folder that holds generated synthetic files and diagnostics.
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
# Canonical combined dataset inspected by this module.
DATASET_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"
# Folder where diagnostic CSV reports are written.
DIAGNOSTICS_DIR = SYNTHETIC_DATA_DIR / "diagnostics"

# Label used for ordinary pre-ATO history rows.
NORMAL_LABEL = "normal_history"

# Labels for the four malicious ATO scenarios.
ATO_LABELS = {
    "ato_velocity_burst",
    "ato_amount_deviation",
    "ato_unfamiliar_recipient",
    "ato_transaction_type_deviation",
}

# Labels for the four legitimate lookalike scenarios.
LEGITIMATE_LABELS = {
    "legitimate_velocity",
    "legitimate_large_amount",
    "legitimate_new_recipients",
    "legitimate_type_variation",
}

# All planned active-period scenario labels.
SCENARIO_LABELS = ATO_LABELS | LEGITIMATE_LABELS
# Tolerance for balance comparisons; value chosen by authors, reason not recorded.
TOLERANCE = 0.02


# Hold the runtime choices and check tally for one diagnostic run.
@dataclass
class DiagnosticsOptions:
    input_path: Path = DATASET_FILE
    output_dir: Path = DIAGNOSTICS_DIR
    save: bool = False
    verbose: bool = False
    passed_checks: int = 0
    failed_checks: int = 0


# Parse command-line options without running diagnostics.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run ATO dataset diagnostics.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write CSV reports to the output directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the full diagnostic tables.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATASET_FILE,
        dest="input_path",
        help="Dataset CSV to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DIAGNOSTICS_DIR,
        help="Directory for CSV reports when --save is used.",
    )
    args = parser.parse_args(argv)
    return DiagnosticsOptions(
        input_path=args.input_path,
        output_dir=args.output_dir,
        save=args.save,
        verbose=args.verbose,
    )


# Print and tally one PASS/FAIL check.
def report_check(options, passed, message):
    if passed:
        options.passed_checks += 1
    else:
        options.failed_checks += 1
    print(f"{'PASS' if passed else 'FAIL'} - {message}")


# =========================================================
# LOAD DATA
# =========================================================

# Load and validate the combined dataset before running diagnostics.
def load_dataset(input_path=DATASET_FILE):
    # Fail with the expected path when the dataset is missing.
    if not input_path.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {input_path}"
        )

    # Read the combined synthetic dataset.
    df = pd.read_csv(input_path)

    # Columns required by the diagnostic calculations.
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
        "isFraud",
        "isFlaggedFraud",
        "isATO",
        "ato_scenario",
        "dataset_source",
        "account_compromised",
    }

    # Find required columns that are absent.
    missing_columns = required_columns - set(df.columns)

    # Stop before later diagnostics if the schema is incomplete.
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Columns that must be numeric for arithmetic and grouping.
    numeric_columns = [
        "step",
        "event_sequence",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isATO",
        "account_compromised",
    ]

    # Convert each required numeric column and fail on bad values.
    for column in numeric_columns:
        # Coerce with errors=raise so invalid text cannot become NaN silently.
        df[column] = pd.to_numeric(df[column], errors="raise")

    # Reject nulls in transaction and balance fields used by the diagnostics.
    if df[
        [
            "step",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        ]
    ].isna().any().any():
        raise ValueError(
            "Null values found in required transaction/balance fields."
        )

    # Validate event_sequence before using it for ordering and joins.
    sequence = df["event_sequence"].to_numpy(dtype=float)
    # Require finite, positive, whole-number sequence values.
    if (
        not np.isfinite(sequence).all()
        or not (sequence > 0).all()
        or not (sequence % 1 == 0).all()
    ):
        raise ValueError(
            "event_sequence must contain finite positive whole numbers."
        )
    # Require unique sequence values across the dataset.
    if len(np.unique(sequence)) != len(df):
        raise ValueError("event_sequence values must be unique.")
    # Require a contiguous 1..N sequence.
    if not np.array_equal(
        np.sort(sequence),
        np.arange(1, len(df) + 1, dtype=float),
    ):
        raise ValueError(
            "event_sequence values must be contiguous with no gaps."
        )

    # Sort a copy to verify the file's exported order.
    ordered = df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
    # Reject files whose row order differs from the required event order.
    if ordered.index.tolist() != df.index.tolist():
        raise ValueError(
            "Dataset rows must be ordered by (step, event_sequence)."
        )

    # Select normal-history rows for baseline diagnostics.
    normal = df[df["ato_scenario"] == NORMAL_LABEL]
    # Select active-period rows for scenario diagnostics.
    active = df[df["ato_scenario"] != NORMAL_LABEL]
    # Require normal history to cover the full configured period.
    if (
        normal.empty
        or normal["step"].min() != 1
        or normal["step"].max() != NORMAL_HISTORY_HOURS
    ):
        raise ValueError("Normal-history rows must span steps 1-168.")
    # Require normal-history sequences to occupy the first contiguous block.
    if not np.array_equal(
        np.sort(normal["event_sequence"].to_numpy(dtype=float)),
        np.arange(1, len(normal) + 1, dtype=float),
    ):
        raise ValueError(
            "Normal-history event_sequence values must precede "
            "active-period sequences."
        )
    # Require active-period rows to stay within the configured window.
    if (
        active.empty
        or not active["step"].between(
            ACTIVE_PERIOD_START,
            ACTIVE_PERIOD_END,
        ).all()
        or active["step"].max() != ACTIVE_PERIOD_END
    ):
        raise ValueError(
            "Active-period rows must stay within steps 169-192 "
            "and reach step 192."
        )

    # Return the validated combined dataset.
    return df


# =========================================================
# HELPER FUNCTIONS
# =========================================================

# Print a framed section heading.
def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# Write a diagnostic DataFrame to the selected output folder.
def save_report(options, dataframe, filename):
    if not options.save:
        return

    # Create the diagnostics folder before writing reports.
    options.output_dir.mkdir(parents=True, exist_ok=True)

    # Build the report path from the requested filename.
    output_file = options.output_dir / filename

    # Write the report with its index so row labels are preserved.
    dataframe.to_csv(output_file, index=True)

    # Report where the diagnostic file was saved.
    print(f"\nSaved report: {output_file}")


# Add a descriptive dataset-group label used by diagnostics.
def classify_dataset(df):
    # Define the label conditions in priority order.
    conditions = [
        df["ato_scenario"].eq(NORMAL_LABEL),
        df["ato_scenario"].isin(ATO_LABELS),
        df["ato_scenario"].isin(LEGITIMATE_LABELS),
        df["ato_scenario"].eq("background_activity"),
    ]

    # Define the matching dataset-group names.
    labels = [
        "normal_history",
        "ato",
        "legitimate_lookalike",
        "background_activity",
    ]

    # Return one group label per row, with unknown as the fallback.
    return np.select(conditions, labels, default="unknown")


# =========================================================
# 1. DATASET OVERVIEW
# =========================================================

# Print a high-level overview of the dataset.
def investigate_dataset_overview(options, df):
    # Print the section heading.
    print_section("1. DATASET OVERVIEW")

    if options.verbose:
        # Report the total row count.
        print(f"Total transactions: {len(df):,}")
        # Report the number of columns.
        print(f"Total columns: {len(df.columns)}")
        # Count distinct senders.
        print(f"Unique sender accounts: {df['nameOrig'].nunique():,}")
        # Count distinct recipients.
        print(f"Unique recipient accounts: {df['nameDest'].nunique():,}")
        # Count distinct simulation steps.
        print(f"Unique transaction steps: {df['step'].nunique():,}")
        # Report the minimum and maximum step.
        print(
            f"Transaction step range: "
            f"{df['step'].min()} - {df['step'].max()}"
        )

        # Show row counts for each dataset group.
        print("\nTransaction counts by dataset group:")
        print(df["dataset_group"].value_counts().to_string())

        # Show row counts for each scenario label.
        print("\nTransaction counts by scenario:")
        print(df["ato_scenario"].value_counts().to_string())

        # Show the DataFrame dtypes.
        print("\nData types:")
        print(df.dtypes.to_string())

        # Report missing values when any exist.
        print("\nMissing values:")
        missing = df.isna().sum()
        print(
            missing[missing > 0].to_string()
            if missing.any()
            else "No missing values."
        )

        # Count completely duplicated rows.
        print("\nDuplicate complete rows:")
        print(int(df.duplicated().sum()))

        # Note that no transaction identifier exists for duplicate checks.
        print("\nDuplicate transaction identifiers are not available.")
    else:
        missing_count = int(df.isna().sum().sum())
        print(
            f"Rows: {len(df):,} | columns: {len(df.columns)} | "
            f"senders: {df['nameOrig'].nunique():,} | "
            f"recipients: {df['nameDest'].nunique():,} | "
            f"steps: {df['step'].nunique():,} | "
            f"range: {df['step'].min()}-{df['step'].max()} | "
            f"missing: {missing_count:,} | "
            f"duplicate rows: {int(df.duplicated().sum()):,}"
        )

    # Build a column-level overview table for export.
    overview = pd.DataFrame({
        "column": df.columns,
        "data_type": [str(dtype) for dtype in df.dtypes],
        "missing_count": [
            int(df[column].isna().sum()) for column in df.columns
        ],
        "unique_values": [
            int(df[column].nunique(dropna=True)) for column in df.columns
        ],
    })

    # Save the column overview report.
    save_report(options, overview, "dataset_column_overview.csv")


# =========================================================
# 2. TRANSACTION DISTRIBUTIONS
# =========================================================

# Print transaction type and amount distributions.
def investigate_transaction_distributions(options, df):
    # Print the section heading.
    print_section("2. TRANSACTION DISTRIBUTIONS")

    # Count transaction types within each dataset group.
    type_distribution = (
        df.groupby(["dataset_group", "type"])
        .size()
        .unstack(fill_value=0)
    )

    if options.verbose:
        # Introduce the transaction-type table.
        print("\nTransaction type distribution:")
        print(type_distribution.to_string())

    # Compute amount statistics for each dataset group.
    amount_statistics = (
        df.groupby("dataset_group")["amount"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            minimum="min",
            maximum="max",
        )
    )

    if options.verbose:
        # Introduce the amount-statistics table.
        print("\nTransaction amount statistics:")
        print(amount_statistics.round(2).to_string())

    # Collect percentile rows before building the table.
    percentile_rows = []

    # Compute percentiles within each dataset group.
    for group, rows in df.groupby("dataset_group"):
        # Report the percentile ranks used by this diagnostic.
        for percentile in [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
            # Store one percentile result for this group.
            percentile_rows.append({
                "dataset_group": group,
                "percentile": percentile,
                "amount": rows["amount"].quantile(percentile),
            })

    # Build a DataFrame from the percentile rows.
    percentiles = pd.DataFrame(percentile_rows)

    if options.verbose:
        # Introduce the amount-percentile table.
        print("\nAmount percentiles by dataset group:")
        # Print a pivoted view with groups as columns.
        print(
            percentiles.pivot(
                index="percentile",
                columns="dataset_group",
                values="amount",
            ).round(2).to_string()
        )
    else:
        group_counts = df.groupby("dataset_group").size().to_dict()
        print(
            f"Rows by group: {group_counts} | "
            f"types: {df['type'].nunique()} | "
            f"amount median: {df['amount'].median():.2f}"
        )

    # Save the amount-statistics report.
    save_report(
        options,
        amount_statistics,
        "transaction_amount_statistics.csv",
    )
    # Save the transaction-type report.
    save_report(
        options,
        type_distribution,
        "transaction_type_distribution.csv",
    )
    # Save the amount-percentile report.
    save_report(
        options,
        percentiles,
        "transaction_amount_percentiles.csv",
    )

    # Compare observed recipient classes with configured sampling rates.
    investigate_recipient_sampling(options, df)


# Compare observed recipient-class rates with configured type rates.
def investigate_recipient_sampling(options, df):
    """Compare observed recipient-class rates with configured type rates."""

    print_section("RECIPIENT CLASS SAMPLING")

    # Read the transaction types covered by the configured rates.
    expected_types = set(MERCHANT_RECIPIENT_PROBABILITIES)
    # Require the dataset types to match the configured types.
    if expected_types != set(df["type"].unique()):
        report_check(
            options,
            False,
            "Recipient sampling types differ from configuration.",
        )
        return False

    # Use normal history as the baseline sample.
    normal = df[df["dataset_group"] == "normal_history"]
    # Use active-period rows as the scenario sample.
    active = df[df["dataset_group"] != "normal_history"]
    # Collect per-type sampling results for export.
    report_rows = []
    # Track whether every sampled rate passed.
    passed = True

    # Check normal history and active-period sampling separately.
    for group_name, rows in (
        ("normal_history", normal),
        ("active_period", active),
    ):
        # Check each configured transaction type.
        for transaction_type, expected_rate in (
            MERCHANT_RECIPIENT_PROBABILITIES.items()
        ):
            # Select rows of this transaction type in the current group.
            typed_rows = rows[rows["type"] == transaction_type]
            # Count rows available for the rate estimate.
            count = len(typed_rows)
            # Record an explicit failure when a type has no rows.
            if count == 0:
                report_rows.append({
                    "dataset_group": group_name,
                    "type": transaction_type,
                    "count": 0,
                    "expected_merchant_rate": expected_rate,
                    "observed_merchant_rate": np.nan,
                    "allowed_difference": np.nan,
                    "passed": False,
                })
                passed = False
                continue

            # Mark recipients that start with the merchant prefix.
            merchant = typed_rows["nameDest"].map(
                lambda recipient: (
                    isinstance(recipient, str)
                    and recipient.startswith("M")
                )
            )
            # Compute the observed merchant share.
            observed_rate = float(merchant.mean())
            # Use the fixed normal-history tolerance for exact comparison.
            if group_name == "normal_history":
                # Keep the normal-history allowed difference at 0.02.
                allowed_difference = 0.02
            else:
                # Widen the active-period tolerance for smaller samples.
                allowed_difference = max(
                    0.02,
                    3 * np.sqrt(
                        expected_rate
                        * (1 - expected_rate)
                        / count
                    ),
                )

            # Compare the observed and expected merchant rates.
            rate_passed = (
                abs(observed_rate - expected_rate)
                <= allowed_difference
            )
            # Store this type's sampling result.
            report_rows.append({
                "dataset_group": group_name,
                "type": transaction_type,
                "count": count,
                "expected_merchant_rate": expected_rate,
                "observed_merchant_rate": observed_rate,
                "allowed_difference": allowed_difference,
                "passed": rate_passed,
            })
            # Keep the overall result false if any type fails.
            passed = passed and rate_passed
            # Print one PASS/FAIL line for this group and type.
            report_check(
                options,
                rate_passed,
                f"{group_name} {transaction_type}: "
                f"{observed_rate:.4%} observed, "
                f"{expected_rate:.4%} expected, "
                f"n={count}",
            )

    # Build a DataFrame from the sampling rows.
    report = pd.DataFrame(report_rows)
    # Save the recipient-sampling report.
    save_report(options, report, "recipient_class_sampling.csv")
    # Return the overall sampling result.
    return passed


# =========================================================
# 3. VELOCITY BURST DIAGNOSTICS
# =========================================================

# Print velocity diagnostics for malicious and legitimate bursts.
def investigate_velocity(options, df):
    # Print the section heading.
    print_section("3. VELOCITY BURST DIAGNOSTICS")

    # Select the two velocity scenario labels.
    velocity_labels = [
        "ato_velocity_burst",
        "legitimate_velocity",
    ]

    # Keep only velocity rows for account-level summaries.
    velocity = df[df["ato_scenario"].isin(velocity_labels)].copy()

    # Aggregate velocity by dataset group and sender.
    account_velocity = (
        velocity.groupby(["dataset_group", "nameOrig"])
        .agg(
            transaction_count=("amount", "size"),
            active_steps=("step", "nunique"),
            first_step=("step", "min"),
            last_step=("step", "max"),
            total_amount=("amount", "sum"),
            average_amount=("amount", "mean"),
        )
    )

    # Select malicious velocity accounts.
    ato_velocity = account_velocity.loc[
        account_velocity.index.get_level_values(0) == "ato"
    ]

    # Find malicious accounts without exactly 12 transactions.
    unexpected = ato_velocity[
        ato_velocity["transaction_count"] != 12
    ]

    # Select legitimate velocity accounts.
    legitimate_velocity = account_velocity.loc[
        account_velocity.index.get_level_values(0)
        == "legitimate_lookalike"
    ]

    if options.verbose:
        # Introduce the account-level velocity table.
        print("\nAccount-level velocity:")

        # Print a compact summary of the velocity accounts.
        print(
            account_velocity.groupby(level=0)
            .agg(
                account_count=("transaction_count", "size"),
                min_transactions=("transaction_count", "min"),
                median_transactions=("transaction_count", "median"),
                max_transactions=("transaction_count", "max"),
                max_active_steps=("active_steps", "max"),
            )
            .to_string()
        )

        # Introduce the malicious velocity check.
        print("\nATO velocity accounts with unexpected transaction counts:")

        # Print unexpected accounts, or a clear success message.
        print(
            unexpected.to_string()
            if not unexpected.empty
            else "None. All ATO velocity accounts have 12 transactions."
        )

        # Introduce the legitimate velocity table.
        print("\nLegitimate velocity accounts:")

        # Print the legitimate velocity accounts.
        print(legitimate_velocity.to_string())
    else:
        print(
            f"ATO accounts: {len(ato_velocity)} | "
            f"unexpected transaction counts: {len(unexpected)} | "
            f"legitimate accounts: {len(legitimate_velocity)}"
        )

    # Save the account-velocity report.
    save_report(options, account_velocity, "account_velocity_diagnostics.csv")


# =========================================================
# 4. AMOUNT DEVIATION DIAGNOSTICS
# =========================================================

# Print amount-deviation diagnostics for ATO and legitimate large amounts.
def investigate_amount_deviation(options, df):
    # Print the section heading.
    print_section("4. AMOUNT DEVIATION DIAGNOSTICS")

    # Use normal history as the amount baseline.
    history = df[df["ato_scenario"] == NORMAL_LABEL]

    # Compute per-sender historical amount statistics.
    historical_statistics = (
        history.groupby("nameOrig")["amount"]
        .agg(
            historical_median="median",
            historical_mean="mean",
            historical_max="max",
            historical_count="count",
        )
    )

    # Select the two scenarios that compare against historical amounts.
    relevant = df[
        df["ato_scenario"].isin([
            "ato_amount_deviation",
            "legitimate_large_amount",
        ])
    ].copy()

    # Join historical statistics onto the selected scenario rows.
    relevant = relevant.join(historical_statistics, on="nameOrig")

    # Compute amount divided by the sender's historical median.
    relevant["amount_ratio"] = (
        relevant["amount"] / relevant["historical_median"]
    )

    # Compute amount divided by the sender's historical maximum.
    relevant["historical_max_ratio"] = (
        relevant["amount"] / relevant["historical_max"]
    )

    # Find ATO rows below the 2.5x minimum ratio.
    failures = relevant[
        (relevant["dataset_group"] == "ato")
        & (relevant["amount_ratio"] < 2.5 - 1e-10)
    ]

    if options.verbose:
        # Introduce the amount-ratio comparison.
        print("\nAmount deviation comparison:")

        # Print ratio summaries for each dataset group.
        print(
            relevant.groupby("dataset_group")["amount_ratio"]
            .agg(
                count="count",
                minimum="min",
                median="median",
                maximum="max",
            )
            .round(4)
            .to_string()
        )

        # Introduce the ATO amount-deviation failure check.
        print("\nATO amount deviations below 2.5x:")

        # Print failures, or a clear success message.
        print(
            failures[
                [
                    "nameOrig",
                    "amount",
                    "historical_median",
                    "amount_ratio",
                ]
            ].to_string(index=False)
            if not failures.empty
            else "None."
        )
    else:
        ato_ratios = relevant.loc[
            relevant["dataset_group"] == "ato",
            "amount_ratio",
        ]
        median_ratio = (
            ato_ratios.median() if not ato_ratios.empty else np.nan
        )
        print(
            f"ATO rows: {len(ato_ratios)} | "
            f"below 2.5x: {len(failures)} | "
            f"median ratio: {median_ratio:.4f}"
        )

    # Save the amount-deviation report.
    save_report(options, relevant, "amount_deviation_diagnostics.csv")


# =========================================================
# 5. UNFAMILIAR RECIPIENT DIAGNOSTICS
# =========================================================

# Print recipient-familiarity diagnostics for novelty scenarios.
def investigate_unfamiliar_recipients(options, df):
    # Print the section heading.
    print_section("5. UNFAMILIAR RECIPIENT DIAGNOSTICS")

    # Select the malicious and legitimate novelty scenarios.
    relevant_labels = [
        "ato_unfamiliar_recipient",
        "legitimate_new_recipients",
    ]

    # Track recipients seen by each sender before the current row.
    seen_by_sender = {}
    # Record whether each selected row's recipient was already seen.
    seen_at_event = {}

    # Replay rows in event order so familiarity uses only prior events.
    for row in df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    ).itertuples(index=False):
        # Read or create the sender's seen-recipient set.
        seen = seen_by_sender.setdefault(row.nameOrig, set())
        # Record familiarity only for the selected novelty scenarios.
        if row.ato_scenario in relevant_labels:
            # Store whether the recipient was seen before this event.
            seen_at_event[row.event_sequence] = (
                row.nameDest in seen
            )
        # Mark the recipient as seen for later events.
        seen.add(row.nameDest)

    # Select the novelty-scenario rows for reporting.
    relevant = df[
        df["ato_scenario"].isin(relevant_labels)
    ].copy()
    # Attach the pre-event familiarity result by event sequence.
    relevant["recipient_seen_before_event"] = relevant[
        "event_sequence"
    ].map(seen_at_event)

    # Summarize familiarity by dataset group.
    summary = (
        relevant.groupby("dataset_group")
        .agg(
            transactions=("nameDest", "size"),
            previously_seen=(
                "recipient_seen_before_event",
                "sum",
            ),
        )
    )

    # Derive the count of previously unseen recipients.
    summary["previously_unseen"] = (
        summary["transactions"] - summary["previously_seen"]
    )

    # Convert the unseen count into a percentage.
    summary["unseen_percentage"] = (
        summary["previously_unseen"]
        / summary["transactions"]
        * 100
    )

    if options.verbose:
        # Introduce the recipient-familiarity comparison.
        print("\nRecipient familiarity comparison:")
        print(summary.round(2).to_string())

        # Explain what the novelty check compares against.
        print(
            "\nATO unfamiliar-recipient and legitimate-new-recipient events "
            "are checked against all earlier events for that sender."
        )
    else:
        for group, row in summary.iterrows():
            print(
                f"{group}: rows={int(row['transactions'])} | "
                f"unseen={int(row['previously_unseen'])} "
                f"({row['unseen_percentage']:.2f}%)"
            )

    # Find selected rows whose recipient was already seen.
    failures = relevant[
        relevant["recipient_seen_before_event"]
    ]
    # Print the pass/fail result with the violation count.
    report_check(
        options,
        failures.empty,
        "No selected recipient was previously used at its event position "
        f"({len(failures)} violations)",
    )

    # Save the summary report.
    save_report(
        options,
        summary,
        "recipient_familiarity_summary.csv",
    )
    # Save the row-level familiarity report.
    save_report(
        options,
        relevant,
        "recipient_familiarity_transactions.csv",
    )


# =========================================================
# 6. TRANSACTION TYPE DEVIATION
# =========================================================

# Print transaction-type deviation diagnostics.
def investigate_transaction_type_deviation(options, df):
    # Print the section heading.
    print_section("6. TRANSACTION TYPE DEVIATION")

    # Use normal history as the type baseline.
    history = df[df["ato_scenario"] == NORMAL_LABEL]

    # Select the malicious and legitimate type scenarios.
    relevant = df[
        df["ato_scenario"].isin([
            "ato_transaction_type_deviation",
            "legitimate_type_variation",
        ])
    ]

    # Count historical transaction types for each sender.
    historical_counts = (
        history.groupby(["nameOrig", "type"])
        .size()
        .unstack(fill_value=0)
    )

    # Collect per-account, per-type comparison rows.
    results = []

    # Check each scenario account against its history.
    for account, group in relevant.groupby("nameOrig"):
        # Skip accounts that never appeared in normal history.
        if account not in historical_counts.index:
            continue

        # Read the sender's historical type counts.
        counts = historical_counts.loc[account]
        # Compute the sender's total historical transactions.
        historical_total = counts.sum()
        # Count generated transaction types for this account.
        generated_types = group["type"].value_counts()

        # Compare each generated type with its historical frequency.
        for transaction_type, generated_count in generated_types.items():
            # Read the historical count for this type.
            historical_count = int(counts.get(transaction_type, 0))
            # Compute the type's historical share.
            historical_share = historical_count / historical_total

            # Store the comparison row.
            results.append({
                "nameOrig": account,
                "dataset_group": group["dataset_group"].iloc[0],
                "transaction_type": transaction_type,
                "historical_count": historical_count,
                "historical_share": historical_share,
                "generated_count": generated_count,
            })

    # Build a DataFrame from the comparison rows.
    result_df = pd.DataFrame(results)

    if options.verbose:
        # Introduce the detailed type comparison.
        print("\nGenerated transaction types versus historical frequencies:")

        # Print the detailed rows, or a no-results message.
        print(
            result_df.to_string(index=False)
            if not result_df.empty
            else "No results."
        )

        # Introduce the grouped type summary.
        print("\nScenario group summary:")

        # Print the summary only when there are rows.
        if not result_df.empty:
            # Sum historical and generated counts by group and type.
            print(
                result_df.groupby(
                    ["dataset_group", "transaction_type"]
                )[["historical_count", "generated_count"]]
                .sum()
                .to_string()
            )
    else:
        if result_df.empty:
            compared_accounts = 0
            never_used = 0
        else:
            compared_accounts = result_df["nameOrig"].nunique()
            never_used = int(
                result_df["historical_count"].eq(0).sum()
            )
        print(
            f"Rows: {len(result_df)} | "
            f"accounts: {compared_accounts} | "
            f"never-used-before rows: {never_used}"
        )

    # Save the type-deviation report.
    save_report(
        options,
        result_df,
        "transaction_type_deviation_diagnostics.csv",
    )


# =========================================================
# 7. LEGITIMATE LOOKALIKE INVESTIGATION
# =========================================================

# Compare legitimate lookalikes with malicious and normal rows.
def investigate_legitimate_lookalikes(options, df):
    # Print the section heading.
    print_section("7. LEGITIMATE LOOKALIKE INVESTIGATION")

    # Select legitimate lookalike rows.
    legitimate = df[df["dataset_group"] == "legitimate_lookalike"]
    # Select malicious ATO rows.
    ato = df[df["dataset_group"] == "ato"]
    # Select normal-history rows.
    normal = df[df["dataset_group"] == "normal_history"]

    # Build a side-by-side amount description table.
    comparison = pd.concat(
        {
            "ATO": ato["amount"].describe(),
            "Legitimate lookalike": legitimate["amount"].describe(),
            "Normal history": normal["amount"].describe(),
        },
        axis=1,
    )

    if options.verbose:
        # Introduce dataset-group counts.
        print("\nTransaction counts:")
        print(df.groupby("dataset_group").size().to_string())

        # Introduce amount comparisons across groups.
        print("\nATO versus legitimate transaction statistics:")

        # Print the comparison with rounded values.
        print(comparison.round(2).to_string())

        # Introduce the legitimate scenario distribution.
        print("\nLegitimate scenario distribution:")
        print(legitimate["ato_scenario"].value_counts().to_string())

        # Introduce the malicious scenario distribution.
        print("\nATO scenario distribution:")
        print(ato["ato_scenario"].value_counts().to_string())

        # Clarify that these comparisons are descriptive, not model performance.
        print(
            "\nImportant: these are descriptive comparisons, "
            "not a measure of model detection performance."
        )
    else:
        print(
            f"Rows by group: {df.groupby('dataset_group').size().to_dict()} | "
            f"legitimate scenarios: "
            f"{legitimate['ato_scenario'].value_counts().to_dict()}"
        )

    # Save the group comparison report.
    save_report(
        options,
        comparison,
        "ato_legitimate_normal_comparison.csv",
    )


# =========================================================
# 8. BALANCE INTEGRITY
# =========================================================

# Print balance-integrity checks.
def investigate_balance_integrity(options, df):
    # Print the section heading.
    print_section("8. BALANCE INTEGRITY")

    # Find rows with negative sender balances beyond tolerance.
    negative_sender = df[
        (df["newbalanceOrig"] < -TOLERANCE)
        | (df["oldbalanceOrg"] < -TOLERANCE)
    ]

    # Find rows with negative recipient balances beyond tolerance.
    negative_recipient = df[
        (df["newbalanceDest"] < -TOLERANCE)
        | (df["oldbalanceDest"] < -TOLERANCE)
    ]
    # Find rows where sender and recipient are the same account.
    self_transfers = df[df["nameOrig"] == df["nameDest"]]

    # Find sender arithmetic mismatches.
    sender_arithmetic_error = df[
        ~np.isclose(
            df["oldbalanceOrg"] - df["amount"],
            df["newbalanceOrig"],
            atol=TOLERANCE,
            rtol=0,
        )
    ]

    # Find recipient arithmetic mismatches.
    recipient_arithmetic_error = df[
        ~np.isclose(
            df["oldbalanceDest"] + df["amount"],
            df["newbalanceDest"],
            atol=TOLERANCE,
            rtol=0,
        )
    ]

    # Map each integrity check to its offending rows.
    checks = {
        "Negative sender balance rows": negative_sender,
        "Negative recipient balance rows": negative_recipient,
        "Self-transfers": self_transfers,
        "Sender arithmetic errors": sender_arithmetic_error,
        "Recipient arithmetic errors": recipient_arithmetic_error,
    }

    # Print the count for each integrity check.
    for name, rows in checks.items():
        # Report how many rows failed this check.
        print(f"{name}: {len(rows):,}")

        # Save offending rows when the check found any.
        if not rows.empty:
            # Build a filename from the check name.
            filename = (
                name.lower()
                .replace(" ", "_")
                .replace("rows", "errors")
            ) + ".csv"

            # Save the offending-row report.
            save_report(options, rows, filename)


# =========================================================
# 9. BALANCE CONTINUITY AND ACCOUNT LEDGER
# =========================================================

# Build an account ledger in processing order.
def build_account_balance_ledger(df):
    """
    Reconstruct each account's balance in transaction-processing order.

    Rows are processed by (step, event_sequence), the same order used
    by balance processing and CSV export.

    For each transaction:
      - Check sender old balance against its previous closing balance.
      - Check recipient old balance against its previous closing balance.
      - Update the sender with newbalanceOrig.
      - Update the recipient with newbalanceDest.

    """

    # Copy the dataset before adding a source-row helper column.
    ordered = df.copy()

    # Do not use a column name beginning with "_" here.
    # Pandas named tuples can rename leading-underscore fields.
    # Preserve the original row position for audit output.
    ordered["source_row"] = np.arange(len(ordered))

    # Sort by the same keys used for balance processing.
    ordered = ordered.sort_values(
        ["step", "event_sequence", "source_row"],
        kind="mergesort",
    )

    # Track each account's latest closing balance.
    last_balances = {}
    # Track the row that produced each latest balance.
    last_transaction_rows = {}

    # Collect sender continuity mismatches.
    sender_mismatches = []
    # Collect recipient continuity mismatches.
    recipient_mismatches = []
    # Track per-account balance and flow statistics.
    account_statistics = {}

    # Walk rows in processing order.
    for row in ordered.itertuples(index=False):
        # Read the sender ID.
        sender = row.nameOrig
        # Read the recipient ID.
        recipient = row.nameDest

        # Convert sender balances to floats for comparison.
        sender_old = float(row.oldbalanceOrg)
        # Convert the sender closing balance to float.
        sender_new = float(row.newbalanceOrig)

        # Convert recipient balances to floats for comparison.
        recipient_old = float(row.oldbalanceDest)
        # Convert the recipient closing balance to float.
        recipient_new = float(row.newbalanceDest)

        # Read the original source-row index.
        source_row = int(row.source_row)

        # Check the sender's opening balance only after the sender was seen before.
        if sender in last_balances:
            # Read the expected opening balance.
            expected = last_balances[sender]

            # Compare with the shared balance tolerance.
            if not np.isclose(
                sender_old,
                expected,
                atol=TOLERANCE,
                rtol=0,
            ):
                # Record the sender mismatch with enough context to audit it.
                sender_mismatches.append({
                    "account": sender,
                    "source_row": source_row,
                    "previous_transaction_row": (
                        last_transaction_rows[sender]
                    ),
                    "step": row.step,
                    "expected_balance": expected,
                    "actual_balance": sender_old,
                    "difference": sender_old - expected,
                    "scenario": row.ato_scenario,
                })

        # Check the recipient's opening balance only after the recipient was seen before.
        if recipient in last_balances:
            # Read the expected opening balance.
            expected = last_balances[recipient]

            # Compare with the shared balance tolerance.
            if not np.isclose(
                recipient_old,
                expected,
                atol=TOLERANCE,
                rtol=0,
            ):
                # Record the recipient mismatch with enough context to audit it.
                recipient_mismatches.append({
                    "account": recipient,
                    "source_row": source_row,
                    "previous_transaction_row": (
                        last_transaction_rows[recipient]
                    ),
                    "step": row.step,
                    "expected_balance": expected,
                    "actual_balance": recipient_old,
                    "difference": recipient_old - expected,
                    "scenario": row.ato_scenario,
                })

        # Initialize the sender's ledger entry only once.
        if sender not in account_statistics:
            # Seed the entry with the sender's opening balance and first step.
            account_statistics[sender] = {
                "initial_balance": sender_old,
                "minimum_balance": min(sender_old, sender_new),
                "transaction_count": 0,
                "outgoing_count": 0,
                "incoming_count": 0,
                "total_outgoing": 0.0,
                "total_incoming": 0.0,
                "first_step": row.step,
                "last_step": row.step,
            }

        # Initialize the recipient's ledger entry only once.
        if recipient not in account_statistics:
            account_statistics[recipient] = {
                # Seed the entry with the recipient's opening balance and first step.
                "initial_balance": recipient_old,
                "minimum_balance": min(
                    recipient_old,
                    recipient_new,
                ),
                "transaction_count": 0,
                "outgoing_count": 0,
                "incoming_count": 0,
                "total_outgoing": 0.0,
                "total_incoming": 0.0,
                "first_step": row.step,
                "last_step": row.step,
            }

        # Update the sender's ledger entry for this transaction.
        sender_stats = account_statistics[sender]
        # Count the transaction.
        sender_stats["transaction_count"] += 1
        # Count it as outgoing.
        sender_stats["outgoing_count"] += 1
        # Add the amount to total outgoing flow.
        sender_stats["total_outgoing"] += float(row.amount)
        # Track the lowest balance seen for the sender.
        sender_stats["minimum_balance"] = min(
            sender_stats["minimum_balance"],
            sender_old,
            sender_new,
        )
        # Record the sender's latest active step.
        sender_stats["last_step"] = row.step

        # Update the recipient's ledger entry for this transaction.
        recipient_stats = account_statistics[recipient]
        # Count the transaction.
        recipient_stats["transaction_count"] += 1
        # Count it as incoming.
        recipient_stats["incoming_count"] += 1
        # Add the amount to total incoming flow.
        recipient_stats["total_incoming"] += float(row.amount)
        # Track the lowest balance seen for the recipient.
        recipient_stats["minimum_balance"] = min(
            recipient_stats["minimum_balance"],
            recipient_old,
            recipient_new,
        )
        # Record the recipient's latest active step.
        recipient_stats["last_step"] = row.step

        # Update the ledger after both checks and store the closing balances.
        last_balances[sender] = sender_new
        # Store the sender's source row.
        last_transaction_rows[sender] = source_row

        # Store the recipient's closing balance.
        last_balances[recipient] = recipient_new
        # Store the recipient's source row.
        last_transaction_rows[recipient] = source_row

    # Collect per-account summary rows.
    summary_rows = []

    # Build one summary row per known account.
    for account, stats in account_statistics.items():
        # Combine account statistics with the final balance.
        summary_rows.append({
            "account": account,
            **stats,
            "final_balance": last_balances[account],
        })

    # Build the account summary table indexed by account.
    account_summary = pd.DataFrame(summary_rows).set_index("account")

    # Build a DataFrame of sender mismatches.
    sender_errors = pd.DataFrame(sender_mismatches)
    # Build a DataFrame of recipient mismatches.
    recipient_errors = pd.DataFrame(recipient_mismatches)

    # Return mismatches and the account summary.
    return sender_errors, recipient_errors, account_summary


# Print balance-continuity diagnostics.
def investigate_balance_continuity(options, df):
    # Print the section heading.
    print_section("9. BALANCE CONTINUITY")

    # Rebuild the ledger once and reuse its outputs.
    (
        sender_errors,
        recipient_errors,
        account_summary,
    ) = build_account_balance_ledger(df)

    # Report sender mismatch count.
    print(f"Sender continuity mismatches: {len(sender_errors):,}")
    # Report recipient mismatch count.
    print(f"Recipient continuity mismatches: {len(recipient_errors):,}")

    # Print the sender pass/fail result.
    report_check(
        options,
        sender_errors.empty,
        "All sender balances are continuous."
        if sender_errors.empty
        else "Sender balance continuity issues found.",
    )
    # Print the sender preview and save the report when needed.
    if not sender_errors.empty:
        if options.verbose:
            # Introduce the sender mismatch preview.
            print("\nFirst 10 sender mismatches:")
            # Print the first ten sender mismatches.
            print(sender_errors.head(10).to_string(index=False))
        # Save the full sender mismatch report.
        save_report(
            options,
            sender_errors,
            "sender_balance_continuity_errors.csv",
        )

    # Print the recipient pass/fail result.
    report_check(
        options,
        recipient_errors.empty,
        "All recipient balances are continuous."
        if recipient_errors.empty
        else "Recipient balance continuity issues found.",
    )
    # Print the recipient preview and save the report when needed.
    if not recipient_errors.empty:
        if options.verbose:
            # Introduce the recipient mismatch preview.
            print("\nFirst 10 recipient mismatches:")
            # Print the first ten recipient mismatches.
            print(recipient_errors.head(10).to_string(index=False))
        # Save the full recipient mismatch report.
        save_report(
            options,
            recipient_errors,
            "recipient_balance_continuity_errors.csv",
        )

    # Save the account balance summary.
    save_report(options, account_summary, "account_balance_summary.csv")

    # Return the account summary for reuse.
    return account_summary


# =========================================================
# 10. ACCOUNT-LEVEL BALANCE SUMMARY
# =========================================================

# Print account-level balance summaries.
def investigate_account_balances(options, df):
    # Print the section heading.
    print_section("10. ACCOUNT-LEVEL BALANCE SUMMARY")

    # Reuse the same ledger logic so final balances include both
    # incoming and outgoing transactions.
    _, _, account_summary = build_account_balance_ledger(df)

    if options.verbose:
        # Introduce the lowest-balance accounts.
        print("\nAccounts with the lowest final balances:")
        # Print the ten accounts with the lowest final balances.
        print(
            account_summary.sort_values("final_balance")
            .head(10)
            .round(2)
            .to_string()
        )

        # Introduce transaction-count statistics.
        print("\nAccount transaction-count statistics:")
        # Print the transaction-count distribution.
        print(
            account_summary["transaction_count"]
            .describe()
            .to_string()
        )

        # Introduce balance statistics.
        print("\nAccount balance statistics:")
        # Print statistics for initial, minimum, and final balances.
        print(
            account_summary[
                [
                    "initial_balance",
                    "minimum_balance",
                    "final_balance",
                ]
            ].describe().round(2).to_string()
        )
    else:
        counts = account_summary["transaction_count"]
        print(
            f"Accounts: {len(account_summary):,} | "
            f"transactions min/median/max: "
            f"{int(counts.min())}/{counts.median():.1f}/"
            f"{int(counts.max())} | "
            f"minimum final balance: "
            f"{account_summary['final_balance'].min():.2f}"
        )

    # This is a separate report from the ledger report created in
    # section 9; both use the same reconstructed balances.
    save_report(options, account_summary, "account_balance_summary.csv")


# Audit active-period background activity and ATO onset cutoffs.
def investigate_background_activity(options, df):
    """Audit active-period ordinary activity and ATO onset cutoffs."""

    # Print the section heading.
    print_section("ACTIVE-PERIOD BACKGROUND ACTIVITY")

    # Select ordinary background rows.
    background = df[
        df["ato_scenario"] == "background_activity"
    ]
    # Select all active-period rows.
    active = df[df["step"].between(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END)]
    # Select malicious rows.
    ato = df[df["isATO"] == 1]
    # Find each ATO account's first malicious step.
    onset = ato.groupby("nameOrig")["step"].min()
    # Read the future compromised accounts.
    compromised_accounts = set(
        df.loc[df["account_compromised"] == 1, "nameOrig"]
    )
    # Select background rows from compromised accounts.
    compromised_background = background[
        background["nameOrig"].isin(compromised_accounts)
    ]
    # Map each compromised sender to its ATO onset.
    onset_for_background = compromised_background["nameOrig"].map(onset)

    # Record the background and onset checks.
    checks = {
        "Background transactions exist":
            not background.empty,
        "Background events are within steps 169-192":
            background["step"].between(
                ACTIVE_PERIOD_START,
                ACTIVE_PERIOD_END,
            ).all(),
        "Background transactions cover each active step":
            set(background["step"].unique())
            == set(range(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END + 1)),
        "Ordinary background events have isATO = 0":
            background["isATO"].eq(0).all(),
        "Compromised accounts have no background at/after onset":
            (
                onset_for_background.notna()
                & compromised_background["step"].lt(onset_for_background)
            ).all(),
        "Active period has both positive and negative events":
            active["isATO"].eq(1).any()
            and active["isATO"].eq(0).any(),
    }

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        # Print the check result.
        report_check(options, passed, name)

    # All background checks must pass.
    return all(checks.values())


# =========================================================
# 11. TEMPORAL DISTRIBUTION
# =========================================================

# Print temporal distribution diagnostics.
def investigate_temporal_distribution(options, df):
    # Print the section heading.
    print_section("11. TEMPORAL DISTRIBUTION")

    # Count rows per step and dataset group.
    temporal = (
        df.groupby(["step", "dataset_group"])
        .size()
        .unstack(fill_value=0)
    )

    # Count non-normal rows per step and group.
    scenario_temporal = (
        df[df["dataset_group"] != "normal_history"]
        .groupby(["step", "dataset_group"])
        .size()
        .unstack(fill_value=0)
    )

    if options.verbose:
        # Introduce per-step transaction statistics.
        print("\nTransactions per step:")
        # Print the per-step distribution summary.
        print(temporal.describe().round(2).to_string())

        # Introduce the busiest ATO steps.
        print("\nSteps with highest ATO transaction counts:")

        # Print the busiest ATO steps only when ATO rows exist.
        if "ato" in temporal.columns:
            # Print the top ATO steps.
            print(
                temporal["ato"]
                .sort_values(ascending=False)
                .head(15)
                .to_string()
            )

        # Introduce the scenario-only per-step table.
        print("\nScenario transactions per step:")

        # Print the scenario temporal table.
        print(scenario_temporal.to_string())
    else:
        max_ato = (
            int(temporal["ato"].max())
            if "ato" in temporal.columns
            else 0
        )
        print(
            f"Steps: {len(temporal)} | "
            f"max ATO rows per step: {max_ato} | "
            f"scenario steps: {len(scenario_temporal)}"
        )

    # Save the temporal distribution report.
    save_report(
        options,
        temporal,
        "temporal_transaction_distribution.csv",
    )
    # Save the scenario temporal report.
    save_report(
        options,
        scenario_temporal,
        "scenario_temporal_distribution.csv",
    )


# =========================================================
# 12. LABEL AND METADATA CONSISTENCY
# =========================================================

# Print label and metadata consistency checks.
def investigate_label_consistency(options, df):
    # Print the section heading.
    print_section("12. LABEL AND METADATA CONSISTENCY")

    # Identify malicious scenario rows.
    expected_ato = df["ato_scenario"].isin(ATO_LABELS)
    # Identify legitimate scenario rows.
    expected_legitimate = df["ato_scenario"].isin(LEGITIMATE_LABELS)
    # Identify normal-history rows.
    expected_normal = df["ato_scenario"].eq(NORMAL_LABEL)
    # Identify background rows.
    expected_background = df["ato_scenario"].eq("background_activity")

    # Record every label and metadata check.
    checks = {
        "ATO scenarios have isATO = 1":
            df.loc[expected_ato, "isATO"].eq(1).all(),

        "Legitimate scenarios have isATO = 0":
            df.loc[expected_legitimate, "isATO"].eq(0).all(),

        "Normal history has isATO = 0":
            df.loc[expected_normal, "isATO"].eq(0).all(),
        "Background activity has isATO = 0":
            df.loc[expected_background, "isATO"].eq(0).all(),

        "ATO scenarios have compromised metadata":
            df.loc[expected_ato, "account_compromised"].eq(1).all(),

        "Legitimate scenarios have non-compromised metadata":
            df.loc[
                expected_legitimate,
                "account_compromised",
            ].eq(0).all(),

        "Normal history has synthetic source":
            df.loc[
                expected_normal,
                "dataset_source",
            ].eq("synthetic").all(),
        "Account compromise metadata is stable per sender":
            df.groupby("nameOrig")[
                "account_compromised"
            ].nunique().le(1).all(),

        "Scenario source is synthetic":
            df.loc[
                ~expected_normal,
                "dataset_source",
            ].eq("synthetic").all(),

        "No unknown scenario labels":
            df["ato_scenario"].isin(
                SCENARIO_LABELS
                | {NORMAL_LABEL, "background_activity"}
            ).all(),
        "ATO event count is exactly 725":
            int(df["isATO"].sum()) == 725,
        "Legitimate scenario count is exactly 80":
            int(expected_legitimate.sum()) == 80,
        "ATO scenario counts are exact":
            df.loc[expected_ato, "ato_scenario"].value_counts().to_dict()
            == {
                "ato_velocity_burst": 300,
                "ato_amount_deviation": 125,
                "ato_unfamiliar_recipient": 150,
                "ato_transaction_type_deviation": 150,
            },
        "Legitimate scenario counts are exact":
            df.loc[
                expected_legitimate,
                "ato_scenario",
            ].value_counts().to_dict()
            == {
                "legitimate_velocity": 30,
                "legitimate_large_amount": 10,
                "legitimate_new_recipients": 30,
                "legitimate_type_variation": 10,
            },

        "PaySim fraud labels remain null":
            df["isFraud"].isna().all(),

        "PaySim flagged fraud labels remain null":
            df["isFlaggedFraud"].isna().all(),
    }

    # Print one PASS/FAIL line per check.
    for name, passed in checks.items():
        # Print the check result.
        report_check(options, passed, name)


# =========================================================
# 13. INVESTIGATION SUMMARY
# =========================================================

# Print a final investigation summary.
def print_investigation_summary(options, df):
    # Print the section heading.
    print_section("13. FINAL INVESTIGATION SUMMARY")

    if options.verbose:
        # Report the total dataset size.
        print(f"Total transactions: {len(df):,}")

        # Report the normal-history row count.
        print(
            f"Normal history: "
            f"{(df['dataset_group'] == 'normal_history').sum():,}"
        )

        # Report the malicious row count.
        print(
            f"ATO transactions: "
            f"{(df['dataset_group'] == 'ato').sum():,}"
        )

        # Report the legitimate lookalike row count.
        print(
            f"Legitimate lookalikes: "
            f"{(df['dataset_group'] == 'legitimate_lookalike').sum():,}"
        )

        # Report distinct senders.
        print(f"Unique sender accounts: {df['nameOrig'].nunique():,}")
        # Report distinct recipients.
        print(f"Unique recipient accounts: {df['nameDest'].nunique():,}")
    else:
        print(
            f"Totals: transactions={len(df):,} | "
            f"normal={(df['dataset_group'] == 'normal_history').sum():,} | "
            f"ATO={(df['dataset_group'] == 'ato').sum():,} | "
            f"legitimate="
            f"{(df['dataset_group'] == 'legitimate_lookalike').sum():,} | "
            f"senders={df['nameOrig'].nunique():,} | "
            f"recipients={df['nameDest'].nunique():,}"
        )

    # Report where diagnostic reports are saved.
    if options.save:
        print(f"Diagnostic reports directory: {options.output_dir}")
    else:
        print("Reports: not written (use --save).")

    # Remind the reader that diagnostics do not decide readiness by themselves.
    print(
        "\nDiagnostics completed. Review the results before "
        "deciding whether the dataset is ready for feature engineering."
    )


# =========================================================
# MAIN
# =========================================================

# Run every diagnostic section in order.
def run_diagnostics(options):
    # Load and validate the dataset once.
    df = load_dataset(options.input_path)

    # Create a descriptive group label for investigation.
    df["dataset_group"] = classify_dataset(df)

    # Print a clear banner.
    print("=" * 70)
    print("TRUSTFLOW - COMPREHENSIVE ATO SCENARIO DIAGNOSTICS")
    print("=" * 70)

    # Run the dataset overview section.
    investigate_dataset_overview(options, df)
    # Run the transaction-distribution section.
    investigate_transaction_distributions(options, df)
    # Run the velocity section.
    investigate_velocity(options, df)
    # Run the amount-deviation section.
    investigate_amount_deviation(options, df)
    # Run the unfamiliar-recipient section.
    investigate_unfamiliar_recipients(options, df)
    # Run the transaction-type section.
    investigate_transaction_type_deviation(options, df)
    # Run the legitimate-lookalike section.
    investigate_legitimate_lookalikes(options, df)
    # Run the balance-integrity section.
    investigate_balance_integrity(options, df)
    # Run the balance-continuity section.
    investigate_balance_continuity(options, df)
    # Run the account-balance section.
    investigate_account_balances(options, df)
    # Run the background-activity section.
    investigate_background_activity(options, df)
    # Run the temporal-distribution section.
    investigate_temporal_distribution(options, df)
    # Run the label-consistency section.
    investigate_label_consistency(options, df)
    # Print the final investigation summary.
    print_investigation_summary(options, df)

    # End default mode with the PASS/FAIL tally.
    if not options.verbose:
        print(
            f"\nChecks: {options.passed_checks} PASS, "
            f"{options.failed_checks} FAIL"
        )


# Parse options and run diagnostics when invoked as a script.
def main(argv=None):
    options = parse_args(argv)
    run_diagnostics(options)


# Run diagnostics only when this file is executed directly.
if __name__ == "__main__":
    main()
