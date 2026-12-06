"""Comprehensive diagnostic investigation of the synthetic ATO dataset."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
DATASET_FILE = SYNTHETIC_DATA_DIR / "synthetic_ato_transactions.csv"
DIAGNOSTICS_DIR = SYNTHETIC_DATA_DIR / "diagnostics"

NORMAL_LABEL = "normal_history"

ATO_LABELS = {
    "ato_velocity_burst",
    "ato_amount_deviation",
    "ato_unfamiliar_recipient",
    "ato_transaction_type_deviation",
}

LEGITIMATE_LABELS = {
    "legitimate_velocity",
    "legitimate_large_amount",
    "legitimate_new_recipients",
    "legitimate_type_variation",
}

SCENARIO_LABELS = ATO_LABELS | LEGITIMATE_LABELS
TOLERANCE = 0.02


# =========================================================
# LOAD DATA
# =========================================================

def load_dataset():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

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

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Validate fields used by the diagnostics.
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

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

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

    sequence = df["event_sequence"].to_numpy(dtype=float)
    if (
        not np.isfinite(sequence).all()
        or not (sequence > 0).all()
        or not (sequence % 1 == 0).all()
    ):
        raise ValueError(
            "event_sequence must contain finite positive whole numbers."
        )
    if len(np.unique(sequence)) != len(df):
        raise ValueError("event_sequence values must be unique.")
    if not np.array_equal(
        np.sort(sequence),
        np.arange(1, len(df) + 1, dtype=float),
    ):
        raise ValueError(
            "event_sequence values must be contiguous with no gaps."
        )

    ordered = df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    )
    if ordered.index.tolist() != df.index.tolist():
        raise ValueError(
            "Dataset rows must be ordered by (step, event_sequence)."
        )

    normal = df[df["ato_scenario"] == NORMAL_LABEL]
    active = df[df["ato_scenario"] != NORMAL_LABEL]
    if (
        normal.empty
        or normal["step"].min() != 1
        or normal["step"].max() != NORMAL_HISTORY_HOURS
    ):
        raise ValueError("Normal-history rows must span steps 1-168.")
    if not np.array_equal(
        np.sort(normal["event_sequence"].to_numpy(dtype=float)),
        np.arange(1, len(normal) + 1, dtype=float),
    ):
        raise ValueError(
            "Normal-history event_sequence values must precede "
            "active-period sequences."
        )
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

    return df


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_report(dataframe, filename):
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = DIAGNOSTICS_DIR / filename

    dataframe.to_csv(output_file, index=True)

    print(f"\nSaved report: {output_file}")


def classify_dataset(df):
    conditions = [
        df["ato_scenario"].eq(NORMAL_LABEL),
        df["ato_scenario"].isin(ATO_LABELS),
        df["ato_scenario"].isin(LEGITIMATE_LABELS),
        df["ato_scenario"].eq("background_activity"),
    ]

    labels = [
        "normal_history",
        "ato",
        "legitimate_lookalike",
        "background_activity",
    ]

    return np.select(conditions, labels, default="unknown")


# =========================================================
# 1. DATASET OVERVIEW
# =========================================================

def investigate_dataset_overview(df):
    print_section("1. DATASET OVERVIEW")

    print(f"Total transactions: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Unique sender accounts: {df['nameOrig'].nunique():,}")
    print(f"Unique recipient accounts: {df['nameDest'].nunique():,}")
    print(f"Unique transaction steps: {df['step'].nunique():,}")
    print(
        f"Transaction step range: "
        f"{df['step'].min()} - {df['step'].max()}"
    )

    print("\nTransaction counts by dataset group:")
    print(df["dataset_group"].value_counts().to_string())

    print("\nTransaction counts by scenario:")
    print(df["ato_scenario"].value_counts().to_string())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isna().sum()
    print(
        missing[missing > 0].to_string()
        if missing.any()
        else "No missing values."
    )

    print("\nDuplicate complete rows:")
    print(int(df.duplicated().sum()))

    print("\nDuplicate transaction identifiers are not available.")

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

    save_report(overview, "dataset_column_overview.csv")


# =========================================================
# 2. TRANSACTION DISTRIBUTIONS
# =========================================================

def investigate_transaction_distributions(df):
    print_section("2. TRANSACTION DISTRIBUTIONS")

    print("\nTransaction type distribution:")

    type_distribution = (
        df.groupby(["dataset_group", "type"])
        .size()
        .unstack(fill_value=0)
    )

    print(type_distribution.to_string())

    print("\nTransaction amount statistics:")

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

    print(amount_statistics.round(2).to_string())

    print("\nAmount percentiles by dataset group:")

    percentile_rows = []

    for group, rows in df.groupby("dataset_group"):
        for percentile in [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
            percentile_rows.append({
                "dataset_group": group,
                "percentile": percentile,
                "amount": rows["amount"].quantile(percentile),
            })

    percentiles = pd.DataFrame(percentile_rows)

    print(
        percentiles.pivot(
            index="percentile",
            columns="dataset_group",
            values="amount",
        ).round(2).to_string()
    )

    save_report(amount_statistics, "transaction_amount_statistics.csv")
    save_report(type_distribution, "transaction_type_distribution.csv")
    save_report(percentiles, "transaction_amount_percentiles.csv")

    investigate_recipient_sampling(df)


def investigate_recipient_sampling(df):
    """Compare observed recipient-class rates with configured type rates."""

    print_section("RECIPIENT CLASS SAMPLING")

    expected_types = set(MERCHANT_RECIPIENT_PROBABILITIES)
    if expected_types != set(df["type"].unique()):
        print("FAIL - Recipient sampling types differ from configuration.")
        return False

    normal = df[df["dataset_group"] == "normal_history"]
    active = df[df["dataset_group"] != "normal_history"]
    report_rows = []
    passed = True

    for group_name, rows in (
        ("normal_history", normal),
        ("active_period", active),
    ):
        for transaction_type, expected_rate in (
            MERCHANT_RECIPIENT_PROBABILITIES.items()
        ):
            typed_rows = rows[rows["type"] == transaction_type]
            count = len(typed_rows)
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

            merchant = typed_rows["nameDest"].map(
                lambda recipient: (
                    isinstance(recipient, str)
                    and recipient.startswith("M")
                )
            )
            observed_rate = float(merchant.mean())
            if group_name == "normal_history":
                allowed_difference = 0.02
            else:
                allowed_difference = max(
                    0.02,
                    3 * np.sqrt(
                        expected_rate
                        * (1 - expected_rate)
                        / count
                    ),
                )

            rate_passed = (
                abs(observed_rate - expected_rate)
                <= allowed_difference
            )
            report_rows.append({
                "dataset_group": group_name,
                "type": transaction_type,
                "count": count,
                "expected_merchant_rate": expected_rate,
                "observed_merchant_rate": observed_rate,
                "allowed_difference": allowed_difference,
                "passed": rate_passed,
            })
            passed = passed and rate_passed
            print(
                f"{'PASS' if rate_passed else 'FAIL'} - "
                f"{group_name} {transaction_type}: "
                f"{observed_rate:.4%} observed, "
                f"{expected_rate:.4%} expected, "
                f"n={count}"
            )

    report = pd.DataFrame(report_rows)
    save_report(report, "recipient_class_sampling.csv")
    return passed


# =========================================================
# 3. VELOCITY BURST DIAGNOSTICS
# =========================================================

def investigate_velocity(df):
    print_section("3. VELOCITY BURST DIAGNOSTICS")

    velocity_labels = [
        "ato_velocity_burst",
        "legitimate_velocity",
    ]

    velocity = df[df["ato_scenario"].isin(velocity_labels)].copy()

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

    print("\nAccount-level velocity:")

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

    print("\nATO velocity accounts with unexpected transaction counts:")

    ato_velocity = account_velocity.loc[
        account_velocity.index.get_level_values(0) == "ato"
    ]

    unexpected = ato_velocity[
        ato_velocity["transaction_count"] != 12
    ]

    print(
        unexpected.to_string()
        if not unexpected.empty
        else "None. All ATO velocity accounts have 12 transactions."
    )

    print("\nLegitimate velocity accounts:")

    legitimate_velocity = account_velocity.loc[
        account_velocity.index.get_level_values(0)
        == "legitimate_lookalike"
    ]

    print(legitimate_velocity.to_string())

    save_report(account_velocity, "account_velocity_diagnostics.csv")


# =========================================================
# 4. AMOUNT DEVIATION DIAGNOSTICS
# =========================================================

def investigate_amount_deviation(df):
    print_section("4. AMOUNT DEVIATION DIAGNOSTICS")

    history = df[df["ato_scenario"] == NORMAL_LABEL]

    historical_statistics = (
        history.groupby("nameOrig")["amount"]
        .agg(
            historical_median="median",
            historical_mean="mean",
            historical_max="max",
            historical_count="count",
        )
    )

    relevant = df[
        df["ato_scenario"].isin([
            "ato_amount_deviation",
            "legitimate_large_amount",
        ])
    ].copy()

    relevant = relevant.join(historical_statistics, on="nameOrig")

    relevant["amount_ratio"] = (
        relevant["amount"] / relevant["historical_median"]
    )

    relevant["historical_max_ratio"] = (
        relevant["amount"] / relevant["historical_max"]
    )

    print("\nAmount deviation comparison:")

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

    print("\nATO amount deviations below 2.5x:")

    failures = relevant[
        (relevant["dataset_group"] == "ato")
        & (relevant["amount_ratio"] < 2.5 - 1e-10)
    ]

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

    save_report(relevant, "amount_deviation_diagnostics.csv")


# =========================================================
# 5. UNFAMILIAR RECIPIENT DIAGNOSTICS
# =========================================================

def investigate_unfamiliar_recipients(df):
    print_section("5. UNFAMILIAR RECIPIENT DIAGNOSTICS")

    relevant_labels = [
        "ato_unfamiliar_recipient",
        "legitimate_new_recipients",
    ]

    seen_by_sender = {}
    seen_at_event = {}

    for row in df.sort_values(
        ["step", "event_sequence"],
        kind="mergesort",
    ).itertuples(index=False):
        seen = seen_by_sender.setdefault(row.nameOrig, set())
        if row.ato_scenario in relevant_labels:
            seen_at_event[row.event_sequence] = (
                row.nameDest in seen
            )
        seen.add(row.nameDest)

    relevant = df[
        df["ato_scenario"].isin(relevant_labels)
    ].copy()
    relevant["recipient_seen_before_event"] = relevant[
        "event_sequence"
    ].map(seen_at_event)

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

    summary["previously_unseen"] = (
        summary["transactions"] - summary["previously_seen"]
    )

    summary["unseen_percentage"] = (
        summary["previously_unseen"]
        / summary["transactions"]
        * 100
    )

    print("\nRecipient familiarity comparison:")
    print(summary.round(2).to_string())

    print(
        "\nATO unfamiliar-recipient and legitimate-new-recipient events "
        "are checked against all earlier events for that sender."
    )

    failures = relevant[
        relevant["recipient_seen_before_event"]
    ]
    print(
        f"{'PASS' if failures.empty else 'FAIL'} - "
        f"No selected recipient was previously used at its event position "
        f"({len(failures)} violations)"
    )

    save_report(summary, "recipient_familiarity_summary.csv")
    save_report(relevant, "recipient_familiarity_transactions.csv")


# =========================================================
# 6. TRANSACTION TYPE DEVIATION
# =========================================================

def investigate_transaction_type_deviation(df):
    print_section("6. TRANSACTION TYPE DEVIATION")

    history = df[df["ato_scenario"] == NORMAL_LABEL]

    relevant = df[
        df["ato_scenario"].isin([
            "ato_transaction_type_deviation",
            "legitimate_type_variation",
        ])
    ]

    historical_counts = (
        history.groupby(["nameOrig", "type"])
        .size()
        .unstack(fill_value=0)
    )

    results = []

    for account, group in relevant.groupby("nameOrig"):
        if account not in historical_counts.index:
            continue

        counts = historical_counts.loc[account]
        historical_total = counts.sum()
        generated_types = group["type"].value_counts()

        for transaction_type, generated_count in generated_types.items():
            historical_count = int(counts.get(transaction_type, 0))
            historical_share = historical_count / historical_total

            results.append({
                "nameOrig": account,
                "dataset_group": group["dataset_group"].iloc[0],
                "transaction_type": transaction_type,
                "historical_count": historical_count,
                "historical_share": historical_share,
                "generated_count": generated_count,
            })

    result_df = pd.DataFrame(results)

    print("\nGenerated transaction types versus historical frequencies:")

    print(
        result_df.to_string(index=False)
        if not result_df.empty
        else "No results."
    )

    print("\nScenario group summary:")

    if not result_df.empty:
        print(
            result_df.groupby(
                ["dataset_group", "transaction_type"]
            )[["historical_count", "generated_count"]]
            .sum()
            .to_string()
        )

    save_report(result_df, "transaction_type_deviation_diagnostics.csv")


# =========================================================
# 7. LEGITIMATE LOOKALIKE INVESTIGATION
# =========================================================

def investigate_legitimate_lookalikes(df):
    print_section("7. LEGITIMATE LOOKALIKE INVESTIGATION")

    legitimate = df[df["dataset_group"] == "legitimate_lookalike"]
    ato = df[df["dataset_group"] == "ato"]
    normal = df[df["dataset_group"] == "normal_history"]

    print("\nTransaction counts:")
    print(df.groupby("dataset_group").size().to_string())

    print("\nATO versus legitimate transaction statistics:")

    comparison = pd.concat(
        {
            "ATO": ato["amount"].describe(),
            "Legitimate lookalike": legitimate["amount"].describe(),
            "Normal history": normal["amount"].describe(),
        },
        axis=1,
    )

    print(comparison.round(2).to_string())

    print("\nLegitimate scenario distribution:")
    print(legitimate["ato_scenario"].value_counts().to_string())

    print("\nATO scenario distribution:")
    print(ato["ato_scenario"].value_counts().to_string())

    print(
        "\nImportant: these are descriptive comparisons, "
        "not a measure of model detection performance."
    )

    save_report(comparison, "ato_legitimate_normal_comparison.csv")


# =========================================================
# 8. BALANCE INTEGRITY
# =========================================================

def investigate_balance_integrity(df):
    print_section("8. BALANCE INTEGRITY")

    negative_sender = df[
        (df["newbalanceOrig"] < -TOLERANCE)
        | (df["oldbalanceOrg"] < -TOLERANCE)
    ]

    negative_recipient = df[
        (df["newbalanceDest"] < -TOLERANCE)
        | (df["oldbalanceDest"] < -TOLERANCE)
    ]
    self_transfers = df[df["nameOrig"] == df["nameDest"]]

    sender_arithmetic_error = df[
        ~np.isclose(
            df["oldbalanceOrg"] - df["amount"],
            df["newbalanceOrig"],
            atol=TOLERANCE,
            rtol=0,
        )
    ]

    recipient_arithmetic_error = df[
        ~np.isclose(
            df["oldbalanceDest"] + df["amount"],
            df["newbalanceDest"],
            atol=TOLERANCE,
            rtol=0,
        )
    ]

    checks = {
        "Negative sender balance rows": negative_sender,
        "Negative recipient balance rows": negative_recipient,
        "Self-transfers": self_transfers,
        "Sender arithmetic errors": sender_arithmetic_error,
        "Recipient arithmetic errors": recipient_arithmetic_error,
    }

    for name, rows in checks.items():
        print(f"{name}: {len(rows):,}")

        if not rows.empty:
            filename = (
                name.lower()
                .replace(" ", "_")
                .replace("rows", "errors")
            ) + ".csv"

            save_report(rows, filename)


# =========================================================
# 9. BALANCE CONTINUITY AND ACCOUNT LEDGER
# =========================================================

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

    ordered = df.copy()

    # Do not use a column name beginning with "_" here.
    # Pandas named tuples can rename leading-underscore fields.
    ordered["source_row"] = np.arange(len(ordered))

    ordered = ordered.sort_values(
        ["step", "event_sequence", "source_row"],
        kind="mergesort",
    )

    last_balances = {}
    last_transaction_rows = {}

    sender_mismatches = []
    recipient_mismatches = []
    account_statistics = {}

    for row in ordered.itertuples(index=False):
        sender = row.nameOrig
        recipient = row.nameDest

        sender_old = float(row.oldbalanceOrg)
        sender_new = float(row.newbalanceOrig)

        recipient_old = float(row.oldbalanceDest)
        recipient_new = float(row.newbalanceDest)

        source_row = int(row.source_row)

        # Check sender's opening balance.
        if sender in last_balances:
            expected = last_balances[sender]

            if not np.isclose(
                sender_old,
                expected,
                atol=TOLERANCE,
                rtol=0,
            ):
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

        # Check recipient's opening balance.
        if recipient in last_balances:
            expected = last_balances[recipient]

            if not np.isclose(
                recipient_old,
                expected,
                atol=TOLERANCE,
                rtol=0,
            ):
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

        # Initialize statistics for accounts when first encountered.
        if sender not in account_statistics:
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

        if recipient not in account_statistics:
            account_statistics[recipient] = {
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

        # Update sender statistics.
        sender_stats = account_statistics[sender]
        sender_stats["transaction_count"] += 1
        sender_stats["outgoing_count"] += 1
        sender_stats["total_outgoing"] += float(row.amount)
        sender_stats["minimum_balance"] = min(
            sender_stats["minimum_balance"],
            sender_old,
            sender_new,
        )
        sender_stats["last_step"] = row.step

        # Update recipient statistics.
        recipient_stats = account_statistics[recipient]
        recipient_stats["transaction_count"] += 1
        recipient_stats["incoming_count"] += 1
        recipient_stats["total_incoming"] += float(row.amount)
        recipient_stats["minimum_balance"] = min(
            recipient_stats["minimum_balance"],
            recipient_old,
            recipient_new,
        )
        recipient_stats["last_step"] = row.step

        # Update the account ledger after checking both opening balances.
        last_balances[sender] = sender_new
        last_transaction_rows[sender] = source_row

        last_balances[recipient] = recipient_new
        last_transaction_rows[recipient] = source_row

    summary_rows = []

    for account, stats in account_statistics.items():
        summary_rows.append({
            "account": account,
            **stats,
            "final_balance": last_balances[account],
        })

    account_summary = pd.DataFrame(summary_rows).set_index("account")

    sender_errors = pd.DataFrame(sender_mismatches)
    recipient_errors = pd.DataFrame(recipient_mismatches)

    return sender_errors, recipient_errors, account_summary


def investigate_balance_continuity(df):
    print_section("9. BALANCE CONTINUITY")

    (
        sender_errors,
        recipient_errors,
        account_summary,
    ) = build_account_balance_ledger(df)

    print(f"Sender continuity mismatches: {len(sender_errors):,}")
    print(f"Recipient continuity mismatches: {len(recipient_errors):,}")

    if sender_errors.empty:
        print("PASS - All sender balances are continuous.")
    else:
        print("FAIL - Sender balance continuity issues found.")
        print("\nFirst 10 sender mismatches:")
        print(sender_errors.head(10).to_string(index=False))
        save_report(
            sender_errors,
            "sender_balance_continuity_errors.csv",
        )

    if recipient_errors.empty:
        print("PASS - All recipient balances are continuous.")
    else:
        print("FAIL - Recipient balance continuity issues found.")
        print("\nFirst 10 recipient mismatches:")
        print(recipient_errors.head(10).to_string(index=False))
        save_report(
            recipient_errors,
            "recipient_balance_continuity_errors.csv",
        )

    save_report(account_summary, "account_balance_summary.csv")

    return account_summary


# =========================================================
# 10. ACCOUNT-LEVEL BALANCE SUMMARY
# =========================================================

def investigate_account_balances(df):
    print_section("10. ACCOUNT-LEVEL BALANCE SUMMARY")

    # Reuse the same ledger logic so final balances include both
    # incoming and outgoing transactions.
    _, _, account_summary = build_account_balance_ledger(df)

    print("\nAccounts with the lowest final balances:")
    print(
        account_summary.sort_values("final_balance")
        .head(10)
        .round(2)
        .to_string()
    )

    print("\nAccount transaction-count statistics:")
    print(
        account_summary["transaction_count"]
        .describe()
        .to_string()
    )

    print("\nAccount balance statistics:")
    print(
        account_summary[
            [
                "initial_balance",
                "minimum_balance",
                "final_balance",
            ]
        ].describe().round(2).to_string()
    )

    # This is a separate report from the ledger report created in
    # section 9; both use the same reconstructed balances.
    save_report(account_summary, "account_balance_summary.csv")


def investigate_background_activity(df):
    """Audit active-period ordinary activity and ATO onset cutoffs."""

    print_section("ACTIVE-PERIOD BACKGROUND ACTIVITY")

    background = df[
        df["ato_scenario"] == "background_activity"
    ]
    active = df[df["step"].between(ACTIVE_PERIOD_START, ACTIVE_PERIOD_END)]
    ato = df[df["isATO"] == 1]
    onset = ato.groupby("nameOrig")["step"].min()
    compromised_accounts = set(
        df.loc[df["account_compromised"] == 1, "nameOrig"]
    )
    compromised_background = background[
        background["nameOrig"].isin(compromised_accounts)
    ]
    onset_for_background = compromised_background["nameOrig"].map(onset)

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

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    return all(checks.values())


# =========================================================
# 11. TEMPORAL DISTRIBUTION
# =========================================================

def investigate_temporal_distribution(df):
    print_section("11. TEMPORAL DISTRIBUTION")

    temporal = (
        df.groupby(["step", "dataset_group"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nTransactions per step:")
    print(temporal.describe().round(2).to_string())

    print("\nSteps with highest ATO transaction counts:")

    if "ato" in temporal.columns:
        print(
            temporal["ato"]
            .sort_values(ascending=False)
            .head(15)
            .to_string()
        )

    print("\nScenario transactions per step:")

    scenario_temporal = (
        df[df["dataset_group"] != "normal_history"]
        .groupby(["step", "dataset_group"])
        .size()
        .unstack(fill_value=0)
    )

    print(scenario_temporal.to_string())

    save_report(temporal, "temporal_transaction_distribution.csv")
    save_report(scenario_temporal, "scenario_temporal_distribution.csv")


# =========================================================
# 12. LABEL AND METADATA CONSISTENCY
# =========================================================

def investigate_label_consistency(df):
    print_section("12. LABEL AND METADATA CONSISTENCY")

    expected_ato = df["ato_scenario"].isin(ATO_LABELS)
    expected_legitimate = df["ato_scenario"].isin(LEGITIMATE_LABELS)
    expected_normal = df["ato_scenario"].eq(NORMAL_LABEL)
    expected_background = df["ato_scenario"].eq("background_activity")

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

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")


# =========================================================
# 13. INVESTIGATION SUMMARY
# =========================================================

def print_investigation_summary(df):
    print_section("13. FINAL INVESTIGATION SUMMARY")

    print(f"Total transactions: {len(df):,}")

    print(
        f"Normal history: "
        f"{(df['dataset_group'] == 'normal_history').sum():,}"
    )

    print(
        f"ATO transactions: "
        f"{(df['dataset_group'] == 'ato').sum():,}"
    )

    print(
        f"Legitimate lookalikes: "
        f"{(df['dataset_group'] == 'legitimate_lookalike').sum():,}"
    )

    print(f"Unique sender accounts: {df['nameOrig'].nunique():,}")
    print(f"Unique recipient accounts: {df['nameDest'].nunique():,}")

    print(f"Diagnostic reports directory: {DIAGNOSTICS_DIR}")

    print(
        "\nDiagnostics completed. Review the results before "
        "deciding whether the dataset is ready for feature engineering."
    )


# =========================================================
# MAIN
# =========================================================

def main():
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    # Create a descriptive group label for investigation.
    df["dataset_group"] = classify_dataset(df)

    print("=" * 70)
    print("TRUSTFLOW - COMPREHENSIVE ATO SCENARIO DIAGNOSTICS")
    print("=" * 70)

    investigate_dataset_overview(df)
    investigate_transaction_distributions(df)
    investigate_velocity(df)
    investigate_amount_deviation(df)
    investigate_unfamiliar_recipients(df)
    investigate_transaction_type_deviation(df)
    investigate_legitimate_lookalikes(df)
    investigate_balance_integrity(df)
    investigate_balance_continuity(df)
    investigate_account_balances(df)
    investigate_background_activity(df)
    investigate_temporal_distribution(df)
    investigate_label_consistency(df)
    print_investigation_summary(df)


if __name__ == "__main__":
    main()
