# Purpose: Hold the pure A15b matched-volume control helpers for the LOSO reproduction gate, control rows, totals, guard, and markdown.
# Inputs: In-memory arrays, recorded aggregate LOSO counts, and aggregate payloads only; no model fitting or file writes occur here.
# Outputs: Validated gate records, per-scenario matched-volume counts, totals, and markdown generated from payload values.
# How to run: Imported by tests/test_ato_hybrid_control.py and src/audits/step_run_ato_hybrid_control.py.
# Used by: the A15b ato-hybrid-control one-shot run; all results are descriptive only.

# Resolve output paths for the one-shot guard without writing files here.
from pathlib import Path

# Use numpy for aligned arrays, thresholds, and exact counts.
import numpy as np

# Import the frozen logistic threshold and exact pooled-volume threshold helper.
from src.audits.ato_hybrid import (
    # Use the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Choose the threshold whose inclusive alert count matches a target volume.
    match_pooled_volume_threshold,
)

# Record all required A15b interpretation limits verbatim.
CONTROL_LIMITS = (
    # State that the dataset is simulated.
    "simulated data",
    # Restrict claims to dev OOF rows only.
    "dev OOF only; Model B test steps 1057-1560 are never scored",
    # State the small per-scenario account counts.
    "6-11 attacked accounts per scenario",
    # State that counts are unstable.
    "counts unstable",
    # State that the study is descriptive only.
    "descriptive only; no pass/fail rule",
    # State that no test-set claim is made.
    "no test claim",
)

# Record the fields that the LOSO gate must reproduce exactly.
REQUIRED_LOSO_FIELDS = (
    # Require the scenario account denominator to match.
    "scored_ato_accounts",
    # Require the logistic caught count to match.
    "logistic_caught",
    # Require the Isolation Forest caught count to match.
    "isolation_forest_caught",
    # Require the union caught count to match.
    "union_caught",
)


# Refuse to overwrite an existing control raw output so the run stays one-shot.
def assert_control_output_absent(path):
    # Resolve the output path.
    target = Path(path)
    # Detect an existing output from an earlier run.
    if target.exists():
        # Stop before any loading, fitting, or writing.
        raise RuntimeError(
            f"ato hybrid control already ran; refusing to overwrite {target}"
        )
    # Return None when the output is absent.
    return None


# Index scenario rows by scenario name and refuse duplicates or malformed rows.
def _index_scenario_rows(rows, label):
    # Require a list/tuple of scenario dictionaries.
    if not isinstance(rows, (list, tuple)):
        # Report the malformed container.
        raise RuntimeError(f"{label} rows must be a list")
    # Prepare a scenario-to-row mapping.
    mapping = {}
    # Walk every supplied scenario row.
    for row in rows:
        # Require a dictionary row with a scenario key.
        if not isinstance(row, dict) or "scenario" not in row:
            # Report the malformed row.
            raise RuntimeError(f"{label} row is missing a scenario key")
        # Read the scenario name as text.
        scenario = str(row["scenario"])
        # Refuse duplicate scenario rows.
        if scenario in mapping:
            # Report the duplicate scenario.
            raise RuntimeError(f"{label} contains duplicate scenario: {scenario}")
        # Store the row by scenario name.
        mapping[scenario] = row
    # Return the scenario mapping.
    return mapping


# Compare recomputed LOSO counts with the committed A15 JSON and stop on any mismatch.
def verify_loso_counts_gate(computed_rows, recorded_payload):
    # Require the recorded payload to be a dictionary with study_b_loso rows.
    if not isinstance(recorded_payload, dict) or "study_b_loso" not in recorded_payload:
        # Report the malformed recorded payload.
        raise RuntimeError("recorded payload is missing study_b_loso rows")
    # Index computed rows by scenario.
    computed_map = _index_scenario_rows(computed_rows, "computed")
    # Index recorded rows by scenario.
    recorded_map = _index_scenario_rows(
        recorded_payload["study_b_loso"],
        "recorded",
    )
    # Collect mismatch descriptions without emitting row-level data.
    mismatches = []
    # Require identical scenario sets in both directions.
    for scenario in sorted(set(computed_map).difference(set(recorded_map))):
        # Record a missing recorded scenario.
        mismatches.append(
            {"scenario": scenario, "field": "scenario", "computed": "present", "recorded": "missing"}
        )
    # Walk recorded scenarios absent from the recomputation.
    for scenario in sorted(set(recorded_map).difference(set(computed_map))):
        # Record a missing computed scenario.
        mismatches.append(
            {"scenario": scenario, "field": "scenario", "computed": "missing", "recorded": "present"}
        )
    # Walk every shared scenario in deterministic order.
    for scenario in sorted(set(computed_map).intersection(set(recorded_map))):
        # Read the computed and recorded rows.
        computed_row = computed_map[scenario]
        # Read the recorded row.
        recorded_row = recorded_map[scenario]
        # Compare every required count field exactly.
        for field in REQUIRED_LOSO_FIELDS:
            # Read the computed integer count.
            computed_value = int(computed_row[field])
            # Read the recorded integer count.
            recorded_value = int(recorded_row[field])
            # Record any exact mismatch.
            if computed_value != recorded_value:
                # Store the scenario, field, and both counts.
                mismatches.append(
                    {
                        "scenario": scenario,
                        "field": field,
                        "computed": computed_value,
                        "recorded": recorded_value,
                    }
                )
    # Stop immediately on any count mismatch or scenario-set mismatch.
    if mismatches:
        # Report the first mismatches and total count.
        raise RuntimeError(
            f"LOSO reproduction gate failed with {len(mismatches)} mismatch(es): {mismatches}"
        )
    # Return the passing aggregate gate record.
    return {
        "passed": True,
        "exact_match": True,
        "scenarios_checked": int(len(computed_map)),
        "mismatches": [],
    }


# Validate one one-dimensional vector of the requested dtype.
def _vector(values, dtype, name):
    # Convert the input to the requested dtype.
    array = np.asarray(values, dtype=dtype)
    # Require a one-dimensional vector.
    if array.ndim != 1:
        # Report the shape problem.
        raise ValueError(f"{name} must be one-dimensional")
    # Refuse empty vectors because counts and thresholds need rows.
    if array.size == 0:
        # Report the empty input.
        raise ValueError(f"{name} must be non-empty")
    # Return the validated vector.
    return array


# Return the set of scenario accounts caught by at least one alert event.
def _caught_accounts(labels, accounts, scenario_mask, alerts):
    # Collect distinct scored attacked accounts for the held-out scenario.
    scenario_accounts = set(accounts[scenario_mask].tolist())
    # Collect accounts with at least one alert event across all scored rows.
    alerted_accounts = set(accounts[alerts].tolist())
    # Return the intersection count.
    return int(len(scenario_accounts.intersection(alerted_accounts)))


# Compute one held-out scenario's frozen, IF, and matched-volume logistic counts.
def matched_volume_control_row(
    labels,
    accounts,
    scenarios,
    logistic_scores,
    if_alerts,
    scenario,
    threshold=FROZEN_THRESHOLD,
):
    # Validate binary labels as int64.
    label_values = _vector(labels, np.int64, "labels")
    # Validate integer account ids.
    account_values = _vector(accounts, np.int64, "accounts")
    # Validate scenario strings.
    scenario_values = _vector(scenarios, str, "scenarios")
    # Validate finite logistic scores.
    score_values = _vector(logistic_scores, np.float64, "logistic_scores")
    # Validate boolean IF alerts.
    if_flags = _vector(if_alerts, bool, "if_alerts")
    # Require all arrays to align by row count.
    if not (
        len(label_values)
        == len(account_values)
        == len(scenario_values)
        == len(score_values)
        == len(if_flags)
    ):
        # Report the alignment mismatch.
        raise ValueError("control arrays are not aligned")
    # Require binary labels.
    if not np.isin(label_values, (0, 1)).all():
        # Report the invalid labels.
        raise ValueError("labels must be binary 0/1")
    # Require finite logistic scores.
    if not np.isfinite(score_values).all():
        # Report the non-finite scores.
        raise ValueError("logistic_scores contain non-finite values")
    # Validate the frozen logistic threshold.
    frozen_threshold = float(threshold)
    # Refuse a non-finite threshold.
    if not np.isfinite(frozen_threshold):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Select scored attacked rows for this held-out scenario.
    scenario_mask = (label_values == 1) & (scenario_values == str(scenario))
    # Count distinct scored attacked accounts for this scenario.
    scored_accounts = int(len(set(account_values[scenario_mask].tolist())))
    # Apply the frozen inclusive logistic threshold.
    logistic_alerts = score_values >= frozen_threshold
    # Count pooled frozen logistic alert volume across all scored rows.
    logistic_volume = int(logistic_alerts.sum())
    # Count pooled IF alert volume across all scored rows.
    if_volume = int(if_flags.sum())
    # Stop when IF volume is below the frozen logistic volume because the threshold cannot be lowered.
    if if_volume < logistic_volume:
        # Report both volumes.
        raise RuntimeError(
            f"cannot lower logistic threshold to IF volume: if={if_volume} logistic={logistic_volume}"
        )
    # Use the frozen threshold unchanged when volumes already match.
    if if_volume == logistic_volume:
        # Keep the frozen threshold and alert flags.
        control_threshold = frozen_threshold
        # Reuse the frozen logistic alerts.
        control_alerts = logistic_alerts
    # Otherwise choose the exact pooled threshold matching the IF volume.
    else:
        # Pick the threshold whose inclusive alert count equals the IF volume.
        control_threshold = match_pooled_volume_threshold(score_values, if_volume)
        # Require the control threshold to be lowered relative to the frozen threshold.
        if control_threshold > frozen_threshold + 1e-12:
            # Report the non-lowered threshold.
            raise RuntimeError(
                f"matched-volume control threshold was not lowered: {control_threshold} > {frozen_threshold}"
            )
        # Apply the matched-volume inclusive threshold.
        control_alerts = score_values >= control_threshold
    # Require the control alert count to equal the IF volume exactly.
    control_volume = int(control_alerts.sum())
    # Stop on any volume mismatch.
    if control_volume != if_volume:
        # Report both volumes.
        raise RuntimeError(
            f"matched-volume control mismatch: if={if_volume} control={control_volume}"
        )
    # Return the aggregate-safe per-scenario control row.
    return {
        "scenario": str(scenario),
        "scored_ato_accounts": scored_accounts,
        "logistic_caught": _caught_accounts(
            label_values,
            account_values,
            scenario_mask,
            logistic_alerts,
        ),
        "isolation_forest_caught": _caught_accounts(
            label_values,
            account_values,
            scenario_mask,
            if_flags,
        ),
        "control_caught": _caught_accounts(
            label_values,
            account_values,
            scenario_mask,
            control_alerts,
        ),
        "volume_used": int(if_volume),
        "logistic_alert_volume": int(logistic_volume),
        "if_alert_volume": int(if_volume),
        "control_threshold": float(control_threshold),
    }


# Sum the required per-scenario control fields over all held-out scenarios.
def summarize_control_totals(rows):
    # Require a non-empty list of scenario rows.
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        # Report the missing rows.
        raise ValueError("control rows must be a non-empty list")
    # Sum each required field exactly.
    totals = {
        "scenarios": int(len(rows)),
        "scored_ato_accounts": int(sum(int(row["scored_ato_accounts"]) for row in rows)),
        "logistic_caught": int(sum(int(row["logistic_caught"]) for row in rows)),
        "isolation_forest_caught": int(
            sum(int(row["isolation_forest_caught"]) for row in rows)
        ),
        "control_caught": int(sum(int(row["control_caught"]) for row in rows)),
        "volume_used": int(sum(int(row["volume_used"]) for row in rows)),
    }
    # Return the aggregate totals block.
    return totals


# Generate markdown only from committed aggregate control JSON payload values.
def render_control_markdown(payload):
    # Read the method settings once.
    method = payload["method"]
    # Read the gate record once.
    gate = payload["gate_loso_reproduction"]
    # Read the totals block once.
    totals = payload["totals"]
    # Initialize markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# A15b Matched-Volume Control for Study B")
    # Add a blank line.
    lines.append("")
    # Write the purpose line.
    lines.append(
        "**Purpose.** Record the A15b matched-volume logistic control for each held-out "
        "scenario's Study B leave-one-scenario-out run."
    )
    # Write the method line.
    lines.append(
        f"**Method.** `{method['folds']}` time-ordered folds; logistic threshold "
        f"`{method['logistic_threshold']}`; IF alert rule `{method['if_alert_rule']}`; "
        f"control rule `{method['control_rule']}`; scenario use `{method['scenario_usage']}`."
    )
    # Write the counts line.
    lines.append(
        f"**Counts.** Scored rows `{method['oof_rows']:,}`; positives "
        f"`{method['positives']:,}`; scored ATO accounts `{method['ato_accounts']}`; "
        f"`descriptive_only={payload['descriptive_only']}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the gate heading.
    lines.append("## Gate: LOSO count reproduction")
    # Add a blank line.
    lines.append("")
    # Write the gate table heading.
    lines.append("| Passed | Exact match | Scenarios checked | Source | Mismatches |")
    # Write the gate alignment row.
    lines.append("|---|---|---:|---|---|")
    # Write the gate values from payload.
    lines.append(
        f"| `{gate['passed']}` | `{gate['exact_match']}` | "
        f"{gate['scenarios_checked']} | `{gate['source']}` | "
        f"{len(gate['mismatches'])} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the control heading.
    lines.append("## Control: matched-volume logistic thresholds")
    # Add a blank line.
    lines.append("")
    # Write the control table heading.
    lines.append(
        "| Held-out scenario | Scored ATO accounts | Logistic frozen caught "
        "| IF caught | Matched-volume logistic caught | Volume used | Control threshold |"
    )
    # Write the control table alignment row.
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    # Write one row per held-out scenario from payload.
    for row in payload["control_rows"]:
        # Append the scenario row values.
        lines.append(
            f"| `{row['scenario']}` | {row['scored_ato_accounts']} | "
            f"{row['logistic_caught']} | {row['isolation_forest_caught']} | "
            f"{row['control_caught']} | {row['volume_used']:,} | "
            f"{row['control_threshold']:.12g} |"
        )
    # Write the totals row.
    lines.append(
        f"| **Totals** | **{totals['scored_ato_accounts']}** | "
        f"**{totals['logistic_caught']}** | **{totals['isolation_forest_caught']}** | "
        f"**{totals['control_caught']}** | **{totals['volume_used']:,}** | |"
    )
    # Add a blank line.
    lines.append("")
    # Write the totals heading.
    lines.append("### Totals")
    # Add a blank line.
    lines.append("")
    # Write the totals sentence from payload.
    lines.append(
        f"Scenarios `{totals['scenarios']}`; scored attacked accounts "
        f"`{totals['scored_ato_accounts']}`; logistic caught "
        f"`{totals['logistic_caught']}`; IF caught `{totals['isolation_forest_caught']}`; "
        f"matched-volume logistic caught `{totals['control_caught']}`; total volume used "
        f"`{totals['volume_used']:,}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the hashes heading.
    lines.append("## Frozen artifact hashes")
    # Add a blank line.
    lines.append("")
    # Write the hash table heading.
    lines.append("| Artifact | Path | SHA-256 before | SHA-256 after | Expected | Unchanged |")
    # Write the hash alignment row.
    lines.append("|---|---|---|---|---|---|")
    # Define display labels and payload keys in fixed order.
    hash_rows = (
        ("Model A XGBoost", "model_a_xgboost"),
        ("Model B logistic", "model_b_logistic"),
        ("Model B Isolation Forest", "model_b_isolation_forest"),
    )
    # Write one hash row per frozen artifact.
    for label, key in hash_rows:
        # Read the hash block.
        block = payload["hashes"][key]
        # Append the hash row.
        lines.append(
            f"| {label} | `{block['path']}` | `{block['before']}` | `{block['after']}` | "
            f"`{block['expected']}` | `{block['unchanged']}` |"
        )
    # Add a blank line.
    lines.append("")
    # Write the runtime line from payload.
    lines.append(f"**Runtime seconds.** `{payload['runtime_seconds']:.3f}`")
    # Add a blank line.
    lines.append("")
    # Write the limits heading.
    lines.append("## Limits")
    # Add a blank line.
    lines.append("")
    # Write every required limit bullet from payload.
    for limit in payload["limits"]:
        # Append one bullet per limit.
        lines.append(f"- {limit}")
    # Return markdown with a trailing newline.
    return "\n".join(lines) + "\n"
