# Purpose: Hold the pure A16 volume-capped Isolation Forest watchdog helpers for grid thresholds, selection, controls, gates, guards, and markdown.
# Inputs: In-memory arrays, recorded aggregate A15 JSON dictionaries, and aggregate payloads only; no model fitting or file writes occur here.
# Outputs: Validated grid thresholds, selected level, LOSO count rows, q99 gate records, totals, and markdown generated from payload values.
# How to run: Imported by tests/test_ato_watchdog.py and src/audits/step_run_watchdog.py.
# Used by: the A16 ato-watchdog one-shot run; all results are descriptive only.

# Resolve output paths for the one-shot guard without writing files here.
from pathlib import Path

# Use numpy for aligned arrays, thresholds, and exact counts.
import numpy as np

# Import the frozen threshold, IF reference fraction, and LOSO count helper.
from src.audits.ato_hybrid import (
    # Use the frozen Model B logistic threshold.
    FROZEN_THRESHOLD,
    # Use the frozen top-one-percent reference fraction for q99.
    IF_TOP_FRACTION,
    # Compute exact per-scenario logistic/IF/union counts.
    loso_scenario_counts,
    # Reuse the frozen quantile cut-score helper for every grid level.
    top_fraction_threshold,
)

# Import the shared matched-volume control, LOSO gate, and totals helpers.
from src.audits.ato_hybrid_control import (
    # Compute matched-volume logistic counts against a target alert mask.
    matched_volume_control_row,
    # Sum the shared score, account, control, and volume fields.
    summarize_control_totals,
    # Require exact reproduction of recorded A15 LOSO scenario counts.
    verify_loso_counts_gate,
)

# Freeze the preregistered grid as (level label, top-score fraction) pairs.
WATCHDOG_GRID = (
    # Use A15's reference q99 level with its frozen top-1% fraction.
    ("q99", IF_TOP_FRACTION),
    # Cap the reference level at the top 0.5% training-fold scores.
    ("q99.5", 0.005),
    # Cap the reference level at the top 0.2% training-fold scores.
    ("q99.8", 0.002),
    # Cap the reference level at the top 0.1% training-fold scores.
    ("q99.9", 0.001),
)

# Freeze the reference level label required to reproduce A15 exactly.
WATCHDOG_REFERENCE_LEVEL = "q99"

# Freeze the target pooled IF actual alert rate at 0.30% of scored events.
WATCHDOG_TARGET_IF_RATE = 0.003

# Freeze the A15 q99 IF caught account count required by gate 2.
EXPECTED_Q99_IF_ACCOUNTS = 27

# Freeze the A15 q99 IF alert volume required by gate 2.
EXPECTED_Q99_IF_VOLUME = 1524

# Freeze the A15 q99 union caught account count required by gate 2.
EXPECTED_Q99_UNION_ACCOUNTS = 39

# Freeze the A15 q99 union alert volume required by gate 2.
EXPECTED_Q99_UNION_VOLUME = 1712

# Record all required A16 interpretation limits verbatim.
WATCHDOG_LIMITS = (
    # State that the dataset is simulated.
    "simulated data",
    # Restrict claims to the dev OOF window and forbid test steps.
    "dev OOF only; Model B test steps 1057-1560 are never scored",
    # State the small per-scenario account counts.
    "6-11 attacked accounts per scenario",
    # State that counts are unstable.
    "counts unstable",
    # State that the study is descriptive only.
    "descriptive only; no pass/fail rule",
    # State that the grid was fixed before the run.
    "grid fixed in advance",
    # State that no test-set claim is made.
    "no test claim",
)


# Refuse to overwrite an existing watchdog raw output so the run stays one-shot.
def assert_watchdog_output_absent(path):
    # Resolve the output path.
    target = Path(path)
    # Detect an existing output from an earlier run.
    if target.exists():
        # Stop before any loading, fitting, or writing.
        raise RuntimeError(
            f"ato watchdog already ran; refusing to overwrite {target}"
        )
    # Return None when the output is absent.
    return None


# Compute every preregistered grid threshold from each fold's training-fold scores.
def compute_grid_thresholds(train_scores_by_fold, grid=WATCHDOG_GRID):
    # Require a non-empty mapping of fold ids to training-fold score vectors.
    if not isinstance(train_scores_by_fold, dict) or len(train_scores_by_fold) == 0:
        # Report the malformed fold score mapping.
        raise ValueError("train_scores_by_fold must be a non-empty mapping")
    # Materialise the fixed grid pairs in order.
    entries = list(grid)
    # Refuse an empty grid because selection needs at least one level.
    if len(entries) == 0:
        # Report the empty grid.
        raise ValueError("grid must contain at least one level")
    # Prepare the level-to-fold threshold mapping.
    thresholds = {}
    # Walk each preregistered level in deterministic order.
    for level, fraction in entries:
        # Normalise and validate the level label.
        label = str(level)
        # Refuse duplicate level labels that would hide a grid entry.
        if label in thresholds:
            # Report the duplicate level.
            raise ValueError(f"duplicate grid level: {label}")
        # Prepare this level's per-fold thresholds.
        fold_map = {}
        # Walk every training fold in sorted integer order.
        for fold_id, scores in sorted(
            train_scores_by_fold.items(),
            key=lambda item: int(item[0]),
        ):
            # Convert the fold id to an exact integer key.
            integer_fold = int(fold_id)
            # Refuse duplicate fold ids after integer conversion.
            if integer_fold in fold_map:
                # Report the duplicate fold.
                raise ValueError(f"duplicate fold id: {integer_fold}")
            # Reuse the frozen quantile helper for this level and fold.
            fold_map[integer_fold] = float(
                top_fraction_threshold(scores, fraction=float(fraction))
            )
        # Store the complete per-fold threshold map for this level.
        thresholds[label] = fold_map
    # Return all grid thresholds keyed by level then fold id.
    return thresholds


# Choose the grid level whose pooled IF actual alert rate is closest to 0.30%.
def select_if_alert_level(records, target_rate=WATCHDOG_TARGET_IF_RATE):
    # Require a non-empty sequence of level summaries.
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        # Report the missing level records.
        raise ValueError("records must be a non-empty list")
    # Validate the frozen target rate.
    target = float(target_rate)
    # Refuse a non-finite or negative target rate.
    if not np.isfinite(target) or target < 0.0:
        # Report the invalid target.
        raise ValueError("target_rate must be finite and non-negative")
    # Track the best level label, distance, and seen labels.
    best_level = None
    # Start with an infinite distance so the first record always initialises selection.
    best_diff = float("inf")
    # Track labels to refuse accidental duplicates.
    seen = set()
    # Walk every record in preregistered grid order.
    for record in records:
        # Require a dictionary carrying the level and pooled alert rate.
        if not isinstance(record, dict) or "level" not in record:
            # Report the malformed record.
            raise ValueError("each record must contain a level")
        # Read the level label.
        level = str(record["level"])
        # Refuse duplicate levels.
        if level in seen:
            # Report the duplicate level.
            raise ValueError(f"duplicate level record: {level}")
        # Mark this level as seen.
        seen.add(level)
        # Require a finite pooled alert rate for selection.
        if "pooled_if_alert_rate" not in record:
            # Report the missing rate.
            raise ValueError(f"level {level} is missing pooled_if_alert_rate")
        # Read the pooled IF actual alert rate.
        rate = float(record["pooled_if_alert_rate"])
        # Refuse invalid rates.
        if not np.isfinite(rate) or rate < 0.0:
            # Report the invalid rate.
            raise ValueError(f"level {level} has invalid pooled_if_alert_rate")
        # Compute the absolute distance from the 0.30% target.
        diff = abs(rate - target)
        # Update only on a strictly closer level so ties keep grid order.
        if best_level is None or diff < best_diff - 1e-15:
            # Store this level as the current best.
            best_level = level
            # Store its distance.
            best_diff = diff
    # Return the chosen level label.
    return best_level


# Apply per-fold IF cut scores inclusively to scored OOF rows.
def apply_fold_thresholds(if_scores, fold_ids, fold_thresholds):
    # Validate finite IF scores as one-dimensional float64.
    scores = np.asarray(if_scores, dtype=np.float64)
    # Require one dimension and non-empty rows.
    if scores.ndim != 1 or scores.size == 0:
        # Report the malformed score vector.
        raise ValueError("if_scores must be a non-empty one-dimensional vector")
    # Require finite scores before thresholding.
    if not np.isfinite(scores).all():
        # Report the non-finite scores.
        raise ValueError("if_scores contain non-finite values")
    # Validate fold ids as one-dimensional int64.
    folds = np.asarray(fold_ids, dtype=np.int64)
    # Require one dimension and alignment with scores.
    if folds.ndim != 1 or len(folds) != len(scores):
        # Report the malformed fold vector.
        raise ValueError("fold_ids must align with if_scores")
    # Require positive fold ids on every scored row.
    if np.any(folds <= 0):
        # Report the invalid fold ids.
        raise ValueError("fold_ids must be positive integers")
    # Require a per-fold threshold mapping.
    if not isinstance(fold_thresholds, dict) or len(fold_thresholds) == 0:
        # Report the missing threshold mapping.
        raise ValueError("fold_thresholds must be a non-empty mapping")
    # Allocate boolean alert flags.
    alerts = np.zeros(len(scores), dtype=bool)
    # Walk every fold present in the data in sorted order.
    for fold_id in sorted(set(folds.tolist())):
        # Require the fold id to have a threshold.
        if int(fold_id) not in fold_thresholds:
            # Report the missing fold threshold.
            raise ValueError(f"missing IF threshold for fold {fold_id}")
        # Read and validate the finite threshold.
        threshold = float(fold_thresholds[int(fold_id)])
        # Refuse non-finite thresholds.
        if not np.isfinite(threshold):
            # Report the invalid threshold.
            raise ValueError(f"non-finite IF threshold for fold {fold_id}")
        # Select this fold's scored rows.
        fold_mask = folds == int(fold_id)
        # Apply the inclusive threshold convention within this fold only.
        alerts[fold_mask] = scores[fold_mask] >= threshold
    # Return the aligned alert flags.
    return alerts


# Compute LOSO scenario rows with IF, union, and union-volume matched logistic counts.
def loso_rows_for_level(
    labels,
    accounts,
    scenarios,
    logistic_scores,
    if_scores,
    fold_ids,
    fold_thresholds,
    scenarios_to_evaluate,
    threshold=FROZEN_THRESHOLD,
):
    # Validate binary labels as int64.
    label_values = np.asarray(labels, dtype=np.int64)
    # Validate account ids as int64.
    account_values = np.asarray(accounts, dtype=np.int64)
    # Validate scenario strings as one-dimensional text.
    scenario_values = np.asarray(scenarios, dtype=str)
    # Validate finite logistic scores.
    logistic_values = np.asarray(logistic_scores, dtype=np.float64)
    # Validate finite IF scores.
    if_values = np.asarray(if_scores, dtype=np.float64)
    # Validate positive fold ids.
    fold_values = np.asarray(fold_ids, dtype=np.int64)
    # Require every aligned vector to be one-dimensional.
    if not (
        label_values.ndim
        == account_values.ndim
        == scenario_values.ndim
        == logistic_values.ndim
        == if_values.ndim
        == fold_values.ndim
        == 1
    ):
        # Report the malformed vector shape.
        raise ValueError("loso_rows_for_level arrays must be one-dimensional")
    # Require non-empty aligned vectors.
    if label_values.size == 0 or not (
        len(label_values)
        == len(account_values)
        == len(scenario_values)
        == len(logistic_values)
        == len(if_values)
        == len(fold_values)
    ):
        # Report the alignment problem.
        raise ValueError("loso_rows_for_level arrays must be non-empty and aligned")
    # Require binary labels.
    if not np.isin(label_values, (0, 1)).all():
        # Report invalid labels.
        raise ValueError("labels must be binary 0/1")
    # Require finite logistic scores.
    if not np.isfinite(logistic_values).all():
        # Report non-finite logistic scores.
        raise ValueError("logistic_scores contain non-finite values")
    # Validate the frozen logistic threshold.
    frozen_threshold = float(threshold)
    # Refuse a non-finite threshold.
    if not np.isfinite(frozen_threshold):
        # Report the invalid threshold.
        raise ValueError("threshold must be finite")
    # Apply the frozen logistic threshold inclusively.
    logistic_alerts = logistic_values >= frozen_threshold
    # Build per-fold IF alert flags from the level's training cut scores.
    if_alerts = apply_fold_thresholds(if_values, fold_values, fold_thresholds)
    # Build the union alert flag.
    union_alerts = np.logical_or(logistic_alerts, if_alerts)
    # Count pooled union alert volume across all scored rows.
    union_volume = int(union_alerts.sum())
    # Require a non-empty scenario list.
    if not isinstance(scenarios_to_evaluate, (list, tuple)) or len(scenarios_to_evaluate) == 0:
        # Report the missing scenario list.
        raise ValueError("scenarios_to_evaluate must be a non-empty list")
    # Sort scenario names for deterministic output.
    ordered_scenarios = sorted(str(name) for name in scenarios_to_evaluate)
    # Refuse duplicate scenario names.
    if len(set(ordered_scenarios)) != len(ordered_scenarios):
        # Report the duplicate scenario.
        raise ValueError("scenarios_to_evaluate contains duplicates")
    # Prepare the aggregate scenario rows.
    rows = []
    # Walk every held-out scenario in deterministic order.
    for scenario in ordered_scenarios:
        # Reuse the frozen LOSO scenario count helper for logistic, IF, and union counts.
        counts = loso_scenario_counts(
            label_values,
            account_values,
            scenario_values,
            logistic_alerts,
            if_alerts,
            scenario,
        )
        # Reuse the frozen matched-volume helper with union alerts as the target mask.
        control = matched_volume_control_row(
            label_values,
            account_values,
            scenario_values,
            logistic_values,
            union_alerts,
            scenario,
            threshold=frozen_threshold,
        )
        # Require the pooled control volume to equal the pooled union volume exactly.
        if int(control["volume_used"]) != union_volume:
            # Report the control volume mismatch.
            raise RuntimeError(
                f"matched-volume control did not match union volume: "
                f"union={union_volume} control={control['volume_used']}"
            )
        # Require the target-mask caught count to equal the union count.
        if int(control["isolation_forest_caught"]) != int(counts["union_caught"]):
            # Report the union count mismatch.
            raise RuntimeError(
                f"union caught count mismatch for {scenario}: "
                f"counts={counts['union_caught']} control={control['isolation_forest_caught']}"
            )
        # Append the aggregate-safe scenario row.
        rows.append(
            {
                "scenario": str(counts["scenario"]),
                "scored_ato_accounts": int(counts["scored_ato_accounts"]),
                "logistic_caught": int(counts["logistic_caught"]),
                "isolation_forest_caught": int(counts["isolation_forest_caught"]),
                "control_caught": int(control["control_caught"]),
                "union_caught": int(counts["union_caught"]),
                "volume_used": int(union_volume),
            }
        )
    # Return the scenario rows.
    return rows


# Sum the required per-scenario LOSO fields over all held-out scenarios.
def summarize_watchdog_loso_totals(rows):
    # Reuse the shared totals helper for the common fields.
    totals = summarize_control_totals(rows)
    # Add the union caught total required by A16.
    totals["union_caught"] = int(
        sum(int(row["union_caught"]) for row in rows)
    )
    # Return the aggregate totals block.
    return totals


# Build one aggregate output record for a preregistered grid level.
def build_level_record(
    level,
    threshold_fraction,
    fold_thresholds_by_fold,
    study_a,
    loso_rows,
):
    # Validate the Study A rule block structure.
    if not isinstance(study_a, dict) or "rules" not in study_a:
        # Report the malformed Study A block.
        raise ValueError("study_a must contain rules")
    # Read the rule blocks once.
    rules = study_a["rules"]
    # Read the logistic, IF, union, and R2 control blocks.
    logistic = rules["logistic"]
    # Read the IF block.
    isolation_forest = rules["isolation_forest"]
    # Read the union block.
    union = rules["union"]
    # Read the matched-volume control block.
    control = rules["control_r2"]
    # Require per-fold thresholds as a mapping.
    if not isinstance(fold_thresholds_by_fold, dict) or len(fold_thresholds_by_fold) == 0:
        # Report the missing threshold mapping.
        raise ValueError("fold_thresholds_by_fold must be a non-empty mapping")
    # Build the per-fold threshold list in sorted fold order.
    fold_thresholds = [
        {"fold_id": int(fold_id), "threshold": float(threshold)}
        for fold_id, threshold in sorted(
            fold_thresholds_by_fold.items(),
            key=lambda item: int(item[0]),
        )
    ]
    # Copy LOSO rows as plain dictionaries.
    copied_rows = [dict(row) for row in loso_rows]
    # Return the flat aggregate record for markdown and JSON.
    return {
        "level": str(level),
        "threshold_fraction": float(threshold_fraction),
        "fold_training_thresholds": fold_thresholds,
        "pooled_if_alert_rate": float(isolation_forest["alert_rate"]),
        "pooled_if_alert_volume": int(isolation_forest["alert_volume"]),
        "logistic_accounts_caught": int(logistic["accounts_caught"]),
        "if_accounts_caught": int(isolation_forest["accounts_caught"]),
        "if_only_extra_accounts": int(study_a["if_only_extra_accounts"]),
        "union_accounts_caught": int(union["accounts_caught"]),
        "union_event_precision": (
            None if union["event_precision"] is None else float(union["event_precision"])
        ),
        "union_alert_volume": int(union["alert_volume"]),
        "union_alert_rate": float(union["alert_rate"]),
        "matched_volume_control_accounts_caught": int(control["accounts_caught"]),
        "matched_volume_control_threshold": float(control["threshold"]),
        "matched_volume_control_alert_volume": int(control["alert_volume"]),
        "loso_rows": copied_rows,
        "loso_totals": summarize_watchdog_loso_totals(copied_rows),
    }


# Compare the q99 reference level and LOSO scenario row with recorded A15 counts exactly.
def verify_q99_reference_gate(
    q99_level_record,
    recorded_payload,
    expected_if_accounts=EXPECTED_Q99_IF_ACCOUNTS,
    expected_if_volume=EXPECTED_Q99_IF_VOLUME,
    expected_union_accounts=EXPECTED_Q99_UNION_ACCOUNTS,
    expected_union_volume=EXPECTED_Q99_UNION_VOLUME,
):
    # Require a dictionary q99 record.
    if not isinstance(q99_level_record, dict):
        # Report the malformed q99 record.
        raise RuntimeError("q99 level record must be a dictionary")
    # Require a dictionary recorded payload with Study A rules.
    if not isinstance(recorded_payload, dict) or "study_a" not in recorded_payload:
        # Report the malformed A15 reference.
        raise RuntimeError("recorded A15 payload is missing study_a")
    # Read the recorded Study A rules safely.
    study_a = recorded_payload.get("study_a", {})
    # Read the recorded rule mapping safely.
    rules = study_a.get("rules", {}) if isinstance(study_a, dict) else {}
    # Read the recorded IF rule safely.
    recorded_if = rules.get("isolation_forest", {}) if isinstance(rules, dict) else {}
    # Read the recorded union rule safely.
    recorded_union = rules.get("union", {}) if isinstance(rules, dict) else {}
    # Define the four exact Study A reference comparisons.
    comparisons = (
        (
            "if_accounts_caught",
            q99_level_record.get("if_accounts_caught"),
            expected_if_accounts,
            recorded_if.get("accounts_caught"),
        ),
        (
            "if_alert_volume",
            q99_level_record.get("pooled_if_alert_volume"),
            expected_if_volume,
            recorded_if.get("alert_volume"),
        ),
        (
            "union_accounts_caught",
            q99_level_record.get("union_accounts_caught"),
            expected_union_accounts,
            recorded_union.get("accounts_caught"),
        ),
        (
            "union_alert_volume",
            q99_level_record.get("union_alert_volume"),
            expected_union_volume,
            recorded_union.get("alert_volume"),
        ),
    )
    # Collect any exact value mismatches.
    mismatches = []
    # Walk each reference comparison.
    for field, actual_value, expected_value, recorded_value in comparisons:
        # Require both actual and recorded values to be present and exact.
        if (
            actual_value is None
            or recorded_value is None
            or int(actual_value) != int(expected_value)
            or int(recorded_value) != int(expected_value)
        ):
            # Record the mismatch without emitting row-level data.
            mismatches.append(
                {
                    "field": field,
                    "actual": None if actual_value is None else int(actual_value),
                    "recorded": None if recorded_value is None else int(recorded_value),
                    "expected": int(expected_value),
                }
            )
    # Stop immediately on any Study A reference mismatch.
    if mismatches:
        # Report every mismatch.
        raise RuntimeError(
            f"q99 reference gate failed on Study A counts: {mismatches}"
        )
    # Require the seven recorded LOSO scenario rows to reproduce exactly.
    loso_gate = verify_loso_counts_gate(
        q99_level_record.get("loso_rows", []),
        recorded_payload,
    )
    # Return the aggregate gate record.
    return {
        "passed": True,
        "exact_match": True,
        "if_accounts_caught": int(expected_if_accounts),
        "expected_if_accounts_caught": int(expected_if_accounts),
        "if_alert_volume": int(expected_if_volume),
        "expected_if_alert_volume": int(expected_if_volume),
        "union_accounts_caught": int(expected_union_accounts),
        "expected_union_accounts_caught": int(expected_union_accounts),
        "union_alert_volume": int(expected_union_volume),
        "expected_union_alert_volume": int(expected_union_volume),
        "loso_scenarios_checked": int(loso_gate["scenarios_checked"]),
        "loso_exact_match": bool(loso_gate["exact_match"]),
        "mismatches": [],
    }


# Generate markdown only from committed aggregate watchdog JSON payload values.
def render_watchdog_markdown(payload):
    # Read method settings once.
    method = payload["method"]
    # Read gate 1 record once.
    gate1 = payload["gate_1_logistic_oof"]
    # Read gate 2 record once.
    gate2 = payload["gate_2_q99_reference"]
    # Read the selection block once.
    selection = payload["selection"]
    # Read the chosen level label.
    chosen_level = str(payload["chosen_level"])
    # Read all grid level records once.
    grid_levels = list(payload["grid_levels"])
    # Find the chosen level record without duplicating it in JSON.
    chosen_record = None
    # Walk grid records in order.
    for record in grid_levels:
        # Match the chosen label.
        if str(record["level"]) == chosen_level:
            # Keep the matching record.
            chosen_record = record
            # Stop after the unique chosen record.
            break
    # Refuse a payload whose chosen level is absent from the grid.
    if chosen_record is None:
        # Report the missing chosen record.
        raise RuntimeError(f"chosen level is missing from grid_levels: {chosen_level}")
    # Initialize markdown lines in order.
    lines = []
    # Write the document title.
    lines.append("# A16 Volume-Capped Isolation Forest Watchdog Study")
    # Add a blank line.
    lines.append("")
    # Write the purpose line.
    lines.append(
        "**Purpose.** Record the preregistered q99/q99.5/q99.8/q99.9 training-fold IF "
        "alert grid, the 0.30% pooled IF rate selection, and descriptive Study A/LOSO counts."
    )
    # Write the method line.
    lines.append(
        f"**Method.** `{method['folds']}` time-ordered folds; logistic threshold "
        f"`{method['logistic_threshold']}`; IF params `{method['if_params']}` on "
        f"`{method['if_features']}` features; grid `{method['if_alert_grid']}`; "
        f"target IF rate `{method['target_if_alert_rate']}`; selection `{method['selection_rule']}`; "
        f"matched-volume control `{method['matched_volume_control_rule']}`; "
        f"scenario use `{method['scenario_usage']}`."
    )
    # Write the counts line.
    lines.append(
        f"**Counts.** Scored rows `{method['oof_rows']:,}`; positives "
        f"`{method['positives']:,}`; scored ATO accounts `{method['ato_accounts']}`; "
        f"`descriptive_only={payload['descriptive_only']}`."
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 1 heading.
    lines.append("## Gate 1: logistic OOF reproduction")
    # Add a blank line.
    lines.append("")
    # Write the gate 1 table heading.
    lines.append(
        "| Recorded PR-AUC | Recomputed PR-AUC | Abs diff | Tolerance | Passed "
        "| Rows | Positives | Steps | Threshold | TP | FP |"
    )
    # Write the gate 1 alignment row.
    lines.append("|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    # Write the gate 1 values from payload.
    lines.append(
        f"| {gate1['recorded_pr_auc']:.12g} | {gate1['recomputed_pr_auc']:.12g} | "
        f"{gate1['abs_diff']:.3g} | {gate1['tolerance']:.3g} | `{gate1['passed']}` | "
        f"{gate1['rows']:,} | {gate1['positives']:,} | "
        f"{gate1['steps'][0]}-{gate1['steps'][1]} | {gate1['threshold']:.12g} | "
        f"{gate1['threshold_tp']} | {gate1['threshold_fp']} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the gate 2 heading.
    lines.append("## Gate 2: q99 reference reproduction")
    # Add a blank line.
    lines.append("")
    # Write the gate 2 table heading.
    lines.append(
        "| Passed | Exact match | IF accounts | Expected IF accounts | IF alerts "
        "| Expected IF alerts | Union accounts | Expected union accounts | Union alerts "
        "| Expected union alerts | LOSO scenarios | LOSO exact | Mismatches |"
    )
    # Write the gate 2 alignment row.
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"
    )
    # Write the gate 2 values from payload.
    lines.append(
        f"| `{gate2['passed']}` | `{gate2['exact_match']}` | "
        f"{gate2['if_accounts_caught']} | {gate2['expected_if_accounts_caught']} | "
        f"{gate2['if_alert_volume']:,} | {gate2['expected_if_alert_volume']:,} | "
        f"{gate2['union_accounts_caught']} | {gate2['expected_union_accounts_caught']} | "
        f"{gate2['union_alert_volume']:,} | {gate2['expected_union_alert_volume']:,} | "
        f"{gate2['loso_scenarios_checked']} | `{gate2['loso_exact_match']}` | "
        f"{len(gate2['mismatches'])} |"
    )
    # Add a blank line.
    lines.append("")
    # Write the chosen level heading.
    lines.append("## Chosen level")
    # Add a blank line.
    lines.append("")
    # Write the chosen level summary sentence.
    lines.append(
        f"Chosen level: `{chosen_level}` selected by pooled IF actual alert rate "
        f"`{selection['pooled_if_alert_rate']:.6f}` (`{selection['pooled_if_alert_volume']:,}` alerts) "
        f"closest to target `{selection['target_if_alert_rate']:.6f}` "
        f"(abs diff `{selection['abs_diff']:.6f}`), volume only."
    )
    # Add a blank line.
    lines.append("")
    # Write the chosen fold cut-score heading.
    lines.append("### Chosen level training-fold cut scores")
    # Add a blank line.
    lines.append("")
    # Write the chosen fold threshold table heading.
    lines.append("| Fold | Training-fold cut score |")
    # Write the threshold alignment row.
    lines.append("|---:|---:|")
    # Write one row per fold from the chosen record.
    for fold in chosen_record["fold_training_thresholds"]:
        # Append the fold cut score from payload.
        lines.append(
            f"| {fold['fold_id']} | {fold['threshold']:.12g} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the grid results heading.
    lines.append("## Grid level results")
    # Add a blank line.
    lines.append("")
    # Write the grid table heading.
    lines.append(
        "| Level | Fraction | Pooled IF alert rate | Pooled IF alerts | Logistic caught (of 61) "
        "| IF caught | IF-only extras | Union caught | Union event precision | Union alerts "
        "| Matched-volume logistic caught | Control threshold | LOSO totaling IF/control/union |"
    )
    # Write the grid table alignment row.
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    # Write one row per preregistered grid level.
    for record in grid_levels:
        # Read the LOSO totals for a compact per-level summary.
        loso_totals = record["loso_totals"]
        # Format the optional event precision.
        precision = (
            "n/a"
            if record["union_event_precision"] is None
            else f"{float(record['union_event_precision']):.6f}"
        )
        # Append the grid level row from payload values.
        lines.append(
            f"| `{record['level']}` | {record['threshold_fraction']:.3g} | "
            f"{record['pooled_if_alert_rate']:.6f} | {record['pooled_if_alert_volume']:,} | "
            f"{record['logistic_accounts_caught']} | {record['if_accounts_caught']} | "
            f"{record['if_only_extra_accounts']} | {record['union_accounts_caught']} | "
            f"{precision} | {record['union_alert_volume']:,} | "
            f"{record['matched_volume_control_accounts_caught']} | "
            f"{record['matched_volume_control_threshold']:.12g} | "
            f"{loso_totals['isolation_forest_caught']}/{loso_totals['control_caught']}/"
            f"{loso_totals['union_caught']} |"
        )
    # Add a blank line.
    lines.append("")
    # Write the LOSO heading.
    lines.append("## LOSO counts")
    # Add a blank line.
    lines.append("")
    # Write a small note about matched-volume control volume.
    lines.append(
        "Each grid level reports the seven held-out scenarios; matched-volume logistic "
        "is lowered to that grid level's pooled union alert volume. The chosen level is "
        f"`{chosen_level}`."
    )
    # Add a blank line.
    lines.append("")
    # Write one LOSO table per grid level.
    for record in grid_levels:
        # Write the level subheading.
        lines.append(f"### LOSO: `{record['level']}`")
        # Add a blank line.
        lines.append("")
        # Write the LOSO table heading.
        lines.append(
            "| Held-out scenario | Scored ATO accounts | IF caught "
            "| Matched-volume logistic caught | Union caught |"
        )
        # Write the LOSO alignment row.
        lines.append("|---|---:|---:|---:|---:|")
        # Write one row per held-out scenario from payload.
        for row in record["loso_rows"]:
            # Highlight the ato_low_and_slow scenario explicitly.
            scenario_label = (
                "**ato_low_and_slow**"
                if str(row["scenario"]) == "ato_low_and_slow"
                else f"`{row['scenario']}`"
            )
            # Append the scenario counts.
            lines.append(
                f"| {scenario_label} | {row['scored_ato_accounts']} | "
                f"{row['isolation_forest_caught']} | {row['control_caught']} | "
                f"{row['union_caught']} |"
            )
        # Read the LOSO totals for this level.
        totals = record["loso_totals"]
        # Append the bold totals row.
        lines.append(
            f"| **Totals** | **{totals['scored_ato_accounts']}** | "
            f"**{totals['isolation_forest_caught']}** | **{totals['control_caught']}** | "
            f"**{totals['union_caught']}** |"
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
