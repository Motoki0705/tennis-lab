"""Grade the stored development conditions and select the confirmation levels."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

from assessment_inputs import (
    ReferencePoint,
    aligned_points,
    compare_depth,
    depth_units,
    event_lineage,
    read_reference,
)
from assessment_outputs import measured_coordinates, plot, summarize_levels, write_csv
from assessment_rules import (
    CELL_RULES,
    UNIT_RULES,
    compare_metric,
    coverage_criterion,
    grade_confirmations,
    introduced_criterion,
    joint_status,
    rule_settings,
)
from budget import Budget
from pilot import V6_MANIFEST, Condition
from plan import Plan, read_plan
from replay import check_execution, read_approval
from sqlalchemy import Connection

from src.tennis_scene.analytics.comparison.inputs import clip_ids
from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics import aggregate_cells, statistics_input
from src.utils.io import write_json_atomic

Row = dict[str, Any]


@dataclass(frozen=True)
class Scope:
    indexes_by_split: dict[str, dict[str, dict[str, Row]]]
    points: dict[str, Row]
    depths: dict[str, dict[int, Row]]


def read_scope(
    db: Connection,
    owner: int,
    document: Row,
    boundary: str,
    reference: Mapping[str, ReferencePoint],
    split_counts: Mapping[str, int],
    scope_splits: Iterable[str],
) -> Scope:
    context = document["contexts"][boundary]
    tables, policy = read_statistics_tables(
        db,
        context["match_context_id"],
        owner,
        "auto",
        None,
        None,
        V6_MANIFEST,
    )
    [run] = tables["ingest_runs"]
    summary = run["summary_json"]
    [match] = tables["match_contexts"]
    if (
        match["id"] != context["match_context_id"]
        or run["id"] != context["ingest_run_id"]
        or summary["condition_sha256"] != document["condition_sha256"]
        or summary["point_inference"]["boundaries"] != boundary
        or summary.get("score_gap_before_clip") != document["score_gap_before_clip"]
        or policy.outcome_gt is not None
        or policy.to_record() != context["input_policy"]
        or Counter(row["split"] for row in tables["clips"]) != dict(split_counts)
    ):
        raise ValueError("Persisted Auto ingest disagrees with the condition receipt")

    data = statistics_input(tables, input_policy=policy)
    oracle = boundary == "oracle_clip"
    indexes = {document["scope"]: document["indexes"][boundary]}
    for split in scope_splits:
        subset = frozenset(
            row["id"] for row in tables["clips"] if row["split"] == split
        )
        cells = aggregate_cells(
            tables,
            data,
            scope={
                "generation": context["generation"],
                "mode": "auto",
                "input_policy": policy.to_record(),
            },
            reference=True,
            clip_subset=subset,
        )
        indexes[split] = index_cells(cells, tables, oracle=oracle)
    points = aligned_points(tables, boundary, reference)
    if len(tables["points"]) != document["reports"][boundary]["points"]:
        raise ValueError("Point count differs from the condition receipt")
    if document["measurements_by_clip"].keys() != set(clip_ids(tables).values()):
        raise ValueError("Replay and assessment clip identities differ")
    return Scope(indexes, points, depth_units(data, tables))


def _score_scope(
    before: Scope,
    after: Scope,
    truth: Mapping[str, ReferencePoint],
    clips: list[str],
) -> Row:
    result = {}
    for field in ("winner", "cause", "score_after"):
        references = {name: getattr(truth[name], field) for name in clips}
        values = [
            {
                name: item["aligned"][field] if item["aligned"] is not None else None
                for name in clips
                if (item := scope.points[name]) is not None
            }
            for scope in (before, after)
        ]
        by_source = {}
        if field == "cause":
            sources = {truth[name].cause_source for name in clips}
            by_source = {
                source: grade_confirmations(
                    {
                        name: value
                        for name, value in references.items()
                        if truth[name].cause_source == source
                    },
                    *values,
                )
                for source in sorted(sources)
            }
        result[field] = {
            **grade_confirmations(references, *values),
            "cause_by_source": by_source,
            "aligned_confirmation_without_reference": {
                label: sum(
                    value is not None and references[name] is None
                    for name, value in estimates.items()
                )
                for label, estimates in zip(("control", "trial"), values, strict=True)
            },
            "unaligned_confirmations": {
                label: sum(
                    point[field] is not None
                    for name in clips
                    for point in scope.points[name]["unmatched"]
                )
                for label, scope in (("control", before), ("trial", after))
            },
        }
    candidate_summary: dict[str, Counter[str]] = defaultdict(Counter)
    for label, scope in (("control", before), ("trial", after)):
        counts = candidate_summary[label]
        for name in clips:
            record = scope.points[name]
            counts["aligned"] += record["aligned"] is not None
            counts["unaligned_points"] += len(record["unmatched"])
            counts["early_end"] += record["ends_before_reference_terminal"] is True
            if record["hold_reason"] is not None:
                counts[record["hold_reason"]] += 1
            candidates = (
                record["aligned"]["after_candidates"]
                if record["aligned"] is not None
                else []
            )
            if not candidates:
                continue
            counts["has_candidates"] += 1
            counts["singleton"] += len(candidates) == 1
            if expected := truth[name].score_after:
                counts["scorable"] += 1
                counts["contains_reference"] += expected in candidates
                if len(candidates) == 1:
                    counts["singleton_correct"] += expected in candidates
                    counts["singleton_wrong"] += expected not in candidates
    return {
        **result,
        "after_candidates": {
            label: dict(counts) for label, counts in candidate_summary.items()
        },
    }


def _held_points(
    scope: Scope, truth: Mapping[str, ReferencePoint], clips: Iterable[str]
) -> Row:
    ids = sorted(clips)
    report: Row = {"points": len(ids)}
    for field in ("winner", "cause", "score_after"):
        counts = dict.fromkeys(("confirmed", "correct", "wrong", "unscorable"), 0)
        for name in ids:
            row = scope.points[name]["aligned"]
            if row is None or row[field] is None:
                continue
            counts["confirmed"] += 1
            expected = getattr(truth[name], field)
            counts[
                "unscorable"
                if expected is None
                else "correct"
                if row[field] == expected
                else "wrong"
            ] += 1
        report[field] = counts
    return report


def assess_scope(
    case: Condition,
    boundary: str,
    split: str,
    document: Row,
    control_document: Row,
    reference: Mapping[str, ReferencePoint],
    control: Scope,
    trial: Scope,
    alignment: Mapping[str, list[Row]] | None,
    clips: list[str],
) -> tuple[Row, Row]:
    scores = _score_scope(control, trial, reference, clips)
    before = control.indexes_by_split[split]
    after = trial.indexes_by_split[split]
    metrics = {
        metric: compare_metric(before[metric], after[metric], rule)
        for metric, rule in CELL_RULES.items()
    }
    lineage = lineage_trial = None
    held = {}
    if alignment is not None:
        lineage = {
            name: event_lineage(
                alignment[name], control_document["diagnostic_by_clip"][name]
            )[0]
            for name in clips
        }
        edited = {
            name: event_lineage(alignment[name], document["diagnostic_by_clip"][name])
            for name in clips
        }
        lineage_trial = {name: item[0] for name, item in edited.items()}
        held = {
            "baseline_hold_cohort": _held_points(
                trial,
                reference,
                (
                    name
                    for name in clips
                    if any(row["hold_reason"] is not None for row in alignment[name])
                ),
            ),
            "remaining_hold_cohort": _held_points(
                trial,
                reference,
                (name for name, (_, rows) in edited.items() if rows),
            ),
        }
    landing = compare_depth(control.depths, trial.depths, clips, lineage, lineage_trial)
    unit_checks = {
        "winner": [
            coverage_criterion(scores["winner"]["coverage_relative"], 95),
            introduced_criterion(scores["winner"], 1),
        ],
        "score_after": [introduced_criterion(scores["score_after"], 1)],
        "landing_depth": [coverage_criterion(landing["coverage_relative"], 90)],
    }
    checks = [
        {"metric": metric, "family": item["family"], **check}
        for metric, item in metrics.items()
        for check in item["checks"]
    ]
    checks.extend(
        {"metric": metric, "family": UNIT_RULES[metric].family, **check}
        for metric, items in unit_checks.items()
        for check in items
    )
    return (
        {
            "label": case.label,
            **asdict(case),
            "boundary": boundary,
            "split": split,
            "checks": checks,
            "status": joint_status(checks),
            "measured": measured_coordinates(document, split, clips),
            "held_points": held,
            "point_scores": scores,
            "landing_depth": {
                key: value for key, value in landing.items() if key != "units"
            },
        },
        {
            "point_correspondence": {name: trial.points[name] for name in clips},
            "landing_shot_correspondence": landing["units"],
            "cell_comparisons": metrics,
            "c5_cells": after,
        },
    )


def _load_case(
    work: Path, budget: Budget, case: Condition, plan: Plan
) -> tuple[Row, str]:
    raw = (work / "development" / f"{case.label}.json").read_bytes()
    receipt = budget.completed[f"development/{case.label}"]
    fingerprint = sha256(raw).hexdigest()
    if receipt["result_sha256"] != fingerprint:
        raise ValueError(f"The replay receipt changed for {case.label}")
    document = json.loads(raw)
    if (
        document["scope"] != "development"
        or document["condition"] != asdict(case)
        or document["execution"]["conditions_sha256"] != plan.sha256
        or set(document["contexts"]) != set(plan.settings["boundary_kinds"])
        or Counter(row["split"] for row in document["measurements_by_clip"].values())
        != plan.settings["development_split_counts"]
    ):
        raise ValueError(
            f"The measured condition disagrees with the plan: {case.label}"
        )
    return document, fingerprint


def _portable_measurements(document: Row) -> dict[str, tuple[Any, ...]]:
    return {
        name: (
            row["ball_position_after_sha256"],
            row["ball_valid_after_sha256"],
            row["fit"].get("native_pixels_after_sha256"),
            row["fit"].get("native_mask_after_sha256"),
            document["diagnostic_by_clip"][name]["observation_sha256"],
            document["diagnostic_by_clip"][name]["stream_sha256"],
        )
        for name, row in document["measurements_by_clip"].items()
    }


def _control_stability(
    controls: Mapping[str, tuple[Row, dict[str, Scope]]],
    plan: Plan,
    assessment: Mapping[tuple[str, str, str], Row],
) -> Row:
    report = {}
    for axis in ("B-control", "E-control"):
        labels = [Condition(axis, 0, seed).label for seed in plan.settings["seeds"]]
        subjects = [controls[label] for label in labels]
        hashes = [
            digest_json(_portable_measurements(scenario)) for scenario, _ in subjects
        ]
        summaries = {}
        for boundary in plan.settings["boundary_kinds"]:
            for split in ("development", *plan.settings["development_split_counts"]):
                scopes = [
                    by_boundary[boundary].indexes_by_split[split]
                    for _, by_boundary in subjects
                ]
                counts = {"not_present_all_seeds": 0, "estimate_kind_changed": 0}
                spread = dict.fromkeys(
                    ("value", "denominator", "lower_bound", "upper_bound"), 0.0
                )
                compared = dict.fromkeys(spread, 0)
                for metric in scopes[0]:
                    keys = set().union(*(scope[metric] for scope in scopes))
                    for key in keys:
                        if any(key not in scope[metric] for scope in scopes):
                            counts["not_present_all_seeds"] += 1
                            continue
                        rows = [scope[metric][key]["value"] for scope in scopes]
                        counts["estimate_kind_changed"] += (
                            len({row["estimate_kind"] for row in rows}) > 1
                        )
                        for field in spread:
                            values = [row[field] for row in rows]
                            if all(value is not None for value in values):
                                spread[field] = max(
                                    spread[field], max(values) - min(values)
                                )
                                compared[field] += 1
                trial = [assessment[(label, boundary, split)] for label in labels]
                grading_spread = {}
                for field in ("winner", "cause", "score_after"):
                    rows = [grade["point_scores"][field] for grade in trial]
                    grading_spread[field] = {
                        key: max(values) - min(values)
                        if len(values) == len(labels)
                        else None
                        for key in ("pct", "numerator", "denominator")
                        if (
                            values := [
                                row["absolute_trial"][key]
                                for row in rows
                                if row["absolute_trial"][key] is not None
                            ]
                        )
                    }
                summaries[f"{boundary}/{split}"] = {
                    **counts,
                    "max_cell_spread": spread,
                    "comparable_cells": compared,
                    "max_grading_spread": grading_spread,
                    "point_grade_equal": all(
                        row["point_scores"] == trial[0]["point_scores"]
                        for row in trial[1:]
                    ),
                    "landing_coverage_equal": all(
                        row["landing_depth"] == trial[0]["landing_depth"]
                        for row in trial[1:]
                    ),
                }
        report[axis] = {
            "observation_stream_hashes": hashes,
            "all_equal": len(set(hashes)) == 1,
            "scopes": summaries,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--precheck-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    output = args.output
    if not isfinite(args.precheck_wall_seconds) or args.precheck_wall_seconds < 0:
        raise ValueError("The completed assessment prechecks require a finite duration")
    work = Path(os.environ["C22_OUTPUT"])
    analysis_version = check_execution()
    plan = read_plan()
    c14, _ = read_approval(work, plan)
    db = analytics_engine()
    reference_db = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
    owner = int(os.environ["OWNER"])
    budget = Budget(db, work, plan, c14)
    budget.previous_wall += args.precheck_wall_seconds
    if tuple(budget.completed) != tuple(
        f"development/{case.label}" for case in plan.development
    ):
        raise ValueError(
            "Development assessment requires exactly the ordered 90 completed conditions"
        )
    before = budget.measure()
    if (
        before["scopes_in_scope_database"] != 180
        or before["database_bytes"] > plan.settings["max_database_bytes"]
    ):
        raise ValueError(
            "Development scopes or resource usage differ from the registered budget"
        )
    splits = plan.settings["development_split_counts"]
    with reference_db.connect().execution_options(
        postgresql_readonly=True
    ) as connection:
        reference = read_reference(
            connection, work / "c14-control", plan.settings, splits
        )
    align_bytes = (work / "development-e-alignment.json").read_bytes()
    alignment = json.loads(align_bytes)
    if alignment.keys() != reference.keys():
        raise ValueError("The E ledger differs from the development scoring inventory")
    output.mkdir(parents=True, exist_ok=False)
    controls = {}
    assessment = {}
    results = {}
    raw_summary = []
    fixed_inputs = None
    for case in plan.development:
        document, results[case.label] = _load_case(work, budget, case, plan)
        if fixed_inputs is None:
            fixed_inputs = document["fixed_inputs"]
        elif fixed_inputs != document["fixed_inputs"]:
            raise ValueError(
                "The registered inputs differ across development conditions"
            )
        with db.connect().execution_options(postgresql_readonly=True) as connection:
            scopes = {
                boundary: read_scope(
                    connection, owner, document, boundary, reference, splits, splits
                )
                for boundary in plan.settings["boundary_kinds"]
            }
        control_label = Condition(case.control, 0, case.seed).label
        if case.label == control_label:
            controls[case.label] = (document, scopes)
        control_document, baseline = controls[control_label]
        evidence = {}
        for boundary, scope in scopes.items():
            for split in ("development", *splits):
                clips = sorted(
                    name
                    for name, point in reference.items()
                    if split == "development" or point.split == split
                )
                summary, detail = assess_scope(
                    case,
                    boundary,
                    split,
                    document,
                    control_document,
                    reference,
                    baseline[boundary],
                    scope,
                    alignment if case.control == "E-control" else None,
                    clips,
                )
                assessment[case.label, boundary, split] = summary
                evidence[f"{boundary}/{split}"] = detail
                raw_summary.append(summary)
        packed = gzip.compress(
            json.dumps(evidence, sort_keys=True, allow_nan=False).encode(), mtime=0
        )
        (output / f"{case.label}-evidence.json.gz").write_bytes(packed)
        print(
            f"{case.label} assessed on development and both splits, both boundaries",
            flush=True,
        )
    trend = summarize_levels(plan.settings, assessment)
    write_json_atomic(
        output / "assessment.json",
        {
            "version": analysis_version,
            "conditions_sha256": plan.sha256,
            "fixed_inputs": fixed_inputs,
            "reference_size": dict(Counter(item.split for item in reference.values())),
            "reference_sha256": digest_json(
                {name: asdict(point) for name, point in reference.items()}
            ),
            "e_alignment_sha256": sha256(align_bytes).hexdigest(),
            "replay_result_sha256": results,
            "thresholds": rule_settings(),
            "controls": _control_stability(controls, plan, assessment),
            **trend,
        },
    )
    write_json_atomic(output / "condition-assessment.json", raw_summary)
    write_csv(
        output / "criterion-results.csv",
        [
            {
                k: grade[k]
                for k in ("label", "axis", "strength", "seed", "boundary", "split")
            }
            | check
            for grade in raw_summary
            for check in grade["checks"]
        ],
    )
    write_csv(
        output / "e-held-points.csv",
        [
            {
                k: grade[k]
                for k in ("label", "axis", "strength", "seed", "boundary", "split")
            }
            | {"cohort": name, "reference_points": cohort["points"], "field": field}
            | cohort[field]
            for grade in raw_summary
            for name, cohort in grade["held_points"].items()
            for field in ("winner", "cause", "score_after")
        ],
    )
    plot(output, assessment, plan.settings)
    after = budget.measure()
    if (
        after["cumulative_wall_seconds"] > plan.settings["max_wall_seconds"]
        or after["database_bytes"] > plan.settings["max_database_bytes"]
    ):
        raise ValueError(
            "Development assessment exceeded the registered resource budget"
        )
    write_json_atomic(
        output / "resources.json",
        {
            **after,
            "assessment_process_cpu_seconds": after["process_cpu_seconds"]
            - before["process_cpu_seconds"],
            "assessment_postgres_cpu_seconds": after["postgres_cpu_seconds"]
            - before["postgres_cpu_seconds"],
            "assessment_data_sha256": sha256(
                (output / "assessment.json").read_bytes()
            ).hexdigest(),
            "assessment_precheck_wall_seconds": args.precheck_wall_seconds,
            "development_budget_sha256": sha256(
                (work / "budget.jsonl").read_bytes()
            ).hexdigest(),
            "conditions_completed": len(budget.completed),
            "split_scoring_scopes": len(raw_summary),
        },
    )
    print(
        "C22 assessment complete: 90 conditions, 180 scopes, 540 split summaries",
        flush=True,
    )


if __name__ == "__main__":
    main()
