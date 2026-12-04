"""Apply C22's criteria and the C23 court-end decision to saved scopes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict

import numpy as np
from assessment_archive import METHODS, Row
from assessment_rules import (
    CELL_RULES,
    UNIT_RULES,
    choose_levels,
    compare_metric,
    coverage_criterion,
    fraction_record,
    grade_confirmations,
    introduced_criterion,
    joint_status,
    pass_interval,
)
from assessment_scope import POINT_FIELDS, AssessmentScope, Reference
from degraded import E2_REASON
from pilot import Condition

FAMILIES = tuple(
    sorted({rule.family for rule in (*CELL_RULES.values(), *UNIT_RULES.values())})
)


def point_grades(
    control: AssessmentScope, trial: AssessmentScope, truth: Mapping[str, Reference]
) -> Row:
    result = {}
    for field in POINT_FIELDS:
        expected = {name: getattr(ref, field) for name, ref in truth.items()}
        estimates = [
            {
                name: aligned[field]
                if (aligned := scope.points[name]["aligned"])
                else None
                for name in truth
            }
            for scope in (control, trial)
        ]
        grades = grade_confirmations(expected, *estimates)
        before, after = grades["absolute_control"], grades["absolute_trial"]
        n_before, n_after = before["denominator"], after["denominator"]
        grades.update(
            absolute_control_accuracy=fraction_record(
                n_before - before["numerator"], n_before
            ),
            absolute_trial_accuracy=fraction_record(
                n_after - after["numerator"], n_after
            ),
            coverage_absolute_control=fraction_record(n_before, grades["reference"]),
            one_control_confirmation_pp=100 / n_before if n_before else None,
            one_trial_confirmation_error_pp=100 / n_after if n_after else None,
            unaligned_confirmations={
                name: sum(
                    point[field] is not None
                    for key in truth
                    for point in scope.points[key]["unmatched"]
                )
                for name, scope in (("control", control), ("trial", trial))
            },
            confirmations_without_reference={
                name: sum(
                    value is not None and expected[key] is None
                    for key, value in values.items()
                )
                for name, values in zip(("control", "trial"), estimates, strict=True)
            },
        )
        if field == "cause":
            grades["by_source"] = {
                source: grade_confirmations(
                    {
                        name: value
                        for name, value in expected.items()
                        if truth[name].cause_source == source
                    },
                    *estimates,
                )
                for source in sorted({ref.cause_source for ref in truth.values()})
            }
        result[field] = grades
    return result


def point_diagnostics(scope: AssessmentScope, truth: Mapping[str, Reference]) -> Row:
    holds: Counter[str] = Counter()
    stops: Counter[str] = Counter()
    candidates: Counter[str] = Counter()
    for name, reference in truth.items():
        view = scope.points[name]
        stops.update(view["score_stop_reasons"])
        if view["hold_reason"] is not None:
            holds[view["hold_reason"]] += 1
        candidates["unaligned_points"] += len(view["unmatched"])
        if (point := view["aligned"]) is None:
            continue
        candidates["aligned"] += 1
        candidates["ends_before_reference_terminal"] += int(
            view["ends_before_reference_terminal"] is True
        )
        holds.update(point["holds"].values())
        values = point["after_candidates"]
        if values:
            candidates["has_score_candidates"] += 1
            candidates["singleton_score_candidate"] += int(len(values) == 1)
            if reference.score_after is not None:
                candidates["scorable_score_candidates"] += 1
                candidates["score_candidate_contains_reference"] += int(
                    reference.score_after in values
                )
    return {
        "candidate_counts": dict(candidates),
        "holds": dict(holds),
        "score_stops": dict(stops),
    }


def depth_coverage(
    control: AssessmentScope, trial: AssessmentScope, names: Sequence[str]
) -> Row:
    counts = Counter()
    for name in names:
        old, new = control.depths.get(name, {}), trial.depths.get(name, {})
        before = {key for key, shot in old.items() if shot["depth_m"] is not None}
        after = {key for key, shot in new.items() if shot["depth_m"] is not None}
        counts.update(
            {
                "control_shots": len(old),
                "trial_shots": len(new),
                "new_shots": len(new.keys() - old.keys()),
                "control_depth": len(before),
                "trial_depth_on_control": len(after & old.keys()),
                "retained_depth": len(before & after),
            }
        )
    return {
        "counts": dict(counts),
        "coverage_relative": fraction_record(
            counts["retained_depth"], counts["control_depth"]
        ),
        "coverage_absolute_control": fraction_record(
            counts["control_depth"], counts["control_shots"]
        ),
        "coverage_absolute_trial": fraction_record(
            counts["trial_depth_on_control"], counts["control_shots"]
        ),
    }


def compare_scopes(
    control: AssessmentScope,
    trial: AssessmentScope,
    split: str,
    truth: Mapping[str, Reference],
) -> Row:
    scores = point_grades(control, trial, truth)
    metrics = {
        metric: compare_metric(
            control.cells[split][metric], trial.cells[split][metric], rule
        )
        for metric, rule in CELL_RULES.items()
    }
    depth = depth_coverage(control, trial, tuple(truth))
    # These three limits are the C22 unit criteria. The C23 parent resolved
    # which winner to use and when the team field is applicable.
    unit_checks = {
        "winner_side": [
            coverage_criterion(scores["winner_side"]["coverage_relative"], 95),
            introduced_criterion(scores["winner_side"], 1),
        ],
        "score_after": [introduced_criterion(scores["score_after"], 1)],
        "landing_depth": [coverage_criterion(depth["coverage_relative"], 90)],
    }
    team = scores["winner"]
    team_checks = [
        coverage_criterion(team["coverage_relative"], 95),
        introduced_criterion(team, 1),
    ]
    if not team["absolute_control"]["denominator"]:
        team_checks = [
            {
                **check,
                "applicable": False,
                "status": "undetermined",
                "reason": "no_confirmed_control_winner_team",
            }
            for check in team_checks
        ]
    unit_checks["winner_team"] = team_checks
    checks = [
        {"metric": metric, "family": item["family"], **check}
        for metric, item in metrics.items()
        for check in item["checks"]
    ]
    for metric, items in unit_checks.items():
        rule_key = "winner" if metric.startswith("winner_") else metric
        family = UNIT_RULES[rule_key].family
        checks += [{"metric": metric, "family": family, **check} for check in items]
    return {
        "point_scores": scores,
        "point_diagnostics": {
            "control": point_diagnostics(control, truth),
            "trial": point_diagnostics(trial, truth),
        },
        "landing_depth": depth,
        "cell_scores": metrics,
        "checks": checks,
        "status": status_code(checks),
    }


def measured_edits(case: Condition, edits: Row, names: Sequence[str]) -> Row:
    if case.control == "B-control":
        if case.axis == "B-control":
            return {"observations_edited": False}
        measurements = [edits[name] for name in names]
        result = {
            "missing_3d": fraction_record(
                sum(row["lost_frames"] for row in measurements),
                sum(row["valid_before"] for row in measurements),
            ),
            "gained_3d_frames": sum(row["gained_frames"] for row in measurements),
        }
        if case.axis in ("B1", "B2"):
            native = sum(row["native_pixels"] for row in measurements)
            remaining = sum(row["remaining_pixels"] for row in measurements)
            result["missing_2d"] = fraction_record(native - remaining, native)
        return result
    supported = {
        (name, row["source_event_id"])
        for name in names
        for row in edits[name]["alignment"]
        if row["selected_frame"] is not None
    }
    admitted = {
        (name, row["source_event_id"]): abs(row["offset_ms"])
        for name in names
        for row in edits[name]["destinations"]
        if row["supported"]
    }
    actions = Counter(row["action"] for name in names for row in edits[name]["edits"])
    return {
        "control_supported_contacts": len(supported),
        "control_held_contacts": sum(len(edits[name]["alignment"]) for name in names)
        - len(supported),
        "trial_supported_contacts": len(admitted),
        "newly_supported_contacts": len(admitted.keys() - supported),
        "edits": dict(actions),
        "supported_contacts_retained": fraction_record(
            len(supported & admitted.keys()), len(supported)
        ),
        "supported_offset_p90_ms": (
            float(np.quantile(list(admitted.values()), 0.9)) if admitted else None
        ),
    }


def status_code(checks: Sequence[Row]) -> str:
    if not any(check["applicable"] for check in checks):
        return "N"
    return {"pass": "P", "fail": "F", "undetermined": "U"}[joint_status(checks)]


def select_development(
    results: Mapping[tuple[str, str, str], Row],
    cases: Sequence[Condition],
    levels: Mapping[str, Sequence[float]],
    seeds: Sequence[int],
    groups: Sequence[str],
) -> Row:
    selections: Row = {}
    ranges: list[Row] = []
    codes = []
    for method in METHODS:
        selections[method] = {}
        for axis, strengths in levels.items():
            if axis == "E2":
                continue
            for group in groups:
                for family in ("all", *FAMILIES):
                    verdicts = []
                    for strength in strengths:
                        per_seed = [
                            results[
                                Condition(axis, strength, seed).label, method, group
                            ]["checks"]
                            for seed in seeds
                        ]
                        checks = [
                            check
                            for items in per_seed
                            for check in items
                            if family == "all" or check["family"] == family
                        ]
                        verdicts.append((strength, joint_status(checks)))
                        codes.append(
                            {
                                "method": method,
                                "axis": axis,
                                "split": group,
                                "family": family,
                                "strength": strength,
                                "status": status_code(checks),
                                "seed_status": [
                                    status_code(
                                        [
                                            check
                                            for check in items
                                            if family == "all"
                                            or check["family"] == family
                                        ]
                                    )
                                    for items in per_seed
                                ],
                            }
                        )
                    interval = pass_interval(verdicts)
                    ranges.append(
                        {
                            "method": method,
                            "axis": axis,
                            "split": group,
                            "family": family,
                            **interval,
                        }
                    )
                    if group == "development" and family == "all":
                        selections[method][axis] = choose_levels(verdicts)
    union = {
        axis: sorted(
            {
                strength
                for method in METHODS
                for strength in selections[method][axis]["selected"]
            }
        )
        for axis in levels
        if axis != "E2"
    }
    selected = [
        asdict(case)
        for case in cases
        if case.axis in ("B-control", "E-control") or case.strength in union[case.axis]
    ]
    return {
        "by_method": selections,
        "union_by_axis": union,
        "conditions": selected,
        "ranges": ranges,
        "level_status": codes,
        "inapplicable": {"E2": {"status": "N", "reason": E2_REASON}},
    }
