"""Apply the registered thresholds to corresponding cells, points, and shots."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Literal

Row = dict[str, Any]
Status = Literal["pass", "fail", "undetermined"]


@dataclass(frozen=True)
class MetricRule:
    family: str
    max_difference: int | None = None
    minimum_denominator: int | None = None
    coverage_pct: int | None = None
    wrong_pct: int | None = None


RATE_RULES = {
    "service_rates": (
        "serve.ace_rate",
        "serve.double_fault_rate",
        "serve.first_in_rate",
        "serve.first_point_win_rate",
        "serve.second_point_win_rate",
        "serve.point_win_rate",
    ),
    "return_rates": ("return.in_play_rate", "return.point_win_rate"),
    "score_rates": (
        "game.service_win_rate",
        "game.return_win_rate",
        "score.break_point_conversion_rate",
        "score.break_point_saved_rate",
        "score.game_point_conversion_rate",
        "score.match_point_conversion_rate",
    ),
}

CELL_RULES = {
    "point.played_count": MetricRule("point_results", max_difference=1),
    "point.terminal_cause_count": MetricRule("point_results", max_difference=1),
    "point.win_rate": MetricRule("point_results"),
    "point.forced_error_count": MetricRule("point_results"),
    "point.unforced_error_count": MetricRule("point_results"),
    "shot.unreturned_point_count": MetricRule("point_results"),
    "shot.count": MetricRule("shots", max_difference=5, coverage_pct=95),
    "shot.type_share": MetricRule("shots"),
    "shot.terminal_error_rate": MetricRule("shots"),
    "rally.contact_count": MetricRule("shots"),
    "rally.completed_shot_count": MetricRule("shots"),
    "conditional.landing_geometry_out_rate": MetricRule("landing", 5, 20),
    "conditional.landing_out_rate": MetricRule("landing", 5, 20),
    "conditional.landing_point_win_rate": MetricRule("landing"),
    "conditional.point_win_rate": MetricRule("conditional_point_results"),
    "conditional.shot_error_rate": MetricRule("conditional_shots"),
    "serve.ace_count": MetricRule("service_counts"),
    "serve.double_fault_count": MetricRule("service_counts"),
    **{
        name: MetricRule(family, 10, 20, coverage_pct=95)
        for family, names in RATE_RULES.items()
        for name in names
    },
}
UNIT_RULES = {
    "winner": MetricRule("point_results", coverage_pct=95, wrong_pct=1),
    "landing_depth": MetricRule("landing", coverage_pct=90),
    "score_after": MetricRule("score_confirmation", wrong_pct=1),
}


def rule_settings() -> Row:
    return {
        "cells": {name: asdict(rule) for name, rule in CELL_RULES.items()},
        "units": {name: asdict(rule) for name, rule in UNIT_RULES.items()},
    }


def fraction_record(numerator: int, denominator: int) -> Row:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "pct": 100 * numerator / denominator if denominator else None,
    }


def criterion(
    kind: str,
    *,
    measured: Fraction | None,
    limit: int,
    applicable: bool,
    reason: str,
    unit: str,
    support: int,
) -> Row:
    if measured is None:
        status: Status = "undetermined"
    else:
        accepted = measured >= limit if kind == "coverage" else measured <= limit
        status = "pass" if accepted else "fail"
    return {
        "criterion": kind,
        "status": status,
        "applicable": applicable,
        "reason": reason if status == "undetermined" else None,
        "value": float(measured) if measured is not None else None,
        "limit": limit,
        "unit": unit,
        "support": support,
    }


def coverage_criterion(rate: Row, limit: int) -> Row:
    n, d = rate["numerator"], rate["denominator"]
    return criterion(
        "coverage",
        measured=Fraction(100 * n, d) if d else None,
        limit=limit,
        applicable=d > 0,
        reason="no_available_control_units",
        unit="percent",
        support=d,
    )


def introduced_criterion(grades: Row, limit: int) -> Row:
    n, d = (
        grades["introduced_wrong"]["numerator"],
        grades["introduced_wrong"]["denominator"],
    )
    return criterion(
        "introduced_wrong",
        measured=Fraction(100 * n, d) if d else None,
        limit=limit,
        applicable=d > 0 or grades["absolute_control"]["denominator"] > 0,
        reason="no_scorable_intervention_confirmations",
        unit="percent",
        support=d,
    )


def _scalar(cell: Row, denominator: int | None) -> Fraction | None:
    if cell["estimate_kind"] not in {"exact", "reference"} or cell["value"] is None:
        return None
    if denominator is None:
        return Fraction(str(cell["value"]))
    if cell["denominator"] < denominator:
        return None
    # C5's denominator contains only independently adopted units.
    return Fraction(100 * cell["numerator"], cell["denominator"])


def compare_metric(
    control: Mapping[str, Row], trial: Mapping[str, Row], rule: MetricRule
) -> Row:
    before = {key: row["value"] for key, row in control.items()}
    after = {key: row["value"] for key, row in trial.items()}
    available_before = {
        key for key, cell in before.items() if cell["estimate_kind"] != "unavailable"
    }
    available_after = {
        key for key, cell in after.items() if cell["estimate_kind"] != "unavailable"
    }
    retained = available_before & available_after
    coverage = fraction_record(len(retained), len(available_before))
    checks = []
    if rule.coverage_pct is not None:
        checks.append(coverage_criterion(coverage, rule.coverage_pct))
    deltas, qualified, paired = {}, {}, {}
    if rule.max_difference is not None:
        qualified = {
            key: value
            for key, cell in before.items()
            if (value := _scalar(cell, rule.minimum_denominator)) is not None
        }
        paired = {
            key: value
            for key in qualified
            if key in after
            and (value := _scalar(after[key], rule.minimum_denominator)) is not None
        }
        deltas = {key: abs(qualified[key] - value) for key, value in paired.items()}
        checks.append(
            criterion(
                "absolute_difference",
                measured=max(deltas.values(), default=None),
                limit=rule.max_difference,
                applicable=bool(qualified),
                reason="no_comparable_scalars"
                if qualified
                else "no_eligible_control_scalar",
                unit="pp" if rule.minimum_denominator is not None else "count",
                support=len(deltas),
            )
        )
    kinds = {
        "control": dict(Counter(row["estimate_kind"] for row in before.values())),
        "trial": dict(Counter(row["estimate_kind"] for row in after.values())),
    }
    return {
        "family": rule.family,
        "coverage": {
            "relative": coverage,
            "absolute_control": fraction_record(len(available_before), len(before)),
            "absolute_trial": fraction_record(
                len(available_after & before.keys()), len(before)
            ),
            "estimate_kinds": kinds,
        },
        "checks": checks,
        "new_available_keys": sorted(available_after - available_before),
        "lost_available_keys": sorted(available_before - available_after),
        "only_control_keys": sorted(before.keys() - after.keys()),
        "only_trial_keys": sorted(after.keys() - before.keys()),
        "control_eligible_scalars": len(qualified),
        "comparable_scalars": len(paired),
        "scalar_differences": {
            key: float(value) for key, value in sorted(deltas.items())
        },
    }


def grade_confirmations(
    truth: Mapping[str, Any],
    control: Mapping[str, Any],
    trial: Mapping[str, Any],
) -> Row:
    eligible = {key for key, value in truth.items() if value is not None}
    before = {key for key in eligible if control.get(key) is not None}
    after = {key for key in eligible if trial.get(key) is not None}
    wrong_before = {key for key in before if control[key] != truth[key]}
    wrong_after = {key for key in after if trial[key] != truth[key]}
    common, new = before & after, after - before
    introduced = {key for key in wrong_after if trial[key] != control.get(key)}
    return {
        "reference": len(eligible),
        "absolute_control": fraction_record(len(wrong_before), len(before)),
        "absolute_trial": fraction_record(len(wrong_after), len(after)),
        "coverage_relative": fraction_record(len(common), len(before)),
        "coverage_absolute": fraction_record(len(after), len(eligible)),
        "common_control": fraction_record(len(wrong_before & common), len(common)),
        "common_trial": fraction_record(len(wrong_after & common), len(common)),
        "common_difference_pp": (
            100 * (len(wrong_after & common) - len(wrong_before & common)) / len(common)
            if common
            else None
        ),
        "introduced_wrong": fraction_record(len(introduced), len(after)),
        "introduced_wrong_points": sorted(introduced),
        "newly_confirmed_correct": len(new - wrong_after),
        "newly_confirmed_wrong": len(new & wrong_after),
        "lost_confirmations": len(before - after),
    }


def joint_status(checks: Iterable[Row]) -> Status:
    verdicts = {row["status"] for row in checks if row["applicable"]}
    if "fail" in verdicts:
        return "fail"
    if not verdicts or "undetermined" in verdicts:
        return "undetermined"
    return "pass"


def pass_interval(levels: Sequence[tuple[float, Status]]) -> Row:
    passed = []
    for level, status in levels:
        if status != "pass":
            break
        passed.append(level)
    remaining = levels[len(passed) :]
    return {
        "continuous_pass": passed,
        "last_contiguous_pass": passed[-1] if passed else None,
        "first_nonpass": remaining[0][0] if remaining else None,
        "first_nonpass_status": remaining[0][1] if remaining else None,
        "first_fail": next(
            (level for level, status in levels if status == "fail"), None
        ),
        "other_passing_levels": [
            level for level, status in remaining if status == "pass"
        ],
    }


def choose_levels(levels: Sequence[tuple[float, Status]]) -> Row:
    if len(levels) != 4 or sorted({level for level, _ in levels}) != [
        level for level, _ in levels
    ]:
        raise ValueError(
            "Confirmation level selection requires four distinct registered levels"
        )
    interval = pass_interval(levels)
    if interval["first_nonpass"] is None:
        selected, reason = [level for level, _ in levels[-2:]], "all_levels_pass"
    elif interval["last_contiguous_pass"] is None:
        selected, reason = [level for level, _ in levels[:2]], "no_pass_from_weakest"
    else:
        selected = [interval["last_contiguous_pass"], interval["first_nonpass"]]
        reason = "last_contiguous_pass_and_next_nonpass"
    return {**interval, "selected": selected, "reason": reason}
