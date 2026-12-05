"""Main's shot-analysis rules give the results the demo's copy is tested against.

The frontend demo restates these rules in TypeScript. Both sides run the same
table, ``demo-analytics-rules.json``, so a change to main's rules fails here
until the table, and with it the copy, is updated.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics import (
    Sample,
    Subject,
    _cell,
    _shot_measurement,
    _shot_miss_sample,
    _unknown,
)
from src.tennis_scene.analytics.statistics_attribution import Attribution
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_line_calls import geometry_line_evidence
from src.tennis_scene.analytics.statistics_outcomes import ShotFacts
from src.tennis_web.backend.snapshots import metric_value

pytestmark = pytest.mark.unit

TABLE: dict[str, Any] = json.loads(
    Path(__file__).with_name("demo-analytics-rules.json").read_text(encoding="utf-8")
)


def _view(
    event_id: int, hold: str | None, immediate: dict[str, str] | None
) -> ShotFacts:
    # The table holds a shot only for a contact that is not certain.
    assert hold in (None, "contact_not_certain")
    return ShotFacts(
        event={
            "id": event_id,
            "status": "uncertain" if hold else "certain",
            "subtype": None,
            "clip_id": 1,
        },
        attribution=Attribution(),
        role="rally",
        immediate=immediate["result"] if immediate else None,
        immediate_route=ConfirmationRoute(immediate["route"]) if immediate else None,
    )


def _contact(event_id: int, facts: dict[str, Any]) -> Contact:
    view = _view(event_id, facts["hold"], facts["immediate"])
    landing = facts["landing"]
    geometry = (
        {}
        if landing is None
        else {
            event_id: {
                "id": 100 + event_id,
                "landing_source_kind": landing["source"],
                "landing_result": landing["result"],
                "quality_json": {"landing_region": "opponent_half"},
            }
        }
    )
    call, hold = geometry_line_evidence((view,), geometry)
    return Contact(
        (view,),
        1,
        None,
        None,
        shot_analysis_line_call=call,
        shot_analysis_line_hold=hold,
    )


def _measured(event_id: int, measurement: dict[str, Any]) -> Contact:
    geometry = {
        "id": 200 + event_id,
        "contact_height_m": measurement["value"],
        "quality_json": {"contact": {"position_source_kind": measurement["source"]}},
    }
    return Contact((_view(event_id, None, None),), 1, None, geometry)


def _cell_result(
    metric_id: str, samples: list[Sample], unknown: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    held = [_unknown(1000 + i, reason) for i, reason in enumerate(unknown)]
    cell = _cell(
        METRIC_DEFINITIONS[metric_id],
        Subject("team", "A"),
        [*samples, *held],
        {"bins": {"zone": "baseline"}},
    )
    record = cell.record
    snapshot = {
        "status": record.status,
        "estimate_kind": record.estimate_kind,
        "numerator": record.numerator,
        "denominator": record.denominator,
        "unknown_count": record.unknown_count,
        "excluded_by_reason": record.excluded_by_reason,
        "value": record.value,
        "lower_bound": record.lower_bound,
        "upper_bound": record.upper_bound,
    }
    value = metric_value(snapshot, cell.unknown_by_reason).model_dump(
        by_alias=True, mode="json"
    )
    evidence = {
        "status": record.status,
        "estimateKind": record.estimate_kind,
        "numerator": record.numerator,
        "denominator": record.denominator,
        "unknownCount": record.unknown_count,
        "unknownByReason": dict(cell.unknown_by_reason),
        "excludedByReason": dict(record.excluded_by_reason),
    }
    return value, evidence


@pytest.mark.parametrize("case", TABLE["outcomes"], ids=lambda case: case["name"])
def test_outcome_matches_the_table(case: dict[str, Any]) -> None:
    outcome = shot_analysis_outcome(_contact(1, case["facts"]))
    assert {
        "result": outcome.result,
        "kind": outcome.kind,
        "source": None if outcome.source is None else str(outcome.source),
        "holdReason": outcome.hold_reason,
    } == case["outcome"]


@pytest.mark.parametrize("case", TABLE["rates"], ids=lambda case: case["name"])
def test_rate_cell_matches_the_table(case: dict[str, Any]) -> None:
    samples = [
        _shot_miss_sample(_contact(i + 1, facts), case["metric"])
        for i, facts in enumerate(case["shots"])
    ]
    assert _cell_result(case["metric"], samples, case["unknown"]) == (
        case["value"],
        case["evidence"],
    )


@pytest.mark.parametrize("case", TABLE["means"], ids=lambda case: case["name"])
def test_mean_cell_matches_the_table(case: dict[str, Any]) -> None:
    samples = [
        _shot_measurement(_measured(i + 1, measurement), case["metric"])
        for i, measurement in enumerate(case["measurements"])
    ]
    assert _cell_result(case["metric"], samples, case["unknown"]) == (
        case["value"],
        case["evidence"],
    )
