"""Main's shot-analysis rules give the results the demo's copy is tested against.

The frontend demo restates these rules in TypeScript. Both sides run the same
table, ``demo-analytics-rules.json``, from the same entry: a contact's facts
go through ``_shot_population`` first (directly, or inside ``shot_sample``
for a cell), then its outcome or measurement. A change to main's rules fails
here until the table, and with it the copy, is updated.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic.alias_generators import to_camel

from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import FactLedger, Scope
from src.tennis_scene.analytics.facts.observations import (
    project_contacts,
    project_geometry,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy, group_key
from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view
from src.tennis_scene.analytics.facts.shot_outcomes import project_shot_outcomes
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.geometry import LEGACY_BIN_VERSION
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.shot_analysis import (
    LEGACY_CONTACT_ZONE_VERSION,
    ContactZoneEvidence,
)
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics_attribution import Attribution
from src.tennis_scene.analytics.statistics_cells import evaluate_cell
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_line_calls import geometry_line_evidence
from src.tennis_scene.analytics.statistics_outcomes import ShotFacts
from src.tennis_scene.analytics.statistics_samples import Subject
from src.tennis_scene.analytics.statistics_shot_samples import (
    _shot_population,
    shot_sample,
)
from src.tennis_web.backend.snapshots import metric_value, practical_metric_value

pytestmark = pytest.mark.unit

TABLE: dict[str, Any] = json.loads(
    Path(__file__).with_name("demo-analytics-rules.json").read_text(encoding="utf-8")
)
# S2 subtypes behind the strokes whose names differ; the others are the stroke itself.
_SUBTYPES = {"forehand": "groundstroke_forehand", "backhand": "groundstroke_backhand"}


def build_contact(event_id: int, overrides: dict[str, Any]) -> Contact:
    """A contact with the table's default facts and the case's overrides."""
    facts = {**TABLE["contact"], **overrides}
    eligibility = facts["eligibility"]
    # A contact that is not certain is an uncertain event; any other eligibility reason is its point's.
    point_reason = None if eligibility in (None, "contact_not_certain") else eligibility
    stroke, immediate = facts["stroke"], facts["immediate"]
    view = ShotFacts(
        event={
            "id": event_id,
            "status": "uncertain" if eligibility == "contact_not_certain" else "certain",
            "subtype": _SUBTYPES.get(stroke, stroke),
            "clip_id": 1,
            "frame": event_id,
            "source_event_id": str(event_id),
            "point_id": 1,
            "kind": "shot",
            "event_source": "annotation",
            "adopted": True,
            "in_point": True,
            "statistical_eligible": True,
        },
        attribution=Attribution(
            team=facts["team"], team_missing_reason=facts["teamMissingReason"]
        ),
        role=facts["role"],
        immediate=immediate["result"] if immediate else None,
        immediate_route=ConfirmationRoute(immediate["route"]) if immediate else None,
    )
    landing, speed, height = facts["landing"], facts["speed"], facts["height"]
    geometry = {
        "id": 100 + event_id,
        "ball_event_id": event_id,
        "landing_source_kind": landing["source"] if landing else None,
        "landing_result": landing["result"] if landing else None,
        "landing_missing_reason": "tracking_gap" if landing is None else None,
        "first_bounce_frame": None,
        "line_margin_m": None,
        "definition_version": "s4_geometry.v4",
        "bin_version": LEGACY_BIN_VERSION,
        "profile_id": None,
        "bins_json": {},
        "contact_y_m": facts["contactY"],
        "outgoing_speed_mps": speed["value"] / 3.6 if speed else None,
        "contact_height_m": height["value"] if height else None,
        "quality_json": {
            "landing_region": "opponent_half",
            "line_call_nominal": landing.get("nominalResult") if landing else None,
            "speed_source_kind": {"outgoing": speed["source"] if speed else None},
            "contact": {"position_source_kind": height["source"] if height else None},
            "contact_zone": {"version": LEGACY_CONTACT_ZONE_VERSION, "zone": facts["zone"], "missing_reason": facts["zoneMissingReason"]},
        },
    }
    call, hold = geometry_line_evidence((view,), {event_id: geometry})
    return Contact(
        (view,),
        1,
        point_reason,
        geometry,
        geometry_ids=(geometry["id"],),
        zone=ContactZoneEvidence(facts["zone"], facts["zoneMissingReason"]),
        shot_analysis_line_call=call,
        shot_analysis_line_hold=hold,
    )


def _filters(condition: dict[str, str]) -> dict[str, Any]:
    return {"bins": {axis: condition[axis] for axis in ("stroke", "zone") if axis in condition}}


def outcome_of(case: dict[str, Any]) -> dict[str, Any]:
    outcome = shot_analysis_outcome(build_contact(1, case["contact"]))
    return {
        "result": outcome.result,
        "kind": outcome.kind,
        "source": None if outcome.source is None else str(outcome.source),
        "holdReason": outcome.hold_reason,
    }


def population_of(case: dict[str, Any]) -> dict[str, str] | None:
    condition = case["condition"]
    sample = _shot_population(
        build_contact(1, case["contact"]),
        Subject("team", condition["side"]),
        "shot.miss_rate",
        _filters(condition),
    )
    if sample is None:
        return None
    assert sample.reason is not None
    return {"kind": "excluded" if sample.excluded else "unknown", "reason": sample.reason}


def cell_of(case: dict[str, Any]) -> dict[str, Any]:
    condition, metric_id = case["condition"], case["metric"]
    subject, filters = Subject("team", condition["side"]), _filters(condition)
    contacts = [build_contact(i + 1, overrides) for i, overrides in enumerate(case["contacts"])]
    projection = Projection({
        "clips": [{"id": 1, "clip_id": "demo", "match_context_id": 1, "split": "train", "fps": 30, "global_start_sec": 0}],
        "points": [{"id": 1, "match_point_key": "demo-point"}],
        "ball_events": [shot.views[0].event for shot in contacts],
        "shot_geometry_features": [shot.geometry for shot in contacts if shot.geometry is not None],
    })
    evidence = project_contacts(projection)
    project_geometry(projection, evidence)
    project_shot_outcomes(projection, contacts, evidence)
    ledger = FactLedger(Scope(1, 1, 1), tuple(projection.records.values()))
    policy = FactPolicy("a" * 64, {}, {"ingest": None}, {
        group_key(row): None for row in ledger.records if row.prediction is not None
    })
    reading = StatisticsReading(read_view(ledger, ReadingMode.PRACTICAL, policy), ledger.records, practical=True, policy=policy)
    cell = evaluate_cell(
        METRIC_DEFINITIONS[metric_id], subject,
        (shot_sample(metric_id, subject, shot, filters) for shot in contacts), filters,
        practical_samples=(shot_sample(metric_id, subject, shot, filters, reading=reading) for shot in contacts),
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
    strict = metric_value(snapshot, cell.unknown_by_reason)
    practical = record.practical_estimate
    assert practical is not None
    return {
        "value": practical_metric_value(strict, practical).model_dump(by_alias=True, mode="json"),
        "strictValue": strict.model_dump(by_alias=True, mode="json"),
        "practical": {to_camel(key): value for key, value in practical.to_record().items()},
        "evidence": {
            "status": record.status,
            "estimateKind": record.estimate_kind,
            "numerator": record.numerator,
            "denominator": record.denominator,
            "unknownCount": record.unknown_count,
            "unknownByReason": dict(cell.unknown_by_reason),
            "excludedByReason": dict(record.excluded_by_reason),
        },
    }


@pytest.mark.parametrize("case", TABLE["outcomes"], ids=lambda case: case["name"])
def test_outcome_matches_the_table(case: dict[str, Any]) -> None:
    assert outcome_of(case) == case["outcome"]


@pytest.mark.parametrize("case", TABLE["populations"], ids=lambda case: case["name"])
def test_population_matches_the_table(case: dict[str, Any]) -> None:
    assert population_of(case) == case["sample"]


@pytest.mark.parametrize("case", TABLE["cells"], ids=lambda case: case["name"])
def test_cell_matches_the_table(case: dict[str, Any]) -> None:
    assert cell_of(case) == {key: case[key] for key in ("value", "strictValue", "practical", "evidence")}
