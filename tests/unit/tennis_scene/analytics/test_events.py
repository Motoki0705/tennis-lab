from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.tennis_scene.analytics.events import (
    EventStream,
    StreamEvent,
    statistically_eligible,
)
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.input_policy import InputPolicy, validate_inputs


def test_annotation_adoption_and_statistical_eligibility_are_independent() -> None:
    contact = GeometryEvent("reviewed", 3, "net", "net_in", status="certain")
    record = StreamEvent(contact, statistical_eligible=False, adopted_in_v4=True)
    stream = EventStream("annotation", "v4", "2", "a" * 64, 10, ((0, 6),), (record,))
    assert stream.status == "partial"
    assert record.adopted_in_v4 is True
    assert not statistically_eligible(
        {"adopted_in_v4": True, "statistical_eligible": False}
    )
    assert statistically_eligible({"adopted_in_v4": None, "statistical_eligible": True})
    with pytest.raises(ValueError, match="eligibility"):
        statistically_eligible({"adopted_in_v4": True, "statistical_eligible": None})
    with pytest.raises(ValueError, match="V4 adoption"):
        replace(stream, source_kind="model")


def test_annotation_completeness_gap_preserves_individual_contact() -> None:
    contact = GeometryEvent("confirmed", 7, "net", "net_fault", status="certain")
    record = StreamEvent(contact, statistical_eligible=True, adopted_in_v4=True)
    stream = EventStream("annotation", "v4", "2", "a" * 64, 10, ((0, 6),), (record,))
    assert stream.status == "partial"
    assert stream.events[0].statistical_eligible


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"coverage": ((0, 8), (7, 10))}, "ordered half-open intervals"),
        ({"coverage": ((0, 8),)}, "outside stream coverage"),
        ({"coverage": ()}, "outside stream coverage"),
        ({"frames": 7, "coverage": ((0, 7),)}, "frame disagrees"),
        ({"confidence": float("nan")}, "confidence"),
        ({"input_sha256": "a" * 63}, "SHA-256"),
    ],
)
def test_contact_stream_rejects_invalid_inputs(
    change: dict[str, Any], error: str
) -> None:
    event = StreamEvent(
        GeometryEvent("bounce:8", 8, "bounce", status="probable"), True, confidence=0.8
    )
    stream = EventStream(
        "rule", "contact-detector", "v1", "a" * 64, 10, ((0, 10),), (event,)
    )
    with pytest.raises(ValueError, match=error):
        replace(stream, **change)


def test_policy_validates_all_fact_sources_and_disallows_automatic_score_fallback() -> (
    None
):
    default = InputPolicy.for_mode("auto", event_source="rule", oracle=False)
    assert InputPolicy.from_record(default.to_record()) == default
    with pytest.raises(ValueError, match="forbidden score sources"):
        InputPolicy("auto", {**default.sources, "score": ("projects_json",)}, False)
    with pytest.raises(ValueError, match="Select one"):
        InputPolicy("auto", {**default.sources, "events": ("rule", "model")}, False)
    with pytest.raises(ValueError, match="Hybrid requires an explicit input policy"):
        InputPolicy.for_mode("hybrid")
    with pytest.raises(ValueError, match="rejects player_id"):
        default.require("player_id", "annotation")


@pytest.mark.parametrize("fact", ["point_winner", "terminal_cause", "serve_attempt"])
def test_hybrid_rejects_rule_point_facts_at_policy_selection(fact: str) -> None:
    sources = dict(InputPolicy.for_mode("gt").sources)
    sources[fact] = ("point_rule",)
    with pytest.raises(ValueError, match="Hybrid.*point_rule.*annotation stream"):
        InputPolicy.for_mode("hybrid", sources=sources)


def test_hybrid_rejects_an_auto_score_ledger() -> None:
    sources = {**InputPolicy.for_mode("gt").sources, "score": ("auto_score",)}
    with pytest.raises(ValueError, match="Hybrid cannot select auto_score"):
        InputPolicy.for_mode("hybrid", sources=sources)


def test_geometry_line_call_reference_is_an_explicit_gt_source_policy() -> None:
    default = InputPolicy.for_mode("gt")
    assert "geometry_line_call_reference" not in default.to_record()
    geometry = InputPolicy.for_mode("gt", geometry_line_call_reference=True)
    record = geometry.to_record()
    assert record["geometry_line_call_reference"] is True
    assert InputPolicy.from_record(record) == geometry
    sources = {**default.sources, "line_call": ("manual_confirmed",)}
    with pytest.raises(ValueError, match="require geometry in line_call"):
        InputPolicy.for_mode("gt", sources=sources, geometry_line_call_reference=True)
    with pytest.raises(ValueError, match="require GT mode"):
        InputPolicy.for_mode("auto", event_source="rule", geometry_line_call_reference=True)
    with pytest.raises(ValueError, match="must be a boolean"):
        InputPolicy.from_record({**record, "geometry_line_call_reference": "true"})


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_input_policy_rejects_incompatible_stored_match_rules(
    extra: dict[str, Any], message: str
) -> None:
    tables: dict[str, list[dict[str, Any]]] = {
        "ingest_runs": [
            {
                "summary_json": {},
                "projects_json_sha256": "a" * 64,
                "manual_supplement_sha256": None,
            }
        ],
        "match_contexts": [
            {
                "sport_type": "soft_tennis",
                "rules_json": {"type": "soft_tennis", "match_games": 9, **extra},
            }
        ],
    }
    with pytest.raises(ValueError, match=message):
        validate_inputs(tables, InputPolicy.for_mode("gt"))


@pytest.mark.parametrize("mode", ["gt", "hybrid"])
def test_input_policy_rejects_missing_event_and_hitter_provenance(mode: str) -> None:
    default = InputPolicy.for_mode("gt")
    policy = InputPolicy.for_mode(mode, sources=default.sources)
    run: dict[str, Any] = {
        "summary_json": {},
        "projects_json_sha256": "a" * 64,
        "manual_supplement_sha256": None,
    }
    clip = {
        "id": 1, "annotation_sha256": "b" * 64, "scene_npz_sha256": "c" * 64,
        "metadata_json": {}, "num_frames": 2,
    }
    event = {
        "clip_id": 1, "event_source": "annotation", "event_stream_id": None,
        "statistical_eligible": True, "frame": 1, "source_event_id": "e001",
    }
    tables: dict[str, Any] = {
        "ingest_runs": [run],
        "clips": [clip],
        "event_streams": [
            {"id": 2, "clip_id": 1, "source_kind": "annotation", "coverage": [[0, 2]], "status": "complete"},
        ],
        "ball_events": [event],
        **{
            name: [] for name in (
                "points", "point_outcome_predictions", "shot_hitter_estimates", "player_identity_maps",
                "team_pair_assignments", "serve_attempts", "flight_arcs",
                "shot_geometry_features", "net_plane_crossings",
            )
        },
    }
    with pytest.raises(ValueError, match="no versioned stream.*Reingest"):
        validate_inputs(tables, policy)
    event["event_stream_id"] = 2
    tables["shot_hitter_estimates"] = [{"evidence_json": {}}]
    with pytest.raises(ValueError, match="rejects hitter source None.*Reingest"):
        validate_inputs(tables, policy)
