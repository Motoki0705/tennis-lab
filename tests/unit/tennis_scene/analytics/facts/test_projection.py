from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.events import REFINED_SOURCE
from src.tennis_scene.analytics.facts.audit import summarize
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    FactKind,
    FactLedger,
    FactRecord,
    Scope,
)
from src.tennis_scene.analytics.facts.observations import (
    project_contacts,
    project_pairs,
)
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view
from src.tennis_scene.analytics.facts.reviewed_teams import opening_team_reading
from src.tennis_scene.analytics.facts.score_points import ScorePoints
from src.tennis_scene.analytics.facts.shot_outcomes import project_shot_outcomes
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEFINITION_VERSION,
    FITTED_DEFINITION_VERSIONS,
    LEGACY_BIN_VERSION,
)
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    PREVIOUS_ASSIGNMENT_VERSION,
    IdentitySpan,
    TeamAnchor,
    resolve_teams,
    stable_roster_spans,
)
from src.tennis_scene.analytics.identity.serve_merge import ServeView, merge_serve_views
from src.tennis_scene.analytics.profiles import TENNIS_ITF_STANDARD
from src.tennis_scene.analytics.statistics_attribution import (
    Attribution,
    AttributionReader,
)
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.statistics_outcomes import ShotFacts

Row = dict[str, Any]


def _clip(row_id: int = 1, start: float = 10.0) -> Row:
    return {
        "id": row_id,
        "clip_id": f"clip_{row_id}",
        "split": "val",
        "match_context_id": 2,
        "global_start_sec": start,
        "global_end_sec": start + 5,
        "fps": 30.0,
    }


def _event(row_id: int = 1, frame: int = 20, **fields: Any) -> Row:
    return {
        "id": row_id,
        "clip_id": 1,
        "point_id": None,
        "source_event_id": f"e{row_id}",
        "frame": frame,
        "event_source": "annotation",
        "kind": "shot",
        "subtype": "serve_overhead",
        "status": "certain",
        "adopted": True,
        "in_point": True,
        "statistical_eligible": True,
        **fields,
    }


def _point(row_id: int = 1, **fields: Any) -> Row:
    return {
        "id": row_id,
        "clip_id": 1,
        "match_point_key": "physical-point",
        "start_frame": 20,
        "end_frame": 70,
        "winner_team": "B",
        "server_team": "A",
        "score_status": "confirmed",
        "score_source": "projects_json",
        "outcome_prediction_id": None,
        "terminal_cause": "net_error",
        "terminal_cause_source": "derived_annotation_score",
        "score_before_json": {"points": [0, 1]},
        "score_after_json": {"points": [0, 2]},
        "evidence_json": {},
        **fields,
    }


def _identity(row_id: int, **fields: Any) -> Row:
    return {
        "clip_id": 1,
        "id": row_id,
        "local_player_id": 10 + row_id,
        "start_frame": 0,
        "end_frame": 90,
        "resolution_status": "unresolved",
        "global_player_id": None,
        "mapping_version": "identity.v1",
        "evidence_json": {"source": "auto_link", "reason": "low_margin"},
        **fields,
    }


def _pair(row_id: int, **fields: Any) -> Row:
    return {
        "clip_id": 1,
        "id": row_id,
        "court_side": None,
        "start_frame": 10,
        "end_frame": 90,
        "first_identity_map_id": None,
        "second_identity_map_id": None,
        "pair_key": None,
        "scoring_team": None,
        "resolution_status": "unresolved",
        "assignment_version": "pair.v1",
        "evidence_json": {},
        **fields,
    }


def _ledger(**tables: list[Row]) -> FactLedger:
    ledger: FactLedger = project_facts({"clips": [_clip()], **tables}, Scope(1, 1, 2))
    return ledger


def _record(
    ledger: FactLedger, kind: str, row_id: int, table: str | None = None
) -> FactRecord:
    [record] = [
        record
        for record in ledger.records
        if record.kind == kind
        and record.source.row_id == row_id
        and (table is None or record.source.table == table)
    ]
    return record


@pytest.mark.parametrize(
    ("fields", "decision", "expected"),
    [
        ({}, "confirmed", "serve_overhead"),
        ({"status": "uncertain", "confidence": 0.34}, "held", "serve_overhead"),
        ({"statistical_eligible": False}, "held", "serve_overhead"),
        (
            {"event_source": "rule", "adopted": None, "subtype": None},
            "held",
            None,
        ),
        (
            {"kind": "bounce", "subtype": None, "in_point": False},
            "not_applicable",
            None,
        ),
        ({"adopted": False, "in_point": False}, "not_applicable", None),
    ],
)
def test_contact_kind_and_subtype(
    fields: Row,
    decision: str,
    expected: str | None,
) -> None:
    ledger = _ledger(ball_events=[_event(**fields)])
    kind = _record(ledger, "contact_kind", 1)
    subtype = _record(ledger, "contact_subtype", 1)
    assert subtype.decision == decision
    assert subtype.dependencies == (kind.id,)
    assert subtype.subject.frame == 20
    if decision == "held" and expected is not None:
        assert subtype.prediction is not None and subtype.prediction.value == expected
        if "confidence" in fields:
            assert subtype.prediction.score == 0.34
    elif decision == "held":
        assert kind.value == "shot" and kind.source.kind == "rule"
        assert subtype.prediction_missing_reason == "no_candidate"
    elif decision == "not_applicable":
        assert subtype.exclusion_reason in ("outside_point", "unadopted_annotation")
        assert not subtype.candidates
    else:
        assert kind.value == "shot" and subtype.value == expected


def test_hitter_uses_the_ranked_saved_candidate_even_when_the_rule_abstains() -> None:
    best = {"local_player_id": 12, "score": 0.71, "contact": {"distance_m": 0.65}}
    other = {"local_player_id": 4, "score": 0.69, "contact": {"distance_m": 0.73}}
    base = {
        "ball_event_id": 1,
        "id": 1,
        "resolution_status": "ambiguous",
        "local_player_id": None,
        "local_player_index": None,
        "best_score": 0.71,
        "margin_to_second": 0.02,
        "rejection_reason": "competing_players",
        "candidates_json": [best, other],
        "rule_version": DEFAULT_THRESHOLDS.rule_version,
        "evidence_json": {"source": "rule", "frame_uncertainty_s": 0.06},
    }
    ledger = _ledger(
        ball_events=[_event()],
        shot_hitter_estimates=[
            base,
            {
                **base,
                "id": 2,
                "confidence": None,
                "best_score": None,
                "margin_to_second": None,
                "candidates_json": [{"local_player_id": 12, "score": None}],
                "rejection_reason": "no_valid_player",
            },
            {
                **base,
                "id": 3,
                "resolution_status": "resolved",
                "local_player_id": 12,
                "rejection_reason": None,
            },
        ],
    )
    held = _record(ledger, "shot_hitter", 1)
    assert held.hold_reason == "competing_players" and held.chain == "root"
    assert held.prediction is not None
    assert (held.prediction.value, held.prediction.score, held.prediction.margin) == (
        12,
        0.71,
        0.02,
    )
    assert [candidate.value for candidate in held.candidates] == [12, 4]
    assert held.hold_origin is not None
    assert held.hold_origin.thresholds["min_margin"] == 0.18
    assert held.hold_origin.observations["evidence_json"]["frame_uncertainty_s"] == 0.06
    assert [
        item["contact"]["distance_m"] for item in held.hold_origin.observations["candidates_json"]
    ] == [0.65, 0.73]
    assert held.hold_origin.prediction_selection is not None
    assert held.hold_origin.prediction_selection.method == "highest_saved_hitter_score"
    assert held.hold_origin.prediction_selection.tied is False
    missing = _record(ledger, "shot_hitter", 2)
    assert (
        missing.prediction is None
        and missing.prediction_missing_reason == "no_candidate"
    )
    confirmed = _record(ledger, "shot_hitter", 3)
    assert confirmed.value == 12 and confirmed.prediction is None
    assert "hold_origin" not in confirmed.to_record()
    assert "hold_origin_missing_reason" not in confirmed.to_record()


def test_held_scoring_team_and_rule_server_trace_to_the_unresolved_identity() -> None:
    ledger = _ledger(
        player_identity_maps=[
            _identity(1),
            _identity(2, global_player_id="p3", resolution_status="resolved"),
        ],
        team_pair_assignments=[
            _pair(
                1,
                first_identity_map_id=1,
                evidence_json={
                    "pair_missing_reason": "global_identity_unresolved",
                    "scoring_team_missing_reason": "court_pair_unresolved",
                },
            ),
            _pair(
                2,
                first_identity_map_id=2,
                pair_key="p3",
                scoring_team="A",
                resolution_status="resolved",
            ),
        ],
        points=[
            _point(
                outcome_prediction_id=3,
                server_team=None,
                evidence_json={
                    "server_team_missing_reason": "scoring_team_unresolved",
                    "server_pair_assignment_id": 1,
                },
            )
        ],
    )
    identity_fact = _record(ledger, "player_identity", 1)
    pair_fact = _record(ledger, "court_pair", 1)
    team_fact = _record(ledger, "scoring_team", 1)
    server = _record(ledger, "point_server_team", 1)
    assert identity_fact.chain == "root" and identity_fact.hold_reason == "low_margin"
    assert pair_fact.blocking_dependencies == (identity_fact.id,)
    assert team_fact.blocking_dependencies == (pair_fact.id,)
    assert server.blocking_dependencies == (team_fact.id,)
    assert _record(ledger, "player_identity", 2).value == "p3"
    assert _record(ledger, "court_pair", 2).value == "p3"
    assert _record(ledger, "scoring_team", 2).value == "A"


def test_scoring_team_keeps_the_opposing_anchor_vote() -> None:
    left, right = ("p1",), ("p2",)
    resolution = resolve_teams(
        {(left, right)},
        (
            TeamAnchor(
                left, right, "A", {"serving_members": ["p1"], "server_team": "A"}
            ),
            TeamAnchor(
                right, left, "A", {"serving_members": ["p2"], "server_team": "A"}
            ),
        ),
    )
    ledger = _ledger(
        team_pair_assignments=[
            _pair(
                row_id,
                pair_key=members[0],
                evidence_json={
                    "global_player_ids": list(members),
                    "scoring_team_missing_reason": resolution.reason,
                    **resolution.evidence_for(members),
                },
            )
            for row_id, members in enumerate((left, right), 1)
        ]
    )
    for row_id in (1, 2):
        held = _record(ledger, "scoring_team", row_id)
        assert held.hold_reason == "conflicting_scoring_anchors"
        assert {candidate.value for candidate in held.candidates} == {"A", "B"}
        assert (
            held.prediction is None and held.prediction_missing_reason == "no_candidate"
        )


def test_pair_upgrade_keeps_the_active_ledger_assignment_in_statistics() -> None:
    assignments = [
        _pair(1, assignment_version=PREVIOUS_ASSIGNMENT_VERSION, pair_key="old"),
        _pair(2, assignment_version=ASSIGNMENT_VERSION, pair_key="current"),
    ]
    tables = {
        "clips": [_clip()],
        "team_pair_assignments": assignments,
        "player_identity_maps": [],
        "shot_attributions": [],
    }
    ledger = project_facts(tables, Scope(1, 1, 2))
    [pair_fact] = [row for row in ledger.records if row.kind == FactKind.COURT_PAIR]
    assert (pair_fact.source.row_id, pair_fact.value) == (2, "current")

    reading = StatisticsReading(read_view(ledger, ReadingMode.STRICT), ledger.records)
    [assignment] = AttributionReader(tables, reading).pairs[1]
    assert (assignment["id"], assignment["pair_key"]) == (2, "current")


def test_pair_hold_without_participant_evidence_does_not_cite_overlapping_tracks() -> (
    None
):
    frames = 12
    starts = (-3.0, 0.1, 4.0, 1.5)
    roots: NDArray[np.float32] = np.zeros((4, frames, 3), dtype=np.float32)
    roots[:, :, 1] = np.asarray(starts)[:, None]
    valid: NDArray[np.bool_] = np.ones((4, frames), dtype=bool)
    valid[2] = False
    ids = [None, None, None, "p4"]
    identities = [
        IdentitySpan(index, 11 + index, 0, frames, player, {})
        for index, player in enumerate(ids)
    ]
    [span] = stable_roster_spans(roots, valid, identities, fps=30.0, size=1)
    assert span.reason == "global_identity_unresolved"
    # S3 drops participant links in this stored row. The overlapping ID rows
    # include both the net-deadband track and the invalid track.
    ledger = _ledger(
        player_identity_maps=[
            _identity(1, end_frame=frames),
            _identity(2, end_frame=frames),
            _identity(3, end_frame=frames),
        ],
        team_pair_assignments=[
            _pair(
                1,
                start_frame=span.start,
                end_frame=span.end,
                evidence_json={"pair_missing_reason": span.reason},
            )
        ],
    )
    held = _record(ledger, "court_pair", 1)
    assert held.hold_reason == "global_identity_unresolved"
    assert held.chain == "root"
    assert held.blocking_dependencies == ()


def test_unknown_identity_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="identity source.*unknown_model"):
        _ledger(
            player_identity_maps=[
                _identity(1, evidence_json={"source": "unknown_model"})
            ]
        )


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"kind": "shot_whatever"}, "unknown fact kind"),
        (
            {"prediction": None, "prediction_missing_reason": "typo"},
            "unknown prediction missing reason",
        ),
    ],
)
def test_closed_fact_vocabularies_reject_unknown_values(
    fields: Row, error: str
) -> None:
    original = _record(
        _ledger(ball_events=[_event(status="uncertain")]), "contact_kind", 1
    )
    with pytest.raises(ValueError, match=error):
        replace(original, **fields)


def test_geometry_distinguishes_observed_estimated_uncertain_and_no_landing() -> None:
    base = {
        "id": 1,
        "ball_event_id": 1,
        "landing_result": "in",
        "landing_source_kind": "observed",
        "landing_missing_reason": None,
        "first_bounce_frame": 40,
        "first_bounce_time_s": 1.321,
        "profile_id": 5,
        "line_margin_m": 0.013,
        "landing_depth_m": 2.4,
        "contact_y_m": -9.0,
        "definition_version": "s4_geometry.v4",
        "bin_version": LEGACY_BIN_VERSION,
        "bins_json": {"landing_lane": "left"},
        "quality_json": {
            "line_call_nominal": "out_long",
            "line_call_candidates": ["in", "out_long"],
            "landing_region": "service_box",
            "contact_zone": {
                "version": "contact_zone.v1",
                "zone": None,
                "missing_reason": "contact_zone_boundary_spanned",
            },
        },
    }
    ledger = _ledger(
        ball_events=[_event(i, frame=20+i*30) for i in range(1, 6)],
        shot_geometry_features=[
            base,
            {**base, "id": 2, "ball_event_id": 2, "landing_source_kind": "estimated"},
            {**base, "id": 3, "ball_event_id": 3, "landing_result": "uncertain"},
            {
                **base,
                "id": 4, "ball_event_id": 4,
                "landing_result": "not_applicable",
                "landing_source_kind": None,
                "landing_missing_reason": "tracking_gap",
                "quality_json": {},
                "bins_json": {},
            },
            {
                **base,
                "id": 5, "ball_event_id": 5,
                "landing_result": "not_applicable",
                "landing_source_kind": None,
                "landing_missing_reason": "net_stopped",
                "quality_json": {},
                "bins_json": {},
            },
        ],
    )
    assert _record(ledger, "landing_result", 1).value == "in"
    estimate = _record(ledger, "landing_result", 2)
    assert estimate.hold_reason == "landing_estimated"
    assert (
        estimate.prediction is not None
        and estimate.prediction.source.kind == "geometry_estimated"
    )
    uncertain = _record(ledger, "landing_result", 3)
    assert uncertain.prediction is not None
    assert (uncertain.prediction.value, uncertain.prediction.margin) == (
        "out_long",
        0.013,
    )
    assert [candidate.value for candidate in uncertain.candidates] == ["out_long", "in"]
    missing = _record(ledger, "landing_result", 4)
    assert (
        missing.hold_reason == "tracking_gap"
        and missing.prediction_missing_reason == "no_candidate"
    )
    assert _record(ledger, "landing_depth", 4).blocking_dependencies == (missing.id,)
    assert _record(ledger, "landing_result", 5).exclusion_reason == "net_stopped"
    assert _record(ledger, "first_bounce", 3).value == {"frame": 40, "time_s": 1.321}
    assert _record(ledger, "first_bounce", 2).hold_reason == "landing_estimated"
    assert _record(ledger, "first_bounce", 5).exclusion_reason == "net_stopped"
    assert _record(ledger, "landing_lane", 1).value == "left"
    assert _record(ledger, "contact_zone", 1).prediction is not None
    zone = _record(ledger, "contact_zone", 1).prediction
    assert zone is not None and zone.value == "midcourt"


def _fact(value: Any = None, *candidates: Any, hold: str | None = None) -> Row:
    return {"confirmed": value, "candidates": list(candidates), "hold_reason": hold}


def test_fitted_zone_projects_all_boundary_candidates_without_a_prediction() -> None:
    row = _serve_landing(contact_zone={
        "version": "contact_zone.v2",
        "zone": None,
        "missing_reason": "contact_zone_boundary_spanned",
        "candidates": ["service_line", "midcourt"],
        "boundary_distance_m": 0.08,
    })
    row.update(definition_version=DEFINITION_VERSION, bin_version=BIN_VERSION)
    zone = _record(
        _ledger(ball_events=[_event()], shot_geometry_features=[row]), "contact_zone", row["id"],
    )
    assert zone.decision == "held" and zone.prediction is None
    assert zone.prediction_missing_reason == "ambiguous_saved_candidates"
    assert zone.hold_origin is not None
    assert zone.hold_origin.observations["contact_zone"]["boundary_distance_m"] == 0.08
    assert [(c.value, c.source.field) for c in zone.candidates] == [
        ("service_line", "quality_json/contact_zone/candidates"),
        ("midcourt", "quality_json/contact_zone/candidates"),
    ]


@pytest.mark.parametrize(("values", "checks"), [
    ((8.0, 0.125, 4.2), ["time_sigma_above_limit"]),
    ((25.0, 0.04, 2.0), ["velocity_change_below_limit"]),
    ((8.0, 0.125, 2.0), ["time_sigma_above_limit", "velocity_change_below_limit"]),
    ((0.0, None, None), ["zero_precision"]),
    (None, []),
], ids=["time_sigma", "velocity_change", "both", "zero_precision", "legacy"])
@pytest.mark.parametrize("version", FITTED_DEFINITION_VERSIONS)
def test_trajectory_timing_hold_requires_the_actual_comparison(
    values: tuple[float, float | None, float | None] | None, checks: list[str], version: str,
) -> None:
    reason = "trajectory_time_unresolved"
    fields = ("precision_per_s", "time_sigma_s", "normalized_velocity_change")
    row = _serve_landing(contact_zone={"version": "contact_zone.v2", "zone": None, "missing_reason": reason})
    row.update(definition_version=version, bin_version=BIN_VERSION)
    event = {"fit_missing_reason": reason, "fit": {"time_error_s": 0.042}}
    if values is not None:
        event["timing_comparison"] = dict(zip(fields, values, strict=True))
    row["quality_json"]["contact"] = event
    ledger = _ledger(ball_events=[_event()], shot_geometry_features=[row])
    hold = _record(ledger, "contact_zone", row["id"])
    assert hold.hold_reason == reason
    if values is not None:
        assert hold.hold_origin is not None
        assert hold.hold_origin.observations["contact"]["timing_comparison"] == event["timing_comparison"]
        assert hold.hold_origin.observations["timing_failed_checks"] == checks
        assert hold.hold_origin.thresholds["max_time_sigma_s"] == 0.070
        assert hold.hold_origin.thresholds["min_normalized_velocity_change"] == 3.0
    else:
        assert hold.hold_origin is None
        assert hold.hold_origin_missing_reason == "trajectory_timing_comparison_unavailable"


def test_ledger_rejects_mixed_s4_bins_and_duplicate_event_geometry() -> None:
    legacy = _serve_landing()
    latest = {**legacy, "id": 10, "definition_version": DEFINITION_VERSION, "bin_version": BIN_VERSION}
    with pytest.raises(ValueError, match="mixed bin versions"):
        _ledger(ball_events=[_event()], shot_geometry_features=[legacy, latest])
    with pytest.raises(ValueError, match="single current S4 profile"):
        _ledger(ball_events=[_event()], shot_geometry_features=[legacy, {**legacy, "id": 10}])


def test_ledger_ignores_unsupported_s4_geometry() -> None:
    row = {**_serve_landing(), "definition_version": "s4_geometry.v1", "landing_result": "in"}
    ledger = _ledger(ball_events=[_event()], shot_geometry_features=[row])
    assert not any(record.source.table == "shot_geometry_features" for record in ledger.records)


def _sequence_fixture(row_id: int = 7, point_id: int = 1, **facts: Row) -> Row:
    return {
        "id": row_id,
        "sequence_run_id": 3,
        "clip_id": 1,
        "point_id": point_id,
        "anchor_event_id": 1,
        "anchor_frame": 20,
        "evidence": {"same_point": True},
        "facts": facts,
        "attempts": {},
    }


def test_reviewed_opening_replaces_the_team_hold_only_within_the_point() -> None:
    label = {
        "id": 8, "clip_id": 1, "point_id": 1,
        "evidence_json": {"sequence_binding": {"projection_id": 7, "score": {"server_team": "A"}}},
    }
    projection = Projection({
        "clips": [_clip()], "points": [_point()],
        "ball_events": [_event(point_id=1, court_side=-1)],
        "match_sequence_points": [_sequence_fixture(server_side=_fact(-1), server_pair=_fact("home"))],
        "player_identity_maps": [_identity(1, global_player_id="one", resolution_status="resolved")],
        "team_pair_assignments": [_pair(
            1, court_side=-1, first_identity_map_id=1, pair_key="home",
            evidence_json={"scoring_team_missing_reason": "no_confirmed_scoring_anchor"},
        )],
    })
    project_pairs(projection, reviewed_labels=[label])
    ledger = FactLedger(Scope(1, 1, 2), tuple(projection.records.values()))
    teams = [row for row in ledger.records if row.kind == "scoring_team"]
    assert [(row.subject.frame, row.subject.end_frame, row.decision, row.value) for row in teams] == [
        (10, 20, "held", None), (20, 71, "confirmed", "A"), (71, 90, "held", None),
    ]
    assert opening_team_reading(read_view(ledger, ReadingMode.STRICT).records) == {1: {"home": ("A", 1)}}
    assert teams[1].source.kind == "reviewed_opening_serve"


@pytest.mark.parametrize(
    ("confidence", "source", "reviewed", "decision"),
    [
        ("high", "human_reviewed", True, "confirmed"),
        ("low", "human_reviewed", True, "held"),
        ("high", "ai_draft", True, "held"),
        ("high", "human_reviewed", False, "held"),
    ],
)
def test_reviewed_terminal_other_uses_the_statistics_gt_scope(
    confidence: str, source: str, reviewed: bool, decision: str,
) -> None:
    sha = "a" * 64
    policy = OutcomeGtPolicy.from_args(sha, ("human_reviewed",), "high")
    label = {
        "id": 11, "clip_id": 1, "point_id": 1, "terminal_frame": 63,
        "match_point_key": "physical-point", "confidence": confidence,
        "label_source_kind": source, "release_id": 3, "winner_team": "B",
        "winner_consistency": "consistent", "terminal_cause": "other",
        "undetermined_reason": None, "terminal_event_id": None,
        "evidence_json": {"sequence_binding": {"projection_id": 7}},
    }
    ledger = project_facts(
        {
            "clips": [_clip()], "points": [_point()],
            "ball_events": [_event(point_id=1)],
            "match_sequence_points": [_sequence_fixture()],
            "point_outcome_gt_releases": [{"id": 3, "gt_sha256": sha}],
            "point_outcome_gt_labels": [label],
        },
        Scope(1, 1, 2), reviewed=reviewed, outcome_gt=policy,
    )
    terminal = _record(ledger, "terminal_cause", 11, "point_outcome_gt_labels")
    assert terminal.decision == decision
    assert terminal.value == ("other" if decision == "confirmed" else None)


def test_continued_play_is_a_practical_prediction_and_manual_result_is_confirmed() -> None:
    events = [_event(row_id=i, frame=20 * i, subtype="forehand", point_id=1) for i in (1, 2)]
    projection = Projection({"clips": [_clip()], "points": [_point()], "ball_events": events})
    source_contacts = project_contacts(projection)
    contacts = tuple(
        Contact((ShotFacts(
            event, Attribution(), role="rally", immediate=result,
            immediate_route=route, evidence_event_ids=(2,) if result == "legal" else (),
        ),), 1, None, None)
        for event, result, route in zip(
            events, ("legal", "net_error"), (ConfirmationRoute.CONTINUED_PLAY, ConfirmationRoute.REVIEWED_TERMINAL),
            strict=True,
        )
    )
    project_shot_outcomes(projection, contacts, source_contacts)
    ledger = FactLedger(Scope(1, 1, 2), tuple(projection.records.values()))
    policy = FactPolicy("a" * 64, {}, {"ingest": None}, {
        ("shot_outcome", "outcome_dependent_confirmation", "continued_play"): None,
    })
    strict = read_view(ledger, ReadingMode.STRICT)
    practical = read_view(ledger, ReadingMode.PRACTICAL, policy)
    assert [row.value for row in strict.records if row.original.kind == "shot_outcome"] == ["net_error"]
    assert [
        (row.value, row.admission.adoption_basis)
        for row in practical.records if row.original.kind == "shot_outcome"
    ] == [("legal", "unverified_estimate"), ("net_error", "confirmed")]


@pytest.mark.parametrize("conflict", [False, True])
def test_scoring_team_uses_the_saved_first_server_assignment(conflict: bool) -> None:
    rows = [_sequence_fixture(server_pair=_fact("a-pair"), server_team=_fact("B"))]
    if conflict:
        rows.append(
            _sequence_fixture(8, 2, server_pair=_fact("a-pair"), server_team=_fact("A"))
        )
    ledger = _ledger(
        points=[_point(), _point(2, match_point_key="another-point")],
        ball_events=[_event(point_id=1)],
        match_sequence_points=rows,
        match_sequence_runs=[
            {"id": 3, "match_context_id": 2, "settings": {"opening": "first_server_a"}}
        ],
        team_pair_assignments=[
            _pair(
                row,
                pair_key=pair,
                evidence_json={
                    "scoring_team_missing_reason": "no_confirmed_scoring_anchor"
                },
            )
            for row, pair in enumerate(("a-pair", "other-pair"), start=1)
        ],
    )
    for row, team in ((1, "B"), (2, "A")):
        fact = _record(ledger, "scoring_team", row)
        assert fact.value is None and fact.decision == "held"
        if conflict:
            assert fact.prediction is None
            assert fact.prediction_missing_reason == "ambiguous_saved_candidates"
        else:
            assert fact.prediction is not None and fact.prediction.value == team
            assert (
                fact.prediction.source.table,
                fact.prediction.source.row_id,
                fact.prediction.source.kind,
            ) == ("match_sequence_points", 7, "match_sequence")


def _serve_landing(**quality: Any) -> Row:
    return {
        "id": 9,
        "ball_event_id": 1,
        "landing_result": "uncertain",
        "landing_source_kind": "observed",
        "landing_missing_reason": None,
        "first_bounce_frame": 42,
        "first_bounce_x_m": 2.0,
        "first_bounce_y_m": -4.0,
        "first_bounce_z_m": 0.04,
        "profile_id": 5,
        "line_margin_m": None,
        "landing_depth_m": 7.885,
        "definition_version": "s4_geometry.v4",
        "bin_version": LEGACY_BIN_VERSION,
        "bins_json": {},
        "quality_json": {
            "landing_region": "service_box",
            "hitter_court_side": 1,
            **quality,
        },
    }


@pytest.mark.parametrize(
    ("scenario", "number", "result", "provenance"),
    [
        ("sequence", 2, "fault", "match_sequence_points"),
        ("landing_only", 2, "fault", "shot_geometry_features"),
        ("conflicting_values", None, None, None),
        ("ambiguous_event", None, None, None),
        ("opening_mismatch", None, None, None),
    ],
)
def test_gt_serve_holds_use_only_unambiguous_evidence_from_the_same_ball_event(
    scenario: str, number: int | None, result: str | None, provenance: str | None
) -> None:
    conflicting = scenario == "conflicting_values"
    support = {
        "number": _fact(None, 1, 2) if conflicting else _fact(2),
        "result": _fact()
        if scenario == "landing_only"
        else _fact("in" if conflicting else "fault"),
    }
    first = _sequence_fixture()
    event_id = 2 if scenario == "opening_mismatch" else 1
    events = [_event(point_id=1)]
    if event_id == 2:
        events.append(_event(2, 50, point_id=1))
        first["attempts"]["e1"] = {
            "frame": 20,
            "same_point": True,
            "facts": {"number": _fact(1), "result": _fact("fault")},
        }
    first["attempts"][f"e{event_id}"] = {
        "frame": events[-1]["frame"],
        "same_point": True,
        "facts": support,
    }
    sequences = [first]
    if scenario == "ambiguous_event":
        other = _sequence_fixture(8, 2)
        other["attempts"] = first["attempts"]
        sequences.append(other)

    ledger = _ledger(
        points=[_point(), _point(2, match_point_key="other-point")],
        ball_events=events,
        match_sequence_points=sequences,
        shot_geometry_features=[_serve_landing(line_call_nominal="out_long")],
        point_outcome_gt_labels=[
            {
                "id": 11,
                "clip_id": 1,
                "point_id": 1,
                "terminal_frame": 63,
                "match_point_key": "physical-point",
                "confidence": "high",
                "label_source_kind": "human_reviewed",
                "release_id": 3,
                "winner_team": "B",
                "winner_consistency": "consistent",
                "terminal_cause": "net_error",
                "undetermined_reason": None,
                "terminal_event_id": None,
                "evidence_json": {
                    "sequence_binding": {
                        "projection_id": 7,
                        "point_id": 1,
                        "hold_reason": "sequence_opening_contact_mismatch"
                        if scenario == "opening_mismatch"
                        else None,
                    }
                },
            }
        ],
        point_outcome_gt_serve_attempts=[
            {
                "id": 12,
                "label_id": 11,
                "ball_event_id": event_id,
                "serve_number": None,
                "result": "unknown",
                "attempt_index": 1,
                "result_basis": "unknown",
                "replay_index": 0,
                "result_evidence_json": {
                    "reason": "terminal_gt_visual_serve_result_unknown"
                },
            }
        ],
    )
    for kind, expected, table in (
        ("serve_number", number, "match_sequence_points"),
        ("serve_result", result, provenance),
    ):
        held = _record(ledger, kind, 12, "point_outcome_gt_serve_attempts")
        assert held.decision == "held" and held.value is None
        if expected is None:
            assert held.prediction is None
            assert held.prediction_missing_reason == (
                "ambiguous_saved_candidates"
                if conflicting
                else "ambiguous_sequence_link"
            )
        else:
            assert held.prediction is not None
            assert (held.prediction.value, held.prediction.source.table) == (
                expected,
                table,
            )


@pytest.mark.parametrize(
    ("sides", "window", "expected", "reason"),
    [
        (("right",), "known", "in", None),
        (("left",), "known", "out_wide", None),
        (("right", "left"), "known", None, "ambiguous_saved_candidates"),
        (("right",), "crosses_line", None, "ambiguous_saved_candidates"),
        (("right",), "incomplete", None, "landing_inputs_missing"),
        (("right",), "legacy_multi_frame", None, "landing_inputs_missing"),
        (("right",), "legacy_single_frame", "in", None),
    ],
)
def test_landing_uses_the_diagonal_service_box_only_if_the_saved_side_is_unique(
    sides: tuple[str, ...], window: str, expected: str | None, reason: str | None
) -> None:
    sequence = _sequence_fixture(service_court=_fact(None, *sides))
    sequence["attempts"]["e1"] = {"frame": 20, "same_point": True, "facts": {}}
    evidence: Row = {
        "landing_context_reason": "service_box_side_unknown",
        "landing_window_fully_observed": window != "incomplete",
        "first_bounce_evidence": {
            "original_frame": 42,
            "fractional_frame": 42.0,
            "used_frames": [42],
            "position_source_kind": "observed",
            "frame_uncertainty": 0 if window == "legacy_single_frame" else 2,
        },
    }
    if not window.startswith("legacy"):
        evidence["service_box_line_call_candidates"] = {
            "right": ["in", "out_wide"] if window == "crosses_line" else ["in"],
            "left": ["out_wide"],
        }
    ledger = _ledger(
        points=[_point()],
        ball_events=[_event(point_id=1)],
        match_sequence_points=[sequence],
        court_net_profiles=[{"id": 5, **TENNIS_ITF_STANDARD.to_record()}],
        shot_geometry_features=[_serve_landing(**evidence)],
    )
    fact = _record(ledger, "landing_result", 9)
    assert fact.decision == "held" and fact.value is None
    if expected is None:
        assert fact.prediction is None and fact.prediction_missing_reason == reason
    else:
        assert fact.prediction is not None and fact.prediction.value == expected
        assert fact.prediction.source.field == "facts/service_court/candidates"
        assert fact.metadata is not None
        assert fact.metadata["service_box_prediction"]["landing_analysis_xyz_m"] == [
            -2,
            4,
            0.04,
        ]


@pytest.mark.parametrize("version", FITTED_DEFINITION_VERSIONS)
def test_fitted_landing_uses_the_diagonal_service_box_without_a_timing_window(version: str) -> None:
    sequence = _sequence_fixture(service_court=_fact(None, "right"))
    sequence["attempts"]["e1"] = {"frame": 20, "same_point": True, "facts": {}}
    row = _serve_landing(
        landing_context_reason="service_box_side_unknown",
        service_box_line_call_candidates={"right": ["in"], "left": ["out_wide"]},
    )
    row.update(definition_version=version, bin_version=BIN_VERSION)
    ledger = _ledger(
        points=[_point()],
        ball_events=[_event(point_id=1)],
        match_sequence_points=[sequence],
        court_net_profiles=[{"id": 5, **TENNIS_ITF_STANDARD.to_record()}],
        shot_geometry_features=[row],
    )
    fact = _record(ledger, "landing_result", 9)
    assert fact.prediction is not None and fact.prediction.value == "in"


def _serve_view(
    event: int,
    clip: int,
    time: float,
    number: int,
    result: str,
    replay: int = 0,
) -> ServeView:
    return ServeView(
        {
            "clip_id": clip,
            "point_id": clip,
            "ball_event_id": event,
            "serve_number": number,
            "replay_index": replay,
            "result": result,
            "source_kind": "derived_annotation_score",
            "fault_cause": "net_fault" if result == "fault" else None,
            "evidence_json": {
                "number_reason": "confirmed_start_and_transitions",
                "replay_reason": None,
                "result_reason": result,
            },
        },
        time,
        0.0,
        5.0,
        30.0,
    )


def _merged_serve_ledger(*views: ServeView) -> FactLedger:
    merged, _ = merge_serve_views(list(views))
    local_indexes: dict[int, int] = {}
    for row_id, row in enumerate(merged, 1):
        local = row["point_id"]
        row["id"] = row_id
        row["attempt_index"] = local_indexes.get(local, 0)
        local_indexes[local] = row["attempt_index"] + 1
    return _ledger(
        clips=[_clip(), _clip(2)],
        points=[_point(), _point(2, clip_id=2)],
        ball_events=[
            _event(
                view.row["ball_event_id"],
                round(view.source_time_s * 30),
                clip_id=view.row["clip_id"],
                point_id=view.row["point_id"],
            )
            for view in views
            if view.source_time_s is not None
        ],
        serve_attempts=merged,
    )


@pytest.mark.parametrize("later_clip", [1, 2], ids=["same_clip", "other_clip"])
def test_serve_number_follows_the_original_conflict_across_attempts_and_clips(
    later_clip: int,
) -> None:
    ledger = _merged_serve_ledger(
        _serve_view(5, 1, 0.5, 1, "fault"),
        _serve_view(10, 2, 0.51, 2, "let"),
        _serve_view(17, 1, 1.2, 2, "let"),
        _serve_view(21, later_clip, 1.8, 2, "in"),
    )
    original_number = _record(ledger, "serve_number", 1)
    original_result = _record(ledger, "serve_result", 1)
    assert original_number.chain == original_result.chain == "root"
    for row_id in (2, 3):
        later = _record(ledger, "serve_number", row_id)
        assert later.chain == "inherited"
        assert later.hold_reason == "conflicting_prior_serve_evidence"
        assert set(later.blocking_dependencies) == {
            original_number.id,
            original_result.id,
        }


def test_serve_keeps_conflicting_saved_overlap_candidates() -> None:
    ledger = _merged_serve_ledger(
        _serve_view(5, 1, 0.5, 1, "fault"),
        _serve_view(10, 2, 0.51, 2, "let"),
    )
    for kind, values in (("serve_number", {1, 2}), ("serve_result", {"fault", "let"})):
        held = _record(ledger, kind, 1)
        assert held.hold_reason == "overlapping_serve_evidence_conflict"
        assert {candidate.value for candidate in held.candidates} == values
        assert all(
            candidate.source.table == "serve_attempts"
            and candidate.source.row_id == 1
            and "overlapping_observations" in candidate.source.field
            for candidate in held.candidates
        )
        assert (
            held.prediction is None and held.prediction_missing_reason == "no_candidate"
        )


def test_serve_number_can_trace_a_replay_only_conflict() -> None:
    ledger = _merged_serve_ledger(
        _serve_view(5, 1, 0.5, 1, "let", replay=0),
        _serve_view(10, 2, 0.51, 1, "let", replay=1),
        _serve_view(17, 2, 1.2, 1, "in", replay=2),
    )
    assert _record(ledger, "serve_number", 1).value == 1
    assert _record(ledger, "serve_result", 1).value == "let"
    later = _record(ledger, "serve_number", 2)
    assert later.chain == "inherited"
    replay = _record(ledger, "serve_replay_index", 1)
    assert replay.chain == "root"
    assert {candidate.value for candidate in replay.candidates} == {0, 1}
    assert later.blocking_dependencies == (replay.id,)


@pytest.mark.parametrize("tied", [False, True], ids=["weighted", "tied"])
def test_sequence_predicts_from_the_weighted_path_and_keeps_a_prior_serve_hold(tied: bool) -> None:
    first, second = _event(point_id=1), _event(2, 50, point_id=1)
    sequence = {
        "id": 7,
        "sequence_run_id": 9,
        "clip_id": 1,
        "point_id": 1,
        "anchor_event_id": 1,
        "anchor_frame": 20,
        "evidence": {"same_point": True, "option_indices": [0, 1]},
        "facts": {
            "winner_team": _fact(None, "B", "A", hold="multiple_candidates"),
            "terminal_cause": _fact(None, "out_long", hold="point_or_value_unobserved"),
            "server_pair": _fact(hold="point_or_value_unobserved"),
            "server_player": _fact(hold="point_or_value_unobserved"),
        },
        "attempts": {
            "e1": {
                "frame": 20,
                "facts": {"number": _fact(1), "result": _fact()},
                "hold_reasons": ["serve_result_unobserved"],
            },
            "e2": {
                "frame": 50,
                "facts": {
                    "number": _fact(None, 1, 2, hold="multiple_candidates"),
                    "result": _fact("in"),
                },
            },
        },
    }
    stored = {
        "id": 10,
        "clip_id": 1,
        "point_id": 1,
        "ball_event_id": 1,
        "attempt_index": 0,
        "serve_number": 1,
        "result": "unknown",
        "replay_index": 0,
        "source_kind": "match_sequence",
        "evidence_json": {},
    }
    def transition(row_id: int, option: int, winner: str, player_cost: float) -> Row:
        return {
            "id": row_id, "sequence_run_id": 9, "option_id": option,
            "start_layer": 0, "stop_layer": 1, "before_state": 0, "after_state": 1,
            "facts": {"winner_team": winner},
            "evidence": {"cost": {
                "rejected": 0, "local": 0.0, "players": player_cost, "repairs": 0, "shared": [],
            }},
        }

    def option(row_id: int, index: int, number: int, local_reason: str) -> Row:
        return {
            "id": row_id, "sequence_run_id": 9, "option_index": index,
            "evidence": {
                "serves": [{"attempt": {"source_event_id": "e2", "serve_number": number}}],
                "local_outcome": {"winner_side": None, "hold_reason": local_reason},
            },
        }

    ledger = _ledger(
        points=[
            _point(
                winner_team=None,
                terminal_cause="unknown",
                score_source="match_sequence",
            )
        ],
        ball_events=[first, second],
        match_sequence_points=[sequence],
        serve_attempts=[stored],
        match_sequence_options=[
            option(9, 0, 1, "serve_restart_tracking_gap"), option(10, 1, 2, "no_decisive_contact")
        ],
        match_sequence_transitions=[
            transition(2, 9, "B", 0.0 if tied else 2.0), transition(3, 10, "A", 0.0)
        ],
    )
    winner = _record(ledger, "point_winner", 1)
    assert [item.value for item in winner.candidates] == ["B", "A"]
    assert winner.hold_origin is not None
    origin = winner.hold_origin
    assert origin.upstream_reason_codes == ("no_decisive_contact", "serve_restart_tracking_gap")
    assert origin.observations["local_winner_resolved"] is False
    assert [edge["winner_team"] for edge in origin.observations["transitions"]] == ["B", "A"]
    assert origin.observations["ranking"]["optimal_transition_ids"] == ([2, 3] if tied else [3])
    assert origin.prediction_selection is not None and origin.prediction_selection.tied is tied
    if tied:
        assert winner.prediction is None
    else:
        assert winner.prediction is not None and winner.prediction.value == "A"
        assert winner.prediction.source.table == "match_sequence_transitions"
        assert winner.prediction.source.row_id == 3
        assert winner.metadata is not None
        assert winner.metadata["prediction_path"]["weights"] == {"players": 0.5, "repairs": 2.0}
    cause = _record(ledger, "terminal_cause", 1)
    assert cause.prediction is not None and cause.prediction.value == "out_long"
    assert cause.prediction.source.table == "match_sequence_points"
    earlier = _record(ledger, "serve_result", 10)
    number = _record(ledger, "serve_number", 7)
    assert earlier.hold_reason == "serve_result_unobserved" and earlier.chain == "root"
    assert number.blocking_dependencies == (earlier.id,)
    assert number.hold_reason == "prior_serve_result_unresolved"
    if tied:
        assert number.prediction is None
    else:
        assert number.prediction is not None and number.prediction.value == 2
        assert number.prediction.source.table == "match_sequence_options"
    assert number.subject.event_id == 2
    assert _record(ledger, "serve_result", 7).value == "in"
    assert _record(ledger, "point_server_player", 7).blocking_dependencies == (
        _record(ledger, "point_server_pair", 7).id,
    )
    assert _record(ledger, "score_before", 1).value == {"points": [0, 1]}


def test_score_hold_traces_propagation_and_scene_points_follow_the_same_run() -> None:
    first, second = {"points": [1, 2]}, {"points": [2, 1]}
    scores = {
        "score_after": _fact(None, first, second, hold="multiple_candidates"),
        "winner_team": _fact("A"),
    }
    target = {
        "id": 7, "sequence_run_id": 9, "clip_id": 2, "point_id": None,
        "anchor_event_id": None, "anchor_frame": 11, "facts": scores, "attempts": {},
        "evidence": {"same_point": True, "option_indices": [0]},
    }
    prior = {**target, "id": 3, "clip_id": 1, "evidence": {"same_point": True}}
    next_other_run = {**target, "id": 8, "sequence_run_id": 99, "anchor_frame": 14}
    clips = [_clip(1, 5), _clip(2, 10)]
    transition = {
        "id": 2, "sequence_run_id": 9, "option_id": 9,
        "start_layer": 0, "stop_layer": 1, "before_state": 0, "after_state": 1,
        "facts": {"winner_team": "A", "score_after": second},
        "evidence": {"cost": {"rejected": 0, "local": 0, "players": 0, "repairs": 0, "shared": []}},
    }
    tables: dict[str, list[Row]] = {
        "clips": clips, "match_sequence_points": [next_other_run, target, prior],
        "match_sequence_options": [{
            "id": 9, "sequence_run_id": 9, "option_index": 0,
            "evidence": {"local_outcome": {"winner_side": -1, "hold_reason": None}},
        }],
        "match_sequence_transitions": [transition, {
            **transition, "id": 4, "before_state": 2, "after_state": 3,
            "facts": {"winner_team": "A", "score_after": first},
        }],
    }
    score = _record(_ledger(**tables), "score_after", 7)
    assert score.hold_origin is not None
    assert score.hold_origin.upstream_reason_codes == ("score_uncertainty_propagated",)
    assert score.hold_origin.observations["local_winner_resolved"] is True
    assert score.hold_origin.observations["sequence_propagated_only"] is True
    index = ScorePoints(tables)
    states = index.scenes({row["id"]: row for row in clips})
    assert index.key(score) == ("match_sequence_points", 7)
    key = score.hold_origin.observations["point_ref"]
    assert states[key]["previous_point_id"] == "match_sequence_points/3"
    assert states[key]["next_point_id"] is None
    assert states[key]["score_after"]["candidates"] == [first, second]
    assert states[key]["winner_team"]["confirmed"] == "A"


def test_auto_role_mapping_preserves_its_cause_independently_of_the_winner() -> None:
    point = _point(
        outcome_prediction_id=1, server_team=None, winner_team=None, terminal_cause="unknown",
        evidence_json={
            "hold_reason": "near_line",
            "server_side": 1, "server_frame": 20, "server_team_missing_reason": "court_pair_unresolved",
            "winner_team_missing_reason": "court_side_undecided",
            "score_reconstruction": {"transitions": []},
        },
    )
    ledger = _ledger(points=[point])
    server = _record(ledger, "point_server_team", 1)
    assert server.hold_reason == "court_pair_unresolved" and not server.blocking_dependencies
    assert server.hold_origin is not None
    assert server.hold_origin.stage == "court_side_to_team"
    assert server.hold_origin.observations["local_outcome"]["hold_reason"] == "near_line"
    audit, _ = summarize(ledger, {}, {"val": 1})
    assert {
        (row["kind"], row["upstream_reason_code"]) for row in audit["held_origin_groups"]
        if row["kind"] in ("point_server_team", "point_winner")
    } == {("point_server_team", "court_pair_unresolved"), ("point_winner", "near_line")}


def test_infeasible_sequence_keeps_the_explicit_rule_with_no_candidates() -> None:
    reason = "one_point_per_clip_infeasible"
    row = {
        "id": 1, "sequence_run_id": 1, "clip_id": 1, "point_id": None,
        "anchor_event_id": None, "anchor_frame": 0,
        "facts": {"score_after": _fact(hold=reason), "winner_pair": _fact(hold=reason)},
        "evidence": {"same_point": False, "hold_reason": reason, "option_indices": []},
        "attempts": {},
    }
    ledger = _ledger(match_sequence_points=[row])
    for kind in ("point_correspondence", "score_after", "point_winner_pair"):
        fact = _record(ledger, kind, 1)
        assert fact.hold_origin is not None
        assert fact.hold_origin.upstream_reason_codes == (reason,)


def test_refined_auto_holds_keep_the_windows_and_the_actual_point_cause() -> None:
    reason = "trajectory_residual_too_large"
    direct_gap = {"source_event_id": "e1", "start": 18, "stop": 23,
                  "reason": "trajectory_direct_observation_gap"}
    residual = {"source_event_id": "e2", "start": 45, "stop": 50, "reason": reason}
    guards = {"racket_window_requires_direct_views": True, "short_window_s": 0.1}
    windows = [direct_gap, residual]
    stream = {
        "id": 3, "producer": REFINED_SOURCE, "producer_version": "refinement-digest",
        "provenance_json": {"unconfirmed_refinement": windows,
                            "configuration": {"guards": guards}},
    }
    prediction = {
        "id": 1, "event_stream_id": 3, "estimator_version": "point-rule",
        "evidence_json": {"hold_reason": reason},
        "provenance_json": {"stream_producer": REFINED_SOURCE,
                            "stream_producer_version": stream["producer_version"],
                            "unconfirmed_refinement": windows},
    }
    point = _point(
        outcome_prediction_id=1, winner_team=None,
        evidence_json={"hold_reason": reason, "score_reconstruction": {"transitions": []}},
    )
    ledger = _ledger(
        points=[point], point_outcome_predictions=[prediction], event_streams=[stream],
        ball_events=[_event(event_stream_id=3, event_source="rule", status="probable")],
    )
    winner = _record(ledger, "point_winner", 1)
    assert winner.hold_origin is not None
    assert winner.hold_origin.upstream_reason_codes == (reason,)
    assert winner.hold_origin.observations["contact_refinement"] == {
        "producer": REFINED_SOURCE, "producer_version": "refinement-digest",
        "unconfirmed_windows": windows, "guards": guards,
    }
    contact = _record(ledger, "contact_kind", 1)
    assert contact.hold_origin is not None
    assert contact.hold_origin.observations["unconfirmed_contact_refinement"] == direct_gap


def test_interrupted_auto_score_links_to_the_saved_empty_clip() -> None:
    missing_reason = "point_inference_requires_rule_stream"
    gap = {**_clip(8, 2), "metadata_json": {
        "point_inference": {"boundaries": "observed", "points": 0, "missing_reason": missing_reason},
        "score_reconstruction": {"hold_reason": missing_reason, "transitions": []},
    }}
    repeated_gap = {**_clip(10, 14), "metadata_json": {
        "score_reconstruction": {"hold_reason": "score_chain_interrupted", "transitions": []},
    }}
    clips = [repeated_gap, _clip(1, 8), gap, _clip(2, 20)]
    points = [_point(i, clip_id=i, match_point_key=f"point-{i}",
                     score_before_json=None, score_after_json=None,
                     evidence_json={
                         "winner_side": -1, "hold_reason": None,
                         "score_reconstruction": {"hold_reason": "score_chain_interrupted", "transitions": []},
                     }) for i in (1, 2)]
    ledger = _ledger(clips=clips, points=points)
    for row_id in (1, 2):
        for kind in ("score_before", "score_after"):
            score = _record(ledger, kind, row_id)
            assert score.hold_origin is not None
            origin = score.hold_origin
            assert origin.observations["sequence_propagated_only"] is True
            assert origin.upstream_reason_codes == (missing_reason, "score_uncertainty_propagated")
            assert origin.observations["score_stop"] == {"point_ref": "clips/8", "hold_reason": missing_reason}
    scenes = ScorePoints({"clips": clips, "points": points}).scenes({row["id"]: row for row in clips})
    assert scenes["points/1"]["previous_point_id"] == "clips/8"
    stop = scenes["clips/8"]
    assert stop["entry_kind"] == "missing_point"
    assert stop["score_before"] == {"hold_reason": missing_reason, "confirmed": None, "candidates": []}
    assert stop["next_point_id"] == "points/1"
    assert scenes["points/2"]["previous_point_id"] == "clips/10"


@pytest.mark.parametrize("sequence_rules", ["bounded_single_point", "legacy"])
def test_score_scene_keeps_exclusive_openings_in_the_same_slot(sequence_rules: str) -> None:
    clips = [_clip(i, 10.0 * i) for i in (1, 2, 3)]
    rows: list[Row] = [
        {"id": index, "sequence_run_id": 5, "clip_id": clip_id, "anchor_frame": frame,
         "point_id": None, "facts": {}}
        for index, clip_id, frame in ((1, 1, 11), (2, 2, 7), (3, 2, 20), (4, 3, 1))
    ]
    scenes = ScorePoints({
        "clips": clips, "match_sequence_points": rows[::-1],
        "match_sequence_runs": [{"id": 5, "settings": {"sequence_rules": sequence_rules}}],
    }).scenes({row["id"]: row for row in clips})
    first, left, right, last = (f"match_sequence_points/{i}" for i in (1, 2, 3, 4))
    if sequence_rules == "legacy":
        assert scenes[left]["next_point_id"] == right
        assert scenes[left]["alternative_point_ids"] == []
    else:
        assert scenes[first]["next_point_ids"] == [left, right]
        assert scenes[first]["next_point_id"] is None
        assert scenes[last]["previous_point_ids"] == [left, right]
        for option, other in ((left, right), (right, left)):
            assert scenes[option]["alternative_point_ids"] == [other]
            assert scenes[option]["previous_point_ids"] == [first]
            assert scenes[option]["next_point_ids"] == [last]


@pytest.mark.parametrize(
    "terminal_event_id", [2, None], ids=["terminal_event", "end_frame_only"]
)
def test_terminal_cause_cites_terminal_contact_instead_of_the_opening_serve(
    terminal_event_id: int | None,
) -> None:
    ledger = _ledger(
        points=[_point(evidence_json={"terminal_ball_event_id": terminal_event_id})],
        ball_events=[
            _event(1, 20, point_id=1),
            _event(2, 64, point_id=1, kind="net", subtype="net_fault"),
        ],
        match_sequence_points=[
            {
                "id": 7,
                "sequence_run_id": 3,
                "clip_id": 1,
                "point_id": 1,
                "anchor_event_id": 1,
                "anchor_frame": 20,
                "evidence": {"same_point": True},
                "facts": {},
                "attempts": {},
            }
        ],
    )
    cause = _record(ledger, "terminal_cause", 1)
    assert cause.value == "net_error" and cause.subject.point_id == 1
    expected = (2, "e2", 64) if terminal_event_id is not None else (None, None, 70)
    assert (
        cause.subject.event_id,
        cause.subject.source_event_id,
        cause.subject.frame,
    ) == expected
    assert _record(ledger, "point_winner", 1).subject.event_id == 1


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        (
            {
                "cause_hold_reason": "out_direction_uncertain",
                "hold_reason": "less_specific",
            },
            "out_direction_uncertain",
        ),
        (
            {"hold_reason": "serve_not_observed", "cause_hold_reason": None},
            "serve_not_observed",
        ),
    ],
)
def test_auto_terminal_cause_preserves_the_saved_rule_hold(
    evidence: Row, expected: str
) -> None:
    ledger = _ledger(
        points=[
            _point(
                outcome_prediction_id=22,
                terminal_cause="unknown",
                terminal_cause_source="unknown",
                evidence_json=evidence,
            )
        ]
    )
    held = _record(ledger, "terminal_cause", 1)
    assert (
        held.hold_reason == expected
        and held.prediction_missing_reason == "no_candidate"
    )


def test_gt_and_reviewed_score_cite_separate_sources_and_keep_the_raw_hold() -> None:
    label = {
        "id": 1,
        "clip_id": 1,
        "point_id": 1,
        "terminal_frame": 66,
        "terminal_event_id": None,
        "winner_team": "B",
        "winner_consistency": "consistent",
        "match_point_key": "from-ledger",
        "terminal_cause": "other",
        "undetermined_reason": None,
        "release_id": 8,
        "confidence": "high",
        "label_source_kind": "human_reviewed",
        "evidence_json": {
            "sequence_binding": {
                "score": {
                    "winner_team": "B",
                    "server_team": "A",
                    "score_before": {"points": [2, 1]},
                    "score_after": {"points": [2, 2]},
                },
            }
        },
    }
    ledger = _ledger(
        points=[_point(winner_team=None)],
        point_outcome_gt_labels=[
            label,
            {
                **label,
                "id": 2,
                "release_id": 9,
                "terminal_cause": "unknown",
                "undetermined_reason": "The reviewing camera lost the ball.",
            },
        ],
        point_outcome_gt_releases=[
            {"id": 8, "gt_sha256": "a" * 64},
            {"id": 9, "gt_sha256": "b" * 64},
        ],
    )
    raw = _record(ledger, "point_winner", 1, "points")
    reviewed = _record(ledger, "point_winner", 1, "point_outcome_gt_labels")
    assert raw.decision == "held" and raw.prediction is None
    assert reviewed.value == "B" and reviewed.source.kind == "projects_json"
    assert (
        reviewed.subject.identity_key
        == raw.subject.identity_key
        == "match/2/point/from-ledger"
    )
    terminal = _record(ledger, "terminal_cause", 1, "point_outcome_gt_labels")
    assert (
        terminal.hold_reason == "terminal_cause_other"
        and terminal.source.kind == "outcome_gt"
    )
    assert terminal.prediction is not None and terminal.prediction.value == "other"
    unknown = _record(ledger, "terminal_cause", 2, "point_outcome_gt_labels")
    assert unknown.hold_reason == "gt_terminal_cause_undetermined"
    assert unknown.prediction_missing_reason == "no_candidate"


def test_unbound_sequence_keeps_the_attempt_and_explains_the_root() -> None:
    unbound = {
        "id": 7,
        "sequence_run_id": 9,
        "clip_id": 1,
        "point_id": None,
        "anchor_event_id": 1,
        "anchor_frame": 20,
        "evidence": {
            "same_point": False,
            "hold_reason": "point_correspondence_unresolved",
        },
        "facts": {
            "winner_team": _fact(None, "B", hold="point_correspondence_unresolved")
        },
        "attempts": {"e1": {"frame": 20, "facts": {"number": _fact(None, 1)}}},
    }
    ledger = _ledger(
        ball_events=[_event(in_point=False)], match_sequence_points=[unbound]
    )
    root = _record(ledger, "point_correspondence", 7)
    assert root.chain == "root" and root.prediction_missing_reason == "no_candidate"
    for kind, expected in (("point_winner", "B"), ("serve_number", 1)):
        record = _record(ledger, kind, 7)
        assert record.subject.point_id is None
        assert record.chain == "inherited" and record.blocking_dependencies == (
            root.id,
        )
        assert record.prediction is not None and record.prediction.value == expected


def test_auto_score_predicts_from_persisted_order_on_a_connected_path() -> None:
    def state(a: int, b: int) -> Row:
        return {
            "count": {"games": [0, 0], "points": [a, b]},
            "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0,
        }

    before = state(0, 0)
    ledger = _ledger(
        points=[
            _point(
                outcome_prediction_id=3,
                score_source=None,
                score_status="unknown",
                score_before_json=None,
                score_after_json=None,
                evidence_json={
                    "score_reconstruction": {
                        "transitions": [
                            {
                                "before": before,
                                "after": state(0, 1),
                                "winner": "B",
                                "server": "A",
                            },
                            {
                                "before": before,
                                "after": state(1, 0),
                                "winner": "A",
                                "server": "A",
                            },
                        ]
                    }
                },
            ),
            _point(
                2, start_frame=70, outcome_prediction_id=8, score_source=None,
                score_status="unknown", score_before_json=None, score_after_json=None,
                evidence_json={"score_reconstruction": {"transitions": [
                    {"before": state(1, 0), "after": state(2, 0), "winner": "A", "server": "A"},
                    {"before": state(0, 1), "after": state(0, 2), "winner": "B", "server": "A"},
                ]}},
            ),
        ],
    )
    winner = _record(ledger, "point_winner", 1)
    assert winner.value == "B" and winner.source.kind == "point_rule"
    previous = _record(ledger, "score_before", 1)
    assert previous.prediction is not None and previous.prediction.value == before["count"]
    after = _record(ledger, "score_after", 1)
    assert after.prediction is not None and after.prediction.value == state(0, 1)["count"]
    assert after.prediction.source.field.endswith("/transitions/0/after/count")
    next_score = _record(ledger, "score_after", 2)
    assert next_score.prediction is not None and next_score.prediction.value == state(0, 2)["count"]
    assert next_score.prediction.source.field.endswith("/transitions/1/after/count")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fault_weight", [0.2, 0.5], ids=["preferred-cause", "true-tie"])
def test_auto_held_candidates_follow_observation_support_not_storage(
    reverse: bool, fault_weight: float,
) -> None:
    def state(a: int, b: int) -> Row:
        return {
            "count": {"games": [0, 0], "points": [a, b]},
            "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0,
        }

    hypotheses = [
        {"winner_side": 1, "terminal_cause": "net_error", "weight": 0.5},
        {"winner_side": -1, "terminal_cause": "double_fault", "weight": fault_weight},
    ]
    before = state(0, 0)
    edges = [
        {"before": before, "after": state(1, 0), "server": "A", "winner": "A"},
        {"before": before, "after": state(0, 1), "server": "A", "winner": "B"},
    ]
    weights = [0.5, fault_weight]
    if reverse:
        hypotheses.reverse()
        edges.reverse()
        weights.reverse()
    ledger = _ledger(points=[_point(
        winner_team=None, score_status="unknown", score_source=None,
        score_before_json=None, score_after_json=None,
        outcome_prediction_id=3, terminal_cause="unknown", terminal_cause_source="unknown",
        evidence_json={
            "hold_reason": "near_line",
            "point_decision": {"hypotheses": hypotheses},
            "score_reconstruction": {"transitions": edges, "transition_weights": weights},
        },
    )])
    winner = _record(ledger, "point_winner", 1)
    cause = _record(ledger, "terminal_cause", 1)
    assert winner.value is None and cause.value is None
    assert {candidate.value for candidate in winner.candidates} == {"A", "B"}
    assert {candidate.value for candidate in cause.candidates} == {"net_error", "double_fault"}
    for fact in (winner, cause):
        assert fact.hold_origin is not None
        assert fact.hold_origin.upstream_reason_codes == ("near_line",)
        assert fact.hold_origin.prediction_selection is not None
        assert fact.hold_origin.prediction_selection.tied is (fault_weight == 0.5)
    if fault_weight == 0.5:
        assert winner.prediction is None and cause.prediction is None
    else:
        assert winner.prediction is not None and winner.prediction.value == "A"
        assert cause.prediction is not None and cause.prediction.value == "net_error"
        assert cause.prediction.source.kind == "point_rule"
        assert cause.prediction.source.field.endswith("/terminal_cause")


def test_overlap_keeps_distinct_rows_and_refuses_an_ambiguous_event_match() -> None:
    clips = [_clip(), _clip(2, 10.5)]
    points = [_point(), _point(2, clip_id=2)]
    events = [_event(1, 20, point_id=1), _event(2, 5, clip_id=2, point_id=2)]
    ledger = _ledger(clips=clips, points=points, ball_events=events)
    left, right = (_record(ledger, "contact_kind", row_id) for row_id in (1, 2))
    assert (
        left.id != right.id and left.subject.identity_key == right.subject.identity_key
    )
    assert (
        _record(ledger, "point_winner", 1).subject.identity_key
        == _record(ledger, "point_winner", 2).subject.identity_key
    )
    ledger = _ledger(
        clips=clips,
        points=points,
        ball_events=[*events, _event(3, 6, clip_id=2, point_id=2)],
    )
    assert (
        len(
            {_record(ledger, "contact_kind", i).subject.identity_key for i in (1, 2, 3)}
        )
        == 3
    )


def test_ledger_rejects_dangling_and_cyclic_references() -> None:
    ledger = _ledger(ball_events=[_event(status="uncertain")])
    first = _record(ledger, FactKind.CONTACT_KIND, 1)
    second = _record(ledger, FactKind.CONTACT_SUBTYPE, 1)
    with pytest.raises(ValueError, match="dependency is outside"):
        FactLedger(ledger.scope, (second,))
    with pytest.raises(ValueError, match="cycle"):
        FactLedger(ledger.scope, (replace(first, dependencies=(second.id,)), second))
