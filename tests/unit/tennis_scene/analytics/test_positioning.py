"""Frame selection, court orientation and quality of reviewed position samples."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning import (
    PositionScene,
    clip_positions,
    position_coverage,
    position_zone,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_position_samples import position_cells
from tests.support.tennis_scene.analytics_statistics import MatchFixture


@pytest.mark.parametrize(
    ("y", "zone"),
    [
        (0.0, "net_to_service_line"),
        (-6.4, "service_line_to_baseline"),
        (11.884, "service_line_to_baseline"),
        (-11.885, "behind_baseline"),
    ],
)
def test_depth_zone_boundary_is_included_in_farther_zone(y: float, zone: str) -> None:
    assert position_zone(y) == zone


def test_four_player_slots_follow_s3_and_original_event_frames() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    point = fixture.point(
        clip,
        winner="B",
        end_frame=60,
        score_source="projects_json",
        evidence_json={SEQUENCE_BINDING: {"score": {"winner_team": "B"}}},
    )
    fixture.mappings(clip, a_side=1)
    identities = fixture.tables["player_identity_maps"]
    pairs = fixture.tables["team_pair_assignments"]
    for row in (*identities, *pairs):
        row["evidence_json"] = {"links_sha256": "a" * 64}
    serve = fixture.event(
        point, 12, "serve_overhead", 1, event_source="annotation", frame_uncertainty=1
    )
    hit = fixture.event(
        point, 31, "groundstroke_forehand", -1, event_source="annotation"
    )
    end = fixture.event(point, 60, "bounce", kind="bounce", event_source="annotation")
    [canonical] = statistics_input(fixture.tables).points
    canonical = replace(
        canonical,
        sequence={
            "id": 7,
            "facts": {"terminal_event_id": {"confirmed": end["source_event_id"]}},
        },
    )
    roots = np.broadcast_to(
        np.array([[2, 7, 1], [-3, 10, 1], [1, -12, 1], [3, -5, 1]], dtype=np.float32)[
            :, None
        ],
        (4, 120, 3),
    ).copy()
    roots[0, 11] = [2, 6, 1]
    observed: NDArray[np.bool_] = np.ones((4, 120), dtype=np.bool_)
    observed[3, 31] = False
    scene = PositionScene(
        np.array([11, 12, 21, 22], dtype=np.int32),
        roots,
        observed,
        observed.copy(),
        (~observed).astype(np.uint8),
    )
    result = list(
        clip_positions(canonical, scene, [serve, hit, end], identities, pairs)
    )
    assert [(row["phase"], row["frame"]) for row in result[::4]] == [
        ("serve_contact", 12),
        ("shot_contact", 31),
        ("point_end", 60),
    ]
    assert len(result) == 12
    a1, a2, b1, b2 = result[:4]
    assert [(row["x"], row["y"], row["outcome"]) for row in (a1, a2, b1, b2)] == [
        (-2, -7, "lost"),
        (3, -10, "lost"),
        (-1, 12, "won"),
        (-3, 5, "won"),
    ]
    assert a1["evidence_json"]["identity"]["id"] == str(identities[0]["id"])
    assert a1["evidence_json"]["pair"]["id"] == str(pairs[0]["id"])
    assert a1["quality_json"]["timing_spread_m"] == pytest.approx(1)
    assert (
        a1["zone"] is None and a1["zone_missing_reason"] == "timing_window_crosses_zone"
    )
    assert result[7]["quality_json"]["observed"] is False
    assert (
        result[7]["x"] is None and result[7]["missing_reason"] == "player_not_observed"
    )

    identities[0]["end_frame"] = 31
    repeated = list(
        clip_positions(canonical, scene, [serve, hit, end], identities, pairs)
    )
    assert repeated[4]["local_track_id"] == 11
    assert repeated[4]["player_id"] is None
    assert (
        repeated[4]["y"] is None
        and repeated[4]["missing_reason"] == "identity_map_unresolved"
    )


def test_missing_end_keeps_four_rows_without_sampling_the_clip_tail() -> None:
    fixture = MatchFixture()
    fixture.point(fixture.clip(), end_frame=None, score_source="match_sequence")
    [point] = statistics_input(fixture.tables).points
    scene = PositionScene(
        np.arange(4, dtype=np.int32),
        np.zeros((4, 0, 3), dtype=np.float32),
        np.empty((4, 0), dtype=np.bool_),
        np.empty((4, 0), dtype=np.bool_),
        np.empty((4, 0), dtype=np.uint8),
    )
    rows = list(clip_positions(point, scene, [], [], []))
    end = [row for row in rows if row["phase"] == "point_end"]
    assert [row["slot"] for row in end] == [0, 1, 2, 3]
    assert all(row["frame"] is row["winner_side"] is None for row in end)
    assert {row["missing_reason"] for row in end} == {"point_end_unresolved"}


def test_position_zone_share_counts_unresolved_slots_without_assigning_the_rows() -> None:
    first: list[Row] = [
        {
            "id": n, "clip_id": 1, "point_id": 11, "event_id": None, "phase": "point_end",
            "side": None, "player_id": None, "winner_side": "A", "outcome": None, "x": None,
            "zone": None, "zone_missing_reason": "point_end_unresolved",
            "missing_reason": "point_end_unresolved", "outcome_missing_reason": "point_end_unresolved",
        }
        for n in range(1, 5)
    ]
    second = [
        {
            **row, "id": n, "clip_id": 2, "point_id": 12, "event_id": 101,
            "side": side, "player_id": player_id, "zone": zone, "x": 1 if zone else None,
            "outcome": None if side is None else "won" if side == "A" else "lost",
            "missing_reason": "pair_assignment_unresolved" if side is None else None,
            "zone_missing_reason": "pair_assignment_unresolved" if side is None else None,
            "outcome_missing_reason": "pair_assignment_unresolved" if side is None else None,
        }
        for row, n, side, player_id, zone in zip(
            first, range(5, 9), ("A", "B", "B", None),
            ("a1", "b1", "b2", None),
            ("net_to_service_line", "behind_baseline", "net_to_service_line", None),
            strict=True,
        )
    ]
    held_winner = [
        {
            **row, "id": n, "clip_id": 3, "point_id": 13, "event_id": 102,
            "winner_side": None, "outcome": None, "outcome_missing_reason": "confirmed_winner_unavailable",
        }
        for row, n in zip(second, range(9, 13), strict=True)
    ]
    rows = [*first, *second, *held_winner]
    cells = {
        (cell.record.subject_id, cell.record.filters["outcome"]): cell
        for cell in position_cells(rows, {"mode": REVIEWED_SEQUENCE}, ("a1", "a2", "b1", "b2"))
        if cell.record.filters["phase"] == "point_end"
        and cell.record.filters["zone"] == "net_to_service_line"
    }
    won, lost = cells["A", "won"], cells["B", "lost"]
    assert (won.record.candidate_count, won.record.denominator, won.record.numerator) == (4, 1, 1)
    assert (lost.record.candidate_count, lost.record.denominator, lost.record.numerator) == (4, 2, 1)
    assert won.record.source_ids["denominator_player_position_ids"] == [5]
    assert lost.record.source_ids["denominator_player_position_ids"] == [6, 7]
    assert won.unknown_by_reason == {"player_side_unresolved": 3}
    assert lost.unknown_by_reason == {"player_side_unresolved": 2}
    assert cells["A", "lost"].record.candidate_count == cells["B", "won"].record.candidate_count == 0
    assert cells["b1", "lost"].record.value == 0
    assert cells["b2", "lost"].record.value == 1
    assert cells["b2", "lost"].record.source_ids["denominator_player_position_ids"] == [7]
    assert cells["a2", "won"].record.value is None
    assert cells["a2", "won"].unknown_by_reason == {"position_player_unresolved": 2}
    asymmetric = {
        cell.record.filters["outcome"]: cell
        for cell in position_cells(second, {"mode": REVIEWED_SEQUENCE}, ("a2",))
        if cell.record.subject_id == "a2" and cell.record.filters["phase"] == "point_end"
        and cell.record.filters["zone"] == "net_to_service_line"
    }
    assert asymmetric["won"].unknown_by_reason == {"position_player_unresolved": 1}
    assert asymmetric["lost"].unknown_by_reason == {}
    for outcome, candidates in (("won", 1), ("lost", 0)):
        record = asymmetric[outcome].record
        assert (record.candidate_count, record.unknown_count) == (candidates, candidates)
        practical = record.practical_estimate
        assert practical is not None and (practical.candidate_count, practical.unknown_count) == (candidates, candidates)
    assert position_coverage(rows)["unassigned_by_reason"] == {
        "pair_assignment_unresolved": 2, "point_end_unresolved": 4,
    }


def _reviewed_scene() -> tuple[MatchFixture, PositionScene]:
    fixture = MatchFixture()
    clip = fixture.clip()
    point = fixture.point(
        clip,
        end_frame=None,
        score_source="projects_json",
        evidence_json={SEQUENCE_BINDING: {"score": {"winner_team": "A"}}},
    )
    fixture.mappings(clip)
    for table in ("player_identity_maps", "team_pair_assignments"):
        for row in fixture.tables[table]:
            row["evidence_json"] = {"links_sha256": "a" * 64}
    fixture.event(
        point, 10, "serve_overhead", -1, event_source="annotation", frame_uncertainty=2
    )
    roots: NDArray[np.float32] = np.zeros((4, 120, 3), dtype=np.float32)
    roots[:, :, 1] = np.array([-4, -8, 13, 9])[:, None]
    return fixture, PositionScene(
        np.array([11, 12, 21, 22], dtype=np.int32),
        roots,
        np.ones((4, 120), dtype=np.bool_),
        np.ones((4, 120), dtype=np.bool_),
        np.zeros((4, 120), dtype=np.uint8),
    )


def _samples(
    fixture: MatchFixture, scene: PositionScene, *, label: Row | None = None,
    pairs: list[Row] | None = None,
) -> list[Row]:
    [point] = statistics_input(fixture.tables).points
    return [
        {**row, "id": i}
        for i, row in enumerate(
            clip_positions(
                point, scene, fixture.tables["ball_events"], fixture.tables["player_identity_maps"],
                pairs if pairs is not None else fixture.tables["team_pair_assignments"],
                outcome_label=label,
            ),
            start=101,
        )
    ]


def _net_cells(
    rows: list[Row], *, best: bool, inactive: dict[tuple[int, str], EstimatedInput] | None = None,
) -> dict[str, Cell]:
    scope: Row = {"mode": REVIEWED_SEQUENCE, "input_policy": {"best_estimate": best}}
    return {
        cell.record.subject_id: cell
        for cell in position_cells(rows, scope, ("A1", "A2", "B1", "B2"), inactive_contacts=inactive)
        if cell.record.filters["phase"] == rows[0]["phase"]
        and cell.record.filters["zone"] == "net_to_service_line"
        and cell.record.filters["outcome"] == ("won" if cell.record.subject_id.startswith("A") else "lost")
    }


def _inputs(cell: Cell) -> list[Row]:
    evidence = cell.record.filters["confirmation_evidence"]
    records: list[Row] = evidence["estimated_inputs"]
    assert evidence["estimated_input_count"] == len(records)
    return records


@pytest.mark.parametrize("reason", [
    "timing_window_crosses_zone", "timing_window_outside_clip", "timing_window_position_missing",
])
def test_best_uses_valid_annotated_zone_for_timing_holds(reason: str) -> None:
    fixture, scene = _reviewed_scene()
    if reason == "timing_window_crosses_zone":
        scene.positions[0, 8, 1] = -7
    elif reason == "timing_window_outside_clip":
        fixture.tables["ball_events"][0]["frame"] = 0
    else:
        scene.valid[0, 9] = False
    rows = _samples(fixture, scene)[:4]
    best = _net_cells(rows, best=True)
    assert best["A"].record.value == 0.5 and best["A1"].record.value == 1
    [estimate] = _inputs(best["A1"])
    assert estimate == {
        "table": "player_position_samples", "row_id": 101, "field": "zone", "reason": reason,
        "rule": "zone_at_annotated_frame", "value": "net_to_service_line",
    }
    assert estimate in _inputs(best["A"])
    strict = _net_cells(rows, best=False)["A1"]
    assert strict.unknown_by_reason == {reason: 1} and _inputs(strict) == []
    assert rows[0]["zone"] is None


def test_zone_estimates_respect_the_identity_and_valid_window_frames() -> None:
    fixture, scene = _reviewed_scene()
    fixture.tables["player_identity_maps"][0]["start_frame"] = 9
    scene.valid[1:, 8:13] = False
    scene.observed[2, 10] = False
    scene.valid[1, [8, 12]] = True
    scene.positions[1, [8, 12], 1] = [-7, -5]  # Contradictory zones.
    scene.valid[2, 12] = True
    scene.positions[2, 12, 1] = 5  # The invalid centre frame would say behind baseline.
    rows = _samples(fixture, scene)[:4]
    best = _net_cells(rows, best=True)
    assert best["A1"].unknown_by_reason == {"timing_window_crosses_identity_or_pair": 1}
    assert best["A2"].unknown_by_reason == {"body_position_invalid": 1}
    assert best["B2"].unknown_by_reason == {"body_position_invalid": 1}  # Valid only outside.
    assert all(not _inputs(best[player]) for player in ("A1", "A2", "B2"))
    assert best["B1"].record.value == 1 and best["B"].record.denominator == 1
    [estimate] = _inputs(best["B"])
    assert estimate == {
        "table": "player_position_samples", "row_id": 103, "field": "zone",
        "reason": "player_not_observed", "rule": "zone_from_valid_window_frames",
        "value": "net_to_service_line",
    }
    assert rows[2]["estimation_support"]["window"]["valid_frames"] == [12]
    assert _net_cells(rows, best=False)["B1"].unknown_by_reason == {"player_not_observed": 1}


def _pair_gap(fixture: MatchFixture) -> list[Row]:
    pairs = fixture.tables["team_pair_assignments"]
    return [
        *({**pair, "end_frame": 6} for pair in pairs),
        {
            **pairs[0], "id": 30, "start_frame": 6, "end_frame": 12, "court_side": None,
            "first_identity_map_id": None, "second_identity_map_id": None, "pair_key": None,
            "scoring_team": None, "resolution_status": "unresolved",
        },
        *({**pair, "id": 40 + pair["id"], "start_frame": 12} for pair in pairs),
    ]


@pytest.mark.parametrize("both", [False, True])
def test_pair_gap_cites_nearest_complete_interval_and_keeps_missing_zones(both: bool) -> None:
    fixture, scene = _reviewed_scene()
    scene.valid[0, 10] = False
    scene.valid[3, 8:13] = False
    scene.observed[3, 10] = False
    pairs = _pair_gap(fixture)
    rows = _samples(fixture, scene, pairs=pairs if both else pairs[:3])[:4]
    best = _net_cells(rows, best=True)
    assert best["A"].record.value == 0.5
    assert best["B"].record.denominator == 1
    assert best["B2"].unknown_by_reason == best["B"].unknown_by_reason == {"player_not_observed": 1}
    assert {item["rule"] for item in _inputs(best["B2"])} == {"nearest_complete_pair_interval_in_clip"}
    expected = {
        "table": "team_pair_assignments", "row_id": 41 if both else 1, "field": "pair_key",
        "reason": "pair_assignment_unresolved", "rule": "nearest_complete_pair_interval_in_clip",
        "value": "pair-A",
    }
    assert expected in _inputs(best["A1"]) and expected in _inputs(best["A"])
    [excluded] = [
        cell for cell in position_cells(rows, {"input_policy": {"best_estimate": True}}, ("A1",))
        if cell.record.subject_id == "A1" and cell.record.filters["phase"] == "serve_contact"
        and cell.record.filters["outcome"] == "lost" and cell.record.filters["zone"] == "net_to_service_line"
    ]
    assert excluded.record.candidate_count == 0 and _inputs(excluded) == [expected]
    assert {item["rule"] for item in _inputs(best["A"])} == {
        "zone_from_valid_window_frames", "zone_at_annotated_frame", "nearest_complete_pair_interval_in_clip",
    }
    strict = _net_cells(rows, best=False)
    assert strict["A"].unknown_by_reason == {"player_side_unresolved": 2}
    assert strict["A1"].unknown_by_reason == {"pair_assignment_unresolved": 1}
    assert all(row["side"] is row["x"] is None for row in rows)


@pytest.mark.parametrize("conflict", ["key", "ends", "duplicate", "unresolved", "another_clip", "incomplete", "roster"])
def test_pair_gap_refuses_disagreement_or_insufficient_evidence(conflict: str) -> None:
    fixture, scene = _reviewed_scene()
    pairs = _pair_gap(fixture)
    if conflict == "key":
        pairs[3]["pair_key"] = "different"
    elif conflict == "ends":
        pairs[3]["court_side"], pairs[4]["court_side"] = 1, -1
    elif conflict == "duplicate":
        fixture.tables["player_identity_maps"][0]["global_player_id"] = "A2"
    elif conflict == "unresolved":
        fixture.tables["player_identity_maps"][0]["resolution_status"] = "unresolved"
    elif conflict == "another_clip":
        for pair in pairs:
            if pair["pair_key"] is not None:
                pair["clip_id"] = 99
    elif conflict == "roster":
        pairs[2]["evidence_json"] = {"pair_missing_reason": "conflicting_match_rosters"}
    else:
        pairs = pairs[1:4]
    rows = _samples(fixture, scene, pairs=pairs)[:4]
    best = _net_cells(rows, best=True)
    assert best["A"].unknown_by_reason == {"player_side_unresolved": 2}
    assert all(not _inputs(cell) for cell in best.values())


@pytest.mark.parametrize("source", ["ai_draft", "human_reviewed", "human_corrected"])
def test_end_estimate_uses_only_the_last_adopted_in_point_annotation(source: str) -> None:
    fixture, scene = _reviewed_scene()
    point = fixture.tables["points"][0]
    end = fixture.event(point, 50, "bounce", kind="bounce", event_source="annotation", frame_uncertainty=1)
    other_events: list[Row] = [
        {"in_point": False}, {"adopted": False}, {"point_id": 99}, {"event_source": "model"},
        {"provenance_json": {"annotation_in_point": False}},
    ]
    for frame, overrides in enumerate(other_events, 51):
        fixture.event(point, frame, "bounce", kind="bounce", **{"event_source": "annotation", **overrides})
    scene.positions[0, 49, 1] = -8
    label = {
        "label_source_kind": source, "terminal_event_id": end["id"] if source != "ai_draft" else None,
        "deciding_contact_event_id": fixture.tables["ball_events"][0]["id"],
    }
    rows = _samples(fixture, scene, label=label)[4:]
    best = _net_cells(rows, best=True)
    assert best["A"].record.value == 0.5 and best["B"].record.denominator == 2
    assert best["A1"].record.value == 1
    assert _inputs(best["B1"]) == [{
        "table": "ball_events", "row_id": end["id"], "field": "point_end_event",
        "reason": "point_end_unresolved", "rule": "last_adopted_in_point_event", "value": end["id"],
    }]
    assert {item["rule"] for item in _inputs(best["A1"])} == {
        "last_adopted_in_point_event", "zone_at_annotated_frame",
    }
    assert all(row["frame"] is row["event_id"] is row["player_id"] is None for row in rows)
    strict = _net_cells(rows, best=False)
    assert strict["A1"].unknown_by_reason == {"position_player_unresolved": 1}
    assert strict["B"].unknown_by_reason == {"player_side_unresolved": 2}


def test_uncited_end_uses_annotation_for_positions_only_despite_disputed_decision() -> None:
    fixture, scene = _reviewed_scene()
    point = fixture.tables["points"][0]
    last = fixture.event(point, 50, "bounce", kind="bounce", event_source="annotation")
    outside = fixture.event(point, 60, "volley_forehand", event_source="annotation", in_point=False)
    label = {
        "label_source_kind": "human_corrected", "confidence": "low", "terminal_event_id": None,
        "deciding_contact_event_id": outside["id"], "winner_consistency": "conflict",
    }
    rows = _samples(fixture, scene, label=label)[-4:]
    assert all(row["frame"] is None and row["missing_reason"] == "point_end_unresolved" for row in rows)
    assert _net_cells(rows, best=False)["A"].unknown_by_reason == {"player_side_unresolved": 2}
    best = _net_cells(rows, best=True)
    assert best["A"].record.denominator == 2 and best["A1"].record.value == 1
    assert _inputs(best["A1"])[0]["row_id"] == last["id"]
    assert point["end_frame"] is None and label["deciding_contact_event_id"] == outside["id"]


def test_different_human_end_remains_held_even_at_low_confidence() -> None:
    fixture, scene = _reviewed_scene()
    label = {
        "label_source_kind": "human_corrected", "confidence": "low", "terminal_event_id": 2,
        "deciding_contact_event_id": fixture.tables["ball_events"][0]["id"],
    }
    rows = _samples(fixture, scene, label=label)[4:]
    best = _net_cells(rows, best=True)
    assert best["A1"].unknown_by_reason == {"position_player_unresolved": 1}
    assert best["A"].unknown_by_reason == {"player_side_unresolved": 2}
    assert all(not _inputs(cell) for cell in best.values())


@pytest.mark.parametrize("deciding", ["earlier", "missing", "bounce", "last"])
def test_reviewed_end_requires_the_last_eligible_contact(deciding: str) -> None:
    fixture, scene = _reviewed_scene()
    point = fixture.tables["points"][0]
    first = fixture.event(point, 20, "volley_forehand", 1, event_source="annotation")
    last = fixture.event(point, 30, "volley_backhand", -1, event_source="annotation")
    end = fixture.event(point, 40, "bounce", kind="bounce", event_source="annotation")
    label = {
        "label_source_kind": "human_corrected", "terminal_event_id": end["id"],
        "deciding_contact_event_id": {"earlier": first["id"], "missing": None,
                                      "bounce": end["id"], "last": last["id"]}[deciding],
    }
    rows = _samples(fixture, scene, label=label)[-4:]
    best = _net_cells(rows, best=True)
    if deciding == "last":
        assert best["A"].record.denominator == 2 and best["B1"].record.denominator == 1
        assert _inputs(best["A"])[0]["row_id"] == end["id"]
    else:
        assert best["A"].unknown_by_reason == {"player_side_unresolved": 2}
        assert best["B1"].unknown_by_reason == {"position_player_unresolved": 1}
        assert all(not _inputs(cell) for cell in best.values())


@pytest.mark.parametrize("hold", [
    "outcome_gt_terminal_winner_conflict", "outcome_gt_winner_end_conflict",
    "sequence_terminal_cause_conflict", "human_review_conflict", "raw_winner_conflict",
])
def test_terminal_conflict_blocks_end_but_keeps_the_ledger_winner(hold: str) -> None:
    fixture, scene = _reviewed_scene()
    point = fixture.tables["points"][0]
    end = fixture.event(point, 40, "bounce", kind="bounce", event_source="annotation")
    binding = point["evidence_json"][SEQUENCE_BINDING]
    binding["terminal_hold_reason"] = None if hold == "raw_winner_conflict" else hold
    label = {
        "label_source_kind": "human_reviewed", "terminal_event_id": end["id"],
        "deciding_contact_event_id": fixture.tables["ball_events"][0]["id"],
        "winner_consistency": "conflict" if hold == "raw_winner_conflict" else "consistent",
        "evidence_json": {SEQUENCE_BINDING: binding},
    }
    rows = _samples(fixture, scene, label=label)
    assert _net_cells(rows[:4], best=True)["A"].record.denominator == 2
    best = _net_cells(rows[-4:], best=True)
    assert best["A"].record.candidate_count == 2 and best["A"].record.denominator == 0
    assert best["B1"].unknown_by_reason == {"position_player_unresolved": 1}
    assert all(not _inputs(cell) for cell in best.values())


@pytest.mark.parametrize("inactive_frame", [10, 50])
def test_inactive_contact_or_end_cannot_supply_position_estimates(inactive_frame: int) -> None:
    fixture, scene = _reviewed_scene()
    point = fixture.tables["points"][0]
    serve = fixture.tables["ball_events"][0]
    end = fixture.event(point, 50, "bounce", kind="bounce", event_source="annotation")
    fixture.tables["clips"][0]["metadata_json"]["inactive_ball_intervals"] = [
        [0, 10], [inactive_frame, inactive_frame + 1],
    ]
    label = {
        "label_source_kind": "human_reviewed", "terminal_event_id": end["id"],
        "deciding_contact_event_id": serve["id"],
    }
    scene.valid[0, 10] = False
    rows = _samples(fixture, scene, pairs=_pair_gap(fixture), label=label)
    data = statistics_input(fixture.tables, input_policy=InputPolicy.for_mode("gt", best_estimate=True))
    outside = data.inactive_contacts
    proof = [{
        "table": "clips", "row_id": 1, "field": "inactive_ball_intervals/1", "reason": "no_active_ball",
        "rule": "outside_play_no_contact", "value": [inactive_frame, inactive_frame + 1],
    }]
    contact = _net_cells(rows[:4], best=True, inactive=outside)
    if inactive_frame == 10:
        for cell in contact.values():
            assert cell.record.candidate_count == 0 and _inputs(cell) == proof
    else:
        assert contact["A"].record.denominator == 2
        assert {item["rule"] for item in _inputs(contact["A"])} == {
            "nearest_complete_pair_interval_in_clip", "zone_from_valid_window_frames", "zone_at_annotated_frame",
        }
    for cell in _net_cells(rows[4:], best=True, inactive=outside).values():
        assert cell.record.denominator == 0 and cell.record.unknown_count == cell.record.candidate_count > 0
        assert _inputs(cell) == proof
    strict = _net_cells(rows[:4], best=False, inactive=outside)
    assert strict["A"].unknown_by_reason == {"player_side_unresolved": 2} and not _inputs(strict["A"])


def test_estimated_end_reports_the_unresolved_pair_even_if_the_position_is_invalid() -> None:
    fixture, scene = _reviewed_scene()
    pairs = _pair_gap(fixture)
    pairs[3]["court_side"], pairs[4]["court_side"] = 1, -1
    scene.valid[0, 10] = False
    rows = _samples(fixture, scene, pairs=pairs)[-4:]
    best = _net_cells(rows, best=True)
    for player in ("A1", "B2"):
        assert best[player].unknown_by_reason == {"pair_assignment_unresolved": 1}
        assert [item["rule"] for item in _inputs(best[player])] == ["last_adopted_in_point_event"]
    assert best["A"].unknown_by_reason == {"player_side_unresolved": 2}
    assert rows[0]["outcome_missing_reason"] == "point_end_unresolved"
    assert _net_cells(rows, best=False)["A1"].unknown_by_reason == {"position_player_unresolved": 1}


def test_estimated_end_traces_the_exclusion_of_a_fifth_match_player() -> None:
    fixture, scene = _reviewed_scene()
    rows = _samples(fixture, scene)[-4:]
    for best in (False, True):
        scope: Row = {"mode": REVIEWED_SEQUENCE, "input_policy": {"best_estimate": best}}
        cells = [
            cell for cell in position_cells(rows, scope, ("A1", "A2", "B1", "B2", "other"))
            if cell.record.subject_id == "other" and cell.record.filters["phase"] == "point_end"
        ]
        assert len(cells) == 6
        for cell in cells:
            if best:
                assert cell.record.candidate_count == 0
                [evidence] = _inputs(cell)
                assert evidence["rule"] == "last_adopted_in_point_event" and evidence["row_id"] == 1
            else:
                assert cell.unknown_by_reason == {"position_player_unresolved": 1} and not _inputs(cell)
