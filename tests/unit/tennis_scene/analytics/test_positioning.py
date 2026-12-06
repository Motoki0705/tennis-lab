"""Frame selection, court orientation and quality of reviewed position samples."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.positioning import (
    PositionScene,
    clip_positions,
    position_coverage,
    position_zone,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics import _position_cells
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import statistics_input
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
        for cell in _position_cells(rows, {"mode": REVIEWED_SEQUENCE}, ("a1", "a2", "b1", "b2"))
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
        for cell in _position_cells(second, {"mode": REVIEWED_SEQUENCE}, ("a2",))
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
