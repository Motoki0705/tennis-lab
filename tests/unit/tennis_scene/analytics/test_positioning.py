"""Frame selection, court orientation and quality of reviewed position samples."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.positioning import (
    PositionScene,
    clip_positions,
    position_zone,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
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
