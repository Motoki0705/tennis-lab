"""Source-row joins preserve the T2 P axis and withhold unsupported identities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.tennis_scene.player_identity.remap_tracking import (
    SelectedTrackRows,
    VisualReview,
    remap_clip,
)
from src.tennis_scene.player_identity_schema import PlayerIdentityRow

REGISTRY = ["player_01", "player_02", "player_03"]


def _tracks(ids: list[int], rows: Any, *, present: Any = None) -> SelectedTrackRows:
    source_rows = np.array(rows, dtype=np.int64)
    return SelectedTrackRows(
        ("cam0", "cam1"),
        np.array(ids, dtype=np.int32),
        source_rows,
        (source_rows >= 0).any(axis=1)
        if present is None
        else np.array(present, dtype=bool),
    )


def _row(p: int, track: int, gid: str) -> PlayerIdentityRow:
    return {
        "local_player_index": p,
        "player_track_id": track,
        "status": "accepted",
        "global_player_id": gid,
        "reason": "independent_4view_visual_gt",
        "purity": "pure",
        "frame_intervals": [],
    }


def _expand(audit: dict[str, Any]) -> list[tuple[str, str | None]]:
    return [
        (item["reason"], item["global_player_id"])
        for item in audit["frame_evidence"]
        for _ in range(item["start_frame"], item["end_frame"])
    ]


def test_transfer_follows_rows_when_new_p_axis_and_local_ids_change() -> None:
    old = _tracks([1, 9], [[[10, 14, 18], [31, 35, 39]], [[11, 15, 19], [32, 36, 40]]])
    new = _tracks(
        [4, 7],
        [[[11, 15, -1], [32, 36, -1]], [[10, 14, 18], [31, 35, 39]]],
        present=[[True, True, True], [True, True, True]],
    )
    result = remap_clip(
        new, old, [_row(0, 1, REGISTRY[0]), _row(1, 9, REGISTRY[1])], REGISTRY
    )
    assert [
        (p["player_track_id"], p["global_player_id"], p["status"])
        for p in result.per_player
    ] == [(4, REGISTRY[1], "accepted"), (7, REGISTRY[0], "accepted")]
    audit = result.audit_by_track[0]
    assert _expand(audit) == [
        ("matching_source_rows", REGISTRY[1]),
        ("matching_source_rows", REGISTRY[1]),
        ("tracking_gap", None),
    ]
    assert audit["frame_evidence"][0]["old_track_cameras"] == [[9, ["cam0", "cam1"]]]


def test_new_segment_and_inconsistent_view_assignments_stay_unresolved() -> None:
    old = _tracks(
        [1, 9],
        [[[10, 14, 18, 22], [31, 35, 39, 43]], [[11, 15, 19, 23], [32, 36, 40, 44]]],
    )
    new = _tracks([4], [[[10, 31, 18, 22], [31, 10, 99, 44]]])
    result = remap_clip(
        new, old, [_row(0, 1, REGISTRY[0]), _row(1, 9, REGISTRY[1])], REGISTRY
    )
    assert result.per_player[0]["status"] == "unresolved"
    audit = result.audit_by_track[0]
    assert _expand(audit) == [
        ("matching_source_rows", REGISTRY[0]),
        ("no_v5_overlap", None),
        ("partial_v5_overlap", None),
        ("conflicting_v5_gt_ids", None),
    ]
    assert audit["frame_evidence"][-1]["old_track_cameras"] == [
        [1, ["cam0"]],
        [9, ["cam1"]],
    ]
    assert audit["unknown_observed_intervals"] == [[1, 4]]


def test_mixed_old_gt_boundary_is_projected_to_the_new_track() -> None:
    old = _tracks([1], [[[10, 14, 18, 22], [31, 35, 39, 43]]])
    new = _tracks([4], [[[10, 14, 18, 22], [31, 35, 39, 43]]])
    mixed: PlayerIdentityRow = {
        **_row(0, 1, REGISTRY[0]),
        "status": "mixed_track",
        "global_player_id": None,
        "purity": "mixed",
        "frame_intervals": [
            {"start_frame": 0, "end_frame": 2, "global_player_id": REGISTRY[0]},
            {"start_frame": 2, "end_frame": 4, "global_player_id": REGISTRY[1]},
        ],
    }
    result = remap_clip(new, old, [mixed], REGISTRY)
    assert result.per_player == [
        {**mixed, "player_track_id": 4, "reason": "multiple_gt_ids"}
    ]
    assert _expand(result.audit_by_track[0]) == [
        ("matching_source_rows", REGISTRY[0]),
        ("matching_source_rows", REGISTRY[0]),
        ("matching_source_rows", REGISTRY[1]),
        ("matching_source_rows", REGISTRY[1]),
    ]


@pytest.mark.parametrize("simultaneous", [False, True])
def test_same_gt_on_two_tracks_never_promotes_either_to_accepted(
    simultaneous: bool,
) -> None:
    old = _tracks([1], [[[10, 14], [31, 35]]])
    new = _tracks(
        [4, 7],
        [[[10, -1], [-1, -1]], [[-1, -1], [31, -1] if simultaneous else [-1, 35]]],
    )
    result = remap_clip(new, old, [_row(0, 1, REGISTRY[0])], REGISTRY)
    assert result.duplicate_gt_ids == {REGISTRY[0]: [4, 7]}
    assert [row["reason"] for row in result.per_player] == [
        "duplicate_gt_id_in_clip"
    ] * 2
    assert [row["status"] for row in result.per_player] == ["unresolved"] * 2
    assert result.audit_by_track[0]["unknown_observed_intervals"] == (
        [[0, 1]] if simultaneous else []
    )


def test_visual_review_annotates_only_its_documented_frames() -> None:
    old = _tracks([1], [[[10, -1, -1], [31, -1, -1]]])
    new = _tracks([4], [[[10, 14, -1], [31, 35, -1]]])
    review = VisualReview(
        4, 1, 2, REGISTRY[0], "Four synchronized images show the red top"
    )
    old_gt = [_row(0, 1, REGISTRY[0])]
    result = remap_clip(new, old, old_gt, REGISTRY, visual_reviews=(review,))
    assert result.per_player[0]["status"] == "accepted"
    spans = result.audit_by_track[0]["frame_evidence"]
    assert spans[1]["kind"] == "visual_review"
    assert spans[1]["review_evidence"] == review.evidence
    assert spans[2]["reason"] == "outside_track"
    with pytest.raises(ValueError, match="Invalid or overlapping visual review"):
        remap_clip(new, old, old_gt, REGISTRY, visual_reviews=(review, review))
