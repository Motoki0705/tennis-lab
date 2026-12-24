"""Reviewed players reach rebuilt tracks only through the detections both share."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tennis_scene.evaluation.identity_transfer import transfer_player_rows
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.player_identity_schema import validate_player_identity_rows

FRAMES = 20
PLAYERS = ["ann", "ben"]
Rows = tuple[int, int, int]


def _tracks(
    samples: dict[int, dict[int, Rows]], *, selected: tuple[int, ...] | None = None
) -> PoseTracks:
    """Build tracks from ``{track: {frame: detection row in each of three views}}``."""
    listed = sorted(
        (frame, track, rows)
        for track, frames in samples.items()
        for frame, rows in frames.items()
    )
    counts = np.bincount([frame for frame, _, _ in listed], minlength=FRAMES)
    rows = np.array([row for _, _, row in listed], np.int64)
    return cast(
        PoseTracks,
        SimpleNamespace(
            camera_ids=("cam0", "cam1", "cam2"),
            frame_offsets=np.r_[0, np.cumsum(counts)].astype(np.int64),
            track_ids=np.array([track for _, track, _ in listed], np.int64),
            source_rows=rows,
            observed=(rows >= 0).any(axis=1),
            selection=SimpleNamespace(
                selected_track_ids=tuple(samples) if selected is None else selected
            ),
        ),
    )


def _reviewed(*players: str | None) -> list[dict[str, Any]]:
    return [
        {
            "local_player_index": index,
            "player_track_id": index,
            "global_player_id": player,
            "frame_intervals": [],
            "status": "unresolved" if player is None else "accepted",
            "purity": "unknown" if player is None else "pure",
            "reason": "fixture",
        }
        for index, player in enumerate(players)
    ]


def _steady(row: int, frames: range = range(FRAMES)) -> dict[int, Rows]:
    # The three views list the same person in different rows.
    return {frame: (row, row + 2, 5 - row) for frame in frames}


def _transfer(
    previous: PoseTracks, rows: list[dict[str, Any]], rebuilt: PoseTracks
) -> tuple[list[dict[str, Any]], list[float]]:
    result, shares = transfer_player_rows(previous, rows, rebuilt, PLAYERS)
    validate_player_identity_rows(result, PLAYERS, frames=FRAMES, location="clip")
    return result, shares


def test_players_follow_their_detections_when_track_numbers_change() -> None:
    previous = _tracks({0: _steady(0), 1: _steady(1)})
    rebuilt = _tracks({3: _steady(1), 7: _steady(0)})
    rows, shares = _transfer(previous, _reviewed("ann", "ben"), rebuilt)
    assert [(row["player_track_id"], row["global_player_id"]) for row in rows] == [
        (3, "ben"),
        (7, "ann"),
    ]
    assert shares == [1, 1]


def test_one_view_grouped_with_another_player_does_not_rename_the_frame() -> None:
    previous = _tracks({0: _steady(0), 1: _steady(1)})
    crossing = _steady(0)
    crossing[5] = (1, 2, 5)  # The first view now shows ben, the other two still ann.
    rows, shares = _transfer(
        previous, _reviewed("ann", "ben"), _tracks({0: crossing})
    )
    assert (rows[0]["status"], rows[0]["global_player_id"]) == ("accepted", "ann")
    assert shares == [1]


def test_an_even_split_between_players_names_no_player() -> None:
    previous = _tracks({0: _steady(0), 1: _steady(1)})
    crossing = _steady(0)
    crossing[5] = (0, 3, -1)
    rows, shares = _transfer(
        previous, _reviewed("ann", "ben"), _tracks({0: crossing})
    )
    assert rows[0]["global_player_id"] == "ann"
    assert shares == [(FRAMES - 1) / FRAMES]


def test_a_track_that_changes_player_keeps_both_with_their_frames() -> None:
    previous = _tracks({0: _steady(0), 1: _steady(1)})
    switched = {**_steady(0, range(8)), **_steady(1, range(11, FRAMES))}
    rows, _ = _transfer(previous, _reviewed("ann", "ben"), _tracks({0: switched}))
    assert (rows[0]["status"], rows[0]["global_player_id"]) == ("mixed_track", None)
    assert rows[0]["frame_intervals"] == [
        {"start_frame": 0, "end_frame": 8, "global_player_id": "ann"},
        {"start_frame": 11, "end_frame": FRAMES, "global_player_id": "ben"},
    ]


def test_a_mixed_previous_track_names_only_its_reviewed_frames() -> None:
    reviewed = _reviewed("ann")
    reviewed[0] |= {
        "global_player_id": None,
        "status": "mixed_track",
        "purity": "mixed",
        "frame_intervals": [
            {"start_frame": 0, "end_frame": 10, "global_player_id": "ann"},
            {"start_frame": 10, "end_frame": FRAMES, "global_player_id": "ben"},
        ],
    }
    rebuilt = _tracks({0: _steady(0, range(10)), 1: _steady(0, range(10, FRAMES))})
    rows, _ = _transfer(_tracks({0: _steady(0)}), reviewed, rebuilt)
    assert [row["global_player_id"] for row in rows] == PLAYERS


@pytest.mark.parametrize(
    ("unreviewed", "status"), [(2, "accepted"), (3, "unresolved")]
)
def test_detections_without_a_review_lower_the_named_share(
    unreviewed: int, status: str
) -> None:
    known = range(FRAMES - unreviewed)
    previous = _tracks(
        {0: _steady(0, known), 1: _steady(0, range(FRAMES - unreviewed, FRAMES))},
        selected=(0,),
    )
    rows, shares = _transfer(
        previous, _reviewed("ann"), _tracks({0: _steady(0)})
    )
    assert rows[0]["status"] == status
    assert shares == [(FRAMES - unreviewed) / FRAMES]


def test_an_unresolved_previous_track_stays_unresolved() -> None:
    tracks = _tracks({0: _steady(0), 1: _steady(1)})
    rows, shares = _transfer(tracks, _reviewed("ann", None), tracks)
    assert [row["status"] for row in rows] == ["accepted", "unresolved"]
    assert shares == [1, 0]


def test_two_tracks_of_one_player_are_both_left_unresolved() -> None:
    previous = _tracks({0: _steady(0)})
    rebuilt = _tracks({0: _steady(0, range(10)), 1: _steady(0, range(10, FRAMES))})
    rows, _ = _transfer(previous, _reviewed("ann"), rebuilt)
    assert [row["reason"] for row in rows] == ["duplicate_gt_id_in_clip"] * 2


def test_other_timelines_are_rejected() -> None:
    tracks = _tracks({0: _steady(0)})
    shorter = SimpleNamespace(**{**vars(tracks), "frame_offsets": np.array([0, 1])})
    with pytest.raises(ValueError, match="another timeline"):
        transfer_player_rows(
            tracks, _reviewed("ann"), cast(PoseTracks, shorter), PLAYERS
        )
