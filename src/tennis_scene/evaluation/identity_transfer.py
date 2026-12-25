"""Name rebuilt tracks by the reviewed players of the detections that support them.

Rebuilding a match groups the same saved person detections into new tracks. The
review names the previous tracks, so each detection row of a reviewed track still
tells which player it shows. A new track gets its players from those rows only;
positions, appearance and automatic identities are not used.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_tracking.schema import PoseTracks

# Occlusions and restarts leave some frames without a reviewed detection.
MIN_NAMED_SHARE = 0.9
UNNAMED = -1


def _frames(tracks: PoseTracks) -> NDArray[np.int64]:
    lengths = np.diff(tracks.frame_offsets)
    frames: NDArray[np.int64] = np.repeat(np.arange(len(lengths)), lengths)
    return frames


def _reviewed_samples(
    tracks: PoseTracks, rows: Sequence[dict[str, Any]], registry: Sequence[str]
) -> NDArray[np.int64]:
    """Return each sample's registry index, or UNNAMED where the review has none."""
    named: NDArray[np.int64] = np.full(len(tracks.track_ids), UNNAMED, np.int64)
    frames = _frames(tracks)
    for row in rows:
        own = tracks.track_ids == row["player_track_id"]
        if row["global_player_id"] is not None:
            named[own] = registry.index(row["global_player_id"])
        for interval in row["frame_intervals"]:
            inside = (frames >= interval["start_frame"]) & (frames < interval["end_frame"])
            named[own & inside] = registry.index(interval["global_player_id"])
    return named


def _named_by_detections(
    previous: PoseTracks, reviewed: NDArray[np.int64], rebuilt: PoseTracks, players: int
) -> NDArray[np.int64]:
    """Name a rebuilt sample when most of its supporting detections show one player."""
    size = 1 + max(int(t.source_rows.max(initial=0)) for t in (previous, rebuilt))
    views = previous.source_rows.shape[1]

    def keys(tracks: PoseTracks) -> NDArray[np.int64]:
        cells = _frames(tracks)[:, None] * views + np.arange(views)
        joined: NDArray[np.int64] = cells * size + tracks.source_rows
        return joined

    used = previous.source_rows >= 0
    known = keys(previous)[used]
    order = np.argsort(known)
    known = known[order]
    if (np.diff(known) == 0).any():
        raise ValueError("One detection supports two previous tracks")
    owners = np.broadcast_to(reviewed[:, None], used.shape)[used][order]
    present = rebuilt.source_rows >= 0
    wanted = keys(rebuilt)
    at = np.searchsorted(known, wanted).clip(max=max(len(known) - 1, 0))
    found = present & (known[at] == wanted) if len(known) else np.zeros_like(present)
    player = np.where(found, owners[at] if len(known) else UNNAMED, UNNAMED)
    votes = np.stack([(player == index).sum(axis=1) for index in range(players)], axis=1)
    majority = votes.max(axis=1) * 2 > present.sum(axis=1)
    return np.where(majority, votes.argmax(axis=1), UNNAMED)


def _runs(
    frames: NDArray[np.int64], named: NDArray[np.int64], registry: Sequence[str]
) -> list[dict[str, Any]]:
    starts = np.r_[0, np.flatnonzero(np.diff(named)) + 1]
    return [
        {
            "start_frame": int(frames[start]),
            "end_frame": int(frames[stop - 1]) + 1,
            "global_player_id": registry[named[start]],
        }
        for start, stop in zip(starts, np.r_[starts[1:], len(named)], strict=True)
    ]


def transfer_player_rows(
    previous: PoseTracks,
    rows: Sequence[dict[str, Any]],
    rebuilt: PoseTracks,
    registry: Sequence[str],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Return the player rows of the rebuilt tracks and the named share of each.

    ``rows`` are the reviewed player rows of ``previous``. Both track sets must
    group the same detections, so that a frame, view and row mean one person box.
    """
    if (
        previous.camera_ids != rebuilt.camera_ids
        or len(previous.frame_offsets) != len(rebuilt.frame_offsets)
    ):
        raise ValueError("Rebuilt tracks have another timeline or other cameras")
    reviewed = _reviewed_samples(previous, rows, registry)
    names = _named_by_detections(previous, reviewed, rebuilt, len(registry))
    frames = _frames(rebuilt)
    result: list[dict[str, Any]] = []
    shares: list[float] = []
    for index, track in enumerate(rebuilt.selection.selected_track_ids):
        own = (rebuilt.track_ids == track) & rebuilt.observed
        named = own & (names != UNNAMED)
        shares.append(float(named.sum() / max(own.sum(), 1)))
        row: dict[str, Any] = {
            "local_player_index": index,
            "player_track_id": track,
            "global_player_id": None,
            "frame_intervals": [],
            "status": "unresolved",
            "purity": "unknown",
            "reason": "unverified_observed_frames",
        }
        players = np.unique(names[named])
        if len(players) > 1:
            row |= {
                "status": "mixed_track",
                "purity": "mixed",
                "reason": "multiple_gt_ids",
                "frame_intervals": _runs(frames[named], names[named], registry),
            }
        elif shares[-1] >= MIN_NAMED_SHARE:
            row |= {
                "status": "accepted",
                "purity": "pure",
                "reason": "reviewed_detections_name_one_player",
                "global_player_id": registry[players[0]],
            }
        result.append(row)
    accepted = Counter(row["global_player_id"] for row in result)
    for row in result:
        if row["global_player_id"] is not None and accepted[row["global_player_id"]] > 1:
            row |= {
                "status": "unresolved",
                "purity": "unknown",
                "reason": "duplicate_gt_id_in_clip",
                "global_player_id": None,
            }
    return result, shares
