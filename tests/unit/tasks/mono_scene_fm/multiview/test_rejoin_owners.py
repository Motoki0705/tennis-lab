"""Tracks of one player that a later match breaks, joined by who owned the detections."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.rejoin import frames_of, of_owners
from src.tennis_scene.multiview_tracking.schema import (
    PoseTracks,
    SampleEvent,
    TrackEnd,
)
from src.tennis_scene.multiview_tracking.selection import select_players

FPS, FRAMES = 60, 400
BREAK = 250  # the frame after which the match of the near player broke
# Tracks: the near player, the far one, and the part of the near player after BREAK.
NEAR, FAR, PART = 0, 1, 2
PLACES = np.array([(2.5, -12.0, 1.0), (0.0, 11.5, 1.0), (-3.4, -12.7, 1.0)])


def tracked(*seen: range) -> PoseTracks:
    """Track i is observed by both cameras in the frames ``seen[i]``.

    Every sample has its own detections: row i of either camera is sample i.
    """
    frame = np.concatenate([np.array(s) for s in seen])
    name: np.ndarray = np.repeat(np.arange(len(seen)), [len(s) for s in seen])
    order = np.lexsort((name, frame))
    frame, name = frame[order], name[order].astype(np.int64)
    count = len(frame)
    torso = PLACES[name].astype(np.float32)
    selection = select_players(
        frame, name, torso.astype(np.float64), num_frames=FRAMES, fps=FPS,
        players_per_side=1,
    )  # fmt: skip
    event: np.ndarray = np.full(count, SampleEvent.OBSERVED, np.uint8)
    event[np.unique(name, return_index=True)[1]] = SampleEvent.BORN
    none: np.ndarray = np.zeros(count, bool)
    return PoseTracks(
        camera_ids=("cam0", "cam1"),
        frame_offsets=np.searchsorted(frame, np.arange(FRAMES + 1)).astype(np.int64),
        track_ids=name,
        candidate_indices=np.arange(count),
        source_rows=np.tile(np.arange(count)[:, None], (1, 2)),
        positions_m=np.tile(torso[:, None], (1, 17, 1)),
        measured_joints=np.ones((count, 17), bool),
        predicted_joints=np.zeros((count, 17), bool),
        torso_m=torso,
        velocity_mps=np.zeros((count, 3), np.float32),
        velocity_valid=none,
        event=event,
        frame_competing=none,
        frame_gap=np.zeros(count, np.float32),
        frame_ambiguous=none,
        temporal_margin=np.full(count, -1, np.float32),
        id_ambiguous=none,
        end_frames=np.array([s.stop for s in seen]),
        end_reasons=np.full(len(seen), TrackEnd.CLIP_BOUNDARY, np.uint8),
        selection=selection,
    )


def owned(tracks: PoseTracks, nobody: tuple[int, range] | None) -> list[np.ndarray]:
    """[view][row] the player of every detection, but not of track and frames."""
    owner = np.where(tracks.track_ids == FAR, 1, 0)
    if nobody is not None:
        track, frames = nobody
        owner[(tracks.track_ids == track) & np.isin(frames_of(tracks), frames)] = -1
    return [owner, owner]


def rows_of(tracks: PoseTracks, track: int) -> np.ndarray:
    """[frame] the detection of the track, -1 without one."""
    rows: np.ndarray = np.full(FRAMES, -1)
    own = tracks.track_ids == track
    rows[frames_of(tracks)[own]] = tracks.source_rows[own, 0]
    return rows


@pytest.mark.parametrize("track", (NEAR, PART))
def test_boxes_of_nobody_do_not_keep_the_parts_of_a_player_apart(track: int) -> None:
    """One part grows over the break by boxes that the first match gave to nobody."""
    both = range(BREAK - 8, BREAK)
    tracks = tracked(range(BREAK), range(FRAMES), range(both.start, FRAMES))
    before = [rows_of(tracks, t) for t in (NEAR, FAR, PART)]
    result = of_owners(owned(tracks, (track, both)), FPS)(tracks, ())

    assert result.observed.all()
    begin = BREAK if track == PART else both.start  # of the detections of PART
    after = np.r_[before[NEAR][:begin], before[PART][begin:]]
    assert np.array_equal(rows_of(result, NEAR), after)
    assert np.array_equal(rows_of(result, FAR), before[FAR])
    near = result.selection.decisions[NEAR]
    assert near.observed_frames == near.court_frames == near.side_frames[0] == FRAMES
    # Every 3D candidate stays in a track. Those of nobody are left alone.
    assert np.array_equal(result.source_rows[:, 0], result.candidate_indices)
    assert np.flatnonzero(rows_of(result, PART) >= 0).tolist() == [*both]
    assert result.end_frames.tolist() == [FRAMES, FRAMES, both.stop]
    assert result.selection.selected_track_ids == (NEAR, FAR)


@pytest.mark.parametrize("nobody", (None, (PART, range(FRAMES))))
def test_another_person_at_the_same_time_is_not_joined(
    nobody: tuple[int, range] | None,
) -> None:
    """Two samples of the player at one time, or a track that is not the player's."""
    tracks = tracked(range(BREAK), range(FRAMES), range(BREAK - 8, FRAMES))
    assert of_owners(owned(tracks, nobody), FPS)(tracks, ()) is tracks


def test_parts_that_do_not_meet_are_joined_with_every_sample() -> None:
    tracks = tracked(range(BREAK), range(FRAMES), range(BREAK + 30, FRAMES))
    result = of_owners(owned(tracks, None), FPS)(tracks, ())
    assert result.observed.sum() == len(tracks.track_ids)
    assert len(result.end_frames) == 2
    assert (rows_of(result, NEAR)[BREAK : BREAK + 30] == -1).all()


@pytest.mark.parametrize("views", (0, 1, 2))
def test_only_a_sample_of_the_first_match_proves_a_player(views: int) -> None:
    """Boxes that were drawn for the player may all show somebody else.

    One sample of the part has detections of the first match, in some of the views.
    """
    tracks = tracked(range(BREAK), range(FRAMES), range(BREAK + 30, FRAMES))
    owners = owned(tracks, None)
    without, one = (
        owned(tracks, (PART, range(BREAK + 30, FRAMES - n)))[0] for n in (0, 1)
    )
    proof = [one if v < views else without for v in range(2)]
    result = of_owners(owners, FPS, proof)(tracks, ())
    assert (result is tracks) == (views < 2)
    if views == 2:
        assert result.observed.sum() == len(tracks.track_ids)
        assert len(result.end_frames) == 2
