"""A player who leaves the pictures for longer than the tracking links."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from src.tasks.mono_scene_fm.multiview.players import (
    PER_SIDE,
    Views,
    identify,
    locate,
)
from src.tasks.mono_scene_fm.multiview.rejoin import joining
from src.tasks.mono_scene_fm.multiview.source import FPS
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from tests.support.tasks.mono_scene_fm.two_players import DELAY, joints, observations

FRAMES, BACK = 300, 175
FIRST = 65  # frames of the near player before the gap, less than a quarter of the clip
TIMES = np.arange(FRAMES) + DELAY[:, None]
Seen = Callable[[int, np.ndarray], np.ndarray]


def clip(seen: Seen, stranger: tuple[int, int] | None = None) -> Views:
    """The near player has the detections ``seen(view, frames)``.

    ``stranger`` stands on the near side in the frames between the two numbers.
    """
    views = observations(missing=(-1, -1), frames=FRAMES, speed=0.5)
    detections, poses = [], []
    for v, (found, pose) in enumerate(zip(views.detections, views.poses, strict=True)):
        frames: np.ndarray = np.repeat(np.arange(FRAMES), 2)
        near = np.arange(2 * FRAMES) == 2 * frames + frames % 2
        keep = ~near | seen(v, frames)
        boxes, points = found.boxes_xyxy[keep], pose.keypoints[keep]
        frames = frames[keep]
        if stranger is not None:
            here = np.arange(*stranger)
            body = joints(np.full(1, 2.5 * FPS / 5.0))[0, 0] + (4.0, -1.5, 0)
            uv = views.cameras[v].project(body)[0].astype(np.float32)
            box = np.r_[uv.min(0) - 8, uv.max(0) + 8]
            boxes = np.r_[boxes, np.tile(box, (len(here), 1))]
            person = np.c_[uv, np.full(17, 0.9, np.float32)]
            points = np.r_[points, np.tile(person, (len(here), 1, 1))]
            frames = np.r_[frames, here]
            order = np.argsort(frames, kind="stable")
            boxes, points, frames = boxes[order], points[order], frames[order]
        offsets: np.ndarray = np.searchsorted(frames, np.arange(FRAMES + 1)).astype(
            np.int64
        )
        rows = np.arange(len(frames))
        score: np.ndarray = np.full(len(frames), 0.9, np.float32)
        detections.append(replace(
            found, frame_offsets=offsets, boxes_xyxy=boxes, confidence=score,
            source_rows=rows,
        ))  # fmt: skip
        poses.append(replace(
            pose, frame_offsets=offsets, source_rows=rows, keypoints=points
        ))  # fmt: skip
    return replace(views, detections=tuple(detections), poses=tuple(poses))


def one_camera(v: int, frames: np.ndarray) -> np.ndarray:
    return (frames < FIRST) | (frames >= BACK) | (v == 2)


def nobody(v: int, frames: np.ndarray) -> np.ndarray:
    return (frames < FIRST) | (frames >= BACK)


def found(views: Views) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Frames of cam0 in which the near player has detections, and the record."""
    record: list[dict[str, Any]] = []
    rows = identify(views, TIMES, PER_SIDE, joining(record, FPS))
    assert rows.shape == (2, 3, FRAMES)
    return rows[0, 0] >= 0, record


def test_the_lost_part_comes_back_where_a_camera_leads_over() -> None:
    views = clip(one_camera)
    before = identify(views, TIMES, PER_SIDE)[0, 0] >= 0
    assert not before[:FIRST].any() and before[BACK + 2 : -2].all()
    after, (entry,) = found(views)
    assert after[2 : FIRST - 2].all() and np.array_equal(after[BACK:], before[BACK:])
    assert entry["joined"]
    assert (entry["reason"], entry["cameras"]) == ("bridged", ["cam2"])

    # The 3D joints are there too, and nothing is invented in the gap.
    rows = identify(views, TIMES, PER_SIDE, joining([], FPS))
    result = locate(views, rows, TIMES, PER_SIDE, fills=None, continued=True)
    near = result.order[0]
    valid = result.people.skeleton.valid[near]
    assert valid[2 : FIRST - 2].all() and not valid[FIRST + 2 : BACK - 2].any()
    truth = joints(np.arange(FRAMES), 0.5)[:, 0]
    error = np.linalg.norm(result.people.skeleton.positions[near] - truth, axis=-1)
    assert error[valid].max() < 0.02
    assert not result.people.interpolated_joints[near].any()


def test_the_part_stays_when_the_way_is_hidden_later() -> None:
    """Boxes that are drawn next to the player end the way of the first match."""
    views = clip(one_camera)
    rows = identify(views, TIMES, PER_SIDE, joining([], FPS))
    way = views.detections[2]
    boxes = way.boxes_xyxy.copy()
    frames: np.ndarray = np.repeat(np.arange(FRAMES), np.diff(way.frame_offsets))
    boxes[(frames >= 100) & (frames < 120)] += 300
    hidden = replace(
        views, detections=(*views.detections[:2], replace(way, boxes_xyxy=boxes))
    )
    after, (entry,) = found(hidden)
    assert not entry["joined"] and not after[:FIRST].any()
    for continued in (False, True):
        result = locate(hidden, rows, TIMES, PER_SIDE, fills=None, continued=continued)
        valid = result.people.skeleton.valid[result.order[0]]
        assert valid[2 : FIRST - 2].all() == continued
        assert (result.rows[0, 0, :FIRST] >= 0).all() == continued
        assert valid[BACK + 2 : -2].all()


def test_a_part_that_no_camera_leads_to_is_only_listed() -> None:
    """Even the only person on that side may be somebody else."""
    after, (entry,) = found(clip(nobody))
    assert not after[:FIRST].any() and not entry["joined"]
    assert entry["reason"] == "no camera leads over"
    assert (entry["side"], entry["frames"]) == (-1, [0, FIRST - 1])


def test_the_camera_that_leads_over_tells_the_player_from_a_stranger() -> None:
    after, record = found(clip(one_camera, stranger=(210, 270)))
    assert after[2 : FIRST - 2].all()
    assert [r["reason"] for r in record if r["joined"]] == ["bridged"]


def test_a_box_that_jumps_leads_nowhere() -> None:
    """cam2 loses the player for longer than a few frames."""

    def blinks(v: int, frames: np.ndarray) -> np.ndarray:
        return one_camera(v, frames) & ~((frames >= 100) & (frames < 110) & (v == 2))

    after, (entry,) = found(clip(blinks))
    assert entry["reason"] == "no camera leads over" and not after[10]


def test_a_player_behind_the_court_is_still_on_that_side() -> None:
    """The selection counts a quarter of the lost frames as off the court."""
    record: list[dict[str, Any]] = []

    def join(tracks: PoseTracks, detections: Any) -> PoseTracks:
        decisions = list(tracks.selection.decisions)
        ((lost, old),) = [
            (i, d) for i, d in enumerate(decisions) if d.reason != "selected"
        ]
        near = old.side_frames[0] * 3 // 4
        decisions[lost] = replace(
            old, court_frames=near, side_frames=(near, 0), alley_frames=0
        )
        selection = replace(tracks.selection, decisions=tuple(decisions))
        return joining(record, FPS)(replace(tracks, selection=selection), detections)

    rows = identify(clip(one_camera), TIMES, PER_SIDE, join)
    (entry,) = record
    assert entry["joined"] and entry["side"] == -1 and rows[0, 0, 10] >= 0
