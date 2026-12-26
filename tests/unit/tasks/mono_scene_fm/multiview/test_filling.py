"""Skeletons added where one camera alone gives none."""

from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.filling import (
    DRAWN_VERSION,
    Drawn,
    DrawnFiles,
    Source,
    complete,
    extend,
    moved,
    origin,
)
from src.tasks.mono_scene_fm.multiview.handedness import OTHER, TORSO, Rule
from src.tasks.mono_scene_fm.multiview.players import Views
from src.tasks.mono_scene_fm.multiview.pose_scores import VITPOSE_H
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.io import save_json
from tests.unit.tasks.mono_scene_fm.multiview.test_handedness import (
    TIMES,
    cameras,
    observed,
    player,
)

RULE = Rule(min_score=0.25)
NO_SHIFT: np.ndarray = np.zeros((3, TIMES), np.int64)


def views_of(points: np.ndarray) -> Views:
    """One detection per view and frame, of player 0. ``points`` [view,time,17,3]."""
    count = points.shape[1]
    rows: np.ndarray = np.arange(count, dtype=np.int64)
    detections, poses, videos = [], [], []
    for camera, keypoints in zip(cameras(), points, strict=True):
        low, high = keypoints[..., :2].min(1) - 5, keypoints[..., :2].max(1) + 5
        name, offsets = camera.camera_id, np.arange(count + 1)
        detections.append(
            PersonDetectionOutput(
                name,
                offsets,
                np.concatenate((low, high), 1).astype(np.float32),
                np.full(count, 0.9, np.float32),
                rows,
            )
        )
        poses.append(
            PersonPoseFeaturesOutput(
                name, offsets, rows, keypoints.astype(np.float32), VITPOSE_H, "2" * 64
            )
        )
        videos.append(
            SourceVideo(name, Path(f"{name}.mp4"), "0" * 64, count, 59.94, 1920, 1080)
        )
    source = ClipSource("video_001-clip_000", tuple(videos))
    return Views(source, cameras(), tuple(detections), tuple(poses))


def everybody() -> np.ndarray:
    """[player,view,frame] with player 0 in every view and player 1 in none."""
    rows: np.ndarray = np.full((2, 3, TIMES), -1, np.int64)
    rows[0] = np.arange(TIMES)
    return rows


def drawn(points: np.ndarray, view: int, frames: list[int]) -> Drawn:
    count = len(frames)
    at: np.ndarray = np.array(frames, np.int64)
    return Drawn(
        VITPOSE_H,
        np.arange(count),
        np.zeros(count, np.int64),
        np.full(count, view),
        at,
        np.tile(np.array([0, 0, 9, 9], np.float32), (count, 1)),
        points[view, at].astype(np.float32),
        np.ones((count, 3), bool),
        np.zeros((count, 2), np.int64),
    )


NOTHING = drawn(observed(player(0.1)), 1, [])


def test_the_match_of_the_views_gives_what_one_camera_did_not_choose() -> None:
    views, matched = views_of(observed(player(0.1))), everybody()
    chosen = matched.copy()
    chosen[0, 1, 10:15] = -1
    filled = complete(views, chosen, matched, NOTHING, NO_SHIFT, RULE)
    result, source = filled.rows, filled.source
    assert np.array_equal(result, matched)
    assert np.argwhere(source == Source.MATCHED).tolist() == [
        [0, 1, t] for t in range(10, 15)
    ]
    assert (source[1] == Source.NONE).all()


def test_a_skeleton_that_does_not_fit_the_other_views_is_left_out() -> None:
    points = observed(player(0.1))
    torso = points[1, 0, TORSO, 1]
    points[1, 12, :, 1] += 0.5 * (torso[2:].mean() - torso[:2].mean())
    chosen = everybody()
    chosen[0, 1, 10:15] = -1
    filled = complete(views_of(points), chosen, everybody(), NOTHING, NO_SHIFT, RULE)
    result, source = filled.rows, filled.source
    assert np.flatnonzero(result[0, 1] < 0).tolist() == [12]
    assert source[0, 1, 12] == Source.NONE
    # The two views that chose the player keep it at that time.
    assert (result[0, [0, 2], 12] == 12).all()


def test_a_choice_is_never_replaced_even_where_the_views_disagree() -> None:
    points = observed(player(0.1))
    points[1, 12, :, 1] += 30
    matched = everybody()
    matched[0, 1, 5] = 6
    filled = complete(views_of(points), everybody(), matched, NOTHING, NO_SHIFT, RULE)
    result, source = filled.rows, filled.source
    assert np.array_equal(result, everybody())
    assert (source[0] == Source.DETECTED).all()


def test_names_the_other_way_round_do_not_count_as_disagreement() -> None:
    points = observed(player(0.1))
    points[1, 10:15] = points[1, 10:15][:, OTHER]
    chosen = everybody()
    chosen[0, 1, 10:15] = -1
    filled = complete(views_of(points), chosen, everybody(), NOTHING, NO_SHIFT, RULE)
    assert np.array_equal(filled.rows, everybody())


def test_an_added_skeleton_is_compared_at_the_frames_of_cam0() -> None:
    points = observed(player(0.1))
    points[1, 12, :, 1] += 30  # frame 12 of cam1 is frame 10 of cam0
    chosen = everybody()
    chosen[0, 1, 11:14] = -1
    filled = complete(
        views_of(points),
        chosen,
        everybody(),
        NOTHING,
        np.repeat([[0], [2], [0]], TIMES, 1),
        RULE,
    )
    assert np.flatnonzero(filled.rows[0, 1] < 0).tolist() == [12]


def test_drawn_skeletons_come_after_the_match_and_need_their_torso() -> None:
    points = observed(player(0.1))
    given = drawn(points, 1, [10, 11, 12, 13])
    given.keypoints[1, TORSO[0], 2] = 0.2  # the hidden shoulder of frame 11
    given.keypoints[3, :, 1] += 30  # frame 13 does not fit the other views
    chosen = everybody()
    chosen[0, 1, 10:14] = -1
    matched = chosen.copy()
    matched[0, 1, 12] = 12
    views = views_of(points)
    filled = complete(views, chosen, matched, given, NO_SHIFT, RULE)
    kinds = [0, Source.DRAWN, -1, Source.MATCHED, -1, 0]
    assert filled.source[0, 1, 9:15].tolist() == kinds
    # What is not used does not stay among the detections either.
    assert len(filled.extended.views.poses[1].keypoints) == TIMES + 1
    stored, place, kind = origin(filled.rows, filled)
    assert stored[0, 1, 9:15].tolist() == [9, -1, -1, 12, -1, 14]
    assert place[0, 1, 9:15].tolist() == [-1, 0, -1, -1, -1, -1]
    assert np.array_equal(kind, filled.source)


def test_the_detections_keep_their_order_and_values() -> None:
    points = observed(player(0.1))
    before = views_of(points)
    extended = extend(before, drawn(points, 1, [29, 0, 7]))
    for v, (old, new) in enumerate(
        zip(before.poses, extended.views.poses, strict=True)
    ):
        kept = extended.detected[v] >= 0
        assert np.array_equal(new.keypoints[kept], old.keypoints)
        assert len(new.keypoints) == TIMES + 3 * (v == 1)
        rows = moved(everybody(), extended)[0, v]
        assert np.array_equal(new.keypoints[rows], old.keypoints)
    offsets = extended.views.detections[1].frame_offsets
    assert np.flatnonzero(np.diff(offsets) == 2).tolist() == [0, 7, 29]


def test_another_pose_model_is_refused() -> None:
    points = observed(player(0.1))
    given = replace(drawn(points, 1, [3]), model_identity="3" * 64)
    with pytest.raises(ValueError, match="another pose model"):
        extend(views_of(points), given)


def test_a_file_of_drawn_skeletons_is_read_only_in_its_own_version(
    tmp_path: Path,
) -> None:
    given = drawn(observed(player(0.1)), 1, [3, 9])
    names = [f.name for f in fields(Drawn)][2:]
    np.savez(tmp_path / "a.npz", **{k: getattr(given, k) for k in names})
    record: dict[str, Any] = dict(
        version=DRAWN_VERSION,
        model_identity=VITPOSE_H,
        made=dict(boxes="by hand"),
        clips=[dict(clip="a", sha256=file_sha256(tmp_path / "a.npz"))],
    )
    save_json(record, tmp_path / "manifest.json")
    files = DrawnFiles(tmp_path)
    found = files.read("a")
    assert files.made == dict(boxes="by hand")
    for field in fields(Drawn):
        a, b = (getattr(x, field.name) for x in (found, given))
        assert np.array_equal(a, b), field.name
    save_json(record | dict(version="another"), tmp_path / "manifest.json")
    with pytest.raises(ValueError, match=DRAWN_VERSION):
        DrawnFiles(tmp_path)
