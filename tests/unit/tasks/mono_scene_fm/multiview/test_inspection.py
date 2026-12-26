"""The data of the review page: what the 3D shows, what was left out and why."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.multiview.disagreement import apart
from src.tasks.mono_scene_fm.multiview.inspection import (
    DOUBLES,
    SINGLES,
    Clip,
    badness,
    ball_quality,
    document,
    happenings,
    moves,
    notes,
    own_frames,
    placed_joints,
    player_quality,
    runs,
    shaken,
    shown_views,
    summary,
    worse,
)
from src.utils.geometry.triangulation import PinholeCamera

FRAMES, VIEWS = 13, 3  # frames of cam0: the movie shows 0, 2, 4, ...
CAMERAS = ("cam0", "cam1", "cam2")
SHIFT = np.array([0.0, -1.6, 0.5])  # own frame of every view minus that of cam0
SPEED = 0.1  # metres per frame of cam0, for the players and the ball
LOST = slice(4, 7)


def cameras() -> tuple[PinholeCamera, ...]:
    """All look along +Y from behind the player at -Y."""
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    return tuple(
        PinholeCamera(f"cam{v}", K, R, -R @ np.array([v - 1.0, -30, 2]))
        for v in range(VIEWS)
    )


def joints(time: np.ndarray) -> np.ndarray:
    """[player, time, 17, 3] Two upright players that walk along x."""
    body = np.stack([np.arange(17) % 3 * 0.2, np.zeros(17), np.arange(17) * 0.1], -1)
    place = np.array([[0.0, -10, 0], [2.0, 12, 0]])
    walk = SPEED * time[:, None] * np.array([1.0, 0, 0])
    result: np.ndarray = (place[:, None] + walk)[:, :, None] + body
    return result


def flight(time: np.ndarray) -> np.ndarray:
    result: np.ndarray = np.stack(
        [SPEED * time, np.full(len(time), 5.0), np.full(len(time), 2.0)], 1
    )
    return result


def clip() -> Clip:
    """Every detection lies exactly on the 3D at the instant of its own picture."""
    time: np.ndarray = np.arange(FRAMES, dtype=float)
    rigs = cameras()
    own = [time - s for s in SHIFT]  # cam0's clock at the frames of every view
    uv = np.stack(
        [
            [c.project(joints(t)[p])[0] for p in (0, 1)]
            for c, t in zip(rigs, own, strict=True)
        ]
    )
    at_cam0 = np.stack(
        [c.project(joints(time))[0] for c in rigs]
    )  # view, player, frame
    undecided: np.ndarray = np.zeros((2, FRAMES), bool)
    undecided[1, LOST] = True
    exchanged: np.ndarray = np.zeros((2, VIEWS, FRAMES), bool)
    exchanged[1, 2, 8:] = True
    valid = np.repeat(~undecided[..., None], 17, 2)
    detections, poses = [], []
    for v in range(VIEWS):
        points = (
            uv[v].transpose(1, 0, 2, 3).reshape(-1, 17, 2)
        )  # player 0, 1, 0, 1, ...
        detections.append(
            SimpleNamespace(
                frame_offsets=np.arange(FRAMES + 1) * 2,
                boxes_xyxy=np.concatenate([points.min(1), points.max(1)], 1),
            )
        )
        sure = np.full((len(points), 17, 1), 0.9)
        poses.append(SimpleNamespace(keypoints=np.concatenate([points, sure], 2)))
    rows = np.arange(FRAMES) * 2 + np.arange(2)[:, None]
    view_frame = time + SHIFT[None, :, None] - SHIFT[:, None, None]
    ball = np.stack([flight(t) for t in own])
    return Clip(
        "video_002-clip_004",
        "val",
        SINGLES,
        rigs,
        SimpleNamespace(
            camera_ids=CAMERAS,
            size=(1920, 1080),
            videos=[SimpleNamespace(path=f"{v}.mp4") for v in range(VIEWS)],
        ),  # type: ignore[arg-type]
        (SimpleNamespace(detections=detections, poses=poses),),  # type: ignore[arg-type]
        dict(
            rows=np.repeat(rows[:, None], VIEWS, 1),
            joints=joints(time).astype(np.float32),
            joint_valid=valid,
            inliers=np.repeat(valid[:, None], VIEWS, 1),
            reprojection_px=np.zeros((2, VIEWS, FRAMES, 17), np.float32),
            uv=at_cam0.transpose(0, 2, 1, 3, 4),
            confidence=np.full((VIEWS, FRAMES, 2, 17), 0.9),
            observed=np.ones((VIEWS, FRAMES, 2), bool),
            undecided=undecided,
            exchanged=exchanged,
        ),
        dict(
            ball_3d=ball.astype(np.float32),
            valid=np.ones((VIEWS, FRAMES), bool),
            used=np.ones((VIEWS, VIEWS, FRAMES), bool),
            reprojection_px=np.ones((VIEWS, VIEWS, FRAMES), np.float32),
            view_frame=view_frame,
        ),
        tuple(c.project(b)[0] for c, b in zip(rigs, ball, strict=True)),
        None,
        [
            dict(frame=5, kind="shot", in_point=True),
            dict(frame=1, kind="bounce", in_point=False),
        ],
        [dict(clip="video_002/clip_004", release=dict(frame=2), end_frame=8)],
        "release",
        None,
    )


def doubles() -> Clip:
    """The same clip twice over, as the standard pipeline makes it: two players per
    side, an annotated ball, and no step that repairs or leaves out left and right."""
    c = clip()
    pairs = [0, 0, 1, 1]
    by_view = ("uv", "confidence", "observed")
    data = {
        k: v[:, :, pairs] if k in by_view else v[pairs] for k, v in c.players.items()
    }
    del data["undecided"], data["exchanged"]
    guessed: np.ndarray = np.zeros((VIEWS, FRAMES), bool)
    guessed[0] = True  # two views still see the ball
    guessed[2, 6:] = True
    return replace(
        c, who=DOUBLES, split=None, players=data, guessed=tuple(guessed), starts="serve"
    )


def test_marks_lie_on_the_picture_that_is_shown() -> None:
    """The offsets between the cameras must not appear as errors of the 3D."""
    views = shown_views(clip())
    assert [v.frames.tolist() for v in views] == [
        [0, 2, 4, 6, 8, 10, 12],
        [0, 0, 2, 4, 6, 8, 10],
        [0, 2, 4, 6, 8, 10, 12],
    ]
    for view in views:
        near = view.space_joints[:, 0]
        known = np.isfinite(near).all((1, 2))
        # Two frames of cam0 are needed on either side of a view's own instant.
        assert known[1:6].all()
        np.testing.assert_allclose(
            near[known], view.people[0].joints[known, 0, :, :2], atol=1e-3
        )
        seen = np.isfinite(view.space_ball).all(1)
        assert seen.any()
        np.testing.assert_allclose(view.space_ball[seen], view.ball[seen], atol=1e-3)


def test_left_out_times_keep_the_detection_but_not_the_3d() -> None:
    view = shown_views(clip())[0]
    assert view.people[0].seen.all()
    assert np.isnan(view.space_joints[2:4, 1]).all()  # cam0 frames 4 and 6
    assert np.isfinite(view.space_joints[[0, 1, 4, 5, 6], 1]).all()
    # The ball outside of the point is no part of the teacher.
    assert np.isfinite(view.space_ball).all(1).tolist() == [
        False,
        *[True] * 4,
        False,
        False,
    ]


def test_document_uses_movie_frames() -> None:
    doc = document(clip())
    assert doc["frames"] == 7
    assert doc["joints"]["near"][1][5] == [60, -1000, 50]
    assert doc["joints"]["far"][2:4] == [None, None]
    assert doc["undecided"] == dict(near=[], far=[[2, 4]])
    assert doc["swapped"] == dict(near=[], far=[[2, 4, 7]])
    assert doc["ball"][1] == [20, 500, 200]
    assert doc["play"] == [[1, 5]]
    assert doc["body"] is None


def test_happenings_are_in_order_and_inside_points() -> None:
    kinds = [(e["f"], e["k"]) for e in happenings(clip())]
    assert kinds == [(1, "release"), (2, "hit"), (4, "end")]


def test_quality_shares() -> None:
    c = clip()
    far, ball = player_quality(c, 1), ball_quality(c, shown_views(c))
    assert (far["cover"], far["dropped"], far["swapped"]) == (0.714, 0.286, 0.429)
    assert ball == dict(cover=1.0, px=[1.0] * 3, hit=[1.0] * 3, guessed=None)
    texts = notes(dict(far=far), ball, CAMERAS)
    assert texts == ["奥の選手の3Dが29%ない（左右が決まらず外した29%を含む）"]


def test_what_the_pipeline_does_not_have_is_none_and_not_zero() -> None:
    c = doubles()
    row, doc = summary(c, shown_views(c)), document(c)
    assert row["split"] is None and row["cameras"] == list(CAMERAS)
    assert [w for w in row if w in DOUBLES] == list(DOUBLES)
    for who in DOUBLES:
        assert row[who]["swapped"] is None and row[who]["dropped"] is None
    assert row["far-b"]["cover"] == 0.714
    assert row["notes"][:2] == ["奥Aの選手の3Dが29%ない", "奥Bの選手の3Dが29%ない"]
    assert row["ball"]["hit"] is None
    assert doc["swapped"] is None and doc["undecided"] is None
    assert list(doc["joints"]) == list(DOUBLES) and doc["starts"] == "serve"


def test_a_ball_in_fewer_than_two_views_is_a_guess() -> None:
    """Only cam1 sees it from frame 6 of cam2 on, which is frame 5.5 of cam0, and only
    cam2 at frame 0 of cam0, when the video of cam1 has not begun."""
    c = doubles()
    assert document(c)["guessed"] == [[0, 1], [3, 7]]
    # The movie shows 2, 4, 6 and 8 of the point, and the ball of 6 and 8 is a guess.
    ball = ball_quality(c, shown_views(c))
    assert (ball["guessed"], ball["cover"]) == (0.5, 1.0)
    assert notes({}, ball, CAMERAS) == [
        "球の3Dの50%は、球が2台以上で見えない時刻の推定"
    ]
    drawn = [v.guessed.tolist() for v in shown_views(c)]
    assert drawn == [[True] * 7, [False] * 7, [False] * 3 + [True] * 4]


def test_the_start_of_play_without_a_toss_is_no_release() -> None:
    assert [e["k"] for e in happenings(doubles())] == ["hit", "end"]


def test_singles_and_doubles_have_one_scale() -> None:
    good = dict(cover=1.0, apart=0.0, swapped=None)
    poor = dict(cover=0.6, apart=0.1, swapped=None)
    ball = dict(cover=1.0, hit=None, guessed=0.2)
    two = badness(dict(near=poor, far=good), ball)
    four = {"near-a": good, "near-b": poor, "far-a": good, "far-b": good}
    assert two == badness(four, ball) == pytest.approx(0.6)
    assert badness({**four, "near-a": poor}, ball) == two
    assert badness({**four, "far-a": poor}, ball) > two


def test_a_view_without_the_player_has_no_window() -> None:
    c = doubles()
    c.players["rows"][3, 1] = -1
    windows = [[w is None for w in v.windows] for v in shown_views(c)]
    assert windows == [[False] * 4, [False] * 3 + [True], [False] * 4]


def test_a_clip_without_a_start_has_no_ball_in_the_teacher() -> None:
    c = clip()
    c.points[0]["release"] = None
    ball = ball_quality(c, shown_views(c))
    assert ball == dict(cover=None, px=[None] * 3, hit=[None] * 3, guessed=None)
    assert "球を正解に使っていない" in notes({}, ball, CAMERAS)[0]
    assert document(c)["play"] == []


def test_bodies_have_the_form_of_the_joints() -> None:
    """Near before far, on the movie's frames, and None where no body is accepted."""
    valid: np.ndarray = np.ones((2, FRAMES), bool)
    valid[1, 4] = False
    time: np.ndarray = np.arange(FRAMES, dtype=float)
    position: np.ndarray = joints(time)[:, :, 0].astype(np.float32)
    placed = dict(
        position=position,
        yaw=np.zeros((2, FRAMES), np.float32),
        global_orient=np.zeros((2, FRAMES, 3), np.float32),
        body_pose=np.zeros((2, FRAMES, 63), np.float32),
        betas=np.zeros((2, 10), np.float32),
        scale=np.ones(2, np.float32),
        valid=valid,
        joints=joints(time).astype(np.float32),
        joint_valid=np.ones((2, FRAMES, 17), bool),
        body_camera=np.array([1, 2], np.int8),
    )

    def at_the_pelvis(scene: Scene) -> Any:
        assert scene.players.shape == (7, 2, 135) and scene.static.shape == (2, 11)
        place = scene.players[:, :, None, :3].numpy()
        return SimpleNamespace(coco=np.repeat(place, 17, 2))

    body = placed_joints(replace(clip(), placed=placed), at_the_pelvis)
    assert body["near"][1] == [[20, -1000, 0]] * 17
    assert body["far"][1] == [[220, 1200, 0]] * 17
    assert [f is None for f in body["far"]] == [False, False, True, *[False] * 4]
    assert document(clip(), body)["body"] is body


@pytest.mark.parametrize(
    ("joints_off", "confidence", "expected"),
    [
        ((13, 15), 0.9, True),
        ((13,), 0.9, False),
        ((13, 15), 0.4, False),
        ((1, 2), 0.9, False),
    ],
)
def test_apart(joints_off: tuple[int, ...], confidence: float, expected: bool) -> None:
    """Two sure joints of the body in one view, also when the 3D did not use them."""
    data = clip().players
    data["reprojection_px"][0, 2, 3, list(joints_off)] = 60  # the player is 80 px tall
    data["inliers"][0, 2, 3] = False
    data["confidence"][2, 3, 0] = confidence
    assert np.flatnonzero(apart(data, 0)).tolist() == ([3] if expected else [])
    data["joint_valid"][0, 3] = False
    assert not apart(data, 0).any()


def test_runs() -> None:
    flags = np.array([True, True, False, True])
    assert runs(flags) == [[0, 2], [3, 4]]
    assert runs(flags[:0]) == []


def test_own_frames_stay_inside_the_video() -> None:
    frames = own_frames(clip())
    assert frames.min() == 0 and frames.max() < FRAMES


def placed(valid: np.ndarray, position_valid: np.ndarray) -> dict[str, np.ndarray]:
    position: np.ndarray = joints(np.arange(FRAMES, dtype=float))[:, :, 0]
    return dict(position=position, valid=valid, position_valid=position_valid)


def test_a_position_without_a_pose_is_shown_apart_from_the_bodies() -> None:
    """The far player has a body up to frame 5, a position up to 8, then nothing."""
    time = np.arange(FRAMES)
    known = np.stack([time >= 0, time <= 8])
    c = replace(clip(), placed=placed(np.stack([time >= 0, time <= 5]), known))
    place = document(c)["place"]
    assert place["near"] == [None] * 7
    assert place["far"] == [*[None] * 3, [260, 1200, 0], [280, 1200, 0], None, None]
    row = summary(c, shown_views(c))
    assert (row["near"]["place"], row["far"]["place"]) == (0.0, 0.286)
    assert (row["near"]["nothing"], row["far"]["nothing"]) == (0.0, 0.286)
    # The bodies count here, although joints exist up to the end.
    assert (row["far"]["pose"], row["far"]["cover"]) == (0.429, 0.714)
    assert row["notes"][:2] == [
        "奥の選手の姿勢が57%ない（うち29%は位置だけある）",
        "奥の選手の位置も姿勢もない時刻が29%ある",
    ]
    # The standard pipeline places bodies only.
    assert c.placed is not None
    del c.placed["position_valid"]
    assert document(c)["place"] is None and player_quality(c, 1)["place"] is None


def test_times_with_an_added_skeleton_are_marked() -> None:
    c = clip()
    assert document(c)["filled"] is None and player_quality(c, 1)["filled"] is None
    filled: np.ndarray = np.zeros((2, FRAMES), bool)
    filled[1, [2, 3, 4, 9]] = True  # the movie does not show the odd frames
    c.players["filled"] = filled
    assert document(c)["filled"] == dict(near=[], far=[[1, 3]])
    assert player_quality(c, 1)["filled"] == 0.286


def test_the_motion_of_a_camera_is_read_on_its_own_clock() -> None:
    """cam1 moves at its frames 4 and 6, which the movie shows at 6 and 8 of cam0."""
    every = np.arange(0, FRAMES, 2)
    still = (every, np.full(7, 0.5))
    c = replace(
        clip(), motion=(still, (every, np.array([0, 0, 6.04, 3, 1, 0, 0])), still)
    )
    assert document(c)["moved"] == [(1, 3, 5, 6.0)]
    row = summary(c, shown_views(c))
    assert row["moved"] == dict(px=6.0, share=0.286)
    assert row["notes"][-1] == "cam1 が0.1〜0.1秒に最大6.0 px 動いた"
    assert (
        document(clip())["moved"] is None
        and summary(c, shown_views(c))["before"] is None
    )


def test_a_camera_that_rests_for_a_moment_has_moved_once() -> None:
    px = np.zeros((2, 60))
    px[1, [3, 4, 18, 40]] = 2.1, 7.0, 5.5, 2.5
    assert moves(px, 2.0) == [(1, 3, 19, 7.0), (1, 40, 41, 2.5)]
    assert shaken(px, CAMERAS) == ["cam1 が0.1〜0.6秒に最大7.0 px 動いた"]


def test_the_windows_can_follow_other_boxes() -> None:
    """So that the movie matches the pictures of an earlier set."""
    c = clip()
    rows = c.players["rows"].copy()
    c.players["rows"][1] = -1  # this version does not find the far player
    assert all(v.windows[1] is None for v in shown_views(c))
    for new, old in zip(
        shown_views(replace(c, followed=rows)), shown_views(clip()), strict=True
    ):
        assert not new.people[0].seen[:, 1].any()
        for a, b in zip(new.windows, old.windows, strict=True):
            assert a is not None and b is not None and a.height == b.height
            np.testing.assert_array_equal(a.centre, b.centre)


def test_an_earlier_set_stands_next_to_the_values() -> None:
    old, new = clip(), clip()
    before, was = document(old), summary(old, shown_views(old))
    new.players["joint_valid"][1, 7:] = False
    doc = document(new, None, before)
    assert doc["before"] == {
        k: before[k] for k in ("joints", "body", "undecided", "swapped", "apart")
    }
    assert doc["joints"]["far"][4] is None and doc["before"]["joints"]["far"][4]
    row = summary(new, shown_views(new), was)
    assert row["before"]["far"] == {
        k: was["far"][k] for k in ("cover", "pose", "swapped", "dropped", "apart", "px")
    }
    assert row["notes"][-1] == "奥の選手の3Dがある時刻が、前の版より43ポイント減った"
    with pytest.raises(ValueError, match="other frames"):
        document(new, None, dict(before, frames=8))


def test_only_a_clear_loss_against_the_earlier_set_is_a_note() -> None:
    old = dict(cover=0.90, pose=0.85, apart=0.10, px=[1.0, 4.0, None])
    same = dict(cover=0.70, pose=0.84, apart=0.12, px=[1.4, 4.6, 9.0])
    assert worse(dict(far=same), dict(far=old), CAMERAS) == []
    poor = dict(cover=0.90, pose=0.77, apart=0.14, px=[1.6, 4.6, 9.0])
    assert worse(dict(far=poor), dict(far=old), CAMERAS) == [
        "奥の選手の姿勢がある時刻が、前の版より8ポイント減った",
        "奥の選手の3Dが映像の骨格から外れる時刻が、前の版より4ポイント増えた",
        "奥の選手の2Dと3Dのずれが前の版より大きい（cam0 1.0→1.6 px）",
    ]
    assert worse(dict(far=old), dict(far=poor), CAMERAS) == []
