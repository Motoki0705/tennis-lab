"""The improved 3D at the instants of a view, in the slots of the reviewed teacher."""

import json
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.improved import (
    read_play,
    same_players,
    tracks_of_slots,
    view_camera,
    view_teacher,
)
from src.tasks.mono_scene_fm.multiview.inspect_match import played
from src.tasks.mono_scene_fm.multiview.match_cameras import Motion
from src.utils.geometry.triangulation import PinholeCamera

F = 8  # frames of cam0
# Players 0 and 2 stand at -Y, 1 and 3 at +Y.
PLACES = np.array([[-3.0, -11, 1], [2, 12, 1], [3, -6, 1], [-2, 5, 1]], np.float32)


def placed(order=(0, 1, 2, 3)) -> dict[str, np.ndarray]:
    """Four players that walk 0.1 m a frame along X, stored in any order."""
    position = np.repeat(PLACES[list(order)][:, None], F, 1)
    position[..., 0] += 0.1 * np.arange(F, dtype=np.float32)
    valid: np.ndarray = np.ones((4, F), bool)
    return dict(
        position=position,
        yaw=np.zeros((4, F), np.float32),
        global_orient=np.zeros((4, F, 3), np.float32),
        body_pose=np.zeros((4, F, 63), np.float32),
        betas=np.arange(4, dtype=np.float32)[list(order), None].repeat(10, 1),
        scale=np.ones(4, np.float32),
        valid=valid,
        position_valid=valid.copy(),
        off_hips=np.zeros((4, F), bool),
        joints=np.repeat(position[:, :, None], 17, 2),
        joint_valid=np.ones((4, F, 17), bool),
        body_camera=np.zeros(4, np.int8),
    )


def reviewed(track_ids, half_turn: bool) -> dict[str, np.ndarray]:
    """Slots 1 and 2 are near. ``track_ids`` number the players of ``PLACES``."""
    x = placed()["position"][list(track_ids)].swapaxes(0, 1) + [0.1, 0, 0]
    return dict(
        frame=np.arange(F),
        player_position=x * ([-1, -1, 1] if half_turn else 1),
        player_smpl_valid=np.ones((F, 4), bool),
        player_track_ids=np.array(track_ids),
    )


def test_players_are_found_once_per_clip_in_the_slots_of_every_view() -> None:
    views = {
        "cam0": reviewed((2, 0, 1, 3), False),
        "cam1": reviewed((0, 2, 3, 1), False),
        "cam2": reviewed((1, 3, 0, 2), True),
        "cam3": reviewed((1, 3, 2, 0), True),
    }
    new = placed((3, 0, 1, 2))  # where the improved 3D stores them
    slots, record = tracks_of_slots(new, views)
    assert slots == {0: 1, 1: 2, 2: 3, 3: 0}
    assert record["distance_m"] == pytest.approx([0.1] * 4)
    # A place off the hips does not count, however far it is.
    new["position"][1, 2] = 50
    new["off_hips"][1, 2] = True
    assert tracks_of_slots(new, views)[1]["distance_m"] == pytest.approx([0.1] * 4)
    views["cam3"]["player_track_ids"][0] = 9
    with pytest.raises(ValueError, match="other players"):
        tracks_of_slots(new, views)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("partners stand together", "margin 0.20"),
        ("another place", "Uncertain"),
        ("other team", "change the team"),
        ("never at one time", "No common time"),
    ],
)
def test_uncertain_players_stop(case: str, match: str) -> None:
    new = placed()["position"]
    old = new.swapaxes(0, 1).copy()
    valid: np.ndarray = np.ones((4, F), bool)
    seen: np.ndarray = np.ones((F, 4), bool)
    if case == "partners stand together":
        for x in (new[2], old[:, 2]):
            x[:] = [0, -11, 1]
        new[0] = old[:, 0] = [0.2, -11, 1]
    elif case == "another place":
        old[:, 1, 0] += 0.7
    elif case == "other team":
        old[:, 0, 1], new[0, :, 1] = -0.1, 0.1
    else:
        valid[3, :4], seen[4:, 3] = False, False
    with pytest.raises(ValueError, match=match):
        same_players(new, valid, old, seen)


def test_a_view_reads_the_clock_of_cam0_at_its_own_frames() -> None:
    table = dict(frame=np.array([0, 2, 4, 6]), half_turn=np.array(True))
    view_frame = np.full((4, 1, F), np.nan)
    # Own frame 0 is before the first frame of cam0. Frame 4 repeats the picture of 3.
    view_frame[2, 0] = [-0.25, 0.75, 1.75, 2.75, 2.75, 4.75, 5.75, 6.75]
    xyz: np.ndarray = np.zeros((4, F, 3), np.float32)
    xyz[2, :, 0] = np.arange(F)
    valid: np.ndarray = np.zeros((4, F), bool)
    valid[2] = True
    ball = dict(view_frame=view_frame, ball_3d=xyz, valid=valid)
    found = view_teacher(
        table, placed(), ball, played("clip", [(1, 2), (5, 7)]), 2, (1, 3, 2, 0)
    )
    assert found["cam0_frame"].tolist() == [-0.25, 1.75, 2.75, 5.75]
    # Seen from +Y: X and Y change the sign, and the players at +Y are near.
    assert found["ball_3d"][:, 0].tolist() == [0, -2, -4, -6]
    assert found["ball_weight"].tolist() == [0, 1, 0, 1]
    assert found["player_pelvis_weight"].T.tolist() == [[0, 1, 1, 1]] * 4
    assert found["player_position"][1] == pytest.approx(
        np.array([[-2.175, -12, 1], [1.825, -5, 1], [-3.175, 6, 1], [2.825, 11, 1]])
    )
    assert found["smpl_betas"][:, 0].tolist() == [1, 3, 2, 0]


def test_the_middle_of_the_motion_moves_the_principal_point() -> None:
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    looks_at_positive_y = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    centre = np.array([0, -20.0, 5])
    camera = PinholeCamera(
        "cam0", K, looks_at_positive_y, -looks_at_positive_y @ centre
    )
    plain, record = view_camera(Motion.none((camera,), 3), 0, 3)
    assert record == dict(shift_px=[0, 0], left_px=dict(median=0, p90=0, max=0))
    motion = Motion.none((camera,), 3)
    motion.shift[0] = [[2, 0], [5, 10], [100, 10]]
    moved, record = view_camera(motion, 0, 3)
    # Medians of 5 and 10 source px, in a picture of 768 x 448.
    offset = np.array([5 * 0.4, 10 * 448 / 1080])
    np.testing.assert_allclose(moved["K"][:2, 2] - plain["K"][:2, 2], offset)
    np.testing.assert_array_equal(moved["R"], plain["R"])
    assert record["left_px"]["max"] == pytest.approx(95 * 0.4)
    # A shift is what the picture shows: the point moves with it.
    point = np.array([[0.0, 0, 0]])
    before, after = (
        PinholeCamera("cam0", c["K"], c["R"], c["t"]).project(point)[0]
        for c in (plain, moved)
    )
    np.testing.assert_allclose(after - before, [offset])


def test_points_in_play_name_every_clip_and_their_3d(tmp_path) -> None:
    path = tmp_path / "play.json"
    digest = "0" * 64
    doc = dict(
        schema_version=1,
        version="v1",
        match="match_001",
        status="provisional",
        sources=dict.fromkeys(("placed", "balls", "players", "cameras"), digest),
        intervals={"clip_000": [[3, 9], [12, 20]]},
        excluded={"clip_001": "a lost player"},
    )

    def read(**changes):
        path.write_text(json.dumps({**doc, **changes}))
        return read_play(path, {"clip_000", "clip_001"})[0]

    assert read().spans("clip_000") == played("clip_000", [(3, 9), (12, 20)])
    invalid: tuple[dict[str, Any], ...] = (
        dict(excluded={}),
        dict(excluded={"clip_000": "both", "clip_001": "x"}),
        dict(intervals={"clip_000": [[3, 9], [8, 20]]}),
        dict(intervals={"clip_000": []}),
        dict(status="reviewed"),
    )
    for changes in invalid:
        with pytest.raises(ValueError):
            read(**changes)
