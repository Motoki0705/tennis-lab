"""Adopted labels in the slots of the input: which order, which weights, which rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch.teacher import (
    ADOPTED,
    Adopted,
    in_input_slots,
    slot_order,
    summary,
)
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

F = 30
# Pixels of four people who stand still. The near pair is far apart, the far pair not.
PLACES = np.array([[100.0, 300], [500, 320], [300, 100], [330, 105]])
TABLE = dict(
    K=np.diag([1.0, 1, 1]),
    R=np.eye(3),
    t=np.zeros(3),
    frame=np.arange(F) * 2,
    pts=np.arange(F) * 2002,
)
DOUBLES = dict(file="match_002-clip_000-cam1.npz", players_per_side=2)
SINGLES = dict(file="video_000-clip_001-cam1.npz", players_per_side=1)


def people(places: np.ndarray) -> np.ndarray:
    """[time, person, joint, 2]: 17 joints below each other, two pixels apart."""
    joints = places[:, None] + np.arange(17)[:, None] * np.array([0, 2.0])
    return np.tile(joints, (F, 1, 1, 1))


def labels(slots: tuple[bool, ...] = (True,) * 4) -> dict[str, Any]:
    """Person i stands at x = 10 i in every array that names a person."""
    here = np.tile(np.array(slots), (F, 1))
    number: np.ndarray = np.arange(4, dtype=np.float32)
    uv = people(PLACES)
    estimated: np.ndarray = np.arange(F) >= F - 4
    return dict(
        frame=TABLE["frame"],
        cam0_frame=np.arange(F, dtype=float),
        pts=TABLE["pts"],
        player_slots=np.array(slots),
        player_position=np.tile(number[:, None] * 10, (F, 1, 3)),
        root_6d=np.tile(number[:, None], (F, 1, 6)),
        body_6d=np.tile(number[:, None, None], (F, 1, 21, 6)),
        player_smpl_valid=here,
        player_weight=here.astype(np.float32),
        player_pelvis_weight=here.astype(np.float32),
        player_position_smoothed=np.zeros((F, 4), bool),
        player_kp_3d=np.concatenate((uv, np.ones((F, 4, 17, 1))), -1),
        player_kp_3d_vis=np.repeat(here[..., None], 17, 2),
        smpl_betas=np.tile(number[:, None], (1, 10)),
        scale=1 + number,
        body_camera=np.arange(4, dtype=np.int8),
        body_camera_matches=np.arange(4) == 1,
        player_track_ids=np.arange(4) + 20,
        ball_3d=np.zeros((F, 3), np.float32),
        ball_weight=np.ones(F, np.float32),
        ball_in_play=np.ones(F, bool),
        ball_intervals=np.array([[0, F]], np.int32),
        ball_contact_intervals=np.zeros((0, 2), np.int32),
        ball_estimated=estimated,
        eval_ball=~estimated,
        eval_pose=here & (np.arange(F) % 2 == 0)[:, None],
        eval_pelvis=here & (np.arange(F) != 1)[:, None],
        player_axis_valid=np.ones((F, 4), bool),
    )


def seen(shown: np.ndarray, slots: tuple[bool, ...] = (True,) * 4) -> dict[str, Any]:
    """The 2D input. ``shown[time, slot]`` is the person that the slot follows."""
    uv = people(PLACES)[np.arange(F)[:, None], shown] + 0.5
    here = np.array(slots)
    return dict(
        uv=np.where(here[:, None, None], uv, 0),
        valid=np.repeat(np.tile(here, (F, 1))[..., None], 17, 2),
        player_slots=here,
    )


def test_the_whole_clip_gets_the_nearer_order_and_the_input_stays() -> None:
    shown = np.tile([1, 0, 2, 3], (F, 1))
    shown[:3, :2] = [0, 1]  # a change of person inside the clip
    pose = seen(shown)
    before = {k: v.copy() for k, v in pose.items()}
    order, sides = slot_order(DOUBLES, pose, labels(), TABLE)
    assert order == [1, 0, 2, 3]
    assert sides["near"]["decided"] and sides["near"]["swapped_px"] < 1
    assert sides["near"]["agreeing_times"] == pytest.approx(0.9)
    assert (sides["near"]["crossed_times"], sides["far"]["crossed_times"]) == (6, 0)
    assert all(np.array_equal(before[k], v) for k, v in pose.items())
    result = in_input_slots(labels(), order, scoring=False)
    assert result["player_position"][0, :, 0].tolist() == [10, 0, 20, 30]
    assert result["body_6d"][-1, :, 20, 5].tolist() == [1, 0, 2, 3]
    assert result["player_track_ids"].tolist() == [21, 20, 22, 23]
    assert result["scale"].tolist() == [2, 1, 3, 4]
    assert result["body_camera_matches"].tolist() == [True, False, False, False]
    assert not any(key.startswith("player_axis") for key in result)


def test_a_view_that_does_not_agree_keeps_the_order_and_is_named() -> None:
    # Both far slots follow person 2, as when one track is split into two players.
    shown = np.tile([0, 1, 2, 2], (F, 1))
    pose = seen(shown)
    pose["valid"][: F // 2, 3] = pose["valid"][F // 2 + 4 :, 2] = False
    order, sides = slot_order(DOUBLES, pose, labels(), TABLE)
    assert order == [0, 1, 2, 3]
    assert not sides["far"]["decided"] and sides["far"]["one_person_in_both"]
    assert sides["near"]["decided"] and not sides["near"]["one_person_in_both"]
    # Nothing to compare is no reason to swap either.
    pose["valid"][:] = False
    order, nothing = slot_order(DOUBLES, pose, labels(), TABLE)
    assert order == [0, 1, 2, 3] and nothing["near"]["shared_times"] == 0
    assert not nothing["near"]["decided"]
    single = slot_order(
        SINGLES,
        seen(np.tile(np.arange(4), (F, 1)), (True, False, True, False)),
        labels((True, False, True, False)),
        TABLE,
    )
    rows = [
        dict(file="a-cam0.npz", split="train", order=[0, 1, 2, 3], sides=sides),
        dict(file="b-cam0.npz", split="train", order=single[0], sides=single[1]),
        dict(file="c-cam0.npz", split="train", order=[1, 0, 2, 3], sides=single[1]),
    ]
    found = summary(rows)["train"]
    assert (found["views"], found["doubles"], found["singles_moved"]) == (3, 1, 1)
    assert found["undecided"] == found["one_person_in_both"] == ["a-cam0/far"]
    assert found["reordered"] == []


def test_singles_follow_the_slot_of_the_input_and_leave_the_other_empty() -> None:
    adopted = labels((True, False, True, False))
    held = (False, True, True, False)
    pose = seen(np.tile([1, 0, 2, 3], (F, 1)), held)
    order, sides = slot_order(SINGLES, pose, adopted, TABLE)
    assert order == [1, 0, 2, 3]
    assert sides["near"]["kept_px"] == pytest.approx(0.5 * 2**0.5)
    result = in_input_slots(adopted, order, scoring=False)
    weights = result["player_weight"], result["player_pelvis_weight"]
    for weight in weights:
        assert np.array_equal(weight, np.tile(np.float32(held), (F, 1)))
    assert result["player_position"][0, 1, 0] == 0  # the near person of the labels
    with pytest.raises(ValueError, match="one near player"):
        slot_order(SINGLES, seen(np.tile(np.arange(4), (F, 1))), adopted, TABLE)
    with pytest.raises(ValueError, match="four players"):
        slot_order(DOUBLES, pose, adopted, TABLE)


def test_scoring_uses_direct_labels_only() -> None:
    train, scored = (
        in_input_slots(labels(), [1, 0, 2, 3], scoring=flag) for flag in (False, True)
    )
    assert train["ball_weight"].sum() == F
    assert scored["ball_weight"].tolist() == [1.0] * (F - 4) + [0.0] * 4
    assert scored["player_weight"][:, 0].tolist() == [1.0, 0.0] * (F // 2)
    assert np.array_equal(scored["player_weight"], scored["player_smpl_valid"])
    assert scored["player_pelvis_weight"][:3, 0].tolist() == [1.0, 0.0, 1.0]
    # A position without a pose stays marked as one.
    assert scored["player_position_smoothed"][:4, 0].tolist() == [False] * 3 + [True]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(role="practice"), "another view or role"),
        (dict(role="test"), "another view or role"),
        (dict(role="val_match"), "another view or role"),
        (dict(media_sha256="f" * 64), "another view or role"),
        (dict(input=dict(sha256="f" * 64)), "another view or role"),
        (dict(sha256="f" * 64), "SHA-256"),
        ({}, "timing, shape"),
    ],
)
def test_other_roles_views_and_files_are_refused(
    change: dict[str, Any], message: str, tmp_path: Path
) -> None:
    row: dict[str, Any] = dict(
        file="match_001-clip_000-cam1.npz",
        clip="match_001-clip_000",
        camera="cam1",
        split="train",
        frames=F,
        num_frames=2 * F,
        media_sha256="a" * 64,
        sha256="b" * 64,
    )
    np.savez(tmp_path / row["file"], **labels())
    record = dict(
        row,
        role="train",
        sha256=file_sha256(tmp_path / row["file"]),
        input=dict(sha256=row["sha256"]),
        valid_players=4 * F + 1,  # a wrong count: the reader of the training checks it
        ball_frames=F,
        player_slots=[True] * 4,
    )
    save_json(
        dict(schema_version=1, version=ADOPTED, examples=[record | change]),
        tmp_path / "manifest.json",
    )
    adopted = Adopted(tmp_path, file_sha256(tmp_path / "manifest.json"))
    with pytest.raises(ValueError, match=message):
        adopted.read(row, TABLE)
