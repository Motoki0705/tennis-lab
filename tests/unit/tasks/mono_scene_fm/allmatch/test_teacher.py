"""The adopted labels as the run reads them: which slots, which weights, which rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch.teacher import (
    ADOPTED,
    USED,
    Adopted,
    SamePeople,
    as_used,
    check_slots,
    summary,
)
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

F = 30
TABLE = dict(
    K=np.diag([1.0, 1, 1]),
    R=np.eye(3),
    t=np.zeros(3),
    frame=np.arange(F) * 2,
    pts=np.arange(F) * 2002,
)
DOUBLES = dict(
    file="match_002-clip_000-cam1.npz", clip="match_002-clip_000", players_per_side=2
)
SINGLES = dict(
    file="video_000-clip_001-cam1.npz", clip="video_000-clip_001", players_per_side=1
)
# Near pair, then far pair. Of each pair the first stands farther to the left.
PLACES = np.array([[-3.0, -9, 1], [2, -7, 1], [-2, 8, 1], [3, 10, 1]], np.float32)


def labels(slots: tuple[bool, ...] = (True,) * 4) -> dict[str, Any]:
    """Four people who stand still, the last times of the ball estimated."""
    here = np.tile(np.array(slots), (F, 1))
    estimated: np.ndarray = np.arange(F) >= F - 4
    return dict(
        frame=TABLE["frame"],
        cam0_frame=np.arange(F, dtype=float),
        pts=TABLE["pts"],
        player_slots=np.array(slots),
        player_position=np.where(here[..., None], PLACES, 0),
        root_6d=np.zeros((F, 4, 6), np.float32),
        body_6d=np.zeros((F, 4, 21, 6), np.float32),
        player_smpl_valid=here,
        player_weight=here.astype(np.float32),
        player_pelvis_weight=here.astype(np.float32),
        player_position_smoothed=np.zeros((F, 4), bool),
        player_kp_3d=np.zeros((F, 4, 17, 3), np.float32),
        player_kp_3d_vis=np.repeat(here[..., None], 17, 2),
        smpl_betas=np.zeros((4, 10), np.float32),
        scale=np.ones(4, np.float32),
        body_camera=np.arange(4, dtype=np.int8),
        body_camera_matches=np.arange(4) == 1,
        player_track_ids=np.where(slots, np.arange(4) + 20, -1),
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


def test_partners_keep_their_slots_when_they_change_places() -> None:
    """The first common pose decides, not where they stand for most of the clip."""
    adopted = labels()
    adopted["player_smpl_valid"][:2, 0] = False  # so the third time decides
    adopted["player_position"][:2, 0, 0] = 9
    adopted["player_position"][5:, :2, 0] = [4, -4]
    sides = check_slots(DOUBLES, adopted)
    assert sides["near"] == dict(
        first_time=2, first_gap_m=5.0, shared_times=F - 2, changed_times=F - 5
    )
    assert sides["far"] == dict(
        first_time=0, first_gap_m=5.0, shared_times=F, changed_times=0
    )
    found = summary(
        [
            dict(split="train", sides=sides),
            dict(split="train", sides={}),
            dict(split="val", sides=dict(far=sides["far"])),
        ]
    )
    assert found["train"] == dict(
        views=2,
        doubles=1,
        sides=2,
        smallest_first_gap_m=5.0,
        latest_first_time=2,
        shared_times=2 * F - 2,
        changed_times=F - 5,
        sides_changed_over_quarter=1,
        sides_changed_over_half=1,
    )
    assert found["val"]["sides_changed_over_quarter"] == 0


@pytest.mark.parametrize("order", [[1, 0, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1]])
def test_an_adopted_order_that_the_rule_does_not_give_stops(order: list[int]) -> None:
    adopted = labels()
    adopted["player_position"] = adopted["player_position"][:, order]
    with pytest.raises(ValueError, match="clip_000-cam1.npz: the rule gives"):
        check_slots(DOUBLES, adopted)


def test_singles_are_in_the_first_slot_of_their_side() -> None:
    held = (True, False, True, False)
    assert check_slots(SINGLES, labels(held)) == {}
    for other in ((False, True, True, False), (True,) * 4):
        with pytest.raises(ValueError, match="format of the match"):
            check_slots(SINGLES, labels(other))
    with pytest.raises(ValueError, match="format of the match"):
        check_slots(DOUBLES, labels(held))
    ends = labels(held)
    ends["player_position"][..., 1] *= -1
    with pytest.raises(ValueError, match="near player is not on that side"):
        check_slots(SINGLES, ends)


def test_views_of_a_clip_name_the_same_people() -> None:
    """From the other side of the net the four come in the reverse order."""
    here, there = dict(half_turn=np.array(False)), dict(half_turn=np.array(True))
    opposite, single = labels(), labels((True, False, True, False))
    opposite["player_track_ids"] = np.array([23, 22, 21, 20])
    turned = single | dict(player_track_ids=np.array([22, -1, 20, -1]))
    people = SamePeople()
    people.add(DOUBLES, labels(), here)
    people.add(DOUBLES, opposite, there)
    people.add(SINGLES, single, here)
    people.add(SINGLES, turned, there)
    for row, given, table in (
        (DOUBLES, opposite, here),
        (DOUBLES, labels(), there),
        (SINGLES, turned, here),
    ):
        with pytest.raises(ValueError, match="other views of the clip"):
            people.add(row, given, table)


def test_scoring_uses_direct_labels_only() -> None:
    train, scored = (as_used(labels(), scoring=flag) for flag in (False, True))
    assert train.keys() == scored.keys() == set(USED)  # no axis without a pose
    assert train["ball_weight"].sum() == F
    assert scored["ball_weight"].tolist() == [1.0] * (F - 4) + [0.0] * 4
    assert scored["player_weight"][:, 0].tolist() == [1.0, 0.0] * (F // 2)
    assert np.array_equal(scored["player_weight"], scored["player_smpl_valid"])
    assert scored["player_pelvis_weight"][:3, 0].tolist() == [1.0, 0.0, 1.0]
    # A position without a pose stays marked as one.
    assert scored["player_position_smoothed"][:4, 0].tolist() == [False] * 3 + [True]
    changed = {k for k in USED if not np.array_equal(train[k], scored[k])}
    assert changed == {
        "ball_weight",
        "player_smpl_valid",
        "player_weight",
        "player_pelvis_weight",
        "player_position_smoothed",
    }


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
