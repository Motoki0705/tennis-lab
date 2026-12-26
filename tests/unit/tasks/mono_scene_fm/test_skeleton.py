"""E009 track assignment at 30 Hz, independent of teacher labels."""

from pathlib import Path

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.inputs import SCALE
from src.tasks.mono_scene_fm.skeleton.build import observe
from src.tasks.mono_scene_fm.skeleton.slots import Joining, assign, in_image
from src.tasks.mono_scene_fm.skeleton.tracks import View
from src.utils.geometry.triangulation import PinholeCamera


def test_overlap_limit_longer_wins_and_no_gap_fill() -> None:
    rows = np.full((3, 24), -1)
    rows[0, :12] = 10
    rows[1, 7:17] = 20
    rows[2, 20:] = 30
    xy = np.zeros((*rows.shape, 2))
    xy[..., 1] = -3
    xy[..., 0] = -1
    xy[2, :, 0] = -3
    slots, report = assign(rows, xy, rows >= 0)
    assert slots[:, 0].tolist() == [10] * 12 + [20] * 5 + [-1] * 3 + [30] * 4
    assert (slots[:, 1:] == -1).all()
    assert report["single"] == [-1]
    assert [x["track"] for x in report["joined"]] == [1, 2]
    rows[1, 6] = 20
    xy[1, :, 0] = 1
    slots, report = assign(rows, xy, rows >= 0)
    assert slots[6].tolist() == [10, 20, -1, -1]
    assert report["joined"][0]["into"] == [0]
    assert slots[20, 0] == 30


def test_closest_boundary_and_first_shared_x_then_drop() -> None:
    rows = np.full((4, 20), -1)
    rows[0, :12] = 11
    rows[1, 1:12] = 22
    rows[2, 12:] = 33
    rows[3, 12:19] = 44
    xy = np.zeros((*rows.shape, 2))
    xy[..., 1] = 4
    xy[:, :, 0] = np.array([-1.0, 1.0, 0.2, 2.5])[:, None]
    xy[0, 1, 0] = 3
    xy[0, 0, 1] = -4
    slots, report = assign(rows, xy, rows >= 0)
    assert slots[1].tolist() == [-1, -1, 22, 11]
    assert slots[12].tolist() == [-1, -1, 33, -1]
    assert report["dropped"] == [3]


def test_no_common_uses_median_x_and_single_zero_goes_right() -> None:
    rows = np.array([[1, 1, 1, -1, -1, -1], [-1, -1, -1, 2, 2, 2], [3, 3, 3, 3, 3, 3]])
    xy = np.zeros((*rows.shape, 2))
    xy[..., 1] = np.array([2, 2, -2])[:, None]
    xy[0, :, 0] = [5, 4, 3, 0, 0, 0]
    xy[1, :, 0] = [0, 0, 0, 1, 6, -2]
    slots, report = assign(rows, xy, rows >= 0)
    assert slots[0].tolist() == [-1, 3, -1, 1]
    assert slots[5].tolist() == [-1, 3, 2, -1]
    assert report["single"] == [-1]
    xy[2, :3, 1] = 2
    with pytest.raises(ValueError, match="majority"):
        assign(rows, xy, rows >= 0)


def test_speed_boundary_and_footpoint_mask() -> None:
    # 15 ticks at 30 Hz allow 4 m of travel plus 1 m slack.
    rows = np.full((2, 23), -1)
    rows[0, :6] = 10
    rows[1, 20:] = 20
    xy = np.zeros((*rows.shape, 2))
    xy[..., 1] = 4
    xy[1, :, 0] = 5
    slots, report = assign(rows, xy, rows >= 0)
    assert report["single"] == [1]
    assert slots[20, 3] == 20
    xy[1, :, 0] = 5.01
    slots, report = assign(rows, xy, rows >= 0)
    assert not report["single"]
    assert slots[0, 2] == 10 and slots[20, 3] == 20
    valid = rows >= 0
    valid[0, 5] = False
    slots, report = assign(rows, xy, valid)
    assert report["single"] == [1]
    # A clipped box cannot place the foot, but its real pose is still observed.
    assert slots[5, 3] == 10


def test_second_stage_preserves_anchors_and_checks_both_gap_boundaries() -> None:
    from src.tasks.mono_scene_fm.skeleton.slots import supplement

    raw = np.repeat(np.arange(10, 15)[:, None], 10, axis=1)
    raw[0, 3:6] = -1
    first = np.full((10, 4), -1)
    first[:, :2] = raw[:2].T
    selected = np.zeros_like(raw, bool)
    selected[:2] = raw[:2] >= 0
    xy = np.zeros((*raw.shape, 2))
    xy[..., 1] = -5
    xy[1, :, 0] = 4
    xy[2, 5, 0] = 1.27  # The second join allows only 1 + 8/30.
    xy[3, :, 1] = 5
    xy[4, :, 1] = 20  # Outside the expanded court.
    slots, log = supplement(first, raw, selected, xy, raw >= 0)
    assert np.array_equal(slots[:, :2], first[:, :2])
    assert (slots[:, 2] == 13).all() and (slots[:, 3] == -1).all()
    assert len(log) == 1
    xy[2, 5, 0] = 1.26
    slots, log = supplement(first, raw, selected, xy, raw >= 0)
    assert slots[:, 0].tolist() == [10] * 3 + [12] * 3 + [10] * 4
    assert log[0]["frames"] == 3
    assert (slots[first >= 0] == first[first >= 0]).all()


def test_rejected_part_of_same_track_cannot_become_teammate() -> None:
    from src.tasks.mono_scene_fm.skeleton.slots import supplement

    raw = np.repeat(np.arange(10, 13)[:, None], 10, axis=1)
    first = np.full((10, 4), -1)
    first[:2, 0] = 10
    selected = np.zeros_like(raw, bool)
    selected[0, :2] = True
    xy = np.zeros((*raw.shape, 2))
    xy[..., 1] = -5
    xy[1, :4, 0] = 12
    xy[2, :2, 0] = 12
    slots, _ = supplement(first, raw, selected, xy, raw >= 0)
    assert (slots[:, 0] == 10).all()
    assert (slots[:, 1] == 12).all()
    assert (slots[:, 2:] == -1).all()


def test_projection_flags_clip_and_units() -> None:
    import torch

    from src.tasks.mono_scene_fm.models.feedback import residual
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton

    camera = torch.tensor(
        [[64.0, 0, 100, 0, -1, 0, 2], [0, 32, 50, 1, 0, 0, 1], [0, 0, 1, 0, 0, 1, 2]]
    )
    joints = torch.zeros(1, 4, 17, 4)
    joints[:, :, 5:] = torch.tensor([84.0, 42.0, 0.5, 1.0])
    joints[0, 0, 6] = 0
    pose = Skeleton(joints, camera)
    first = residual(pose, None, 2.0)
    assert first[0, 0, 0].tolist() == [0, 0, 1, 0, 0]
    xyz = torch.tensor([2.0, 1.0, 2.0]).expand(1, 4, 12, 3).clone()
    xyz[:, :, 2:4, 2] = torch.tensor([-2.0, -3.0])
    xyz[:, :, 4, :2] = -100
    values = residual(pose, xyz, 2.0)
    # Camera (1,3,4) -> (116,74) px -> (+32,+32) px.
    assert values[0, 0, :5].tolist() == [
        [1, 1, 1, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 1, 1, 1],
        [0, 0, 1, 1, 1],
        [2, -2, 1, 0, 1],
    ]


def test_pinned_store_without_teacher_or_scene_rejects_stale_inputs(
    tmp_path, monkeypatch
):
    import json

    import torch

    from src.tasks.mono_scene_fm.skeleton import store
    from src.tennis_scene.analytics.ingest.input_files import file_sha256

    source = store.VideoInputs.__new__(store.VideoInputs)
    source.inputs = tmp_path / "inputs"
    row = dict(file="view.npz", frames=2, sha256="a" * 64)
    source.rows = [row]
    folder = tmp_path / store.VERSION
    folder.mkdir()
    frame = np.array([0, 2])
    table = dict(frame=frame, K=np.eye(3), R=np.eye(3), t=np.ones(3))
    hashes = dict(input=row["sha256"])
    shape = (2, 4, 17)
    np.savez(
        folder / "view.npz",
        frame=frame,
        uv=np.zeros((*shape, 2), np.float32),
        score=np.zeros(shape, np.float32),
        valid=np.zeros(shape, bool),
        version=store.VERSION,
        source_sha256=json.dumps(hashes),
    )
    entry = dict(
        file="view.npz", sha256=file_sha256(folder / "view.npz"), source_sha256=hashes
    )
    manifest = folder / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(version=store.VERSION, inputs_sha256=store.INPUT_SHA, examples=[entry])
        )
    )
    monkeypatch.setattr(store, "MANIFEST_SHA", file_sha256(manifest))
    inputs = store.SkeletonStore(source)
    pose = inputs.read(row, table)
    assert not pose.joints.any() and pose.camera.shape == (3, 7)
    flat = torch.cat([x.flatten() for x in pose])
    unpacked = store.Skeleton.unpack(flat, 2)
    torch.testing.assert_close(unpacked, pose)
    with pytest.raises(ValueError, match="timetable"):
        inputs.read(row, dict(table, frame=frame + 1))
    with pytest.raises(ValueError, match="Stale"):
        inputs.read(dict(row, sha256="b" * 64), table)
    (folder / "view.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        inputs.read(row, table)


class SingleView(View):
    """Detector rows of one camera, already linked to tracks. Boxes stand on the court."""

    def __init__(
        self,
        feet: dict[int, tuple[float, float]],
        seen: dict[int, slice] | None = None,
    ) -> None:
        self.seen = seen or {}
        self.camera = "cam0"
        K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
        # At (0, -20, 4), looking 0.2 down for each metre ahead.
        s, c = 0.2 / np.hypot(1, 0.2), 1 / np.hypot(1, 0.2)
        R = np.array([[1.0, 0, 0], [0, -s, -c], [0, c, -s]])
        t = -R @ np.array([0, -20.0, 4])
        S = np.diag([*SCALE, 1])
        S[:2, 2] = (SCALE - 1) * 0.5
        self.table = dict(frame=np.arange(0, 40, 2), K=S @ K, R=R, t=t)
        self.boxes: np.ndarray = np.zeros((len(feet), 40, 4), np.float32)
        for i, (x, y) in enumerate(feet.values()):
            p = K @ (R @ np.array([x, y, 0]) + t)
            u, v = p[:2] / p[2]
            self.boxes[i] = [u - 20, v - 100, u + 20, v]
        self.feet = feet

    def candidates(
        self, camera: PinholeCamera, checkpoint: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.feet)
        rows = np.arange(n * 40).reshape(40, n).T.copy()
        for i, frames in self.seen.items():
            rows[i, np.setdiff1d(np.arange(40), np.arange(40)[frames])] = -1
        keypoints: np.ndarray = np.full((n * 40, 17, 3), [700.0, 400, 0.9], np.float32)
        used: np.ndarray = np.ones(rows.shape, bool)
        return self.boxes, rows, keypoints, self.boxes, rows, used


def test_one_player_per_side_leaves_the_other_slot_empty() -> None:
    # A second person stands beside the near player for the whole clip.
    view = SingleView({0: (2.0, -12.0), 1: (-3.0, -13.0), 2: (-1.0, 11.0)})
    arrays, choices = observe(view, view.table, Path(), per_side=1)
    held = (arrays["rows"] >= 0).all(0)
    assert held.tolist() == arrays["player_slots"].tolist()
    assert held.tolist()[2:] == [True, False]
    assert held[:2].sum() == 1
    assert not arrays["valid"][:, ~held].any()
    assert choices["undetected_sides"] == []
    four, choices = observe(view, view.table, Path())
    assert (four["rows"] >= 0).all(0).tolist() == [True, True, True, False]
    assert four["player_slots"].all() and "undetected_sides" not in choices


def test_a_side_without_a_player_is_named() -> None:
    view = SingleView({0: (2.0, -12.0)})
    arrays, choices = observe(view, view.table, Path(), per_side=1)
    assert choices["undetected_sides"] == ["far"]
    assert arrays["player_slots"].tolist() == [False, True, True, False]
    assert arrays["rows"][:3, 1].tolist() == [0, 2, 4]
    assert not arrays["valid"][:, 2].any()


def test_travel_in_the_image_ignores_a_box_cut_at_the_hips() -> None:
    # 85 px stand for 1.7 m. The second box is cut, the third is 60 px aside.
    boxes = np.array(
        [[[100, 50, 140, 135]], [[100, 50, 140, 95]], [[160, 50, 200, 135]]]
    )
    travel = in_image(boxes)
    whole, others, now = np.array([0, 0]), np.array([1, 2]), np.array([0, 0])
    assert travel(whole, now, others, now).tolist() == pytest.approx([0, 1.2])
    assert travel(others, now, whole, now).tolist() == pytest.approx([0, 1.2])


@pytest.mark.parametrize(
    ("second_x", "joining", "whole"),
    [(-1.0, "ground", False), (-1.0, "image", True), (4.0, "image", False)],
)
def test_far_player_with_blurred_legs_stays_one_track_in_the_image_only(
    second_x: float, joining: Joining, whole: bool
) -> None:
    # The far player is tracked twice. The second track has boxes without the legs.
    view = SingleView(
        {0: (2.0, -12.0), 1: (-1.0, 11.0), 2: (second_x, 11.0)},
        {1: slice(0, 24), 2: slice(24, 40)},
    )
    view.boxes[2, :, 3] -= 30
    arrays, choices = observe(view, view.table, Path(), per_side=1, joining=joining)
    far = arrays["rows"][:, 2:].max(1) >= 0
    assert far[:12].all() and far[12:].tolist() == [whole] * 8
    assert choices["dropped"] == ([] if whole else [2])
