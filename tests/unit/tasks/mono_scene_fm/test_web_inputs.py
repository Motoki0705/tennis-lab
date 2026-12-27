"""E026 Web version: time table, cuts, slots, hidden detections and stored inputs."""

import json
from fractions import Fraction
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.tasks.mono_scene_fm.web import segments
from src.tasks.mono_scene_fm.web.build import (
    ball_point,
    hidden_times,
    observations,
    timetable,
)
from src.tasks.mono_scene_fm.web.data import same_backbone
from src.tasks.mono_scene_fm.web.store import WebInputs
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera


def camera() -> PinholeCamera:
    """5 m high, 24 m behind the net on the near side, looking down along +Y."""
    pitch = np.deg2rad(14)
    c, s = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]])
    center = np.array([0.0, -24, 5])
    k = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
    return PinholeCamera("cam0", k, rotation, -rotation @ center)


def test_25_fps_repeats_the_earlier_frame_on_ties() -> None:
    # Times k/30 s are 0, 0.83, 1.67, 2.5, 3.33 and 4.17 source frames.
    table = timetable(1000 + 40 * np.arange(5), Fraction(1, 1000), Fraction(25))
    assert table["frame"].tolist() == [0, 1, 2, 2, 3, 4]
    assert table["pts"].tolist() == [1000, 1040, 1080, 1080, 1120, 1160]
    np.testing.assert_allclose(table["patch_center_s"], [0.5 / 30, 2.5 / 30, 4.5 / 30])
    # An odd length ends in a patch with a single frame.
    odd = timetable(np.arange(6), Fraction(1, 60), Fraction(60))
    assert odd["frame"].tolist() == [0, 2, 4] and odd["patch_center_s"][1] == 2 / 30
    with pytest.raises(ValueError, match="increasing"):
        timetable(np.array([3, 3]), Fraction(1, 60), Fraction(60))


def test_hidden_half_seconds_follow_source_time_and_video_phase() -> None:
    # SHA-256 integer 7 has phase 2: seconds [1, 1.5) and [3.5, 4) are hidden.
    pts: np.ndarray = 90 + np.arange(0, 45, 1)
    hidden = hidden_times(pts, 90, Fraction(1, 10), "7")
    assert np.flatnonzero(hidden).tolist() == [10, 11, 12, 13, 14, 35, 36, 37, 38, 39]


@pytest.mark.parametrize(
    ("change", "used"),
    [
        ({}, True),
        ({"occluded": None}, True),
        ({"occluded": True}, False),
        ({"kind": "occlusion_estimated"}, False),
        ({"reviewed": None}, False),
        ({"is_target": False}, False),
        ({"has_blocking_note": True}, False),
        ({"count": 2}, False),
    ],
)
def test_only_reviewed_visible_single_balls_become_teachers(change, used) -> None:
    item: dict = dict(
        is_target=True,
        reviewed=True,
        has_blocking_note=False,
        kind="observed",
        occluded=False,
        count=1,
    )
    item.update(change)
    ball = SimpleNamespace(
        kind=item["kind"], occluded=item["occluded"], xy_image=(3.0, 7.0)
    )
    item["balls"] = (ball,) * item["count"]
    assert ball_point(SimpleNamespace(**item)) == ((3.0, 7.0) if used else None)


class Clip:
    fps = Fraction(30)
    time_base = Fraction(1, 30)

    def __init__(self, count: int):
        self.rows = [SimpleNamespace(pts=500 + i) for i in range(count)]

    def __getitem__(self, i: int):
        ball = SimpleNamespace(kind="observed", occluded=False, xy_image=(20.0, i))
        return SimpleNamespace(
            is_target=True, reviewed=True, has_blocking_note=False, balls=(ball,)
        )


def pose(count: int, ground) -> dict:
    """Two players with 100 px boxes standing at ground(frame) -> [2, xy]."""
    boxes = np.zeros((count, 2, 4))
    for i in range(count):
        uv, _ = camera().project(np.column_stack((ground(i), np.zeros(2))))
        boxes[i] = np.column_stack((uv - (20, 100), uv + (20, 0)))
    keypoints = np.full((count, 2, 17, 3), 0.9)
    keypoints[..., :2] = (99.5, 199.5)
    return dict(
        boxes_xyxy=boxes, keypoints=keypoints, observed=np.ones((count, 2), bool)
    )


def test_segment_slots_confidence_and_pixels() -> None:
    # Player 0 is far and right (slot 3). Player 1 is near and left (slot 0).
    data = pose(80, lambda i: np.array([[2.0, 12], [-1.5, -11]]))
    data["boxes_xyxy"][:20] = np.nan  # an earlier shot must not be read
    data["observed"][30, 1] = False
    data["keypoints"][31, 0, 5, 2] = 1.04
    data["keypoints"][31, 0, 6, 2] = 0.149
    data["keypoints"][31, 0, 7, 0] = -0.1
    table, counts = observations(data, Clip(80), camera(), "0", "train", (20, 80))
    assert table["frame"][[0, -1]].tolist() == [20, 79]
    assert table["player_slots"].tolist() == [True, False, False, True]
    assert table["valid"][10].sum(-1).tolist() == [0, 0, 0, 17]
    assert table["valid"][11].sum(-1).tolist() == [17, 0, 0, 15]
    assert table["score"][11, 3, 5] == 1 and counts["capped_scores"] == 1
    # (u + 0.5) * 0.6 - 0.5 and (v + 0.5) * 448 / 720 - 0.5.
    np.testing.assert_allclose(table["uv"][11, 0, 0], [59.5, 200 * 448 / 720 - 0.5])
    np.testing.assert_allclose(table["ball"][4], [11.8, 24.5 * 448 / 720 - 0.5, 1, 1])
    assert not table["hidden"].any() and counts["ball_frames"] == 60


def test_val_slots_never_use_hidden_observations() -> None:
    # Phase 0 hides frames 0-14. The near left player starts on the far right side
    # there and has only five visible times.
    def ground(i: int):
        return np.array([[4.0 if i < 15 else -4.0, -11], [0.5, 12]])

    data = pose(60, ground)
    data["observed"][20:, 0] = False
    table, counts = observations(data, Clip(60), camera(), "0", "val", (0, 60))
    assert table["hidden"].tolist() == [True] * 15 + [False] * 45
    assert table["player_slots"].tolist() == [True, False, False, True]
    assert counts["hidden_limbs"] == 15 * 2 * 12 and counts["hidden_balls"] == 15
    table, _ = observations(data, Clip(60), camera(), "0", "train", (0, 60))
    assert table["player_slots"].tolist() == [False, True, False, True]


def test_two_players_on_one_side_stop_the_build() -> None:
    data = pose(40, lambda i: np.array([[2.0, -12], [-1.5, -11]]))
    with pytest.raises(ValueError, match="both sides"):
        observations(data, Clip(40), camera(), "0", "train", (0, 40))


def test_a_cut_needs_a_changed_player_and_a_lost_track() -> None:
    rng = np.random.default_rng(3)
    court = rng.integers(90, 110, (720, 1280), dtype=np.uint8)
    player = cv2.resize(rng.integers(0, 255, (12, 5), dtype=np.uint8), (100, 240))
    boxes, pictures = np.zeros((24, 1, 4)), []
    for i in range(24):
        x = 300 if i < 16 else 800
        image = court.copy()
        image[300:540, x : x + 100] = player if i < 16 else player[::-1]
        if i >= 8:  # A score panel appears. The player and the track continue.
            image[:200, :400] = 230
        boxes[i, 0] = (x, 300, x + 100, 540)
        pictures.append(cv2.imencode(".jpg", image)[1].tobytes())
    observed: np.ndarray = np.ones((24, 1), bool)
    observed[16:18] = False
    found = segments.find_cuts(pictures, boxes, observed)
    assert [(c["frame"], c["cut"]) for c in found] == [(8, False), (16, True)]
    assert found[0]["similarity"][0] > 0.95 and found[1]["tracker_lost"]


def test_longest_shot_places_every_player_and_skips_a_fade() -> None:
    found = segments.shots(100, [30, 64], (60, 70))
    assert [(s["start"], s["stop"], s["ends_by"]) for s in found] == [
        (0, 30, "cut"),
        (30, 60, "cross-fade"),
        (70, 100, "end"),
    ]
    grounded: np.ndarray = np.ones((2, 100), bool)
    assert segments.longest(found, grounded)["start"] == 0  # earliest of a tie
    grounded[1, :35] = False
    assert segments.longest(found, grounded)["start"] == 30
    grounded[1] = False
    with pytest.raises(ValueError, match="places every"):
        segments.longest(found, grounded)


def test_line_offset_measures_a_moved_camera() -> None:
    gray: np.ndarray = np.full((720, 1280), 80, np.uint8)
    for line in segments.COURT_LINES:
        ends = np.column_stack((np.linspace(line[0], line[1], 50), np.zeros(50)))
        uv, _ = camera().project(ends)
        points = np.round(uv * 16).astype(np.int32)
        cv2.polylines(gray, [points], False, 220, 3, cv2.LINE_AA, 4)
    exact = segments.line_offsets(gray, camera())
    assert exact["median_px"] <= 0.5 and exact["found"] > 0.9
    moved = camera()
    moved.intrinsic[:2, 2] += (6, 6)
    assert 3 <= segments.line_offsets(gray, moved)["median_px"] <= 8.5


@pytest.fixture
def version(tmp_path):
    """One val clip of three output times that show two source JPEGs."""
    shard = tmp_path / "images/shards/a.bin"
    shard.parent.mkdir(parents=True)
    ranges, data = [], b"skip"
    for color in ((250, 10, 20), (30, 240, 40)):  # RGB
        image: np.ndarray = np.full((720, 1280, 3), color[::-1], np.uint8)
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        ranges.append((len(data), len(jpeg)))
        data += jpeg
    shard.write_bytes(data)
    directory = tmp_path / "version"
    directory.mkdir()
    valid: np.ndarray = np.zeros((3, 4, 17), bool)
    valid[:, [1, 2], 5:] = True
    table = dict(
        k=np.arange(3, dtype=np.int32),
        seconds=np.arange(3) / 30,
        frame=np.array([0, 0, 1], np.int32),
        pts=np.array([7, 7, 8]),
        patch_center_s=np.array([0.5, 2]) / 30,
        uv=np.repeat(np.where(valid, np.float32(100), 0)[..., None], 2, -1),
        score=np.where(valid, np.float32(0.5), np.float32(0)),
        valid=valid,
        ball=np.array([[1, 2, 1, 1], [0, 0, 0, 0], [3, 4, 1, 1]], np.float32),
        player_slots=np.array([False, True, True, False]),
        hidden=np.array([False, False, True]),
        half_turn=np.array(False),
        jpeg=np.array([ranges[0], ranges[0], ranges[1]]),
        K=np.array([[540.0, 0, 383.8], [0, 560, 223.8], [0, 0, 1]]),
        R=camera().rotation,
        t=camera().translation,
    )

    def write(**changes) -> WebInputs:
        path = directory / "web_005-cam0.npz"
        np.savez(path, **(table | changes.pop("table", {})))
        row = dict(
            clip="web_005",
            camera="cam0",
            split="val",
            frames=3,
            players=2,
            video_key="7",
            file=path.name,
            sha256=file_sha256(path),
            media="shards/a.bin",
            media_sha256=file_sha256(shard),
        )
        rows = [row | changes, *changes.pop("more", [])]
        manifest = directory / "manifest.json"
        manifest.write_text(
            json.dumps(dict(schema_version=1, version="web-fixed34-v1", examples=rows))
        )
        return WebInputs(directory, tmp_path / "images", digest=file_sha256(manifest))

    return write


def test_stored_clip_becomes_rgb_and_a_web_example(version) -> None:
    source = version()
    (row,) = source.split("val")
    table = source.read(row)
    rgb = source.decode(row, table)
    assert rgb.shape == (3, 448, 768, 3) and np.array_equal(rgb[0], rgb[1])
    np.testing.assert_allclose(
        rgb[[0, 2], 200, 300], [[250, 10, 20], [30, 240, 40]], atol=3
    )
    sample = source.example(row, table, ())
    assert sample.name == "web_005" and sample.player_slots == (
        False,
        True,
        True,
        False,
    )
    assert sample.pose.joints[2, 1, 6].tolist() == [100, 100, 0.5, 1]
    np.testing.assert_allclose(
        sample.pose.camera[:, 6], camera().translation, rtol=1e-6
    )
    with pytest.raises(ValueError, match="requires"):
        WebInputs(source.directory, digest=source.manifest_sha).video(row)


@pytest.mark.parametrize(
    "changes",
    [
        dict(table=dict(player_slots=np.array([True, False, True, False]))),
        dict(table=dict(ball=np.full((3, 4), 0.5, np.float32))),
        dict(table=dict(hidden=np.zeros(3, bool))),  # val without hidden points
        dict(split="train"),  # hidden points in train
        dict(players=4),
    ],
)
def test_inconsistent_observations_are_refused(version, changes) -> None:
    source = version(**changes)
    with pytest.raises(ValueError, match="invalid Web observations"):
        source.read(source.rows[0])


def test_changed_bytes_and_test_clips_are_refused(version) -> None:
    source = version()
    (source.directory / "web_005-cam0.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256|sha256|checksum|digest"):
        source.read(source.rows[0])
    with pytest.raises(ValueError, match="crosses splits"):
        version(split="test")


def test_extraction_settings_must_match_the_match_features() -> None:
    match = dict(version="a", git_commit="1", chunk=64, model="m", torch="2.15.0")
    same_backbone(match | dict(version="b", git_commit="2"), match)
    with pytest.raises(ValueError, match="chunk"):
        same_backbone(match | dict(chunk=32), match)
