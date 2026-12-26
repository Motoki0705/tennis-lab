"""Which clips of a match may be opened, who is who, and the clocks of the cameras."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.source import EXCLUDED
from src.tasks.mono_scene_fm.multiview import inspect_match
from src.tasks.mono_scene_fm.multiview.inspect_match import (
    Reconstruction,
    annotated_ball,
    ball_arrays,
    clocks,
    permitted,
    positions,
    seats,
)
from src.tennis_scene.ball_positions import STATES
from src.tennis_scene.camera_clock import CameraClock, ClipClock
from src.tennis_scene.match_layout import MatchLayout


def layout(tmp_path: Path, match: str) -> MatchLayout:
    root = tmp_path / match
    for name in ("clip_001", "clip_002", "clip_003", *EXCLUDED):
        (root / "clips" / name).mkdir(parents=True)
    return MatchLayout(root)


def frozen(monkeypatch: pytest.MonkeyPatch, digest: str) -> None:
    """clip_001 is for training, clip_002 for validation, clip_003 for the test."""
    names = dict(clip_001="train", clip_002="val", clip_003="test")
    names |= dict.fromkeys(EXCLUDED, "train")
    splits = SimpleNamespace(assignments=lambda: names)
    monkeypatch.setattr(inspect_match, "read_match_splits", lambda _: (splits, digest))


def test_the_test_clips_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = layout(tmp_path, "match_001")
    frozen(monkeypatch, inspect_match.SPLIT_SHA)
    assert EXCLUDED and permitted(files) == dict(clip_001="train", clip_002="val")
    match = Reconstruction(files, permitted(files), {})
    assert match.names == ["match_001-clip_001", "match_001-clip_002"]
    for name in ("clip_003", *EXCLUDED):
        with pytest.raises(ValueError, match="Forbidden"):
            match.read(f"match_001-{name}")
    with pytest.raises(ValueError, match="no scene"):
        match.read("match_001-clip_001")


def test_the_split_of_match_001_must_be_the_frozen_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = layout(tmp_path, "match_001")
    with pytest.raises(FileNotFoundError):
        permitted(files)
    frozen(monkeypatch, "0" * 64)
    with pytest.raises(ValueError, match="frozen split"):
        permitted(files)


def test_a_match_without_a_split_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = layout(tmp_path, "match_007")
    assert set(permitted(files).values()) == {None}
    assert len(permitted(files)) == 3 + len(EXCLUDED)
    files.evaluation_splits_json.parent.mkdir()
    files.evaluation_splits_json.write_text("{}")
    frozen(monkeypatch, "0" * 64)
    assert "clip_003" not in permitted(files)


def write_split(files: MatchLayout, **splits: list[str]) -> bytes:
    document = dict(match_id=files.match_id, schema_version=1, splits=splits)
    files.evaluation_splits_json.parent.mkdir(exist_ok=True)
    files.evaluation_splits_json.write_text(json.dumps(document))
    return files.evaluation_splits_json.read_bytes()


def test_a_new_match_is_read_only_by_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pipeline puts every clip of a new match into the test split."""
    files = layout(tmp_path, "match_007")
    names = files.clip_names()
    before = write_split(files, train=[], val=[], test=list(names))
    assert permitted(files) == {}
    assert permitted(files, "match_007") == dict.fromkeys(names)
    with pytest.raises(ValueError, match="not the undecided match match_008"):
        permitted(files, "match_008")
    files.manifest_json.write_text(json.dumps(dict(clips=[])))
    match = Reconstruction.open(files.root, undecided="match_007")
    assert match.undecided and len(match.names) == len(names)
    assert "not decided yet" in capsys.readouterr().out
    assert files.evaluation_splits_json.read_bytes() == before


def test_a_decided_split_stays_although_the_match_is_named(tmp_path: Path) -> None:
    files = layout(tmp_path, "match_007")
    with pytest.raises(FileNotFoundError):
        permitted(files, "match_007")
    first, *rest = files.clip_names()
    write_split(files, train=[first], val=[], test=list(rest))
    with pytest.raises(ValueError, match="somebody decided"):
        permitted(files, "match_007")


def test_the_frozen_split_cannot_be_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = layout(tmp_path, "match_001")
    write_split(files, train=[], val=[], test=list(files.clip_names()))
    with pytest.raises(ValueError, match="not the undecided match"):
        permitted(files, "match_001")
    frozen(monkeypatch, inspect_match.SPLIT_SHA)
    with pytest.raises(ValueError, match="not the undecided match"):
        permitted(files, "match_001")


@pytest.mark.parametrize(
    ("camera_y", "expected"), [(-20.0, [3, 1, 0, 2]), (20.0, [2, 0, 1, 3])]
)
def test_players_are_named_as_the_first_camera_sees_them(
    camera_y: float, expected: list[int]
) -> None:
    """From -Y, +X is at the right. From +Y, everything turns around."""
    x: np.ndarray = np.array([3.0, 2.0, 5.0, -4.0])[:, None, None] * np.ones((4, 5, 17))
    valid: np.ndarray = np.ones(x.shape, bool)
    x[1, :2], valid[1, :2] = -99, False  # a missing time has no place
    order, who = seats((1, -1, 1, -1), x, valid, camera_y)
    assert order.tolist() == expected
    assert who == ("near-a", "near-b", "far-a", "far-b")


def test_one_player_per_side_has_no_letter() -> None:
    x: np.ndarray = np.zeros((2, 5, 17))
    order, who = seats((1, -1), x, x == 0, -20.0)
    assert (order.tolist(), who) == ([1, 0], ("near", "far"))
    with pytest.raises(ValueError, match="per side"):
        seats((1, 1), x, x == 0, -20.0)


@pytest.mark.parametrize(
    ("camera_y", "expected", "names"),
    [
        (-20.0, [0, 2, 1], ("near", "far-a", "far-b")),
        (20.0, [1, 2, 0], ("near-a", "near-b", "far")),
    ],
)
def test_only_the_side_of_two_players_has_letters(
    camera_y: float, expected: list[int], names: tuple[str, ...]
) -> None:
    x = np.array([1.0, 3.0, -2.0])[:, None, None] * np.ones((3, 5, 17))
    order, who = seats((-1, 1, 1), x, x != 0, camera_y)
    assert (order.tolist(), who) == (expected, names)
    with pytest.raises(ValueError, match="per side"):
        seats((1, 1, 1), x, x != 0, camera_y)


def clip_clock(status: Literal["applied", "imprecise"]) -> ClipClock:
    """Six frames, whose instants cam1 shows 1.5 of its frames later."""
    camera = dict(
        offset_sec=0.0, source_fps=60.0, source_frame_start=60, source_frame_end=65
    )
    ids = ("cam0", "cam1")
    return CameraClock(ids, status, (0.0, 1.5 / 60), (0.0, 0.0), {}).for_clip(
        dict(
            camera_ids=list(ids),
            num_frames=6,
            fps=60.0,
            global_start_sec=1.0,
            cameras=[dict(camera, camera_id=c) for c in ids],
        )
    )


def test_equal_frames_without_a_clock() -> None:
    """Of a scene made before the clocks, and of a clock that was not accepted."""
    for own in (positions(None, 6, 2), positions(clip_clock("imprecise"), 6, 2)):
        assert own.tolist() == [[0, 1, 2, 3, 4, 5]] * 2
        np.testing.assert_array_equal(clocks(own)[0, 1], [0, 1, 2, 3, 4, 5])


def test_the_clock_of_the_match_chooses_the_frames() -> None:
    own = positions(clip_clock("applied"), 6, 2)
    assert own[0].tolist() == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(own[1], [1.5, 2.5, 3.5, 4.5, np.nan, np.nan])
    np.testing.assert_allclose(clocks(own)[0, 1], np.arange(6) + 1.5)
    with pytest.raises(ValueError, match="Unexpected camera clock"):
        positions(clip_clock("applied"), 6, 3)


def test_a_clock_leads_there_and_back() -> None:
    """cam1 shows at its frame n + 1.5 what cam0 shows at n. Its last frames end the
    known part, and cam2 is late, so that it starts within the clip."""
    time: np.ndarray = np.arange(6.0)
    late = np.where(time >= 2, time - 2, np.nan)
    early = np.where(time + 1.5 <= 5, time + 1.5, np.nan)
    frame = clocks(np.stack([time, early, late]))
    np.testing.assert_allclose(frame[0, 1], time + 1.5)
    np.testing.assert_allclose(frame[1, 0], time - 1.5)
    np.testing.assert_allclose(frame[0, 2], time - 2)
    np.testing.assert_allclose(frame[2, 0], time + 2)
    assert np.isnan(frame[1, 2]).all()  # not needed, and not known
    with pytest.raises(ValueError, match="one stretch"):
        clocks(np.stack([time, np.where(time == 3, np.nan, time)]))


def test_the_ball_of_a_late_view_is_that_of_the_first_camera_then() -> None:
    """The ball flies one metre per frame, and cam1 shows frame n of cam0 at n + 1."""
    time: np.ndarray = np.arange(6.0)
    flight = np.stack([time, 0 * time, 0 * time + 2], 1).astype(np.float32)
    known = time != 5
    scene = dict(ball_3d=flight, ball_3d_valid=known)
    used: np.ndarray = np.ones((2, 6), bool)
    error: np.ndarray = np.zeros((2, 6), np.float32)
    ball = ball_arrays(scene, used, error, clocks(np.stack([time, time + 1])))
    np.testing.assert_allclose(ball["ball_3d"][1, 1:5, 0], [0, 1, 2, 3])
    assert ball["valid"][0].tolist() == known.tolist()
    assert not ball["valid"][1, 0]  # before the first frame of cam0


def test_only_an_observed_ball_is_no_guess() -> None:
    status = np.array([[STATES.index("observed"), STATES.index("estimated"), 0]])
    present = np.array([[True, True, False]])
    payload = dict(uv_px=np.ones((1, 3, 2)), status=status, position_present=present)
    schema = dict(output_schema="match_ball_positions")
    store: Any = SimpleNamespace(payload=lambda _: (payload, schema))
    (uv,), (guessed,) = annotated_ball(store)
    assert np.isfinite(uv).all(1).tolist() == [True, True, False]
    assert guessed.tolist() == [False, True, False]


def test_play_starts_at_the_toss_only_with_a_teacher(tmp_path: Path) -> None:
    match = Reconstruction(layout(tmp_path, "match_007"), {}, {})
    assert match.points("clip_001", ()) == ([], "serve")
    path = tmp_path / "clip_001-cam0.npz"
    np.savez(path, ball_intervals=np.array([[65, 326]]))
    rows = [
        dict(clip="clip_001", camera=c, file=path.name, sha256=s)
        for c, s in (("cam0", inspect_match.file_sha256(path)), ("cam1", "0" * 64))
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(examples=rows)))
    match = Reconstruction(match.layout, {}, {}, tmp_path)
    assert match.points("clip_001", ()) == (
        [dict(clip="clip_001", release=dict(frame=65), end_frame=326)],
        "release",
    )
