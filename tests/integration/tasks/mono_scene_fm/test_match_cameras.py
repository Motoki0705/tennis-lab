"""A match whose pictures moved against the calibration that replaces its cameras."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.tasks.mono_scene_fm.multiview import (
    fill_poses,
    filling,
    match_ball,
    match_cameras,
    placement,
)
from src.tasks.mono_scene_fm.multiview.filling import Drawn
from src.tasks.mono_scene_fm.multiview.lens import LensCamera
from src.tasks.mono_scene_fm.multiview.match_cameras import (
    MatchCameras,
    Motion,
    corrected_clock,
    from_motion,
    from_solved,
)
from src.tasks.mono_scene_fm.multiview.match_clips import MatchClips
from src.tasks.mono_scene_fm.multiview.match_players import (
    VERSION,
    draw,
    fills_of,
    held,
    locate,
    write,
)
from src.tasks.mono_scene_fm.multiview.match_poses import in_pictures, requested
from src.tasks.mono_scene_fm.multiview.players import Views, load_tracked
from src.tasks.mono_scene_fm.multiview.source import FPS
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodySelection,
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.types import BodyRecoveryRequest
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_match_players import (
    MODEL,
    NAME,
    boxes,
    clock,
    match_clock,
    pose_model,
    save_match,
)
from tests.support.tasks.mono_scene_fm.two_players import (
    DELAY,
    FRAMES,
    cameras,
    joints,
    observations,
)

# [view, frame, 2] a constant part and a drift.
OFF = np.array([[0.6, -0.6], [-0.4, -0.9], [0.0, 2.0]])[:, None] * (
    1 + np.arange(FRAMES)[:, None] / FRAMES
)


def moved(views: Views) -> Views:
    """The same people in the pictures of cameras that are off by ``OFF``."""
    detections, poses = [], []
    points: np.ndarray
    for found, pose, off in zip(views.detections, views.poses, OFF, strict=True):
        by = np.repeat(off, np.diff(found.frame_offsets), axis=0).astype(np.float32)
        points = pose.keypoints.copy()
        points[..., :2] += by[:, None]
        detections.append(replace(found, boxes_xyxy=found.boxes_xyxy + np.tile(by, 2)))
        poses.append(replace(pose, keypoints=points))
    return replace(views, detections=tuple(detections), poses=tuple(poses))


def camera_file(root: Path, views: Views, **changed: Any) -> Path:
    at = [*range(0, FRAMES, 6), FRAMES - 1]
    record = dict(
        version=match_cameras.VERSION,
        match="match_007",
        size=[1920, 1080],
        cameras=[
            dict(
                camera_id=c.camera_id,
                K=c.intrinsic.tolist(),
                R=c.rotation.tolist(),
                t=c.translation.tolist(),
            )
            for c in views.cameras
        ],
        off=dict(clip_000=[dict(frame=at, px=o[at].tolist()) for o in OFF]),
    )
    path = root / "cameras.json"
    path.write_text(json.dumps(record | changed))
    return path


def test_the_motion_is_taken_off_once(tmp_path: Path) -> None:
    views = observations(missing=(1, 30))
    pictures = moved(views)
    match = save_match(tmp_path, pictures)
    clips = MatchClips(match, cameras=camera_file(tmp_path, views))
    clip = clips.read(NAME)
    np.testing.assert_allclose(clip.motion.shift, OFF, atol=1e-9)
    assert not clip.motion.turn.any()
    for a, b, c, d in zip(
        clip.views.poses, views.poses, clip.pictures.poses, pictures.poses, strict=True
    ):
        np.testing.assert_allclose(a.keypoints, b.keypoints, atol=2e-3)
        np.testing.assert_array_equal(c.keypoints, d.keypoints)
    for a, b in zip(clip.views.detections, views.detections, strict=True):
        np.testing.assert_allclose(a.boxes_xyxy, b.boxes_xyxy, atol=2e-3)
    assert clips.provenance()["cameras_sha256"] == clips.held.sha256  # type: ignore[union-attr]

    # Without the file the same match keeps its own cameras and pixels.
    plain = MatchClips(match).read(NAME)
    assert plain.views is plain.pictures and not plain.motion.shift.any()


LENS = (-0.029, 0.026)


@pytest.mark.parametrize("bend", [None, LENS])
def test_a_turn_is_taken_off_where_the_point_lies(
    bend: tuple[float, float] | None,
) -> None:
    """A camera that turned by less than 0.2 degrees, against its projection.

    Its lens stays with the picture, so the ray turns before it is bent.
    """
    rng = np.random.default_rng(1)
    turn = rng.uniform(-0.003, 0.003, (3, FRAMES, 3))
    lenses = (
        {}
        if bend is None
        else {v: LensCamera(c, "radial", bend) for v, c in enumerate(cameras())}
    )
    motion = Motion(cameras(), np.zeros((3, FRAMES, 2)), turn, lenses)
    points = joints(np.zeros(1))[0].reshape(-1, 3)
    size = 0.0
    for v, camera in enumerate(cameras()):
        frame = np.array([4, 40])
        still = np.tile(camera.project(points)[0], (2, 1, 1))
        seen = []
        for t in frame:
            by = Rotation.from_rotvec(-turn[v, t]).as_matrix()
            turned = replace(
                camera,
                rotation=by @ camera.rotation,
                translation=by @ camera.translation,
            )
            lens = LensCamera(turned, "radial", bend or (0.0, 0.0))
            seen.append(lens.project(points)[0])
        filmed, view = np.stack(seen), np.full(2, v)
        size = max(size, np.abs(filmed - still).max())
        np.testing.assert_allclose(motion.held(view, frame, filmed), still, atol=0.02)
        again = motion.filmed(view, frame, motion.held(view, frame, filmed))
        np.testing.assert_allclose(again, filmed, atol=1e-6)
    assert size > 2


def test_a_drawn_box_lies_on_the_person_in_the_video(tmp_path: Path) -> None:
    """The box is drawn for the cameras, read in the video, and used on the cameras."""
    views = observations(missing=(1, 30))
    match = save_match(tmp_path, moved(views))
    clip = MatchClips(match, cameras=camera_file(tmp_path, views)).read(NAME)
    draw(clip, tmp_path / "boxes.npz")
    with np.load(tmp_path / "boxes.npz") as z:
        data = dict(z)
    at = np.flatnonzero((data["view"] == 1) & (data["frame"] == 30))
    (row,) = at[data["player"][at] == 0]
    body = views.cameras[1].project(joints(np.array([30 - DELAY[1]]))[0, 0])[0]
    seen = body + OFF[1, 30]
    box = data["boxes"][row]
    assert (box[:2] < seen.min(0)).all() and (box[2:] > seen.max(0)).all()
    # The same people in pictures that never moved get the same boxes, OFF apart.
    still = MatchClips(save_match(tmp_path / "still", views)).read(NAME)
    draw(still, tmp_path / "still.npz")
    with np.load(tmp_path / "still.npz") as z:
        for k in ("player", "view", "frame"):
            np.testing.assert_array_equal(z[k], data[k])
        apart = data["boxes"] - z["boxes"]
    by = OFF[data["view"], data["frame"]]
    np.testing.assert_allclose(apart, np.tile(by, 2), atol=0.02)
    # The known boxes are those of the pipeline, for the same pictures.
    known = np.concatenate([d.boxes_xyxy for d in clip.pictures.detections])
    assert all((known == b).all(1).any() for b in data["known_boxes"])

    count = len(data["view"])
    keypoints = np.concatenate(
        [np.tile(seen, (count, 1, 1)), np.ones((count, 17, 1))], -1
    )
    read = Drawn(
        model_identity="model",
        index=np.arange(count),
        player=data["player"],
        view=data["view"],
        frame=data["frame"],
        boxes=data["boxes"],
        keypoints=keypoints.astype(np.float32),
        reference_views=data["reference_views"],
        reference_frames=data["reference_frames"],
    )
    used = held(read, clip)
    np.testing.assert_allclose(used.keypoints[row, :, :2], body, atol=1e-3)
    assert read.keypoints[row, 0, 0] == np.float32(seen[0, 0])


def test_the_body_model_reads_the_pixels_of_the_video() -> None:
    frames = np.array([3, 4, 9])
    points: np.ndarray = np.ones((3, 17, 3), np.float32)
    request = BodyRecoveryRequest(
        Path("cam2.mp4"), frames, points, points[:, 0] * 50, (1920, 1080), np.eye(3)
    )
    chosen = BodyViewSelectionOutput((BodySelection(0, "cam2", (request,), (3,)),))
    motion = Motion(cameras(), OFF, np.zeros((3, FRAMES, 3)))
    (person,) = in_pictures(chosen, motion).selections
    (found,) = person.requests
    np.testing.assert_allclose(found.keypoints[:, 5, 1], 1 + OFF[2, frames, 1], 1e-6)
    np.testing.assert_allclose(found.boxes_xys[:, 1], 50 + OFF[2, frames, 1], 1e-6)
    assert (found.boxes_xys[:, 2] == 50).all() and (found.keypoints[..., 2] == 1).all()


def test_a_camera_file_belongs_to_one_match_and_covers_the_clip(tmp_path: Path) -> None:
    views = observations(missing=(-1, -1))
    with pytest.raises(ValueError, match="expected match-cameras-v1 of match_008"):
        MatchCameras(camera_file(tmp_path, views), "match_008")
    short = dict(clip_000=[dict(frame=[0, 6], px=[[0, 0], [0, 0]])] * 3)
    found = MatchCameras(camera_file(tmp_path, views, off=short), "match_007")
    with pytest.raises(ValueError, match="does not cover"):
        found.motion("clip_000", FRAMES)


def solved_file(root: Path, views: Views, digest: str, **changed: Any) -> Path:
    """As the calibration of a match comes: turns, and clocks that replace the old."""
    turn = [0.05, -0.02, 0.03]
    inside = dict(frame=[0, 30, FRAMES - 1], turn_deg=[turn, turn, [0.1, 0, 0]])
    rows: dict[str, Any] = {c.camera_id: dict(turn_deg=turn) for c in views.cameras}
    rows["cam1"] = dict(turn_deg=[9.0, 9.0, 9.0], inside=inside)
    record = dict(
        version=match_cameras.SOLVED,
        match="match_007",
        picture=[1920, 1080],
        cameras=[
            dict(
                camera_id=c.camera_id,
                K=c.intrinsic.tolist(),
                R=c.rotation.tolist(),
                t=c.translation.tolist(),
                lens=dict(model="none", k=[0.0, 0.0]),
            )
            for c in views.cameras
        ],
        clock=dict(
            offset_sec=(DELAY / FPS).tolist(), rate=[0.0] * 3, jumps=[], replaces=digest
        )
        | changed,
        fit=dict(clips=["clip_000"]),
        motion=dict(sha256="0" * 64),
        clips=dict(clip_000=dict(cameras=rows)),
    )
    path = root / "calibration.json"
    path.write_text(json.dumps(record))
    return path


def test_a_solved_calibration_brings_its_lenses(tmp_path: Path) -> None:
    """Without one, neither the file nor the points know of lenses."""
    views = observations(missing=(-1, -1))
    path = solved_file(tmp_path, views, "")
    plain, record = from_solved(path), json.loads(path.read_text())
    assert not any("lens" in c for c in plain["cameras"])
    record["cameras"][1]["lens"] = dict(model="radial", k=LENS, meaning="as filmed")
    path.write_text(json.dumps(record))
    made = from_solved(path)
    assert [c.get("lens") for c in made["cameras"]] == [None, list(LENS), None]

    file = tmp_path / "cameras.json"
    clip = np.arange(FRAMES)
    view: np.ndarray = np.repeat([0, 1, 2], FRAMES // 3)
    uv = np.random.default_rng(2).uniform(0, 1080, (FRAMES, 4, 2)).astype(np.float32)
    uv[:, 3] = np.nan
    found = []
    for row in (plain, made):
        file.write_text(json.dumps(row))
        motion = MatchCameras(file, "match_007").motion("clip_000", FRAMES)
        found.append(motion.held(view, clip, uv))
        back = motion.filmed(view, clip, found[-1])
        np.testing.assert_allclose(back, uv, atol=1e-6)
    np.testing.assert_array_equal(found[0], uv - motion.off(view, clip, uv))
    np.testing.assert_array_equal(found[0][view != 1], found[1][view != 1])
    assert np.nanmax(np.abs(found[0] - found[1])[view == 1]) > 2

    file.write_text(
        json.dumps(made | dict(off=dict(clip_000=[dict(px=[1.0, 0.0])] * 3)))
    )
    with pytest.raises(ValueError, match="on which side of a lens"):
        MatchCameras(file, "match_007").motion("clip_000", FRAMES)
    record["cameras"][1]["lens"] = dict(model="fisheye", k=LENS)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="unknown lens of cam1"):
        from_solved(path)


def test_a_solved_calibration_brings_turns_and_clocks(tmp_path: Path) -> None:
    views = observations(missing=(-1, -1))
    jump = dict(camera_id="cam2", source_frame=90, add_frames=1)
    file, later = tmp_path / "clock.json", [0.0, 0.02, -0.01]
    save_json(match_clock(("cam0", "cam1", "cam2")).document(), file)
    made = from_solved(
        solved_file(tmp_path, views, file_sha256(file), jumps=[jump], offset_sec=later)
    )
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps(made))
    found = MatchCameras(path, "match_007")
    motion = found.motion("clip_000", FRAMES)
    assert not motion.shift.any()
    degrees = np.degrees(motion.turn)
    np.testing.assert_allclose(degrees[0], [[0.05, -0.02, 0.03]] * FRAMES)
    np.testing.assert_allclose(degrees[1, [0, 30, 59]], [[0.05, -0.02, 0.03]] * 2 + [[0.1, 0, 0]])  # fmt: skip
    ids, start = ("cam0", "cam1", "cam2"), (60, 60, 60)
    pinned = ClipClock(clock(ids))
    timed, repeats = found.timed(pinned, file, start)
    assert timed.document["offset_sec"] == later
    assert timed.document["timing"] == pinned.document["timing"]
    assert repeats == ((), (), (30,))
    other = ClipClock(pinned.document | dict(clock_sha256="0" * 64))
    with pytest.raises(ValueError, match="others than those of the scene"):
        found.timed(other, file, start)
    save_json(match_clock(ids).document() | dict(report=dict(a=1)), file)
    with pytest.raises(ValueError, match="others than those of the scene"):
        found.timed(pinned, file, start)
    skipped = solved_file(tmp_path, views, "", jumps=[jump | dict(add_frames=-1)])
    with pytest.raises(ValueError, match="only single repeated pictures"):
        from_solved(skipped)


def test_a_measured_correction_is_added_to_the_clocks(tmp_path: Path) -> None:
    views = observations(missing=(-1, -1))
    match = save_match(tmp_path, views)
    file = match / "scene" / "camera_clock.json"
    record = dict(
        version=match_cameras.CLOCK,
        match="match_007",
        camera_ids=["cam0", "cam1", "cam2"],
        replaces=file_sha256(file),
        frames=[0, -0.07, 0.03],
        frames_per_1000_sec=[0, -120.0, 60.0],
        repeats=[],
    )
    path = tmp_path / "correction.json"
    save_json(record, path)
    clock = corrected_clock(match, path)
    before = MatchClips(match).read(NAME).view_frame
    still = dict(clip_000=[dict(frame=[0, FRAMES - 1], px=[[0, 0], [0, 0]])] * 3)
    held = camera_file(tmp_path, views, off=still, clock=clock)
    after = MatchClips(match, cameras=held).read(NAME).view_frame
    # The clip begins one second into the recordings.
    second = (60 + np.arange(FRAMES)) / FPS
    late = np.stack([0 * second, -0.07 - 0.12 * second, 0.03 + 0.06 * second])
    # Outside of a video a clock goes on by one frame per frame.
    np.testing.assert_allclose((after - before)[:, 1:-3], late[:, 1:-3], atol=1e-6)
    save_json(record | dict(replaces="0" * 64), path)
    with pytest.raises(ValueError, match="not a correction of"):
        corrected_clock(match, path)
    save_json(record | dict(frames=[0.1, 0, 0]), path)
    with pytest.raises(ValueError, match="is the reference"):
        corrected_clock(match, path)


def located(clips: MatchClips, views: Views, root: Path) -> dict[str, np.ndarray]:
    drawn = boxes(clips, root / "boxes")
    fill_poses.read(clips, drawn, root / "drawn", pose_model(views), MODEL)
    work = partial(locate, fills=fills_of(clips, drawn, root / "drawn"))
    write(clips, [NAME], root / "players", work, dict(version=VERSION))
    return load_tracked(root / "players", NAME)


@pytest.mark.parametrize("again", [None, 25])
def test_a_repeated_picture_delays_its_camera(
    tmp_path: Path, again: int | None
) -> None:
    """Without one, the clocks of the file give what those of the pipeline gave."""
    repeat = (-1, -1) if again is None else (2, again)
    views = observations(missing=(-1, -1), repeat=repeat)
    match = save_match(tmp_path, views)
    repeats = [] if again is None else [dict(camera_id="cam2", source_frame=60 + again)]
    time = dict(
        offset_sec=(DELAY / FPS).tolist(),
        rate=[0.0] * 3,
        repeats=repeats,
        replaces=file_sha256(match / "scene" / "camera_clock.json"),
    )
    still = dict(clip_000=[dict(frame=[0, FRAMES - 1], px=[[0, 0], [0, 0]])] * 3)
    held = camera_file(tmp_path, views, off=still, clock=time)
    found = located(MatchClips(match, cameras=held), views, tmp_path / "held")
    plain = located(MatchClips(match), views, tmp_path / "plain")
    if again is None:
        assert found.keys() == plain.keys()
        for key, values in found.items():
            np.testing.assert_array_equal(values, plain[key])
        return
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    valid = found["joint_valid"]
    assert valid[:, 3:-3].all()
    error = np.linalg.norm(found["joints"] - truth, axis=-1)
    assert error[valid].max() < 0.005
    # The clocks of the pipeline are a frame late from there on: 8 cm in one view.
    late = np.linalg.norm(plain["joints"] - truth, axis=-1)[:, again + 5 : -5]
    assert late[plain["joint_valid"][:, again + 5 : -5]].max() > 0.02


def test_a_motion_is_used_only_with_its_own_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shift holds the constant part against one calibration."""
    match = tmp_path / "match_007"
    match.mkdir()
    calibration = match / "camera_calibration.json"
    calibration.write_text("{}")
    views = observations(missing=(-1, -1))
    found = SimpleNamespace(
        size=(1920, 1080),
        source=dict(version="test"),
        cameras=[
            SimpleNamespace(correction=SimpleNamespace(view=c)) for c in views.cameras
        ],
    )
    monkeypatch.setattr(match_cameras, "load_camera_calibration", lambda _: found)
    row = dict(frame=[0, 59], shift_from_match_006=[[1, 2], [1, 2]], px=[2.2, 2.2])
    record = dict(
        version=match_cameras.MOTION,
        match="match_007",
        calibration_sha256=file_sha256(calibration),
        clips=dict(clip_000=dict.fromkeys(("cam0", "cam1", "cam2"), row)),
    )
    motion = tmp_path / "motion.json"
    motion.write_text(json.dumps(record))
    made = from_motion(match, motion)
    assert made["off"]["clip_000"][1] == dict(frame=[0, 59], px=[[1, 2], [1, 2]])
    calibration.write_text('{"another": 1}')
    with pytest.raises(ValueError, match="measured against another calibration"):
        from_motion(match, motion)
    motion.write_text(json.dumps(record | dict(match="match_008")))
    with pytest.raises(ValueError, match="not the motion of match_007"):
        from_motion(match, motion)


def test_the_ball_is_found_on_the_cameras_of_the_file(tmp_path: Path) -> None:
    views = observations(missing=(-1, -1))
    match = save_match(tmp_path, moved(views))
    clip = MatchClips(match, cameras=camera_file(tmp_path, views)).read(NAME)

    def flight(time: np.ndarray) -> np.ndarray:
        return np.stack([0.02 * time, 0.3 * time - 9, 1 + 0.01 * time], -1)

    uv = np.stack(
        [c.project(flight(np.arange(FRAMES) - d))[0] for c, d in zip(views.cameras, DELAY, strict=True)]
    )  # fmt: skip
    uv[0, 20] = np.nan
    ball = match_ball.locate(clip, uv)
    valid = ball["valid"][0]
    assert valid[2:-2].all()
    np.testing.assert_allclose(
        ball["ball_3d"][0, valid], flight(np.arange(FRAMES))[valid], atol=0.01
    )
    assert ball["used"][0][:, 20].tolist() == [False, True, True]
    assert ball["view_frame"].shape == (3, 3, FRAMES)


def test_every_stage_uses_the_cameras_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the drawn boxes to the placement, in the pixels that each stage needs."""
    views = observations(missing=(1, 30))
    pictures = moved(views)
    clips = MatchClips(
        save_match(tmp_path, pictures), cameras=camera_file(tmp_path, views)
    )
    drawn = boxes(clips, tmp_path / "boxes")
    estimate = pose_model(pictures, off=OFF)
    fill_poses.read(clips, drawn, tmp_path / "drawn", estimate, MODEL)
    fills = fills_of(clips, drawn, tmp_path / "drawn")
    work, chosen = partial(locate, fills=fills), tmp_path / "players"
    write(clips, [NAME], chosen, work, dict(version=VERSION))
    found = load_tracked(chosen, NAME)
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    error = np.linalg.norm(found["joints"] - truth, axis=-1)
    assert found["fill_source"][0, 1, 30] == filling.Source.DRAWN
    assert error[found["joint_valid"]].max() < 0.005

    asked = requested(clips, chosen, [NAME])[NAME].selections
    assert {person.person_id for person in asked} == {0, 1}
    for person in asked:
        v = int(person.camera_id[-1])
        camera = clips.cameras(NAME)[v]
        assert camera is clips.read(NAME).views.cameras[v]
        for request in person.requests:
            np.testing.assert_array_equal(request.intrinsic, camera.intrinsic)
            at = request.source_frames
            on = joints(at - DELAY[v])[:, person.person_id].reshape(-1, 3)
            seen = camera.project(on)[0].reshape(-1, 17, 2) + OFF[v, at, None]
            np.testing.assert_allclose(request.keypoints[..., :2], seen, atol=0.01)

    nowhere = np.full((3, FRAMES, 2), np.nan)
    nowhere[:, 5:9] = 900.0
    monkeypatch.setattr(MatchClips, "ball", lambda *_: nowhere)
    match_ball.build(clips, [NAME], tmp_path / "balls")
    bodies = tmp_path / "bodies"
    bodies.mkdir()
    np.savez(bodies / f"{NAME}.npz")
    row = dict(clip=NAME, sha256=file_sha256(bodies / f"{NAME}.npz"))
    digest = file_sha256(chosen / "manifest.json")
    (bodies / "manifest.json").write_text(
        json.dumps(dict(players_sha256=digest, clips=[row]))
    )
    used: list[Any] = []

    def place(data: Any, body: Any, view_frame: Any, cameras: Any, _: Any) -> Any:
        used.append((view_frame, cameras))
        return {}, dict(players=[dict(frames=1)] * 2)

    monkeypatch.setattr(placement, "place", place)
    build = partial(
        placement.build, clips, chosen, chosen, bodies, tmp_path / "balls", [NAME]
    )
    build(None, tmp_path / "placed", VERSION)  # type: ignore[arg-type]
    ((view_frame, cameras),) = used
    np.testing.assert_allclose(view_frame, np.arange(FRAMES) + DELAY[:, None])
    assert cameras is clips.cameras(NAME)
    with pytest.raises(ValueError, match="expected meiji3-players"):
        build(None, tmp_path / "again")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="made with other .*cameras_sha256"):
        MatchClips(tmp_path / "match_007").same(chosen)
