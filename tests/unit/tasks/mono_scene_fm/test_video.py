"""One video outside every dataset: working copy, calibration limits, input table."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.features.inputs import decode_video
from src.tasks.mono_scene_fm.models.process import Process
from src.tasks.mono_scene_fm.models.state import Scene, Statistics
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.video import table as tables
from src.tasks.mono_scene_fm.video.court import judge
from src.tasks.mono_scene_fm.video.source import Video, prepare
from src.tasks.mono_scene_fm.video.table import SceneInputs
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json


def movie(
    path: Path, size: tuple[int, int] = (640, 360), late: int | None = None
) -> Path:
    """12 pictures with one bright square moving right. ``late`` delays a frame."""
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("libx264", rate=30)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = dict(crf="1")
        stream.time_base = stream.codec_context.time_base = Fraction(1, 15360)
        for i in range(12):
            picture: np.ndarray = np.full((size[1], size[0], 3), 40, np.uint8)
            picture[100:140, 40 * i : 40 * i + 40] = 220
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            frame.pts = 512 * i + (100 if i == late else 0)
            frame.time_base = Fraction(1, 15360)
            writer.mux(stream.encode(frame))
        writer.mux(stream.encode())
    return path


def test_small_video_is_enlarged_once_and_keeps_every_frame(tmp_path: Path) -> None:
    source = movie(tmp_path / "small.mp4")
    record = prepare(source, tmp_path / "work")
    assert (record["size"], record["fps"], record["num_frames"]) == (
        [640, 360],
        "30",
        12,
    )
    video = Video(tmp_path / "work")
    table = video.timetable()
    np.testing.assert_array_equal(table["frame"], np.arange(12))
    np.testing.assert_array_equal(table["pts"], 2000 * np.arange(12))
    rgb = decode_video(video.file.path, dict(frames=12), table)
    # The square of frame i stands at the same place of the picture as before.
    for i, picture in enumerate(rgb):
        bright = np.argwhere(picture[..., 0] > 130).mean(0)
        expected = np.array([119.5 + 0.5, 40 * i + 19.5 + 0.5]) * [448 / 360, 1.2] - 0.5
        np.testing.assert_allclose(bright, expected, atol=0.6)
    (tmp_path / "work/video.mp4").write_bytes(b"other")
    with pytest.raises(ValueError):
        video.pts()


def test_other_shapes_and_rates_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="16:9"):
        prepare(movie(tmp_path / "a.mp4", (640, 480)), tmp_path / "a")
    with pytest.raises(ValueError, match="constant"):
        prepare(movie(tmp_path / "b.mp4", late=5), tmp_path / "b")
    assert not (tmp_path / "b/video.mp4").exists()


def fits() -> list[dict]:
    court = np.zeros((14, 2))
    row = dict(
        status="ok",
        points=8,
        rmse=4.0,
        court=court.tolist(),
        centre=[0.0, -30.0, 9.0],
        K=[[1000.0, 0, 0], [0, 1000.0, 0], [0, 0, 1]],
    )
    return [dict(row) for _ in range(3)]


def test_limits_are_compared_at_the_width_they_were_set_on() -> None:
    result = judge(fits(), 640)  # 4 px of 640 are exactly the 8 px of 1280
    assert result["accepted"] and result["checks"]["rmse_px"]["value"] == 8
    changes: list[dict[str, Any]] = [
        dict(rmse=4.01),
        dict(points=7),
        dict(status="no camera"),
        dict(court=np.full((14, 2), 2.6).tolist()),
        dict(centre=[0.0, -30.6, 9.0]),
        dict(K=[[1060.0, 0, 0], [0, 1060.0, 0], [0, 0, 1]]),
    ]
    for change in changes:
        rows = fits()
        rows[2].update(change)
        assert not judge(rows, 640)["accepted"], change
    # The same pixels are half as large a share of a picture twice as wide.
    rows = fits()
    rows[2].update(rmse=4.01, court=np.full((14, 2), 2.6).tolist())
    assert judge(rows, 1280)["accepted"]


def court(accepted: bool = True) -> dict:
    return dict(
        accepted=accepted,
        checks={},
        size=[640, 360],
        camera=dict(
            K=[[600.0, 0, 320], [0, 600.0, 180], [0, 0, 1]],
            R=[[1.0, 0, 0], [0, 0, -1], [0, 1, 0]],
            t=[0.0, 5.0, 30.0],
        ),
    )


def test_calibration_moves_with_the_pixels_and_needs_the_limits() -> None:
    small = PinholeCamera("cam0", *(np.array(court()["camera"][k]) for k in "KRt"))
    result = tables.calibration(court())
    large = PinholeCamera("cam0", *(result[k] for k in "KRt"))
    points = np.array([[1.0, 2.0, 0.5], [-3.0, 10.0, 0.0]])
    uv, _ = small.project(points)
    expected = (uv + 0.5) * [768 / 640, 448 / 360] - 0.5
    np.testing.assert_allclose(large.project(points)[0], expected)
    with pytest.raises(ValueError, match="missed"):
        tables.calibration(court(accepted=False))


def test_table_keeps_missing_times_and_empty_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, seen = tmp_path / "work", tmp_path / "observed"
    record = prepare(movie(tmp_path / "small.mp4"), work)
    save_json(dict(court(), source_sha256=record["source_sha256"]), work / "court.json")
    index = seen / "observations/video/scene.json"
    index.parent.mkdir(parents=True)
    videos = [dict(camera_id="cam0", sha256=record["sha256"])]
    save_json(dict(artifacts={}, source=dict(videos=videos)), index)
    (seen / "ball.npz").write_bytes(b"checked elsewhere")

    valid: np.ndarray = np.zeros((12, 4, 17), bool)
    valid[3:, 1], valid[:, 2] = True, True
    slots = valid.any((0, 2))
    people = dict(
        frame=np.arange(12, dtype=np.int32),
        rows=np.where(valid.any(-1), 1, -1),
        uv=np.repeat(np.where(valid, 100, 0)[..., None], 2, -1).astype(np.float32),
        score=np.where(valid, 0.5, 0).astype(np.float32),
        valid=valid,
        player_slots=slots,
    )
    called: dict[str, Any] = {}

    def observe(view, table, checkpoint, *, per_side):
        called.update(fps=view.fps, per_side=per_side)
        return people, dict(undetected_sides=[])

    ball: np.ndarray = np.zeros((12, 4), np.float32)
    ball[4] = [50, 60, 0.9, 1]
    monkeypatch.setattr(tables, "observe", observe)
    monkeypatch.setattr(tables, "read_ball", lambda *_: {})
    monkeypatch.setattr(tables, "ball_points", lambda *_: ball)
    result = tables.build(work, seen, tmp_path / "aflink")
    assert called == dict(fps=30.0, per_side=1)
    assert result["ball_share"] == pytest.approx(dict(i935=1 / 12, a1024=1 / 12))
    given = tables.read_inputs(work)
    assert given.player_slots == (False, True, True, False)
    assert not given.pose.joints[:3, 1].any() and given.pose.joints[3, 1, 0, 3] == 1
    np.testing.assert_array_equal(given.balls["i935"].numpy(), ball)
    np.testing.assert_allclose(given.pose.camera[:, :3], given.table["K"], rtol=1e-6)


def test_recorded_noise_is_the_start_of_the_generation() -> None:
    from src.tasks.mono_scene_fm.video.generate import ball_noise

    cfg = experiments()["e029-vjepa-comb"]
    ones = Scene(torch.ones(3), torch.ones(4, 135), torch.ones(4, 11))
    stats = Statistics(ones, ones._replace(ball=torch.tensor([2.0, 3.0, 4.0])))
    states = []

    def network(state: Scene, s: torch.Tensor) -> Scene:
        states.append(state)
        return Scene(*(torch.zeros_like(x) for x in state))

    Process(cfg).sample(7, torch.Generator().manual_seed(3), network)
    expected = states[0].ball * torch.tensor([2.0, 3.0, 4.0])
    torch.testing.assert_close(ball_noise(cfg, stats, 7, 3), expected)


def test_the_recorded_ray_limit_is_that_of_the_model() -> None:
    from src.tasks.mono_scene_fm.video.generate import ray_limits

    camera = torch.zeros(3, 7)
    camera[:, :3] = torch.tensor([[1000.0, 0, 384], [0, 1000.0, 224], [0, 0, 1]])
    camera[:, 3:6] = torch.eye(3)
    # 20 m to the side is 3.6 court units; 100 m above the ground is out of the limit.
    camera[:, 6] = torch.tensor([20.0, 0.0, -100.0])
    ball = torch.tensor([[384.0, 224.0, 0.9, 1.0], [0.0, 0.0, 0.0, 0.0]])
    pose = Skeleton(torch.zeros(2, 4, 17, 4), camera)
    given = SceneInputs({}, pose, {"i935": ball}, (True, False, True, False))
    settings = experiments()
    centre = ray_limits(settings["e029-vjepa-comb"], given)["ball_ray_centres"]
    assert centre["clipped"] == ["video"] and centre["examples"] == 1
    # The same camera, on a line that passes the court centre at 20 m.
    closest = ray_limits(settings["e030-vjepa-general"], given)
    assert closest == {"ball_ray_points": dict(limit=8.0, examples=1, clipped=[])}
    assert ray_limits(settings["e013-vjepa-fm"], given) == {}


def test_jobs_take_the_only_slot_and_leave_no_copy_on_drive() -> None:
    entry = "src/tasks/mono_scene_fm/scripts/meiji/submit.sh"
    evaluation = "20261225T040303Z-5332"
    for given in (
        ["observe", "clip-a"],
        ["generate", "clip-a", evaluation, "model-a", "model-b"],
        ["selfcorrect", "clip-a", evaluation],
    ):
        plan = subprocess.check_output(
            ["bash", entry, "plan", "video", *given], text=True
        )
        minutes = 45 if given[0] == "selfcorrect" else 30
        assert f"video.sh {' '.join(given)} \n" in plan
        assert f"--wall-minutes {minutes} " in plan
        # The gpu queue has one slot per host: a job asking for more never starts.
        assert "--cpus 1 " in plan
        assert "--outputs" not in plan and "run_with_outputs" not in plan
    for wrong in (
        ["video", "observe"],
        ["video", "all", "a"],
        ["video", "observe", "../a"],
        ["video", "observe", "clip-a", evaluation, "model-a"],
        # The evaluation and its models are always named, never assumed.
        ["video", "generate", "clip-a"],
        ["video", "generate", "clip-a", evaluation],
        ["video", "generate", "clip-a", "model-a", "model-b"],
        ["video", "selfcorrect", "clip-a"],
        ["video", "selfcorrect", "clip-a", evaluation, "model-a"],
    ):
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.run(["bash", entry, "plan", *wrong], check=True)
