"""E020 geometry, selection, interruption and legacy full-frame parity."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.model_io.contracts import (
    BallCandidateConfig,
    BallPrediction,
)
from src.tasks.mono_scene_fm.ball import hires, hires_run
from src.tasks.mono_scene_fm.ball.hires import (
    Crop,
    Peaks,
    crops,
    detect,
    highest,
    merge,
    owners,
    path,
)
from src.tasks.mono_scene_fm.ball.hires_score import groups, metrics, winner
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.pipeline.components.ball import ball_detection as scene
from src.utils.geometry.keypoints import normalize_grid_keypoints
from src.utils.video import FramePacket


def test_crop_centres_and_grid_round_trip() -> None:
    track: np.ndarray = np.zeros((8, 4), np.float32)
    assert not crops("a512", track)
    track[:3] = [[1919, 1079, 1, 1], [1915, 1071, 1, 1], [0, 0, 1, 1]]
    (box,) = crops("a768", track)
    assert box == Crop(1152, 648, 768, 432)
    original = np.array([[1152, 648], [1535.5, 863.5], [1919, 1079]], np.float32)
    coords = normalize_grid_keypoints(original - [1152, 648], 768, 432)
    np.testing.assert_allclose(coords, [[0, 0], [0.5, 0.5], [1, 1]])
    np.testing.assert_allclose(box.source(coords), original)
    track[:3, :2] = [1, 2]
    assert crops("a512", track) == [Crop(0, 0, 512, 288)]
    track[:3, :2] = [[510, 347], [535.5, 352.5], [1800, 1010]]
    assert crops("a512", track) == [Crop(280, 209, 512, 288)]
    assert [(b.x, b.y) for b in crops("b1024", track)] == [
        (0, 0),
        (896, 0),
        (0, 504),
        (896, 504),
    ]
    assert "b512" not in hires.DEFAULTS and len(crops("b512", track)) == 16


def test_cross_tile_duplicate_retains_stronger_and_stable_ties() -> None:
    a, b = Peaks.empty(1), Peaks.empty(1)
    for p in (a, b):
        p.valid[:, :2] = True
    a.uv[0, :2] = [[901, 311], [995, 122]]
    b.uv[0, :2] = [[902, 314], [982, 122]]
    a.score[0, :2] = [0.8, 0.7]
    b.score[0, :2] = [0.9, 0.7]
    out = merge([a, b], np.array([4.0, 4.0]))
    assert out.valid.sum() == 3
    np.testing.assert_array_equal(out.uv[0, :3], [[902, 314], [995, 122], [982, 122]])


def test_fixed_dp_skips_gap_and_rejects_isolated_top() -> None:
    p = Peaks.empty(5)
    p.valid[:, 0] = True
    p.score[:, 0] = [0.9, 0.9, 0.95, 0.003, 0.9]
    p.uv[:, 0] = [700, 332]
    p.uv[2, 0] = [1840, 327]
    p.valid[2, 1] = True
    p.score[2, 1] = 0.6
    p.uv[2, 1] = [703, 332]
    assert path(p).tolist() == [0, 0, 1, -1, 0]
    assert highest(p)[2, 0] == 1840
    assert (path(Peaks.empty(16)) == -1).all()


def predict(
    images: torch.Tensor, *, candidate_config: BallCandidateConfig
) -> BallPrediction:
    # Encode the first and current red samples, so the owner and frame both matter.
    maps = torch.zeros((*images.shape[:2], 9, 13))
    maps[:, :, 3, 7] = 0.2 + images[:, 0:1, 0, 0, 0] * 0.3 + images[:, :, 0, 0, 0] * 0.4
    c = decode_candidates(maps, config=candidate_config, subpixel_refine=True)
    return BallPrediction(c.coords[:, :, 0], c.scores[:, :, 0], maps, c)


def packets(n: int) -> Any:
    for i in range(n):
        frame = np.broadcast_to(np.array([13, 117, i], np.uint8), (1080, 1920, 3))
        yield FramePacket(i, frame, (1920, 1080))


def test_same_full_frame_as_scene_with_overlaps_and_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 17
    monkeypatch.setattr(scene, "OpenCVVideoFrameReader", lambda *a, **k: packets(n))
    model = Mock(configured_frames=8, predict=predict)
    config = Mock(
        model_type="conv_next_unet",
        image_size=(288, 512),
        window_stride=4,
        tail_policy="backfill",
        overlap_aggregation="nearest_window_centre_then_earlier_start",
        batch_size=4,
        pin_memory=False,
        prefetch_batches=1,
        candidates=BallCandidateConfig(),
    )
    video = scene.SourceVideo("cam1", Path("fake"), "x", n, 60, 1920, 1080)
    _, _, expected = scene.BallDetectionModule(config)._predict_video(video, model)
    result = detect(
        model,
        "full",
        {p.index: p.frame for p in packets(n)},
        np.zeros((n, 4)),
        owners(n),
        0,
    )
    np.testing.assert_array_equal(owners(n), expected.selected_window_start)
    np.testing.assert_array_equal(result.uv, expected.candidate_uv_px)
    np.testing.assert_array_equal(result.score, expected.candidate_scores)
    np.testing.assert_array_equal(result.valid, expected.candidate_valid)


def test_restart_after_128_preserves_context_and_rejects_stale_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 139
    monkeypatch.setattr(hires_run, "OpenCVVideoFrameReader", lambda video: packets(n))
    monkeypatch.setattr(
        hires, "TRANSFORM", lambda bgr: torch.tensor([[[float(bgr[0, 0, 2]) / 255]]])
    )
    media = tmp_path / "video"
    media.write_bytes(b"video")
    video = FileRef(media, file_sha256(media))
    seed = Peaks.empty(n)
    seed.uv[:, 0] = [700, 240]
    seed.score[:, 0] = 0.75
    seed.valid[:, 0] = True
    row = dict(file="view.npz", num_frames=n, sha256="input")
    model = Mock(predict=predict)

    def run(name: str) -> None:
        hires_run.run_view(model, video, row, seed, ["a512"], tmp_path / name)

    run("continuous")
    original = hires_run.save

    def interrupt(*args: Any) -> None:
        original(*args)
        raise InterruptedError

    monkeypatch.setattr(hires_run, "save", interrupt)
    with pytest.raises(InterruptedError):
        run("resume")
    dest = tmp_path / "resume/a512/view.npz"
    meta = hires_run.identity("a512", video, row)
    peaks, data = hires_run.read(dest, meta, n)
    assert len(peaks.score) == 128 and "dp" not in data
    for key in ("video_sha256", "checkpoint_sha256", "config_sha256", "seed_sha256"):
        with pytest.raises(ValueError, match="hash"):
            hires_run.read(dest, {**meta, key: "wrong"}, n)
    monkeypatch.setattr(hires_run, "save", original)
    hires_run.run_view(
        model, video, row, seed, ["a512"], tmp_path / "next", tmp_path / "resume"
    )
    run("resume")
    assert dest.read_bytes() == (tmp_path / "next/a512/view.npz").read_bytes()
    assert dest.read_bytes() == (tmp_path / "continuous/a512/view.npz").read_bytes()
    model.predict = Mock(side_effect=AssertionError("completed view re-evaluated"))
    run("resume")
    with np.load(dest, allow_pickle=False) as z:
        saved = dict(z)
    assert saved["dp"].shape == saved["top"].shape == (n, 4)
    saved["scores"][0, 0] = 0
    np.savez(dest, **saved)
    with pytest.raises(ValueError, match="hash"):
        run("resume")
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        run("continuous")


def test_event_masks_denominators_and_strict_selection() -> None:
    t = dict(
        ball_weight=np.array([0, 1, 1, 1, 1, 1, 1]),
        ball_3d=np.zeros((7, 3)),
        ball_intervals=np.array([[2, 12]]),
        frame=np.arange(0, 14, 2),
        event_frame=np.array([5, 8, 12]),
        event_kind=np.array(["shot", "shot", "bounce"]),
        event_in_point=np.ones(3, bool),
        event_ignored_for_runs=np.array([False, True, False]),
    )
    masks = groups(t)
    assert np.flatnonzero(masks["shot"]).tolist() == [1, 2, 3, 4]
    assert np.flatnonzero(masks["bounce"]).tolist() == [4, 5, 6]
    row = metrics(np.array([[1, 0, 1, 1], [8, 0, 32, 33], [1, 1, 0, 0]]))
    assert (row["rate"], row["within8"], row["candidate8"]) == (0.75, 0.25, 0.5)
    assert row["median_px"] == 32 and row["over32_per_detection"] == 1 / 3
    scores = {
        name + ".dp": dict(within8=0.6, candidate8=0.8)
        for name in ("current", *hires.DEFAULTS)
    }
    scores["a512.dp"]["within8"] = 0.79
    assert winner(scores) is None
    for name in ("a768.dp", "a1024.dp", "b1024.dp"):
        scores[name] = dict(within8=0.73, candidate8=0.85)
    assert winner(scores) == "a768"
    scores["b1024.dp"]["within8"] = 0.74
    assert winner(scores) == "b1024"
