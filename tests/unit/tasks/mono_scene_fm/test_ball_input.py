"""E012 pre-gate peaks and audit denominators."""

from pathlib import Path

import numpy as np
import pytest

from src.tasks.mono_scene_fm.ball.audit import summarize
from src.tasks.mono_scene_fm.ball.build import select
from src.tasks.mono_scene_fm.ball.store import BallStore
from src.tasks.mono_scene_fm.generate_dataset.inputs import (
    STEP,
    resize_pixels,
    timetable,
)
from src.tennis_scene.analytics.ingest.input_files import file_sha256


def test_pre_gate_nms_at_presentation_times_with_missing_run() -> None:
    frame = timetable(STEP * np.arange(601, dtype=np.int64))["frame"]
    assert frame[-1] == 599  # nearest PTS at 10 s, not exactly 2*k
    uv: np.ndarray = np.full((601, 2, 2), 40.0, np.float32)
    uv[:, 1] = [900, 721]
    score: np.ndarray = np.full((601, 2), 0.49, np.float32)
    score[0] = [0.9, 0.9]
    score[2] = [0.7, 0.8]
    score[599] = [0.95, 0.5]
    valid: np.ndarray = np.ones((601, 2), bool)
    valid[599, 0] = False
    valid[frame[2]] = False
    result = select(uv, score, valid, frame)
    assert result.dtype == np.float32
    assert not result[2:-1].any()
    np.testing.assert_allclose(
        result[[0, 1, -1], :2], resize_pixels(uv[[0, 2, 599], [0, 1, 1]])
    )
    np.testing.assert_allclose(result[[0, 1, -1], 2:], [[0.9, 1], [0.8, 1], [0.5, 1]])
    with pytest.raises(ValueError):
        select(uv, score, valid, np.array([-1]))


def test_ball_store_rejects_shifted_times_and_corruption(tmp_path: Path) -> None:
    store = BallStore.__new__(BallStore)
    store.directory = tmp_path
    name = "clip_000-cam0.npz"
    path = tmp_path / name
    row = dict(file=name, frames=2, sha256="a")
    table = dict(frame=np.array([0, 2]), pts=np.array([100, 2102]))
    np.savez(path, **table, points=np.zeros((2, 4), np.float32))
    store.records = {name: dict(sha256=file_sha256(path), input_sha256="a")}
    assert store.read(row, table).shape == (2, 4)
    with pytest.raises(ValueError, match="timeline"):
        store.read(row, dict(table, pts=table["pts"] + 1))
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        store.read(row, table)


def test_only_detected_errors_and_no_labels_outside() -> None:
    ok = np.array([True, False, True, False])
    result = summarize(ok, np.array([32, 999, 34, 999]))
    assert result["median_px"] == 33
    assert result["over32_per_detection"] == 0.5
    assert summarize(ok, None) == dict(frames=4, detections=2, rate=0.5)
    assert summarize(~np.ones(3, bool), np.arange(3))["median_px"] is None
