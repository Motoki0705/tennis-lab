from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.camera_clock import (
    CameraClock,
    ClockClip,
    ClockStatus,
    estimate_camera_clock,
    sample_between_frames,
    synchronized_frame_times,
)
from tests.support.tennis_scene.pipeline.auto_pipeline import _camera

FPS = 60.0
CAMERAS = tuple(
    _camera(f"cam{i}", center)
    for i, center in enumerate(
        ([8.8, -18.6, 2.7], [-6.6, -18.5, 2.9], [-8.5, 18.9, 2.5], [9.1, 19.0, 2.5])
    )
)
SYNC = (15.0, 0.3337, 26.0042, 36.9)
SOURCE_FPS = (59.9395, 59.9395, 60.0, 59.9395)
# The clocks run apart by these lines, which sync.json cannot express.
OFFSET = np.array([0.0, 0.0078, -0.0044, -0.0228])
RATE = np.array([0.0, 20e-6, 18e-6, -5e-6])


def manifest(index: int, frames: int = 90) -> dict[str, Any]:
    """The timing that the clip export records for its nearest source frames."""
    start = 100.0 + 217.3 * index
    return {
        "clip_id": f"match_001/clip_{index:03d}",
        "camera_ids": [camera.camera_id for camera in CAMERAS],
        "num_frames": frames,
        "fps": FPS,
        "global_start_sec": start,
        "cameras": [
            {
                "camera_id": camera.camera_id,
                "offset_sec": offset,
                "source_fps": fps,
                "source_frame_start": round((start + offset) * fps),
                "source_frame_end": round((start + (frames - 1) / FPS + offset) * fps),
            }
            for camera, offset, fps in zip(CAMERAS, SYNC, SOURCE_FPS, strict=True)
        ],
    }


def flight(index: int, seconds: NDArray[np.float64]) -> NDArray[np.float64]:
    side = -1 if index % 2 else 1
    velocity = np.array([1.5 - 0.6 * index, 14.0 * side, 6.5])
    start = np.array([-2.0 + 0.5 * index, -9.0 * side, 1.1])
    return (
        start
        + velocity * seconds[:, None]
        + np.array([0.0, 0.0, -4.9]) * seconds[:, None] ** 2
    )


def observe(
    index: int,
    offset: NDArray[np.float64] = OFFSET,
    rate: NDArray[np.float64] = RATE,
    noise_px: float = 1.0,
) -> tuple[ClockClip, NDArray[np.float64]]:
    """Project the ball at the instant that each camera really captured."""
    document = manifest(index)
    times = synchronized_frame_times(document)
    start = document["global_start_sec"]
    rng = np.random.default_rng(index)
    uv = []
    for camera, own, first, drift in zip(CAMERAS, times, offset, rate, strict=True):
        captured = (own - first) / (1 + drift)
        pixels, front = camera.project(flight(index, captured - start))
        assert front.all()
        uv.append(pixels + rng.normal(0, noise_px, pixels.shape))
    truth = flight(index, times[0] - start)
    observed = np.ones(times.shape, bool)
    return (
        ClockClip(document["clip_id"], FPS, times, np.stack(uv), observed, CAMERAS),
        truth,
    )


def test_drifting_clocks_are_measured_and_applied_to_the_ball() -> None:
    from src.tennis_scene.pipeline.components.ball.annotation_triangulation import (
        triangulate_annotation_positions,
    )

    rows = [observe(i) for i in range(8)]
    clock = estimate_camera_clock([clip for clip, _ in rows])
    assert clock.status == "applied"
    # 0.05 frame over the match, far below the 2.9 frames between cam1 and cam3.
    times = np.array([100.0, 1621.0])
    np.testing.assert_allclose(
        np.asarray(clock.offset_sec)[:, None] + np.outer(clock.rate, times),
        OFFSET[:, None] + np.outer(RATE, times),
        atol=0.05 / FPS,
    )
    assert clock.report["held_out"]["improved_clips"] == 8
    assert CameraClock.from_document(json.loads(json.dumps(clock.document()))) == clock

    clip, truth = rows[7]
    uv = clip.uv.astype(np.float32)
    errors = []
    for pixels, used in (
        (uv, clip.observed),
        clock.for_clip(manifest(7)).sample(uv, clip.observed),
    ):
        ball = triangulate_annotation_positions(pixels, used, CAMERAS).trajectory
        errors.append(np.linalg.norm(ball.positions - truth, axis=1)[ball.valid])
        assert len(errors[-1]) == 90
    assert np.median(errors[0]) > 0.15 and np.median(errors[1]) < 0.02


def _without_ball(clip: ClockClip, view: int) -> ClockClip:
    observed = clip.observed.copy()
    observed[view] = False
    return replace(clip, observed=observed)


@pytest.mark.parametrize("view", [0, 3])
def test_a_clip_in_which_one_camera_misses_the_ball_still_counts(view: int) -> None:
    clips = [observe(i)[0] for i in range(8)]
    clips[2] = _without_ball(clips[2], view)
    clock = estimate_camera_clock(clips)
    assert clock.status == "applied"
    assert clock.report["camera_clips"][CAMERAS[view].camera_id] == 7
    np.testing.assert_allclose(clock.offset_sec, OFFSET, atol=0.1 / FPS)


def test_a_camera_that_never_sees_the_ball_is_reported_as_missing_data() -> None:
    clock = estimate_camera_clock([_without_ball(observe(i)[0], 3) for i in range(8)])
    assert clock.status == "insufficient_data"
    assert clock.report["camera_clips"]["cam3"] == 0


def test_export_rounding_alone_is_computed_and_a_changed_export_is_rejected() -> None:
    timing = manifest(3)
    times = synchronized_frame_times(timing)
    nominal = timing["global_start_sec"] + np.arange(90) / FPS
    difference = (times - nominal) * FPS
    assert np.abs(difference).max() <= 0.5 * FPS / min(SOURCE_FPS) + 1e-6
    assert np.ptp(difference[:, 0]) > 0.2
    timing["cameras"][2]["source_frame_start"] += 1
    with pytest.raises(ValueError, match="cam2.*differ from the synchronized"):
        synchronized_frame_times(timing)


def test_unconfirmed_clocks_keep_every_view_in_its_own_frame() -> None:
    def status(clips: list[ClockClip]) -> str:
        clock = estimate_camera_clock(clips)
        assert not clock.applied and set(clock.offset_sec + clock.rate) == {0.0}
        bound = clock.for_clip(manifest(0))
        assert bound.document["status"] == clock.status
        uv = clips[0].uv.astype(np.float32)
        sampled, used = bound.sample(uv, clips[0].observed)
        assert sampled is uv and used is clips[0].observed
        result: str = clock.status
        return result

    drifting = [observe(i)[0] for i in range(8)]
    assert status(drifting[:5]) == "insufficient_data"
    hidden = [
        replace(clip, observed=clip.observed & (np.arange(4) < 2)[:, None])
        for clip in drifting
    ]
    assert status(hidden) == "insufficient_data"
    # A camera that restarts its clock has no single line.
    jumps = [observe(i, OFFSET + [0, 0, 0.05 * (i % 2), 0])[0] for i in range(8)]
    assert status(jumps) in ("not_linear", "imprecise")
    # Frames that are already simultaneous leave nothing to improve.
    still = []
    for index in range(8):
        clip = observe(index, OFFSET * 0, RATE * 0)[0]
        same = np.broadcast_to(clip.frame_times[0], clip.frame_times.shape)
        points = flight(index, same[0] - manifest(index)["global_start_sec"])
        noise = np.random.default_rng(index).normal(0, 1, (4, 90, 2))
        pixels = np.stack([camera.project(points)[0] for camera in CAMERAS]) + noise
        still.append(replace(clip, frame_times=same, uv=pixels))
    assert status(still) == "not_improved"


def test_shared_footage_ends_when_no_second_view_filmed_the_last_instants() -> None:
    # The last two views run two frames late, so their footage ends two frames early.
    delay = (0.0, 0.0, 2 / FPS, 2 / FPS)
    ids = tuple(camera.camera_id for camera in CAMERAS)

    def shared(seen: list[list[int]], status: ClockStatus = "applied") -> int:
        line = delay if status == "applied" else (0.0,) * 4
        clock = CameraClock(ids, status, line, (0.0,) * 4, {})
        visible: NDArray[np.bool_] = np.zeros((4, 90), dtype=np.bool_)
        for view, frames in enumerate(seen):
            visible[view, frames] = True
        return clock.for_clip(manifest(0)).shared_frames(visible)

    every, none = list(range(90)), list[int]()
    applied = CameraClock(ids, "applied", delay, (0.0,) * 4, {}).for_clip(manifest(0))
    end = int(np.flatnonzero(np.isfinite(applied.frame_positions()[2]))[-1]) + 1
    assert 86 <= end <= 88
    # Two late views, or one of them with a view in time, cannot show the last instants.
    assert shared([none, none, every, every]) == end
    assert shared([every, none, every, none]) == end
    # Two views in time can, and views in their own frames always can.
    assert shared([every, every, every, every]) == 90
    assert shared([none, none, every, every], "insufficient_data") == 90
    # A view that lost the ball is missing data, not the end of the footage.
    assert shared([every, none, every[:-1], none]) == 90
    assert shared([every[:50], none, every[:50], none]) == 90


def test_sampling_never_crosses_missing_frames_or_the_clip_ends() -> None:
    values = np.array([[0.0, 0.0], [4.0, 2.0], [10.0, 2.0], [12.0, 6.0]])
    valid = np.array([True, True, False, True])
    positions = np.array([0.25, 1.0, 1.5, 2.5, 3.0, np.nan])
    sampled, usable = sample_between_frames(values, valid, positions)
    np.testing.assert_array_equal(usable, [True, True, False, False, True, False])
    np.testing.assert_allclose(sampled[usable], [[1.0, 0.5], [4.0, 2.0], [12.0, 6.0]])
    assert not sampled[~usable].any()
