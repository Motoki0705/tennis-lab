"""The clock evaluation on a ball that bounces at a known instant."""

import numpy as np

from src.tennis_scene.camera_clock import CameraClock, synchronized_frame_times
from src.tennis_scene.evaluation.camera_clock import (
    _SavedClip,
    compare_ball,
    contact_times,
)
from tests.unit.tennis_scene.test_camera_clock import CAMERAS, OFFSET, RATE, manifest


def test_contacts_agree_and_bounces_touch_the_court_only_with_the_right_clock() -> None:
    timing = manifest(6)
    times = synchronized_frame_times(timing)
    # The ball meets the court exactly when the reference camera takes frame 40.
    bounce = times[0, 40]

    def ball(seconds):
        since = seconds - bounce
        height = 0.033 + np.where(since < 0, -7.0, 5.0) * since - 4.9 * since**2
        return np.stack([1.0 + 2 * since, -4.0 + 16 * since, height], axis=1)

    uv = np.stack(
        [
            camera.project(ball((own - offset) / (1 + rate)))[0]
            for camera, own, offset, rate in zip(
                CAMERAS, times, OFFSET, RATE, strict=True
            )
        ]
    ).astype(np.float32)
    usable = np.ones(times.shape, bool)
    clip = _SavedClip(timing, CAMERAS, uv, usable, ((5, "shot"), (40, "bounce")))
    clock = CameraClock(
        tuple(camera.camera_id for camera in CAMERAS),
        "applied",
        tuple(OFFSET),
        tuple(RATE),
        {},
    )
    turns = contact_times([clip], [usable], clock)
    corrected = np.array(list(turns["reference_times"].values()))
    # The bounce is found on a grid of a quarter frame.
    np.testing.assert_allclose(corrected, 0, atol=0.26)
    assert np.ptp(list(turns["own_frames"].values())) > 2

    result = compare_ball([clip], clock)
    assert result["bounces"] == 1
    np.testing.assert_allclose(
        result["bounce_height_m"]["after"]["p50"], 0.033, atol=0.03
    )
    assert result["bounce_height_m"]["before"]["p50"] > 0.08
    assert (
        result["reprojection_px"]["after"]["p95"]
        < 0.1 * result["reprojection_px"]["before"]["p95"]
    )
