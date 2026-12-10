"""Check exact source-frame boundaries before decoding pixels."""

from fractions import Fraction

import pytest

from src.tasks.base.annotation.media import Timeline
from src.tasks.event_vlm.serving.gateway.video_input import (
    FrameWindow,
    VideoSettings,
    _plan,
)

_CLOCK = Timeline(
    64, 32, Fraction(1, 20), Fraction(20), tuple(range(101, 202)), (1,) * 101
)


@pytest.mark.parametrize(
    ("start", "end", "event", "frames", "offset", "sample"),
    [
        (5, 26, 10, (5, 10, 15, 20, 25), "0.250000", 2),
        (0, 20, 0, (0, 5, 10, 15, 20), "0.000000", 1),
        (75, 100, 100, (75, 80, 85, 90, 95, 100), "1.250000", 6),
    ],
)
def test_event_uses_the_selected_frame_and_its_offset_in_the_input(
    start: int, end: int, event: int, frames: tuple[int, ...], offset: str, sample: int
) -> None:
    settings = VideoSettings(
        window=FrameWindow(start_frame=start, end_frame=end, event_frame=event), fps=4
    )
    plan = _plan(_CLOCK, settings)
    assert plan.frames == frames
    assert plan.info()["event_sample"] == sample
    assert (
        plan.draft
        and f"at {offset} s from the first displayed frame (sample {sample} of {len(frames)})"
        in plan.draft
    )
    assert len(plan.training_differences) == 2


@pytest.mark.parametrize(
    ("window", "message"),
    [
        ((10, 30, 9), "イベントを区間内"),
        ((10, 30, 31), "イベントを区間内"),
        ((98, 102, 100), "動画の範囲内"),
        ((90, 10, 20), "終了を開始より後"),
        ((0, 81, 40), "区間は最長4秒"),
    ],
)
def test_invalid_source_frame_intervals_fail(
    window: tuple[int, int, int], message: str
) -> None:
    start, end, event = window
    settings = VideoSettings(
        window=FrameWindow(start_frame=start, end_frame=end, event_frame=event)
    )
    with pytest.raises(ValueError, match=message):
        _plan(_CLOCK, settings)


def test_irregular_native_timestamps_override_nominal_fps() -> None:
    timeline = Timeline(
        64,
        32,
        Fraction(1, 100),
        Fraction(10),
        (501, 515, 526, 532, 540),
        (14, 11, 6, 8, 10),
    )
    plan = _plan(
        timeline,
        VideoSettings(
            window=FrameWindow(start_frame=0, end_frame=4, event_frame=1), fps=10
        ),
    )
    assert plan.frame_times_s == (5.01, 5.15, 5.26, 5.32)
    assert plan.info()["event_offset_s"] == 0.14
    assert plan.info()["interval_end_s"] == 5.4


def test_delayed_video_frame_selection_uses_the_original_media_clock() -> None:
    timeline = Timeline(
        64, 32, Fraction(1, 8), Fraction(8), tuple(range(4, 20)), (1,) * 16
    )
    plan = _plan(
        timeline,
        VideoSettings(
            window=FrameWindow(start_frame=1, end_frame=9, event_frame=4), fps=8
        ),
    )
    assert plan.frames == tuple(range(1, 10))
    assert plan.frame_times_s == tuple(tick / 8 for tick in range(5, 14))
    assert plan.info()["event_s"] == 1.0
    assert plan.info()["event_offset_s"] == 0.375
    assert (
        plan.draft
        and "at 0.375000 s from the first displayed frame (sample 4 of 9)" in plan.draft
    )
