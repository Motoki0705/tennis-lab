"""Teacher frames follow the listed axis, not every second source frame."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import FrameAxis
from src.tasks.ball_detection.data.windows.plan import TemporalTargets
from src.tasks.ball_detection.data.windows.teacher_frames import TeacherFrames

COUNT = 520


def _axis_30hz() -> list[int]:
    """Nearest 59.94 fps source frame of k / 30 s: 1.998002 k, odd from k = 251 on."""
    return [round(k * 60000 / 1001 / 30) for k in range(COUNT // 2)]


def test_only_listed_frames_keep_their_teacher_after_the_axis_turns_odd() -> None:
    codes: np.ndarray = np.ones(COUNT, dtype=np.uint8)
    codes[[498, 503]] = 0  # Listed but not observed.
    targets = TemporalTargets(
        FrameAxis(np.ones(COUNT, dtype=np.bool_), np.arange(COUNT) / 59.94), (), codes,
        np.arange(COUNT), np.full((COUNT, 2), 0.25, dtype=np.float32), [False] * COUNT,
    )
    frames = TeacherFrames(source=dict(table="inputs"), clips={"view": _axis_30hz()})
    kept = frames.restrict("view", targets)
    # 1.998002 * (248..253) = 495.504, 497.502, 499.500, 501.499, 503.497, 505.494 (8.4 s is frame 503).
    assert np.flatnonzero(kept.codes[490:510]).tolist() == [0, 2, 4, 6, 10, 11, 15, 17, 19]
    assert np.flatnonzero(kept.uv[490:510, 0]).tolist() == [0, 2, 4, 6, 8, 10, 11, 13, 15, 17, 19]
    assert [i for i in range(10) if kept.occlusion[490 + i] is False] == [0, 2, 4, 6, 8]
    assert kept.codes.dtype == np.uint8 and kept.uv.dtype == np.float32
    assert codes.sum() == COUNT - 2 and kept.pts is targets.pts and kept.axis is targets.axis


@pytest.mark.parametrize("clips", [
    {}, {"view": [0, 2], "other": [0]}, {"view": []}, {"view": [2, 2]}, {"view": [4, 2]},
    {"view": [-1, 2]}, {"view": [0, 10]},
])
def test_frames_must_cover_every_selected_clip_and_stay_inside_it(clips: dict[str, list[int]]) -> None:
    selected = SimpleNamespace(clips={"view": SimpleNamespace(metadata=SimpleNamespace(frame_count=10))})
    with pytest.raises(ValueError, match="[Tt]eacher frames"):
        TeacherFrames(source={}, clips=clips).check(cast(TrainingInputs, selected))
