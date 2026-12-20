from __future__ import annotations

import numpy as np
import pytest

from src.tasks.ball_detection.annotation.windows import window_owners
from tests.support.tasks.ball_detection.heatmap_annotation import (
    inference,
)


@pytest.mark.parametrize(
    "count,length,stride",
    [(8, 8, 8), (9, 8, 8), (13, 8, 4), (16, 8, 8), (17, 8, 4), (19, 5, 3), (21, 8, 1)],
)
def test_windows_cover_only_real_frames(count: int, length: int, stride: int) -> None:
    starts = {*range(0, count - length + 1, stride), count - length}
    owners = window_owners(count, length, stride)
    assert len(owners) == count
    for frame, owner in enumerate(owners):
        candidates = [start for start in starts if start <= frame < start + length]
        assert owner == min(
            candidates, key=lambda start: (abs(frame - start - (length - 1) / 2), start)
        )
    with pytest.raises(ValueError, match="padding"):
        window_owners(length - 1, length, stride)
    with pytest.raises(ValueError, match="stride"):
        window_owners(count, length, length + 1)


def test_presence_uses_the_scene_fp32_threshold_including_ties() -> None:
    config = inference().model_copy(update={"score_threshold": 0.7})
    threshold = np.float32(0.7)
    assert float(threshold) < 0.7
    assert config.presence(float(threshold)) == "present"
    assert config.presence(float(np.nextafter(threshold, np.float32(0)))) == "absent"
