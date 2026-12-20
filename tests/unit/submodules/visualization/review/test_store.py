from __future__ import annotations

import numpy as np
import pytest

from src.submodules.visualization.review.store import exact_sample


def test_source_frames_are_exact_and_ordered() -> None:
    frames = np.array([0, 2, 4], np.int64)
    assert exact_sample(frames, 2) == 1
    assert exact_sample(frames, 3) is None
    with pytest.raises(ValueError, match="increasing"):
        exact_sample(np.array([2, 2], np.int64), 2)
