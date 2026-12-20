from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.visualization.publication.datasets import (
    write_deterministic_gif,
)
from tests.support.synthetic_data_generation.visualization.publication.datasets_fixtures import (
    _frames,
)


def test_write_deterministic_gif_rejects_mixed_frame_shapes(tmp_path: Path) -> None:
    frames = _frames()
    frames_with_bad_shape = (*frames, np.zeros((32, 64, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="share one uint8 HxWx3 shape"):
        write_deterministic_gif(
            frames_with_bad_shape,
            tmp_path / "invalid.gif",
            duration_ms=40,
        )
