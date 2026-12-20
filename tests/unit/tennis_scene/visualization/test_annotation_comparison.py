from __future__ import annotations

import numpy as np

from src.tennis_scene.visualization.annotation_comparison.render import (
    _zoom_view,
)
from tests.support.tennis_scene.annotation_comparison import (
    match_inputs as match_inputs,
)


def test_shared_zoom_keeps_each_stroke_with_nearby_centers() -> None:
    image: np.ndarray = np.zeros((140, 160, 3), np.uint8)
    positions = ((100, 100), (100, 98.25), (97, 96.75), (97, 105.5))
    canvas, label = _zoom_view(
        image, [(i, np.array(xy, dtype=np.float64)) for i, xy in enumerate(positions)]
    )
    assert label == "Ball detail / 4.0x"
    for color in ((66, 228, 240), (233, 180, 86), (0, 159, 230), (167, 121, 204)):
        assert np.count_nonzero((canvas == color).all(axis=-1)) > 30
