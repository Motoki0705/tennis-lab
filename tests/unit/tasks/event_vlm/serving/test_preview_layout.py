"""Check camera labels on copies of the model's composed frames."""

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.event_vlm.camera_layout import VideoLayout
from src.tasks.event_vlm.serving.gateway.media import labeled_previews
from src.tasks.event_vlm.vlm_inputs import VideoFrames


@pytest.mark.parametrize(
    ("layout", "origins", "rows", "columns"),
    [
        ("horizontal_3", ((0, 0), (0, 1), (0, 2)), 1, 3),
        ("grid_2x2", ((0, 0), (0, 1), (1, 0), (1, 1)), 2, 2),
    ],
)
def test_preview_labels_land_in_each_camera_tile(
    layout: VideoLayout, origins: tuple[tuple[int, int], ...], rows: int, columns: int
) -> None:
    height, width = 80, 120
    cameras = ("cam3", "cam0", "cam2", "cam11")[: len(origins)]
    frames: NDArray[np.uint8] = np.empty(
        (2, rows * height, columns * width, 3), np.uint8
    )
    tiles = []
    for index, (row, column) in enumerate(origins, 1):
        top, left = row * height, column * width
        tile = frames[:, top : top + height, left : left + width]
        tile[:] = (35 * index, 18, 195 - 20 * index)
        tile[1, ..., 1] += 4
        tiles.append(tile)
    original = frames.copy()

    (preview,) = labeled_previews((VideoFrames(frames, 30, (1, 8)),), cameras, layout)

    assert preview.fps == 30 and preview.indices == (1, 8)
    np.testing.assert_array_equal(frames, original)
    labels = set()
    for (row, column), camera, tile in zip(origins, cameras, tiles, strict=True):
        top, left = row * height, column * width
        actual = preview.frames[:, top : top + height, left : left + width]
        (standalone,) = labeled_previews(
            (VideoFrames(tile, 30),), (camera,), "separate"
        )
        np.testing.assert_array_equal(actual, standalone.frames)
        np.testing.assert_array_equal(actual[:, 24:], tile[:, 24:])
        np.testing.assert_array_equal(actual[:, :, 68:], tile[:, :, 68:])
        assert (actual[:, 2, 2] == 0).all()
        glyphs = (actual[0, :24, :68] >= 128).all(axis=-1)
        assert glyphs.any()
        labels.add(glyphs.tobytes())
    # Different camera IDs produce distinct glyphs, even on the shared black label background.
    assert len(labels) == len(cameras)
