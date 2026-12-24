"""Detected line pixels must land on the ground where the camera image shows the line."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.line_projection import (
    _project_probability_to_ground,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.model_io.contracts import CourtModelSpec
from src.tasks.court_detection.model_io.images import (
    court_input_geometry,
    prepare_court_input,
)
from tests.support.synthetic_data_generation.alignment import (
    alignment_settings as _settings,
)

FOCAL_PIXELS = 1000.0
PLANE = _GroundPlane(
    normal=np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
    offset=-1.0,
    origin=np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
    basis_u=np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
    basis_v=np.asarray((0.0, 1.0, 0.0), dtype=np.float64),
    support_uv_bounds=(-10.0, 10.0, -10.0, 10.0),
)


def _spec(*, short_side: int, pose_long_side: bool) -> CourtModelSpec:
    line = CourtTargetSpec("line", "test", 1, ("court_line",), torch.float32, False)
    return CourtModelSpec(
        CourtTargetBundleSpec({"line": line}),
        3,
        short_side,
        pose_long_side=pose_long_side,
        patch_size=16,
    )


def _camera(image_size_hw: tuple[int, int]) -> SceneCamera:
    """One camera whose ray through pixel (x, y) meets the plane at (x, y) / focal."""
    height, width = image_size_hw
    return SceneCamera(
        camera_id="camera-0",
        source_frame_index=0,
        width=width,
        height=height,
        intrinsics=(FOCAL_PIXELS, 0.0, 0.0, 0.0, FOCAL_PIXELS, 0.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.identity(),
        image_path="/unused/camera-0.png",
    )


def _image_with_lines(
    image_size_hw: tuple[int, int], *, column: float, row: float
) -> NDArray[np.uint8]:
    """Draw one vertical and one horizontal soft line at known subpixel places."""
    height, width = image_size_hw
    sigma = max(image_size_hw) / 200.0
    vertical = np.exp(-((np.arange(width) - column) ** 2) / (2 * sigma**2))
    horizontal = np.exp(-((np.arange(height) - row) ** 2) / (2 * sigma**2))
    brightness = np.maximum(vertical[None, :], horizontal[:, None])
    return np.repeat(np.rint(255 * brightness).astype(np.uint8)[..., None], 3, axis=2)


@pytest.mark.parametrize(
    ("image_size_hw", "short_side", "pose_long_side"),
    [
        ((539, 959), 512, True),  # current detector on the reconstructed scenes
        ((1080, 1920), 512, True),
        ((539, 959), 256, False),  # earlier detectors resized with PIL
    ],
)
@pytest.mark.parametrize("place", [0.05, 0.5, 0.95])
def test_line_returns_to_its_camera_pixel_through_the_detector_resize(
    tmp_path: Path,
    image_size_hw: tuple[int, int],
    short_side: int,
    pose_long_side: bool,
    place: float,
) -> None:
    """The real model input stands in for the probability of a perfect detector.

    A wrong pixel convention raises no error. Aligning the corner pixels of the two
    grids, as this projection once did, moves the line by up to 2.7 px here.
    """
    spec = _spec(short_side=short_side, pose_long_side=pose_long_side)
    height, width = image_size_hw
    column, row = place * (width - 1), place * (height - 1)
    prepared = prepare_court_input(
        _image_with_lines(image_size_hw, column=column, row=row),
        spec=spec,
        device=torch.device("cpu"),
    )
    content_height, content_width = prepared.content_size_hw
    seen = prepared.images[0, 0, :content_height, :content_width].numpy()
    probability = np.asarray(
        (seen - seen.min()) / (seen.max() - seen.min()), dtype=np.float32
    )
    settings = _settings(tmp_path)

    projected = _project_probability_to_ground(
        probability,
        camera=_camera(image_size_hw),
        input_geometry=court_input_geometry(image_size_hw, spec=spec),
        plane=PLANE,
        # Keep the flanks of the line, whose cut would move its weighted centre.
        model_settings=replace(
            settings.line_model,
            probability_threshold=0.02,
            maximum_selected_pixels_per_camera=probability.size,
        ),
        projection_settings=settings.projection,
    )

    pixels = projected.points_uv * FOCAL_PIXELS
    for axis, line in enumerate((column, row)):
        # Away from the crossing, one axis of a point is its distance to one line.
        on_line = (np.abs(pixels[:, axis] - line) < 8 * max(image_size_hw) / 512) & (
            np.abs(pixels[:, 1 - axis] - (row, column)[axis]) > 0.1 * height
        )
        weights = projected.probabilities[on_line]
        assert np.sum(weights * pixels[on_line, axis]) / np.sum(
            weights
        ) == pytest.approx(line, abs=0.15)


def test_probability_of_another_grid_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    geometry = court_input_geometry(
        (539, 959), spec=_spec(short_side=512, pose_long_side=True)
    )
    assert geometry.content_size_hw == (288, 512)
    with pytest.raises(ValueError, match="grid disagrees"):
        _project_probability_to_ground(
            np.zeros((256, 448), dtype=np.float32),
            camera=_camera((539, 959)),
            input_geometry=geometry,
            plane=PLANE,
            model_settings=settings.line_model,
            projection_settings=settings.projection,
        )
