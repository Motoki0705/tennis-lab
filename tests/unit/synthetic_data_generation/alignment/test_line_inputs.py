"""Tests for explicit captured and NHT-rendered alignment line inputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.line_inputs import (
    NHTRenderedAlignmentLineInputSource,
)
from src.synthetic_data_generation.scene_contract import RigidTransform
from tests.support.synthetic_data_generation.alignment_cases.line_inputs_fixtures import (
    _executable,
    _RenderClient,
    _scene,
)


def test_nht_render_failure_propagates_without_captured_rgb_fallback(
    tmp_path: Path,
) -> None:
    scene = _scene(tmp_path)
    source = NHTRenderedAlignmentLineInputSource(
        client=cast(Any, _RenderClient(error=RuntimeError("render failed"))),
        executable=_executable(tmp_path),
        environment={},
        timeout_seconds=10.0,
    )

    with pytest.raises(RuntimeError, match="render failed"):
        source.load(scene, scene.cameras)


def test_nht_render_source_rejects_camera_geometry_not_owned_by_scene(
    tmp_path: Path,
) -> None:
    scene = _scene(tmp_path)
    foreign = replace(
        scene.cameras[0],
        camera_to_scene=RigidTransform.from_matrix(
            np.asarray(
                (
                    (1.0, 0.0, 0.0, 1.0),
                    (0.0, 1.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
                dtype=np.float64,
            )
        ),
    )
    source = NHTRenderedAlignmentLineInputSource(
        client=cast(Any, _RenderClient()),
        executable=_executable(tmp_path),
        environment={},
        timeout_seconds=10.0,
    )

    with pytest.raises(ValueError, match="exact StandardSceneExport record"):
        source.preflight(scene, (foreign, scene.cameras[1]))
