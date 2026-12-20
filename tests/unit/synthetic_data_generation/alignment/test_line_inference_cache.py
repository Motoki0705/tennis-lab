"""Tests for durable court-line model output reuse."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from PIL import Image

from src.synthetic_data_generation.alignment.line_inference_cache import (
    load_or_predict_line_probabilities,
)
from src.synthetic_data_generation.alignment.line_inputs import (
    AlignmentLineInputBatch,
    AlignmentLineInputView,
    CourtLineInputSource,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera


def test_rendered_inputs_never_reuse_captured_rgb_cache(tmp_path: Path) -> None:
    export_root = tmp_path / "B01/reconstruction/export"
    image_path = export_root / "images/frame.png"
    image_path.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8), mode="RGB").save(image_path)
    scene = SimpleNamespace(scene_id="B01", export_root=export_root)
    camera = SceneCamera(
        camera_id="camera-0",
        source_frame_index=0,
        width=6,
        height=4,
        intrinsics=(4.0, 0.0, 3.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.identity(),
        image_path=str(image_path),
    )
    rendered = AlignmentLineInputBatch(
        source=CourtLineInputSource.NHT_RENDERED_RGB,
        provenance={"schema": "test_source_v1"},
        views=(
            AlignmentLineInputView(
                camera=camera,
                image_rgb=np.zeros((4, 6, 3), dtype=np.uint8),
            ),
        ),
    )
    captured = replace(rendered, source=CourtLineInputSource.CAPTURED_RGB)
    calls = 0

    def predict(_image: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        nonlocal calls
        calls += 1
        return np.full((3, 5), calls / 10.0, dtype=np.float32)

    for inputs in (captured, rendered):
        load_or_predict_line_probabilities(
            scene=cast(Any, scene),
            inputs=inputs,
            detector_identity={"model": "fixed"},
            predict_probability=predict,
        )

    assert calls == 2
    assert len(list((tmp_path / "B01/court-line-inference").iterdir())) == 2
