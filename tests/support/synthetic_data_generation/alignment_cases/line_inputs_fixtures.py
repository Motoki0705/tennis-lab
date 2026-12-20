from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.synthetic_data_generation.rendering.nht.contracts import (
    NHTRenderCommandRequest,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera


@dataclass
class _RenderClient:
    color: int = 173
    error: Exception | None = None
    request: NHTRenderCommandRequest | None = None
    environment: dict[str, str] | None = None
    timeout_seconds: float | None = None

    def render(
        self,
        request: NHTRenderCommandRequest,
        *,
        environment: dict[str, str],
        timeout_seconds: float,
    ) -> Any:
        self.request = request
        self.environment = dict(environment)
        self.timeout_seconds = timeout_seconds
        if self.error is not None:
            raise self.error
        records = []
        for camera_id in request.observed_camera_ids:
            output = request.output_directory / camera_id
            output.mkdir(parents=True)
            preview = output / "rgb.png"
            Image.fromarray(
                np.full((4, 6, 3), self.color, dtype=np.uint8),
                mode="RGB",
            ).save(preview)
            records.append(
                SimpleNamespace(
                    camera_id=camera_id,
                    request_source="observed",
                    width=6,
                    height=4,
                    rgb_preview_path=preview,
                )
            )
        return SimpleNamespace(scene_id="scene-a", records=tuple(records))


def _scene(tmp_path: Path) -> StandardSceneExport:
    export = (tmp_path / "reconstruction/export").resolve()
    images = export / "images"
    model = export / "model"
    images.mkdir(parents=True)
    model.mkdir()
    scene_path = export / "scene.json"
    scene_path.write_text('{"schema":"test"}\n', encoding="utf-8")
    (export / "cameras.json").write_text('{"schema":"test"}\n', encoding="utf-8")
    checkpoint = model / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    runtime_config = model / "runtime-config.json"
    runtime_config.write_text('{"schema":"test"}\n', encoding="utf-8")
    cameras = []
    for index in range(2):
        image_path = images / f"camera-{index}.png"
        Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8), mode="RGB").save(
            image_path
        )
        cameras.append(
            SceneCamera(
                camera_id=f"camera-{index}",
                source_frame_index=index,
                width=6,
                height=4,
                intrinsics=(4.0, 0.0, 3.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0),
                camera_to_scene=RigidTransform.identity(),
                image_path=str(image_path),
            )
        )
    return StandardSceneExport(
        scene_id="scene-a",
        export_root=export,
        scene_path=scene_path,
        cameras=tuple(cameras),
        points_scene=np.zeros((4, 6), dtype=np.float32),
        scene_from_sfm=tuple(float(value) for value in np.eye(4).ravel()),
        sfm_from_scene=tuple(float(value) for value in np.eye(4).ravel()),
        checkpoint_path=checkpoint,
        runtime_config_path=runtime_config,
    )


def _executable(tmp_path: Path) -> Path:
    path = (tmp_path / "bin/nht-render").resolve()
    path.parent.mkdir(exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path
