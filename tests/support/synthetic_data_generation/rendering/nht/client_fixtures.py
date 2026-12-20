from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.synthetic_data_generation.rendering.nht.contracts import (
    NHTRenderCamera,
    NHTRenderCommandRequest,
    NHTRenderRequest,
)
from src.synthetic_data_generation.scene_contract import RigidTransform


def _camera(camera_id: str = "novel") -> NHTRenderCamera:
    return NHTRenderCamera(
        camera_id=camera_id,
        width=8,
        height=6,
        intrinsics=(5.0, 0.0, 4.0, 0.0, 5.0, 3.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.from_matrix(np.eye(4)),
    )


def _scene(scene_path: Path) -> StandardSceneExport:
    (scene_path.parent / "cameras.json").write_text("{}", encoding="utf-8")
    np.save(
        scene_path.parent / "points_scene.npy",
        np.empty((0, 6), dtype=np.float32),
    )
    model_root = scene_path.parent / "model"
    model_root.mkdir(exist_ok=True)
    checkpoint_path = model_root / "model.pt"
    runtime_config_path = model_root / "runtime.json"
    if not checkpoint_path.exists():
        checkpoint_path.write_bytes(b"model")
    if not runtime_config_path.exists():
        runtime_config_path.write_text("{}", encoding="utf-8")
    points: NDArray[np.float32] = np.empty((0, 6), dtype=np.float32)
    points.setflags(write=False)
    return StandardSceneExport(
        scene_id="B00",
        export_root=scene_path.parent,
        scene_path=scene_path,
        cameras=(),
        points_scene=points,
        scene_from_sfm=tuple(float(value) for value in np.eye(4).ravel()),
        sfm_from_scene=tuple(float(value) for value in np.eye(4).ravel()),
        checkpoint_path=checkpoint_path,
        runtime_config_path=runtime_config_path,
    )


def _write_result(
    output: Path,
    *,
    dtype: type[np.float32] | type[np.float64] = np.float32,
    camera_ids: tuple[str, ...] = ("novel",),
) -> None:
    renders: list[dict[str, object]] = []
    for camera_id in camera_ids:
        frame = output / camera_id
        frame.mkdir(parents=True)
        np.save(frame / "rgb.npy", np.full((6, 8, 3), 0.5, dtype=dtype))
        np.save(frame / "alpha.npy", np.ones((6, 8, 1), dtype=dtype))
        np.save(frame / "depth.npy", np.ones((6, 8, 1), dtype=dtype))
        Image.new("RGB", (8, 6)).save(frame / "rgb.png")
        Image.new("L", (8, 6)).save(frame / "alpha.png")
        renders.append(
            {
                "camera_id": camera_id,
                "request_source": "arbitrary",
                "width": 8,
                "height": 6,
                "rgb": f"{camera_id}/rgb.npy",
                "rgb_preview": f"{camera_id}/rgb.png",
                "alpha": f"{camera_id}/alpha.npy",
                "alpha_preview": f"{camera_id}/alpha.png",
                "depth": f"{camera_id}/depth.npy",
            }
        )
    (output / "render.json").write_text(
        json.dumps(
            {
                "schema": "nht_render_result_v1",
                "scene_schema": "nht_standard_scene_v1",
                "scene_id": "B00",
                "coordinate_space": "canonical NHT scene space",
                "export_validation": {},
                "renders": renders,
            }
        ),
        encoding="utf-8",
    )


def _command(
    tmp_path: Path,
    *,
    output_name: str = "render",
    camera_ids: tuple[str, ...] = ("novel",),
) -> NHTRenderCommandRequest:
    scene_path = tmp_path / "B00/reconstruction/export/scene.json"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    if not scene_path.exists():
        scene_path.write_text("{}", encoding="utf-8")
    return NHTRenderCommandRequest(
        scene_path=scene_path,
        output_directory=tmp_path / f"datasets/court/staging/{output_name}",
        arbitrary_cameras=NHTRenderRequest(
            tuple(_camera(camera_id) for camera_id in camera_ids)
        ),
        arbitrary_request_path=tmp_path
        / f"datasets/court/staging/{output_name}-request.json",
    )
