"""Runtime configuration for Blender bundle export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from omegaconf import DictConfig

from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    VISUALIZATION_ASSETS_SCHEMA,
    _mapping,
    _plain,
    _positive,
    _roots,
)
from src.tennis_scene.visualization.blender.export.bundle import BlenderBundleConfig
from src.utils.configuration import (
    ConfigField,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)

_BLENDER_EXPORT_SCHEMA = StrictConfigSchema(
    name="tennis_scene.blender_export",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "assets": ConfigField.mapping(VISUALIZATION_ASSETS_SCHEMA),
        "input": ConfigField.of(str),
        "output": ConfigField.of(str),
        "camera_id": ConfigField.of(str),
        "player_max_gap_frames": ConfigField.of(int),
        "ball_max_gap_frames": ConfigField.of(int),
        "max_ball_reprojection_median_px": ConfigField.of(float, int),
        "sensor_width_mm": ConfigField.of(float, int),
        "plate_jpeg_quality": ConfigField.of(int),
    },
)


@dataclass(frozen=True, slots=True)
class BlenderExportRuntimeConfig:
    roots: RuntimePathRoots
    smpl_faces_path: Path
    smpl_joint_regressor_path: Path
    input_path: Path
    output_path: Path
    bundle: BlenderBundleConfig


def parse_blender_export_config(cfg: DictConfig) -> BlenderExportRuntimeConfig:
    """Validate Blender bundle export paths and explicit synthesis limits."""
    value = _BLENDER_EXPORT_SCHEMA.validate(_plain(cfg))
    roots, resolver = _roots(value["paths"])
    assets = _mapping(value["assets"], name="assets")
    camera_id = cast(str, value["camera_id"])
    if not camera_id.strip():
        raise SemanticConfigurationError("camera_id must be non-empty.")
    sensor_width_mm = float(cast(float, value["sensor_width_mm"]))
    _positive(sensor_width_mm, name="sensor_width_mm")
    try:
        bundle = BlenderBundleConfig(
            camera_id=camera_id,
            player_max_gap_frames=cast(int, value["player_max_gap_frames"]),
            ball_max_gap_frames=cast(int, value["ball_max_gap_frames"]),
            max_ball_reprojection_median_px=float(
                cast(float, value["max_ball_reprojection_median_px"])
            ),
            sensor_width_mm=sensor_width_mm,
            plate_jpeg_quality=cast(int, value["plate_jpeg_quality"]),
        )
    except ValueError as error:
        raise SemanticConfigurationError(str(error)) from error
    return BlenderExportRuntimeConfig(
        roots=roots,
        smpl_faces_path=resolver.resolve(
            PathRole.CHECKPOINT, cast(str, assets["smpl_faces"])
        ),
        smpl_joint_regressor_path=resolver.resolve(
            PathRole.CHECKPOINT, cast(str, assets["smpl_joint_regressor"])
        ),
        input_path=resolver.resolve(PathRole.ARTIFACT, cast(str, value["input"])),
        output_path=resolver.resolve(PathRole.OUTPUT, cast(str, value["output"])),
        bundle=bundle,
    )


def validate_blender_export_boundary(cfg: DictConfig) -> None:
    """Validate the complete Blender bundle export boundary."""
    parse_blender_export_config(cfg)
