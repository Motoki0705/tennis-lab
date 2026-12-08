"""Runtime configuration for the scene renderer and per-task visualizations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from omegaconf import DictConfig, OmegaConf

from src.tasks.base.visualization import parse_view_3d
from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    VISUALIZATION_ASSETS_SCHEMA,
    _mapping,
    _numeric_pair,
    _plain,
    _positive,
    _roots,
    _sequence,
    _unit_interval,
)
from src.utils.configuration import (
    ConfigField,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)
from src.utils.rendering.camera_view import CameraController

_STYLE_SCHEMA = StrictConfigSchema(
    name="tennis_scene.visualization.style",
    fields={
        "trail_length": ConfigField.of(int),
        "show_trail": ConfigField.of(bool),
        "figsize": ConfigField.sequence(ConfigField.of(int, float)),
        "player_representation": ConfigField.of(str),
        "mesh_alpha": ConfigField.of(float),
        "theme": ConfigField.of(str),
        "show_ball_shadow": ConfigField.of(bool),
        "show_player_shadow": ConfigField.of(bool),
        "show_player_trail": ConfigField.of(bool),
        "player_trail_length": ConfigField.of(int),
        "show_bounces": ConfigField.of(bool),
        "show_hud": ConfigField.of(bool),
        "show_minimap": ConfigField.of(bool),
    },
)

_CAMERA_SCHEMA = StrictConfigSchema(
    name="tennis_scene.visualization.camera",
    fields={
        "preset": ConfigField.of(str, type(None)),
        "elev": ConfigField.of(float, int, type(None)),
        "azim": ConfigField.of(float, int, type(None)),
        "zoom": ConfigField.of(float, int, type(None)),
        "mode": ConfigField.of(str),
        "orbit_period_s": ConfigField.of(float),
        "keyframes": ConfigField.of(list, tuple, type(None)),
    },
)

_VISUALIZATION_SCHEMA = StrictConfigSchema(
    name="tennis_scene.visualization",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "assets": ConfigField.mapping(VISUALIZATION_ASSETS_SCHEMA),
        "input": ConfigField.of(str),
        "output": ConfigField.of(str, type(None)),
        "preview_output": ConfigField.of(str),
        "display": ConfigField.of(bool),
        "start_frame": ConfigField.of(int),
        "end_frame": ConfigField.of(int, type(None)),
        "fps": ConfigField.of(float, int, type(None)),
        "dpi": ConfigField.of(int),
        "writer": ConfigField.of(str),
        "style": ConfigField.mapping(_STYLE_SCHEMA),
        "camera": ConfigField.mapping(_CAMERA_SCHEMA),
    },
)


def _require_inputs(cfg: DictConfig, *fields: str) -> None:
    for field in fields:
        if OmegaConf.is_missing(cfg, field):
            raise SemanticConfigurationError(f"{field} must be specified.")


@dataclass(frozen=True, slots=True)
class TennisSceneVisualizationStyleConfig:
    """Exact typed style settings specific to the integrated scene renderer."""

    trail_length: int
    show_trail: bool
    figsize: tuple[float, float]
    player_representation: Literal["smpl", "skeleton"]
    mesh_alpha: float
    theme: Literal["light", "dark"]
    show_ball_shadow: bool
    show_player_shadow: bool
    show_player_trail: bool
    player_trail_length: int
    show_bounces: bool
    show_hud: bool
    show_minimap: bool


@dataclass(frozen=True, slots=True)
class VisualizationRuntimeConfig:
    roots: RuntimePathRoots
    smpl_faces_path: Path
    smpl_joint_regressor_path: Path
    input_path: Path
    output_path: Path | None
    preview_output: Path
    display: bool
    start_frame: int
    end_frame: int | None
    fps: float | None
    dpi: int
    writer: str
    style: TennisSceneVisualizationStyleConfig
    camera: CameraController


def parse_visualization_config(cfg: DictConfig) -> VisualizationRuntimeConfig:
    """Validate visualization paths, style, and complete camera fields."""
    _require_inputs(cfg, "input")
    value = _VISUALIZATION_SCHEMA.validate(_plain(cfg))
    roots, resolver = _roots(value["paths"])
    assets = _mapping(value["assets"], name="assets")
    camera = parse_view_3d(_mapping(value["camera"], name="camera"))
    style = _mapping(value["style"], name="style")
    player_representation = cast(str, style["player_representation"])
    if player_representation not in {"smpl", "skeleton"}:
        raise SemanticConfigurationError(
            "style.player_representation must be 'smpl' or 'skeleton'."
        )
    theme = cast(str, style["theme"])
    if theme not in {"light", "dark"}:
        raise SemanticConfigurationError("style.theme must be 'light' or 'dark'.")
    trail_length = cast(int, style["trail_length"])
    player_trail_length = cast(int, style["player_trail_length"])
    _positive(trail_length, name="style.trail_length")
    _positive(player_trail_length, name="style.player_trail_length")
    mesh_alpha = cast(float, style["mesh_alpha"])
    _unit_interval(mesh_alpha, name="style.mesh_alpha")
    figsize = _numeric_pair(style["figsize"], name="style.figsize")
    _positive(figsize[0], name="style.figsize[0]")
    _positive(figsize[1], name="style.figsize[1]")
    raw_output = value["output"]
    fps_raw = cast(float | int | None, value["fps"])
    if fps_raw is not None:
        _positive(fps_raw, name="fps")
    start_frame = cast(int, value["start_frame"])
    end_frame = cast(int | None, value["end_frame"])
    if start_frame < 0:
        raise SemanticConfigurationError("start_frame must be >= 0.")
    if end_frame is not None and end_frame <= start_frame:
        raise SemanticConfigurationError("end_frame must be greater than start_frame.")
    dpi = cast(int, value["dpi"])
    _positive(dpi, name="dpi")
    writer = cast(str, value["writer"])
    if not writer:
        raise SemanticConfigurationError("writer must be non-empty.")
    return VisualizationRuntimeConfig(
        roots=roots,
        smpl_faces_path=resolver.resolve(
            PathRole.CHECKPOINT, cast(str, assets["smpl_faces"])
        ),
        smpl_joint_regressor_path=resolver.resolve(
            PathRole.CHECKPOINT, cast(str, assets["smpl_joint_regressor"])
        ),
        input_path=resolver.resolve(PathRole.ARTIFACT, cast(str, value["input"])),
        output_path=None
        if raw_output is None
        else resolver.resolve(PathRole.OUTPUT, cast(str, raw_output)),
        preview_output=resolver.resolve(
            PathRole.OUTPUT, cast(str, value["preview_output"])
        ),
        display=cast(bool, value["display"]),
        start_frame=start_frame,
        end_frame=end_frame,
        fps=None if fps_raw is None else float(fps_raw),
        dpi=dpi,
        writer=writer,
        style=TennisSceneVisualizationStyleConfig(
            trail_length=trail_length,
            show_trail=cast(bool, style["show_trail"]),
            figsize=figsize,
            player_representation=cast(
                Literal["smpl", "skeleton"], player_representation
            ),
            mesh_alpha=mesh_alpha,
            theme=cast(Literal["light", "dark"], theme),
            show_ball_shadow=cast(bool, style["show_ball_shadow"]),
            show_player_shadow=cast(bool, style["show_player_shadow"]),
            show_player_trail=cast(bool, style["show_player_trail"]),
            player_trail_length=player_trail_length,
            show_bounces=cast(bool, style["show_bounces"]),
            show_hud=cast(bool, style["show_hud"]),
            show_minimap=cast(bool, style["show_minimap"]),
        ),
        camera=camera,
    )


_VISUALIZE_TASKS_SCHEMA = StrictConfigSchema(
    name="tennis_scene.visualize_tasks",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "scene_path": ConfigField.of(str),
        "video_paths": ConfigField.sequence(ConfigField.of(str)),
        "tasks": ConfigField.sequence(ConfigField.of(str)),
        "start_frame": ConfigField.of(int),
        "end_frame": ConfigField.of(int, type(None)),
        "fps": ConfigField.of(float, int, type(None)),
        "kp_conf_threshold": ConfigField.of(float),
        "trail_length": ConfigField.of(int),
        "dpi": ConfigField.of(int),
        "output_directory": ConfigField.of(str),
    },
)

_VISUALIZATION_TASK_NAMES = frozenset(
    {"ball_detection", "court_kp", "gvhmr", "plcs", "blcs", "person_observations", "player_reconstruction", "ball_reconstruction"}
)


@dataclass(frozen=True, slots=True)
class VisualizeTasksRuntimeConfig:
    scene_path: Path
    video_paths: tuple[Path, ...]
    tasks: tuple[str, ...]
    start_frame: int
    end_frame: int | None
    fps: float | None
    kp_conf_threshold: float
    trail_length: int
    dpi: int
    output_directory: Path


def parse_visualize_tasks_config(cfg: DictConfig) -> VisualizeTasksRuntimeConfig:
    """Validate per-task visualization without metadata or pickle fallback."""
    _require_inputs(cfg, "scene_path", "video_paths")
    value = _VISUALIZE_TASKS_SCHEMA.validate(_plain(cfg))
    _, resolver = _roots(value["paths"])
    raw_fps = cast(float | int | None, value["fps"])
    if raw_fps is not None:
        _positive(raw_fps, name="fps")
    videos = tuple(
        resolver.resolve(PathRole.DATA, cast(str, item))
        for item in _sequence(value["video_paths"], name="video_paths")
    )
    if not videos:
        raise SemanticConfigurationError("video_paths must not be empty.")
    tasks = tuple(cast(str, item) for item in _sequence(value["tasks"], name="tasks"))
    if not tasks:
        raise SemanticConfigurationError("tasks must not be empty.")
    unknown_tasks = set(tasks) - _VISUALIZATION_TASK_NAMES
    if unknown_tasks:
        raise SemanticConfigurationError(
            f"Unknown visualization tasks: {sorted(unknown_tasks)}."
        )
    if len(set(tasks)) != len(tasks):
        raise SemanticConfigurationError("tasks must be unique.")
    start_frame = cast(int, value["start_frame"])
    end_frame = cast(int | None, value["end_frame"])
    if start_frame < 0:
        raise SemanticConfigurationError("start_frame must be >= 0.")
    if end_frame is not None and end_frame <= start_frame:
        raise SemanticConfigurationError("end_frame must be greater than start_frame.")
    kp_conf_threshold = cast(float, value["kp_conf_threshold"])
    _unit_interval(kp_conf_threshold, name="kp_conf_threshold")
    trail_length = cast(int, value["trail_length"])
    dpi = cast(int, value["dpi"])
    _positive(trail_length, name="trail_length")
    _positive(dpi, name="dpi")
    return VisualizeTasksRuntimeConfig(
        scene_path=resolver.resolve(PathRole.ARTIFACT, cast(str, value["scene_path"])),
        video_paths=videos,
        tasks=tasks,
        start_frame=start_frame,
        end_frame=end_frame,
        fps=None if raw_fps is None else float(raw_fps),
        kp_conf_threshold=kp_conf_threshold,
        trail_length=trail_length,
        dpi=dpi,
        output_directory=resolver.resolve(
            PathRole.OUTPUT, cast(str, value["output_directory"])
        ),
    )


def validate_visualization_boundary(cfg: DictConfig) -> None:
    """Validate the complete integrated-scene visualization boundary."""
    parse_visualization_config(cfg)


def validate_visualize_tasks_boundary(cfg: DictConfig) -> None:
    """Validate the complete per-task visualization boundary."""
    parse_visualize_tasks_config(cfg)
