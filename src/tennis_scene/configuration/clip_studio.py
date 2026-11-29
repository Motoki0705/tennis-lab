"""Runtime configuration for Clip Studio discovery, editing, and export."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from omegaconf import DictConfig

from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    _mapping,
    _plain,
    _positive,
    _roots,
)
from src.utils.configuration import (
    ConfigField,
    PathResolver,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)

_EXPORT_SCHEMA = StrictConfigSchema(
    name="tennis_scene.export",
    fields={
        "fps": ConfigField.of(float, int, type(None)),
        "width": ConfigField.of(int, type(None)),
        "height": ConfigField.of(int, type(None)),
        "crf": ConfigField.of(int),
        "overwrite": ConfigField.of(bool),
    },
)


@dataclass(frozen=True, slots=True)
class ClipExportRuntimeConfig:
    """Resolved export configuration for one dataset video."""

    roots: RuntimePathRoots
    resolver: PathResolver
    source_directory: Path
    projects_path: Path
    dataset_id: str
    video_id: str
    video_paths: tuple[Path, ...]
    camera_ids: tuple[str, ...]
    output_dir: Path
    fps: float | None
    width: int | None
    height: int | None
    crf: int
    overwrite: bool

    @classmethod
    def _from_validated(cls, value: Mapping[str, object]) -> ClipExportRuntimeConfig:
        roots, resolver = _roots(value["paths"])
        from src.tennis_scene.clip_studio.layout import discover_clip_studio_layout

        layout = discover_clip_studio_layout(
            resolver, cast(str, value["source_directory"])
        )
        export = _mapping(value["export"], name="export")
        width = cast(int | None, export["width"])
        height = cast(int | None, export["height"])
        if (width is None) != (height is None):
            raise SemanticConfigurationError(
                "export.width and export.height must be specified together."
            )
        fps_raw = cast(float | int | None, export["fps"])
        if fps_raw is not None:
            _positive(fps_raw, name="export.fps")
        if width is not None:
            _positive(width, name="export.width")
        if height is not None:
            _positive(height, name="export.height")
        crf = cast(int, export["crf"])
        if crf < 0 or crf > 51:
            raise SemanticConfigurationError("export.crf must be in [0, 51].")
        return cls(
            roots=roots,
            resolver=resolver,
            source_directory=layout.source_directory,
            projects_path=layout.projects_path,
            dataset_id=layout.dataset_id,
            video_id=layout.video_id,
            video_paths=layout.video_paths,
            camera_ids=layout.camera_ids,
            output_dir=layout.dataset_directory,
            fps=None if fps_raw is None else float(fps_raw),
            width=width,
            height=height,
            crf=crf,
            overwrite=cast(bool, export["overwrite"]),
        )


@dataclass(frozen=True, slots=True)
class ClipStudioGUIRuntimeConfig:
    """Validated GUI settings for one clip-studio process."""

    canvas_width: int
    tile_width: int
    cache_frames: int
    seek_grab_threshold: int
    window_name: str
    zoom_step: float
    port: int


@dataclass(frozen=True, slots=True)
class AudioSyncRuntimeConfig:
    """Validated audio synchronization settings."""

    sample_rate: int
    envelope_rate: float
    max_seconds: float | None


@dataclass(frozen=True, slots=True)
class ClipStudioRuntimeConfig:
    """Validated GUI and project creation boundary."""

    export: ClipExportRuntimeConfig
    dataset_id: str
    video_id: str
    video_paths: tuple[Path, ...]
    camera_ids: tuple[str, ...]
    gui: ClipStudioGUIRuntimeConfig
    audio_sync: AudioSyncRuntimeConfig


_GUI_SCHEMA = StrictConfigSchema(
    name="tennis_scene.clip_studio.gui",
    fields={
        "canvas_width": ConfigField.of(int),
        "tile_width": ConfigField.of(int),
        "cache_frames": ConfigField.of(int),
        "seek_grab_threshold": ConfigField.of(int),
        "window_name": ConfigField.of(str),
        "zoom_step": ConfigField.of(float),
        "port": ConfigField.of(int),
    },
)

_AUDIO_SCHEMA = StrictConfigSchema(
    name="tennis_scene.clip_studio.audio_sync",
    fields={
        "sample_rate": ConfigField.of(int),
        "envelope_rate": ConfigField.of(float),
        "max_seconds": ConfigField.of(float, int, type(None)),
    },
)

_CLIP_STUDIO_SCHEMA = StrictConfigSchema(
    name="tennis_scene.clip_studio",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "source_directory": ConfigField.of(str),
        "gui": ConfigField.mapping(_GUI_SCHEMA),
        "audio_sync": ConfigField.mapping(_AUDIO_SCHEMA),
        "export": ConfigField.mapping(_EXPORT_SCHEMA),
    },
)


def parse_clip_studio_config(cfg: DictConfig) -> ClipStudioRuntimeConfig:
    """Discover and validate one canonical raw dataset video."""
    value = _CLIP_STUDIO_SCHEMA.validate(_plain(cfg))
    export = ClipExportRuntimeConfig._from_validated(value)
    gui = _mapping(value["gui"], name="gui")
    canvas_width = cast(int, gui["canvas_width"])
    tile_width = cast(int, gui["tile_width"])
    cache_frames = cast(int, gui["cache_frames"])
    seek_grab_threshold = cast(int, gui["seek_grab_threshold"])
    port = cast(int, gui["port"])
    if not 1 <= port <= 65535:
        raise SemanticConfigurationError("gui.port must be between 1 and 65535.")
    zoom_step = cast(float, gui["zoom_step"])
    for field_name, number in (
        ("canvas_width", canvas_width),
        ("tile_width", tile_width),
        ("cache_frames", cache_frames),
        ("seek_grab_threshold", seek_grab_threshold),
    ):
        _positive(number, name=f"gui.{field_name}")
    if zoom_step <= 1.0:
        raise SemanticConfigurationError("gui.zoom_step must be greater than 1.")
    window_name = cast(str, gui["window_name"])
    if not window_name:
        raise SemanticConfigurationError("gui.window_name must be non-empty.")
    audio = _mapping(value["audio_sync"], name="audio_sync")
    sample_rate = cast(int, audio["sample_rate"])
    envelope_rate = cast(float, audio["envelope_rate"])
    max_seconds_raw = cast(float | int | None, audio["max_seconds"])
    _positive(sample_rate, name="audio_sync.sample_rate")
    _positive(envelope_rate, name="audio_sync.envelope_rate")
    if max_seconds_raw is not None:
        _positive(max_seconds_raw, name="audio_sync.max_seconds")
    return ClipStudioRuntimeConfig(
        export=export,
        dataset_id=export.dataset_id,
        video_id=export.video_id,
        video_paths=export.video_paths,
        camera_ids=export.camera_ids,
        gui=ClipStudioGUIRuntimeConfig(
            canvas_width=canvas_width,
            tile_width=tile_width,
            cache_frames=cache_frames,
            seek_grab_threshold=seek_grab_threshold,
            window_name=window_name,
            zoom_step=zoom_step,
            port=port,
        ),
        audio_sync=AudioSyncRuntimeConfig(
            sample_rate=sample_rate,
            envelope_rate=envelope_rate,
            max_seconds=None if max_seconds_raw is None else float(max_seconds_raw),
        ),
    )


def validate_clip_studio_boundary(cfg: DictConfig) -> None:
    """Validate the complete clip-studio GUI boundary."""
    parse_clip_studio_config(cfg)
