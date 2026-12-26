"""Runtime configuration for Human Annotation discovery, editing, and export."""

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
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import (
    ConfigField,
    PathRole,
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

    layout: MatchLayout
    fps: float | None
    width: int | None
    height: int | None
    crf: int
    overwrite: bool

    @classmethod
    def _from_validated(cls, value: Mapping[str, object]) -> ClipExportRuntimeConfig:
        roots, resolver = _roots(value["paths"])
        layout = MatchLayout.under(roots.data_root, cast(str, value["match_id"]))
        resolver.validate(PathRole.DATA, layout.root)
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
            layout=layout,
            fps=None if fps_raw is None else float(fps_raw),
            width=width,
            height=height,
            crf=crf,
            overwrite=cast(bool, export["overwrite"]),
        )


@dataclass(frozen=True, slots=True)
class HumanAnnotationGUIRuntimeConfig:
    """Validated GUI settings for one human-annotation process."""

    canvas_width: int
    tile_width: int
    cache_frames: int
    seek_grab_threshold: int
    window_name: str
    zoom_step: float
    port: int | None


@dataclass(frozen=True, slots=True)
class AudioSyncRuntimeConfig:
    """Validated audio synchronization settings."""

    sample_rate: int
    envelope_rate: float
    max_seconds: float | None


@dataclass(frozen=True, slots=True)
class HumanAnnotationRuntimeConfig:
    """Validated GUI and project creation boundary."""

    export: ClipExportRuntimeConfig
    video_paths: tuple[Path, ...]
    camera_ids: tuple[str, ...]
    gui: HumanAnnotationGUIRuntimeConfig
    audio_sync: AudioSyncRuntimeConfig
    audio_cache_dir: Path


_GUI_SCHEMA = StrictConfigSchema(
    name="tennis_scene.human_annotation.gui",
    fields={
        "canvas_width": ConfigField.of(int),
        "tile_width": ConfigField.of(int),
        "cache_frames": ConfigField.of(int),
        "seek_grab_threshold": ConfigField.of(int),
        "window_name": ConfigField.of(str),
        "zoom_step": ConfigField.of(float),
        "port": ConfigField.of(int, type(None)),
    },
)

_AUDIO_SCHEMA = StrictConfigSchema(
    name="tennis_scene.human_annotation.audio_sync",
    fields={
        "sample_rate": ConfigField.of(int),
        "envelope_rate": ConfigField.of(float),
        "max_seconds": ConfigField.of(float, int, type(None)),
    },
)

_HUMAN_ANNOTATION_SCHEMA = StrictConfigSchema(
    name="tennis_scene.human_annotation",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "match_id": ConfigField.of(str),
        "gui": ConfigField.mapping(_GUI_SCHEMA),
        "audio_sync": ConfigField.mapping(_AUDIO_SCHEMA),
        "export": ConfigField.mapping(_EXPORT_SCHEMA),
    },
)


def parse_human_annotation_config(cfg: DictConfig) -> HumanAnnotationRuntimeConfig:
    """Discover the raw camera videos for one match."""
    value = _HUMAN_ANNOTATION_SCHEMA.validate(_plain(cfg))
    export = ClipExportRuntimeConfig._from_validated(value)
    gui = _mapping(value["gui"], name="gui")
    canvas_width = cast(int, gui["canvas_width"])
    tile_width = cast(int, gui["tile_width"])
    cache_frames = cast(int, gui["cache_frames"])
    seek_grab_threshold = cast(int, gui["seek_grab_threshold"])
    port = cast(int | None, gui["port"])
    if port is not None and not 1 <= port <= 65535:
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
    videos = export.layout.discover_camera_paths()
    _, resolver = _roots(value["paths"])
    return HumanAnnotationRuntimeConfig(
        export=export,
        video_paths=videos,
        camera_ids=tuple(video.stem for video in videos),
        gui=HumanAnnotationGUIRuntimeConfig(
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
        audio_cache_dir=resolver.resolve(
            PathRole.CACHE, "human_annotation", export.layout.match_id
        ),
    )


def validate_human_annotation_boundary(cfg: DictConfig) -> None:
    """Validate the complete human-annotation GUI boundary."""
    parse_human_annotation_config(cfg)
