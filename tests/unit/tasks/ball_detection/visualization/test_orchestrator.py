"""Runtime-contract tests for ball visualization orchestration."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import torch
from omegaconf import DictConfig, ListConfig, open_dict

from src.tasks.ball_detection.configuration import validate_visualization
from src.tasks.ball_detection.scripts import visualize as visualize_script
from src.tasks.ball_detection.visualization import orchestrator
from src.tasks.ball_detection.visualization.orchestrator import (
    build_runtime_config,
    overlay_playback_fps,
)
from src.utils.configuration import ConfigurationError
from src.utils.device import DeviceSelectionError
from tests.support.tasks.ball_detection.orchestrator import _visualization_config


def test_runtime_config_keeps_resolved_torch_device(tmp_path: Path) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    assert isinstance(config.data.image_size, ListConfig)
    assert isinstance(config.data.augmentation.normalize_imagenet.mean, ListConfig)
    assert isinstance(config.visualization.draw.gt_color_rgb, ListConfig)

    runtime = build_runtime_config(config)

    assert isinstance(runtime.device, torch.device)
    assert runtime.device == torch.device("cpu")
    assert runtime.image_size_hw == (288, 512)
    assert runtime.imagenet_mean == (0.485, 0.456, 0.406)
    assert runtime.draw.gt_color_rgb == (255, 96, 96)
    assert runtime.layout == "grid_2x2"
    assert runtime.grid.background_rgb == (18, 18, 18)
    assert runtime.overlay_output_width == 960
    assert runtime.start_frame == 0
    assert runtime.overlay_styles == ("ring",)


@pytest.mark.parametrize("layout", ["unknown", "", "GRID_2X2"])
def test_unknown_layout_is_rejected_at_runtime_and_cli_boundary(
    layout: str, tmp_path: Path
) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.layout = layout
    with pytest.raises(ValueError, match="visualization.layout"):
        build_runtime_config(config)
    with pytest.raises(ConfigurationError, match="visualization.layout"):
        validate_visualization(config)


def test_layout_is_required(tmp_path: Path) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    with open_dict(config):
        del config.visualization.layout
    with pytest.raises(ConfigurationError, match="layout"):
        validate_visualization(config)


@pytest.mark.parametrize("width", [0, -1])
def test_nonpositive_overlay_width_is_rejected(width: int, tmp_path: Path) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.overlay.output_width = width
    with pytest.raises(ValueError, match="output_width"):
        build_runtime_config(config)
    with pytest.raises(ConfigurationError, match="output_width"):
        validate_visualization(config)


def test_negative_start_frame_is_rejected_before_loading_data(tmp_path: Path) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.start_frame = -1
    with pytest.raises(ValueError, match="start_frame"):
        build_runtime_config(config)
    with pytest.raises(ConfigurationError, match="start_frame"):
        validate_visualization(config)


@pytest.mark.parametrize("stride", [1, 2, 5])
def test_source_speed_fps_is_divided_by_render_stride(stride: int) -> None:
    source_fps = 2997003 / 50000
    fps = overlay_playback_fps(None, source_fps, stride)
    assert fps == pytest.approx(source_fps / stride)
    assert (1010 / stride) / fps == pytest.approx(1010 / source_fps)
    assert overlay_playback_fps(15, source_fps, stride) == 15


@pytest.mark.parametrize("field,value", [
    ("frame_stride", 0), ("frame_stride", -1), ("styles", []),
    ("styles", ["unknown"]), ("styles", ["ring", "ring"]),
])
def test_invalid_overlay_settings_are_rejected(
    field: str, value: object, tmp_path: Path
) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.overlay[field] = value
    with pytest.raises(ValueError, match=field):
        build_runtime_config(config)
    with pytest.raises(ConfigurationError, match=field):
        validate_visualization(config)


def test_source_speed_requires_overlay_layout(tmp_path: Path) -> None:
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.fps = None
    with pytest.raises(ValueError, match="requires overlay"):
        build_runtime_config(config)
    with pytest.raises(ConfigurationError, match="requires overlay"):
        validate_visualization(config)


def test_runtime_config_rejects_unavailable_cuda_before_predictor_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    constructions: list[object] = []
    monkeypatch.setattr(
        orchestrator.BallDetectionPredictor,
        "load_from_checkpoint",
        lambda *_args, **_kwargs: constructions.append(object()),
    )
    raw_main = cast(
        Callable[[DictConfig], int],
        inspect.unwrap(visualize_script.main),
    )

    with pytest.raises(DeviceSelectionError, match="CUDA is unavailable"):
        raw_main(_visualization_config(tmp_path, device="cuda"))

    assert constructions == []
