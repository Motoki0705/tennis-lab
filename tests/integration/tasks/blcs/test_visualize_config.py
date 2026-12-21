"""Hydra compose test for the BLCS visualize config with shared style keys."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.tasks.blcs.visualization.orchestrator import (
    RuntimeConfig,
    build_runtime_config,
)
from src.utils.configuration import (
    ConfigurationTypeError,
    UnknownConfigurationKeyError,
)
from src.utils.rendering.camera_view import CAMERA_PRESETS

pytestmark = [pytest.mark.integration]

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_CONFIG_DIR = _PROJECT_ROOT / "src" / "tasks" / "blcs" / "configs"


def _build(root: Path, overrides: list[str]) -> RuntimeConfig:
    # Resolve the repository-relative roots below a fresh directory, not the host's data.
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="visualize",
            overrides=[f"paths.project_root={root.as_posix()}", *overrides],
        )
    return build_runtime_config(cfg)


def test_default_config_parses_style_and_view(tmp_path: Path) -> None:
    runtime = _build(tmp_path, [])

    assert runtime.mode == "visualize"
    assert (
        runtime.scene_path
        == (tmp_path / "data/blcs/single_object/scenes/scene_000000").resolve()
    )
    assert runtime.animation_view == "3d"
    assert runtime.style.theme == "dark"
    assert runtime.style.show_minimap is True
    assert runtime.view_3d.mode == "static"
    assert runtime.view_3d.base == CAMERA_PRESETS["broadcast"]


def test_multiview_config_uses_canonical_single_object_scene(tmp_path: Path) -> None:
    runtime = _build(tmp_path, ["visualization=multiview"])

    assert (
        runtime.scene_path
        == (tmp_path / "data/blcs/single_object/scenes/scene_000000").resolve()
    )


def test_style_and_view_hydra_overrides(tmp_path: Path) -> None:
    runtime = _build(
        tmp_path,
        [
            "visualization.style.theme=light",
            "visualization.style.show_hud=false",
            "visualization.style.trail_length=15",
            "visualization.view_3d.preset=corner",
            "visualization.view_3d.mode=orbit",
        ]
    )

    assert runtime.style.theme == "light"
    assert runtime.style.show_hud is False
    assert runtime.style.trail_length == 15
    assert runtime.view_3d.mode == "orbit"
    assert runtime.view_3d.base == CAMERA_PRESETS["corner"]


def test_style_rejects_wrong_exact_type(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationTypeError, match="visualization.style.show_hud"):
        _build(tmp_path, ["visualization.style.show_hud=truthy"])


def test_removed_run_device_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnknownConfigurationKeyError, match="configuration.run"):
        _build(tmp_path, ["+run.device=cpu"])
