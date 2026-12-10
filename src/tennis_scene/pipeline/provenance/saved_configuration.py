"""Portable descriptions of the configuration used to build a scene."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any


def portable_settings(settings: Mapping[str, Any], match_root: Path) -> dict[str, Any]:
    """Describe paths in saved settings while runtime still binds assets by path and SHA-256."""
    def encode(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {key: encode(child) for key, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(child) for child in value]
        if isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_absolute():
                return path.relative_to(match_root).as_posix() if path.is_relative_to(match_root) else path.name
            windows = PureWindowsPath(value)
            if windows.is_absolute():
                return windows.name
        return value

    return {key: encode(value) for key, value in settings.items()}


def pipeline_config_bytes(settings: Mapping[str, Any], path_roots: Iterable[str]) -> bytes:
    document = {
        "schema": "tennis_scene.pipeline_config",
        "schema_version": 1,
        "path_roots": sorted(path_roots),
        "settings": settings,
    }
    return (json.dumps(document, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
