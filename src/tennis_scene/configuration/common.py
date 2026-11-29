"""Shared schemas, parsing, and validation for tennis-scene configuration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

from src.utils.configuration import (
    ConfigField,
    PathResolver,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)
from src.utils.paths import PROJECT_ROOT

_PATH_FIELDS = {
    f"{role.value}_root": ConfigField.of(str)
    for role in (
        PathRole.PROJECT,
        PathRole.DATA,
        PathRole.CHECKPOINT,
        PathRole.ARTIFACT,
        PathRole.OUTPUT,
        PathRole.CACHE,
        PathRole.EXTERNAL_ASSET,
    )
}

PATHS_SCHEMA = StrictConfigSchema(name="tennis_scene.paths", fields=_PATH_FIELDS)


def _mapping(value: object, *, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}.")
    return value


def _plain(cfg: DictConfig) -> Mapping[str, object]:
    value = OmegaConf.to_container(cfg, resolve=True)
    return _mapping(value, name="tennis_scene configuration")


def _roots(value: object) -> tuple[RuntimePathRoots, PathResolver]:
    mapping = _mapping(value, name="tennis_scene.paths")
    PATHS_SCHEMA.validate(mapping)
    roots = RuntimePathRoots.from_mapping(mapping, repository_root=PROJECT_ROOT)
    return roots, PathResolver(roots)


def _sequence(value: object, *, name: str) -> tuple[object, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence.")
    return tuple(value)


def _nullable_sequence(value: object, *, name: str) -> tuple[object, ...] | None:
    if value is None:
        return None
    return _sequence(value, name=name)


def _nullable_string_sequence(value: object, *, name: str) -> tuple[str, ...] | None:
    values = _nullable_sequence(value, name=name)
    if values is None:
        return None
    if any(type(item) is not str for item in values):
        raise TypeError(f"{name} must contain exactly str values.")
    return tuple(cast(str, item) for item in values)


def _numeric_pair(value: object, *, name: str) -> tuple[float, float]:
    values = _sequence(value, name=name)
    if len(values) != 2:
        raise SemanticConfigurationError(f"{name} must contain exactly two values.")
    if any(type(item) not in (float, int) for item in values):
        raise TypeError(f"{name} must contain exactly two numeric values.")
    return float(cast(float | int, values[0])), float(cast(float | int, values[1]))


def _positive(value: int | float, *, name: str) -> None:
    if value <= 0:
        raise SemanticConfigurationError(f"{name} must be positive, got {value}.")


def _unit_interval(value: float, *, name: str) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise SemanticConfigurationError(f"{name} must be in [0, 1], got {value}.")


def _non_negative(value: float, *, name: str) -> None:
    if value < 0.0:
        raise SemanticConfigurationError(f"{name} must be non-negative, got {value}.")


def _single_component(value: str, *, name: str) -> str:
    if not value or Path(value).name != value or value in {".", ".."}:
        raise SemanticConfigurationError(f"{name} must be one path component.")
    return value


VISUALIZATION_ASSETS_SCHEMA = StrictConfigSchema(
    name="tennis_scene.visualization.assets",
    fields={
        "smpl_faces": ConfigField.of(str),
        "smpl_joint_regressor": ConfigField.of(str),
    },
)
