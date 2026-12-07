"""Dataset selection and pipeline override configuration for pseudo annotations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from omegaconf import DictConfig

from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    _nullable_string_sequence,
    _plain,
    _roots,
    _sequence,
)
from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id
from src.utils.configuration import (
    ConfigField,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)

_GENERATE_SCHEMA = StrictConfigSchema(
    name="tennis_scene.generate_dataset",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "match_directory": ConfigField.of(str),
        "clip_ids": ConfigField.of(list, tuple, type(None)),
        "overwrite": ConfigField.of(bool),
        "continue_on_error": ConfigField.of(bool),
        "pipeline_overrides": ConfigField.sequence(ConfigField.of(str)),
    },
)


@dataclass(frozen=True, slots=True)
class GenerateDatasetRuntimeConfig:
    roots: RuntimePathRoots
    match_directory: Path
    clip_ids: tuple[str, ...] | None
    overwrite: bool
    continue_on_error: bool
    pipeline_overrides: tuple[str, ...]


def parse_generate_dataset_config(cfg: DictConfig) -> GenerateDatasetRuntimeConfig:
    """Validate dataset generation before reading manifests or composing stages."""
    return _generate_dataset_runtime(_GENERATE_SCHEMA.validate(_plain(cfg)))


def _generate_dataset_runtime(value: Mapping[str, object]) -> GenerateDatasetRuntimeConfig:
    roots, resolver = _roots(value["paths"])
    layout = MatchLayout(resolver.resolve(PathRole.DATA, cast(str, value["match_directory"])))
    ids = _nullable_string_sequence(value["clip_ids"], name="clip_ids")
    parsed_ids = None
    if ids is not None:
        if any(split_match_clip_id(clip_id)[0] != layout.match_id for clip_id in ids):
            raise SemanticConfigurationError("clip_ids must belong to match_directory.")
        parsed_ids = ids
        if len(set(parsed_ids)) != len(parsed_ids):
            raise SemanticConfigurationError("clip_ids must be unique.")
    overrides = tuple(
        cast(str, item)
        for item in _sequence(value["pipeline_overrides"], name="pipeline_overrides")
    )
    if any(not override.strip() or "=" not in override for override in overrides):
        raise SemanticConfigurationError(
            "pipeline_overrides must contain non-empty Hydra key=value overrides."
        )
    override_keys = tuple(override.split("=", maxsplit=1)[0] for override in overrides)
    forbidden_keys = tuple(
        key for key in override_keys if key == "paths" or key.startswith("paths.")
    )
    if forbidden_keys:
        raise SemanticConfigurationError(
            "pipeline_overrides may not replace the generation boundary's path "
            f"authority: {forbidden_keys}."
        )
    return GenerateDatasetRuntimeConfig(
        roots=roots,
        match_directory=layout.root,
        clip_ids=parsed_ids,
        overwrite=cast(bool, value["overwrite"]),
        continue_on_error=cast(bool, value["continue_on_error"]),
        pipeline_overrides=overrides,
    )


def validate_generate_dataset_boundary(cfg: DictConfig) -> None:
    """Validate the complete pseudo-annotation generation boundary."""
    parse_generate_dataset_config(cfg)
