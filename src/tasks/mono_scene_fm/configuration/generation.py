"""Validate every stage before opening the selected match."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import DictConfig, OmegaConf

from src.tasks.base.annotation.contracts import Document, Identifier
from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots
from src.utils.configuration.output_layout import dataset_output_path
from src.utils.paths import PROJECT_ROOT


class Generation(Document):
    stage: Literal["inputs", "tasks", "annotate", "teacher", "smoke"]
    dataset: str
    release_file: Identifier
    allow_unreviewed_release: bool
    run_id: Identifier


@dataclass(frozen=True)
class Request:
    generation: Generation
    match: Path
    dataset: Path
    sheets: Path
    smoke: Path


def parse_generation(config: DictConfig) -> Request:
    raw = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(raw, dict) or set(raw) != {"paths", "generation"}:
        raise ValueError("Expected paths and generation")
    roots = RuntimePathRoots.from_mapping(raw["paths"], repository_root=PROJECT_ROOT)
    resolver = PathResolver(roots)
    g = Generation.model_validate(raw["generation"])
    if g.allow_unreviewed_release and g.stage != "teacher":
        raise ValueError("allow_unreviewed_release applies only to teacher")
    if not g.release_file.endswith(".json"):
        raise ValueError("Expected a JSON annotation filename")
    version = g.dataset.rsplit("/", 1)[-1]
    if g.dataset != dataset_output_path("mono_scene_fm", version):
        raise ValueError("Expected mono_scene_fm/<version>")
    return Request(
        g,
        resolver.resolve(PathRole.DATA, "tennis_multiview/matches/match_001"),
        resolver.resolve(PathRole.DATA, g.dataset),
        resolver.resolve(
            PathRole.OUTPUT, "mono_scene_fm", "annotate", version, g.run_id
        ),
        resolver.resolve(PathRole.OUTPUT, "mono_scene_fm", "analyze", "s5", g.run_id),
    )


def validate_generation(config: DictConfig) -> None:
    parse_generation(config)
