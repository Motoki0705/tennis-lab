"""Production annotation storage, with an explicit root for isolated runs."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT

from .contracts import ArtifactRef, relative_path

Area = Literal[
    "sources",
    "clips",
    "predictions",
    "annotations",
    "campaigns",
    "cache",
    "resources",
    "models",
    "storage_inventories",
    "storage_plans",
    "storage_gc",
    "storage_decisions",
    "migration_plans",
    "migration_staging",
    "migration_archive",
]
_AREAS: dict[Area, str] = {
    "sources": "media/sources",
    "clips": "media/clips",
    "predictions": "predictions",
    "annotations": "annotations",
    "campaigns": "campaigns",
    "cache": "cache",
    "resources": "resources",
    "models": "models",
    "storage_inventories": "storage/inventories",
    "storage_plans": "storage/plans",
    "storage_gc": "storage/gc",
    "storage_decisions": "storage/decisions",
    "migration_plans": "migration/plans",
    "migration_staging": "migration/staging",
    "migration_archive": "migration/archive",
}
_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\Z")
RUNTIME_ROOT_ENV = "TENNIS_ANNOTATION_RUNTIME_ROOT"


def _no_symlinks(path: Path, boundary: Path) -> None:
    if not path.is_relative_to(boundary):
        raise ValueError("path escapes the declared boundary")
    for entry in (path, *path.parents):
        if entry.is_symlink():
            raise ValueError(f"annotation paths must not contain symlinks: {entry}")
        if entry == boundary:
            break


@dataclass(frozen=True, slots=True)
class AnnotationLayout:
    """Construct with production() or testing(); construction performs no writes."""

    repository: Path
    root: Path
    mode: Literal["production", "test"]
    review_namespace: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"production", "test"}:
            raise ValueError("explicit production or test mode is required")
        if not self.repository.is_absolute() or not self.root.is_absolute():
            raise ValueError("layout roots must be absolute")
        if (
            self.repository != self.repository.resolve()
            or self.root != self.root.absolute()
        ):
            raise ValueError("layout roots must be normalized")
        boundary = self.repository
        if self.mode == "production" and self.root != self.repository / "outputs/chat_annotation":
            if str(self.root) != os.environ.get(RUNTIME_ROOT_ENV):
                raise ValueError("production root is fixed unless an explicit runtime root is configured")
            boundary = Path(self.root.anchor)
        _no_symlinks(self.root, boundary)
        if self.review_namespace is not None and not _COMPONENT.fullmatch(
            self.review_namespace
        ):
            raise ValueError("benchmark review namespace must be one campaign identity")

    def for_benchmark(self, campaign_id: str) -> AnnotationLayout:
        if self.review_namespace not in {None, campaign_id}:
            raise ValueError("cannot replace an existing benchmark review namespace")
        return replace(self, review_namespace=campaign_id)

    def shared(self) -> AnnotationLayout:
        """Resource accounting and shared immutable input references keep one root."""
        return replace(self, review_namespace=None)

    @classmethod
    def production(cls, source_root: Path = PROJECT_ROOT) -> AnnotationLayout:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        )
        repository = Path(result.stdout.strip()).resolve().parent
        configured = os.environ.get(RUNTIME_ROOT_ENV)
        root = repository / "outputs/chat_annotation" if configured is None else Path(configured)
        if root != root.resolve():
            raise ValueError("annotation runtime root must be absolute and normalized")
        return cls(repository, root, "production")

    @classmethod
    def testing(cls, root: Path) -> AnnotationLayout:
        if not root.is_absolute():
            raise ValueError("test root must be explicitly absolute")
        return cls(root.parent.resolve(), root, "test")

    @property
    def resolver(self) -> PathResolver:
        repo = self.repository
        return PathResolver(
            RuntimePathRoots(
                project_root=repo,
                data_root=repo / "data",
                checkpoint_root=repo / "ckpt",
                artifact_root=repo / "outputs",
                output_root=self.root,
                cache_root=self.root / "cache",
                external_asset_root=repo / "third_party",
            )
        )

    def _check_runtime_path(self, candidate: Path) -> None:
        _no_symlinks(candidate, self.root)
        boundary = (
            self.repository
            if self.root.is_relative_to(self.repository)
            else Path(self.root.anchor)
        )
        _no_symlinks(self.root, boundary)

    def path(self, area: Area, *components: str) -> Path:
        if area not in _AREAS:
            raise ValueError(f"unregistered annotation output area: {area}")
        for part in components:
            if not _COMPONENT.fullmatch(part):
                raise ValueError("output identity must be one filename component")
        if self.review_namespace is not None and area == "models":
            raise ValueError("benchmark review cannot write model adoption artifacts")
        candidate = (
            self.root
            / "campaigns"
            / self.review_namespace
            / "benchmark"
            / "annotations"
            if self.review_namespace is not None and area == "annotations"
            else self.root / _AREAS[area]
        )
        for part in components:
            candidate /= part
        self._check_runtime_path(candidate)
        resolved: Path
        if area == "cache":
            resolved = self.resolver.validate(PathRole.CACHE, candidate)
        else:
            resolved = self.resolver.resolve_beneath(
                PathRole.OUTPUT, self.root, candidate.relative_to(self.root)
            )
        return resolved

    @property
    def registry(self) -> Path:
        candidate = (
            self.path(
                "campaigns", self.review_namespace, "benchmark", "registry.sqlite3"
            )
            if self.review_namespace is not None
            else self.root / "registry.sqlite3"
        )
        self._check_runtime_path(candidate)
        return candidate

    def artifact_path(self, reference: ArtifactRef) -> Path:
        relative_path(reference.path)
        role = {
            "annotation": PathRole.OUTPUT,
            "data": PathRole.DATA,
            "checkpoint": PathRole.CHECKPOINT,
            "artifact": PathRole.ARTIFACT,
        }[reference.role]
        candidate = self.resolver.roots.root(role) / reference.path
        if reference.role == "annotation":
            self._check_runtime_path(candidate)
        else:
            _no_symlinks(candidate, self.repository)
        if reference.role == "annotation" and Path(reference.path).parts[0] == "cache":
            # Cache artifacts keep annotation-root-relative identities, but the
            # shared resolver reserves this prefix for its cache role.
            cached: Path = self.resolver.validate(PathRole.CACHE, candidate)
            return cached
        resolved: Path = self.resolver.resolve(role, reference.path)
        return resolved
