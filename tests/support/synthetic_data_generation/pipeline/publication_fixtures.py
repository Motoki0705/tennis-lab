from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.synthetic_data_generation.pipeline import (
    CanonicalStageHandlers,
    SceneWorkspace,
    StageExecutionSummary,
    StageName,
)
from src.synthetic_data_generation.pipeline.contracts import StageExecutionContext
from src.synthetic_data_generation.pipeline.registry import canonical_registry
from src.utils.configuration import PathResolver, RuntimePathRoots


@dataclass(frozen=True)
class _Handler:
    def preflight(self, context: StageExecutionContext) -> None:
        pass

    def execute(self, context: StageExecutionContext) -> StageExecutionSummary:
        return StageExecutionSummary({})

    def validate(self, context: StageExecutionContext) -> None:
        pass


def _registry():
    handlers = [_Handler() for _ in StageName]
    return canonical_registry(CanonicalStageHandlers(*handlers))


def _workspace(tmp_path: Path) -> SceneWorkspace:
    roots = RuntimePathRoots(
        project_root=tmp_path.resolve(),
        data_root=(tmp_path / "data").resolve(),
        checkpoint_root=(tmp_path / "ckpt").resolve(),
        artifact_root=(tmp_path / "artifacts").resolve(),
        output_root=(tmp_path / "outputs").resolve(),
        cache_root=(tmp_path / "cache").resolve(),
        external_asset_root=(tmp_path / "external").resolve(),
    )
    return SceneWorkspace.resolve(PathResolver(roots), "scene-a")


def _write_output(root: Path, name: str, payload: str) -> None:
    path = root / name
    if name in {"samples", "diagnostics"}:
        path.mkdir(parents=True, exist_ok=True)
        (path / "payload.txt").write_text(payload, encoding="utf-8")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")


def _write_inventory(root: Path, payload: str) -> None:
    for name in ("dataset.json", "samples", "diagnostics"):
        _write_output(root, name, payload)
