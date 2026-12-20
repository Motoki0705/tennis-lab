from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from src.synthetic_data_generation.pipeline import (
    CanonicalStageHandlers,
    DatasetTarget,
    ScenePipelineRequest,
    ScenePipelineRunner,
    SceneWorkspace,
    StageExecutionSummary,
    StageName,
    canonical_registry,
)
from src.synthetic_data_generation.pipeline.contracts import StageExecutionContext
from src.synthetic_data_generation.pipeline.registry import StageRegistry
from src.utils.configuration import PathResolver, RuntimePathRoots


@dataclass
class _FakeHandler:
    payload: str
    execution_order: list[StageName] | None = None
    fail_preflight: bool = False
    fail_execute: bool = False
    invalid_summary: bool = False
    preflight_calls: int = 0
    execute_calls: int = 0

    def preflight(self, context: StageExecutionContext) -> None:
        self.preflight_calls += 1
        if self.fail_preflight:
            raise ValueError(f"preflight failed for {context.stage.name.value}")

    def execute(self, context: StageExecutionContext) -> StageExecutionSummary:
        self.execute_calls += 1
        if self.execution_order is not None:
            self.execution_order.append(context.stage.name)
        destination = context.staging_path
        for relative in context.stage.required_outputs:
            path = destination / relative
            if relative.name in {
                "export",
                "diagnostics",
                "samples",
                "backgrounds",
                "scenes",
            }:
                path.mkdir(parents=True, exist_ok=True)
                (path / "manifest.json").write_text(self.payload, encoding="utf-8")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(self.payload, encoding="utf-8")
        if context.stage.name is StageName.RECONSTRUCTION:
            export = destination / "export"
            for name in ("scene.json", "cameras.json", "points_scene.npy"):
                (export / name).write_text(self.payload, encoding="utf-8")
            for name in ("images", "model"):
                (export / name).mkdir(exist_ok=True)
        if self.fail_execute:
            (destination / "partial.tmp").write_text("partial", encoding="utf-8")
            raise RuntimeError(f"execute failed for {context.stage.name.value}")
        if self.invalid_summary:
            return cast(StageExecutionSummary, {"payload": self.payload})
        return StageExecutionSummary({"payload": self.payload})

    def validate(self, context: StageExecutionContext) -> None:
        for relative in context.stage.required_outputs:
            if not (context.staging_path / relative).exists():
                raise ValueError(f"missing {relative}")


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


def _request(
    tmp_path: Path,
    *,
    from_stage: StageName = StageName.INGEST,
    through_stage: StageName = StageName.REPORT,
    targets: frozenset[DatasetTarget] = frozenset({DatasetTarget.COURT}),
    source_video: Path | None = None,
) -> ScenePipelineRequest:
    source = source_video or tmp_path / "source.mp4"
    if source_video is None:
        source.write_bytes(b"video")
    return ScenePipelineRequest(
        scene_id="scene-a",
        source_video=source.resolve(),
        targets=targets,
        from_stage=from_stage,
        through_stage=through_stage,
        config_schema="scene_pipeline_v1",
    )


def _registry(
    *,
    payload: str,
    execution_order: list[StageName] | None = None,
) -> tuple[StageRegistry, dict[StageName, _FakeHandler]]:
    by_stage = {
        stage: _FakeHandler(payload, execution_order=execution_order)
        for stage in StageName
    }
    handlers = CanonicalStageHandlers(
        ingest=by_stage[StageName.INGEST],
        reconstruction=by_stage[StageName.RECONSTRUCTION],
        alignment=by_stage[StageName.ALIGNMENT],
        court_dataset=by_stage[StageName.COURT_DATASET],
        report=by_stage[StageName.REPORT],
    )
    return canonical_registry(handlers), by_stage


def _runner(
    tmp_path: Path,
    registry: StageRegistry,
    *,
    resolved_config_yaml: str = (
        "schema: scene_pipeline_v1\n"
        "request:\n"
        "  from_stage: ingest\n"
        "  through_stage: report\n"
    ),
) -> ScenePipelineRunner:
    return ScenePipelineRunner(
        workspace=_workspace(tmp_path),
        registry=registry,
        resolved_config_yaml=resolved_config_yaml,
    )


def _court_reuse_config_yaml(
    *,
    from_stage: StageName,
    targets: frozenset[DatasetTarget],
    court_schema_version: str,
    nht: dict[str, object],
    pipeline_seed: int = 695,
    source_video: Path | None = None,
) -> str:
    """Build the minimal resolved authority used by Court-only reuse tests."""
    request: dict[str, object] = {
        "from_stage": from_stage.value,
        "through_stage": StageName.REPORT.value,
        "targets": sorted(target.value for target in targets),
    }
    if source_video is not None:
        request["source_video"] = str(source_video.resolve())
    return yaml.safe_dump(
        {
            "request": request,
            "dataset": {
                "court": {
                    "schema_version": court_schema_version,
                    "view": (
                        "four-targets"
                        if court_schema_version == "v1"
                        else "court-center-only"
                    ),
                },
                "blcs": {"schema": "stable-blcs"},
                "plcs": {"schema": "stable-plcs"},
            },
            "nht": nht,
            "pipeline": {"seed": pipeline_seed},
        },
        sort_keys=False,
    )
