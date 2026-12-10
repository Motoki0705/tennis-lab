"""
Generate incremental tennis-scene pseudo annotations for exported clips.

Usage:
    python -m src.tennis_scene.scripts.generate_dataset match_directory=tennis_multiview/matches/match_001

Notes:
    - The generation boundary and the nested pipeline are both strictly validated.
    - A failed clip records a failure marker and makes the process return non-zero.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from hydra import compose
from omegaconf import DictConfig, OmegaConf

from src.tennis_scene.configuration.dataset import validate_generate_dataset_boundary
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import PathRole
from src.utils.hydra import hydra_main, register_boundary_validator

LOGGER = logging.getLogger(__name__)
_BOUNDARY = "tennis_scene.generate_dataset"
register_boundary_validator(_BOUNDARY, validate_generate_dataset_boundary)

if TYPE_CHECKING:
    from src.tennis_scene.configuration.dataset import GenerateDatasetRuntimeConfig
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig


def _compose_pipeline_config(
    runtime: GenerateDatasetRuntimeConfig,
    *, config_name: str = "pipeline",
) -> tuple[DictConfig, PipelineRuntimeConfig]:
    """Compose the canonical pipeline config and validate explicit overrides."""
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig

    pipeline_cfg = compose(
        config_name=config_name,
        overrides=list(runtime.pipeline_overrides),
    )
    paths = {
        "project_root": str(runtime.roots.project_root),
        "data_root": str(runtime.roots.data_root),
        "checkpoint_root": str(runtime.roots.checkpoint_root),
        "artifact_root": str(runtime.roots.artifact_root),
        "output_root": str(runtime.roots.output_root),
        "cache_root": str(runtime.roots.cache_root),
        "external_asset_root": str(runtime.roots.external_asset_root),
    }
    merged_pipeline_cfg = OmegaConf.merge(pipeline_cfg, {"paths": paths})
    if not isinstance(merged_pipeline_cfg, DictConfig):
        raise TypeError("pipeline config must compose to a mapping")
    pipeline_cfg = merged_pipeline_cfg
    pipeline_runtime = PipelineRuntimeConfig.from_config(pipeline_cfg, bind_inputs=False)
    if pipeline_runtime.max_frames is not None:
        raise ValueError("Dataset annotations require complete clips; max_frames must be null")
    return pipeline_cfg, pipeline_runtime


@hydra_main(
    version_base="1.3",
    config_path="../configs",
    config_name="generate_dataset",
    validation_boundary=_BOUNDARY,
)
def main(cfg: DictConfig) -> int:
    """Run pseudo annotation generation for selected or pending clips."""
    from src.tennis_scene.configuration.dataset import parse_generate_dataset_config
    from src.tennis_scene.generate_dataset.pseudo_annotation import (
        generate_pseudo_annotations,
    )
    from src.tennis_scene.pipeline.orchestration.orchestrator import (
        TennisSceneOrchestrator,
    )
    from src.tennis_scene.schema import SceneResult

    runtime = parse_generate_dataset_config(cfg)
    pipeline_cfg, pipeline_runtime = _compose_pipeline_config(runtime)
    pipeline_yaml = OmegaConf.to_yaml(pipeline_cfg, resolve=True)
    orchestrator = TennisSceneOrchestrator.from_runtime_config(pipeline_runtime)
    match = MatchLayout(runtime.match_directory)
    orchestrator.require_match_shared_stores(match)

    def run_clip(video_paths: Sequence[Path], camera_ids: Sequence[str], clip_directory: Path) -> SceneResult:
        from src.tennis_scene.generate_dataset.manifest import ClipManifest

        result: SceneResult = orchestrator.run(
            video_paths=video_paths,
            video_role=PathRole.DATA,
            camera_ids=camera_ids,
            store_root=match.clip_scene_dir(clip_directory.name),
            clip_id=ClipManifest.load(clip_directory).clip_id,
            max_frames=pipeline_runtime.max_frames,
            match=match,
        )
        return result

    outcomes = generate_pseudo_annotations(
        runtime.match_directory,
        run_clip,
        pipeline_config_yaml=pipeline_yaml,
        clip_ids=runtime.clip_ids,
        overwrite=runtime.overwrite,
        continue_on_error=runtime.continue_on_error,
        publication_identity=orchestrator.publication_identity(),
        scene_export=orchestrator.completed_scene_export,
    )
    for outcome in outcomes:
        if outcome.status == "failed":
            LOGGER.error(f"{outcome.clip_id}: {outcome.error}")
        else:
            LOGGER.info(f"{outcome.clip_id}: {outcome.status}")
    failed = sum(outcome.status == "failed" for outcome in outcomes)
    # A task return value is discarded by Hydra's command-line wrapper.
    if failed:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
