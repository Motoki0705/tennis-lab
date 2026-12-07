"""Open the saved annotation with the original camera sources."""

from __future__ import annotations

from src.tennis_scene.configuration.human_annotation import HumanAnnotationRuntimeConfig
from src.tennis_scene.human_annotation.project import HumanAnnotationProject
from src.tennis_scene.human_annotation.storage import load_annotation


def require_matching_sources(
    runtime: HumanAnnotationRuntimeConfig, project: HumanAnnotationProject
) -> None:
    saved = tuple((source.path, source.camera_id) for source in project.sources)
    discovered = tuple(zip(runtime.video_paths, runtime.camera_ids, strict=True))
    if saved != discovered:
        raise ValueError("保存済みのカメラ一覧がraw動画と一致しません。")


def load_review_project(runtime: HumanAnnotationRuntimeConfig) -> HumanAnnotationProject:
    """Require a saved match and exact raw source identity."""
    project, _ = load_annotation(runtime.export.layout)
    require_matching_sources(runtime, project)
    return project
