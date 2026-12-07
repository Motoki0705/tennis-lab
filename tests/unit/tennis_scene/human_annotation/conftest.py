"""Shared fixtures for human annotation unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipSource,
    HumanAnnotationProject,
)
from src.tennis_scene.human_annotation.state import HumanAnnotationState
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.video import VideoInfo


@pytest.fixture
def path_resolver(tmp_path: Path) -> PathResolver:
    roots = RuntimePathRoots(
        project_root=tmp_path / "project",
        data_root=tmp_path / "data",
        checkpoint_root=tmp_path / "checkpoint",
        artifact_root=tmp_path / "artifact",
        output_root=tmp_path / "output",
        cache_root=tmp_path / "cache",
        external_asset_root=tmp_path / "external",
    )
    for path in roots.as_mapping().values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return PathResolver(roots)


@pytest.fixture
def match_layout(path_resolver: PathResolver) -> MatchLayout:
    layout = MatchLayout.under(path_resolver.roots.data_root, "match_001")
    layout.raw_dir.mkdir(parents=True)
    return layout


@pytest.fixture
def two_camera_project(match_layout: MatchLayout) -> HumanAnnotationProject:
    """cam0 covers global [0, 10]s, cam1 covers global [1, 9]s (offset -1)."""
    return HumanAnnotationProject(
        match_id=match_layout.match_id,
        sources=[
            ClipSource(
                path=match_layout.raw_video("cam0"),
                camera_id="cam0",
                offset_sec=0.0,
            ),
            ClipSource(
                path=match_layout.raw_video("cam1"),
                camera_id="cam1",
                offset_sec=-1.0,
            ),
        ],
        clips=[Clip(name="clip_000", start_sec=2.0, end_sec=4.0)],
    )


@pytest.fixture
def two_camera_infos() -> list[VideoInfo]:
    return [
        VideoInfo(fps=30.0, width=64, height=36, frame_count=300),
        VideoInfo(fps=30.0, width=64, height=36, frame_count=240),
    ]


@pytest.fixture
def studio_state(
    two_camera_project: HumanAnnotationProject, two_camera_infos: list[VideoInfo]
) -> HumanAnnotationState:
    return HumanAnnotationState(two_camera_project, two_camera_infos)
