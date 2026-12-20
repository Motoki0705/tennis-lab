from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.tasks.slcs.data.annotation import load_slcs_annotation, slcs_annotation_dir
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.schema import SceneResult
from tests.support.tasks.slcs.dataset import (
    SLCSFixtureDatasetConfig,
    build_slcs_dataset_fixture,
)
from tests.support.tennis_scene.annotations import publish_dataset_annotations


def _review_scene(scene: SceneResult) -> SceneResult:
    """Far player first, near second, with explicit v2 gaps (invalid mask + zero)."""
    assert scene.player_valid is not None and scene.player_heading_valid is not None
    assert scene.player_observed is not None and scene.player_rejection_code is not None
    scene.player_position[0] = [2, 6, 0.8]
    scene.player_position[1] = [-1, -7, 0.9]
    scene.player_yaw[0] = np.pi / 2
    scene.player_yaw[1] = np.pi
    assert scene.human_kp_vis is not None
    scene.human_kp_vis[:] = 1
    scene.human_kp_vis[1, :, 1] = 0
    scene.player_position[1, 1] = 0
    scene.player_yaw[1, 1] = 0
    scene.player_valid[1, 1] = scene.player_heading_valid[1, 1] = False
    scene.player_rejection_code[1, 1] = 1
    assert scene.ball_vis is not None and scene.ball_3d is not None
    assert scene.ball_3d_valid is not None and scene.ball_rejection_code is not None
    scene.ball_vis[:] = True
    scene.ball_vis[:, 2] = False
    scene.ball_3d[:] = [1, 3, 2]
    scene.ball_3d[2] = 0
    scene.ball_3d_valid[:] = True
    scene.ball_3d_valid[2] = False
    scene.ball_rejection_code[:] = (~scene.ball_3d_valid).astype(np.uint8)
    return scene


@pytest.fixture(scope="module")
def source_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = Path(tmp_path_factory.mktemp("slcs-review-source"))
    index = build_slcs_dataset_fixture(
        root,
        SLCSFixtureDatasetConfig(
            videos=("match_001", "match_002"),
            num_frames=5,
            num_cameras=3,
        ),
    )
    scenes = {}
    for record in index.clips:
        manifest = ClipManifest.load(index.clip_dir(record))
        scenes[manifest.clip_id] = _review_scene(load_slcs_annotation(manifest))
        # DINO and split artifacts must not be prerequisites for a review.
        shutil.rmtree(manifest.clip_dir / "annotations" / "dino_v3")
    publish_dataset_annotations(index.root, scenes, overwrite=True)
    return root


@pytest.fixture
def dataset(source_dataset: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(source_dataset, tmp_path / "dataset"))


def clip_dir(root: Path) -> Path:
    return root / "match_001" / "clips" / "clip_000"


def published_scene(root: Path) -> Path:
    """The immutable export the clip's marker publishes."""
    annotation = slcs_annotation_dir(clip_dir(root))
    marker = json.loads((annotation / "annotation.json").read_text())
    return Path(annotation / marker["scene_result"])
