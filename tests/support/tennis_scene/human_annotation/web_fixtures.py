from pathlib import Path

import cv2
import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from src.tennis_scene.configuration.human_annotation import (
    parse_human_annotation_config,
)
from src.tennis_scene.human_annotation.project import ClipSource, HumanAnnotationProject
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.human_annotation.web.service import Editor
from src.utils.paths import PROJECT_ROOT


@pytest.fixture
def editor(two_camera_project, two_camera_infos, match_layout):
    save_annotation(match_layout, two_camera_project)
    return Editor(two_camera_project, two_camera_infos, match_layout)


def _match_payload(*, no_ad=False):
    return {
        "sides": {"A": "青", "B": "赤"},
        "rules": {
            "type": "tennis",
            "best_of": 3,
            "no_ad": no_ad,
            "final_set": "tie_break",
        },
        "first_server": "A",
    }


def _anchor_winner(*, before, winner):
    return {
        "status": "confirmed",
        "before": before,
        "before_source": "anchor",
        "server": None,
        "server_source": "auto",
        "winner": winner,
        "note": "",
    }


@pytest.fixture
def small_match(tmp_path):
    """Runtime and saved project of two silent 3 s recordings, cam1 0.2 s ahead.

    Frame ``i`` of either recording is a plain picture of brightness ``7 * i``.
    """
    raw = tmp_path / "data/tennis_multiview/matches/match_001/raw"
    raw.mkdir(parents=True)
    videos = [raw / f"cam{camera}.mp4" for camera in range(2)]
    for video in videos:
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter.fourcc(*"mp4v"), 10, (64, 48)
        )
        for index in range(30):
            writer.write(np.full((48, 64, 3), index * 7, dtype=np.uint8))
        writer.release()
    cfg = OmegaConf.load(
        Path(PROJECT_ROOT) / "src/tennis_scene/configs/human_annotation.yaml"
    )
    assert isinstance(cfg, DictConfig)
    del cfg["defaults"]
    del cfg["hydra"]
    cfg.paths = {
        "project_root": str(tmp_path),
        "data_root": "data",
        "checkpoint_root": "ckpt",
        "artifact_root": "outputs",
        "output_root": "outputs",
        "cache_root": ".cache",
        "external_asset_root": "third_party",
    }
    cfg.export.fps = 10.0
    cfg.export.width = 64
    cfg.export.height = 48
    cfg.match_id = "match_001"
    runtime = parse_human_annotation_config(cfg)
    project = HumanAnnotationProject(
        match_id="match_001",
        sources=[ClipSource(videos[0], "cam0"), ClipSource(videos[1], "cam1", 0.2)],
    )
    save_annotation(runtime.export.layout, project)
    return runtime, project
