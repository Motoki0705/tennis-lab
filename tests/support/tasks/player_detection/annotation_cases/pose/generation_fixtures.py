from pathlib import Path

import pytest
import torch

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose.selection import initialize
from tests.support.tasks.player_detection.pose_campaign import store as store


def campaign_fixture(store: BallDataset, tmp_path: Path) -> Path:
    campaign = tmp_path / "campaign"
    asset = tmp_path / "weight"
    asset.write_bytes(b"fixture")
    initialize(
        campaign,
        {
            "image_root": str(tmp_path / "data/ball_detection/web"),
            "source": "web",
            "dataset": str(tmp_path / "poses"),
            "project_root": str(tmp_path),
            "presence_threshold": 0.4,
            "chunk_frames": 2,
            "cuda_memory_fraction": 0.5,
            "assets": {
                k: str(asset)
                for k in (
                    "dino",
                    "dino_repository",
                    "dino_extension",
                    "vitpose",
                    "clip_reid",
                    "aflink",
                )
            },
        },
    )
    return campaign


def queue_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    monkeypatch.setenv("TENNIS_GPU_RESOURCE", "all")
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
