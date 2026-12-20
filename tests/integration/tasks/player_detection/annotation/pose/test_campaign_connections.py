from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.player_detection.annotation.pose.generation import (
    _cached_chunk,
    _save_chunk,
)
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
    meiji_4cam_root as meiji_4cam_root,
)


def test_committed_chunk_corruption_is_not_silently_reused(tmp_path: Path) -> None:
    path = tmp_path / "features.npz"
    _save_chunk(path, value=np.arange(3))
    assert _cached_chunk(path)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Artifact changed"):
        _cached_chunk(path)


def test_queue_stops_after_three_clip_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.player_detection.annotation.pose import orchestrator

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    config = {"queue_dir": str(tmp_path / "queue"), "generation_attempts": 2}
    plan = {
        "clips": [
            {"selected": True, "index": i, "clip_id": str(i), "frame_count": 4}
            for i in range(4)
        ]
    }
    calls = []
    monkeypatch.setattr(orchestrator, "load_campaign", lambda _: (config, plan, None))

    def enqueue(_: dict, __: Path, index: int, attempt: int) -> str:
        calls.append((index, attempt))
        return f"owned-{index}-{attempt}.job"

    monkeypatch.setattr(orchestrator, "enqueue_clip", enqueue)
    monkeypatch.setattr(orchestrator, "queue_state", lambda *_: "failed")
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="Three consecutive"):
        orchestrator.generate_through_queue(campaign)
    assert calls == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
