from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_NORMALIZATION_VERSION,
)
from src.tasks.player_detection.annotation.pose.storage import (
    clip_root,
    digest,
    read_json,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
    meiji_4cam_root as meiji_4cam_root,
)


def test_queue_resume_does_not_duplicate_an_owned_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.player_detection.annotation.pose import orchestrator

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    root = clip_root(campaign, 7)
    write_json(root / "queue-attempt-00.json", {"job": "owned.job"})
    config = {"queue_dir": str(tmp_path / "queue"), "generation_attempts": 2}
    plan = {
        "clips": [{"selected": True, "index": 7, "clip_id": "clip", "frame_count": 4}]
    }
    monkeypatch.setattr(orchestrator, "load_campaign", lambda _: (config, plan, None))
    monkeypatch.setattr(
        orchestrator,
        "enqueue_clip",
        lambda *_: pytest.fail("existing job must be resumed"),
    )

    def finished(queue: Path, name: str) -> str:
        assert name == "owned.job"
        artifact = root / "tracks.npz"
        write_npz(artifact, test=np.arange(2))
        write_json(
            root / "generation.json",
            {
                "clip_reid_normalization": CLIP_REID_NORMALIZATION_VERSION,
                "files": {"tracks.npz": digest(artifact)},
            },
        )
        return "done"

    monkeypatch.setattr(orchestrator, "queue_state", finished)
    orchestrator.generate_through_queue(campaign)
    assert read_json(campaign / "generation_status.json")["status"] == "complete"
    stale = {"files": {"tracks.npz": digest(root / "tracks.npz")}}
    write_json(root / "generation.json", stale)
    with pytest.raises(
        ValueError, match="start a new campaign with the pinned corrected bbox input"
    ):
        orchestrator.generate_through_queue(campaign)
    assert read_json(root / "generation.json") == stale
