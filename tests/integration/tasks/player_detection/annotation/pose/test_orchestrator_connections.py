from pathlib import Path

import pytest

from src.tasks.player_detection.annotation.pose import orchestrator, reporting
from src.tasks.player_detection.annotation.pose.storage import (
    clip_root,
    write_json,
)


def test_cancelled_pose_job_stays_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = tmp_path / "campaign"
    dataset = tmp_path / "dataset"
    config = {
        "queue_dir": str(tmp_path),
        "generation_attempts": 2,
        "dataset": str(dataset),
    }
    plan = {"clips": [{"selected": True, "action": "generate", "index": 0}]}
    root = clip_root(campaign, 0)
    write_json(root / "review.json", {"status": "approved", "files": {}})
    write_json(root / "pose-queue-attempt-00.json", {"job": "cancelled.job"})
    write_json(dataset / "manifest.json", {"clips": [{"pose_status": "pose_pending"}]})
    monkeypatch.setattr(orchestrator, "load_campaign", lambda _: (config, plan, None))
    monkeypatch.setattr(orchestrator, "queue_state", lambda *_: "cancelled")
    monkeypatch.setattr(reporting, "save_metrics", lambda *_: None)
    with pytest.raises(RuntimeError, match="cancelled"):
        orchestrator.pose_worker(campaign)
    assert not (root / "publication.json").exists()
