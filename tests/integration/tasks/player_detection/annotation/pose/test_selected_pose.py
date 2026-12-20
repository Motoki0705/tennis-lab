import json
from pathlib import Path

import pytest

from src.tasks.player_detection.annotation.pose import orchestrator
from src.utils.training_queue import RETENTION_NS


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize(
    "prefix", ["123", "0-8207631999999999999_2026-10-19T00-00-00-000000000Z_2"]
)
def test_enqueue_recovers_after_admission_before_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool, prefix: str
) -> None:
    import hashlib

    campaign = tmp_path / "campaign"
    queue = tmp_path / "queue"
    token = hashlib.sha256(str(campaign.resolve()).encode()).hexdigest()[:16]
    name = f"{prefix}_i988-{token}-pose-00003-a0.job"
    if expired:
        completion = queue / "control/completions" / f"{name[:-4]}.json"
        completion.parent.mkdir(parents=True)
        completion.write_text(
            json.dumps(
                dict(
                    version=1,
                    job=name,
                    state="done",
                    finished_at_ns=1,
                    retention_started_at_ns=1,
                    time_source="recorded",
                    expired_at_ns=RETENTION_NS + 2,
                )
            )
        )
    else:
        (queue / "done").mkdir(parents=True)
        (queue / "done" / name).write_text("fixture")
    config = {
        "assets": {"dino_extension": "/extension.so"},
        "project_root": str(tmp_path),
        "python": "python",
        "queue_dir": str(queue),
    }
    monkeypatch.setattr(
        orchestrator.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("do not enqueue twice"),
    )
    assert orchestrator.enqueue_clip(config, campaign, 3, 0, "pose") == name
    assert orchestrator.queue_state(queue, name) == "done"
