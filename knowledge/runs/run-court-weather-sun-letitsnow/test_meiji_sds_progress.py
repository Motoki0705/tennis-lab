"""Check continuation and checkpoint publication against optimizer events."""

import json
from io import StringIO
from pathlib import Path

import meiji_sds_progress as progress
import pytest


def update(step: int, *, advanced: bool = True) -> str:
    return (
        json.dumps(
            {
                "event": "sds_update",
                "step": step,
                "optimizer_step": advanced,
                "appearance_weights_changed": advanced,
            }
        )
        + "\n"
    )


def test_sds_publishes_after_periodic_save_and_at_segment_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = []

    def capture(checkpoint: Path, minimum: int, end: int, drive: str) -> None:
        assert checkpoint == tmp_path / "rain.pth"
        assert end == 527 and drive == "test-remote"
        published.append(minimum)

    monkeypatch.setattr(progress, "publish_progress", capture)
    log = "".join(update(step) for step in range(501, 528))
    progress.read_segment(StringIO(log), tmp_path / "rain.pth", 500, 527, "test-remote")
    assert published == [525, 527]
    assert (tmp_path / "sds-updates.jsonl").read_text() == log


@pytest.mark.parametrize("log", [update(502), update(501, advanced=False)])
def test_sds_rejects_noncontiguous_or_skipped_updates(tmp_path: Path, log: str) -> None:
    with pytest.raises(ValueError, match="optimizer did not advance"):
        progress.read_segment(
            StringIO(log), tmp_path / "fog.pth", 500, 527, "test-remote"
        )
