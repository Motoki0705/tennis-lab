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


@pytest.mark.parametrize("backoff", [64.0, 128.0])
def test_rain_amp_records_the_replayed_skip_and_saves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backoff: float
) -> None:
    published = []
    monkeypatch.setattr(
        progress,
        "publish_progress",
        lambda _path, step, _end, _drive: published.append(step),
    )
    replay = json.loads(update(3, advanced=False))
    replay.update(
        view="frame_000161",
        clip_start=125,
        scaler_before=128.0,
        scaler_after=backoff,
        rgb_gradient_finite=False,
    )
    attempt = json.loads(update(4))
    attempt.update(scaler_before=64.0, scaler_after=64.0, rgb_gradient_finite=True)
    stream = StringIO("".join(json.dumps(event) + "\n" for event in (replay, attempt)))
    arguments = (stream, tmp_path / "rain.pth", 2, 4, "test-remote")
    if backoff == 128.0:
        with pytest.raises(ValueError, match="GradScaler transition"):
            progress.read_segment(*arguments, amp_backoff=True)
        assert published == []
        return
    progress.read_segment(*arguments, amp_backoff=True)
    assert published == [3, 4]
    report = json.loads((tmp_path / "sds-amp.json").read_text())
    assert report["n_skipped"] == report["optimizer_steps"] == 1
    assert report["skipped"] == [
        {
            "step": 3,
            "scale_before": 128.0,
            "scale_after": 64.0,
            "rgb_gradient_finite": False,
        }
    ]
