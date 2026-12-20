from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.utils.configuration import PathRole
from tests.support.tennis_scene.pipeline.auto_pipeline import setup_pipeline


def test_no_ball_observations_stop_at_the_side_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No detector observations means zero supporting frames for court side.
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch, empty=True)
    with pytest.raises(ReconstructionUnavailable, match="insufficient_frames") as stopped:
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert stopped.value.reason == "court_side_insufficient_frames" and stopped.value.diagnostics["frames"] == 0
    assert pipeline.last_runner is not None and pipeline.last_runner.statuses["court_side"] == "failed"
    assert pipeline.last_receipt is not None and pipeline.last_receipt["error_reason"] == "court_side_insufficient_frames"
    assert pipeline.last_receipt["error_diagnostics"]["pair_frames"] == {"cam0-cam1": 0, "cam0-cam2": 0, "cam1-cam2": 0}
