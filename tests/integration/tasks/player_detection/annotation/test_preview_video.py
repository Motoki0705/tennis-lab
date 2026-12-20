from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from src.tasks.base.annotation.media import probe_video
from src.tasks.base.annotation.plan import file_digest
from src.tasks.player_detection.annotation.preview_video import (
    VideoPreview,
    export_prediction_video,
)
from tests.support.tasks.annotation_predictions import example
from tests.support.tasks.player_detection.annotation import ProposalFixture
from tests.support.tasks.player_detection.annotation_cases.preview_video_fixtures import (
    forbidden,
)


@pytest.mark.parametrize("jpeg", [False, True])
def test_video_preserves_all_native_frames_pts_boxes_and_readonly_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jpeg: bool
) -> None:
    env = example(tmp_path, 5, task="player", jpeg=jpeg)
    prediction = env.service.run(env.reference, ProposalFixture())
    before = {
        p: (p.stat().st_mtime_ns, file_digest(p))
        for p in env.layout.root.rglob("*")
        if p.is_file()
    }
    monkeypatch.setattr(
        "src.tasks.player_detection.annotation.inference.DinoPredictor", forbidden
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.predictions.Predictions.__init__", forbidden
    )
    output = tmp_path / "video"
    result = export_prediction_video(
        env.layout, prediction, output, reason="inspect missed players"
    )
    assert result == VideoPreview.model_validate_json(
        (output / "provenance.json").read_bytes()
    )
    assert result.context.context.model == env.plan.tasks[0].model
    assert (
        result.reason == "inspect missed players"
        and result.frames == env.manifest.frames
    )
    assert result.target_range == env.manifest.target_range
    timeline = probe_video(output / "preview.mp4")
    assert [p * timeline.time_base for p in timeline.pts] == [
        f.clip_pts * Fraction(env.manifest.time_base) for f in env.manifest.frames
    ]
    assert [d * timeline.time_base for d in timeline.durations] == [
        f.duration_pts * Fraction(env.manifest.time_base) for f in env.manifest.frames
    ]
    with av.open(str(output / "preview.mp4")) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    yellow = [
        np.any((f[:, :, 0] > 150) & (f[:, :, 1] > 130) & (f[:, :, 2] < 80))
        for f in frames
    ]
    assert yellow == [True, True, False, True, True]
    assert before == {
        p: (p.stat().st_mtime_ns, file_digest(p))
        for p in env.layout.root.rglob("*")
        if p.is_file()
    }
    with pytest.raises(FileExistsError):
        export_prediction_video(env.layout, prediction, output, reason="retry")
