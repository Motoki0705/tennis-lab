from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.evaluation.ball3d.coverage import FrameInterval
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    reconstruct_ball,
)
from src.tennis_scene.pipeline.components.ball.selection.multiview import (
    MultiviewCandidates,
    MultiviewSelectionConfig,
    select_multiview_candidates,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.geometry.triangulation import PinholeCamera
from tests.support.knowledge_runs import _load_run_module

K = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
CAMERAS = (
    PinholeCamera("a", K, np.eye(3), np.array([1.0, 0.0, 0.0])),
    PinholeCamera("b", K, np.eye(3), np.array([-1.0, 0.0, 0.0])),
)


def test_reconstruction_gets_only_the_selected_peaks_and_preserves_gaps() -> None:
    xy = np.tile(np.array([[[[190, 74]]], [[[150, 74]]]], np.float32), (1, 6, 1, 1))
    valid = np.ones(xy.shape[:-1], bool)
    valid[1, 2, 0] = False
    candidates = MultiviewCandidates(
        ("a", "b"), (320, 180), xy, np.full(xy.shape[:-1], 0.3, np.float32), valid
    )
    chosen = select_multiview_candidates(
        candidates, CAMERAS, np.arange(6) / 60.0, MultiviewSelectionConfig(0.2, 2)
    )
    observations = candidates.observations(chosen)
    result = reconstruct_ball(observations, CAMERAS, fps=60.0, reprojection_px=20.0 / 6)

    np.testing.assert_array_equal(result.trajectory.valid, [1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(observations.visibility[0, :, 2, 0], [False, False])
    np.testing.assert_allclose(
        result.trajectory.positions[[0, 1, 3, 4, 5]],
        np.tile([0.5, -1.0, 5.0], (5, 1)),
        atol=1e-6,
    )
    np.testing.assert_array_equal(result.trajectory.positions[2], [0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("middle_in_scope", "end_slot"),
    [
        pytest.param(True, 0, id="inside-gap"),
        pytest.param(False, -1, id="between-ranges"),
    ],
)
def test_recorded_replay_links_only_within_a_scheduled_range(
    monkeypatch: pytest.MonkeyPatch,
    middle_in_scope: bool,
    end_slot: int,
) -> None:
    _load_run_module("replay_inputs", "run-i2992-auto-ball-coverage", monkeypatch)
    _load_run_module("candidate_tracks", "run-i2992-auto-ball-coverage", monkeypatch)
    diagnosis = _load_run_module(
        "diagnose", "run-i3021-ball3d-stage-diagnosis", monkeypatch
    )
    replay = _load_run_module(
        "replay_candidates", "run-i3029-ball-acceptance-multiview", monkeypatch
    )
    source = ClipSource(
        "synthetic/chunk",
        tuple(
            SourceVideo(
                camera_id=camera.camera_id,
                path=Path(f"{camera.camera_id}.mp4"),
                sha256="0" * 64,
                num_frames=3,
                fps=50.0,
                width=320,
                height=180,
            )
            for camera in CAMERAS
        ),
    )
    chunk = diagnosis.Chunk(source, FrameInterval(0.0, 0.06, 50.0, 3), Path("."), {})
    xy = np.tile(np.array([[[[190, 74]]], [[[150, 74]]]], np.float32), (1, 3, 1, 1))
    valid = np.tile(np.array([True, False, True])[None, :, None], (2, 1, 1))
    candidates = MultiviewCandidates(
        source.camera_ids, source.size, xy, np.full(valid.shape, 0.5, np.float32), valid
    )
    monkeypatch.setattr(replay, "replay_controls", lambda *_: (candidates, (), {}))
    name = "pair-020-temporal"

    result = replay.predict_chunk(
        chunk,
        np.array([True, middle_in_scope, True]),
        np.array([], np.intp),
        CAMERAS,
        (name,),
    )

    np.testing.assert_array_equal(
        result.selections[name], [[end_slot, -1, end_slot], [end_slot, -1, end_slot]]
    )
