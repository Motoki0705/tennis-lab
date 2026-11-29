import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    CandidateOrigin,
)
from tests.support.tennis_scene.ball_selection import synthetic_evidence


def test_argmax_before_threshold_agrees_across_k_and_audits_native_peak_origin() -> None:
    maps: NDArray[np.float32] = np.zeros((6, 11, 17), np.float32)
    yy, xx = np.mgrid[:11, :17]
    maps[0] = np.maximum(np.exp(-((xx - 4.25)**2 + (yy - 6.4)**2)), np.where((xx == 13) & (yy == 3), .70, 0))
    maps[1, 2, 2:5] = .9  # Argmax picks the first cell of this plateau; NMS keeps the last.
    maps[2, 0, 0] = .31
    maps[3, 0, 0] = .85
    maps[4] = .7  # Uniform nonzero heatmaps have an argmax without a contrastive peak.
    evidence = synthetic_evidence(maps, (193, 101))
    single, multi = (BallCandidateDecoder(.5, True).decode(evidence, k) for k in (1, 8))
    for field in ("uv_px", "scores", "origin", "eligible"):
        np.testing.assert_array_equal(getattr(single, field), getattr(multi, field)[:, :1])
    np.testing.assert_allclose(multi.uv_px[0, :2], [[51., 64.], [156., 30.]], atol=1e-5)
    assert multi.nms_top1_matches_argmax.tolist() == [True, False, True, True, False, False]
    assert multi.nms_top1_available.tolist() == [True, True, True, True, False, False]
    np.testing.assert_allclose(multi.uv_px[1, :2], [[30., 20.], [42., 20.]], atol=1e-5)
    assert multi.origin[1, :2].tolist() == [CandidateOrigin.ARGMAX, CandidateOrigin.LOCAL_PEAK]
    assert multi.local_peak_slot[0, :2].tolist() == [-1, 1]
    assert multi.local_peak_slot[1, :2].tolist() == [-1, 0]
    assert multi.valid.sum(axis=1).tolist() == [2, 2, 1, 1, 1, 0]
    assert multi.eligible.sum(axis=1).tolist() == [2, 2, 0, 1, 1, 0]
    assert (multi.uv_px[3, 0] == 0).all()  # A real corner detection survives.
    assert not BallCandidateDecoder(0., True).decode(evidence, 8).eligible[5].any()
