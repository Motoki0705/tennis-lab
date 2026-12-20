import numpy as np
import pytest

from src.tasks.ball_detection.evaluation.holdout_inference import predict_clip
from src.tasks.ball_detection.evaluation.holdout_metrics import clip_references
from src.tasks.ball_detection.model_io.contracts import (
    BallCandidateConfig,
)
from tests.support.tasks.ball_detection.evaluation.holdout_inference_fixtures import (
    WindowPredictor,
    make_clip,
)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 11])
def test_tail_and_short_clip_cover_unique_source_frames(tmp_path, n):
    store, clip = make_clip(tmp_path, n)
    result = predict_clip(store, clip, WindowPredictor(), image_size=(24, 32), stride=3,
                                batch_size=2, candidates=BallCandidateConfig())
    assert len(result.uv) == n
    assert (result.window_start >= 0).all()
    assert result.time_index[-1] == 3
    if n >= 4:
        np.testing.assert_array_equal(result.window_start + result.time_index, np.arange(n))
    # Last padded slot wins a score tie, but is still only one original frame.
    np.testing.assert_allclose(result.uv[-1], np.asarray([126, 94]) * 0.3, rtol=1e-6)
    np.testing.assert_allclose(result.candidate_uv[-1, 0], result.uv[-1])
    ref = clip_references(store, clip)
    np.testing.assert_allclose(ref.uv, np.tile([20, 40], (n, 1)))
