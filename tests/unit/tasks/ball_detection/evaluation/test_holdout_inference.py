"""Whole-frame coverage and selected-window provenance through real JPEG storage."""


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
from tests.support.tasks.ball_detection.training_data import (
    inputs,
    point,
    web,
    web_frame,
)


def test_overlap_max_score_keeps_all_candidate_evidence_from_same_window(tmp_path):
    store, clip = make_clip(tmp_path, 11)
    common = dict(image_size=(24, 32), stride=3, batch_size=3, candidates=BallCandidateConfig())
    tied = predict_clip(store, clip, WindowPredictor(), **common)
    ranked = predict_clip(store, clip, WindowPredictor(ties=False), **common)
    assert tied.window_start[3] == 3
    assert ranked.window_start[3] == 0
    assert ranked.time_index[3] == 3
    np.testing.assert_allclose(ranked.candidate_uv[:, 0], ranked.uv)
    np.testing.assert_allclose(ranked.candidate_score[:, 0], ranked.score)


def test_holes_and_multiple_ground_truth_instances_are_rejected(tmp_path):
    store, clip = make_clip(tmp_path, 8)
    with pytest.raises(ValueError, match="Stride"):
        predict_clip(store, clip, WindowPredictor(), image_size=(24, 32), stride=5,
                           batch_size=2, candidates=BallCandidateConfig())
    web(tmp_path, [("test","pair",[web_frame(0,point(),point(track="b2"))])])
    with pytest.raises(ValueError, match="multiple references"):
        clip_references(inputs(tmp_path, "web"), "chat_annotation/test__pair")
