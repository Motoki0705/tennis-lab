"""Unit tests for ball detection Lightning test-prediction payloads."""

from __future__ import annotations

import pytest
import torch

from src.tasks.ball_detection.model_io.contracts import (
    BallModelCall,
    BallTrainingCall,
)
from src.tasks.ball_detection.training.convnext_heatmap.module import (
    BallDetectionLightningModule,
)

pytestmark = pytest.mark.unit


def test_metric_logging_contract_covers_all_ball_metrics() -> (
    None
):
    contract = BallDetectionLightningModule.metric_logging_contract

    for stage in ("train", "val", "test"):
        assert contract.for_stage(stage).headline_keys == (
            "precision",
            "recall",
            "f1",
            "mean_distance_px",
        )


def test_gt_trajectory_marks_frames_without_a_visible_ball_as_padding() -> None:
    module = object.__new__(BallDetectionLightningModule)
    coords = torch.tensor(
        [
            [
                [[1.0, 2.0], [5.0, 10.0]],
                [[3.0, 4.0], [7.0, 12.0]],
                [[9.0, 16.0], [2.0, 6.0]],
            ]
        ]
    )
    visibility = torch.tensor([[[0.0, 1.0], [0.0, 0.0], [1.0, 1.0]]])
    images = torch.zeros(1, 3, 3, 2, 2)
    call = BallTrainingCall(
        model_call=BallModelCall(
            images=images,
            model_input=images,
            model_args=(images,),
            batch_size=1,
            frame_count=3,
        ),
        target_heatmaps=torch.zeros(1, 3, 2, 2),
        coords=coords,
        visibility=visibility,
        supervised=torch.ones(1, 3, dtype=torch.bool),
        original_size=torch.tensor([[11.0, 21.0]]),
    )

    trajectory, padding_mask = module._extract_gt_trajectory(call)

    expected_trajectory = torch.tensor([[[0.5, 0.5], [0.3, 0.2], [0.9, 0.8]]])
    torch.testing.assert_close(trajectory, expected_trajectory)
    assert torch.equal(padding_mask, torch.tensor([[False, True, False]]))


def test_masked_focal_loss_ignores_unknown_frames_and_handles_empty_prefix() -> None:
    from src.tasks.ball_detection.training.convnext_heatmap.module import (
        supervised_frame_mean,
    )
    from src.tasks.base.training.losses import FocalBCEWithLogitsLoss

    focal = FocalBCEWithLogitsLoss(gamma=2.0)
    logits = torch.randn(1, 3, 4, 5, requires_grad=True)
    targets = torch.rand_like(logits)
    mask = torch.tensor([[True, False, True]])
    loss = supervised_frame_mean(focal.elementwise(logits, targets), mask)
    torch.testing.assert_close(loss, focal(logits[:, [0, 2]], targets[:, [0, 2]]))
    grad = torch.autograd.grad(loss, logits)[0]
    assert grad[:, 1].count_nonzero() == 0
    assert grad[:, [0, 2]].count_nonzero() > 0
    empty = supervised_frame_mean(focal.elementwise(logits, targets), torch.zeros_like(mask))
    assert empty.item() == 0.0 and torch.isfinite(empty)
    assert torch.autograd.grad(empty, logits)[0].count_nonzero() == 0
