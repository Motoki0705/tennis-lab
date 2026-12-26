import numpy as np
import pytest
import torch

from src.tasks.ball_detection.vjepa.mixing import Pairs
from src.tasks.ball_detection.vjepa.targets import pair_targets, summary
from src.tasks.ball_detection.vjepa.training import TrainingConfig, observed_loss
from tests.support.tasks.ball_detection.vjepa import case

HEATMAP = (28, 48)
UNKNOWN = (np.nan, np.nan)


@pytest.fixture
def view():
    # Two frames of 5 are unknown and one observed point lies above the image.
    return case("clip_000", "cam0", np.array([(19.5, 18.785714), UNKNOWN, UNKNOWN, (900.0, -4.6), (1899.5, 60.0)]))


def test_only_observed_points_inside_the_image_teach_their_own_frame(view):
    targets = pair_targets(view, HEATMAP)
    assert targets.valid.tolist() == [[True, False], [False, False], [True, False]]
    assert targets.usable.tolist() == [0, 2]
    np.testing.assert_allclose(targets.uv[0, 0], [0, 0], atol=1e-6)
    np.testing.assert_allclose(targets.uv[2, 0, 0], 1, atol=1e-6)
    assert torch.isnan(targets.uv[~targets.valid]).all()
    assert summary([targets, targets]) == dict(
        views=2, pairs=6, usable_pairs=4, observed_points=6, points_outside_image=2, teacher_points=4
    )


def test_unknown_frames_get_no_gradient_and_are_not_taught_as_absent(view):
    targets = pair_targets(view, HEATMAP)
    config = TrainingConfig(seed=0)
    logits = torch.zeros(3, 2, *HEATMAP, requires_grad=True)
    pairs = Pairs(torch.empty(0), targets.uv, targets.valid)
    loss = observed_loss(logits, pairs, config)
    loss.backward()
    assert not logits.grad[~targets.valid].any()
    assert logits.grad[targets.valid].abs().sum(dim=(-2, -1)).gt(0).all()
    changed = torch.where(targets.valid[..., None, None], logits.detach(), 5.0)
    assert observed_loss(changed, pairs, config) == loss
