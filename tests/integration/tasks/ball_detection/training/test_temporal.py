import pytest
import torch

from src.tasks.ball_detection.training.heatmap_objective import heatmap_objective
from src.tasks.ball_detection.training.temporal.packs import (
    PackSampler,
    supervised_loss_sum,
)


def test_accumulated_loss_and_gradients_use_total_teacher_count_including_empty_child() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(7)
    source = torch.randn(4, 32, 6, 6)
    positive = torch.zeros(4, 32, dtype=torch.bool)
    valid = positive.clone()
    positive[0, 0] = True
    positive[1, :5] = True
    valid[0, 0] = True
    valid[1, :12] = True
    valid[3, :31] = True
    batch = dict(uv=torch.full((4, 32, 2), .5), position_valid=positive, heatmap_valid=valid)
    dense = source.clone().requires_grad_()
    expected, _ = heatmap_objective(dense, batch)
    expected.backward()
    accumulated = source.clone().requires_grad_()
    numerator, count = 0., 0
    for child in range(4):
        part = {key: value[child:child + 1] for key, value in batch.items()}
        loss_sum, teachers = supervised_loss_sum(accumulated[child:child + 1], part, sigma_ratio=.012, gamma=2.)
        loss_sum.backward()
        numerator += float(loss_sum.detach())
        count += teachers
    assert count == 44
    assert numerator / count == pytest.approx(float(expected.detach()), abs=1e-7)
    assert accumulated.grad is not None
    accumulated.grad.div_(count)
    torch.testing.assert_close(accumulated.grad, dense.grad, rtol=2e-6, atol=1e-8)
    assert accumulated.grad[2].count_nonzero() == 0


def test_sampler_resume_ignores_global_model_rng_and_prefetch() -> None:
    expected = list(PackSampler(11, seed=42, position=0, count=20))
    torch.manual_seed(100)
    torch.rand(1000)
    prefetched = iter(PackSampler(11, seed=42, position=0, count=20))
    assert [next(prefetched) for _ in range(9)] == expected[:9]
    # Only two draws were committed, even if a loader prefetched nine.
    assert list(PackSampler(11, seed=42, position=2, count=18)) == expected[2:]
