import dataclasses

import pytest
import torch

from src.tasks.ball_detection.vjepa.decoder import DecoderConfig, VJEPABallDecoder
from src.tasks.ball_detection.vjepa.training import TrainingConfig


def test_the_e002_decoder_has_two_maps_and_only_the_deepest_skip_is_untrained():
    model = VJEPABallDecoder(DecoderConfig((28, 48), 1664, TrainingConfig(seed=0).decoder_channels))
    logits = model(torch.randn(1, 1664, 28, 48))
    assert logits.shape == (1, 2, 112, 192)
    logits.sum().backward()
    untrained = {name for name, p in model.named_parameters() if p.grad is None}
    assert {name.rpartition(".conv")[0] for name in untrained} == {"decoder.fusion_blocks.3.skip_block"}
    assert sum(p.numel() for p in model.parameters()) == 3_291_586
    assert sum(p.numel() for p in model.parameters() if p.grad is None) == model.untrained_parameters == 295_168
    with pytest.raises(ValueError, match="Expected"):
        model(torch.randn(1, 1664, 48, 28))


def test_the_learning_rate_warms_up_and_ends_at_one_percent():
    config = TrainingConfig(seed=42)
    assert config.lr(0) == pytest.approx(3e-4 / 160)
    assert config.lr(159) == config.lr(160) == pytest.approx(3e-4)
    assert config.lr(3199) == pytest.approx(3e-6)
    middle = (160 + 3199) / 2
    assert config.lr(int(middle)) == pytest.approx((3e-4 + 3e-6) / 2, rel=2e-3)


@pytest.mark.parametrize("change", [
    dict(updates=0), dict(learning_rate=0.0), dict(learning_rate=float("nan")), dict(minimum_lr_ratio=1.5),
    dict(warmup_updates=3200), dict(buffer_pairs=32), dict(seed=-1), dict(memory_reserve_gib=-1.0),
])
def test_unusable_recipes_are_refused(change):
    with pytest.raises(ValueError):
        dataclasses.replace(TrainingConfig(seed=42), **change)
