from dataclasses import replace

import pytest
import torch

from src.tasks.ball_detection.models.mdd import (
    MDDDPTDetector,
)
from src.tasks.ball_detection.models.mdd.blocks import (
    GlobalResponseNorm,
)
from src.tasks.ball_detection.models.mdd.cnn_encoder import DeepMDDEncoder
from tests.unit.tasks.ball_detection.models.mdd.test_cnn import small_config


def test_grn_blank_bf16_input_has_finite_gradients_without_promoting_activations() -> None:
    layer = GlobalResponseNorm(8)
    value = torch.zeros(2, 4, 5, 8, dtype=torch.bfloat16, requires_grad=True)
    output = layer(value)
    assert output.dtype == torch.bfloat16
    output.float().sum().backward()
    assert torch.isfinite(value.grad).all()
    assert torch.isfinite(layer.gamma.grad).all()


@pytest.mark.parametrize("variant", ["convnext_v2", "fasternet"])
def test_efficient_encoders_preserve_pyramid_gradients_and_time_receptive_field(variant: str) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(7)
    cfg = replace(small_config(), encoder_variant=variant, temporal_mixing="factorized")
    encoder = DeepMDDEncoder(cfg)
    x = torch.randn(1, 2, 12, 32, 48)
    changed = x.clone()
    changed[:, :, 6] += 3 * torch.randn_like(x[:, :, 6])
    a, b = encoder(x), encoder(changed)
    for i, radius in enumerate((0, 0, 1, 2)):
        indices = [t for t in range(12) if abs(t - 6) > radius]
        torch.testing.assert_close(a[i][:, indices], b[i][:, indices], atol=0, rtol=0)
        assert not torch.allclose(a[i][:, 6], b[i][:, 6])
    sum(f.square().mean() for f in a).backward()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)
    for block in encoder.temporal:
        assert block.conv.weight.grad.abs().sum() > 0
    model = MDDDPTDetector(cfg)
    logits = model(torch.zeros(1, 32, 3, 32, 48, dtype=torch.uint8))
    assert logits.shape == (1, 32, 8, 12)
    logits.square().mean().backward()
    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
