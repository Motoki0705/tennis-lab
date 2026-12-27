"""Numeric controls for S1diag, independent of the model and the HF overlay."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tasks.mono_scene_fm.features.diagnostic_kernels import _packed_attention
from src.tasks.mono_scene_fm.features.diagnostics import perturb, profile


def test_profile_preserves_boundary_and_last_partial_bin() -> None:
    a = torch.tensor([1.0, 0.0]).expand(1, 110, 2)
    b = a.clone()
    b[0, 64] = torch.tensor([-1.0, 0.0])
    b[0, -1] = torch.tensor([0.0, 4.0])
    row = profile(a, b, 64, per_token=True)
    assert row["first_chunk"]["changed_tokens"] == 0
    assert row["changed_tokens"] == 2
    assert row["mean_cosine_64"] == pytest.approx([1, 43 / 46])
    assert row["max_abs_64"] == [0, 4]
    assert row["cosine_by_token"][63:65] == [1, -1]
    assert row["max_abs_by_token"][-1] == 4
    b[0, 80, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        profile(a, b, 64)


def test_ulp_is_one_bf16_neighbor_in_either_direction() -> None:
    x = torch.tensor([1.0, -1.0, 1.5, -1.5] * 12, dtype=torch.bfloat16)
    rng = torch.get_rng_state()
    y = perturb(x)
    assert torch.equal(torch.get_rng_state(), rng)
    assert y.dtype == x.dtype and torch.equal(y, perturb(x))
    assert (y > x).any() and (y < x).any()
    # Adjacent nonzero, same-sign BF16 values differ by one in bit representation.
    assert ((y.view(torch.int16) - x.view(torch.int16)).abs() == 1).all()


def test_packed_sdpa_preserves_sparse_mask_and_key_order() -> None:
    length, budget = 149, 8
    q, k, v = torch.randn(3, 1, 2, length, 16).unbind()
    mask = torch.ones(1, 1, length, length, dtype=torch.bool).tril()
    for i in range(budget, length):
        # Two complete groups with a gap and a tail of length 0..3.
        last_group = ((i + 1) // 4 - 1) * 4
        mask[0, 0, i, 4:last_group] = False
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.125)
    for backend in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION):
        with sdpa_kernel(backend):
            actual = _packed_attention(
                F.scaled_dot_product_attention, q, k, v, mask, budget, 0.125
            )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    mask[0, 0, 0, 1] = True
    with pytest.raises(ValueError, match="causal"):
        _packed_attention(F.scaled_dot_product_attention, q, k, v, mask, budget, 0.125)
