"""The attention of the released code of V-JEPA, for a whole video and in a small size.

The code itself is in a checkout of its own, see ``features/encoders.py``, which the tests
do not have.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional

HEADS, WIDTH = 2, 32  # 4 channels turn for each axis, and 4 are left


def turned(x: Tensor, positions: Tensor) -> Tensor:
    size = x.shape[-1]
    omega = torch.arange(size // 2, dtype=x.dtype, device=x.device)
    omega /= size / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", positions, omega)
    sin, cos = (v.repeat_interleave(2, dim=-1) for v in (freq.sin(), freq.cos()))
    a, b = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return (x * cos) + (torch.stack((-b, a), dim=-1).flatten(-2) * sin)


class ReleasedAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_heads = HEADS
        self.d_dim = self.h_dim = self.w_dim = 4
        self.pretrained_grid_size = 16
        self.n_registers, self.has_cls_first = 0, False
        self.interpolate_rope, self.is_causal, self.use_sdpa = True, False, True
        self.proj_drop_prob = 0.0
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.asked = 0

    def separate_positions(
        self, ids: Tensor, rows: int, columns: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.asked += 1
        in_grid = ids % (rows * columns)
        time = ids // (rows * columns)
        return 1.0 * time, 1.0 * (in_grid // columns), 1.0 * (in_grid % columns)

    def forward(
        self,
        x: Tensor,
        mask: None = None,
        T: int = 0,
        H_patches: int = 0,
        W_patches: int = 0,
        return_attn: bool = False,
    ) -> tuple[Tensor, None]:
        qkv = self.qkv(x).unflatten(-1, (3, HEADS, -1)).permute(2, 0, 3, 1, 4)
        ids = torch.arange(T * H_patches * W_patches, device=x.device)
        time, row, column = self.separate_positions(ids, H_patches, W_patches)
        row = row * (self.pretrained_grid_size - 1) / (H_patches - 1)
        column = column * (self.pretrained_grid_size - 1) / (W_patches - 1)
        q, k = (
            torch.cat(
                [
                    turned(v[..., 0:4], time),
                    turned(v[..., 4:8], row),
                    turned(v[..., 8:12], column),
                    v[..., 12:],
                ],
                dim=-1,
            )
            for v in qkv[:2]
        )
        y = functional.scaled_dot_product_attention(q, k, qkv[2])
        return self.proj(y.transpose(1, 2).reshape(x.shape)), None


def blocks(count: int) -> nn.ModuleList:
    """As far as an encoder has them: each has the attention under the released name."""
    made = nn.ModuleList(nn.Module() for _ in range(count))
    for block in made:
        block.attn = ReleasedAttention()
    return made
