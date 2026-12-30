"""The rotary positions of V-JEPA, made once and not again in every block.

The released attention makes the sines and cosines of the three axes six times in every
block, though they depend on the shape of the video alone. ``share_rotations`` keeps them.
Every value is rounded where the released code rounds it, so the features stay the same
bit for bit: those that are stored and those made from now on may be used together.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

Table = tuple[Tensor, Tensor]  # sines and cosines, [tokens, pairs that turn]


def angles(positions: Tensor, channels: int, dtype: torch.dtype) -> Tensor:
    """As the released code has them, with its rounding to ``dtype`` on the way."""
    omega = torch.arange(channels // 2, dtype=dtype, device=positions.device)
    omega /= channels / 2.0
    omega = 1.0 / 10000**omega
    return torch.einsum("..., f -> ... f", positions, omega)


class Rotations:
    """The table of the last shape. All whole windows of all videos have the same one."""

    def __init__(self) -> None:
        self._key: object = None
        self._table: Table | None = None

    def of(self, attention: Any, shape: tuple[int, int, int], like: Tensor) -> Table:
        kind = like.device.type
        rounding = torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind)
        key = shape, like.dtype, like.device, rounding
        if self._table is None or key != self._key:
            self._table, self._key = self._made(attention, shape, like), key
        return self._table

    def _made(self, attention: Any, shape: tuple[int, int, int], like: Tensor) -> Table:
        times, rows, columns = shape
        tokens = torch.arange(times * rows * columns, device=like.device)
        time, row, column = attention.separate_positions(tokens, rows, columns)
        last = attention.pretrained_grid_size - 1
        axes = (
            (time, attention.d_dim),
            (row * last / (rows - 1), attention.h_dim),
            (column * last / (columns - 1), attention.w_dim),
        )
        found = torch.cat([angles(p, n, like.dtype) for p, n in axes], dim=-1)
        return found.sin(), found.cos()


def rotate(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """The first channels turn in pairs. The last ones belong to no axis and stay."""
    turned = 2 * sin.shape[-1]
    a, b = x[..., 0:turned:2], x[..., 1:turned:2]
    pairs = torch.stack(((a * cos).sub_(b * sin), (b * cos).add_(a * sin)), dim=-1)
    return torch.cat((pairs.flatten(-2), x[..., turned:]), dim=-1)


class SharedAttention(nn.Module):
    """The released ``RoPEAttention`` for whole videos, with ``rotations`` for all blocks."""

    def __init__(self, released: Any, rotations: Rotations):
        super().__init__()
        expected = dict(
            n_registers=0,
            has_cls_first=False,
            interpolate_rope=True,
            is_causal=False,
            use_sdpa=True,
            proj_drop_prob=0.0,
        )
        found = {name: getattr(released, name) for name in expected}
        if found != expected:
            raise ValueError(f"Not the attention that this one stands in for: {found}")
        self.released, self.rotations = released, rotations

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        T: int | None = None,
        H_patches: int | None = None,
        W_patches: int | None = None,
        return_attn: bool = False,
    ) -> tuple[Tensor, None]:
        if mask is not None or return_attn:
            raise ValueError("Expected a whole video, and no wish for the attention")
        if T is None or H_patches is None or W_patches is None:
            raise ValueError("Expected the shape of the video in patches")
        own = self.released
        qkv = own.qkv(x).unflatten(-1, (3, own.num_heads, -1)).permute(2, 0, 3, 1, 4)
        table = self.rotations.of(own, (T, H_patches, W_patches), qkv)
        q, k = rotate(qkv[:2], *table)
        # The released code leaves the choice of the kernel to PyTorch in this way.
        with torch.backends.cuda.sdp_kernel():
            y = functional.scaled_dot_product_attention(q, k, qkv[2])
        return own.proj(y.transpose(1, 2).reshape(x.shape)), None


def share_rotations(model: Any) -> None:
    """Changes a frozen encoder in place, once its weights are loaded."""
    rotations = Rotations()
    for block in model.blocks:
        block.attn = SharedAttention(block.attn, rotations)
