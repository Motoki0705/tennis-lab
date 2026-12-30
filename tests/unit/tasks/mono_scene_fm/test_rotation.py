"""The features of V-JEPA may not change by a single bit with ``share_rotations``.

``Released`` is the attention of the released code, for a whole video. The test on the
real encoder is ``tests/benchmarks/mono_scene_fm_rotation.py``.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional

from src.tasks.mono_scene_fm.features.rotation import Rotations, share_rotations

HEADS, WIDTH = 2, 32  # 4 channels turn for each axis, and 4 are left
WHOLE, SINGLE = (4, 3, 5), (1, 3, 5)


def turned(x: Tensor, positions: Tensor) -> Tensor:
    size = x.shape[-1]
    omega = torch.arange(size // 2, dtype=x.dtype)
    omega /= size / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", positions, omega)
    sin, cos = (v.repeat_interleave(2, dim=-1) for v in (freq.sin(), freq.cos()))
    a, b = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return (x * cos) + (torch.stack((-b, a), dim=-1).flatten(-2) * sin)


class Released(nn.Module):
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
        ids = torch.arange(T * H_patches * W_patches)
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


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Module() for _ in range(3))
        for block in self.blocks:
            block.attn = Released()

    def forward(self, x: Tensor, shape: tuple[int, int, int]) -> Tensor:
        for block in self.blocks:
            y, _ = block.attn(
                x, mask=None, T=shape[0], H_patches=shape[1], W_patches=shape[2]
            )
            x = x + y
        return x


def pair() -> tuple[Encoder, Encoder]:
    torch.manual_seed(0)
    released, shared = Encoder(), Encoder()
    shared.load_state_dict(released.state_dict())
    share_rotations(shared)
    return released, shared


def video(shape: tuple[int, int, int]) -> Tensor:
    return torch.randn(2, shape[0] * shape[1] * shape[2], WIDTH)


@pytest.mark.parametrize("half", [True, False])
def test_same_bits_whatever_was_read_before(half: bool) -> None:
    released, shared = pair()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=half):
        # As in a clip of an odd length, and then the next clip.
        for shape in (WHOLE, WHOLE, SINGLE, WHOLE, (2, 5, 3)):
            x = video(shape)
            found, expected = shared(x, shape), released(x, shape)
            assert expected.std() > 0 and torch.equal(found, expected)


def test_a_table_belongs_to_its_precision() -> None:
    """The released code rounds the angles to the type of the queries."""
    released, shared = pair()
    x = video(WHOLE)
    with torch.no_grad():
        for half in (True, False, True):
            with torch.autocast("cpu", torch.bfloat16, enabled=half):
                assert torch.equal(shared(x, WHOLE), released(x, WHOLE))


def test_the_blocks_make_one_table_for_all_windows_of_a_shape() -> None:
    _, shared = pair()

    def made() -> int:
        return sum(block.attn.released.asked for block in shared.blocks)

    with torch.no_grad():
        for _ in range(3):
            shared(video(WHOLE), WHOLE)
        assert made() == 1
        shared(video(SINGLE), SINGLE)
        assert made() == 2


def test_refuses_what_it_does_not_repeat() -> None:
    _, shared = pair()
    attention, x = shared.blocks[0].attn, video(WHOLE)
    shape = dict(T=4, H_patches=3, W_patches=5)
    with pytest.raises(ValueError, match="whole video"):
        attention(x, mask=torch.arange(3)[None], **shape)
    with pytest.raises(ValueError, match="whole video"):
        attention(x, return_attn=True, **shape)
    with pytest.raises(ValueError, match="shape of the video"):
        attention(x)

    other = Encoder()
    other.blocks[1].attn.n_registers = 4
    with pytest.raises(ValueError, match="n_registers"):
        share_rotations(other)


def test_the_table_is_not_that_of_another_shape() -> None:
    """The same number of tokens in another grid."""
    attention, rotations = Released(), Rotations()
    like = torch.zeros(())
    first = rotations.of(attention, (2, 3, 5), like)
    second = rotations.of(attention, (2, 5, 3), like)
    assert first[0].shape == second[0].shape == (30, 6)
    assert not torch.equal(first[0], second[0])
