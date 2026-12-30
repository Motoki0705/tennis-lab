"""The features of V-JEPA may not change by a single bit with ``share_rotations``.

The test on the real encoder is ``tests/benchmarks/mono_scene_fm_rotation.py``.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from src.tasks.mono_scene_fm.features.rotation import Rotations, share_rotations
from tests.support.tasks.mono_scene_fm.vjepa import WIDTH, ReleasedAttention, blocks

WHOLE, SINGLE = (4, 3, 5), (1, 3, 5)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = blocks(3)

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
    attention, rotations = ReleasedAttention(), Rotations()
    like = torch.zeros(())
    first = rotations.of(attention, (2, 3, 5), like)
    second = rotations.of(attention, (2, 5, 3), like)
    assert first[0].shape == second[0].shape == (30, 6)
    assert not torch.equal(first[0], second[0])
