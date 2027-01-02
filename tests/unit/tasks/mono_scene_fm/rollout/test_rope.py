"""Partial 2D RoPE, against its formula written out for one query after the other."""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.models.transformer import rotate
from src.tasks.mono_scene_fm.redraw.flip import BODY
from src.tasks.mono_scene_fm.rollout.geometry import of_heads
from src.tasks.mono_scene_fm.rollout.rope import (
    BOUND,
    JOINTS_OF_HEADS,
    GridAttention,
    Look,
    centres,
    frequencies,
    in_patches,
    phase,
)
from src.tasks.mono_scene_fm.selfcorrect.geometry import Points
from src.tasks.mono_scene_fm.selfcorrect.network import Attention

GRID = (4, 6)
HEADS, EACH = 12, 16
WIDTH, CHANNELS = HEADS * EACH, 10
OMEGA = frequencies(EACH // 8, 10.0)
SCENES, FRAMES, OBJECTS = 2, 4, 3


@pytest.fixture
def attention():
    torch.manual_seed(1)
    found = GridAttention(WIDTH, HEADS, CHANNELS)
    with torch.no_grad():
        found.gain.copy_(torch.linspace(0.5, 2, EACH))
    return found


@pytest.fixture
def world():
    """Queries of two frames by grid, the grids, and where every bound head looks."""
    rng = torch.Generator().manual_seed(2)
    grids = FRAMES // 2
    return dict(
        x=torch.randn(grids, SCENES * 2 * OBJECTS, WIDTH, generator=rng),
        context=torch.randn(grids, GRID[0] * GRID[1], CHANNELS, generator=rng),
        place=torch.rand(SCENES, FRAMES, OBJECTS, BOUND, 2, generator=rng) * 8 - 1,
        valid=torch.rand(SCENES, FRAMES, OBJECTS, BOUND, generator=rng) < 0.6,
    )


def looked(attention, w, *, place=None, valid=None, patches=None):
    seen = attention.keys(
        w["context"], phase(centres(GRID) if patches is None else patches, OMEGA)
    )
    at = Look.at(
        w["place"] if place is None else place,
        w["valid"] if valid is None else valid,
        OMEGA,
    )
    return attention.look(w["x"], seen, at.all())


def normal(x):
    return x / (x.square().mean(-1, keepdim=True).sqrt() + 1e-6)


def by_formula(attention, w):
    """The score of every query, head and patch from its own numbers. Of the first half
    of the channels, i and i + n are a pair. Pair 2f turns with x and pair 2f + 1 with y,
    both at frequency f."""
    q = normal(attention.query(w["x"]).unflatten(-1, (HEADS, EACH))) * attention.gain
    k = normal(attention.key(w["context"]).unflatten(-1, (HEADS, EACH)))
    v = attention.value(w["context"]).unflatten(-1, (HEADS, EACH))
    out = torch.zeros(*q.shape)
    for g, row, h in torch.cartesian_prod(*map(torch.arange, q.shape[:3])).tolist():
        scene, rest = divmod(row, 2 * OBJECTS)
        half, thing = divmod(rest, OBJECTS)
        frame = 2 * g + half
        scores = []
        for cell in range(GRID[0] * GRID[1]):
            key = k[g, cell, h].clone()
            if h < BOUND and w["valid"][scene, frame, thing, h]:
                down, right = divmod(cell, GRID[1])
                at = w["place"][scene, frame, thing, h].tolist()
                away = right + 0.5 - at[0], down + 0.5 - at[1]
                for pair in range(EACH // 4):
                    turn = float(OMEGA[pair // 2]) * away[pair % 2]
                    i, j = pair, pair + EACH // 4
                    a, b = k[g, cell, h, i], k[g, cell, h, j]
                    key[i] = a * math.cos(turn) - b * math.sin(turn)
                    key[j] = a * math.sin(turn) + b * math.cos(turn)
            scores.append((q[g, row, h] * key).sum() / math.sqrt(EACH))
        out[g, row, h] = torch.stack(scores).softmax(0) @ v[g, :, h]
    return attention.out(out.flatten(-2))


def test_every_query_as_the_formula_has_it(attention, world):
    """Points with and without a projection side by side, outside of the image as well."""
    with torch.no_grad():
        expected = by_formula(attention, world)
        torch.testing.assert_close(
            looked(attention, world), expected, rtol=1e-4, atol=1e-5
        )


def test_without_a_valid_point_it_is_any_other_attention(attention, world):
    plain = Attention(WIDTH, HEADS, CHANNELS)
    plain.load_state_dict(attention.state_dict())
    none = torch.zeros_like(world["valid"])
    found = looked(attention, world, valid=none)
    expected = plain(world["x"], plain.read(world["context"]))
    torch.testing.assert_close(found, expected, rtol=1e-4, atol=1e-5)


def test_a_point_changes_only_its_own_query(attention, world):
    here = world["valid"].clone()
    here[1, 2, 0, 3] = ~here[1, 2, 0, 3]
    changed = looked(attention, world, valid=here) != looked(attention, world)
    # Frame 2 is the first one of grid 1. The queries of a grid go by scene.
    expected = torch.zeros(FRAMES // 2, SCENES * 2 * OBJECTS, dtype=torch.bool)
    expected[1, 1 * 2 * OBJECTS + 0] = True
    assert torch.equal(changed.any(-1), expected)


def test_only_the_way_from_the_point_to_the_patch_counts(attention, world):
    move = torch.tensor([3.25, -1.5])
    there = looked(
        attention, world, place=world["place"] + move, patches=centres(GRID) + move
    )
    here = looked(attention, world)
    torch.testing.assert_close(there, here, rtol=1e-4, atol=1e-5)
    only_points = looked(attention, world, place=world["place"] + move)
    assert (only_points - here).abs().max() > 1e-3


def test_on_the_centre_of_a_patch_nothing_has_turned():
    q, k = torch.randn(2, EACH // 2, generator=torch.Generator().manual_seed(4))
    own = phase(centres(GRID)[9], OMEGA)
    at = phase(in_patches(torch.tensor([3 * 128 + 63.5, 1 * 112 + 55.5]), GRID), OMEGA)
    torch.testing.assert_close(at, own)  # cell 9 is in column 3 of row 1
    torch.testing.assert_close(rotate(q, at) @ rotate(k, own), q @ k)


def test_pixels_in_patches():
    """Patches of 16 pixels. The image begins half a pixel before its first centre."""
    uv = torch.tensor([[-0.5, -0.5], [7.5, 7.5], [767.5, 447.5], [383.5, 0.0]])
    expected = torch.tensor([[0, 0], [0.5, 0.5], [48, 28], [24, 1 / 32]])
    torch.testing.assert_close(in_patches(uv, (28, 48)), expected)
    found = centres((28, 48))
    assert found[0].tolist() == [0.5, 0.5] and found[49].tolist() == [1.5, 1.5]


def test_the_frequencies_are_those_of_the_encoder():
    """Base 10,000: with eight of them, each is 10 ** -0.5 of the one before it."""
    found = frequencies(8, 10_000.0).double()
    assert found[[0, 2, 4, 6]].tolist() == pytest.approx([1, 0.1, 0.01, 0.001])
    assert found[1].item() == pytest.approx(0.1**0.5)
    # One patch to the right and none down. X and Y take turns.
    turned = phase(torch.tensor([1.0, 0]), found.float())
    assert turned[:4].tolist() == pytest.approx([1, 0, 0.1**0.5, 0])
    assert turned.shape == (16,)


def test_the_heads_keep_the_sides_of_the_body_in_a_mirrored_view():
    assert JOINTS_OF_HEADS == (0, 15, 20, 21, 7, 8)
    rng = torch.Generator().manual_seed(5)
    uv = torch.rand(1, 2, 45, 2, generator=rng) * 400  # the ball and two players
    valid = torch.rand(1, 2, 45, generator=rng) < 0.7
    mirrored, seen = uv.clone(), valid.clone()
    for p in range(2):
        here = slice(1 + 22 * p, 23 + 22 * p)
        mirrored[:, :, here] = uv[:, :, here][:, :, list(BODY)]
        seen[:, :, here] = valid[:, :, here][:, :, list(BODY)]
    mirrored[..., 0] = 767 - mirrored[..., 0]
    a, there = of_heads(Points(uv, uv[..., 0], valid))
    b, there_mirrored = of_heads(Points(mirrored, uv[..., 0], seen))
    swap = [0, 1, 3, 2, 5, 4]  # what was the left wrist is the right one now
    torch.testing.assert_close(767 - b[:, :, 1:, :, 0], a[:, :, 1:, swap, 0])
    assert torch.equal(there_mirrored[:, :, 1:], there[:, :, 1:, swap])
    # All heads of the ball look at the ball.
    assert torch.equal(a[:, :, 0], uv[:, :, :1].expand(-1, -1, BOUND, -1))
