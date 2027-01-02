"""The marks of the contacts around the ball, and the line around who hits it."""

import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from src.tasks.mono_scene_fm.redraw.marks import (
    LOOK,
    SHAPES,
    Look,
    Marks,
    draw_contacts,
    draw_hitter,
    percent,
)
from src.tasks.mono_scene_fm.redraw.scene import COLOURS, MAGENTA, RING
from src.tasks.mono_scene_fm.selfcorrect.contacts import KINDS

PATCH = 16
MIDDLE = 40  # the ball, in an image of 81 x 81


def contacts(event: list[float], look: Look = LOOK, grey: int = 100) -> Tensor:
    """[81,81,3]: one ball in front of a grey court."""
    way = torch.arange(81.0) - MIDDLE
    frames = torch.full((1, 81, 81, 3), grey, dtype=torch.uint8)
    found = draw_contacts(
        frames,
        way[None, None, :],
        way[None, :, None],
        torch.tensor([True]),
        torch.tensor([event]),
        look,
    )
    return found[0]


def changed(event: list[float], look: Look = LOOK) -> Tensor:
    return (contacts(event, look) != 100).any(-1)


def test_the_kinds_have_their_places_and_colours() -> None:
    # 17 pixels above, below and beside the ball. 20 * 100 + 80 * 255 = 224 percent.
    places = dict(shot=(23, 40), bounce=(57, 40), net=(40, 57))
    expected = dict(shot=[224, 224, 224], bounce=[20, 224, 224], net=[224, 122, 20])
    for i, kind in enumerate(KINDS):
        picture = contacts([float(i == j) for j in range(3)])
        for other, (v, u) in places.items():
            shown = expected[kind] if other == kind else [100] * 3
            assert picture[v, u].tolist() == shown, (kind, other)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_marks_are_apart_from_each_other_and_from_the_ball(shape: str) -> None:
    look = replace(LOOK, shape=shape)
    alone = [changed([float(i == j) for j in range(3)], look) for i in range(3)]
    assert torch.stack(alone).sum(0).max() == 1
    # Together they are what they are alone.
    assert torch.equal(changed([1, 1, 1], look), torch.stack(alone).any(0))
    way = torch.arange(81.0) - MIDDLE
    distance = torch.hypot(way[None], way[:, None])
    for on in alone:
        # Beside the ring there is a gap, and the mark fills more than half a patch.
        assert distance[on].min() > RING[1] + 2
        assert on.sum() > PATCH**2 / 2


def test_a_more_probable_contact_is_never_weaker() -> None:
    assert torch.equal(contacts([0, 0, 0]), torch.full((81, 81, 3), 100).byte())
    levels = [contacts([p / 20, 0, 0])[23, 40, 0].item() for p in range(21)]
    assert levels == sorted(levels) and len(set(levels)) == 21
    assert levels[4] == 125  # 16 percent of white
    fine = percent(torch.linspace(0, 1, 10001), 80)
    assert fine[0] == 0 and fine[-1] == 80 and (fine.diff() >= 0).all()


def test_no_colour_is_taken_twice() -> None:
    taken = {*COLOURS, MAGENTA}
    assert len({*LOOK.colours, *taken}) == 3 + len(taken)
    assert LOOK.outline_colour not in taken


# Who is seen: 1 stands before 2, and 1 is cut by the left border.
SEEN = """
..............
....22222.....
....22222.....
111122222.....
111122222.....
111122222.....
1111..........
..............
"""
# 1 is nearer. The line of 2 ends where 1 begins, and 1 has no edge along the border.
AROUND_2 = """
...wwwwwww....
...w22222w....
...w22222w....
111122222w....
111122222w....
111122222w....
1111wwwwww....
..............
"""
AROUND_1 = """
..............
....22222.....
wwwww2222.....
1111w2222.....
1111w2222.....
1111w2222.....
1111w.........
wwwww.........
"""
INSIDE_2 = """
..............
....wwwww.....
....w222w.....
1111w222w.....
11112222w.....
1111wwwww.....
1111..........
..............
"""
INSIDE_1 = """
..............
....22222.....
....22222.....
wwww22222.....
111w22222.....
111w22222.....
wwww..........
..............
"""


def rows(art: str) -> list[str]:
    return art.split()


def lined(hitter: list[float], outline: str) -> tuple[list[str], Tensor]:
    owner = torch.tensor(
        [[".12".index(c) for c in row] for row in rows(SEEN)], dtype=torch.uint8
    )[None]
    frames = torch.zeros(*owner.shape, 3, dtype=torch.uint8)
    look = replace(LOOK, outline=outline, outline_width=1, outline_opacity=100)
    found = draw_hitter(
        frames,
        owner,
        torch.tensor([[9.0, 12.0]]),
        torch.tensor([hitter]),
        torch.ones_like(owner, dtype=torch.bool),
        COLOURS[:2],
        look,
    )[0]
    art = [
        "".join("w" if p else c for p, c in zip(line, row, strict=True))
        for line, row in zip((found[..., 0] > 0).tolist(), rows(SEEN), strict=True)
    ]
    return art, found


@pytest.mark.parametrize(
    ("who", "outline", "expected"),
    [
        (1, "outside", AROUND_1),
        (2, "outside", AROUND_2),
        (1, "inside", INSIDE_1),
        (2, "inside", INSIDE_2),
    ],
)
def test_the_line_follows_the_visible_edge(
    who: int, outline: str, expected: str
) -> None:
    art, _ = lined([float(who == 1), float(who == 2)], outline)
    assert art == rows(expected)


def test_of_two_lines_at_a_pixel_the_more_probable_one_is_seen() -> None:
    # Around 2 alone, around 1 alone, and below both bodies, where the lines meet.
    places = (0, 6), (7, 1), (6, 4)
    for hitter, expected in (
        ([0.3, 0.7], [179, 77, 179]),
        ([0.7, 0.3], [77, 179, 179]),
    ):
        _, found = lined(hitter, "outside")
        assert [int(found[v, u, 0]) for v, u in places] == expected


def test_scores_become_probabilities_without_a_gradient() -> None:
    logits = torch.tensor([[0.0, math.log(3), -math.log(4)]], requires_grad=True)
    scores = torch.tensor([[math.log(3), 0.0]], requires_grad=True)
    marks = Marks.of(logits, scores)
    torch.testing.assert_close(marks.event, torch.tensor([[0.5, 0.75, 0.2]]))
    torch.testing.assert_close(marks.hitter, torch.tensor([[0.375, 0.125]]))
    assert not marks.event.requires_grad and not marks.hitter.requires_grad
    marks.check(torch.zeros(1, 3), 2)


@pytest.mark.parametrize(
    ("event", "hitter", "message"),
    [
        ([[0.5, 0, 0]], [[0.5, 0, 0]], r"\[1,2\]"),
        ([[0.5, 0]], [[0.5, 0]], r"\[1,3\]"),
        ([[0.5, 1.1, 0]], [[0.5, 0]], "probabilities"),
        ([[0.5, math.nan, 0]], [[0.5, 0]], "probabilities"),
        ([[0.5, 0, 0]], [[-0.1, 0]], "probabilities"),
        # Shares of a shot that were not multiplied with its probability.
        ([[0.5, 0, 0]], [[0.6, 0.4]], "share"),
    ],
)
def test_marks_that_are_not_probabilities_of_this_scene_stop(
    event: list[list[float]], hitter: list[list[float]], message: str
) -> None:
    marks = Marks(torch.tensor(event), torch.tensor(hitter))
    with pytest.raises(ValueError, match=message):
        marks.check(torch.zeros(1, 3), 2)
