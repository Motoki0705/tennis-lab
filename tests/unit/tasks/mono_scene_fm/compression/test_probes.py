"""The measures of one drawing and of one attention, on numbers that are known."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.compression.probes import by_token, of_change


def test_the_change_of_a_drawing_beside_the_loss() -> None:
    """Four tokens of length 1. The drawing turns one a lot, two a bit, and one hardly."""
    stored = torch.zeros(1, 2, 2, 8).bfloat16()
    stored[..., 0] = 1
    picture, found = stored.clone(), stored.clone()
    picture[0, 0, 0, 1] = 1
    picture[0, 0, 1, 1] = 0.5
    picture[0, 1, 0, 1] = 0.5
    picture[0, 1, 1, 1] = 2**-8
    found[0, 0, 0, 2] = 0.25  # across the change
    found[0, 1, 0, 1] = 0.25  # along it
    found[0, 1, 1, 2] = 0.25
    near = np.array([[[True, False], [True, True]]])
    where = dict(
        ball=near, hands=~near, background=np.zeros_like(near), all=near | True
    )
    row = of_change(found, stored, picture, where)
    assert row.keys() == {"ball", "hands"}  # nothing is measured where nothing is
    ball, hands = row["ball"], row["hands"]
    assert (ball["tokens"], ball["still"]) == (3, 1)
    assert ball["moved"][2] == 1 and ball["moved"][0] == 0.5
    # 0.25 of 1, and 0.25 of 0.5. The token that did not move is in neither.
    assert ball["relative"] == pytest.approx([0.375, 0.4875, 0.5])
    assert ball["cosine"][2] == pytest.approx(1 / (1 + 0.25**2) ** 0.5)
    assert (hands["tokens"], hands["still"]) == (1, 0)
    assert hands["relative"] == [0, 0, 0] and hands["cosine"] == [1, 1, 1]
    # Where nothing has moved, there is nothing to compare.
    unmoved = of_change(found, stored, stored, where)["ball"]
    assert unmoved["still"] == 3 and "relative" not in unmoved
    with pytest.raises(FloatingPointError, match="no length"):
        of_change(found, torch.zeros_like(stored), picture, where)


def test_an_attention_by_the_kind_of_its_tokens() -> None:
    """Three frames, so the last of the four places in the grids holds nothing."""
    grids, objects = 2, 3
    base = torch.ones(grids, 2 * objects, 4)
    found = base.clone()
    found[0, 0] += 0.5  # the ball of the first frame
    found[1, 2] += 0.3  # a player of the third
    found[1, 3:] = 100
    row = by_token(found, base, 3)
    assert row["ball"]["all"] == pytest.approx((0.25 / 3) ** 0.5)
    assert row["ball"]["p95"] == pytest.approx(0.45)
    assert row["players"]["all"] == pytest.approx((0.09 / 6) ** 0.5)
    with pytest.raises(FloatingPointError, match="gave nothing"):
        by_token(found, torch.zeros_like(base), 3)
