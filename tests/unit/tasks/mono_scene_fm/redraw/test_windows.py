"""The windows cover every frame once, and the rule reads the numbers as it was written."""

from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.features.encoders import whole_windows
from src.tasks.mono_scene_fm.redraw.windows import (
    ORDER,
    REFERENCE,
    SETTINGS,
    Seen,
    Setting,
    auc,
    cells,
    choose,
    fitted,
    seams,
    signal,
    work,
)


@pytest.mark.parametrize("setting", SETTINGS, ids=str)
@pytest.mark.parametrize("frames", [1, 2, 15, 33, 64, 66, 89, 301])
def test_every_frame_is_kept_once_from_whole_windows(
    setting: Setting, frames: int
) -> None:
    parts = list(whole_windows(frames, *setting))
    assert [p[2] for p in parts] == [0, *(p[3] for p in parts[:-1])]
    assert parts[-1][3] == frames
    whole = [p for p in parts if p[1] - p[0] > 1]
    even = frames - frames % 2
    assert all(end - start == min(setting.size, even) for start, end, _, _ in whole)
    # Only the ends of the clip are kept without frames of the same window around them.
    margin = (setting.size - setting.stride) // 2
    for start, end, left, right in whole:
        assert left == 0 or left - start >= margin
        assert right == even or end - right >= margin
        assert all(x % 2 == 0 for x in (start, end, left, right))


def test_windows_by_hand() -> None:
    assert list(whole_windows(67, 32, 24)) == [
        (0, 32, 0, 28),
        (24, 56, 28, 52),
        (34, 66, 52, 66),
        (66, 67, 66, 67),
    ]
    for wrong in ((32, 32), (32, 22), (33, 16)):
        with pytest.raises(ValueError):
            list(whole_windows(67, *wrong))


def test_a_cell_is_of_the_ball_or_of_a_player_or_of_neither() -> None:
    frames = torch.zeros(3, 448, 768, 3, dtype=torch.uint8)
    drawn = frames.clone()
    drawn[0, 16, 32] = torch.tensor([0, 0, 89], dtype=torch.uint8)
    drawn[0, 17, 47] = torch.tensor([255, 0, 255], dtype=torch.uint8)
    drawn[1, 447, 767] = torch.tensor([89, 0, 0], dtype=torch.uint8)
    drawn[2, 0, 0] = torch.tensor([89, 0, 0], dtype=torch.uint8)
    found = cells(frames, drawn)
    assert found["ball"].nonzero().tolist() == [[0, 1, 2]]
    assert found["players"].nonzero().tolist() == [[0, 27, 47], [1, 0, 0]]
    assert int(found["others"].sum()) == 2 * 28 * 48 - 3


def test_seams_compare_two_windows_with_the_change_in_one() -> None:
    # The features grow by 1 with every grid. The second window is 3 higher.
    def window(first: int, grids: int, offset: float) -> torch.Tensor:
        value = torch.arange(first, first + grids).float() + offset
        return value[:, None, None, None].expand(-1, 28, 48, 1)

    a, b = window(0, 4, 0.0), window(2, 4, 3.0)
    parts = [(0, 8, 0, 6), (4, 12, 6, 12), (12, 13, 12, 13)]
    seen = Seen(parts, [a, b, window(6, 1, 50.0)], torch.cat((a[:3], b[1:])))
    everywhere = torch.ones(6, 28, 48, dtype=torch.bool)
    found = seams(seen, dict(players=everywhere, ball=~everywhere))
    # From grid 2 of the one (value 2) to grid 3 of the other (value 6).
    assert found == dict(seams=1, players=dict(apart=3.0, step=4.0, cells=28 * 48))


def test_the_contrast_of_a_drawing() -> None:
    clean = torch.zeros(1, 28, 48, 4)
    drawn = clean + 0.5
    mask = torch.zeros(1, 28, 48, dtype=torch.bool)
    mask[0, :2] = True
    drawn[mask] = 2.0
    found = signal(clean, drawn, dict(players=mask, ball=~mask & mask, others=~mask))
    assert found["players"] == dict(rms=4.0, contrast=4.0, auc=1.0, cells=96)
    assert "ball" not in found
    # 3 and 5 against 1, 2 and 4: five of the six pairs.
    assert auc(torch.tensor([3.0, 5.0]), torch.tensor([1.0, 2.0, 4.0])) == 5 / 6


def test_the_time_of_other_lengths_follows_from_the_tokens() -> None:
    true = (0.0002, 0.001, 0.004)
    rows = [
        (s, n, float(sum(w * x for w, x in zip(true, work(s, n), strict=True))))
        for s in SETTINGS
        for n in (88, 301, 1140)
    ]
    weights, miss = fitted(rows)
    assert weights == pytest.approx(true) and miss < 1e-6


def summary(**changes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Everything passes, except for what is changed: ``_32_24=dict(...)``."""
    found = {}
    for setting in SETTINGS:
        found[str(setting)] = dict(
            seconds_per_update=1.9,
            contrast=dict(players=10.0, ball=20.0),
            seam_apart=dict(players=0.7, ball=0.7),
        ) | changes.get(f"_{setting.size}_{setting.stride}", {})
    return found


def test_the_first_setting_that_passes_everything_is_chosen() -> None:
    assert choose(summary())["chosen"] == "32/24"
    slow = dict(seconds_per_update=2.01)
    dim = dict(contrast=dict(players=10.0, ball=15.9))
    rough = dict(seam_apart=dict(players=1.01, ball=0.5))
    assert choose(summary(_32_24=slow))["chosen"] == "32/16"
    assert choose(summary(_32_24=dim, _32_16=rough))["chosen"] == "48/32"
    # The reference is rough too: then 1.25 times its value is allowed.
    allowed = summary(_32_24=rough, _64_32=dict(seam_apart=dict(players=0.9, ball=0.7)))
    assert choose(allowed)["chosen"] == "32/24"
    everything = {f"_{s.size}_{s.stride}": slow for s in ORDER}
    assert choose(summary(**everything))["chosen"] is None
    assert REFERENCE not in ORDER and {*ORDER, REFERENCE} == set(SETTINGS)
