"""The three-view identity as the judge of the single-view choice."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import agreement

BOXES = np.array(
    [[0, 0, 40, 100], [0, 0, 40, 55], [30, 0, 70, 100], [300, 0, 340, 100]], np.float32
)


def test_a_cut_box_is_the_same_person_and_a_neighbour_is_not() -> None:
    one = np.array([0, 1, 0, 0, -1, 2, -1])
    three = np.array([0, 0, 2, 3, 3, -1, -1])
    assert agreement.count(one, three, BOXES) == dict(
        times=7,
        three_views=5,
        missed=1,
        other_box=1,
        other_person=2,
        only_single_view=1,
    )


@pytest.mark.parametrize("half_turn", [False, True])
def test_sides_follow_the_half_turn_and_only_the_sampled_frames_count(
    half_turn: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Detector rows: player 0 (negative side) is row 0, player 1 is row 3.
    tracked = np.full((2, 3, 6), -1)
    tracked[0, 2], tracked[1, 2] = 0, 3
    tracked[:, 2, 1::2] = -1
    near, far = (3, 0) if half_turn else (0, 3)
    full = np.array([[-1, near, far, -1]] * 3)
    cut = full.copy()
    cut[0, 2] = -1
    row = dict(file="x", clip="c", camera="cam2")
    table = dict(frame=np.array([0, 2, 4]), half_turn=np.array(half_turn))
    view = SimpleNamespace(
        component=lambda name: SimpleNamespace(get=lambda key: BOXES)
    )
    monkeypatch.setattr(agreement, "index_of", lambda stores, clip: None)
    monkeypatch.setattr(agreement, "view_of", lambda index, row: view)
    monkeypatch.setattr(agreement, "load_tracked", lambda d, clip: dict(rows=tracked))
    monkeypatch.setattr(agreement, "observe", lambda *a, **k: (dict(rows=cut), {}))
    cases = agreement.compare(
        SimpleNamespace(read=lambda row: table),  # type: ignore[arg-type]
        [row],
        Path(),
        Path(),
        SimpleNamespace(arrays=lambda row, table: dict(rows=full)),  # type: ignore[arg-type]
        Path(),
    )
    assert [c["three_views"] for c in cases] == [3] * 4
    assert not any(c["other_person"] or c["other_box"] for c in cases)
    missed = {(t["joining"], t["side"]): t["missed"] for t in cases}
    assert missed.pop(("ground", "far")) == 1 and not any(missed.values())
    totals = agreement.totals(cases, "joining")
    assert [(t["joining"], t["times"], t["missed"]) for t in totals] == [
        ("ground", 6, 1),
        ("image", 6, 0),
    ]
