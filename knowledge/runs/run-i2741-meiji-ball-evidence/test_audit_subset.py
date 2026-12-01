"""CPU checks for the one-off audit protocol."""

import numpy as np
from select_audit_subset import (
    decode_raw,
    draw,
    event_windows,
    memberships_for_view,
    private_marks,
)


def test_draw_is_disjoint_and_reproducible_with_sparse_event_pools() -> None:
    rows = {("clip", "cam0", i): ("shot", "event") if i < 6 else () for i in range(450)}
    picked, pools = draw("val", rows)
    reordered, _ = draw("val", dict(reversed(tuple(rows.items()))))
    assert list(picked.items()) == list(reordered.items())
    assert len(picked) == 300
    assert list(picked.values()).count("uniform") == 75
    assert pools["event"] == 6
    assert all(rows[key] == ("shot", "event") for key, tag in picked.items() if tag == "shot")
    assert 219 <= list(picked.values()).count("uniform_fill") <= 225


def test_source_pixel_threshold_and_observed_missing_are_separate() -> None:
    tags = event_windows([{"kind": "shot", "frame": 0}, {"kind": "net", "frame": 6}], 7)
    assert tags == [("shot", "event")] * 3 + [("net", "shot", "event")] + [("net", "event")] * 3
    reference = np.zeros((7, 2))
    raw = np.array([[10, 0], [11, 0], [12, 0], [0, 0], [0, 0], [6, 0], [8, 0]])
    found = np.array([True, True, True, False, False, True, True])
    usable = np.array([True, True, False, True, True, True, True])
    status = np.array([0, 3, 3, 0, 2, 0, 0])
    tagged = memberships_for_view(tags, reference, usable, status, raw, found, (960, 540))
    assert [i for i, row in enumerate(tagged) if "raw_disagreement" in row] == [1, 3]
    assert [i for i, row in enumerate(tagged) if "uncertain_reference" in row] == [1, 2, 4]


def test_decode_uses_argmax_first_tie_and_source_grid() -> None:
    maps: np.ndarray = np.zeros((1, 3, 5), dtype=np.float32)
    maps[0, 0, 4] = maps[0, 2, 0] = 0.85
    pixels, scores, cells = decode_raw(maps, (191, 41), True)
    np.testing.assert_array_equal(cells, [[4, 0]])
    np.testing.assert_array_equal(pixels, [[190.0, 0.0]])
    np.testing.assert_allclose(scores, [0.85])


def test_marks_collapse_argmax_cell_and_share_exact_reference() -> None:
    marks = private_marks("case", np.array([8, 3]), np.array([4, 3]),
                          np.array([[8.1, 3], [2, 1], [0, 0]]),
                          np.array([[4, 3], [1, 1], [0, 0]]),
                          np.array([True, True, False]), np.array([2, 1]))
    assert {tuple(mark["xy_px"]): mark["origins"] for mark in marks} == {
        (8, 3): ["raw_argmax"], (2, 1): ["raw_local_peak_1", "external_2d_reference"],
    }
    assert [mark["label"] for mark in marks] == ["A", "B"]
