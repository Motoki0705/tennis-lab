import numpy as np
from diagnose_floor_apron import crossing, floor_visibility


def test_boundary_counts_only_on_adjacent_known_pixels_inside_a_stripe():
    state = np.array([[True, True, False, False], [True, True, False, False]])
    line = np.array([[False, True, True, False], [True, True, False, False]])
    assert crossing(state, line, np.ones_like(line)) == (True, False)
    known = np.ones_like(line)
    known[0, 2] = False
    assert crossing(state, line, known) == (False, True)
    line[0, 2] = False
    assert crossing(state, line, known) == (False, False)


def test_shadow_visibility_preserves_unobserved_pixels_across_the_mask():
    visibility = floor_visibility(
        (2, 3),
        np.array([0, 2, 4]),
        {
            "shadow_coverage": np.array([True, False, True]),
            "shadow_visibility": np.array([0.2, 0, 0.9]),
        },
    )
    np.testing.assert_allclose(
        visibility, [[0.2, np.nan, np.nan], [np.nan, 0.9, np.nan]]
    )
