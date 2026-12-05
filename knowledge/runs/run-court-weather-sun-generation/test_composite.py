from __future__ import annotations

import numpy as np
import pytest
from composite import ColorSpace, composite_weather, visible_weather


def test_empty_weather_preserves_encoded_background_exactly():
    background = np.array([[[0.0, 0.035, 0.51], [0.75, 0.42, 1.0]]], dtype=np.float32)
    actual = composite_weather(
        background,
        np.zeros_like(background),
        np.ones((1, 2), np.float32),
        background_space=ColorSpace.SRGB,
        working_space=ColorSpace.LINEAR_SRGB,
        output_space=ColorSpace.SRGB,
    )
    np.testing.assert_array_equal(actual, background)


def test_visible_weather_respects_order_proxy_and_open_rays():
    colors = np.array(
        [
            [[[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0.5]]],
            [[[0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0]]],
        ],
        dtype=float,
    )
    t = np.full((2, 1, 3), 0.5)
    z = np.array([[[4.0, 4.0, 4.0]], [[2.0, 2.0, 2.0]]])
    rgb, transmittance = visible_weather(colors, t, z, np.array([[4, np.inf, 1]]))
    np.testing.assert_array_equal(rgb, [[[0.5, 0, 0], [0.5, 0, 0.25], [0, 0, 0]]])
    np.testing.assert_array_equal(transmittance, [[0.5, 0.25, 1.0]])


def test_compositing_transfers_background_and_result_once():
    # In linear light, sRGB 0.5 is 0.21404114. The red layer contribution is
    # already premultiplied and linear, so the resulting red is 0.30702057.
    background = np.full((1, 1, 3), 0.5)
    layer = np.array([[[0.2, 0.0, 0.0]]])
    t = np.full((1, 1), 0.5)
    common = {
        "background_space": ColorSpace.SRGB,
        "working_space": ColorSpace.LINEAR_SRGB,
    }
    np.testing.assert_allclose(
        composite_weather(
            background, layer, t, **common, output_space=ColorSpace.LINEAR_SRGB
        ),
        [[[0.30702057, 0.10702057, 0.10702057]]],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        composite_weather(background, layer, t, **common, output_space=ColorSpace.SRGB),
        [[[0.59001860, 0.36078021, 0.36078021]]],
        atol=1e-7,
    )


def test_unknown_proxy_depth_is_rejected():
    with pytest.raises(ValueError, match="Proxy Z"):
        visible_weather(
            np.zeros((1, 1, 1, 3)),
            np.ones((1, 1, 1)),
            np.zeros((1, 1, 1)),
            np.array([[np.nan]]),
        )
