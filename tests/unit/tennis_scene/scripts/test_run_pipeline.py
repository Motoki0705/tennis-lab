"""End-of-run diagnostics must distinguish observations from reconstruction."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest

from src.tennis_scene.scripts.run_pipeline import log_pipeline_summary
from tests.support.tennis_scene.scripts.run_pipeline_fixtures import _scene


@pytest.mark.parametrize(("case", "observed", "valid"), [
    ("mixed", "3/4", "1/4"),
    ("zero", "0/4", "0/4"),
    ("no_2d", "unavailable", "1/4"),
    ("no_3d", "3/4", "unavailable"),
    ("neither", "unavailable", "unavailable"),
])
def test_ball_summary_counts_actual_masks_without_changing_scene(
    caplog: pytest.LogCaptureFixture, case: str, observed: str, valid: str,
) -> None:
    scene = _scene()
    if case == "zero":
        scene.ball_vis = np.zeros((3, 4), bool)
        scene.ball_3d_valid = np.zeros(4, bool)
    if case in {"no_2d", "neither"}:
        scene.ball_vis = None
    if case in {"no_3d", "neither"}:
        scene.ball_3d_valid = None
    if case == "no_3d":
        scene.ball_3d = None  # 2D diagnostics do not require 3D coordinates.
    original = deepcopy(scene)

    with caplog.at_level(logging.INFO, logger="src.tennis_scene.scripts.run_pipeline"):
        log_pipeline_summary(scene)

    assert f"Ball 2D observed frames (>=1 view): {observed}" in caplog.text
    assert f"Ball 3D valid frames: {valid}" in caplog.text
    for field in fields(scene):
        actual, expected = getattr(scene, field.name), getattr(original, field.name)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual == expected
