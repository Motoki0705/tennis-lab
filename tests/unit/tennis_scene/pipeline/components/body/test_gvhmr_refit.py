"""The post-gate refit is constrained to supported rows and frozen endpoints."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.motion_alignment.mesh_placement import CanonicalBody
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.pipeline.components.body.gvhmr_refit import (
    fit_flip_window,
    flip_refit_windows,
)

CONFIG = TemporalPlacementConfig(
    gvhmr_flip_refit_seed_deg=90,
    gvhmr_flip_refit_grow_deg=60,
    gvhmr_flip_refit_max_deg=45,
    gvhmr_flip_refit_sigma_deg=10,
)


def test_windows_respect_saved_segments_validity_and_source_motion() -> None:
    mesh: NDArray[np.bool_] = np.ones(15, bool)
    mesh[[4, 8]] = False
    segments = np.array([0] * 6 + [1] * 3 + [2] * 6, np.int64)
    psi = np.deg2rad([0, 60, 90, 75, 110, 75, -180, 70, 120, 61, 91, 80, 59, 0, 0])
    heading = [175, 176, 179, -179, 80, 0, 0, 0, 100, 0, 1, 2, 60, 100, 105]
    rotations = Rotation.from_euler(
        "ZX",
        np.column_stack((np.array(heading) + 90, np.full(15, 90))),
        degrees=True,
    ).as_matrix()

    windows = list(flip_refit_windows(mesh, segments, psi, rotations, CONFIG))
    assert [(w.start, w.stop) for w in windows] == [(1, 4), (6, 8), (9, 12)]
    assert [w.source_context for w in windows] == [(0, 4), (6, 8), (9, 15)]
    assert [w.source_path_deg for w in windows] == pytest.approx([6, 0, 105])
    assert [w.exclusion_reason for w in windows] == [None, None, "source_rotation"]
    assert (
        list(
            flip_refit_windows(
                mesh, segments, psi, rotations, TemporalPlacementConfig()
            )
        )
        == []
    )


def test_fixed_refit_uses_both_halos_without_mutating_e008() -> None:
    joints = np.broadcast_to(
        np.array([[-0.25, 0, 0], [0.25, 0.25, 0], [0.5, 0, 0.75]]),
        (7, 3, 3),
    )
    canonical = CanonicalBody(
        np.zeros((7, 0, 3), np.float32),
        joints,
        np.broadcast_to([0.1, -0.2, 0.05], (7, 3)),
        np.broadcast_to(np.eye(3), (7, 3, 3)),
    )
    root: NDArray[np.float32] = np.zeros((7, 3), np.float32)
    available: NDArray[np.bool_] = np.ones(7, bool)
    before = np.zeros((7, 4))
    before[[1, 2, 5, 6], 0] = 2 * np.pi
    before[5:, 1] = 1
    snapshot = before.tobytes()
    config = replace(CONFIG, data_sigma_m=1)
    output, diagnostics = fit_flip_window(
        3,
        5,
        canonical,
        joints,
        np.ones((7, 3)),
        before,
        root,
        available,
        fps=30,
        scale=1,
        config=config,
    )
    assert output is not None
    values = output.reshape(-1, 4)
    assert diagnostics["fixed_frames"] == [1, 2, 5, 6]
    assert diagnostics["variable_count"] == 8
    assert before.tobytes() == snapshot
    assert 0.25 < values[0, 1] < values[1, 1] < 0.75
    np.testing.assert_allclose(values[:, 0], 0, atol=0.01)
