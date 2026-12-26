"""Prevent leakage of validation targets and changes in camera convention."""

import numpy as np
import pytest

from src.synthetic_data_generation.novel_view.prepare import (
    check_pair,
    pixel_intrinsics,
    project,
)


def test_resize_keeps_pixel_center_and_positive_camera_motion_moves_court_left() -> (
    None
):
    # Source pixel (4,2) is the centre of a 9x5 image. A 2x resize maps
    # this centre to (9,5) in corner coordinates, (8.5,4.5) in pixel indices.
    k = pixel_intrinsics([6, 0, 4, 0, 3, 2, 0, 0, 1], (9, 5), (18, 10))
    camera = np.eye(4)
    camera[0, 3] = 2
    xy, z = project(np.array([[0.0, 1.0, 4.0], [2.0, 0.0, -1.0]]), camera, k)
    np.testing.assert_allclose(z, [4.0, -1.0])
    np.testing.assert_allclose(xy, [[2.5, 6.0], [8.5, 4.5]])


def test_bad_rotation_is_not_used_as_a_camera() -> None:
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rigid"):
        project(np.array([[1.0, 2.0, 3.0]]), reflected, np.eye(3))


def test_pair_must_be_same_target_and_distinct_validation_images() -> None:
    binding = {
        "court_instance_id": "court-a",
        "scene_from_court": np.eye(4).ravel().tolist(),
    }
    first = {
        "target_court": {"binding": binding},
        "sample_id": "a",
        "split": "validation",
    }
    second = {**first, "sample_id": "b"}
    check_pair(first, second)
    with pytest.raises(ValueError, match="validation"):
        check_pair(first, {**second, "split": "test"})
    with pytest.raises(ValueError, match="distinct"):
        check_pair(first, first)
    with pytest.raises(ValueError, match="court"):
        check_pair(
            first,
            {
                **second,
                "target_court": {
                    "binding": {**binding, "court_instance_id": "court-b"}
                },
            },
        )


def test_ray_moment_distinguishes_translation_from_rotation() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.camera_check import ray_samples

    poses = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses[0, 0, 3] = 4
    poses[1, 0, 3] = 6
    k = torch.tensor(
        [[2.0, 0.0, 1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    ).repeat(2, 1, 1)
    grid = ray_samples(
        poses, k, torch.tensor([[1.0, 2.0], [1.0, 5.0]], dtype=torch.float64)
    )
    torch.testing.assert_close(
        grid[1, 0], torch.tensor([0.0, 0.0, 1.0, 0.0, -2.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        grid[0, 1],
        torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64) / 2**0.5,
    )
