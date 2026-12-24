"""Geometry of the optional inputs, independent of the network and teacher."""

import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.models.feedback import (
    ball_rays,
    clipped_ray_centres,
    contact_geometry,
    normalize_contact,
    pixel_residual,
    sample_grid,
)


@pytest.mark.parametrize(
    ("base", "change"),
    [
        ("e013-vjepa-fm", {"contact": True, "ball_2d": False, "ball_feedback": False}),
        ("e013-vjepa-fm", {"ball_ray": True, "ball_2d": False, "ball_feedback": False}),
        ("e016-vjepa-fm-ai2d", {"contact": True}),
        ("e012b-fm", {"reread": True}),
        ("e013-vjepa-fm", {"reread": True, "ball_visual": False}),
        (
            "e013-vjepa-fm",
            {"reread": True, "feedback_limit": None, "ball_feedback": False},
        ),
        ("e013-vjepa-fm", {"fk_weight": -0.1}),
        ("e013-vjepa-fm", {"floor_weight": 0.38}),
    ],
)
def test_invalid_combinations(base: str, change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Contact|Reread|fk_weight|Ball rays|floor"):
        FlowConfig.model_validate(experiments()[base].model_dump() | change)


def test_ray_matches_inverse_calibration_with_skew_rotation_and_gaps() -> None:
    from src.utils.schema.court import HALF_LENGTH, NET_HEIGHT_CENTER

    k = torch.tensor([[550.0, 7.0, 300.0], [0.0, 410.0, 210.0], [0.0, 0.0, 1.0]])
    r = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    centre = torch.tensor([-50.0, HALF_LENGTH, NET_HEIGHT_CENTER])
    camera = torch.column_stack((k, r, -r @ centre))
    points = torch.tensor(
        [[311.0, 120.0, 0.7, 1.0], [450.0, 300.0, 0.0, 0.0], [300.0, 210.0, 0.8, 1.0]]
    )
    features = ball_rays(camera, points)
    torch.testing.assert_close(
        features[:, :3], torch.tensor([-8.0, 1.0, 0.5]).expand(3, 3)
    )
    # A 10.4 m broadcast camera is reported as is. Only the 50 m offset is cut.
    high = torch.tensor([0.0, -35.4, 10.4])
    broadcast = torch.column_stack((k, r, -r @ high))
    torch.testing.assert_close(
        ball_rays(broadcast, points)[0, :3],
        torch.tensor([0.0, -35.4 / HALF_LENGTH, 10.4 / (2 * NET_HEIGHT_CENTER)]),
    )
    assert clipped_ray_centres({"far": camera, "web": broadcast}) == dict(
        limit=8.0, examples=2, clipped=["far"]
    )
    world = (
        torch.column_stack((points[:, :2], torch.ones(3))) @ torch.linalg.inv(k).T @ r
    )
    expected = torch.nn.functional.normalize(world, dim=-1)
    expected[1] = 0
    torch.testing.assert_close(features[:, 3:], expected)
    torch.testing.assert_close(ball_rays(camera, points.flip(0)), features.flip(0))


def test_nearest_wrist_in_metres_and_inverse_extrinsics() -> None:
    k = torch.diag(torch.tensor([100.0, 100.0, 1.0]))
    r = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    camera = torch.column_stack((k, r, torch.tensor([0.0, 0, 1])))
    detector = torch.tensor([[0.0, 0, 1, 1], [100, 0, 1, 1], [0, 0, 0, 0]])
    hands = torch.zeros(3, 4, 2, 3)
    # The second wrist is closer in pixels (10 vs 20), farther in metres.
    hands[0, 0] = torch.tensor([[1.0, 0, 4], [2, 0, 19]])
    hands[0, 1, :, 2] = -3  # behind camera
    hands[1, 0, :] = torch.tensor([0.0, -3, 4])  # camera (3, 0, 5)
    hands[1, 1, :] = torch.tensor([0.0, 8, 1])  # forward camera, behind ray origin
    hands[1, 2, :] = torch.tensor([0.0, -5.000001, 4])  # nearly collinear
    slots = torch.tensor([True, True, True, False])
    result = contact_geometry(camera, detector, hands, slots)
    torch.testing.assert_close(result[0, 0], torch.tensor([0.0, 0, 4, 1, 20, 1]))
    torch.testing.assert_close(result[1, 0], torch.tensor([0.0, -4, 3, 2**0.5, 40, 1]))
    assert result[1, 2, 3] < 2e-6 and result[1, 2, 5] == 1
    assert not result[:, [1, 3]].any() and not result[2].any()
    hands[:, 3] = 500
    detector[2, :3] = 100
    torch.testing.assert_close(contact_geometry(camera, detector, hands, slots), result)


def test_contact_limits_near_camera_and_preserves_missing_slots() -> None:
    camera = torch.column_stack(
        (torch.diag(torch.tensor([100.0, 100, 1])), torch.eye(3), torch.zeros(3))
    )
    detector = torch.tensor([[0.0, 0, 1, 1], [0, 0, 0, 0]])
    wrists = torch.tensor([1.0, 0, 1e-25]).expand(2, 4, 2, 3).clone()
    wrists[0, 1] = torch.tensor([1.0, 0, 5])
    wrists[0, 2] = torch.tensor([100.0, 0, 100])
    raw = contact_geometry(
        camera, detector, wrists, torch.tensor([True, True, True, False])
    )
    bounded = normalize_contact(raw, 4.0)
    assert bounded.isfinite().all() and bounded.abs().max() == 4
    assert bounded[0, 0, 4] == bounded[0, 2, 2] == bounded[0, 2, 3] == 4
    assert torch.equal(bounded[..., 5], raw[..., 5])
    assert not bounded[1].any() and not bounded[0, 3].any()
    # Compare with a one-axis reprojection residual at both sides of the cap.
    delta = pixel_residual(camera, detector[:1].expand(2, 4), wrists[0, :2, 0], 4.0)
    torch.testing.assert_close(bounded[0, :2, 4], delta[:, 0])
    assert normalize_contact(raw, 2.0)[0, 0, 4] == 2


def test_contact_court_units_and_nearby_wrists_remain_distinct() -> None:
    distances = torch.linspace(0, 2, 21)
    raw = torch.tensor([5.485, -11.885, 1.828, 0.0, 32, 1]).repeat(len(distances), 1)
    raw[:, 3] = distances
    bounded = normalize_contact(raw, 4.0)
    torch.testing.assert_close(bounded[0], torch.tensor([1.0, -1, 1, 0, 1, 1]))
    torch.testing.assert_close(bounded[:, 3], torch.log1p(distances))
    assert (bounded[:, 3].bfloat16().diff() > 0).all()
    raw[0, :3] = torch.tensor([-500.0, 500.0, -500.0])
    torch.testing.assert_close(
        normalize_contact(raw, 4.0)[0, :3], torch.tensor([-4.0, 4.0, -4.0])
    )


@pytest.mark.parametrize("stride", [1, 2])
def test_reread_pixel_centres_edges_and_last_odd_frame(stride: int) -> None:
    camera = torch.column_stack((torch.eye(3), torch.eye(3), torch.zeros(3)))
    cells = torch.tensor([[1, 3], [5, 7]])[None, :, :, None]
    grid = (cells + torch.arange(0, 3, stride)[:, None, None, None] * 10).bfloat16()
    xyz = torch.tensor(
        [
            [191.5, 111.5, 1],
            [575.5, 335.5, 1],
            [383.5, 223.5, 1],
            [0, 0, 1],
            [767, 447, 1],
        ]
    ).repeat(3, 1, 1)
    observed = sample_grid(grid, stride, camera, xyz, None)[..., 0]
    expected = (
        torch.tensor([1.0, 7, 4, 1, 7])
        + torch.arange(3)[:, None] // stride * stride * 10
    )
    torch.testing.assert_close(observed, expected)
    xyz[:] = torch.tensor([[-1, 0, 1], [768, 0, 1], [0, 448, 1], [0, 0, -1], [0, 0, 1]])
    slots = torch.tensor([True, True, True, False])
    assert not sample_grid(grid, stride, camera, xyz, slots).any()
    with pytest.raises(ValueError, match="timeline"):
        sample_grid(grid[:-1], stride, camera, xyz, None)
