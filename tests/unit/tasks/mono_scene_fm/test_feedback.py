"""Geometry of the optional inputs, independent of the network and teacher."""

import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.models.feedback import (
    ball_rays,
    clipped_ray_centres,
    clipped_ray_points,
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
        ("e013-vjepa-fm", {"ball_ray_origin": "closest"}),
        ("e005-vjepa-fm", {"detection_dropout": 0.15}),
    ],
)
def test_invalid_combinations(base: str, change: dict[str, object]) -> None:
    with pytest.raises(
        ValueError, match="Contact|Reread|fk_weight|[Rr]ay|floor|dropout"
    ):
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


COURT = torch.tensor([5.485, 11.885, 2 * 0.914])


def looking_at(centre: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """A calibrated camera whose optical axis passes through ``target``."""
    forward = torch.nn.functional.normalize(target - centre, dim=0)
    up = torch.tensor([0.0, 0.0, 1.0])
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=0)
    r = torch.stack((right, torch.linalg.cross(forward, right), forward))
    k = torch.tensor([[900.0, 0, 380], [0, 880, 230], [0, 0, 1]])
    return torch.column_stack((k, r, -r @ centre))


def seen_from(camera: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    pixels = (xyz @ camera[:, 3:6].T + camera[:, 6]) @ camera[:, :3].T
    return torch.cat((pixels[:, :2] / pixels[:, 2:], torch.ones(len(xyz), 2)), -1)


def test_closest_point_and_direction_fix_the_line_of_the_ball() -> None:
    ball = torch.tensor([[2.0, -9.0, 1.0], [-4.0, 7.0, 3.0], [0.5, 0.0, 0.9]])
    target = torch.tensor([0.0, 0.0, 0.5])
    # A match camera, and a broadcast camera 40 m from the net at a height of 10 m.
    for centre in ([8.5, -18.9, 2.7], [0.0, -38.7, 10.0]):
        camera = looking_at(torch.tensor(centre), target)
        points, d = ball_rays(camera, seen_from(camera, ball), "closest").split(3, -1)
        metres = points * COURT
        torch.testing.assert_close(
            (metres * d).sum(-1), torch.zeros(3), atol=2e-4, rtol=0
        )
        # Following the direction from the point reaches the 3D ball itself.
        along = ((ball - metres) * d).sum(-1, keepdim=True)
        torch.testing.assert_close(metres + along * d, ball, atol=1e-3, rtol=0)
        # No farther from the net than the ball, however far the camera is.
        assert (metres.norm(dim=-1) <= ball.norm(dim=-1) + 1e-3).all()


def test_closest_point_ignores_the_camera_position_on_the_ray() -> None:
    ball = torch.tensor([[2.0, -9.0, 1.0]])
    centre = torch.tensor([8.5, -18.9, 2.7])
    camera = looking_at(centre, torch.tensor([0.0, 0.0, 0.5]))
    detection = seen_from(camera, ball)
    ray = torch.nn.functional.normalize(ball[0] - centre, dim=0)
    moved = camera.clone()
    moved[:, 6] = -camera[:, 3:6] @ (centre - 20 * ray)
    torch.testing.assert_close(
        ball_rays(moved, detection, "closest"),
        ball_rays(camera, detection, "closest"),
        atol=1e-4,
        rtol=0,
    )
    assert not torch.allclose(ball_rays(moved, detection), ball_rays(camera, detection))


def test_missing_ball_leaves_no_trace_of_the_camera_in_the_closest_point() -> None:
    camera = looking_at(torch.tensor([0.0, -38.7, 10.0]), torch.zeros(3))
    points = torch.tensor([[380.0, 230.0, 0.9, 1.0], [500.0, 90.0, 0.4, 0.0]])
    features = ball_rays(camera, points, "closest")
    assert features[0].any() and not features[1].any()
    # The centre, as in E027 and E029, stays at every time.
    assert ball_rays(camera, points)[1, :3].any()
    # A ray that passes the net 60 m to the side is cut and recorded.
    aside = looking_at(torch.tensor([60.0, -30.0, 2.0]), torch.tensor([60.0, 0, 2]))
    record = clipped_ray_points({"web": (camera, points), "aside": (aside, points)})
    assert record == dict(limit=8.0, examples=2, clipped=["aside"])
    assert ball_rays(aside, points, "closest").abs().max() == 8
    # The limits only see what the model sees.
    points[0, 3] = 0
    assert clipped_ray_points({"aside": (aside, points)})["clipped"] == []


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
