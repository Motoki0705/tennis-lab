"""Select A3 floor receivers geometrically at the frozen NHT pixel centers."""

from typing import Any

import numpy as np
from s1_floor_irradiance import REGIONS as A2_REGIONS
from s1_floor_ratio import EDITED

APRON_M = 2.0
# Same nominal posts as the court visualization's player_placement shot.
POST_RADIUS_M = 0.04
REGIONS = (
    A2_REGIONS[0],
    "nominal_net",
    "nominal_post",
    *A2_REGIONS[3:],
    "outside_play_and_apron",
)


def net_and_posts(
    center: np.ndarray, rays: np.ndarray, floor_z: np.ndarray, net: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect each camera-to-floor segment with the net and closed cylinders."""
    height, post_x = net["post_height_m"], net["post_x_m"]
    net_z = np.zeros_like(floor_z)
    np.divide(-center[1], rays[..., 1], out=net_z, where=rays[..., 1] != 0)
    on_net = center + net_z[..., None] * rays
    net_hit = (
        (net_z > 0)
        & (net_z < floor_z)
        & (np.abs(on_net[..., 0]) <= post_x)
        & (on_net[..., 2] >= 0)
        & (on_net[..., 2] <= height)
    )

    top_z = np.zeros_like(floor_z)
    np.divide(height - center[2], rays[..., 2], out=top_z, where=rays[..., 2] != 0)
    start = np.maximum(top_z, 0)
    horizontal = rays[..., :2]
    speed_squared = (horizontal**2).sum(axis=-1)
    post_hit = np.zeros_like(net_hit)
    for x in (-post_x, post_x):
        offset = center[:2] - [x, 0]
        nearest = np.zeros_like(floor_z)
        np.divide(
            -(horizontal @ offset), speed_squared, out=nearest, where=speed_squared > 0
        )
        nearest = np.clip(nearest, start, floor_z)
        radial_squared = ((offset + nearest[..., None] * horizontal) ** 2).sum(axis=-1)
        post_hit |= (
            (floor_z > 0) & (floor_z >= start) & (radial_squared <= POST_RADIUS_M**2)
        )
    return net_hit, post_hit


def floor_geometry(
    camera: dict[str, Any], receiver: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return court XY, projected areas (1 play, 2 apron, 3 outer), and A3 regions."""
    rotation = np.asarray(camera["R_w2c"])
    center_nht = -rotation.T @ np.asarray(camera["t_w2c"])
    court_from_nht = np.linalg.inv(receiver["nht_from_reference_court"])
    to_court = court_from_nht[:3, :3]
    center = center_nht @ to_court.T + court_from_nht[:3, 3]
    if center[2] <= 0:
        raise ValueError("The frozen court camera must be above the floor")
    y, x = np.mgrid[: camera["height"], : camera["width"]]
    pixels = np.stack((x + 0.5, y + 0.5, np.ones_like(x)), axis=-1)
    rays = pixels @ (np.linalg.inv(camera["K"]).T @ rotation @ to_court.T)
    floor_z = np.zeros_like(rays[..., 2])
    np.divide(-center[2], rays[..., 2], out=floor_z, where=rays[..., 2] != 0)
    xy = center[:2] + floor_z[..., None] * rays[..., :2]
    outside_lines = np.maximum(np.abs(xy) - receiver["playable_half_extent_m"], 0)
    distance = np.linalg.norm(outside_lines, axis=-1)
    low, high = receiver["ground_clip_m"]
    in_ground_clip = ((low <= xy) & (xy <= high)).all(-1)
    candidate = (floor_z > 0) & (distance <= APRON_M)
    areas = np.zeros(floor_z.shape, dtype=np.uint8)
    areas[(floor_z > 0) & in_ground_clip] = 3
    areas[candidate] = 2
    areas[candidate & (distance == 0)] = 1
    net_hit, post_hit = net_and_posts(center, rays, floor_z, receiver["net"])
    tags = np.zeros_like(areas)
    tags[areas == 3] = REGIONS.index("outside_play_and_apron")
    tags[candidate] = EDITED
    tags[candidate & net_hit] = REGIONS.index("nominal_net")
    tags[candidate & post_hit] = REGIONS.index("nominal_post")
    return xy, areas, tags


def receiver_rows(
    xy: np.ndarray,
    selected: np.ndarray,
    receiver: dict[str, Any],
    a2: Any = None,
) -> dict[str, np.ndarray]:
    """Map selected image indices to saved A2 values or a new floor point."""
    indices = np.flatnonzero(selected)
    nht_from_court = np.asarray(receiver["nht_from_reference_court"])
    points = xy[selected] @ nht_from_court[:3, :2].T + nht_from_court[:3, 3]
    points = points.astype(np.float32)
    a2_row = np.full(len(indices), -1, dtype=np.int32)
    if a2 is not None:
        original = a2["regions"].ravel() == EDITED
        reused = original[indices]
        a2_row[reused] = np.cumsum(original, dtype=np.int32)[indices[reused]] - 1
        if not np.array_equal(points[reused], a2["points_nht"][a2_row[reused]]):
            raise ValueError("A3 and saved A2 must evaluate the same floor points")
    return {"indices": indices, "a2_row": a2_row, "points_nht": points[a2_row < 0]}
