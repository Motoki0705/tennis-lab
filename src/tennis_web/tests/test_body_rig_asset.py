"""The figure of the match page's 3D stage: how it is made from a body model, and the shipped file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.tennis_scene.installation_assets import THIRD_PARTY_ASSETS
from src.tennis_web.frontend.scripts.export_body_rig import (
    BodyRig,
    OutfitCuts,
    _verified,
    attribution_text,
    body_weights,
    pack,
    relaxed_hands,
    shod,
    smoothed,
    top_influences,
    tread_line,
)
from src.utils.paths import PROJECT_ROOT

pytestmark = pytest.mark.unit

BODY = PROJECT_ROOT / "src/tennis_web/frontend/public/body"
SMPLX_JOINTS = 55
LEFT_WRIST, RIGHT_WRIST, HEAD = 20, 21, 15
LEFT_INDEX, RIGHT_INDEX = (25, 26, 27), (40, 41, 42)
# SMPL keypoint vertices of the smplx package (smplx/vertex_ids.py, "smplh").
NOSE, LEFT_EYE, RIGHT_EYE = 332, 2800, 6260


def test_only_the_fingers_take_the_mean_hand_pose_around_their_own_joints() -> None:
    # One vertex on every joint, so each vertex shows where its joint went.
    template = np.random.default_rng(3).uniform(-1, 1, size=(SMPLX_JOINTS, 3))
    parents: NDArray[np.int64] = np.zeros(SMPLX_JOINTS, np.int64)
    parents[list(LEFT_INDEX)] = (LEFT_WRIST, 25, 26)
    parents[list(RIGHT_INDEX)] = (RIGHT_WRIST, 40, 41)
    left: NDArray[np.float64] = np.zeros((15, 3))
    left[0] = (0, 0, np.pi / 2)
    model = {
        "weights": np.eye(SMPLX_JOINTS),
        "J_regressor": np.eye(SMPLX_JOINTS),
        "kintree_table": np.stack([parents, np.arange(SMPLX_JOINTS)]),
        "hands_meanl": left.reshape(-1),
        "hands_meanr": np.zeros(45),
    }
    posed = relaxed_hands(model, template)

    first, *further = LEFT_INDEX
    # A quarter turn about z at the first joint of the finger carries the rest of the finger along.
    turned = template[further] - template[first]
    expected = template[first] + np.stack([-turned[:, 1], turned[:, 0], turned[:, 2]], axis=1)
    np.testing.assert_allclose(posed[further], expected, atol=1e-12)
    others = np.setdiff1d(np.arange(SMPLX_JOINTS), further)
    np.testing.assert_allclose(posed[others], template[others], atol=1e-12)


def test_fingers_follow_the_wrists_and_the_jaw_and_eyes_the_head() -> None:
    weights: NDArray[np.float64] = np.zeros((4, SMPLX_JOINTS))
    weights[0, [LEFT_WRIST, 25, 39]] = (0.2, 0.5, 0.3)
    weights[1, [RIGHT_WRIST, 40, 54]] = (0.1, 0.6, 0.3)
    weights[2, [HEAD, 22, 23, 24]] = (0.4, 0.3, 0.2, 0.1)
    weights[3, [0, 3]] = (0.25, 0.75)
    merged = body_weights(weights)

    assert merged.shape == (4, 22)
    np.testing.assert_allclose(merged[[0, 1, 2], [LEFT_WRIST, RIGHT_WRIST, HEAD]], 1)
    np.testing.assert_allclose(merged[3, [0, 3]], (0.25, 0.75))
    np.testing.assert_allclose(merged.sum(1), 1)


def test_a_vertex_keeps_its_four_strongest_joints_with_weights_that_add_up() -> None:
    weights = np.array([[0.04, 0.5, 0.06, 0.3, 0.1], [0, 0, 1, 0, 0]])
    influences, rounded = top_influences(weights)

    # Without the weakest: 132.8, 79.7, 26.6 and 15.9 of 255. The three lost units go to the largest remainders.
    assert influences[0].tolist() == [1, 3, 4, 2]
    assert rounded.tolist() == [[133, 80, 26, 16], [255, 0, 0, 0]]
    assert influences[1, 0] == 2


def test_smoothing_moves_only_its_region_towards_the_neighbours() -> None:
    # A strip of two triangles: vertex 1 touches 0, 2 and 3.
    values = np.array([[0.0, 0, 0], [9, 9, 9], [3, 0, 0], [0, 3, 0], [5, 5, 5]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    region = np.array([False, True, False, False, False])
    result = smoothed(values, faces, region, 1)
    np.testing.assert_allclose(result[1], (1, 1, 0))
    np.testing.assert_array_equal(result[~region], values[~region])
    np.testing.assert_allclose(smoothed(values, faces, region, 5), result)


RINGS, ROUND = 18, 28
TOE_M, NOTCH_M = 0.13, 0.03


def _foot(middle_x: float) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """A closed foot of 26 cm along z with a cut between two toes, 14 cm high up to the shin."""
    theta = np.arange(1, RINGS) * np.pi / RINGS
    phi = np.arange(ROUND) * 2 * np.pi / ROUND
    x = 0.045 * np.outer(np.sin(theta), np.cos(phi))
    y = 0.07 * np.outer(np.sin(theta), np.sin(phi))
    z = 0.07 + 0.13 * np.outer(np.cos(theta), np.ones(ROUND))
    z = np.where((np.abs(x) < 0.008) & (z > TOE_M), z - NOTCH_M, z)
    rings = np.stack([x, y, z], axis=2).reshape(-1, 3)
    vertices = np.concatenate([rings, [[0, 0, 0.2 - NOTCH_M], [0, 0, -0.06]]])
    tip, heel = len(rings), len(rings) + 1

    def at(ring: int, step: int) -> int:
        return ring * ROUND + step % ROUND

    faces = [[tip, at(0, i), at(0, i + 1)] for i in range(ROUND)]
    faces += [[heel, at(RINGS - 2, i + 1), at(RINGS - 2, i)] for i in range(ROUND)]
    for ring in range(RINGS - 2):
        for i in range(ROUND):
            a, b, c, d = at(ring, i), at(ring, i + 1), at(ring + 1, i), at(ring + 1, i + 1)
            faces += [[a, c, b], [b, c, d]]
    return vertices + (middle_x, 0, 0), np.array(faces, np.int64)


def test_a_shoe_closes_the_gap_between_the_toes_and_leaves_the_leg_alone() -> None:
    (left, faces), (right, _) = _foot(0.1), _foot(-0.1)
    vertices = np.concatenate([left, right])
    edge = 0.045
    result = shod(
        vertices, np.concatenate([faces, faces + len(left)]), vertices[:, 1] < edge, vertices[:, 2] > TOE_M, edge
    )

    np.testing.assert_array_equal(result[vertices[:, 1] >= edge], vertices[vertices[:, 1] >= edge])
    away = np.abs(left[:, 0] - 0.1)
    toes = (left[:, 2] > TOE_M - NOTCH_M) & (left[:, 1] < 0)
    cut, beside = toes & (away < 0.008), toes & (away > 0.008) & (away < 0.02)
    shoe = result[: len(left)]
    # The cut ends 2.4 cm behind the toes next to it; the shoe's tip is one round line.
    assert left[beside, 2].max() - left[cut, 2].max() == pytest.approx(0.024, abs=1e-3)
    assert shoe[cut, 2].max() >= shoe[beside, 2].max()
    # It keeps the size of the foot: no vertex leaves the foot's convex outline by more than the toe box.
    planes = ConvexHull(left).equations
    assert (shoe @ planes[:, :3].T + planes[:, 3]).max() < 0.03
    # The right shoe is the left one in a mirror.
    np.testing.assert_allclose(result[len(left) :] + (0.1, 0, 0), shoe - (0.1, 0, 0), atol=1e-12)


def test_the_tread_line_touches_the_heel_and_the_ball_of_the_foot() -> None:
    # Heel at z = -0.06, ball at z = 0.12 and 9 mm higher; the arch and the toes are off the ground.
    points = np.array([[0, -1.0, -0.06], [0, -0.9, 0.0], [0, -0.97, 0.05], [0, -0.991, 0.12], [0, -0.98, 0.2], [0, -5, 0]])
    height, slope = tread_line(points, np.array([True, True, True, True, True, False]))
    assert slope == pytest.approx(0.05)
    assert height == pytest.approx(-0.997)


def _rig(vertices: NDArray[np.float64]) -> BodyRig:
    count = len(vertices)
    influences: NDArray[np.int64] = np.tile(np.arange(4), (count, 1))
    weights: NDArray[np.int64] = np.tile([255, 0, 0, 0], (count, 1))
    return BodyRig(
        vertices=vertices,
        faces=np.array([[0, 1, 2]]),
        joints=np.arange(66, dtype=np.float64).reshape(22, 3) / 100,
        parents=np.arange(-1, 21, dtype=np.int32),
        influences=influences,
        weights=weights,
        pelvis_offset=np.array([0.001, -0.02, 0.003]),
        cuts=OutfitCuts(0.3, 0.12, -0.36, -0.68, -1.1, -1.2, -1.3, -0.05, 0.34),
    )


def test_the_descriptor_says_where_each_array_of_the_payload_is() -> None:
    vertices = np.array([[0.1, -0.2, 0.3], [1, 2, 3], [-1.23456, 0, 0]])
    payload, descriptor = pack(_rig(vertices), {"smplx_model_sha256": "0" * 64})

    arrays: dict[str, Any] = {}
    for entry in descriptor["layout"]:
        assert entry["byteOffset"] % 4 == 0  # WebGL reads the arrays in place
        count = int(np.prod(entry["shape"]))
        arrays[entry["name"]] = np.frombuffer(payload, entry["dtype"], count, entry["byteOffset"]).reshape(entry["shape"])
    np.testing.assert_allclose(arrays["position"] / descriptor["positionStepsPerM"], vertices, atol=5.1e-5)
    assert arrays["index"].tolist() == [[0, 1, 2]]
    assert arrays["skinIndex"].tolist() == [[0, 1, 2, 3]] * 3
    assert arrays["skinWeight"].tolist() == [[255, 0, 0, 0]] * 3
    assert descriptor["payload"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert descriptor["payload"]["bytes"] == len(payload)
    assert descriptor["outfit"]["sole"] == -1.3
    assert descriptor["joints"][1] == [0.03, 0.04, 0.05]

    with pytest.raises(ValueError, match="integer ranges"):
        pack(_rig(vertices * 2), {})


def test_an_unregistered_model_file_is_refused(tmp_path: Path) -> None:
    model = tmp_path / "SMPLX_NEUTRAL.npz"
    model.write_bytes(b"another model")
    digest = hashlib.sha256(b"another model").hexdigest()
    assert _verified(model, digest) == digest
    with pytest.raises(ValueError, match="is not the registered"):
        _verified(model, "0" * 64)


def test_the_shipped_figure_comes_from_the_registered_models_with_its_credit_and_without_a_face() -> None:
    descriptor = json.loads((BODY / "body.json").read_text(encoding="utf-8"))
    payload = (BODY / descriptor["payload"]["file"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == descriptor["payload"]["sha256"]
    registered = {asset.name: asset.sha256 for asset in THIRD_PARTY_ASSETS}
    assert descriptor["source"] == {
        "smplx_model_sha256": registered["body_model"],
        "smplx_to_smpl_sha256": SMPL_ASSET_SOURCES["smplx_to_smpl"].sha256,
        "smpl_joint_regressor_sha256": SMPL_ASSET_SOURCES["smpl_neutral_joint_regressor"].sha256,
        "smpl_faces_sha256": registered["smpl_faces"],
    }

    position, index = descriptor["layout"][:2]
    vertices = np.frombuffer(payload, position["dtype"], int(np.prod(position["shape"])), position["byteOffset"])
    vertices = vertices.reshape(position["shape"]) / descriptor["positionStepsPerM"]
    faces = np.frombuffer(payload, index["dtype"], int(np.prod(index["shape"])), index["byteOffset"]).reshape(index["shape"])
    notice = (BODY / descriptor["license"]["attribution"]).read_text(encoding="utf-8")
    assert notice == attribution_text(_rig(vertices), 686)
    assert "courtesy of the Max Planck\nInstitute for Intelligent Systems" in notice

    # Nose and eyes lie flat between their neighbours, so the figure looks like nobody.
    for feature in (NOSE, LEFT_EYE, RIGHT_EYE):
        around = np.setdiff1d(faces[(faces == feature).any(1)], [feature])
        assert np.linalg.norm(vertices[feature] - vertices[around].mean(0)) < 0.0015
