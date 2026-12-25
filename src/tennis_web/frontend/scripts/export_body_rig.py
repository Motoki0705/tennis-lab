"""Export the mannequin that the 3D views pose with ``body_motion.v1``.

The asset is one SMPL mesh of one fixed shape with its skeleton rig, which is an
"SMPL Body" in the terms of its license. Shape blendshapes, pose blendshapes,
joint regressors and model files are not written. The face is smoothed and the
body wears plain sportswear: the views show a player's motion on a figure that
looks like nobody.

    .venv/bin/python -m src.tennis_web.frontend.scripts.export_body_rig \
      --smplx-model "$PWD/ckpt/body_models/smplx/SMPLX_NEUTRAL.npz" \
      --gvhmr-directory "$PWD/ckpt/body_models/gvhmr" \
      --smplh-model "$PWD/ckpt/body_models/smplh/neutral/model.npz" \
      --out-dir "$PWD/src/tennis_web/frontend/public/body"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.tennis_scene.analytics.body_motion import BODY_JOINTS
from src.tennis_scene.installation_assets import THIRD_PARTY_ASSETS
from src.tennis_web.site.scripts.export_scene_asset import face_vertex_ids
from src.utils.body_kinematics import load_body_kinematics
from src.utils.checksum import dual_sha256
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.geometry.matrices import axis_angle_to_rotation_matrix

FORMAT = "tennis-web.body-rig.v1"
PAYLOAD_NAME = "body.bin"
DESCRIPTOR_NAME = "body.json"
ATTRIBUTION_NAME = "ATTRIBUTION.txt"
POSITION_STEPS_PER_M = 10_000
INFLUENCES = 4
# A lean adult: the mean body, one and a half deviations lighter. The same figure for every player.
SHAPE = (0.0, -1.5, -0.5, -0.4)
FACE_SMOOTHING_STEPS = 60
HEAD_SMOOTHING_STEPS = 12
CLOTH_SMOOTHING_STEPS = 10
TOE_SMOOTHING_STEPS = 300
# How far the clothes stand off the skin, in metres.
SHIRT_LIFT_M, SHORTS_LIFT_M, SHOE_LIFT_M = 0.008, 0.018, 0.012
# The shoe closes around the ankle over this height below its edge, and its sole is this thick.
SHOE_OPENING_M = 0.035
SOLE_M = 0.018
# How high the shoe stands over the toes.
TOE_BOX_M = 0.045
# How far apart the directions are that round the shoe, and how many of them there are.
SHOE_ROUNDING, SHOE_ROUNDING_RAYS = 0.35, 60
_PELVIS, _HIPS, _KNEES, _ANKLES, _TOES = 0, (1, 2), (4, 5), (7, 8), (10, 11)
_NECK, _HEAD, _SHOULDERS, _ELBOWS, _WRISTS = 12, 15, (16, 17), (18, 19), (20, 21)
# SMPL-X joints after the 22 of the body pose: jaw and eyes, then 15 per hand.
_FACE_JOINTS = slice(22, 25)
_FINGERS = (slice(25, 40), slice(40, 55))

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_web.export_body_rig",
    fields=(
        BoundaryPathField(
            "smplx_model", PathRole.CHECKPOINT, PathDirection.INPUT, PathKind.FILE, must_exist=True
        ),
        BoundaryPathField(
            "gvhmr_directory", PathRole.CHECKPOINT, PathDirection.INPUT, PathKind.DIRECTORY, must_exist=True
        ),
        BoundaryPathField(
            "smplh_model", PathRole.CHECKPOINT, PathDirection.INPUT, PathKind.FILE, must_exist=True
        ),
        BoundaryPathField(
            "out_dir", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY, allow_role_root=True
        ),
    ),
)


@dataclass(frozen=True)
class OutfitCuts:
    """Where the clothes end on the rest pose, in metres of the rig's frame; the views colour the figure by them."""

    sleeve: float  # |x| of the sleeve's edge on the stretched arm
    collar: float  # y at the front of the neck
    hem: float  # y of the shirt's lower edge
    shorts: float
    socks: float
    shoes: float
    sole: float  # y of the sole's upper edge below the origin
    pitch: float  # how far that edge rises per metre towards the toes
    hair: float  # y above the ears

    @classmethod
    def on(cls, joints: NDArray[np.float64], tread: tuple[float, float]) -> OutfitCuts:
        def height(pair: tuple[int, int]) -> float:
            return float(joints[list(pair), 1].mean())

        def across(pair: tuple[int, int]) -> float:
            return float(np.abs(joints[list(pair), 0]).mean())

        def between(start: float, end: float, share: float) -> float:
            return round(start + (end - start) * share, 4)

        return cls(
            sleeve=between(across(_SHOULDERS), across(_ELBOWS), 0.62),
            collar=between(float(joints[_NECK, 1]), float(joints[_HEAD, 1]), 0.1),
            hem=between(float(joints[_PELVIS, 1]), height(_HIPS), 0.1),
            shorts=between(height(_HIPS), height(_KNEES), 0.62),
            socks=between(height(_KNEES), height(_ANKLES), 0.72),
            shoes=between(height(_ANKLES), height(_KNEES), 0.02),
            sole=round(tread[0] + SOLE_M, 4),
            pitch=round(tread[1], 4),
            hair=between(float(joints[_HEAD, 1]), float(joints[_NECK, 1]), -0.4),
        )


@dataclass(frozen=True)
class BodyRig:
    """A rest mesh in SMPL's body frame: metres, +y up, +z the way the body faces, +x its left."""

    vertices: NDArray[np.float64]  # (V, 3)
    faces: NDArray[np.int64]  # (F, 3)
    joints: NDArray[np.float64]  # (22, 3)
    parents: NDArray[np.int32]  # (22,), -1 for the pelvis
    influences: NDArray[np.int64]  # (V, 4) joints
    weights: NDArray[np.int64]  # (V, 4) in 1/255, each row sums to 255
    pelvis_offset: NDArray[np.float64]  # (3,) from the stored root to the pelvis joint
    cuts: OutfitCuts


def shaped_template(model: Any, shape: Sequence[float]) -> NDArray[np.float64]:
    directions = np.asarray(model["shapedirs"][..., : len(shape)], np.float64)
    return np.asarray(model["v_template"], np.float64) + directions @ np.asarray(shape, np.float64)


def relaxed_hands(model: Any, template: NDArray[np.float64]) -> NDArray[np.float64]:
    """The body with SMPL-X's mean finger pose; the pipeline estimates no finger motion."""
    weights = np.asarray(model["weights"], np.float64)
    joints = np.asarray(model["J_regressor"], np.float64) @ template
    parents = np.asarray(model["kintree_table"])[0].astype(np.int32)
    rotations = np.tile(np.eye(3), (len(joints), 1, 1))
    for fingers, name in zip(_FINGERS, ("hands_meanl", "hands_meanr"), strict=True):
        rotations[fingers] = axis_angle_to_rotation_matrix(np.asarray(model[name], np.float64).reshape(15, 3))
    globals_, positions = rotations.copy(), joints.copy()
    for joint in range(1, len(joints)):
        parent = int(parents[joint])
        globals_[joint] = globals_[parent] @ rotations[joint]
        positions[joint] = positions[parent] + globals_[parent] @ (joints[joint] - joints[parent])
    posed = np.zeros_like(template)
    for joint in range(len(joints)):
        posed += weights[:, joint, None] * ((template - joints[joint]) @ globals_[joint].T + positions[joint])
    return posed


def body_weights(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Skinning weights of the 22 posed joints: fingers follow the wrists, the jaw and eyes the head."""
    merged = weights[:, :BODY_JOINTS].copy()
    merged[:, _HEAD] += weights[:, _FACE_JOINTS].sum(1)
    for wrist, fingers in zip(_WRISTS, _FINGERS, strict=True):
        merged[:, wrist] += weights[:, fingers].sum(1)
    return merged


def top_influences(weights: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The four strongest joints per vertex, with weights rounded so that each row sums to 255."""
    order = np.argsort(-weights, axis=1, kind="stable")[:, :INFLUENCES]
    kept = np.take_along_axis(weights, order, axis=1)
    kept = kept / kept.sum(1, keepdims=True) * 255
    rounded = np.floor(kept).astype(np.int64)
    # Give the units lost by rounding down to the largest remainders.
    ranks = np.argsort(np.argsort(-(kept - rounded), axis=1, kind="stable"), axis=1, kind="stable")
    rounded += ranks < (255 - rounded.sum(1, keepdims=True))
    return order, rounded


def smoothed(
    values: NDArray[np.float64], faces: NDArray[np.int64], region: NDArray[np.bool_], steps: int
) -> NDArray[np.float64]:
    """Give each vertex of the region the mean of its neighbours' values, ``steps`` times, with the rest fixed."""
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    both = np.concatenate([edges, edges[:, ::-1]])
    both = both[region[both[:, 0]]]
    counts = np.bincount(both[:, 0], minlength=len(values))
    result = values.copy()
    for _ in range(steps):
        sums = np.zeros_like(result)
        np.add.at(sums, both[:, 0], result[both[:, 1]])
        result[region] = sums[region] / counts[region, None]
    return result


def vertex_normals(vertices: NDArray[np.float64], faces: NDArray[np.int64]) -> NDArray[np.float64]:
    corners = vertices[faces]
    normals = np.zeros_like(vertices)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for corner in range(3):
        np.add.at(normals, faces[:, corner], cross)
    return np.asarray(normals / np.linalg.norm(normals, axis=1, keepdims=True))


def tread_line(vertices: NDArray[np.float64], shoes: NDArray[np.bool_]) -> tuple[float, float]:
    """The line under the heel and the ball of the feet, seen from the side: its height at z = 0 and its rise per metre."""
    z, y = vertices[shoes, 2], vertices[shoes, 1]
    back = z < z.min() + 0.35 * (z.max() - z.min())
    heel, ball = np.argmin(np.where(back, y, np.inf)), np.argmin(np.where(back, np.inf, y))
    slope = float((y[ball] - y[heel]) / (z[ball] - z[heel]))
    return float(y[heel] - slope * z[heel]), slope


def shod(
    vertices: NDArray[np.float64], faces: NDArray[np.int64], shoes: NDArray[np.bool_], toes: NDArray[np.bool_], edge: float
) -> NDArray[np.float64]:
    """Feet in shoes: the rounded convex hull of each foot, with a toe box, so that toes and arch disappear.

    The toes first melt together. Each vertex then moves away from the middle
    line of its foot, along its own direction, until it meets the rounded hull.
    """
    melted = smoothed(vertices, faces, toes, TOE_SMOOTHING_STEPS)
    result = vertices.copy()
    # A direction and its neighbours: their mean distance takes the edges off the hull.
    turns = np.random.default_rng(0).normal(size=(SHOE_ROUNDING_RAYS, 3))
    turns *= SHOE_ROUNDING / np.linalg.norm(turns, axis=1, keepdims=True)
    for side in (vertices[:, 0] > 0, vertices[:, 0] <= 0):
        foot = shoes & side
        points, tips = vertices[foot], vertices[toes & side]
        ground = points[:, 1].min()
        box = np.stack([tips[:, 0], np.full(len(tips), ground + TOE_BOX_M), tips[:, 2] - TOE_BOX_M / 3], axis=1)
        planes = ConvexHull(np.concatenate([points, box])).equations  # n . p + d <= 0 inside

        def middle(z: float, points: NDArray[np.float64] = points, ground: float = ground) -> NDArray[np.float64]:
            near = points[np.abs(points[:, 2] - z) < 0.015, 0]
            return np.array([(near.min() + near.max()) / 2, ground + TOE_BOX_M / 2, z])

        heel, ball = middle(points[:, 2].min() + 0.04), middle(melted[toes & side, 2].min() - 0.015)
        along = np.clip((melted[foot] - heel) @ (ball - heel) / np.sum((ball - heel) ** 2), 0.0, 1.0)
        starts = heel + along[:, None] * (ball - heel)
        rays = melted[foot] - starts
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        room = -(starts @ planes[:, :3].T + planes[:, 3])
        distances = np.zeros(len(points))
        for turn in turns:
            ray = rays + turn
            ahead = ray @ planes[:, :3].T / np.linalg.norm(ray, axis=1, keepdims=True)
            distances += np.where(ahead > 0, room / np.where(ahead > 0, ahead, 1.0), np.inf).min(1) / len(turns)
        share = np.clip((edge - points[:, 1]) / SHOE_OPENING_M, 0.0, 1.0)[:, None]
        result[foot] += (starts + rays * distances[:, None] - points) * share
    return result


def dressed(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
    face: NDArray[np.int64],
    head: NDArray[np.bool_],
    toes: NDArray[np.bool_],
    cuts: OutfitCuts,
) -> NDArray[np.float64]:
    """The body in a T-shirt, shorts and shoes, without features on its face, toes or head.

    Each piece is the skin under it, smoothed and lifted off the body; a shoe also fills the hollows of the foot.
    """
    x, y = np.abs(vertices[:, 0]), vertices[:, 1]
    shirt = (y > cuts.hem) & (y < cuts.collar) & (x < cuts.sleeve)
    shorts = (y <= cuts.hem) & (y > cuts.shorts)
    shoes = y < cuts.shoes
    is_face = np.isin(np.arange(len(vertices)), face)
    result = smoothed(vertices, faces, is_face, FACE_SMOOTHING_STEPS)
    result = smoothed(result, faces, head, HEAD_SMOOTHING_STEPS)
    result = smoothed(result, faces, shirt | shorts, CLOTH_SMOOTHING_STEPS)
    result = shod(result, faces, shoes, toes, cuts.shoes)
    # The shorts hang wider towards their edge.
    flare = np.clip((cuts.hem - y) / (cuts.hem - cuts.shorts), 0.0, 1.0)
    lift = np.select([shirt, shorts, shoes], [SHIRT_LIFT_M, SHIRT_LIFT_M + (SHORTS_LIFT_M - SHIRT_LIFT_M) * flare, SHOE_LIFT_M], 0.0)
    result += vertex_normals(result, faces) * lift[:, None]
    # The soles are flat and stand where the bare feet stood.
    height, slope = tread_line(vertices, shoes)
    result[shoes, 1] = np.maximum(result[shoes, 1], height + slope * result[shoes, 2])
    return result


def build_rig(
    model: Any,
    converter: NDArray[np.float64],
    regressor: NDArray[np.float64],
    faces: NDArray[np.int64],
    kinematics: dict[str, NDArray[Any]],
    face: NDArray[np.int64],
) -> BodyRig:
    template = shaped_template(model, SHAPE)
    vertices = converter @ relaxed_hands(model, template)
    if faces.min() < 0 or faces.max() != len(vertices) - 1:
        raise ValueError("Mesh faces and the converted vertices disagree")
    joints = (np.asarray(model["J_regressor"], np.float64) @ template)[:BODY_JOINTS]
    weights = body_weights(converter @ np.asarray(model["weights"], np.float64))
    influences, rounded = top_influences(weights)
    ankles = joints[list(_ANKLES), 1].mean()
    cuts = OutfitCuts.on(joints, tread_line(vertices, vertices[:, 1] < ankles))
    return BodyRig(
        vertices=dressed(vertices, faces, face, weights[:, _HEAD] > 0.5, weights[:, _TOES].sum(1) > 0.5, cuts),
        faces=faces,
        joints=joints,
        parents=np.asarray(kinematics["smplx_parents"], np.int32),
        influences=influences,
        weights=rounded,
        # SceneResult stores the SMPL regressor's root, the rig turns about the SMPL-X pelvis.
        pelvis_offset=np.asarray(kinematics["smplx_rest_joints"], np.float64)[_PELVIS]
        - regressor[_PELVIS] @ (converter @ np.asarray(model["v_template"], np.float64)),
        cuts=cuts,
    )


def pack(rig: BodyRig, source: dict[str, str]) -> tuple[bytes, dict[str, Any]]:
    """The little-endian payload and the descriptor that records its layout."""
    steps = np.rint(rig.vertices * POSITION_STEPS_PER_M)
    if np.abs(steps).max() > np.iinfo(np.int16).max or len(rig.vertices) > np.iinfo(np.uint16).max:
        raise ValueError("The rest body does not fit the asset's integer ranges")
    arrays: list[tuple[str, NDArray[Any]]] = [
        ("position", steps.astype("<i2")),
        ("index", rig.faces.astype("<u2")),
        ("skinIndex", rig.influences.astype(np.uint8)),
        ("skinWeight", rig.weights.astype(np.uint8)),
    ]
    payload, layout = b"", []
    for name, values in arrays:
        layout.append({"name": name, "dtype": values.dtype.name, "shape": list(values.shape), "byteOffset": len(payload)})
        payload += values.tobytes()
        payload += bytes(-len(payload) % 4)
    return payload, {
        "format": FORMAT,
        "frame": "metres, +y up, +z the way the body faces, +x its left",
        "positionStepsPerM": POSITION_STEPS_PER_M,
        "joints": [[round(float(value), 5) for value in joint] for joint in rig.joints],
        "parents": [int(parent) for parent in rig.parents],
        "pelvisOffset": [round(float(value), 5) for value in rig.pelvis_offset],
        "outfit": asdict(rig.cuts),
        "layout": layout,
        "payload": {"file": PAYLOAD_NAME, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        "license": {"spdx": "CC-BY-4.0", "attribution": ATTRIBUTION_NAME},
        "source": source,
    }


def attribution_text(rig: BodyRig, face_vertices: int) -> str:
    return f"""Tennis Lab - body figure ({PAYLOAD_NAME}, {DESCRIPTOR_NAME})

The figure is adapted from SMPL-X Body and SMPL Body, courtesy of the Max Planck
Institute for Intelligent Systems, and is shared under the Creative Commons
Attribution 4.0 International License (CC BY 4.0).
SMPL-X Body License: https://smpl-x.is.tue.mpg.de/bodylicense.html
SMPL Body License: https://smpl.is.tue.mpg.de/bodylicense.html
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

Changes: one lean SMPL-X body with relaxed hands was converted to the SMPL mesh
of {len(rig.vertices):,} vertices. The {face_vertices} vertices of the face were smoothed until no features
remain, and the head was smoothed too. The skin under the shirt and the shorts
was smoothed and moved outwards to look like clothes, and the feet took the
rounded shape of their convex hulls to look like shoes.
The rig keeps {BODY_JOINTS} joints: fingers follow the wrists, the jaw and eyes follow
the head, and each vertex keeps its {INFLUENCES} strongest weights. Positions are rounded
to 0.1 mm. The site colours the figure as sportswear and poses it with motion
estimated from match video.
Shape blendshapes, pose blendshapes, joint regressors and model files are not
included.

The Max Planck Institute for Intelligent Systems does not endorse this site
or this use of the body.
"""


def _verified(path: Path, sha256: str) -> str:
    digest = str(dual_sha256(path))
    if digest != sha256:
        raise ValueError(f"{path.name}: SHA-256 {digest} is not the registered {sha256}")
    return digest


def main(argv: Sequence[str] | None = None) -> None:
    import torch

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--smplx-model", type=Path, required=True, help="Absolute path")
    parser.add_argument("--gvhmr-directory", type=Path, required=True, help="Absolute path")
    parser.add_argument(
        "--smplh-model", type=Path, required=True, help="Absolute path; gives the SMPL mesh faces and the face region"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Absolute path")
    arguments: dict[str, Path] = vars(parser.parse_args(argv))
    if not all(path.is_absolute() for path in arguments.values()):
        parser.error("--smplx-model, --gvhmr-directory, --smplh-model and --out-dir must be absolute")
    given = {name: path.resolve() for name, path in arguments.items()}
    models = [given[name].parent for name in ("smplx_model", "gvhmr_directory", "smplh_model")]
    roots = RuntimePathRoots(
        project_root=given["out_dir"],
        data_root=given["out_dir"],
        checkpoint_root=Path(os.path.commonpath(models)),
        artifact_root=given["out_dir"],
        output_root=given["out_dir"],
        cache_root=given["out_dir"],
        external_asset_root=given["out_dir"],
    )
    paths = PATH_BOUNDARY.validate(given, resolver=PathResolver(roots))
    smplx_model, gvhmr_directory, smplh_model, out_dir = (
        paths.declared(name).path for name in ("smplx_model", "gvhmr_directory", "smplh_model", "out_dir")
    )
    registered = {asset.name: asset.sha256 for asset in THIRD_PARTY_ASSETS}
    converter_path = gvhmr_directory / "smplx2smpl_sparse.pt"
    regressor_path = gvhmr_directory / "smpl_neutral_J_regressor.pt"
    source = {
        "smplx_model_sha256": _verified(smplx_model, registered["body_model"]),
        "smplx_to_smpl_sha256": _verified(converter_path, SMPL_ASSET_SOURCES["smplx_to_smpl"].sha256),
        "smpl_joint_regressor_sha256": _verified(
            regressor_path, SMPL_ASSET_SOURCES["smpl_neutral_joint_regressor"].sha256
        ),
        "smpl_faces_sha256": _verified(smplh_model, registered["smpl_faces"]),
    }
    converter = torch.load(converter_path, map_location="cpu", weights_only=False).to_dense().double().numpy()
    regressor = np.asarray(torch.load(regressor_path, map_location="cpu", weights_only=False), np.float64)
    with np.load(smplh_model, allow_pickle=False) as smplh:
        faces = np.asarray(smplh["f"], np.int64)
        face = face_vertex_ids(np.asarray(smplh["v_template"]), np.asarray(smplh["weights"]), regressor)
    with np.load(smplx_model, allow_pickle=False) as model:
        rig = build_rig(model, converter, regressor, faces, load_body_kinematics(smplx_model), face)
    payload, descriptor = pack(rig, source)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / PAYLOAD_NAME).write_bytes(payload)
    (out_dir / DESCRIPTOR_NAME).write_text(json.dumps(descriptor, indent=1) + "\n", encoding="utf-8")
    (out_dir / ATTRIBUTION_NAME).write_text(attribution_text(rig, len(face)), encoding="utf-8")
    print(json.dumps({key: descriptor[key] for key in ("payload", "pelvisOffset", "outfit")}, indent=1))


if __name__ == "__main__":
    main()
