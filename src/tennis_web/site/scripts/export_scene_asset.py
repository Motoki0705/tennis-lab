"""Export one V6 SceneResult window as the public site's 3D asset.

The site draws each placed body only as a sparse cloud of SMPL vertex
positions, never the body model's mesh faces, parameters or files, together
with the triangulated ball trajectory.  The vertices of the face (eyes, nose,
mouth, cheeks, chin, forehead) are removed before sampling: the public page
shows the players' motion, not their faces.  The output is a little-endian binary payload
and a JSON descriptor that records the layout and the pinned inputs.  The
command is in src/tennis_web/site/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.tennis_scene.ball_event_labels import EVENT_CLASSES_V4
from src.tennis_scene.installation_assets import THIRD_PARTY_ASSETS
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
    smpl_vertices_to_court,
)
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

if TYPE_CHECKING:
    from numpy.typing import NDArray

SCHEMA = "tennis_web_site_scene_v1"
V6_MANIFEST_SHA256 = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
V6_BENCHMARK_ID = "meiji_4cam/multiview-v6"
JOINT_REGRESSOR_SHA256 = SMPL_ASSET_SOURCES["smpl_neutral_joint_regressor"].sha256
# The SMPL+H neutral model (SMPL mesh topology) the pipeline already reads for faces; the
# export reads only its rest template and skinning weights to find the face vertices.
(BODY_MODEL_SHA256,) = (a.sha256 for a in THIRD_PARTY_ASSETS if a.name == "smpl_faces")
SMPL_VERTEX_COUNT = 6890
HEAD_JOINT = 15  # SMPL kinematic tree: 12 neck, 15 head
FACE_FORWARD_M = 0.01
PAYLOAD_NAME = "rally.bin"
DESCRIPTOR_NAME = "rally.json"
ATTRIBUTION_NAME = "ATTRIBUTION.txt"
BODY_LICENSE = "CC-BY-4.0"
_INT16_MM_LIMIT = 32767


PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_web.export_site_scene",
    fields=(
        BoundaryPathField(
            "v6_root",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "joint_regressor",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "body_model",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "out_dir",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ExportConfig:
    """The clip window and sampling the asset is built from."""

    clip_id: str
    start_frame: int
    end_frame: int
    stride: int
    points_per_body: int

    def __post_init__(self) -> None:
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError(
                f"Invalid frame window [{self.start_frame}, {self.end_frame})."
            )
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}.")
        if self.points_per_body < 1:
            raise ValueError(
                f"points_per_body must be >= 1, got {self.points_per_body}."
            )


# The rally the site shows: four players placed in every frame and seven shots.
DEFAULT_CONFIG = ExportConfig(
    clip_id="video_000/clip_002",
    start_frame=855,
    end_frame=1275,
    stride=2,
    points_per_body=512,
)


@dataclass(frozen=True, slots=True)
class SceneWindow:
    """The SceneResult columns the export reads, already sliced to the window."""

    fps: float
    smpl_vertices_local: NDArray[np.float32]
    smpl_global_orient: NDArray[np.float32]
    player_position: NDArray[np.float32]
    player_yaw: NDArray[np.float32]
    player_smpl_valid: NDArray[np.bool_]
    ball_3d: NDArray[np.float32]
    ball_3d_valid: NDArray[np.bool_]
    ball_event_frame: NDArray[np.int32]
    ball_event_kind: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class SceneAsset:
    payload: bytes
    descriptor: dict[str, Any]
    attribution: str


def face_vertex_ids(
    v_template: NDArray[np.floating],
    skinning_weights: NDArray[np.floating],
    joint_regressor: NDArray[np.floating],
) -> NDArray[np.int64]:
    """SMPL vertices of the face, defined on the rest template.

    The head part is the vertices whose largest skinning weight belongs to the head
    joint (SMPL joint 15). The rest template faces +z, so the face (eyes, nose, mouth,
    cheeks, chin, forehead) is the head vertices more than FACE_FORWARD_M in front of
    the head joint; the ears, the back and the top of the head stay behind that plane
    and keep the head's outline. With the pinned SMPL+H neutral model and joint
    regressor this is 686 of the 1,203 head vertices, including the nose tip (332) and
    both eyes (2800, 6260); the ears (583, 4071) stay. Those landmark numbers are the
    SMPL keypoint vertices of the smplx package (smplx/vertex_ids.py, "smplh").
    """
    if v_template.shape != (SMPL_VERTEX_COUNT, 3):
        raise ValueError(f"v_template must be (6890, 3), got {v_template.shape}.")
    if skinning_weights.shape[0] != SMPL_VERTEX_COUNT or joint_regressor.shape[1] != (
        SMPL_VERTEX_COUNT
    ):
        raise ValueError(
            "skinning weights and joint regressor must cover the 6890 SMPL vertices, "
            f"got {skinning_weights.shape} and {joint_regressor.shape}."
        )
    head = np.flatnonzero(skinning_weights.argmax(axis=1) == HEAD_JOINT)
    head_joint = joint_regressor[HEAD_JOINT].astype(np.float64) @ v_template
    in_front = v_template[head, 2] > head_joint[2] + FACE_FORWARD_M
    return head[in_front].astype(np.int64)


def load_body_model(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The rest template and skinning weights of the pinned SMPL+H neutral model."""
    with np.load(path, allow_pickle=False) as model:
        return (
            np.asarray(model["v_template"], np.float64),
            np.asarray(model["weights"], np.float64),
        )


def farthest_point_indices(
    points: NDArray[np.float32], count: int
) -> NDArray[np.int64]:
    """Pick ``count`` evenly spread points, starting from the one nearest the centroid."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}.")
    if not 1 <= count <= len(points):
        raise ValueError(f"Cannot pick {count} of {len(points)} points.")
    pts = points.astype(np.float64)
    first = int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
    chosen: NDArray[np.int64] = np.empty(count, dtype=np.int64)
    chosen[0] = first
    distance = np.linalg.norm(pts - pts[first], axis=1)
    for i in range(1, count):
        chosen[i] = int(np.argmax(distance))
        distance = np.minimum(distance, np.linalg.norm(pts - pts[chosen[i]], axis=1))
    return chosen


def _to_millimeters(name: str, values_m: NDArray[np.float32]) -> NDArray[np.int16]:
    if not np.all(np.isfinite(values_m)):
        raise ValueError(f"{name} has non-finite values.")
    mm = np.rint(values_m.astype(np.float64) * 1000.0)
    if np.abs(mm).max() > _INT16_MM_LIMIT:
        raise ValueError(
            f"{name} exceeds the int16 millimeter range (|value| <= 32.767 m)."
        )
    return mm.astype("<i2")


def _require_all(
    name: str, valid: NDArray[np.bool_], source_frames: NDArray[np.int64]
) -> None:
    """Refuse a window with gaps; the site animates every frame it receives."""
    missing = np.argwhere(~valid)
    if len(missing):
        frames = sorted({int(source_frames[row[-1]]) for row in missing})
        raise ValueError(
            f"{name} is invalid at source frames {frames[:10]} (total {len(frames)})."
        )


def attribution_text(
    config: ExportConfig, source_vertices: int, face_vertices: int, fps: float
) -> str:
    """CC BY 4.0 notice for the body points: credit, license links and changes."""
    return f"""Tennis Lab - rally reconstruction ({PAYLOAD_NAME}, {DESCRIPTOR_NAME})

The player bodies in {PAYLOAD_NAME} are adapted from SMPL-X Body and SMPL Body,
courtesy of the Max Planck Institute for Intelligent Systems, and are shared
under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
SMPL-X Body License: https://smpl-x.is.tue.mpg.de/bodylicense.html
SMPL Body License: https://smpl.is.tue.mpg.de/bodylicense.html
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

Changes: each body was estimated from match video as an SMPL-X body (GVHMR),
converted to the SMPL vertex layout and placed on the tennis court. Of its
{source_vertices:,} vertices, the {face_vertices} of the face (eyes, nose, mouth, cheeks, chin and
forehead) are removed, and of the rest only the positions of {config.points_per_body} (farthest-point
sampling) are kept, in one of every {config.stride} video frames ({fps:.2f} fps), rounded to
millimetres.
Mesh faces, model parameters and model files are not included.

The Max Planck Institute for Intelligent Systems does not endorse this site
or this use of the bodies.
"""


def build_asset(
    window: SceneWindow,
    joint_regressor: NDArray[np.float32],
    config: ExportConfig,
    source: dict[str, Any],
    face_vertices: NDArray[np.int64],
) -> SceneAsset:
    """Place the window's bodies on the court and pack points, ball and events.

    ``face_vertices`` are removed before sampling, so none of them reaches the payload.
    """
    frames: NDArray[np.int64] = np.arange(0, window.player_yaw.shape[1], config.stride)
    source_frames: NDArray[np.int64] = frames + config.start_frame
    _require_all(
        "player_smpl_valid", window.player_smpl_valid[:, frames], source_frames
    )
    _require_all("ball_3d_valid", window.ball_3d_valid[frames], source_frames)

    verts_court = smpl_vertices_to_court(
        window.smpl_vertices_local[:, frames],
        window.smpl_global_orient[:, frames],
        window.player_position[:, frames],
        window.player_yaw[:, frames],
        joint_regressor,
    )
    vertex_count = window.smpl_vertices_local.shape[2]
    face = np.unique(face_vertices)
    if len(face) != len(face_vertices) or (
        len(face) and not 0 <= face[0] <= face[-1] < vertex_count
    ):
        raise ValueError(
            f"face_vertices must be distinct vertex ids below {vertex_count}."
        )
    kept = np.setdiff1d(np.arange(vertex_count), face)
    picked = kept[
        farthest_point_indices(
            window.smpl_vertices_local[0, 0, kept], config.points_per_body
        )
    ]
    # Frame-major so each frame's points are one contiguous block.
    body = _to_millimeters(
        "body_positions", verts_court[:, :, picked].transpose(1, 0, 2, 3)
    )
    ball = _to_millimeters("ball_positions", window.ball_3d[frames])
    body_bytes = np.ascontiguousarray(body).tobytes()
    ball_bytes = np.ascontiguousarray(ball).tobytes()
    payload = body_bytes + ball_bytes

    frame_count, player_count = len(frames), window.player_yaw.shape[0]
    events = []
    for frame, kind in zip(
        window.ball_event_frame.tolist(), window.ball_event_kind.tolist(), strict=True
    ):
        if not 0 <= frame <= int(frames[-1]):
            continue
        position = window.ball_3d[frame].astype(np.float64)
        events.append(
            {
                "frame": round(frame / config.stride, 4),
                "kind": EVENT_CLASSES_V4[kind],
                "position_m": [round(float(v), 4) for v in position],
            }
        )

    descriptor: dict[str, Any] = {
        "schema": SCHEMA,
        "fps": window.fps / config.stride,
        "frame_count": frame_count,
        "player_count": player_count,
        "points_per_body": config.points_per_body,
        "coordinates": "court metres scaled to millimetres: origin at the net centre, "
        "+x across the court, +y along it, +z up",
        "body_representation": "farthest-point sample of placed SMPL vertex positions "
        "outside the face; no mesh faces, model parameters or model files",
        "body_vertices": {
            "kept": [int(i) for i in picked],
            "face_removed": [int(i) for i in face],
            "face_rule": f"head vertices (largest skinning weight on SMPL joint "
            f"{HEAD_JOINT}) more than {FACE_FORWARD_M} m in front of the head joint "
            "in the rest template",
        },
        "layout": [
            {
                "name": "body_positions",
                "dtype": "int16",
                "unit": "mm",
                "shape": [frame_count, player_count, config.points_per_body, 3],
                "byte_offset": 0,
            },
            {
                "name": "ball_positions",
                "dtype": "int16",
                "unit": "mm",
                "shape": [frame_count, 3],
                "byte_offset": len(body_bytes),
            },
        ],
        "events": events,
        "payload": {
            "file": PAYLOAD_NAME,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "license": {"body_points": BODY_LICENSE, "attribution": ATTRIBUTION_NAME},
        "source": source,
        "config": asdict(config),
    }
    attribution = attribution_text(
        config, vertex_count, len(face), window.fps / config.stride
    )
    return SceneAsset(payload=payload, descriptor=descriptor, attribution=attribution)


def _manifest_clip(v6_root: Path, clip_id: str) -> tuple[dict[str, Any], str]:
    manifest_path = v6_root / "manifest.json"
    digest = dual_sha256(manifest_path)
    if digest != V6_MANIFEST_SHA256:
        raise ValueError(
            f"V6 manifest SHA-256 {digest} != pinned {V6_MANIFEST_SHA256}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("benchmark_id") != V6_BENCHMARK_ID:
        raise ValueError(f"Unexpected benchmark_id {manifest.get('benchmark_id')!r}.")
    matches = [clip for clip in manifest["clips"] if clip["clip_id"] == clip_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one V6 clip {clip_id!r}, found {len(matches)}.")
    return matches[0], digest


def _verified(v6_root: Path, record: dict[str, str]) -> tuple[Path, str]:
    path = v6_root / record["path"]
    digest = dual_sha256(path)
    if digest != record["sha256"]:
        raise ValueError(
            f"{record['path']} SHA-256 {digest} != manifest {record['sha256']}."
        )
    return path, digest


def load_window(
    v6_root: Path, config: ExportConfig
) -> tuple[SceneWindow, dict[str, Any]]:
    """Read the pinned clip, verify every input digest, and slice the window."""
    from src.tennis_scene.archive import load_scene_result

    clip, manifest_digest = _manifest_clip(v6_root, config.clip_id)
    scene_path, scene_digest = _verified(v6_root, clip["exports"]["scene/scene"])
    _, metadata_digest = _verified(v6_root, clip["exports"]["scene/metadata"])
    scene = load_scene_result(scene_path)
    if config.end_frame > scene.num_frames:
        raise ValueError(
            f"end_frame {config.end_frame} exceeds {scene.num_frames} frames."
        )
    window = slice(config.start_frame, config.end_frame)
    required = {
        "smpl_vertices_local": scene.smpl_vertices_local,
        "smpl_global_orient": scene.smpl_global_orient,
        "player_smpl_valid": scene.player_smpl_valid,
        "ball_3d": scene.ball_3d,
        "ball_3d_valid": scene.ball_3d_valid,
        "ball_event_frame": scene.ball_event_frame,
        "ball_event_kind": scene.ball_event_kind,
    }
    absent = [name for name, value in required.items() if value is None]
    if absent:
        raise ValueError(f"Scene lacks required arrays: {absent}.")
    events = np.asarray(scene.ball_event_frame) - config.start_frame
    data = SceneWindow(
        fps=float(scene.fps),
        smpl_vertices_local=np.asarray(scene.smpl_vertices_local)[:, window],
        smpl_global_orient=np.asarray(scene.smpl_global_orient)[:, window],
        player_position=scene.player_position[:, window],
        player_yaw=scene.player_yaw[:, window],
        player_smpl_valid=np.asarray(scene.player_smpl_valid)[:, window],
        ball_3d=np.asarray(scene.ball_3d)[window],
        ball_3d_valid=np.asarray(scene.ball_3d_valid)[window],
        ball_event_frame=events.astype(np.int32),
        ball_event_kind=np.asarray(scene.ball_event_kind),
    )
    source = {
        "benchmark_id": V6_BENCHMARK_ID,
        "manifest_sha256": manifest_digest,
        "clip_id": config.clip_id,
        "scene_npz": clip["exports"]["scene/scene"]["path"],
        "scene_npz_sha256": scene_digest,
        "scene_metadata_sha256": metadata_digest,
        "source_fps": float(scene.fps),
        "joint_regressor_sha256": JOINT_REGRESSOR_SHA256,
        "body_model_sha256": BODY_MODEL_SHA256,
    }
    return data, source


def write_asset(asset: SceneAsset, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write the payload, its descriptor and the attribution side by side."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_path = out_dir / PAYLOAD_NAME
    descriptor_path = out_dir / DESCRIPTOR_NAME
    payload_path.write_bytes(asset.payload)
    descriptor_path.write_text(
        json.dumps(asset.descriptor, indent=2) + "\n", encoding="utf-8"
    )
    attribution_path = out_dir / ATTRIBUTION_NAME
    attribution_path.write_text(asset.attribution, encoding="utf-8")
    return payload_path, descriptor_path, attribution_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--v6-root", type=Path, required=True, help="Absolute path")
    parser.add_argument(
        "--joint-regressor", type=Path, required=True, help="Absolute path"
    )
    parser.add_argument(
        "--body-model",
        type=Path,
        required=True,
        help="Absolute path to the SMPL+H neutral model.npz (face vertices only)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Absolute path; the site reads src/tennis_web/site/public/scene",
    )
    parser.add_argument("--clip", default=DEFAULT_CONFIG.clip_id)
    parser.add_argument("--start-frame", type=int, default=DEFAULT_CONFIG.start_frame)
    parser.add_argument("--end-frame", type=int, default=DEFAULT_CONFIG.end_frame)
    parser.add_argument("--stride", type=int, default=DEFAULT_CONFIG.stride)
    parser.add_argument(
        "--points-per-body", type=int, default=DEFAULT_CONFIG.points_per_body
    )
    args = parser.parse_args(argv)
    raw = {
        "v6_root": args.v6_root,
        "joint_regressor": args.joint_regressor,
        "body_model": args.body_model,
        "out_dir": args.out_dir,
    }
    if not all(path.is_absolute() for path in raw.values()):
        parser.error(
            "--v6-root, --joint-regressor, --body-model and --out-dir must be absolute"
        )
    v6_root = args.v6_root.resolve()
    regressor = args.joint_regressor.resolve()
    body_model = args.body_model.resolve()
    out_dir = args.out_dir.resolve()
    roots = RuntimePathRoots(
        project_root=out_dir,
        data_root=v6_root,
        checkpoint_root=Path(os.path.commonpath([regressor.parent, body_model.parent])),
        artifact_root=out_dir,
        output_root=out_dir,
        cache_root=out_dir,
        external_asset_root=out_dir,
    )
    paths = PATH_BOUNDARY.validate(
        {
            "v6_root": v6_root,
            "joint_regressor": regressor,
            "body_model": body_model,
            "out_dir": out_dir,
        },
        resolver=PathResolver(roots),
    )

    config = ExportConfig(
        clip_id=args.clip,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        stride=args.stride,
        points_per_body=args.points_per_body,
    )
    regressor_path = paths.declared("joint_regressor").path
    regressor_digest = dual_sha256(regressor_path)
    if regressor_digest != JOINT_REGRESSOR_SHA256:
        raise ValueError(
            f"Joint regressor SHA-256 {regressor_digest} != {JOINT_REGRESSOR_SHA256}."
        )
    body_model_path = paths.declared("body_model").path
    body_model_digest = dual_sha256(body_model_path)
    if body_model_digest != BODY_MODEL_SHA256:
        raise ValueError(
            f"Body model SHA-256 {body_model_digest} != {BODY_MODEL_SHA256}."
        )
    joint_regressor = load_smpl_joint_regressor(regressor_path)
    face = face_vertex_ids(*load_body_model(body_model_path), joint_regressor)
    window, source = load_window(paths.declared("v6_root").path, config)
    asset = build_asset(window, joint_regressor, config, source, face)
    payload_path, descriptor_path, attribution_path = write_asset(
        asset, paths.declared("out_dir").path
    )
    print(f"{payload_path} {asset.descriptor['payload']['bytes']} bytes")
    print(f"{descriptor_path} sha256 {asset.descriptor['payload']['sha256']}")
    print(f"{attribution_path} {BODY_LICENSE} notice")


if __name__ == "__main__":
    main()
