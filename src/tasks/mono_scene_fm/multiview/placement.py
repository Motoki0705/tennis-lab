"""CPU stage: place the recovered bodies on the triangulated joints, on cam0's clock.

The placement and its limits are those of match_001. Times without support stay
invalid. A 3D joint that lies off the 2D joint of any view is dropped, from the fit and
from the teacher. The other joints of that time stay. The report keeps the errors of
both stages and simple body checks, so that a bad clip can be found without watching
every video.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.pipeline.components.body.body_placement import SmplGeometry
from src.tennis_scene.pipeline.components.body.gvhmr import (
    GVHMROutput,
    RecoveredBody,
    RecoveredBodySegment,
)
from src.tennis_scene.pipeline.components.body.reconstruction import (
    BodyGeometryModel,
    PlacementTrace,
    reconstruct_player_bodies,
)
from src.tennis_scene.pipeline.components.body.types import BodyParameters
from src.tennis_scene.pipeline.components.people.triangulation import PlayerSkeleton
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    ObjectObservations,
    group_observations,
)
from src.utils.geometry.matrices import rotation_matrix_z
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from .disagreement import missed
from .people import Videos, configuration
from .players import PLAYERS, THRESHOLD, load_tracked
from .source import CAMERAS, FPS, SIZE

REPROJECTION_PX = 40.0  # torso limit of match_001 at 1920x1080
PLACEMENT = TemporalPlacementConfig()  # the values recorded with match_001
# COCO17 joint pairs, left then right.
BONES = dict(
    thigh=((11, 13), (12, 14)),
    shin=((13, 15), (14, 16)),
    upper_arm=((5, 7), (6, 8)),
    forearm=((7, 9), (8, 10)),
)


@dataclass(frozen=True)
class Located:
    raw: ObjectObservations
    grouped: GroupedObservations
    skeleton: PlayerSkeleton  # without the dropped joints
    dropped: NDArray[np.bool_]  # player, frame, joint
    body_camera: NDArray[np.int8]


def located(data: Arrays) -> Located:
    observed = data["observed"]
    # Every 2D joint that the triangulation could use has a say.
    dropped = np.stack([missed(data, p, THRESHOLD).any(0) for p in range(PLAYERS)])
    ids: NDArray[np.int64] = np.arange(PLAYERS, dtype=np.int64)
    raw = ObjectObservations(
        CAMERAS,
        SIZE,
        FPS,
        data["uv"],
        data["confidence"],
        observed,
        np.broadcast_to(ids, (len(CAMERAS), PLAYERS)).copy(),
        data["boxes"],
    )
    return Located(
        raw,
        group_observations(raw, np.where(observed, ids, -1), threshold=THRESHOLD),
        PlayerSkeleton(
            data["joints"],
            data["joint_valid"] & ~dropped,
            data["joint_reasons"],
            data["inliers"] & ~dropped[:, None],
            data["reprojection_px"],
        ),
        dropped,
        data["body_camera"],
    )


def rotations_at(
    values: NDArray[np.float32], samples: NDArray[np.int64], time: NDArray[np.float64]
) -> NDArray[np.float32]:
    """SO(3) interpolation of axis-angle triples inside the samples."""
    result: NDArray[np.float32] = np.empty((len(time), values.shape[1]), np.float32)
    for c in range(0, values.shape[1], 3):
        triple = Rotation.from_rotvec(values[:, c : c + 3])
        result[:, c : c + 3] = Slerp(samples, triple)(time).as_rotvec()
    return result


def on_reference_clock(
    segment: RecoveredBodySegment, time: NDArray[np.float64]
) -> RecoveredBodySegment | None:
    """``time``: the position in the body's own view at each frame of cam0."""
    samples = segment.source_frames
    frames = np.flatnonzero((time >= samples[0]) & (time <= samples[-1]))
    if len(frames) < 2:
        return None
    at, p = time[frames], segment.parameters

    def linear(values: NDArray[np.float32]) -> NDArray[np.float32]:
        columns = [np.interp(at, samples, column) for column in values.T]
        return np.stack(columns, -1).astype(np.float32)

    parameters = BodyParameters(
        rotations_at(p.body_pose, samples, at),
        rotations_at(p.global_orient, samples, at),
        linear(p.betas),
        linear(p.transl),
    )
    return RecoveredBodySegment(
        frames.astype(np.int64),
        parameters,
        min(segment.observed_samples, len(frames)),
    )


def recovered(
    data: Arrays, body_camera: NDArray[np.int8], view_frame: NDArray[np.float64]
) -> GVHMROutput:
    bodies = []
    for person in range(PLAYERS):
        camera = int(body_camera[person])
        segments: list[RecoveredBodySegment] = []
        while (key := f"{person}/{len(segments)}/") + "frames" in data:
            parameters = BodyParameters(
                *(
                    data[key + k]
                    for k in ("body_pose", "global_orient", "betas", "transl")
                )
            )
            segments.append(
                RecoveredBodySegment(
                    data[key + "frames"], parameters, int(data[key + "observed"])
                )
            )
        moved = (on_reference_clock(s, view_frame[camera]) for s in segments)
        bodies.append(
            RecoveredBody(
                person, CAMERAS[camera], tuple(s for s in moved if s is not None)
            )
        )
    return GVHMROutput(tuple(bodies))


def summary(values: NDArray[np.floating]) -> Row:
    if not values.size:
        return dict(count=0)
    q = np.asarray(np.percentile(values, [50, 90, 99])).tolist()
    return dict(count=int(values.size), median=q[0], p90=q[1], p99=q[2])


def body_checks(joints: NDArray[np.floating], valid: NDArray[np.bool_]) -> Row:
    """[T,17,3] metres. A standing player keeps an ankle a few centimetres up."""
    ankles = valid[:, 15:].all(1)
    low = joints[ankles, 15:, 2].min(1)
    result: Row = dict(
        ankle_height_m=dict(
            **summary(low),
            below_ground=float((low < 0).mean()) if low.size else None,
        ),
        bones={},
    )
    for name, sides in BONES.items():
        lengths = [
            np.linalg.norm(joints[:, a] - joints[:, b], axis=-1)[
                valid[:, a] & valid[:, b]
            ]
            for a, b in sides
        ]
        if not all(x.size for x in lengths):
            result["bones"][name] = None
            continue
        left, right = (float(np.median(x)) for x in lengths)
        spread = [float(np.percentile(x, 90) - np.percentile(x, 10)) for x in lengths]
        result["bones"][name] = dict(
            left_m=left,
            right_m=right,
            asymmetry=abs(left - right) / ((left + right) / 2),
            spread_m=max(spread),
        )
    return result


def body_joints(trace: PlacementTrace) -> NDArray[np.float64]:
    """COCO17 of the placed body at the trace frames, in court metres."""
    if trace.scale is None:
        return np.zeros((len(trace.frames), 17, 3))
    turn = rotation_matrix_z(trace.yaw_correction.astype(np.float32))
    result: NDArray[np.float64] = trace.hip_position[:, None] + trace.scale * np.einsum(
        "tij,tkj->tki", turn, trace.joints_local
    )
    return result


def check_player(
    view: Located,
    player: int,
    cameras: tuple[PinholeCamera, ...],
    trace: PlacementTrace,
    accepted: NDArray[np.bool_],
) -> Row:
    skeleton, frames = view.skeleton, trace.frames
    body = body_joints(trace)
    use = accepted[frames]
    triangulated, placed = {}, {}
    for v, camera in enumerate(cameras):
        inliers = skeleton.inliers[player, v]
        triangulated[camera.camera_id] = summary(
            skeleton.reprojection_px[player, v][inliers]
        )
        uv, front = camera.project(body)
        seen = view.grouped.visibility[player, v, frames] & front & use[:, None]
        error = np.linalg.norm(uv - view.grouped.uv_px[player, v, frames], axis=-1)
        placed[camera.camera_id] = summary(error[seen])
    fit = np.linalg.norm(body - trace.target_joints, axis=-1)
    reasons = trace.reasons[~trace.valid]
    return dict(
        body_camera=CAMERAS[view.body_camera[player]],
        scale=trace.scale,
        frames=dict(
            total=int(len(accepted)),
            triangulated=int(skeleton.valid[player].any(-1).sum()),
            body=len(frames),
            accepted=int(accepted.sum()),
        ),
        joints_dropped=int(view.dropped[player].sum()),
        joints_kept=int(skeleton.valid[player].sum()),
        rejected={str(r): int((reasons == r).sum()) for r in np.unique(reasons)},
        triangulation_px=triangulated,
        body_px=placed,
        body_to_joints_m=summary(
            fit[use & trace.valid][np.isfinite(fit[use & trace.valid])]
        ),
        joints=body_checks(skeleton.positions[player], skeleton.valid[player]),
        body=body_checks(body[use], np.ones((int(use.sum()), 17), bool)),
    )


def place(
    data: Arrays,
    bodies: Arrays,
    view_frame: NDArray[np.float64],
    cameras: tuple[PinholeCamera, ...],
    geometry: BodyGeometryModel,
) -> tuple[Arrays, Row]:
    view = located(data)
    traces: dict[int, PlacementTrace] = {}
    result = reconstruct_player_bodies(
        view.grouped,
        view.raw,
        view.skeleton,
        cameras,
        recovered(bodies, view.body_camera, view_frame),
        body=geometry,
        reprojection_px=REPROJECTION_PX,
        placement_config=PLACEMENT,
        trace_sink=lambda player, trace: traces.update({player: trace}),
    )
    if sorted(traces) != list(range(PLAYERS)):
        raise ValueError("A player has no recovered body")
    # A body may bridge a short gap. Where left and right are undecided it may not.
    accepted = result.smpl_valid & ~data["undecided"]
    scales = [traces[p].scale for p in range(PLAYERS)]
    arrays = dict(
        position=result.position,
        yaw=result.yaw,
        global_orient=result.global_orient,
        body_pose=result.body_pose,
        betas=result.betas,
        # A body that could not be placed has no valid frame. Its scale is unused.
        scale=np.array([1.0 if s is None else s for s in scales], np.float32),
        valid=accepted,
        joints=view.skeleton.positions,
        joint_valid=view.skeleton.valid,
        body_camera=view.body_camera,
        torso_error_px=result.mesh_reprojection_px,
    )
    report = [
        check_player(view, p, cameras, traces[p], accepted[p]) for p in range(PLAYERS)
    ]
    return arrays, dict(players=report)


def cpu_geometry(workspace: Path, external: Path, checkpoints: Path) -> SmplGeometry:
    people = configuration(workspace, external, checkpoints).people
    return SmplGeometry(replace(people, runtime=replace(people.runtime, device="cpu")))


def recorded(directory: Path, players_sha256: str) -> Mapping[str, str]:
    """Digest of each body file. All must come from this version of the players."""
    path = directory / "manifest.json"
    doc: dict[str, Any] = FileRef(path, file_sha256(path)).read_json()
    if doc["players_sha256"] != players_sha256:
        raise ValueError(f"{directory}: recovered from another version of the players")
    return {r["clip"]: r["sha256"] for r in doc["clips"]}


def build(
    videos: Videos,
    players: Path,
    bodies: Path,
    balls: Path,
    names: Sequence[str],
    geometry: BodyGeometryModel,
    output: Path,
) -> None:
    players_sha256 = file_sha256(players / "manifest.json")
    hashes = recorded(bodies, players_sha256)
    rows = []
    with publish(output) as pending:
        for name in names:
            path = FileRef(bodies / f"{name}.npz", hashes[name]).verify()
            with np.load(path, allow_pickle=False) as z:
                body = dict(z)
            with np.load(balls / f"{name}.npz", allow_pickle=False) as z:
                view_frame = z["view_frame"][0]
            tracked = load_tracked(players, name)
            arrays, report = place(
                tracked, body, view_frame, videos.cameras(name), geometry
            )
            file = pending / f"{name}.npz"
            np.savez(file, **arrays)
            rows.append(dict(clip=name, sha256=file_sha256(file), **report))
            print(name, [p["frames"] for p in report["players"]], flush=True)
        save_json(
            dict(
                videos_sha256=videos.sha256,
                players_sha256=players_sha256,
                bodies_sha256=file_sha256(bodies / "manifest.json"),
                balls_sha256=file_sha256(balls / "manifest.json"),
                code_sha256=file_sha256(Path(__file__)),
                clips=rows,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("videos", "players", "bodies", "balls", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    videos = Videos(args.videos, args.videos_sha256)
    names = videos.names(trial=args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    geometry = cpu_geometry(args.output.parent, args.external, PROJECT_ROOT / "ckpt")
    build(videos, args.players, args.bodies, args.balls, names, geometry, args.output)


if __name__ == "__main__":
    main()
