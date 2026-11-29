"""Bind the fixed v5 archive to its original body, track and observation inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.motion_alignment.mesh_placement import interpolate_rotations
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import SCHEMA as TRACK_SCHEMA
from src.tennis_scene.multiview_tracking.schema import VERSION as TRACK_VERSION
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.components.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.components.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.gvhmr import GVHMROutput
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, unpack_value
from src.tennis_scene.pipeline.storage.scene_index import (
    read_component_descriptor,
    resolve_indexed_scene,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.player_motion_refinement.component import RefinementInputs
from src.tennis_scene.player_motion_refinement.contracts import (
    LOCAL_JOINTS,
    BodyModelIdentity,
    MotionProvenance,
    RawEvidence,
    Timeline,
    TrackSupport,
)
from src.tennis_scene.player_motion_refinement.geometry import GVHMR_GEOMETRY
from src.tennis_scene.player_motion_refinement.heading import (
    MIN_AXIS_PROJECTION,
    runs,
    wrap,
    z_rotation,
)
from src.tennis_scene.player_motion_refinement.refine import (
    MotionSupport,
    SavedState,
    heading_weights,
)
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.geometry.keypoints import normalize_keypoints
from src.utils.geometry.triangulation import PinholeCamera

BENCHMARK_ID = "meiji_4cam/multiview-v5"
BENCHMARK_SHA256 = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
EVALUATION_SHA256 = "6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609"
FACES_SHA256 = "a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df"
RAW_SCENE_NODE = "event_detection"
COMPONENT_TYPES = {
    "multiview_scene_inputs": ("multiview_scene_inputs", 1),
    "body_view_selection": ("body_view_selection", 1),
    "gvhmr": ("body_parameters", 2),
    "body_placement": ("placed_bodies", 1),
    "scene_assembly": ("scene_result", 2),
    RAW_SCENE_NODE: ("scene_result", 4),
}

T = TypeVar("T")


def _verify(path: Path, expected: str) -> Path:
    if dual_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def _path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input escapes the pinned dataset directory: {relative}")
    return path


def _json(path: Path, digest: str) -> dict[str, Any]:
    value = json.loads(_verify(path, digest).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _pinned_path(root: Path, record: dict[str, str]) -> Path:
    return _verify(_path(root, record["path"]), record["sha256"])


def read_manifest(benchmark: Path, evaluation_manifest: Path) -> dict[str, Any]:
    """Verify both immutable manifests before any archive is opened."""
    benchmark = benchmark.resolve()
    evaluation = _json(evaluation_manifest, EVALUATION_SHA256)
    published = _json(benchmark / "manifest.json", BENCHMARK_SHA256)
    if (
        evaluation["schema"] != "meiji_player_motion_evaluation_v1"
        or evaluation["benchmark_id"] != BENCHMARK_ID
        or evaluation["benchmark_manifest_sha256"] != BENCHMARK_SHA256
        or published["benchmark_id"] != BENCHMARK_ID
        or published["scene_schema_version"] != 5
        or evaluation["benchmark_scene_version"] != 5
        or any(
            ids != published["splits"][split]["clip_ids"]
            for split, ids in evaluation["splits"].items()
        )
    ):
        raise ValueError("Evaluation and published v5 manifests disagree")
    for record in evaluation["identity"].values():
        _pinned_path(benchmark, record)
    return evaluation


class _Artifact:
    def __init__(
        self,
        root: Path,
        ref: dict[str, Any],
        node: str,
        source_sha256: str,
        contract: tuple[str, int],
    ) -> None:
        if (ref["schema"], ref["version"]) != contract:
            raise ValueError(f"Unexpected {node} artifact version")
        self.document = read_component_descriptor(
            root, ref, node=node, source_sha256=source_sha256
        )
        if (
            self.document["status"] != "complete"
            or self.document["execution_key"] != ref["execution_key"]
        ):
            raise ValueError(f"Invalid artifact execution or status: {node}")
        self.directory = _path(root, ref["path"]).parent
        self.payload = self.document["payload"]

    def decode(self, output: type[T]) -> T:
        restored: T = ArtifactCodec(output).load(
            self.payload, self.directory, self.document["arrays"]
        )
        return restored

    def array(self, record: dict[str, Any], name: str) -> NDArray[Any]:
        value = unpack_value(record[name], self.directory, self.document["arrays"])
        if not isinstance(value, np.ndarray):
            raise ValueError(f"Expected saved {name} array")
        return value


@dataclass(frozen=True)
class ReplayClip:
    inputs: RefinementInputs
    source: dict[str, Any]
    body_spec: dict[str, Any]
    cameras: tuple[PinholeCamera, ...]
    observed_uv_px: NDArray[np.float32]  # (P,T,V,17,2)
    observed_uv_valid: NDArray[np.bool_]


def _timeline(
    clip: dict[str, Any],
    source: dict[str, Any],
    info: dict[str, Any],
    scene: SceneResult,
) -> Timeline:
    ids = tuple(cam["camera_id"] for cam in clip["cameras"])
    frames: NDArray[np.int64] = np.arange(scene.num_frames, dtype=np.int64)
    if (
        scene.schema_version != 5
        or scene.metadata["dataset_clip_id"] != clip["clip_id"]
        or source["clip_id"] != clip["clip_id"]
        or scene.fps != clip["fps"]
        or scene.fps != info["fps"]
        or scene.num_frames != info["num_frames"]
        or [0, scene.num_frames] != clip["clip_frame_half_open"]
        or tuple(scene.metadata["camera_ids"]) != ids
        or tuple(info["camera_ids"]) != ids
        or [info["global_start_sec"], info["global_end_sec"]] != clip["global_seconds"]
    ):
        raise ValueError("Scene archive disagrees with the fixed clip timeline")
    starts = []
    for pinned, video, original in zip(
        clip["cameras"], source["videos"], info["cameras"], strict=True
    ):
        if (
            video["camera_id"] != pinned["camera_id"]
            or video["sha256"] != pinned["sha256"]
            or video["fps"] != scene.fps
            or video["num_frames"] != scene.num_frames
            or (video["width"], video["height"]) != (scene.width, scene.height)
            or any(
                original[key] != pinned[key]
                for key in (
                    "camera_id",
                    "source_frame_start",
                    "source_frame_end",
                    "source_fps",
                    "offset_sec",
                )
            )
            or (original["source_frame_end"] - original["source_frame_start"] + 1)
            != scene.num_frames
        ):
            raise ValueError("Pinned camera source and frame mapping disagree")
        starts.append(original["source_frame_start"])
    return Timeline(
        clip["clip_id"],
        scene.fps,
        ids,
        frames,
        frames / scene.fps,
        frames[:, None] + starts,
        float(info["global_start_sec"]),
    )


def _tracking(
    timeline: Timeline,
    player_ids: NDArray[np.int64],
    artifact: _Artifact,
    source_rows: NDArray[np.int64],
    ambiguity: tuple[NDArray[np.bool_], NDArray[np.bool_]],
    cameras: tuple[PinholeCamera, ...],
    size: tuple[int, int],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    tracks = artifact.decode(PoseTracks)
    if (
        tracks.camera_ids != timeline.camera_ids
        or len(tracks.frame_offsets) != len(timeline.frames) + 1
        or not np.array_equal(player_ids, tracks.selection.selected_track_ids)
    ):
        raise ValueError("Pinned tracking and raw scene use different axes")
    p_count, count, _ = source_rows.shape
    selected = np.isin(tracks.track_ids, player_ids)
    player = np.searchsorted(player_ids, tracks.track_ids[selected])
    frame = np.repeat(timeline.frames, np.diff(tracks.frame_offsets))[selected]
    present = np.zeros((p_count, count), bool)
    present[player, frame] = True
    observed = np.zeros_like(present)
    observed[player, frame] = tracks.observed[selected]
    rows = np.full_like(source_rows, -1)
    rows[player, frame] = tracks.source_rows[selected]
    if not np.array_equal(rows, source_rows) or not np.array_equal(
        (rows >= 0).any(-1), observed
    ):
        raise ValueError("Frozen detection rows disagree with the tracking artifact")
    for frozen, saved in zip(
        ambiguity, (tracks.frame_ambiguous, tracks.id_ambiguous), strict=True
    ):
        mask = np.zeros_like(present)
        mask[player, frame] = saved[selected]
        if not np.array_equal(mask, frozen):
            raise ValueError("Frozen ambiguity disagrees with the tracking artifact")

    joins = np.zeros_like(present)
    slots = artifact.document["provenance"]["fragment_integration"]["slots"]
    if sorted(slot["track_id"] for slot in slots) != player_ids.tolist():
        raise ValueError("Tracking fragment slots disagree with the selected IDs")
    for slot in slots:
        player_index = int(np.searchsorted(player_ids, slot["track_id"]))
        for join in slot["joins"]:
            a, b = join["last_observed_frame"], join["first_observed_frame"]
            if not 0 <= a < b < count:
                raise ValueError("Tracking fragment join outside the pinned clip")
            joins[player_index, a + 1 : b + 1] = True

    # Unknown torso location stays risky. A short unobserved section with two
    # anchors must project away from the image edge in at least two cameras.
    torso = np.zeros((p_count, count, 3), np.float32)
    torso[player, frame] = tracks.torso_m[selected]
    risky = ~observed
    image_size = np.asarray(size)
    for p, row in enumerate(observed):
        for start, stop in runs(~row):
            if start == 0 or stop == count or stop - start > round(0.20 * timeline.fps):
                continue
            t = timeline.time_s
            alpha = (t[start:stop] - t[start - 1]) / (t[stop] - t[start - 1])
            anchor = (1 - alpha[:, None]) * torso[p, start - 1] + alpha[
                :, None
            ] * torso[p, stop]
            inside: NDArray[np.int64] = np.zeros(stop - start, np.int64)
            for camera in cameras:
                uv, front = camera.project(anchor)
                inside += front & (
                    (uv >= 0.05 * image_size) & (uv < 0.95 * image_size)
                ).all(-1)
            risky[p, start:stop] = inside < 2
    return observed, present, joins, risky


def _body_timeline(
    timeline: Timeline,
    ids: NDArray[np.int64],
    scene: SceneResult,
    recovered: GVHMROutput,
    selection: BodyViewSelectionOutput,
    diagnostics: dict[str, Any],
    cameras: tuple[PinholeCamera, ...],
) -> tuple[
    NDArray[np.int32], NDArray[np.int32], NDArray[np.int64], NDArray[np.float64]
]:
    shape = (len(ids), len(timeline.frames))
    if (
        scene.smpl_betas is None
        or scene.smpl_body_pose is None
        or scene.smpl_global_orient is None
    ):
        raise ValueError("Scene v5 lacks saved placed-body parameters")
    if scene.player_heading_valid is None or scene.player_smpl_valid is None:
        raise ValueError("Scene v5 lacks saved heading or mesh validity")
    segments: NDArray[np.int32] = np.full(shape, -1, np.int32)
    body_camera: NDArray[np.int32] = np.full(shape, -1, np.int32)
    body_samples: NDArray[np.int64] = np.full((*shape, 2), -1, np.int64)
    rotation: NDArray[np.float64] = np.zeros((*shape, 3, 3), np.float64)
    selections = {item.person_id: item for item in selection.selections}
    body_ids = {item.person_id for item in recovered.bodies}
    if (
        len(selections) != len(selection.selections)
        or len(body_ids) != len(recovered.bodies)
        or body_ids != selections.keys()
        or not body_ids <= set(ids)
    ):
        raise ValueError(
            "Recovered body and view-selection IDs disagree with the raw scene"
        )
    segment_records = []
    for person in recovered.bodies:
        p = int(np.searchsorted(ids, person.person_id))
        selected = selections[person.person_id]
        if person.camera_id != selected.camera_id:
            raise ValueError("Recovered body changed the selected camera")
        camera = timeline.camera_ids.index(person.camera_id)
        for number, (segment, request, count) in enumerate(
            zip(
                person.segments,
                selected.requests,
                selected.observed_samples,
                strict=True,
            )
        ):
            source = segment.source_frames
            if (
                not np.array_equal(source, request.source_frames)
                or segment.observed_samples != count
                or source[0] < 0
                or source[-1] >= shape[1]
                or len(segment.parameters.body_pose) != len(source)
            ):
                raise ValueError(
                    "Recovered body and selection frame/parameter layout disagree"
                )
            start, stop = int(source[0]), int(source[-1]) + 1
            dense = timeline.frames[start:stop]
            if (segments[p, start:stop] >= 0).any():
                raise ValueError("Body recovery contains overlapping segments")
            segment_records.append(
                (person.person_id, person.camera_id, start, stop, count)
            )
            segments[p, start:stop], body_camera[p, start:stop] = number, camera
            body_samples[p, start:stop, 0] = source[
                np.searchsorted(source, dense, side="right") - 1
            ]
            body_samples[p, start:stop, 1] = source[np.searchsorted(source, dense)]
            heading_frames = dense[scene.player_heading_valid[p, dense]]
            if len(heading_frames):
                incam = interpolate_rotations(
                    segment.parameters.global_orient, source, heading_frames
                )
                court = (
                    cameras[camera].rotation.T @ Rotation.from_rotvec(incam).as_matrix()
                )
                if (
                    np.linalg.norm(court[:, :2, 0], axis=1) <= MIN_AXIS_PROJECTION
                ).any():
                    raise ValueError("A saved yaw has no compatible source body axis")
                source_yaw = np.arctan2(court[:, 1, 0], court[:, 0, 0])
                delta = wrap(
                    scene.player_yaw[p, heading_frames].astype(np.float64) - source_yaw
                )
                rotation[p, heading_frames] = z_rotation(delta) @ court
            mesh_frames = dense[scene.player_smpl_valid[p, dense]]
            if len(mesh_frames):
                pose = interpolate_rotations(
                    segment.parameters.body_pose, source, mesh_frames
                )
                if not np.allclose(
                    pose, scene.smpl_body_pose[p, mesh_frames], rtol=0, atol=1e-5
                ):
                    raise ValueError(
                        "Placed articulation disagrees with the pinned body segment"
                    )
        if person.segments and str(person.person_id) in diagnostics["players"]:
            shape_mean = np.average(
                np.stack(
                    [segment.parameters.betas.mean(0) for segment in person.segments]
                ),
                axis=0,
                weights=[segment.observed_samples for segment in person.segments],
            )
            if not np.allclose(shape_mean, scene.smpl_betas[p], rtol=0, atol=1e-6):
                raise ValueError(
                    "Placed shape disagrees with the pinned body model or identity"
                )
    recorded = [
        (
            row["identity"],
            row["camera_id"],
            row["start_frame"],
            row["end_frame"],
            row["observed_samples"],
        )
        for row in diagnostics["segments"]
    ]
    if (
        sorted(recorded) != sorted(segment_records)
        or (scene.player_heading_valid & (segments < 0)).any()
    ):
        raise ValueError("Placed and recovered body segment timelines disagree")
    return segments, body_camera, body_samples, rotation


def load_replay(
    benchmark: Path,
    clip: dict[str, Any],
    tracks_root: Path,
    code_commit: str,
    code_sha256: str,
) -> ReplayClip:
    """Load a pinned clip, validating source lineage without mutating its store."""
    benchmark = benchmark.resolve()
    index_path = _path(benchmark, clip["index"]["path"])
    root = index_path.parent
    index = _json(index_path, clip["index"]["sha256"])
    source, refs = index["source"], index["artifacts"]
    source_sha = clip["source_sha256"]
    if index["source_sha256"] != source_sha or document_digest(source) != source_sha:
        raise ValueError("Raw scene source hash disagrees with the pinned clip")
    for node, pin in clip["components"].items():
        if any(refs[node][key] != digest for key, digest in pin.items()):
            raise ValueError(f"Raw scene index differs from pinned {node}")
    export = index["exports"]["scene"]
    if export["inputs"] != {RAW_SCENE_NODE: refs[RAW_SCENE_NODE]}:
        raise ValueError("Scene export disagrees with the pinned publication producer")
    for label, record in (
        ("scene", clip["scene"]),
        ("metadata", clip["scene_metadata"]),
    ):
        file = export["files"][label]
        if (
            _path(root, file["path"]) != _path(benchmark, record["path"])
            or file["sha256"] != record["sha256"]
        ):
            raise ValueError(
                f"Scene export {label} differs from the evaluation manifest"
            )
    scene_path = resolve_indexed_scene(
        index,
        root,
        required_components={key: refs[key] for key in COMPONENT_TYPES},
    )
    scene = load_scene_result(scene_path)
    info = _json(
        _path(benchmark, clip["clip_json"]["path"]), clip["clip_json"]["sha256"]
    )
    timeline = _timeline(clip, source, info, scene)
    artifacts = {
        key: _Artifact(root, refs[key], key, source_sha, contract)
        for key, contract in COMPONENT_TYPES.items()
    }
    placed = artifacts["body_placement"]
    frozen = artifacts["multiview_scene_inputs"]
    recovered = artifacts["gvhmr"]
    if (
        placed.document["dependencies"]
        != {"recovered": refs["gvhmr"], "tracked": refs["multiview_scene_inputs"]}
        or recovered.document["dependencies"]["selection"]
        != refs["body_view_selection"]
        or artifacts["body_view_selection"].document["dependencies"]
        != {"tracked": refs["multiview_scene_inputs"]}
    ):
        raise ValueError("Pinned body, placement and observation lineage disagree")
    body = placed.decode(BodyPlacementOutput).players
    if body is None:
        raise ValueError("No saved body placement for v5 replay")
    spec = placed.document["identity"]["settings"]["models"]["body"]
    if spec["architecture"] != GVHMR_GEOMETRY:
        raise ValueError(
            "Replay requires the saved SMPL-X reconstruction representation"
        )

    people = frozen.payload["people"]
    grouped, skeleton = people["grouped"], people["skeleton"]
    ids = frozen.array(grouped, "identities")
    inliers = frozen.array(skeleton, "inliers").transpose(0, 2, 1, 3)
    residuals = frozen.array(skeleton, "reprojection_px").transpose(0, 2, 1, 3)
    confidence = frozen.array(grouped, "confidence").transpose(0, 2, 1, 3)
    visibility = frozen.array(grouped, "visibility").transpose(0, 2, 1, 3)
    uv = frozen.array(grouped, "uv_px").transpose(0, 2, 1, 3, 4)
    measured = frozen.array(skeleton, "valid")
    xyz = frozen.array(skeleton, "positions")
    reasons = frozen.array(skeleton, "reasons")
    source_rows = frozen.array(people, "source_rows").transpose(0, 2, 1)
    if ids.dtype != np.int64 or np.any(np.diff(ids) <= 0):
        raise ValueError("Expected ordered, unique raw player IDs")
    mesh = body.smpl_valid
    for left, right in (
        (ids, scene.player_track_ids),
        (measured, scene.player_kp_3d_vis),
        (xyz, scene.player_kp_3d),
        (reasons, scene.player_kp_3d_rejection_code),
        (visibility.any(axis=(2, 3)), scene.player_observed),
        (body.position, scene.player_position),
        (body.yaw, scene.player_yaw),
        (body.root_valid, scene.player_valid),
        (body.heading_valid, scene.player_heading_valid),
        (mesh, scene.player_smpl_valid),
        (body.root_reasons, scene.player_rejection_code),
        (body.betas, scene.smpl_betas),
        (body.body_pose, scene.smpl_body_pose),
        (body.global_orient, scene.smpl_global_orient),
        (body.vertices_local, scene.smpl_vertices_local),
    ):
        if not np.array_equal(left, right):
            raise ValueError("Raw scene, observations and placed body arrays disagree")
    if body.vertices_local is None or body.vertices_local.shape[-2:] != (6890, 3):
        raise ValueError("The v5 placed mesh must use the pinned SMPL topology")
    if (inliers & ~(visibility & measured[:, :, None, :])).any():
        raise ValueError(
            "Triangulation inliers must use fixed observed 2D and measured 3D points"
        )
    scene_uv, scene_confidence = scene.human_kp_2d, scene.human_kp_vis
    if (
        scene_uv is None
        or scene_confidence is None
        or not np.array_equal(
            normalize_keypoints(uv, scene.width, scene.height),
            scene_uv.transpose(0, 2, 1, 3, 4),
        )
        or not np.array_equal(
            confidence * visibility, scene_confidence.transpose(0, 2, 1, 3)
        )
    ):
        raise ValueError(
            "Body observations differ from the SceneResult observation axes"
        )

    calibration = frozen.payload["alignment"]["geometry"]
    cameras = tuple(
        PinholeCamera(
            c["camera_id"],
            frozen.array(c, "intrinsic"),
            frozen.array(c, "rotation"),
            frozen.array(c, "translation"),
        )
        for c in calibration["cameras"]
    )
    if (
        tuple(cam.camera_id for cam in cameras) != timeline.camera_ids
        or calibration["document"] != scene.metadata["court_reference"]
    ):
        raise ValueError(
            "Raw scene and body placement use different camera/court gauges"
        )
    pins = frozen.payload["pins"]
    tracking = _Artifact(
        _path(tracks_root.resolve(), timeline.clip_id),
        pins["tracking"],
        TRACK_NODE,
        source_sha,
        (TRACK_SCHEMA, TRACK_VERSION),
    )
    if tracking.document["provenance"]["frame_pose_candidates"] != pins["candidates"]:
        raise ValueError("Tracking uses different upstream 3D candidates")
    ambiguous = (
        frozen.array(people, "frame_ambiguous"),
        frozen.array(people, "id_ambiguous"),
    )
    observed, present, joins, exit_risk = _tracking(
        timeline,
        ids,
        tracking,
        source_rows,
        ambiguous,
        cameras,
        (scene.width, scene.height),
    )
    if (
        scene.player_frame_global_id_index is None
        or scene.player_identity_status is None
    ):
        raise ValueError("v5 player identity evidence is required")
    identity_ambiguity = (
        ambiguous[0]
        | ambiguous[1]
        | (
            scene.player_identity_status[:, None]
            != PLAYER_IDENTITY_STATUSES.index("accepted")
        )
    )
    segment, view, samples, rotation = _body_timeline(
        timeline,
        ids,
        scene,
        recovered.decode(GVHMROutput),
        artifacts["body_view_selection"].decode(BodyViewSelectionOutput),
        body.diagnostics,
        cameras,
    )
    from src.tennis_scene.player_motion_refinement.heading import render_rotation

    if mesh.any():
        decoded = render_rotation(body.yaw[mesh], body.global_orient[mesh])
        if not np.allclose(decoded, rotation[mesh], rtol=0, atol=1e-5):
            raise ValueError("Source tilt replay disagrees with saved mesh rotations")
        rotation[mesh] = decoded
    if (np.linalg.norm(rotation[mesh, :2, 2], axis=-1) <= MIN_AXIS_PROJECTION).any():
        raise ValueError("Saved mesh has no defined forward heading")
    scale = np.asarray(
        [
            body.diagnostics["players"].get(str(player), {}).get("scale", 0) or 0
            for player in ids
        ],
        np.float64,
    )
    if (mesh.any(1) & ~(np.isfinite(scale) & (scale > 0))).any():
        raise ValueError("A placed mesh does not have a valid fixed scale")
    # Each benchmark clip has one fixed synchronized source and one court basis.
    boundaries = np.zeros(scene.num_frames, bool)
    track_support = TrackSupport(
        scene.player_frame_global_id_index,
        observed,
        present,
        identity_ambiguity,
        joins,
        exit_risk,
        segment,
        view,
        samples,
        boundaries,
        boundaries,
    )
    raw = RawEvidence(
        visibility.any(axis=(2, 3)),
        body.root_valid,
        body.heading_valid,
        mesh,
        body.root_reasons,
        body.mesh_reprojection_px,
        float(placed.document["identity"]["settings"]["reprojection_px"]),
        xyz,
        measured,
        reasons,
        inliers,
        confidence,
        residuals,
    )
    model = BodyModelIdentity(
        GVHMR_GEOMETRY,
        {name: value["sha256"] for name, value in spec["assets"].items()},
        FACES_SHA256,
        6890,
        13776,
        LOCAL_JOINTS,
    )
    provenance = MotionProvenance(
        BENCHMARK_SHA256,
        EVALUATION_SHA256,
        clip["index"]["sha256"],
        clip["scene"]["sha256"],
        clip["scene_metadata"]["sha256"],
        RAW_SCENE_NODE,
        {
            **refs,
            "tracking": pins["tracking"],
            "frame_pose_candidates": pins["candidates"],
        },
        code_commit,
        code_sha256,
        calibration["document"],
        model,
    )
    support = MotionSupport(
        timeline,
        track_support,
        inliers.any(-1),
        heading_weights(
            inliers,
            confidence,
            residuals,
            body.diagnostics["config"]["reprojection_weight_sigma_px"],
        ),
        scale,
    )
    saved = SavedState(
        body.position,
        rotation,
        body.body_pose,
        body.root_valid,
        body.heading_valid,
        mesh,
        body.heading_valid & ~mesh,
    )
    return ReplayClip(
        RefinementInputs(
            ids, saved, support, raw, body.betas, body.vertices_local, provenance
        ),
        source,
        spec,
        cameras,
        uv,
        visibility,
    )
