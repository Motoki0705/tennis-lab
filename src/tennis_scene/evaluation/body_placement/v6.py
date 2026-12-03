"""Read the frozen Meiji v6 inputs and replay their CPU placement and assembly."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.heading import (
    heading_reference_columns,
    physical_heading_rad,
    player_frame_keys,
)
from src.tennis_scene.evaluation.body_placement.publication import PlacedBody
from src.tennis_scene.evaluation.body_placement.replay import (
    PlacementClip,
    cpu_body_models,
    open_placement_clip,
)
from src.tennis_scene.evaluation.body_placement.scoring import (
    ClipPrediction,
    HeadingReference,
)
from src.tennis_scene.evaluation.body_placement.stages import renderer_rotation
from src.tennis_scene.meiji_v6.inputs import (
    FileChecks,
    PinnedArtifact,
    read_published_tracking,
    regular_file,
)
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    FrozenInputs,
    read_payload,
)
from src.tennis_scene.multiview_scene.recipe import (
    PlacementInputs,
    SceneInputs,
    TrackedScene,
    body_placement_bindings,
)
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.player_motion_refinement.contracts import Timeline, TrackSupport
from src.tennis_scene.player_motion_refinement.v5_replay import EVALUATION_SHA256
from src.utils.inference_benchmark_inputs import read_pinned_json

V6_MANIFEST_SHA256 = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
PINNED_MANIFESTS = {
    "benchmark_sha256": V6_MANIFEST_SHA256,
    "evaluation_sha256": EVALUATION_SHA256,
}


@dataclass(frozen=True)
class BenchmarkClip:
    release: dict[str, Any]
    evaluation: dict[str, Any]

    @property
    def clip_id(self) -> str:
        return str(self.evaluation["clip_id"])

    @property
    def fps(self) -> float:
        return float(self.evaluation["fps"])

    @property
    def input_sha256(self) -> dict[str, str]:
        return {
            "scene_index": self.release["scene"]["sha256"],
            "tracking": self.release["tracking"]["sha256"],
            "scene_result": self.release["exports"]["scene/scene"]["sha256"],
        }


def read_benchmark(
    root: Path, evaluation_manifest: Path, split: str
) -> list[BenchmarkClip]:
    release = read_pinned_json(root / "manifest.json", V6_MANIFEST_SHA256)
    evaluation = read_pinned_json(evaluation_manifest, EVALUATION_SHA256)
    clip_ids = evaluation["splits"][split]
    if clip_ids != release["splits"][split]["clip_ids"]:
        raise ValueError(f"V6 and the D0 evaluation manifest disagree on split {split}")
    released = {r["clip_id"]: r for r in release["clips"] if r["split"] == split}
    selected = {r["clip_id"]: r for r in evaluation["clips"] if r["split"] == split}
    if set(clip_ids) != released.keys() or released.keys() != selected.keys():
        raise ValueError(f"V6 and D0 clip rows disagree on split {split}")
    return [BenchmarkClip(released[key], selected[key]) for key in clip_ids]


@dataclass(frozen=True)
class ReleasedClip:
    benchmark: BenchmarkClip
    placement: PlacementClip
    inputs: FrozenInputs
    tracking: PinnedArtifact
    timeline: Timeline


def open_released_clip(
    root: Path, clip: BenchmarkClip, checks: FileChecks
) -> ReleasedClip:
    row, pinned = clip.release, clip.evaluation
    scene = row["scene"]
    placement = open_placement_clip(
        regular_file(root, scene["path"]), scene_sha256=scene["sha256"]
    )
    store, source = placement.store, placement.source
    if (
        source.clip_id != clip.clip_id
        or (source.fps, source.num_frames) != (clip.fps, row["frames"])
        or pinned["clip_frame_half_open"] != [0, source.num_frames]
        or store.source_sha256 != scene["source_sha256"]
        or store.source_sha256 != pinned["source_sha256"]
        or row["clip_json"] != pinned["clip_json"]
        or list(source.camera_ids) != [c["camera_id"] for c in pinned["cameras"]]
    ):
        raise ValueError(f"V6 source and the D0 timeline differ: {clip.clip_id}")
    range_fields = ("camera_id", "source_fps", "source_frame_start", "source_frame_end")
    source_range = row["source_range"]
    if (
        source_range["cameras"]
        != [{key: cam[key] for key in range_fields} for cam in pinned["cameras"]]
        or [source_range["global_start_sec"], source_range["global_end_sec"]]
        != pinned["global_seconds"]
    ):
        raise ValueError(f"V6 and D0 recording frame ranges differ: {clip.clip_id}")
    frames: NDArray[np.int64] = np.arange(source.num_frames, dtype=np.int64)
    starts = np.array(
        [cam["source_frame_start"] for cam in pinned["cameras"]], np.int64
    )
    timeline = Timeline(
        clip.clip_id,
        clip.fps,
        source.camera_ids,
        frames,
        frames / clip.fps,
        frames[:, None] + starts,
        float(source_range["global_start_sec"]),
    )

    stages = row["body_stages"]
    if stages.keys() != body_placement_bindings().keys() | {"scene_assembly"}:
        raise ValueError(f"V6 has an unexpected body stage inventory: {clip.clip_id}")
    for node, pin in stages.items():
        descriptor = store.descriptor(node)
        if (
            descriptor["status"] != "complete"
            or store.references[node]["execution_key"] != pin["execution_key"]
            or descriptor["execution_key"] != pin["execution_key"]
            or descriptor["provenance"]["code_commit"] != pin["code_commit"]
        ):
            raise ValueError(
                f"V6 body stage lacks the pinned execution: {clip.clip_id} {node}"
            )
    if store.references[INPUT_NODE] != row[
        "multiview_scene_inputs"
    ] or store.descriptor("scene_assembly")["dependencies"] != {
        "tracked": store.references[INPUT_NODE],
        "placement": store.references["body_placement"],
    }:
        raise ValueError(
            f"V6 assembly does not use the pinned placement: {clip.clip_id}"
        )

    inputs = read_payload(store, INPUT_NODE, INPUT_NODE, 1, FrozenInputs)
    tracking = read_published_tracking(root, row, checks)
    local_track_ref = {
        **tracking.reference,
        "path": regular_file(root, tracking.reference["path"])
        .relative_to(store.root)
        .as_posix(),
    }
    if (
        inputs.pins["tracking"] != local_track_ref
        or tracking.descriptor["provenance"]["frame_pose_candidates"]
        != inputs.pins["candidates"]
    ):
        raise ValueError(
            f"V6 body inputs do not use the pinned T2 artifact: {clip.clip_id}"
        )
    export = row["exports"]["scene/scene"]
    local = store.document["exports"]["scene"]["files"]["scene"]
    if (
        root / export["path"] != store.root / local["path"]
        or export["sha256"] != local["sha256"]
    ):
        raise ValueError(
            f"V6 SceneResult disagrees with the pinned scene index: {clip.clip_id}"
        )
    return ReleasedClip(clip, placement, inputs, tracking, timeline)


def _published_arrays(
    root: Path,
    clip: BenchmarkClip,
    checks: FileChecks,
    *fields: str,
) -> dict[str, NDArray[Any]]:
    export = clip.release["exports"]["scene/scene"]
    path = regular_file(root, export["path"])
    with (
        checks.open(path, export["sha256"]) as stream,
        np.load(stream, allow_pickle=False) as archive,
    ):
        return {field: archive[field] for field in fields}


def read_published_body(
    root: Path,
    clip: BenchmarkClip,
    checks: FileChecks,
) -> tuple[NDArray[np.int32], PlacedBody]:
    """Load the scorer's body fields from the checksum-pinned SceneResult."""
    public = _published_arrays(
        root,
        clip,
        checks,
        "player_track_ids",
        "player_valid",
        "player_heading_valid",
        "player_smpl_valid",
        "player_rejection_code",
        "player_position",
        "player_yaw",
        "smpl_global_orient",
    )
    mesh, yaw = public["player_smpl_valid"], public["player_yaw"]
    rotation = renderer_rotation(yaw, public["smpl_global_orient"], mesh)
    return public["player_track_ids"], PlacedBody(
        public["player_valid"],
        public["player_heading_valid"],
        mesh,
        public["player_rejection_code"],
        public["player_position"],
        yaw,
        physical_heading_rad(rotation, mesh),
    )


def _body_axes(
    clip: ReleasedClip,
) -> tuple[NDArray[np.void], NDArray[np.int32], NDArray[np.int64]]:
    timeline = clip.timeline
    ids = clip.inputs.people.grouped.identities
    shape = (len(ids), len(timeline.frames))
    segments: NDArray[np.int32] = np.full(shape, -1, np.int32)
    cameras: NDArray[np.int32] = np.full(shape, -1, np.int32)
    samples: NDArray[np.int64] = np.full((*shape, 2), -1, np.int64)
    for player, body in enumerate(clip.placement.recovered.bodies):
        for number, segment in enumerate(body.segments):
            knots = segment.source_frames
            start, stop = int(knots[0]), int(knots[-1]) + 1
            if (
                not 0 <= start < stop <= shape[1]
                or (segments[player, start:stop] >= 0).any()
            ):
                raise ValueError(f"Invalid frozen body segments: {timeline.clip_id}")
            window = (player, slice(start, stop))
            segments[window] = number
            cameras[window] = timeline.camera_ids.index(body.camera_id)
            dense = timeline.frames[start:stop]
            samples[(*window, 0)] = knots[
                np.searchsorted(knots, dense, side="right") - 1
            ]
            samples[(*window, 1)] = knots[np.searchsorted(knots, dense)]
    return (
        player_frame_keys(
            {
                "player_ids": ids,
                "frame": timeline.frames,
                "time_s": timeline.time_s,
                "body_segment_id": segments,
            }
        ),
        cameras,
        samples,
    )


def _turn_pairs(
    clip: ReleasedClip,
    keys: NDArray[np.void],
    camera: NDArray[np.int32],
    samples: NDArray[np.int64],
    identity: Mapping[str, NDArray[Any]],
) -> NDArray[np.bool_]:
    people, timeline = clip.inputs.people, clip.timeline
    ids = people.grouped.identities
    tracks = clip.tracking.load(PoseTracks)
    if (
        tracks.camera_ids != timeline.camera_ids
        or len(tracks.frame_offsets) != len(timeline.frames) + 1
        or not np.array_equal(tracks.selection.selected_track_ids, ids)
    ):
        raise ValueError(
            f"V6 T2 axes disagree with the frozen body inputs: {timeline.clip_id}"
        )
    selected = np.isin(tracks.track_ids, ids)
    p = np.searchsorted(ids, tracks.track_ids[selected])
    t = np.repeat(timeline.frames, np.diff(tracks.frame_offsets))[selected]
    present, observed, joins = (np.zeros(keys.shape, bool) for _ in range(3))
    present[p, t] = True
    observed[p, t] = tracks.observed[selected]
    rows = np.full_like(people.source_rows.swapaxes(1, 2), -1)
    rows[p, t] = tracks.source_rows[selected]
    if not np.array_equal(
        rows, people.source_rows.swapaxes(1, 2)
    ) or not np.array_equal(observed, (rows >= 0).any(-1)):
        raise ValueError(
            f"V6 T2 detector rows differ from the body inputs: {timeline.clip_id}"
        )
    for actual, frozen in (
        (tracks.frame_ambiguous, people.frame_ambiguous),
        (tracks.id_ambiguous, people.id_ambiguous),
    ):
        mask = np.zeros_like(present)
        mask[p, t] = actual[selected]
        if not np.array_equal(mask, frozen):
            raise ValueError(
                f"V6 T2 ambiguity differs from the body inputs: {timeline.clip_id}"
            )
    slots = clip.tracking.descriptor["provenance"]["fragment_integration"]["slots"]
    if sorted(slot["track_id"] for slot in slots) != ids.tolist():
        raise ValueError(
            f"V6 T2 fragment slots have different raw IDs: {timeline.clip_id}"
        )
    for slot in slots:
        for join in slot["joins"]:
            a, b = join["last_observed_frame"], join["first_observed_frame"]
            if not 0 <= a < b < len(timeline.frames):
                raise ValueError(
                    f"T2 fragment join is outside clip: {timeline.clip_id}"
                )
            joins[np.searchsorted(ids, slot["track_id"]), a + 1 : b + 1] = True
    global_id, status = (
        identity["player_frame_global_id_index"],
        identity["player_identity_status"],
    )
    if global_id.shape != keys.shape or status.shape != ids.shape:
        raise ValueError(f"V6 identity evidence axes disagree: {timeline.clip_id}")
    ambiguous = (
        people.frame_ambiguous
        | people.id_ambiguous
        | (status[:, None] != PLAYER_IDENTITY_STATUSES.index("accepted"))
    )
    boundaries: NDArray[np.bool_] = np.zeros(len(timeline.frames), bool)
    return TrackSupport(
        global_id,
        observed,
        present,
        ambiguous,
        joins,
        ~observed,
        keys["body_segment_id"].astype(np.int32),
        camera,
        samples,
        boundaries,
        boundaries,
    ).continuous_pairs(timeline)


def make_reference(
    root: Path, clip: ReleasedClip, checks: FileChecks
) -> HeadingReference:
    keys, body_camera, samples = _body_axes(clip)
    people = clip.inputs.people
    skeleton, grouped = people.skeleton, people.grouped
    columns = heading_reference_columns(
        {
            "camera_ids": np.asarray(clip.timeline.camera_ids),
            "measured_joints_court_m": np.where(
                skeleton.valid[..., None], skeleton.positions, np.nan
            ),
            "measured_joints_valid": skeleton.valid,
            "triangulation_inliers": skeleton.inliers.swapaxes(1, 2),
            "triangulation_reprojection_px": skeleton.reprojection_px.swapaxes(1, 2),
            "observations_px": grouped.uv_px.swapaxes(1, 2),
            "observation_visibility": grouped.visibility.swapaxes(1, 2),
            "observation_confidence": grouped.confidence.swapaxes(1, 2),
            "frame_ambiguous": people.frame_ambiguous,
            "id_ambiguous": people.id_ambiguous,
        },
        clip.placement.cameras,
    )
    identity = _published_arrays(
        root,
        clip.benchmark,
        checks,
        "player_track_ids",
        "player_frame_global_id_index",
        "player_identity_status",
    )
    if not np.array_equal(identity["player_track_ids"], people.grouped.identities):
        raise ValueError(
            f"V6 SceneResult raw player IDs disagree: {clip.benchmark.clip_id}"
        )
    return HeadingReference(
        keys,
        columns["reference_heading_rad"],
        columns["heading_score_mask"],
        _turn_pairs(clip, keys, body_camera, samples, identity),
    )


def _placed_reprojection(
    placement: PlacementClip,
    mesh: NDArray[np.bool_],
    rotation: NDArray[np.float64],
    vertices: NDArray[np.float32],
    root_m: NDArray[np.float32],
    regressor_path: Path,
) -> NDArray[np.float64]:
    """Reproject mesh-regressed COCO17 onto the fixed visible input inliers."""
    regressor = (
        torch.load(regressor_path, map_location="cpu", weights_only=True)
        .float()
        .numpy()
    )
    if regressor.shape != (17, vertices.shape[-2]) or not np.allclose(
        regressor.sum(-1), 1, atol=1e-4
    ):
        raise ValueError("COCO17 regressor does not match the assembled SMPL topology")
    selected = np.flatnonzero(regressor.any(0))
    joints = np.zeros((*mesh.shape, 17, 3), np.float32)
    players, frames = np.nonzero(mesh)
    for start in range(0, len(players), 32):
        sel = (players[start : start + 32], frames[start : start + 32])
        # Match the v5 comparison's transform-before-regression convention.
        world = (
            vertices[sel][:, selected] @ rotation[sel].swapaxes(-2, -1)
            + root_m[sel][:, None]
        )
        joints[sel] = np.asarray(
            np.einsum("jv,bvc->bjc", regressor[:, selected], world), np.float32
        )

    people = placement.people
    pixels = people.grouped.uv_px.swapaxes(1, 2)
    fixed = (people.skeleton.inliers & people.grouped.visibility).swapaxes(1, 2)
    residual = np.full(fixed.shape, np.nan)
    for view, camera in enumerate(placement.cameras):
        projected, front = camera.project(joints)
        use = fixed[:, :, view] & mesh[..., None] & front
        residual[:, :, view][use] = np.linalg.norm(
            (projected - pixels[:, :, view])[use], axis=-1
        )
    return residual


def replay_clip(
    clip: ReleasedClip,
    assets: Mapping[str, Path],
    overrides: Mapping[str, object],
) -> tuple[ClipPrediction, PlacedBody]:
    placement, source = clip.placement, clip.placement.source
    models = cpu_body_models(placement, assets)
    component = BodyPlacementModule(
        source.camera_ids,
        models,
        placement.config(overrides),
        reprojection_px=float(placement.settings["reprojection_px"]),
    )
    context = AssemblyContext(source)
    inputs = PlacementInputs().assemble(
        context, {"tracked": clip.inputs, "recovered": placement.recovered}
    )
    node = (source.clip_id, "body_placement")
    declarations = component.model_specs()
    if any(spec.device != "cpu" for spec in declarations.values()):
        raise ValueError("Body placement replay permits only CPU models")
    with (
        InferenceRuntime({node: declarations}) as runtime,
        runtime.node(node) as borrower,
    ):
        placed = component.process_with_models(inputs, borrower)
    scene = TrackedScene(
        source,
        ArtifactRef(**placement.store.references[INPUT_NODE]),
        clip.inputs.pins,
        clip.inputs.people.sides,
    ).process(
        SceneInputs().assemble(context, {"tracked": clip.inputs, "placement": placed})
    )

    # Both the physical heading and fixed-point residual use the assembled mesh,
    # including the renderer's rotation and translation convention.
    mesh, yaw, orient, vertices, root_m = (
        scene.player_smpl_valid,
        scene.player_yaw,
        scene.smpl_global_orient,
        scene.smpl_vertices_local,
        scene.player_position,
    )
    if (
        mesh is None
        or orient is None
        or vertices is None
        or scene.player_valid is None
        or scene.player_heading_valid is None
        or scene.player_rejection_code is None
        or not np.array_equal(
            scene.player_track_ids, clip.inputs.people.grouped.identities
        )
        or (scene.fps, scene.num_frames) != (source.fps, source.num_frames)
    ):
        raise ValueError(
            f"CPU assembly changed the required body axes or fields: {source.clip_id}"
        )
    rotation = renderer_rotation(yaw, orient, mesh)
    residuals = _placed_reprojection(
        placement,
        mesh,
        rotation,
        vertices,
        root_m,
        assets["smpl_smpl_coco17_regressor"],
    )
    keys = _body_axes(clip)[0]
    prediction = ClipPrediction(
        keys, mesh, physical_heading_rad(rotation, mesh), residuals
    )
    return prediction, PlacedBody(
        scene.player_valid,
        scene.player_heading_valid,
        mesh,
        scene.player_rejection_code,
        root_m,
        yaw,
        prediction.heading_rad,
    )
