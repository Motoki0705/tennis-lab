"""Triangulate the match's annotated ball in its prepared camera geometry."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_positions import (
    REPORTED_VISIBILITY,
    STATES,
    BallPositionObservations,
    load_ball_positions,
)
from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.pipeline.components.ball.annotation_triangulation import (
    ANNOTATION_GEOMETRY_POLICY,
    triangulate_annotation_positions,
)
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.scene.assembly import assemble_automatic_scene
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PreparedBallGeometry,
)
from src.tennis_scene.pipeline.imports.external_ball_publication import (
    ScenePointers,
    current_publication,
    publish_scene_revision,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    InputSnapshot,
    PreparedDatasetClip,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    DECLARED_PIPELINE_CONTRACT,
    validate_dataset_result,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipStore,
    clip_store_lock,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.schema import SceneResult
from src.utils.geometry.triangulation import PointRejection
from src.utils.io import json_value
from src.utils.video import VideoInfo

Value = TypeVar("Value")

POSITIONS_NODE = "external_ball_positions"
TRIANGULATION_NODE = "ball_triangulation"
REJECTION_CODES = {
    "valid": int(PointRejection.VALID),
    "insufficient_views": int(PointRejection.INSUFFICIENT_VIEWS),
    "invalid_multiview_geometry": int(PointRejection.OPTIMIZATION_FAILED),
}


def _statistics(
    positions: BallPositionObservations,
    ball: BallReconstructionResult,
    used: NDArray[np.bool_],
) -> dict[str, Any]:
    trajectory = ball.trajectory
    views, frames = used.shape
    view_count = used.sum(0)
    error = trajectory.reprojection_px[trajectory.inliers]
    point_status = {}
    rejection = positions.rejection
    for code, label in enumerate(STATES):
        mask = positions.status == code
        point_status[label] = {
            "total": int(mask.sum()),
            "out_of_frame": int((mask & (rejection == 1)).sum()),
            "missing_position": int((mask & (rejection == 2)).sum()),
            "used_in_3d": int((mask & trajectory.inliers).sum()),
        }
    return {
        "frames": frames,
        "valid_3d": int(trajectory.valid.sum()),
        "valid_rate": float(trajectory.valid.mean()),
        "point_status": point_status,
        "view_count": {
            str(count): {
                "frames": int((view_count == count).sum()),
                "valid_3d": int(((view_count == count) & trajectory.valid).sum()),
            }
            for count in range(views + 1)
        },
        "ball_rejection": {
            label: int((trajectory.reasons == code).sum())
            for label, code in REJECTION_CODES.items()
        },
        "reprojection_px": None
        if not len(error)
        else dict(
            zip(
                ("p50", "p95", "max"),
                np.asarray(np.percentile(error, [50, 95, 100])).tolist(),
                strict=True,
            )
        ),
    }


def update_clip(
    clip: PreparedDatasetClip,
    positions_path: Path,
    prepared: PreparedBallGeometry,
    clock: ClipClock,
    code_sha256: str,
) -> dict[str, Any]:
    start = time.perf_counter()
    inputs, source = clip.inputs, clip.media.source
    root = inputs.scene_dir
    current, pending = current_publication(root)
    before = current if pending is None else pending.before
    index = before.index()
    prepared.require_index(index)
    if (
        before.marker() is not None
        or {
            "camera_alignment",
            "player_association",
            "scene_assembly",
            POSITIONS_NODE,
            TRIANGULATION_NODE,
        }
        & index["artifacts"].keys()
    ):
        raise ValueError(
            "Match ball import requires prepared observations before scene assembly"
        )
    before.verify(root)
    manifest = ClipManifest.load(inputs.clip_dir)
    saved = load_ball_positions(
        positions_path, manifest, media_sha256=inputs.media_sha256
    )
    positions = saved.observations
    pinned_positions = prepared.provenance.get("ball_positions_sha256")
    # Earlier prepared scenes bound the annotation to the already fixed cameras.
    matches_geometry = (
        saved.document.metadata == {"camera_geometry_sha256": prepared.reference.sha256}
        if pinned_positions is None
        else positions.sha256 == pinned_positions
    )
    if positions.camera_ids != prepared.alignment.camera_ids or not matches_geometry:
        raise ValueError("Ball annotation disagrees with the prepared camera geometry")
    snapshot = InputSnapshot(
        (*inputs.snapshot.files, (positions_path, positions.sha256))
    )
    identity = {
        "schema": "match_ball_update_v1",
        "source_sha256": prepared.source_sha256,
        "code_sha256": code_sha256,
        "clip_manifest_sha256": inputs.manifest_sha256,
        "external_positions_sha256": positions.sha256,
        "camera_geometry": json_value(prepared.reference),
        "court_calibration": json_value(prepared.calibration),
        "previous_pointer_sha256": document_digest(before),
        "triangulation": dict(ANNOTATION_GEOMETRY_POLICY),
        "camera_clock": clock.document,
    }
    if pending is not None:
        if pending.inputs != identity:
            raise ValueError("Ball publication inputs changed since its receipt")
        with clip_store_lock(root):
            if ScenePointers.read(root) != current:
                raise ValueError("Clip pointers changed during ball publication replay")
            snapshot.assert_unchanged()
            pending.activate(root, current)
        return {
            **pending.statistics,
            "reused_publication": True,
            "pointer_digests": pending.pointer_digests(),
            "elapsed_seconds": time.perf_counter() - start,
        }

    store = ClipStore(root, json_value(source), memory_entries=0)
    calibration = store.load(
        prepared.calibration, ArtifactCodec(CourtCalibrationOutput)
    )
    calibration_done = time.perf_counter()
    uv, used = clock.sample(positions.triangulation_uv, positions.usable)
    # The scene keeps the annotated pixels of each view's own frame. Only the
    # trajectory and its residuals refer to the reference camera's times.
    ball = replace(
        triangulate_annotation_positions(uv, used, prepared.alignment.cameras),
        uv_px=positions.triangulation_uv,
        visibility=positions.usable,
    )
    if not ball.trajectory.valid.any():
        raise ValueError(
            f"{source.clip_id}: annotated ball has no valid triangulated frames"
        )
    triangulation_done = time.perf_counter()

    def stage(
        name: str,
        value: Value,
        codec: type[Value],
        schema: str,
        dependencies: dict[str, ArtifactRef],
        *,
        version: int = 1,
        origin: str = "component",
    ) -> ArtifactRef:
        return store.publish(
            name,
            value,
            ArtifactCodec(codec),
            schema=schema,
            version=version,
            identity={
                **identity,
                "node": name,
                "dependencies": json_value(dependencies),
            },
            dependencies=dependencies,
            provenance={
                "origin": origin,
                "execution": "match_ball_update",
                "geometry": prepared.provenance,
            },
            adopt=False,
        )

    points_ref = stage(
        POSITIONS_NODE,
        positions,
        BallPositionObservations,
        "match_ball_positions",
        {},
        origin="import",
    )
    ball_ref = stage(
        TRIANGULATION_NODE,
        ball,
        BallReconstructionResult,
        "external_ball_trajectory",
        {"positions": points_ref, "alignment": prepared.reference},
    )
    scene = assemble_automatic_scene(
        video_paths=source.paths,
        camera_ids=source.camera_ids,
        info=VideoInfo(source.fps, *source.size, source.num_frames),
        court=calibration.court,
        active_indices=tuple(
            view.source_index for view in calibration.calibration.views
        ),
        geometry=prepared.alignment,
        grouped_people=None,
        skeleton=None,
        players=None,
        ball=ball,
        metadata={
            "status": "partial",
            "dataset_clip_id": source.clip_id,
            "pipeline_contract": DECLARED_PIPELINE_CONTRACT,
            "external_ball": {
                "input_file": positions_path.name,
                "input_sha256": positions.sha256,
                "positions": json_value(points_ref),
                "camera_geometry": json_value(prepared.reference),
                "geometry_provenance": prepared.provenance,
                **(
                    {"annotation": saved.document.metadata["annotation"]}
                    if pinned_positions is not None
                    and saved.document.metadata is not None
                    else {}
                ),
                "status_labels": list(STATES),
                "status_codes": positions.status.tolist(),
                "reported_visibility_labels": list(REPORTED_VISIBILITY),
                "ball_rejection_codes": REJECTION_CODES,
                "triangulation": dict(ANNOTATION_GEOMETRY_POLICY),
                "camera_clock": clock.document,
            },
            "player_reconstruction": {"status": "deferred_to_multiview_tracking"},
        },
    )
    validate_dataset_result(scene, inputs.record)
    scene_ref = stage(
        "scene_assembly",
        scene,
        SceneResult,
        "scene_result",
        {
            "calibration": prepared.calibration,
            "alignment": prepared.reference,
            "ball": ball_ref,
        },
        version=2,
    )
    staged = time.perf_counter()
    stats = {
        **_statistics(positions, ball, used),
        "camera_clock": clock.document["status"],
        "clip_id": source.clip_id,
        "scene_schema_version": scene.schema_version,
        "scene_assembly": json_value(scene_ref),
        "input_sha256": positions.sha256,
        "geometry": prepared.provenance["origin"],
        "prepare_seconds": calibration_done - start,
        "triangulation_seconds": triangulation_done - calibration_done,
        "stage_seconds": staged - triangulation_done,
    }
    receipt = publish_scene_revision(
        root,
        current,
        before,
        {
            POSITIONS_NODE: points_ref,
            TRIANGULATION_NODE: ball_ref,
            "scene_assembly": scene_ref,
        },
        store.load(scene_ref, ArtifactCodec(SceneResult)),
        inputs,
        snapshot,
        identity,
        stats,
    )
    end = time.perf_counter()
    return {
        **receipt.statistics,
        "reused_publication": False,
        "pointer_digests": receipt.pointer_digests(),
        "export_seconds": end - staged,
        "elapsed_seconds": end - start,
    }
