"""Read pinned detector artifacts and triangulate one continuous ball track."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.tennis_scene.clip_studio.timeline import ExportFrameGrid
from src.tennis_scene.generate_dataset.manifest import CLIP_MANIFEST_FILENAME
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsOutput
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
    reconstruct_ball,
    single_ball_observations,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.input_assembly.observations import gather_balls
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.unsegmented.media import (
    MEDIA_BINDING,
    chunk_frame_spans,
    media_inputs_digest,
    read_media_binding,
)
from src.tennis_scene.unsegmented.windows import BallTrack
from src.utils.checksum import dual_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json

_T = TypeVar("_T")
COMPONENT_RECEIPT_SCHEMA = "unsegmented_components_v2"


def read_ball_receipt(
    path: Path, *, video_id: str, inputs_sha256: str
) -> dict[str, Any]:
    progress: dict[str, Any] = load_json(path)
    if (
        progress.get("schema") != COMPONENT_RECEIPT_SCHEMA
        or progress.get("status") != "complete"
        or progress.get("targets") != ["ball_detection", "ball_points"]
        or progress.get("video_id") != video_id
        or progress.get("inputs_sha256") != inputs_sha256
    ):
        raise ValueError("Ball receipt must be complete and pin the chunk dataset")
    return progress


def load_alignment(path: Path, pin: str) -> CameraAlignmentOutput:
    if dual_sha256(path) != pin:
        raise ValueError("Fixed camera alignment SHA-256 mismatch")
    document = load_json(path)
    if (
        document["output_schema"] != "aligned_cameras"
        or document["output_version"] != 1
        or document["status"] != "complete"
        or document["provenance"].get("origin") != "component"
    ):
        raise ValueError("Expected a complete aligned_cameras v1 descriptor")
    output = ArtifactCodec(CameraAlignmentOutput).load(
        document["payload"], path.parent, document["arrays"]
    )
    if output.geometry is None:
        raise ValueError("Fixed camera alignment has no camera geometry")
    return output


def _executed_descriptor(
    root: Path,
    node: str,
    source: ClipSource,
    ref: Mapping[str, Any],
    schema: str,
    version: int,
) -> dict[str, Any]:
    if (ref["schema"], ref["version"]) != (schema, version):
        raise ValueError(f"{source.clip_id}: unexpected {node} schema")
    descriptor: dict[str, Any] = read_component_descriptor(
        root.resolve(), ref, node=node, source_sha256=document_digest(source)
    )
    if (
        descriptor["status"] != "complete"
        or descriptor["execution_key"] != ref["execution_key"]
        or descriptor.get("provenance", {}).get("origin") != "component"
    ):
        raise ValueError(
            f"{source.clip_id}: {node} requires completed component execution, got "
            f"{descriptor['status']}/{descriptor.get('provenance', {}).get('origin')}"
        )
    return descriptor


def load_component(
    root: Path,
    node: str,
    source: ClipSource,
    ref: Mapping[str, Any],
    output_type: type[_T],
    schema: str,
    version: int,
    *,
    dependencies: Mapping[str, Any] | None = None,
) -> _T:
    descriptor = _executed_descriptor(root, node, source, ref, schema, version)
    if dependencies is not None and descriptor["dependencies"] != dependencies:
        raise ValueError(
            f"{source.clip_id}: {node} refers to different detector inputs"
        )
    value: _T = ArtifactCodec(output_type).load(
        descriptor["payload"], (root / ref["path"]).parent, descriptor["arrays"]
    )
    return value


def load_detector_points(
    root: Path, source: ClipSource, references: Mapping[str, Any]
) -> dict[str, BallPointsOutput]:
    points = {}
    model_class = f"{BallDetectionModule.__module__}.{BallDetectionModule.__qualname__}"
    for camera in source.camera_ids:
        detector, selector = f"ball_detection/{camera}", f"ball_points/{camera}"
        detector_ref = references[detector]
        descriptor = _executed_descriptor(
            root, detector, source, detector_ref, "ball_detections", 2
        )
        identity = descriptor.get("identity", {})
        settings = identity.get("settings", {})
        if (
            identity.get("component_class") != model_class
            or settings.get("config", {}).get("method") != "model"
            or "ball" not in settings.get("models", {})
            or descriptor["dependencies"]
        ):
            raise ValueError(
                f"{source.clip_id}: {detector} requires ball model inference provenance"
            )
        points[camera] = load_component(
            root,
            selector,
            source,
            references[selector],
            BallPointsOutput,
            "ball_points",
            5,
            dependencies={"detections": detector_ref},
        )
    return points


def triangulate_clip(
    source: ClipSource,
    points: Mapping[str, BallPointsOutput],
    cameras: tuple[PinholeCamera, ...],
    *,
    reprojection_px: float,
    min_frames: int,
) -> BallReconstructionResult:
    if tuple(c.camera_id for c in cameras) != source.camera_ids:
        raise ValueError("Fixed camera alignment and the media camera axis differ")
    observations = single_ball_observations(
        gather_balls(
            source, {f"ball_{camera}": points[camera] for camera in source.camera_ids}
        ),
        threshold=0.0,
    )
    return reconstruct_ball(
        observations,
        cameras,
        fps=source.fps,
        reprojection_px=reprojection_px * source.pixel_threshold_scale,
        min_frames=min_frames,
    )


def triangulate_chunks(
    dataset: Path,
    video_id: str,
    store: Path,
    receipt: Path,
    cameras: tuple[PinholeCamera, ...],
    *,
    reprojection_px: float = 20.0,
    min_frames: int = 5,
) -> tuple[BallTrack, float, float, list[dict[str, Any]], dict[str, Any]]:
    dataset = dataset.resolve()
    binding_path = dataset / MEDIA_BINDING
    index = dataset / "dataset.json"
    index_pin = dual_sha256(index)
    dataset_id, prepared = prepare_video_inputs(dataset, video_id)
    binding, binding_pin = read_media_binding(dataset, dataset_id, video_id, "chunk")
    progress = read_ball_receipt(
        receipt,
        video_id=video_id,
        inputs_sha256=media_inputs_digest(index_pin, binding_pin, prepared),
    )
    if set(progress["clips"]) != {clip.inputs.record.clip_id for clip in prepared}:
        raise ValueError("Ball receipt and dataset clip inventories differ")
    clip_by_id = {clip.inputs.record.clip_id: clip for clip in prepared}
    spans = chunk_frame_spans(
        [load_json(clip.inputs.clip_dir / CLIP_MANIFEST_FILENAME) for clip in prepared],
        binding,
    )
    times, positions, valid, starts, rows = [], [], [], [], []
    grid = ExportFrameGrid(binding["frame_origin_sec"], binding["recording"]["fps"])
    previous_stop = 0
    for key, (first, stop) in spans.items():
        clip = clip_by_id[key]
        source = clip.media.source
        if not clip.inputs.record.clip_name.startswith("chunk_"):
            raise ValueError(f"{source.clip_id}: expected exported continuous chunks")
        refs = {
            node: row["reference"]
            for node, row in progress["clips"][source.clip_id].items()
        }
        points = load_detector_points(store / source.clip_id, source, refs)
        result = triangulate_clip(
            source,
            points,
            cameras,
            reprojection_px=reprojection_px,
            min_frames=min_frames,
        )
        times.append(grid.origin_sec + np.arange(first, stop) / grid.fps)
        positions.append(result.trajectory.positions)
        valid.append(result.trajectory.valid)
        starts.append(first)
        rows.append(
            {
                "clip_id": source.clip_id,
                "frames": source.num_frames,
                "valid_3d": int(result.trajectory.valid.sum()),
                "status": result.status,
            }
        )
        previous_stop = stop
        clip.inputs.snapshot.assert_unchanged()
    if dual_sha256(binding_path) != binding_pin or dual_sha256(index) != index_pin:
        raise ValueError("Chunk dataset changed during window selection")
    track = BallTrack(
        np.concatenate(times),
        np.concatenate(positions),
        np.concatenate(valid),
        grid.fps,
        tuple(starts),
    )
    return track, grid.origin_sec, grid.time(previous_stop), rows, binding
