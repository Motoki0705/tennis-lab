"""Read pinned detector artifacts and triangulate one continuous ball track."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.tennis_scene.generate_dataset.manifest import CLIP_MANIFEST_FILENAME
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
from src.tennis_scene.unsegmented.windows import BallTrack
from src.utils.checksum import dual_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json

_T = TypeVar("_T")


def read_ball_receipt(
    path: Path, *, video_id: str, dataset_sha256: str
) -> dict[str, Any]:
    progress: dict[str, Any] = load_json(path)
    if (
        progress.get("schema") != "unsegmented_components_v1"
        or progress.get("status") != "complete"
        or progress.get("targets") != ["ball_detection", "ball_points"]
        or progress.get("video_id") != video_id
        or progress.get("dataset_sha256") != dataset_sha256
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
    if (ref["schema"], ref["version"]) != (schema, version):
        raise ValueError(f"{source.clip_id}: unexpected {node} schema")
    descriptor = read_component_descriptor(
        root.resolve(), ref, node=node, source_sha256=document_digest(source)
    )
    if (
        descriptor["status"] != "complete"
        or descriptor["execution_key"] != ref["execution_key"]
        or descriptor["provenance"].get("origin") != "component"
    ):
        raise ValueError(
            f"{source.clip_id}: {node} is not a complete executed component"
        )
    if dependencies is not None and descriptor["dependencies"] != dependencies:
        raise ValueError(
            f"{source.clip_id}: {node} refers to different detector inputs"
        )
    value: _T = ArtifactCodec(output_type).load(
        descriptor["payload"], (root / ref["path"]).parent, descriptor["arrays"]
    )
    return value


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
) -> tuple[BallTrack, float, float, list[dict[str, Any]]]:
    dataset = dataset.resolve()
    progress = read_ball_receipt(
        receipt,
        video_id=video_id,
        dataset_sha256=dual_sha256(dataset / "dataset.json"),
    )
    _, prepared = prepare_video_inputs(dataset, video_id)
    if set(progress["clips"]) != {clip.inputs.record.clip_id for clip in prepared}:
        raise ValueError("Ball receipt and dataset clip inventories differ")
    clips = sorted(
        (
            (load_json(clip.inputs.clip_dir / CLIP_MANIFEST_FILENAME), clip)
            for clip in prepared
        ),
        key=lambda item: item[0]["global_start_sec"],
    )
    times, positions, valid, starts, rows = [], [], [], [], []
    fps = clips[0][1].media.source.fps
    frames = 0
    start = previous_end = float(clips[0][0]["global_start_sec"])
    for manifest, clip in clips:
        source = clip.media.source
        if not clip.inputs.record.clip_name.startswith("chunk_"):
            raise ValueError(f"{source.clip_id}: expected exported continuous chunks")
        left, right = (
            float(manifest["global_start_sec"]),
            float(manifest["global_end_sec"]),
        )
        if (
            source.fps != fps
            or abs(left - previous_end) > 1e-6
            or not np.isfinite(right)
            or round((right - left) * fps) != source.num_frames
        ):
            raise ValueError(
                "Ball chunks require one FPS and a contiguous, nonoverlapping range"
            )
        refs = progress["clips"][source.clip_id]
        points = {
            cam: load_component(
                store / source.clip_id,
                f"ball_points/{cam}",
                source,
                refs[f"ball_points/{cam}"]["reference"],
                BallPointsOutput,
                "ball_points",
                5,
                dependencies={"detections": refs[f"ball_detection/{cam}"]["reference"]},
            )
            for cam in source.camera_ids
        }
        result = triangulate_clip(
            source,
            points,
            cameras,
            reprojection_px=reprojection_px,
            min_frames=min_frames,
        )
        times.append(left + np.arange(source.num_frames) / fps)
        positions.append(result.trajectory.positions)
        valid.append(result.trajectory.valid)
        starts.append(frames)
        frames += source.num_frames
        rows.append(
            {
                "clip_id": source.clip_id,
                "frames": source.num_frames,
                "valid_3d": int(result.trajectory.valid.sum()),
                "status": result.status,
            }
        )
        previous_end = right
        clip.inputs.snapshot.assert_unchanged()
    track = BallTrack(
        np.concatenate(times),
        np.concatenate(positions),
        np.concatenate(valid),
        fps,
        tuple(starts),
    )
    return track, start, previous_end, rows
