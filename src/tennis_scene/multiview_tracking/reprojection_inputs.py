"""Load the original detector rows and court gauge pinned by frame pose v1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.multiview_pose.inputs import PoseInputs
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_pose.time_alignment import align_views
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.pipeline.storage.scene_source import scene_source_document

_Output = TypeVar("_Output")


def _read_pinned(
    root: Path,
    node: str,
    refs: dict[str, Any],
    source_sha256: str,
    schema: str,
    version: int,
    output: type[_Output],
    dependencies: dict[str, Any] | None = None,
) -> _Output:
    ref = refs.get(node)
    if not isinstance(ref, dict) or (ref.get("schema"), ref.get("version")) != (
        schema,
        version,
    ):
        raise ValueError(
            f"Frame pose v1 requires a pinned {node} with {schema} v{version}"
        )
    descriptor = read_component_descriptor(
        root, ref, node=node, source_sha256=source_sha256
    )
    if (
        descriptor.get("status") != "complete"
        or descriptor.get("execution_key") != ref["execution_key"]
        or (dependencies is not None and descriptor.get("dependencies") != dependencies)
    ):
        raise ValueError(f"Frame pose reprojection lineage differs for {node}")
    value: _Output = ArtifactCodec(output).load(
        descriptor["payload"], (root / ref["path"]).parent, descriptor["arrays"]
    )
    return value


def load_reprojection_views(
    root: Path,
    source: ClipSource,
    candidates: FramePoseCandidates,
    provenance: dict[str, Any],
) -> ReprojectionViews:
    root = root.resolve()
    source_key = document_digest(scene_source_document(root, source))
    refs, side = provenance.get("observations"), provenance.get("court_side")
    if not isinstance(refs, dict) or not isinstance(side, dict):
        raise ValueError("Frame pose v1 has no pinned observations or court gauge")
    turns = side.get("view_half_turns")
    if (
        not isinstance(turns, list)
        or len(turns) != len(source.camera_ids)
        or any(type(turn) is not bool for turn in turns)
    ):
        raise ValueError("Frame pose v1 court gauge has a different camera axis")
    calibration = _read_pinned(
        root,
        "court_calibration",
        refs,
        source_key,
        "local_court_calibration",
        1,
        CourtCalibrationOutput,
    ).calibration
    if calibration.camera_ids != source.camera_ids or calibration.excluded:
        raise ValueError("Pinned local calibration and candidate cameras differ")
    detections = []
    poses = []
    consumed = {"court_calibration": refs["court_calibration"]}
    for camera in source.camera_ids:
        det_name, pose_name = (
            f"person_detection/{camera}",
            f"person_pose_features/{camera}",
        )
        detections.append(
            _read_pinned(
                root,
                det_name,
                refs,
                source_key,
                "person_detections",
                2,
                PersonDetectionOutput,
                {},
            )
        )
        poses.append(
            _read_pinned(
                root,
                pose_name,
                refs,
                source_key,
                "person_pose_features",
                2,
                PersonPoseFeaturesOutput,
                {"detections": refs[det_name]},
            )
        )
        consumed.update({det_name: refs[det_name], pose_name: refs[pose_name]})
    inputs = PoseInputs(
        source,
        tuple(
            view.camera.half_turned(turn)
            for view, turn in zip(calibration.views, turns, strict=True)
        ),
        tuple(detections),
        tuple(poses),
    )
    if any(
        not np.array_equal(det.frame_offsets, axis)
        for det, axis in zip(
            inputs.detections, candidates.detection_offsets, strict=True
        )
    ):
        raise ValueError(
            "Pinned detection offsets differ from the original candidate rows"
        )
    boxes = tuple(det.boxes_xyxy for det in inputs.detections)
    joints = tuple(pose.keypoints for pose in inputs.poses)
    # Candidates written before the camera clock have no such entry.
    clock = provenance.get("camera_clock")
    if clock is not None:
        joints = align_views(
            ClipClock(clock),
            joints,
            boxes,
            candidates.detection_offsets,
            inputs.source.size,
        )
    return ReprojectionViews(
        inputs.cameras,
        boxes,
        joints,
        document_digest(
            {
                "source": source_key,
                "observations": consumed,
                "court_side": side,
                **({} if clock is None else {"camera_clock": clock}),
            }
        ),
    )
