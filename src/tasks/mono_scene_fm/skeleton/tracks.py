"""Read camera-local observations only. No 3D selection or match identities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.tasks.person_tracking.contracts import DetectionFeatures
from src.tasks.person_tracking.court_linking import (
    LinkingConfig,
    select_linked_candidates,
)
from src.tasks.person_tracking.feature_tracks import evidence_appearance
from src.tasks.person_tracking.linked_timeline import linked_timeline
from src.tasks.person_tracking.sequence import TrackingConfig, track_sequence
from src.tasks.person_tracking.strongsort_offline import AFLink
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tasks.player_association.association.associate import CameraTracks
from src.tasks.player_association.geometry.footpoints import FootpointConfig
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.triangulation import PinholeCamera

from ..features.inputs import MATCH, Row, VideoInputs
from ..generate_dataset.inputs import SOURCE_SIZE, STEP, TIME_BASE

AFLINK = "b35cbeddd3acc48fece820bd640640e6bfb1f5fbf570aa79af26c6a38958daa4"


@dataclass
class Component:
    path: Path
    doc: Row

    @property
    def payload(self) -> Row:
        payload = self.doc["payload"]
        if not isinstance(payload, dict):
            raise ValueError("Expected component payload")
        return payload

    def array(self, ref: Row) -> np.ndarray:
        key = ref["array"]
        path = FileRef.from_manifest(
            self.path.parent, dict(path=key, sha256=self.doc["arrays"][key]["sha256"])
        ).verify()
        array: np.ndarray = np.load(path, allow_pickle=False)
        return array

    def get(self, key: str) -> np.ndarray:
        return self.array(self.payload[key])


class View:
    """``hashes`` names the video and input table that the observations belong to."""

    def __init__(
        self,
        index: FileRef,
        camera: str,
        hashes: dict[str, str],
        *,
        fps: float = TIME_BASE / STEP,
    ):
        self.fps = fps
        self.root = index.path.parent
        self.artifacts = index.read_json()["artifacts"]
        self.camera = camera
        self.hashes = {"scene.json": index.sha256, **hashes}

    @classmethod
    def of_match(cls, source: VideoInputs, row: Row) -> View:
        key = f"clips/{row['clip']}/scene/scene.json"
        return cls(
            FileRef(source.data / MATCH / key, source.hashes[key]),
            row["camera"],
            dict(video=source.hashes[row["media"]], input=row["sha256"]),
        )

    def component(self, name: str) -> Component:
        key = f"{name}/{self.camera}"
        ref = FileRef.from_manifest(self.root, self.artifacts[key])
        doc = ref.read_json()
        if doc["status"] != "complete" or doc["payload"]["camera_id"] != self.camera:
            raise ValueError(f"Invalid camera component {key}")
        self.hashes[key] = ref.sha256
        return Component(ref.path, doc)

    def candidates(
        self, camera: PinholeCamera, checkpoint: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        poses = self.component("person_pose_features")
        detections = self.component("person_detection")
        offsets = detections.get("frame_offsets")
        rows = detections.get("source_rows")
        kp = poses.get("keypoints")
        if not (
            np.array_equal(poses.get("frame_offsets"), offsets)
            and np.array_equal(poses.get("source_rows"), rows)
            and np.array_equal(rows, np.arange(len(kp)))
        ):
            raise ValueError("Detector/pose row mismatch")
        if f"person_tracking/{self.camera}" in self.artifacts:
            tracking = self.component("person_tracking")
            saved = self.component("player_selection")
            if (
                saved.doc["dependencies"]["tracks"]["sha256"]
                != self.hashes[f"person_tracking/{self.camera}"]
            ):
                raise ValueError("Stale player selection")
            rule = saved.payload["diagnostics"]["rule"]
            if LinkingConfig(**rule) != LinkingConfig():
                raise ValueError("Different selection rule")
            raw_box = tracking.get("boxes_xyxy")
            raw_idx = tracking.array(tracking.payload["evidence"]["detection_rows"])
            used = saved.get("selected")
            if not np.array_equal(
                saved.get("raw_track_ids"), tracking.get("track_ids")
            ):
                raise ValueError("Raw tracking order mismatch")
            tracks = saved.payload["tracks"]
            box = saved.array(tracks["boxes_xyxy"])
            selected = saved.array(tracks["evidence"]["detection_rows"])
            if not np.array_equal(saved.array(tracks["observed"]), selected >= 0):
                raise ValueError("Synthetic observation")
        else:
            appearance = self.component("person_appearance_features")
            if not (
                np.array_equal(appearance.get("frame_offsets"), offsets)
                and np.array_equal(appearance.get("source_rows"), rows)
            ):
                raise ValueError("Appearance rows differ from detector")
            boxes = detections.get("boxes_xyxy")
            confidence = detections.get("confidence")
            embeddings = appearance.get("embeddings")
            available = appearance.get("appearance_valid")
            frames = (
                DetectionFeatures(
                    f,
                    rows[start:end],
                    boxes[start:end],
                    confidence[start:end],
                    kp[start:end],
                    embeddings[start:end],
                    available[start:end],
                )
                for f, (start, end) in enumerate(
                    zip(offsets[:-1], offsets[1:], strict=True)
                )
            )
            self.hashes["aflink"] = AFLINK
            result = track_sequence(
                frames,
                fps=self.fps,
                config=TrackingConfig(),
                aflink=AFLink(FileRef(checkpoint, AFLINK).verify()),
            )
            features = evidence_appearance(
                result.boxes,
                result.observed,
                result.evidence,
                SOURCE_SIZE,
                CropSamplingConfig(),
            )
            raw = CameraTracks(
                camera,
                SOURCE_SIZE,
                result.track_ids,
                result.boxes,
                result.observed,
                tuple(features),
            )
            raw_box = result.boxes
            raw_idx = result.evidence.detection_rows
            used, diag = select_linked_candidates(
                raw, self.fps, LinkingConfig(), FootpointConfig()
            )
            grouped, origins = linked_timeline(raw, diag)
            box = grouped.boxes_xyxy
            selected = result.evidence.regroup(origins).detection_rows
        if np.any(
            (selected != -1) & ((selected < offsets[:-1]) | (selected >= offsets[1:]))
        ):
            raise ValueError("Detection outside source frame")
        if np.any(
            (raw_idx != -1) & ((raw_idx < offsets[:-1]) | (raw_idx >= offsets[1:]))
        ):
            raise ValueError("Raw detection outside source frame")
        return box, selected, kp, raw_box, raw_idx, used
