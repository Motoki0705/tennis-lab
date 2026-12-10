"""Prepare and verify the camera geometry shared by annotation and ball import."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CameraGeometryResult,
    describe_camera_geometry,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipArtifactReader,
    ClipStore,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_source import scene_source_document
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.store import (
    VideoCourtArtifact,
    VideoCourtStore,
)
from src.tennis_scene.pipeline.video_court_side.artifact import (
    VideoCourtSideArtifact,
    require_accepted_courts,
    shared_calibration_digest,
)
from src.tennis_scene.pipeline.video_court_side.inputs import PinnedSideInputs
from src.utils.io import json_value

# The saved experiment reader still uses this label for historical artifacts.
SAVED_GEOMETRY = "saved_camera_alignment"
SHARED_GEOMETRY = "calibration_and_shared_ball_court_side"
SHARED_ALIGNMENT_NODE = "external_ball_camera_geometry"


@dataclass(frozen=True)
class PinnedBallCourt:
    side: VideoCourtSideArtifact
    court: VideoCourtArtifact

    @classmethod
    def load(
        cls,
        side_store: Path,
        side_digest: str,
        court_store: Path,
        drift_store: Path | None,
    ) -> PinnedBallCourt:
        side = VideoCourtSideArtifact.load(side_store, side_digest)
        if side.decision.evidence != "ball":
            raise ValueError("Match geometry requires a ball-based shared court side")
        side.output()
        court = VideoCourtStore(court_store).load(side.decision.court_digest)
        drift = side.decision.court_drift_digest
        if (drift_store is None) != (drift is None):
            raise ValueError("Drift store must match the pinned ball court side")
        if drift_store is not None and drift is not None:
            court = load_video_drift(court, DriftReference(drift_store, drift))
        side.check_court(court, "warn")
        return cls(side, court)


@dataclass(frozen=True)
class PreparedBallGeometry:
    reference: ArtifactRef
    calibration: ArtifactRef
    source_sha256: str
    alignment: CameraGeometryResult

    @property
    def provenance(self) -> dict[str, Any]:
        value: dict[str, Any] = self.alignment.document["side_validation"]
        return value

    @property
    def camera_sides(self) -> dict[str, int]:
        return {
            camera.camera_id: -1 if camera.center[1] < 0 else 1
            for camera in self.alignment.cameras
        }

    def require_index(self, index: dict[str, Any]) -> None:
        if (
            document_digest(index["source"]) != self.source_sha256
            or index["source_sha256"] != self.source_sha256
            or index["artifacts"].get(SHARED_ALIGNMENT_NODE)
            != json_value(self.reference)
            or index["artifacts"].get("court_calibration")
            != json_value(self.calibration)
        ):
            raise ValueError("Scene index disagrees with the prepared ball geometry")


def _aligned(
    calibration: CourtCalibrationOutput, provenance: dict[str, Any]
) -> CameraGeometryResult:
    turns = tuple(provenance["view_half_turns"])
    return describe_camera_geometry(
        calibration.calibration,
        calibration.reference_camera,
        turns,
        tuple(
            view.camera.half_turned(turn)
            for view, turn in zip(calibration.calibration.views, turns, strict=True)
        ),
        provenance,
    )


def prepare_ball_geometry(
    clip: PreparedDatasetClip, pinned: PinnedBallCourt, code: str
) -> ArtifactRef:
    source, root = clip.media.source, clip.inputs.scene_dir
    decision = pinned.side.decision
    pinned.court.check_source(source)
    if (
        source.clip_id not in pinned.side.clips
        or source.camera_ids != decision.camera_ids
        or source.camera_ids != clip.inputs.camera_ids
        or (clip.inputs.record.match_id, clip.inputs.record.match_id)
        != (decision.dataset_id, decision.video_id)
        or {video.camera_id: video.sha256 for video in source.videos}
        != clip.inputs.media_sha256
    ):
        raise ValueError(
            "Clip and camera order disagree with the pinned ball court side"
        )
    require_accepted_courts(pinned.court, (source.clip_id,), "warn")
    pinned.side.require_clip(source.clip_id, "warn")
    pin = PinnedSideInputs.from_store(root)
    if pin.source != source or pin.digest != decision.input_revisions[source.clip_id]:
        raise ValueError(
            "Saved calibration and ball observations differ from the pinned side inputs"
        )
    pin.verify_arrays()
    store = ClipStore(root, json_value(source), memory_entries=0)
    calibration_ref = ArtifactRef(**pin.references["court_calibration"])
    calibration = store.load(calibration_ref, ArtifactCodec(CourtCalibrationOutput))
    if (
        calibration.calibration.camera_ids != source.camera_ids
        or calibration.calibration.excluded
        or calibration.reference_camera != decision.reference_camera
        or shared_calibration_digest(source, calibration, pinned.court)
        != decision.calibration_digest
    ):
        raise ValueError("Camera matrices differ from the pinned ball court side")
    side = pinned.side.output()
    provenance = {
        "origin": SHARED_GEOMETRY,
        "side_evidence": decision.evidence,
        "shared_side_digest": pinned.side.digest,
        "shared_side_diagnostics_digest": decision.diagnostics_digest,
        "shared_court_digest": decision.court_digest,
        "shared_court_drift_digest": decision.court_drift_digest,
        "calibration_digest": decision.calibration_digest,
        "reference_camera": side.reference_camera,
        "view_half_turns": list(side.view_half_turns),
        "shared_side_clip_verdict": pinned.side.clip_verdict(source.clip_id, "warn"),
        "side_input_digest": pin.digest,
        "ball_observations_digest": pinned.side.clips[
            source.clip_id
        ].observations_digest,
    }
    clip.inputs.snapshot.assert_unchanged()
    if store.active("court_calibration") != calibration_ref:
        raise ValueError("Calibration changed during ball geometry preparation")
    return store.publish(
        SHARED_ALIGNMENT_NODE,
        CameraAlignmentOutput(_aligned(calibration, provenance)),
        ArtifactCodec(CameraAlignmentOutput),
        schema="aligned_cameras",
        version=1,
        identity={
            "clip_manifest_sha256": clip.inputs.manifest_sha256,
            "code_sha256": code,
            "calibration": json_value(calibration_ref),
            "geometry": provenance,
        },
        dependencies={"calibration": calibration_ref},
        provenance=provenance,
    )


def read_prepared_geometry(
    clip: PreparedDatasetClip, reference: ArtifactRef
) -> PreparedBallGeometry:
    """Read the exact preparation pinned by progress, even during pointer recovery."""
    source, root = clip.media.source, clip.inputs.scene_dir
    source_sha256 = document_digest(scene_source_document(root, source))
    store = ClipArtifactReader(root, source_sha256)
    descriptor = store.descriptor(reference)
    identity = descriptor["identity"]
    calibration_ref = ArtifactRef(**descriptor["dependencies"]["calibration"])
    provenance = descriptor["provenance"]
    if (
        (descriptor["node"], reference.schema, reference.version, descriptor["status"])
        != (SHARED_ALIGNMENT_NODE, "aligned_cameras", 1, "complete")
        or document_digest(identity) != reference.execution_key
        or identity["clip_manifest_sha256"] != clip.inputs.manifest_sha256
        or identity["calibration"] != json_value(calibration_ref)
        or identity["geometry"] != provenance
        or provenance["origin"] != SHARED_GEOMETRY
        or provenance["side_evidence"] != "ball"
    ):
        raise ValueError("Invalid prepared ball geometry identity")
    calibration = store.load(calibration_ref, ArtifactCodec(CourtCalibrationOutput))
    geometry = store.load(reference, ArtifactCodec(CameraAlignmentOutput)).geometry
    if (
        geometry is None
        or calibration.calibration.camera_ids != source.camera_ids
        or tuple(view.source_index for view in calibration.calibration.views)
        != tuple(range(len(source.camera_ids)))
        or provenance["reference_camera"] != calibration.reference_camera
        or json_value(geometry) != json_value(_aligned(calibration, provenance))
    ):
        raise ValueError(
            "Prepared camera order, orientation or matrices disagree with calibration"
        )
    prepared = PreparedBallGeometry(reference, calibration_ref, source_sha256, geometry)
    prepared.require_index(json.loads((root / "scene.json").read_bytes()))
    return prepared
