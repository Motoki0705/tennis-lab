"""Prepare and verify the camera geometry used by the match reconstruction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from src.tasks.court_side.hypothesis import NO_CONSISTENT_HYPOTHESIS
from src.tennis_scene.ball_positions import (
    BallPositionObservations,
    load_ball_positions,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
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
from src.tennis_scene.pipeline.components.court.court_side import CourtSideInput
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipArtifactReader,
    ClipStore,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import (
    assert_current_component_lineage,
    has_scene_index_schema,
)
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
from src.utils.checksum import dual_sha256
from src.utils.io import json_value

# The saved experiment reader still uses this label for historical artifacts.
SAVED_GEOMETRY = "saved_camera_alignment"
SHARED_GEOMETRY = "calibration_and_shared_ball_court_side"
SHARED_ALIGNMENT_NODE = "external_ball_camera_geometry"


def _calibration_reference(directory: Path, source_digest: str) -> ArtifactRef:
    index = json.loads((directory / "scene.json").read_bytes())
    if (
        not has_scene_index_schema(index)
        or document_digest(index["source"]) != source_digest
        or index["source_sha256"] != source_digest
    ):
        raise ValueError("Court calibration disagrees with the annotated clip source")
    raw = index["artifacts"]["court_calibration"]
    ref = ArtifactRef(**raw)
    if (ref.schema, ref.version) != ("local_court_calibration", 1):
        raise ValueError(
            "Expected local court calibration for annotated ball observations"
        )
    assert_current_component_lineage(index, directory, {"court_calibration": raw})
    return ref


@dataclass(frozen=True)
class AnnotatedBallSideInputs:
    directory: Path
    source: ClipSource
    source_digest: str
    calibration: ArtifactRef
    positions_path: Path
    positions: BallPositionObservations
    evidence: ClassVar[Literal["ball"]] = "ball"

    @classmethod
    def read(
        cls, clip: PreparedDatasetClip, positions_path: Path
    ) -> AnnotatedBallSideInputs:
        inputs, source = clip.inputs, clip.media.source
        directory = inputs.scene_dir
        source_digest = document_digest(scene_source_document(directory, source))
        calibration = _calibration_reference(directory, source_digest)
        saved = load_ball_positions(
            positions_path,
            ClipManifest.load(inputs.clip_dir),
            media_sha256=inputs.media_sha256,
        )
        if saved.observations.camera_ids != source.camera_ids or (
            saved.document.metadata or {}
        ).get("media_sha256") != dict(inputs.media_sha256):
            raise ValueError(
                f"{source.clip_id}: ball annotation disagrees with the clip media"
            )
        return cls(
            directory,
            source,
            source_digest,
            calibration,
            positions_path,
            saved.observations,
        )

    @property
    def digest(self) -> str:
        digest: str = document_digest(
            {
                "source_sha256": self.source_digest,
                "calibration": json_value(self.calibration),
                "ball_positions_sha256": self.positions.sha256,
            }
        )
        return digest

    def _load_calibration(self) -> CourtCalibrationOutput:
        reader = ClipArtifactReader(
            self.directory, self.source_digest, memory_entries=0
        )
        return reader.load(self.calibration, ArtifactCodec(CourtCalibrationOutput))

    def assert_current(self) -> None:
        if (
            _calibration_reference(self.directory, self.source_digest)
            != self.calibration
            or dual_sha256(self.positions_path) != self.positions.sha256
        ):
            raise ValueError(f"Court side inputs changed: {self.source.clip_id}")
        self._load_calibration()

    def assemble(self) -> CourtSideInput:
        calibration = self._load_calibration()
        views = [view.source_index for view in calibration.calibration.views]
        uv = self.positions.triangulation_uv[views]
        visible = self.positions.usable[views]
        # The annotation reader only marks rows with in-image coordinates usable.
        balls = GroupedObservations(
            np.array([0], np.int64),
            uv[None, :, :, None, :],
            visible[None, :, :, None].astype(np.float32),
            visible[None, :, :, None],
            np.where(visible[None], 0, -1).astype(np.int64),
        )
        return CourtSideInput(self.source, calibration, balls)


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


def require_match_side(side: VideoCourtSideArtifact, clip_id: str) -> dict[str, Any]:
    """Return the clip's verdict when the video decision may orient its cameras.

    A clip with too little evidence uses the video decision and carries a warning.
    Observations that fit no orientation stop here, because the match command
    triangulates without a later reprojection check. An undecided video and a clip
    that contradicts the video also stop.
    """
    fits_none = side.clips[clip_id].standalone.reason == NO_CONSISTENT_HYPOTHESIS
    side.require_clip(clip_id, "fail" if fits_none else "warn")
    verdict: dict[str, Any] = side.clip_verdict(clip_id, "warn")
    return verdict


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
    clip: PreparedDatasetClip,
    pinned: PinnedBallCourt,
    code: str,
    *,
    positions_path: Path | None = None,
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
    verdict = require_match_side(pinned.side, source.clip_id)
    pin = (
        PinnedSideInputs.from_store(root)
        if positions_path is None
        else AnnotatedBallSideInputs.read(clip, positions_path)
    )
    if pin.source != source or pin.digest != decision.input_revisions[source.clip_id]:
        raise ValueError(
            "Saved calibration and ball observations differ from the pinned side inputs"
        )
    store = ClipStore(root, json_value(source), memory_entries=0)
    calibration_ref = (
        pin.calibration
        if isinstance(pin, AnnotatedBallSideInputs)
        else ArtifactRef(**pin.references["court_calibration"])
    )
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
        "shared_side_clip_verdict": verdict,
        "side_input_digest": pin.digest,
        "ball_observations_digest": pinned.side.clips[
            source.clip_id
        ].observations_digest,
    }
    if isinstance(pin, AnnotatedBallSideInputs):
        provenance["ball_positions_sha256"] = pin.positions.sha256
    clip.inputs.snapshot.assert_unchanged()
    pin.assert_current()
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
