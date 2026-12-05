"""Resolve the fixed Meiji inputs shared by tracking and identity generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value

V5_MANIFEST_SHA256 = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
TRACKING_CONFIG = TrackingConfig(players_per_side=2)
SCENE_INPUTS_NODE = "multiview_scene_inputs"
AUTO_LINK_INPUTS_FILE = "auto_link_inputs.json"
COMPARISON_FILE = "identity_comparison.json"


@dataclass(frozen=True)
class MeijiTrackingClip:
    row: dict[str, Any]
    source: ClipSource
    scene: StoreReader
    inputs_descriptor: dict[str, Any]
    observations: StoreReader
    start_sec: float
    input_roots: tuple[Path, Path]

    @property
    def pins(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.inputs_descriptor["payload"]["pins"])


def _tracking_spec(clip: MeijiTrackingClip, path: Path) -> ArtifactRef:
    store = StoreReader(path / "scene.json")
    ref = store.references[TRACK_NODE]
    desc = store.descriptor(TRACK_NODE)
    provenance = desc["provenance"]
    reprojection = provenance.get("observation_reassignment", {})
    if (
        store.source_sha256 != clip.scene.source_sha256
        or store.source != clip.scene.source
        or ref == clip.pins["tracking"]
        or provenance["frame_pose_candidates"] != clip.pins["candidates"]
        or provenance["config"] != json_value(TRACKING_CONFIG)
        or "appearance" in provenance
        or reprojection.get("reprojection_evidence") != "provided"
    ):
        raise ValueError(
            f"{clip.source.clip_id}: tracking is outside the fixed T2 recipe"
        )
    return ArtifactRef(**ref)


def tracking_from_ref(
    clip: MeijiTrackingClip, tracking_root: Path, ref: ArtifactRef
) -> PoseTracks:
    """Read the adopted T2 tracking revision, checking its frozen source pins."""
    path = tracking_root / clip.source.clip_id
    if _tracking_spec(clip, path) != ref:
        raise ValueError(f"{clip.source.clip_id}: T2 tracking reference changed")
    return read_tracks(path, expected_artifact_id=ref.artifact_id)


def tracking_manifest(refs: dict[str, ArtifactRef]) -> dict[str, Any]:
    if set(refs) != set(CLIP_IDS):
        raise ValueError("Tracking references must cover all 69 clips")
    document = {
        "schema_version": 1,
        "source_manifest_sha256": V5_MANIFEST_SHA256,
        "clips": json_value(refs),
    }
    return {**document, "tracking_sha256": document_digest(document)}


def separate_identity_output(output: Path, *inputs: Path) -> Path:
    """Resolve an output directory without touching any input path."""
    destination = output.resolve()
    for origin in inputs:
        origin = origin.resolve()
        if destination.is_relative_to(origin) or origin.is_relative_to(destination):
            raise ValueError("Output must be separate from each input store")
    return destination
