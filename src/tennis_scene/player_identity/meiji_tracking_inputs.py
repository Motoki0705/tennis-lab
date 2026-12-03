"""Resolve the fixed Meiji inputs shared by tracking and identity generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS
from src.tennis_scene.multiview_pose.schema import NODE as CANDIDATE_NODE
from src.tennis_scene.multiview_scene.publication import open_legacy_store
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks, track_store
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import json_value

V5_MANIFEST_SHA256 = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
V5_SUMS_SHA256 = "d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b"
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


def load_meiji_tracking_clips(
    v5: Path, observations_videos: Path
) -> tuple[MeijiTrackingClip, ...]:
    v5, observations_videos = v5.resolve(), observations_videos.resolve()
    manifest = read_pinned_json(v5 / "manifest.json", V5_MANIFEST_SHA256)
    if dual_sha256(v5 / "SHA256SUMS") != V5_SUMS_SHA256:
        raise ValueError("SHA256SUMS differs from the fixed multiview-v5 inventory")
    rows = manifest["clips"]
    if tuple(row["clip_id"] for row in rows) != CLIP_IDS:
        raise ValueError("Expected the 69 fixed multiview-v5 clip IDs in order")

    clips = []
    for row in rows:
        clip_id = row["clip_id"]
        video, name = clip_id.split("/")
        scene_ref = row["scene"]
        scene_path = v5 / scene_ref["path"]
        scene = StoreReader(
            scene_path, document=read_pinned_json(scene_path, scene_ref["sha256"])
        )
        source: ClipSource = restore_type(scene.source, ClipSource)
        metadata_ref = row["clip_json"]
        metadata = read_pinned_json(v5 / metadata_ref["path"], metadata_ref["sha256"])
        if (
            scene.source_sha256 != scene_ref["source_sha256"]
            or document_digest(scene.source) != scene.source_sha256
            or (source.clip_id, source.num_frames, source.fps)
            != (clip_id, row["frames"], row["fps"])
            or metadata["clip_id"] != clip_id
        ):
            raise ValueError(f"{clip_id}: multiview-v5 source timeline mismatch")
        inputs = scene.descriptor(SCENE_INPUTS_NODE)
        pins = inputs["payload"]["pins"]
        observation_root = (
            observations_videos / video / "clips" / name / "annotations/tennis_scene"
        )
        active = StoreReader(observation_root / "scene.json")
        observations = open_legacy_store(observation_root, "before-multiview")
        active.assert_unchanged()
        if (
            pins != inputs["identity"]["pins"]
            or pins["source_sha256"] != scene.source_sha256
            or pins["players_per_side"] != TRACKING_CONFIG.players_per_side
            or active.references.get(SCENE_INPUTS_NODE)
            != scene.references[SCENE_INPUTS_NODE]
            or observations.references.get("scene_assembly") != pins["legacy_scene"]
            or observations.source != scene.source
            or observations.source_sha256 != scene.source_sha256
            or any(
                observations.references.get(node) != ref
                for node, ref in pins["observations"].items()
            )
        ):
            raise ValueError(
                f"{clip_id}: observations disagree with the frozen scene pins"
            )
        clips.append(
            MeijiTrackingClip(
                row,
                source,
                scene,
                inputs,
                observations,
                metadata["global_start_sec"],
                (v5, observations_videos),
            )
        )
    return tuple(clips)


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


def regenerate_tracking(
    clips: tuple[MeijiTrackingClip, ...], candidates: Path, tracking_root: Path
) -> dict[str, ArtifactRef]:
    """Run the standard CPU tracker and return its exact clip references."""
    refs = {}
    for clip in clips:
        clip_id = clip.source.clip_id
        candidate_dir = candidates / clip_id
        candidate = StoreReader(candidate_dir / "scene.json")
        ref = clip.pins["candidates"]
        if (
            candidate.source_sha256 != clip.scene.source_sha256
            or candidate.references.get(CANDIDATE_NODE) != ref
            or candidate.descriptor(CANDIDATE_NODE)["provenance"]["observations"]
            != clip.pins["observations"]
        ):
            raise ValueError(
                f"{clip_id}: pose candidates disagree with the frozen scene pins"
            )
        outputs = tracking_root / clip_id
        saved = track_store(
            candidate_dir,
            outputs,
            TRACKING_CONFIG,
            expected_artifact_id=ref["artifact_id"],
            observations=clip.observations.root,
        )
        if _tracking_spec(clip, outputs) != saved:
            raise ValueError(f"{clip_id}: tracking output changed during generation")
        refs[clip_id] = saved
        print(f"{clip_id} {saved.artifact_id} {saved.sha256}", flush=True)
    return refs


def tracking_manifest(refs: dict[str, ArtifactRef]) -> dict[str, Any]:
    if set(refs) != set(CLIP_IDS):
        raise ValueError("Tracking references must cover all 69 clips")
    document = {
        "schema_version": 1,
        "source_manifest_sha256": V5_MANIFEST_SHA256,
        "clips": json_value(refs),
    }
    return {**document, "tracking_sha256": document_digest(document)}


def read_tracking_manifest(path: Path) -> dict[str, ArtifactRef]:
    document = json.loads(path.read_bytes())
    refs = {clip: ArtifactRef(**ref) for clip, ref in document["clips"].items()}
    if document != tracking_manifest(refs):
        raise ValueError(
            "T2 tracking manifest or content digest disagrees with its clip references"
        )
    return refs


def separate_identity_output(output: Path, *inputs: Path) -> Path:
    """Resolve an output directory without touching any input path."""
    destination = output.resolve()
    for origin in inputs:
        origin = origin.resolve()
        if destination.is_relative_to(origin) or origin.is_relative_to(destination):
            raise ValueError("Output must be separate from each input store")
    return destination
