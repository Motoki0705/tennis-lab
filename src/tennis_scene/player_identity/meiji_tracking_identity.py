"""Build GT and audit documents on the selected P axes of the Meiji T2 tracks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS, V4_MANIFEST_SHA256
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.player_identity.export import (
    IdentitySidecarDigests,
    write_identity_outputs,
)
from src.tennis_scene.player_identity.frozen_release import (
    tracked_observation_descriptors,
)
from src.tennis_scene.player_identity.linking import LinkingResult, link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.meiji_benchmark import (
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    REGISTRY_IDS,
    _ground_truth,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    SCENE_INPUTS_NODE,
    V5_MANIFEST_SHA256,
    MeijiTrackingClip,
    tracking_from_ref,
    tracking_manifest,
)
from src.tennis_scene.player_identity.remap_tracking import (
    SelectedTrackRows,
    VisualReview,
    remap_clip,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    PlayerIdentityRow,
    validate_player_identity_rows,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

ANNOTATION_METHOD = "source_rows_remap_of_independent_4view_gt"
ANNOTATION_FILE = "gt_cross_clip.json"
AUDIT_FILE = "gt_tracking_audit.json"
AUTO_LINK_INPUTS_FILE = "auto_link_inputs.json"


@dataclass(frozen=True)
class TrackingAnnotations:
    document: dict[str, Any]
    audit: dict[str, Any]

    def write(self, directory: Path) -> dict[str, str]:
        """Write the annotation and audit and return their exact file digests."""
        audit_path, annotation_path = (
            directory / AUDIT_FILE,
            directory / ANNOTATION_FILE,
        )
        write_json_atomic(audit_path, self.audit)
        write_json_atomic(annotation_path, self.document)
        return {
            "gt_sha256": dual_sha256(annotation_path),
            "audit_sha256": dual_sha256(audit_path),
        }


@dataclass(frozen=True)
class TrackingAutoLinks:
    result: LinkingResult
    config: PlayerIdentityLinkingConfig
    inputs: dict[str, Any]

    def write(
        self, directory: Path, *, base_manifest_sha256: str
    ) -> IdentitySidecarDigests:
        """Stage standard sidecars against a caller-supplied manifest digest."""
        digests = write_identity_outputs(
            directory,
            self.result,
            self.config,
            base_manifest_sha256=base_manifest_sha256,
            tracking_sha256=self.inputs["tracking_sha256"],
            identity_inputs_sha256=document_digest(self.inputs),
        )
        write_json_atomic(directory / AUTO_LINK_INPUTS_FILE, self.inputs)
        return digests


def _v4_rows(v4: Path) -> dict[str, Any]:
    manifest = read_pinned_json(v4 / "manifest.json", V4_MANIFEST_SHA256)
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    if set(rows) != set(CLIP_IDS):
        raise ValueError("GT source manifest has a different clip inventory")
    return rows


def _legacy_selected(
    clip: MeijiTrackingClip,
    v4_root: Path,
    v4_row: dict[str, Any],
    v5_root: Path,
    old_tracking_root: Path,
    old_gt: list[PlayerIdentityRow],
) -> SelectedTrackRows:
    clip_id = clip.source.clip_id
    v4_scene = v4_row["scene"]
    index = read_pinned_json(v4_root / v4_scene["path"], v4_scene["sha256"])
    tracked_ref = clip.scene.references[SCENE_INPUTS_NODE]
    if (
        index["source_sha256"] != clip.scene.source_sha256
        or index["artifacts"][SCENE_INPUTS_NODE] != tracked_ref
        or v4_row["frames"] != clip.source.num_frames
    ):
        raise ValueError(f"{clip_id}: v4 and v5 use different tracked observations")
    old_root = old_tracking_root / clip_id
    old_store = StoreReader(old_root / "scene.json")
    old_ref = clip.pins["tracking"]
    if (
        old_store.source != clip.scene.source
        or old_store.source_sha256 != clip.scene.source_sha256
        or old_store.references[TRACK_NODE] != old_ref
        or old_store.descriptor(TRACK_NODE)["provenance"]["frame_pose_candidates"]
        != clip.pins["candidates"]
    ):
        raise ValueError(f"{clip_id}: old tracking is outside the fixed v4/v5 lineage")
    old = SelectedTrackRows.from_tracks(
        read_tracks(old_root, expected_artifact_id=old_ref["artifact_id"])
    )
    descriptor = clip.inputs_descriptor
    people = descriptor["payload"]["people"]
    saved = unpack_value(
        {"rows": people["source_rows"], "ids": people["grouped"]["identities"]},
        (clip.scene.root / tracked_ref["path"]).parent,
        descriptor["arrays"],
    )
    export_ref = clip.row["exports"]["scene/metadata"]
    metadata = read_pinned_json(v5_root / export_ref["path"], export_ref["sha256"])
    if (
        not np.array_equal(old.source_rows, saved["rows"])
        or not np.array_equal(old.track_ids, saved["ids"])
        or metadata["player_identities"]["per_player"] != old_gt
    ):
        raise ValueError(
            f"{clip_id}: old tracking rows or GT disagree with the frozen P axis"
        )
    for root, row in ((v4_root, v4_row), (v5_root, clip.row)):
        with np.load(
            root / row["exports"]["scene/scene"]["path"], allow_pickle=False
        ) as scene:
            if not np.array_equal(scene["player_track_ids"], old.track_ids):
                raise ValueError(
                    f"{clip_id}: old tracking disagrees with the exported P axis"
                )
    return old


def _reviews(
    document: dict[str, Any] | None, tracking_sha256: str
) -> dict[str, tuple[VisualReview, ...]]:
    if document is None:
        return {}
    if (
        document["schema_version"] != 1
        or document["tracking_sha256"] != tracking_sha256
        or document["method"] != "independent_4view_visual_gt"
        or not set(document["clips"]) <= set(CLIP_IDS)
    ):
        raise ValueError(
            "Visual review does not identify the current T2 tracking inventory"
        )
    return {
        clip: tuple(VisualReview(**item) for item in items)
        for clip, items in document["clips"].items()
    }


def build_tracking_annotations(
    clips: tuple[MeijiTrackingClip, ...],
    tracking_root: Path,
    tracking_refs: dict[str, ArtifactRef],
    *,
    v4: Path,
    v5: Path,
    old_tracking: Path,
    source_gt: Path,
    visual_review: dict[str, Any] | None = None,
) -> TrackingAnnotations:
    """Bind annotation rows and frame evidence to the exact input tracking refs."""
    if tuple(clip.source.clip_id for clip in clips) != CLIP_IDS:
        raise ValueError("Meiji annotation requires all 69 clips in v5 order")
    tracking_sha256 = tracking_manifest(tracking_refs)["tracking_sha256"]
    reviews = _reviews(visual_review, tracking_sha256)
    v4_rows = _v4_rows(v4)
    frozen_gt = _ground_truth(source_gt, list(CLIP_IDS))
    registry = list(REGISTRY_IDS)
    counts: Counter[str] = Counter()
    old_counts: Counter[str] = Counter()
    review_reasons: Counter[str] = Counter()
    annotated = {}
    audited = {}
    exceptions = []
    for clip in clips:
        clip_id = clip.source.clip_id
        old_gt = validate_player_identity_rows(
            frozen_gt[clip_id],
            registry,
            location=clip_id,
            frames=clip.source.num_frames,
        )
        old = _legacy_selected(clip, v4, v4_rows[clip_id], v5, old_tracking, old_gt)
        ref = tracking_refs[clip_id]
        new = SelectedTrackRows.from_tracks(tracking_from_ref(clip, tracking_root, ref))
        result = remap_clip(
            new, old, old_gt, registry, visual_reviews=reviews.get(clip_id, ())
        )
        annotated[clip_id.split("/")[1]] = {
            "clip_id": clip_id,
            "num_frames": clip.source.num_frames,
            "tracking_sha256": ref.sha256,
            "per_player": result.per_player,
        }
        audited[clip_id] = {
            "tracking_sha256": ref.sha256,
            "old_tracking_sha256": clip.pins["tracking"]["sha256"],
            "source_sha256": clip.scene.source_sha256,
            "duplicate_gt_ids": result.duplicate_gt_ids,
            "tracks": result.audit_by_track,
        }
        old_counts.update(row["status"] for row in old_gt)
        counts.update(row["status"] for row in result.per_player)
        for row, track in zip(result.per_player, result.audit_by_track, strict=True):
            reasons = track["unknown_observed_frames_by_reason"]
            review_reasons.update(reasons)
            if row["status"] != "accepted":
                exceptions.append(
                    {
                        "clip_id": clip_id,
                        **row,
                        "duplicate_gt_ids": track["duplicate_gt_ids"],
                        "unknown_observed_frames_by_reason": reasons,
                        "unknown_observed_intervals": track[
                            "unknown_observed_intervals"
                        ],
                    }
                )
    tracks = [track for entry in audited.values() for track in entry["tracks"]]
    windows = [
        window for track in tracks for window in track["unknown_observed_intervals"]
    ]
    statuses = {
        status: {
            "v5": old_counts[status],
            "t2": counts[status],
            "delta": counts[status] - old_counts[status],
        }
        for status in PLAYER_IDENTITY_STATUSES
    }
    common = {
        "identity_scope": IDENTITY_SCOPE,
        "tracking_sha256": tracking_sha256,
        "annotation_sha256": GROUND_TRUTH_SHA256,
        "visual_review_sha256": document_digest(visual_review)
        if visual_review is not None
        else None,
    }
    audit = {
        "schema_version": 1,
        **common,
        "source_manifest_sha256": V5_MANIFEST_SHA256,
        "clips": audited,
        "summary": {
            "by_status": statuses,
            "observed_frames": sum(track["observed_frames"] for track in tracks),
            "unknown_observed_frames_by_reason": dict(review_reasons),
            "unknown_observed_frames": sum(review_reasons.values()),
            "unknown_observed_intervals": len(windows),
            "longest_unknown_observed_interval": max(
                (stop - start for start, stop in windows), default=0
            ),
            "tracks_with_unknown_observations": sum(
                bool(track["unknown_observed_intervals"]) for track in tracks
            ),
            "clips_with_unknown_observations": sum(
                any(track["unknown_observed_intervals"] for track in entry["tracks"])
                for entry in audited.values()
            ),
            "non_accepted_tracks": exceptions,
        },
    }
    return TrackingAnnotations(
        {
            "schema_version": 2,
            **common,
            "benchmark_version": "multiview-v6",
            "base_manifest_sha256": V5_MANIFEST_SHA256,
            "reid_model_independence": True,
            "source": "annotation",
            "method": ANNOTATION_METHOD,
            "margin_kind": "none",
            "statuses": list(PLAYER_IDENTITY_STATUSES),
            "registry_ids": registry,
            "registry_version": 1,
            "audit_sha256": document_digest(audit),
            "clips": annotated,
        },
        audit,
    )


def build_tracking_auto_links(
    clips: tuple[MeijiTrackingClip, ...],
    tracking_root: Path,
    tracking_refs: dict[str, ArtifactRef],
) -> TrackingAutoLinks:
    """Run the production match_default solver from the T2 detector associations."""
    if tuple(clip.source.clip_id for clip in clips) != CLIP_IDS:
        raise ValueError("Meiji auto-link requires all 69 clips in v5 order")
    tracking_sha256 = tracking_manifest(tracking_refs)["tracking_sha256"]
    features = []
    inputs = {}
    for clip in clips:
        clip_id = clip.source.clip_id
        ref = tracking_refs[clip_id]
        tracks = SelectedTrackRows.from_tracks(
            tracking_from_ref(clip, tracking_root, ref)
        )
        threshold = float(
            clip.inputs_descriptor["identity"]["adapter_settings"]["human_threshold"]
        )
        descriptor, evidence = tracked_observation_descriptors(
            clip.source,
            tracks,
            clip.observations,
            clip.pins["observations"],
            start_sec=clip.start_sec,
            tracking_sha256=ref.sha256,
            visibility_threshold=threshold,
        )
        features.append(descriptor)
        inputs[clip_id] = {**evidence, "visibility_threshold": threshold}
    config = PlayerIdentityLinkingConfig.preset("match_default")
    result = link_players(
        features,
        config,
        identity_scope=IDENTITY_SCOPE,
        warmup_roster_size=len(REGISTRY_IDS),
    )
    return TrackingAutoLinks(
        result,
        config,
        {
            "schema_version": 1,
            "source": "auto_link",
            "preset": "match_default",
            "tracking_sha256": tracking_sha256,
            "clips": inputs,
        },
    )
