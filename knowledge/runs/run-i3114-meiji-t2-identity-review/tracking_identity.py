"""Build GT and audit documents on the selected P axes of the Meiji T2 tracks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.v4_reader import MEIJI_V4_MANIFEST_SHA256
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
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    AUTO_LINK_INPUTS_FILE,
    CLIP_IDS,
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    REGISTRY_IDS,
    SCENE_INPUTS_NODE,
    V5_MANIFEST_SHA256,
    MeijiTrackingClip,
    separate_identity_output,
    tracking_from_ref,
    tracking_manifest,
)
from src.tennis_scene.player_identity.remap_tracking import (
    SelectedTrackRows,
    remap_clip,
)
from src.tennis_scene.player_identity.tracking_sidecars import (
    annotation_tracking_pins,
    input_tracking_pins,
    read_reviewed_annotation,
    tracking_pins,
    validate_release_tracking,
)
from src.tennis_scene.player_identity.visual_review import (
    VisualReviewInput,
    read_visual_review,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    PlayerIdentityRow,
    validate_identity_digest,
    validate_player_identity_rows,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

ANNOTATION_METHOD = "source_rows_remap_of_independent_4view_gt"
ANNOTATION_FILE = "gt_cross_clip.json"
AUDIT_FILE = "gt_tracking_audit.json"
_MIXED_GT_CLIP = "video_000/clip_062"
_MIXED_GT_INTERVALS = {"player_04": [0, 271], "player_02": [271, 430]}


@dataclass(frozen=True)
class TrackingAnnotations:
    document: dict[str, Any]
    audit: dict[str, Any]
    input_paths: tuple[Path, ...]

    def write(self, directory: Path) -> dict[str, str]:
        """Write the annotation and audit and return their exact file digests."""
        directory = separate_identity_output(directory, *self.input_paths)
        for field in ("visual_review_sha256", "review_bundle_sha256"):
            validate_identity_digest(
                self.document.get(field), location=f"annotation {field}"
            )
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
    input_paths: tuple[Path, ...]

    def write(
        self,
        directory: Path,
        *,
        base_manifest_sha256: str,
        release_manifest: Path | None = None,
    ) -> IdentitySidecarDigests:
        """Stage links or bind them to the verified tracking inputs of a release."""
        directory = separate_identity_output(
            directory,
            *self.input_paths,
            *((release_manifest.parent,) if release_manifest is not None else ()),
        )
        if release_manifest is not None:
            validate_release_tracking(
                release_manifest,
                base_manifest_sha256,
                input_tracking_pins(self.inputs),
                annotation_sha256=self.inputs["annotation_file_sha256"],
            )
        elif base_manifest_sha256 != self.inputs["tracking_sha256"]:
            raise ValueError("Release-bound auto-links require the pinned V6 manifest")
        inputs_path = directory / AUTO_LINK_INPUTS_FILE
        write_json_atomic(inputs_path, self.inputs)
        return write_identity_outputs(
            directory,
            self.result,
            self.config,
            base_manifest_sha256=base_manifest_sha256,
            tracking_sha256=self.inputs["tracking_sha256"],
            identity_inputs_sha256=dual_sha256(inputs_path),
        )


def _ground_truth(
    path: Path, clip_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    evidence = read_pinned_json(path, GROUND_TRUTH_SHA256)
    clips = evidence["clips"]
    if (
        evidence["schema_version"] != 1
        or evidence["identity_scope"] != IDENTITY_SCOPE
        or evidence["benchmark_version"] != "multiview-v4"
        or evidence["benchmark_manifest_sha256"] != MEIJI_V4_MANIFEST_SHA256
        or evidence["reid_model_independence"] is not True
        or set(evidence["player_definitions"]) != set(REGISTRY_IDS)
        or set(clips) != {clip.split("/")[1] for clip in clip_ids}
    ):
        raise ValueError("Independent player identity GT disagrees with the fixed benchmark")
    links = {}
    mixed = []
    for clip_id in clip_ids:
        clip = clips[clip_id.split("/")[1]]
        players = clip["players"]
        if clip["clip_id"] != clip_id or len(players) != len(REGISTRY_IDS):
            raise ValueError(f"Invalid GT clip ID or player count: {clip_id}")
        per_player = []
        accepted = set()
        for index, player in enumerate(players):
            if type(player["local_player_id"]) is not int or player["local_player_id"] != index:
                raise ValueError(f"GT local player IDs disagree with P-axis order: {clip_id}")
            gid, purity, intervals = (
                player["gt_global_player_id"], player["purity"], player["mixed_interval"],
            )
            if purity == "mixed" and player["status"] == "uncertain" and gid is None:
                if intervals != _MIXED_GT_INTERVALS:
                    raise ValueError(f"Unexpected mixed-track GT intervals: {clip_id}")
                mixed.append((clip_id, index))
                status, reason = "mixed_track", "upstream_mixed_track"
                frame_intervals = [
                    {"start_frame": start, "end_frame": stop, "global_player_id": identity}
                    for identity, (start, stop) in sorted(intervals.items(), key=lambda item: item[1])
                ]
            elif (
                purity == "pure" and player["status"] == "confirmed"
                and gid in REGISTRY_IDS and gid not in accepted and intervals is None
            ):
                status, reason = "accepted", "independent_4view_visual_gt"
                accepted.add(gid)
                frame_intervals = []
            else:
                raise ValueError(f"Unexpected or duplicate player identity GT: {clip_id} P={index}")
            per_player.append({
                "local_player_index": index, "player_track_id": player["scene_track_id"],
                "status": status, "global_player_id": gid, "purity": purity,
                "frame_intervals": frame_intervals, "reason": reason,
            })
        links[clip_id] = per_player
    if mixed != [(_MIXED_GT_CLIP, 0)]:
        raise ValueError(f"Expected the single mixed GT node {_MIXED_GT_CLIP}/p0: got {mixed}")
    return links


def _v4_rows(v4: Path) -> dict[str, Any]:
    manifest = read_pinned_json(v4 / "manifest.json", MEIJI_V4_MANIFEST_SHA256)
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
    for version, root, row in (("v4", v4_root, v4_row), ("v5", v5_root, clip.row)):
        scene_ref = row["exports"]["scene/scene"]
        scene_path = root / scene_ref["path"]
        with scene_path.open("rb") as archive:
            if file_digest(archive, "sha256").hexdigest() != scene_ref["sha256"]:
                raise ValueError(
                    f"{clip_id}: {version} scene archive SHA-256 mismatch: {scene_path}"
                )
            archive.seek(0)
            with np.load(archive, allow_pickle=False) as scene:
                if not np.array_equal(scene["player_track_ids"], old.track_ids):
                    raise ValueError(
                        f"{clip_id}: old tracking disagrees with the exported P axis"
                    )
    return old


def build_tracking_annotations(
    clips: tuple[MeijiTrackingClip, ...],
    tracking_root: Path,
    tracking_refs: dict[str, ArtifactRef],
    *,
    v4: Path,
    v5: Path,
    old_tracking: Path,
    source_gt: Path,
    visual_review: VisualReviewInput | None = None,
) -> TrackingAnnotations:
    """Bind annotation rows and frame evidence to the exact input tracking refs."""
    if tuple(clip.source.clip_id for clip in clips) != CLIP_IDS:
        raise ValueError("Meiji annotation requires all 69 clips in v5 order")
    tracking_sha256 = tracking_manifest(tracking_refs)["tracking_sha256"]
    reviews = (
        read_visual_review(
            visual_review, tracking_sha256=tracking_sha256, registry_ids=REGISTRY_IDS
        )
        if visual_review is not None
        else {}
    )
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
            "tracking_artifact_id": ref.artifact_id,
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
        "visual_review_sha256": visual_review.sha256
        if visual_review is not None
        else None,
        "review_bundle_sha256": visual_review.bundle_sha256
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
        tuple(
            path.resolve()
            for path in (
                *clips[0].input_roots,
                v4,
                v5,
                old_tracking,
                source_gt,
                tracking_root,
                *(
                    (visual_review.path, visual_review.bundle)
                    if visual_review is not None
                    else ()
                ),
            )
        ),
    )


def build_tracking_auto_links(
    clips: tuple[MeijiTrackingClip, ...],
    tracking_root: Path,
    tracking_refs: dict[str, ArtifactRef],
    *,
    annotation: Path,
    annotation_sha256: str,
    visual_review_sha256: str,
) -> TrackingAutoLinks:
    """Run the production match_default solver from the T2 detector associations."""
    if tuple(clip.source.clip_id for clip in clips) != CLIP_IDS:
        raise ValueError("Meiji auto-link requires all 69 clips in v5 order")
    tracking_sha256 = tracking_manifest(tracking_refs)["tracking_sha256"]
    truth = read_reviewed_annotation(
        annotation, annotation_sha256, visual_review_sha256=visual_review_sha256
    )
    if truth["tracking_sha256"] != tracking_sha256 or annotation_tracking_pins(
        truth
    ) != tracking_pins(
        (clip_id, ref.artifact_id, ref.sha256) for clip_id, ref in tracking_refs.items()
    ):
        raise ValueError(
            "Reviewed annotation belongs to a different tracking inventory"
        )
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
        inputs[clip_id] = {
            **evidence,
            "visibility_threshold": threshold,
            "tracking_artifact_id": ref.artifact_id,
        }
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
            "schema_version": 2,
            "source": "auto_link",
            "preset": "match_default",
            "tracking_sha256": tracking_sha256,
            "annotation_file_sha256": annotation_sha256,
            "visual_review_sha256": visual_review_sha256,
            "review_bundle_sha256": truth["review_bundle_sha256"],
            "clips": inputs,
        },
        (*clips[0].input_roots, tracking_root.resolve(), annotation.resolve()),
    )
