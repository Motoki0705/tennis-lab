"""Verified bbox revisions, lossless tracking input and final identity decisions.

The tracker proposes associations. Unassigned real observations remain explicit
singleton review units; they are never silently dropped or interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from src.tasks.ball_detection.data.datasets.integrity import MANIFEST
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    artifact_lock,
    data_reference,
    read_document,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    AdoptionReceipt,
    ArtifactRef,
    ClipManifest,
    Digest,
    Document,
    content_digest,
)
from src.tasks.base.annotation.editing import ReviewContext, Revision, RevisionStore
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage.catalog import StorageCatalog
from src.tasks.base.annotation.storage.references import protection
from src.tasks.person_tracking.contracts import DetectionFeatures, ScoreOrigin
from src.tasks.person_tracking.features import FeatureExtractor
from src.tasks.person_tracking.sequence import DatasetTrackingConfig, track_sequence
from src.tasks.person_tracking.strongsort_offline import AFLink
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_NORMALIZATION_VERSION,
)
from src.tasks.player_detection.annotation.review.adapter import PlayerReviewAdapter
from src.tasks.player_detection.annotation.review.contracts import (
    PlayerLabels,
    PlayerObservation,
    TeacherRow,
)
from src.tasks.player_detection.annotation.review.id_review import (
    IdReviewBinding,
    validate_binding,
)
from src.tasks.player_detection.annotation.review.storage import retained_references
from src.tasks.player_detection.annotation.review.validation import teacher_rows

from .reviews import validate_and_remap
from .storage import write_npz


class BboxInput(Document):
    schema_version: Literal["player.corrected-bbox-input.v1"] = (
        "player.corrected-bbox-input.v1"
    )
    id_review: ArtifactRef
    web_dataset: ArtifactRef


class PinnedBboxInput(Document):
    """Persist only immutable dependencies. The Web hash list changes on append."""

    schema_version: Literal["player.pinned-bbox-input.v1"] = (
        "player.pinned-bbox-input.v1"
    )
    id_review: ArtifactRef
    shard: ArtifactRef
    clip_sha256: Digest


class TrackingModels(Document):
    clip_reid: ArtifactRef
    aflink: ArtifactRef


class TrackingReceipt(Document):
    schema_version: Literal["player.corrected-tracking.v1"] = (
        "player.corrected-tracking.v1"
    )
    input: ArtifactRef
    models: TrackingModels
    tracks: ArtifactRef
    profile: dict[str, Any]
    observations: int
    unassigned_rows: tuple[int, ...]
    source_track_ids: tuple[tuple[int, ...], ...]
    link_candidates: tuple[dict[str, Any], ...]
    clip_reid_normalization: str | None = (
        None  # Legacy reviews can pin unversioned tracking.
    )


class IdentityReview(Document):
    schema_version: Literal["player.identity-review.v1"] = "player.identity-review.v1"
    tracking: ArtifactRef
    decision: ArtifactRef
    # The ID reviewer records the images actually used for the decision.
    images: tuple[ArtifactRef, ...]
    required_sheets: tuple[str, ...]


class FinalReview(Document):
    schema_version: Literal["player.final-bbox-review.v1"] = (
        "player.final-bbox-review.v1"
    )
    input: ArtifactRef
    identity_review: ArtifactRef
    labels: ArtifactRef
    teachers: tuple[TeacherRow, ...]
    player_ids: dict[str, str]


@dataclass(frozen=True)
class ReviewedInput:
    reference: ArtifactRef
    input: PinnedBboxInput
    binding: IdReviewBinding
    adoption: AdoptionReceipt
    context: ReviewContext
    manifest: ClipManifest
    labels: PlayerLabels
    images: BallDataset
    clip: CameraClip
    shard: ArtifactRef


def open_web(
    layout: AnnotationLayout, reference: ArtifactRef, *, pinned_clips: bool = False
) -> BallDataset:
    """New requests pin hashes.json. Saved requests verify each immutable clip instead."""
    path = (
        layout.artifact_path(reference)
        if pinned_clips
        else verify_reference(layout, reference)
    )
    if reference.role != "data" or path.name != MANIFEST:
        raise ValueError("Expected a data-root Web dataset hash list")
    return BallDataset(path.parent, "web")


def _bbox_context(
    layout: AnnotationLayout, id_review: ArtifactRef
) -> tuple[IdReviewBinding, AdoptionReceipt, Revision, ReviewContext, ClipManifest]:
    binding = read_document(layout, id_review, IdReviewBinding)
    adoption = read_document(layout, binding.bbox_review, AdoptionReceipt)
    if adoption.task != "player":
        raise ValueError("Corrected tracking requires a player bbox adoption")
    revision = read_document(layout, adoption.revision, Revision)
    context = read_document(layout, revision.context, ReviewContext)
    manifest = read_document(layout, context.manifest, ClipManifest)
    return binding, adoption, revision, context, manifest


def _web_clip(images: BallDataset, manifest: ClipManifest) -> CameraClip:
    return images.read_clip(
        f"chat_annotation/{manifest.source.video_id}__{manifest.clip_id}"
    )


def web_clip_digest(images: BallDataset, clip: CameraClip) -> str:
    # Include the original annotation and the exact stored rows (both PTS axes),
    # JPEG ranges and split. None of these depend on unrelated clips.
    meta = clip.metadata
    fingerprint: str = content_digest(
        [
            meta.model_dump(mode="json"),
            clip.split,
            clip.shard_sha256,
            images.file_digest(meta.image_index),
            images.file_digest(meta.annotation),
        ]
    )
    return fingerprint


def load_input(layout: AnnotationLayout, reference: ArtifactRef) -> ReviewedInput:
    value = read_document(layout, reference, PinnedBboxInput)
    binding, adoption, revision, context, manifest = _bbox_context(
        layout, value.id_review
    )
    adapter = PlayerReviewAdapter()
    head, sealed = RevisionStore(layout).current(revision.context, adapter)
    if head != adoption.revision or sealed not in (None, binding.bbox_review):
        raise ValueError("Bbox revision changed after tracking input was fixed")
    adapter.validate_adoption(layout, context, manifest, head, adoption)
    labels = read_document(layout, revision.payload, PlayerLabels)
    validate_binding(layout, value.id_review, revision.context, head, labels)
    shard_path = layout.artifact_path(value.shard)
    if value.shard.role != "data" or shard_path.parent.name != "shards":
        raise ValueError("Expected a Web JPEG shard under the data root")
    images = BallDataset(shard_path.parent.parent, "web")
    clip = _web_clip(images, manifest)
    if value.clip_sha256 != web_clip_digest(images, clip):
        raise ValueError(
            "Pinned Web clip metadata, annotation, frames or images changed"
        )
    meta = clip.metadata
    size = (manifest.width, manifest.height)
    if (
        meta.dataset != "web"
        or meta.recording_id != manifest.source.video_id
        or meta.media_sha256 != manifest.media.digest
        or meta.source_media_sha256 != manifest.source.media.digest
        or meta.image_size != size
        or meta.native_size != size
        or len(clip) != len(manifest.frames)
        or clip.time_base != Fraction(manifest.time_base)
        or clip.fps != Fraction(manifest.nominal_fps)
    ):
        raise ValueError("Bbox media/geometry identity differs from Web images")
    for sample, frame in zip(clip, manifest.frames, strict=True):
        if (
            sample.frame_index,
            sample.pts,
            sample.source_frame_index,
            sample.source_pts,
            sample.source_time_base,
            sample.is_target,
        ) != (
            frame.frame_index,
            frame.clip_pts,
            frame.source_frame_index,
            frame.source_pts,
            clip.time_base,
            manifest.target_range.start
            <= frame.frame_index
            < manifest.target_range.stop,
        ):
            raise ValueError("Bbox frame/PTS identity differs from Web images")
    shard = data_reference(layout, clip[0].image.path)
    if shard != value.shard or shard.digest != clip.shard_sha256:
        raise ValueError("Web JPEG content differs from its hash list")
    return ReviewedInput(
        reference,
        value,
        binding,
        adoption,
        context,
        manifest,
        labels,
        images,
        clip,
        shard,
    )


def pin_input(layout: AnnotationLayout, value: BboxInput) -> ArtifactRef:
    images = open_web(layout, value.web_dataset)
    *_, manifest = _bbox_context(layout, value.id_review)
    clip = _web_clip(images, manifest)
    pinned = PinnedBboxInput(
        id_review=value.id_review,
        shard=data_reference(layout, clip[0].image.path),
        clip_sha256=web_clip_digest(images, clip),
    )
    reference = write_document(
        layout,
        layout.path("annotations", "player-pose", "inputs", pinned.sha256 + ".json"),
        pinned,
    )
    inputs = load_input(layout, reference)
    StorageCatalog(layout).protect(
        protection(
            layout,
            identity="player-tracking-input-" + reference.digest,
            kind="active",
            reason="bbox adoption retained until final identity review",
            roots=(reference,),
            documents=(
                pinned,
                inputs.binding,
                inputs.adoption,
                inputs.context,
                inputs.manifest,
            ),
            dependencies=retained_references(
                layout, inputs.context, inputs.adoption.revision, inputs.adoption
            ),
        )
    )
    return reference


def real_observations(labels: PlayerLabels) -> list[tuple[int, PlayerObservation]]:
    return [
        (frame.frame.frame_index, item)
        for frame in labels.frames
        for item in frame.decision.observations
        if item.classification == "player" and item.box_state == "observed"
    ]


def _raw_tracks(
    inputs: ReviewedInput, features: list[DetectionFeatures], aflink: AFLink
) -> tuple[
    dict[str, Any],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[dict[str, Any], ...],
]:
    tracked = track_sequence(
        features,
        fps=float(Fraction(inputs.manifest.nominal_fps)),
        config=DatasetTrackingConfig(),
        aflink=aflink,
    )
    observations = real_observations(inputs.labels)
    rows = tracked.evidence.detection_rows.copy()
    ids = tracked.track_ids.copy()
    boxes = tracked.boxes.copy()
    seen = rows[rows >= 0]
    if len(set(seen.tolist())) != len(seen) or (seen >= len(observations)).any():
        raise ValueError("Tracker changed or duplicated an observation row")
    missing = tuple(sorted(set(range(len(observations))) - set(seen.tolist())))
    next_id = (
        max((t for group in tracked.source_track_ids for t in group), default=0) + 1
    )
    for row in missing:
        frame, _ = observations[row]
        extra: np.ndarray = np.full((1, len(inputs.labels.frames)), -1, np.int64)
        extra[0, frame] = row
        rows = np.concatenate((rows, extra))
        boxes = np.concatenate(
            (boxes, np.zeros((1, len(inputs.labels.frames), 4), np.float32))
        )
        ids = np.append(ids, next_id).astype(np.int64)
        next_id += 1
    observation_ids = np.full(rows.shape, "", dtype="U64")
    origins = np.zeros(rows.shape, np.uint8)
    scores = np.zeros(rows.shape, np.float32)
    bbox_hashes = np.full(rows.shape, "", dtype="U64")
    for track, frame in zip(*np.nonzero(rows >= 0), strict=True):
        source_frame, item = observations[int(rows[track, frame])]
        if source_frame != frame:
            raise ValueError("Tracker moved an observation to another native frame")
        assert item.box is not None
        # The exact reviewed box is authoritative, never a Kalman estimate.
        boxes[track, frame] = [item.box.x1, item.box.y1, item.box.x2, item.box.y2]
        observation_ids[track, frame] = item.observation_id
        bbox_hashes[track, frame] = item.box.sha256
        scores[track, frame] = item.confidence
        origins[track, frame] = (
            ScoreOrigin.MODEL if item.score_origin == "model" else ScoreOrigin.MISSING
        )
    boxes[rows < 0] = 0
    return (
        dict(
            frame_index=np.arange(len(inputs.labels.frames), dtype=np.int64),
            pts=np.asarray([f.frame.clip_pts for f in inputs.labels.frames], np.int64),
            source_pts=np.asarray(
                [f.frame.source_pts for f in inputs.labels.frames], np.int64
            ),
            track_ids=ids,
            boxes=boxes,
            detection_rows=rows,
            observation_ids=observation_ids,
            bbox_hashes=bbox_hashes,
            scores=scores,
            score_origin=origins,
        ),
        missing,
        (
            *tracked.source_track_ids,
            *((int(track),) for track in ids[len(tracked.track_ids) :]),
        ),
        tracked.link_candidates,
    )


def track_corrected(
    layout: AnnotationLayout,
    reference: ArtifactRef,
    *,
    models: TrackingModels,
    extractor: FeatureExtractor,
    aflink: AFLink,
) -> ArtifactRef:
    """No detector is accepted or called. Models are supplied by the queue stage."""
    inputs = load_input(layout, reference)
    if extractor.pose is not None:
        raise ValueError("Corrected bbox tracking must not run a pose model")
    for weight in (models.clip_reid, models.aflink):
        verify_reference(layout, weight)
    profile = DatasetTrackingConfig().identity()
    identity = content_digest(
        [
            reference.model_dump(mode="json"),
            models.model_dump(mode="json"),
            profile,
            CLIP_REID_NORMALIZATION_VERSION,
        ]
    )
    directory = layout.path(
        "annotations", "player-pose", inputs.manifest.clip_id, identity
    )
    receipt_path = directory / "tracking.json"
    with artifact_lock(layout, "corrected-tracking-" + identity):
        if receipt_path.exists():
            result = annotation_reference(layout, receipt_path)
            _, cached, _ = load_tracking(layout, result)
            if cached.clip_reid_normalization != CLIP_REID_NORMALIZATION_VERSION:
                raise ValueError(
                    "CLIP-ReID normalization version differs; restore the tracking receipt for this versioned directory"
                )
            return result
        features = []
        row = 0
        for frame in inputs.labels.frames:
            observations = [
                o
                for o in frame.decision.observations
                if o.classification == "player" and o.box_state == "observed"
            ]
            boxes = np.asarray(
                [
                    [o.box.x1, o.box.y1, o.box.x2, o.box.y2]
                    for o in observations
                    if o.box is not None
                ],
                np.float32,
            ).reshape(-1, 4)
            features.append(
                extractor.extract(
                    frame.frame.frame_index,
                    inputs.clip[frame.frame.frame_index].image.read_bgr(),
                    np.arange(row, row + len(observations), dtype=np.int64),
                    boxes,
                    np.asarray([o.confidence for o in observations], np.float32),
                    score_origin=np.asarray(
                        [
                            ScoreOrigin.MODEL
                            if o.score_origin == "model"
                            else ScoreOrigin.MISSING
                            for o in observations
                        ],
                        np.uint8,
                    ),
                )
            )
            row += len(observations)
        raw, missing, source_ids, candidates = _raw_tracks(inputs, features, aflink)
        directory.mkdir(parents=True, exist_ok=True)
        write_npz(directory / "tracks.npz", **raw)
        receipt = TrackingReceipt(
            input=reference,
            models=models,
            tracks=annotation_reference(layout, directory / "tracks.npz"),
            profile=profile,
            observations=row,
            unassigned_rows=missing,
            source_track_ids=source_ids,
            link_candidates=candidates,
            clip_reid_normalization=CLIP_REID_NORMALIZATION_VERSION,
        )
        return write_document(layout, receipt_path, receipt)


def load_tracking(
    layout: AnnotationLayout, reference: ArtifactRef
) -> tuple[ReviewedInput, TrackingReceipt, dict[str, Any]]:
    receipt = read_document(layout, reference, TrackingReceipt)
    inputs = load_input(layout, receipt.input)
    if receipt.profile != DatasetTrackingConfig().identity():
        raise ValueError("Corrected tracking profile changed")
    for weight in (receipt.models.clip_reid, receipt.models.aflink):
        verify_reference(layout, weight)
    with np.load(
        verify_reference(layout, receipt.tracks), allow_pickle=False
    ) as archive:
        raw = dict(archive)
    observations = real_observations(inputs.labels)
    rows = raw["detection_rows"]
    shape = (len(raw["track_ids"]), len(inputs.labels.frames))
    if (
        rows.dtype != np.int64
        or rows.shape != shape
        or raw["boxes"].shape != (*shape, 4)
        or len(set(raw["track_ids"].tolist())) != shape[0]
    ):
        raise ValueError("Tracking axes/track identities differ")
    if (
        any(
            raw[name].shape != shape
            for name in ("observation_ids", "bbox_hashes", "scores", "score_origin")
        )
        or raw["boxes"][rows < 0].any()
    ):
        raise ValueError("Tracking provenance axes/missing mask differ")
    if sorted(rows[rows >= 0].tolist()) != list(
        range(len(observations))
    ) or receipt.observations != len(observations):
        raise ValueError(
            "Tracking must retain every corrected observation exactly once"
        )
    if (
        not np.array_equal(raw["pts"], [f.frame.clip_pts for f in inputs.labels.frames])
        or not np.array_equal(
            raw["source_pts"], [f.frame.source_pts for f in inputs.labels.frames]
        )
        or not np.array_equal(raw["frame_index"], np.arange(len(inputs.labels.frames)))
    ):
        raise ValueError("Tracking frame/PTS changed")
    for track, frame in zip(*np.nonzero(rows >= 0), strict=True):
        expected_frame, item = observations[int(rows[track, frame])]
        assert item.box is not None
        box = np.asarray(
            [item.box.x1, item.box.y1, item.box.x2, item.box.y2], np.float32
        )
        if (
            expected_frame != frame
            or raw["observation_ids"][track, frame] != item.observation_id
            or raw["bbox_hashes"][track, frame] != item.box.sha256
            or not np.array_equal(raw["boxes"][track, frame], box)
        ):
            raise ValueError("Tracking changed corrected bbox/observation identity")
        if raw["score_origin"][track, frame] != (
            ScoreOrigin.MODEL if item.score_origin == "model" else ScoreOrigin.MISSING
        ) or raw["scores"][track, frame] != np.float32(item.confidence):
            raise ValueError("Tracking changed score provenance")
    return inputs, receipt, raw


def review_selection(
    layout: AnnotationLayout, reference: ArtifactRef
) -> tuple[ReviewedInput, IdentityReview, dict[str, Any], dict[str, Any]]:
    review = read_document(layout, reference, IdentityReview)
    inputs, receipt, raw = load_tracking(layout, review.tracking)
    if (
        not review.images
        or tuple(p.path.rsplit("/", 1)[-1] for p in review.images)
        != review.required_sheets
    ):
        raise ValueError("ID review requires its exact image sheets")
    for image in review.images:
        verify_reference(layout, image)
    import json

    decision = json.loads(verify_reference(layout, review.decision).read_bytes())
    selected = validate_and_remap(
        raw,
        decision,
        clip_id=inputs.manifest.clip_id,
        raw_hash=receipt.tracks.digest,
        required_sheets=list(review.required_sheets),
    )
    return inputs, review, raw, selected


def final_labels(
    inputs: ReviewedInput, raw: dict[str, Any], decision: dict[str, Any]
) -> PlayerLabels:
    changes: dict[str, tuple[str, str | None]] = {}
    selected_ids: dict[tuple[int, str], str] = {}
    lookup = {int(value): at for at, value in enumerate(raw["track_ids"])}
    for segment in decision["segments"]:
        at = lookup[segment["raw_track_id"]]
        for frame in range(segment["start_frame"], segment["stop_frame"]):
            if raw["detection_rows"][at, frame] < 0:
                continue
            identity = str(raw["observation_ids"][at, frame])
            changes[identity] = segment["role"], segment["player_id"]
            if segment["role"] == "player":
                selected_ids[frame, segment["player_id"]] = identity
    frames = []
    for labeled in inputs.labels.frames:
        items = []
        for item in labeled.decision.observations:
            if item.observation_id in changes:
                role, player = changes[item.observation_id]
                if role != "player":
                    item = item.model_copy(
                        update=dict(
                            classification="unresolved" if role == "unknown" else role,
                            box_state="unresolved"
                            if role == "unknown"
                            else "not_applicable",
                            box=None,
                            origin="manual",
                            score_origin="missing",
                            confidence=0.0,
                            duplicate_of=selected_ids[
                                labeled.frame.frame_index, str(player)
                            ]
                            if role == "duplicate"
                            else None,
                        )
                    )
            items.append(item)
        kept = {o.observation_id for o in items if o.classification == "player"}
        if any(
            o.classification == "duplicate" and o.duplicate_of not in kept
            for o in items
        ):
            raise ValueError(
                "ID review invalidates a prior duplicate; revise its bbox decision explicitly"
            )
        frames.append(
            labeled.model_copy(
                update={
                    "decision": labeled.decision.model_copy(
                        update={"observations": tuple(items)}
                    )
                }
            )
        )
    result = inputs.labels.model_copy(update={"frames": tuple(frames)})
    return PlayerLabels.model_validate_json(result.model_dump_json())


def finalize_review(layout: AnnotationLayout, reference: ArtifactRef) -> ArtifactRef:
    import json

    inputs, review, raw, selected = review_selection(layout, reference)
    decision = json.loads(verify_reference(layout, review.decision).read_bytes())
    if decision["status"] != "approved":
        raise ValueError("Final bbox publication requires completed identity review")
    labels = final_labels(inputs, raw, decision)
    directory = layout.path(
        "annotations",
        "player-pose",
        inputs.manifest.clip_id,
        "final",
        inputs.reference.digest,
    )
    observations = real_observations(inputs.labels)
    player_ids = {
        observations[int(selected["detection_rows"][frame, player])][
            1
        ].observation_id: str(selected["player_ids"][player])
        for frame, player in zip(*np.nonzero(selected["observed"]), strict=True)
    }
    with artifact_lock(layout, "final-player-review-" + inputs.reference.digest):
        labels_ref = write_document(layout, directory / "labels.json", labels)
        value = FinalReview(
            input=inputs.reference,
            identity_review=reference,
            labels=labels_ref,
            teachers=teacher_rows(labels),
            player_ids=player_ids,
        )
        RevisionStore(layout).seal(
            inputs.adoption.revision, inputs.binding.bbox_review, PlayerReviewAdapter()
        )
        result = write_document(layout, directory / "receipt.json", value)
        tracking = read_document(layout, review.tracking, TrackingReceipt)
        StorageCatalog(layout).protect(
            protection(
                layout,
                identity="final-player-review-" + result.digest,
                kind="adoption",
                reason="final ID decisions, corrected tracking and reviewed bbox teachers",
                roots=(result,),
                documents=(value, review, tracking, inputs.input),
            )
        )
        return result


def load_final(
    layout: AnnotationLayout, reference: ArtifactRef
) -> tuple[ReviewedInput, FinalReview, PlayerLabels]:
    import json

    value = read_document(layout, reference, FinalReview)
    inputs, review, raw, selected = review_selection(layout, value.identity_review)
    revision = read_document(layout, inputs.adoption.revision, Revision)
    if (
        RevisionStore(layout).current(revision.context, PlayerReviewAdapter())[1]
        != inputs.binding.bbox_review
    ):
        raise ValueError("Final bbox review requires a sealed adoption")
    decision = json.loads(verify_reference(layout, review.decision).read_bytes())
    labels = final_labels(inputs, raw, decision)
    observations = real_observations(inputs.labels)
    identities = {
        observations[int(selected["detection_rows"][frame, player])][
            1
        ].observation_id: str(selected["player_ids"][player])
        for frame, player in zip(*np.nonzero(selected["observed"]), strict=True)
    }
    if (
        decision["status"] != "approved"
        or inputs.reference != value.input
        or value.teachers != teacher_rows(labels)
        or value.player_ids != identities
        or read_document(layout, value.labels, PlayerLabels) != labels
    ):
        raise ValueError("Final bbox receipt differs from its identity review")
    return inputs, value, labels
