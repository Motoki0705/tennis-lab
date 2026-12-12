"""Resolve a sealed campaign review into native Web observations."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from src.tasks.ball_detection.annotation.review.adapter import BallReviewAdapter
from src.tasks.ball_detection.annotation.review.contracts import BallLabels
from src.tasks.ball_detection.annotation.review.contracts import (
    BallObservation as Decision,
)
from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter
from src.tasks.base.annotation.artifacts import read_document, verify_reference
from src.tasks.base.annotation.contracts import (
    AdoptionReceipt,
    ArtifactRef,
    ClipManifest,
)
from src.tasks.base.annotation.editing import ReviewContext, Revision, RevisionStore
from src.tasks.base.annotation.media import check_clip, decode_clip
from src.tasks.base.annotation.paths import AnnotationLayout


@dataclass(frozen=True)
class PublicationClip:
    manifest: ClipManifest
    source_id: str
    metadata: WebClip
    rows: tuple[WebFrame, ...]
    path: Path

    def write(self, writer: DatasetWriter) -> None:
        manifest = self.manifest
        check_clip(self.path, manifest)
        if manifest.jpeg is not None:
            frames = manifest.jpeg.frames
            digest = writer.link_clip(
                self.metadata,
                self.rows,
                self.path,
                np.asarray([frame.offset for frame in frames], dtype="<i8"),
                np.asarray([frame.length for frame in frames], dtype="<i8"),
            )
            if digest != manifest.media.digest:
                raise ValueError("Prepared JPEG archive changed during publication")
        else:
            decoded = decode_clip(self.path, manifest, 0, len(self.rows))
            writer.encode_clip(
                self.metadata,
                (
                    (row, frame.to_ndarray(format="bgr24"))
                    for row, frame in zip(self.rows, decoded, strict=True)
                ),
            )


def web_metadata(
    manifest: ClipManifest,
    annotation: ArtifactRef,
    source_id: str,
    recording: str,
    title: str,
    *,
    camera: str | None = None,
    source_frames: int | None = None,
) -> WebClip:
    name = f"{source_id if camera else recording}__{manifest.clip_id}"
    clip_id = f"chat_annotation/{name}"
    shard, index = clip_paths(clip_id)
    return WebClip(
        dataset="web",
        clip_id=clip_id,
        recording_id=recording,
        camera_id=camera,
        source_frame_count=source_frames,
        source_id=source_id,
        title=title,
        annotation_status="completed",
        annotation_issues=(),
        frame_count=len(manifest.frames),
        image_size=(manifest.width, manifest.height),
        native_size=(manifest.width, manifest.height),
        fps=str(Fraction(manifest.nominal_fps)),
        time_base=str(Fraction(manifest.time_base)),
        source_time_base=str(Fraction(manifest.time_base)),
        shard=shard,
        image_index=index,
        annotation=f"annotations/{name}.jsonl",
        annotation_sha256=annotation.digest,
        media_sha256=manifest.media.digest,
        source_media_sha256=manifest.source.media.digest,
    )


def _observation(item: Decision) -> BallObservation:
    support = item.interpolation
    return BallObservation(
        track_id=item.track_id,
        kind="observed"
        if item.state == "visible"
        else (
            ("occlusion_estimated" if item.center is not None else "unresolved")
            if item.state == "occluded"
            else item.state
        ),
        xy_image=item.center,
        xy_native=item.center,
        occluded=item.state == "occluded",
        reported_visibility=item.state,
        confidence=None,
        support_frames=None if support is None else (support.start, support.end),
    )


def load_adopted(
    layout: AnnotationLayout, reference: ArtifactRef, plan: ArtifactRef
) -> PublicationClip:
    receipt = read_document(layout, reference, AdoptionReceipt)
    if receipt.task != "ball":
        raise ValueError("ball publication requires ball adoptions")
    revision = read_document(layout, receipt.revision, Revision)
    context = read_document(layout, revision.context, ReviewContext)
    if context.plan != plan:
        raise ValueError("adoption belongs to another campaign plan")
    adapter = BallReviewAdapter()
    if RevisionStore(layout).current(revision.context, adapter) != (
        receipt.revision,
        reference,
    ):
        raise ValueError("publication requires the exact sealed adoption")
    manifest = read_document(layout, context.manifest, ClipManifest)
    adapter.validate_adoption(layout, context, manifest, receipt.revision, receipt)
    labels = read_document(layout, revision.payload, BallLabels)
    rows = tuple(
        WebFrame(
            frame_index=row.frame.frame_index,
            pts=row.frame.clip_pts,
            source_frame_index=row.frame.source_frame_index,
            source_pts=row.frame.source_pts,
            is_target=row.target,
            reviewed=row.decision.reviewed,
            notes="\n".join(note.text for note in row.decision.notes),
            break_before=bool(row.decision.boundaries),
            boundaries=row.decision.boundaries,
            presence=row.decision.presence,
            balls=tuple(_observation(obs) for obs in row.decision.observations),
        )
        for row in labels.frames
    )
    source = manifest.source
    metadata = web_metadata(
        manifest,
        revision.payload,
        source.canonical_id,
        source.video_id,
        source.origin_url,
    )
    return PublicationClip(
        manifest,
        source.canonical_id,
        metadata,
        rows,
        verify_reference(layout, manifest.media),
    )
