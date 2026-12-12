"""Compile original completed judgments against independently pinned inputs."""

from __future__ import annotations

from src.tasks.annotation.contracts import LocalVideoManifest
from src.tasks.annotation.reviews import read_local_context
from src.tasks.ball_detection.annotation.video import (
    VideoAnnotationInput,
    read_annotation,
)
from src.tasks.ball_detection.data.datasets.contracts import BallObservation, WebFrame
from src.tasks.base.annotation.artifacts import read_document, verify_reference
from src.tasks.base.annotation.collection.local import LocalInputLedger
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    ClipManifest,
    content_digest,
)
from src.tasks.base.annotation.editing.contracts import BlankAnnotationContext
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import LocalAnnotationPlan

from .adopted import PublicationClip, web_metadata
from .contracts import VideoPublishRequest


def recording_source_id(recording_id: str) -> str:
    """Use the same recording identity as the local registration's channel ID."""
    result: str = content_digest(recording_id)
    return result


def load_video_annotations(
    layout: AnnotationLayout, request: VideoPublishRequest, plan: LocalAnnotationPlan
) -> tuple[PublicationClip, ...]:
    if plan.task != "ball" or not plan.publish_dataset:
        raise ValueError("local plan must explicitly select ball dataset publication")
    entries = LocalInputLedger(layout).entries(plan)
    if {e.context for e in entries} != {a.context for a in request.annotations}:
        raise ValueError(
            "publication requires every registered camera/clip exactly once"
        )
    inputs = read_document(layout, plan.input_manifest, LocalVideoManifest)
    expected_inputs = []
    results = []
    for saved in request.annotations:
        expected = read_local_context(layout, saved.context, request.plan)
        expected_inputs.append(expected)
        context = read_document(layout, saved.context, BlankAnnotationContext)
        results.append(
            compile_video_annotation(
                layout,
                saved.annotation,
                expected,
                context.manifest,
            )
        )
    if len(expected_inputs) != len(inputs.videos) or {
        e.sha256 for e in expected_inputs
    } != {v.annotation.sha256 for v in inputs.videos}:
        raise ValueError("publication does not cover the frozen local input manifest")
    return tuple(sorted(results, key=lambda a: a.metadata.clip_id))


def compile_video_annotation(
    layout: AnnotationLayout,
    annotation_ref: ArtifactRef,
    expected: VideoAnnotationInput,
    manifest_ref: ArtifactRef,
) -> PublicationClip:
    """Compile a judgment after its caller verifies the independently pinned images."""
    annotation = read_annotation(
        verify_reference(layout, annotation_ref),
        expected_input=expected,
        require_complete=True,
    )
    manifest = read_document(layout, manifest_ref, ClipManifest)
    if manifest.jpeg is None:
        raise ValueError("local publication requires prepared native JPEGs")
    source = annotation.source
    source_id = recording_source_id(source.recording_id)
    metadata = web_metadata(
        manifest,
        annotation_ref,
        source_id,
        source.recording_id,
        source.file_name,
        camera=source.camera_id,
        source_frames=source.frame_count,
    )
    frames = []
    for index, row in enumerate(annotation.frames):
        point = row.position
        xy = None if point is None else (point.x, point.y)
        balls = (
            ()
            if row.state == "no_active_ball"
            else (
                BallObservation(
                    track_id=annotation.target.track_id,
                    kind=point.provenance.kind
                    if point
                    else (
                        "out_of_frame" if row.state == "out_of_frame" else "unresolved"
                    ),
                    xy_native=xy,
                    xy_image=xy,
                    occluded={"not_occluded": False, "occluded": True}.get(
                        row.occlusion
                    ),
                    reported_visibility=None,
                    confidence=None,
                    support_frames=point.provenance.support_frames if point else None,
                ),
            )
        )
        if row.state == "unprocessed":
            raise ValueError("Unprocessed camera observation")
        frames.append(
            WebFrame(
                frame_index=index,
                pts=row.pts,
                source_frame_index=row.frame_index,
                source_pts=row.pts,
                presence=row.state,
                reviewed=None,
                is_target=True,
                notes=row.notes,
                break_before=row.break_before,
                balls=balls,
            )
        )
    return PublicationClip(
        manifest,
        source_id,
        metadata,
        tuple(frames),
        verify_reference(layout, manifest.media),
    )
