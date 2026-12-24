"""Explicit reviewed media/target windows to real, timestamp-preserving clips."""

from __future__ import annotations

import os
import tempfile
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Literal

from ..artifacts import (
    annotation_reference,
    artifact_lock,
    read_document,
    sync_directory,
    verify_reference,
    write_document,
)
from ..contracts import (
    ArtifactRef,
    ClipManifest,
    FrameMap,
    FrameRange,
    SourceIdentity,
    SourceProvenance,
    content_digest,
)
from ..jpeg_media import write_jpeg_archive
from ..media import Timeline, check_clip, decode_range, encode_video, probe_video
from ..paths import AnnotationLayout
from ..plan import file_digest
from .contracts import (
    PreparationConfig,
    PreparationReceipt,
    SelectionReceipt,
    TimeWindow,
)


def window_ranges(
    timeline: Timeline, window: TimeWindow
) -> tuple[FrameRange, FrameRange]:
    boundaries = [timeline.boundary_seconds(i) for i in range(len(timeline.pts) + 1)]
    if window.stop > boundaries[-1]:
        raise ValueError("selected window extends beyond the real source")

    def quantize(start: float, stop: float) -> FrameRange:
        first = bisect_left(boundaries, start)
        last = bisect_right(boundaries, stop) - 1
        if first >= last:
            raise ValueError("selected interval contains no complete real frame")
        return FrameRange(start=first, stop=last)

    media = quantize(window.start, window.stop)
    target = quantize(window.target_start, window.target_stop)
    if not media.start <= target.start < target.stop <= media.stop:
        raise ValueError("quantized target is outside its media window")
    return media, FrameRange(
        start=target.start - media.start, stop=target.stop - media.start
    )


def preparation_identity(
    source: SourceIdentity,
    configuration: ArtifactRef,
    selection: ArtifactRef,
    window: TimeWindow,
) -> str:
    identity: str = content_digest(
        [
            source.sha256,
            configuration.model_dump(),
            selection.model_dump(),
            window.model_dump(),
        ]
    )
    return identity


def clip_identity(source: SourceIdentity, media_range: FrameRange) -> str:
    identity: str = content_digest([source.canonical_id, media_range.model_dump()])
    return identity


def preparation_published(
    layout: AnnotationLayout,
    source: SourceIdentity,
    configuration: ArtifactRef,
    selection: ArtifactRef,
) -> bool:
    """Whether this selection already published a clip or its final receipt.

    Those outputs are immutable and name their selection, so the preparation can
    only be resumed; another selection of the same source would conflict with them.
    """
    receipt = layout.path(
        "sources", source.canonical_id, configuration.digest, "prepared.json"
    )
    if receipt.exists():
        return True
    windows = read_document(layout, selection, SelectionReceipt).windows
    timeline = probe_video(verify_reference(layout, source.media))
    return any(
        layout.path(
            "clips", clip_identity(source, window_ranges(timeline, window)[0])
        ).exists()
        for window in windows
    )


def prepare_clip(
    layout: AnnotationLayout,
    source: SourceIdentity,
    timeline: Timeline,
    window: TimeWindow,
    configuration: ArtifactRef,
    config: PreparationConfig,
    selection: ArtifactRef,
) -> ArtifactRef:
    media_range, target_range = window_ranges(timeline, window)
    if media_range.stop - media_range.start < config.minimum_clip_frames:
        raise ValueError(
            "selected window has too few real frames; padding is not permitted"
        )
    digest = preparation_identity(source, configuration, selection, window)
    return prepare_frame_range(
        layout,
        source,
        timeline,
        source_range=media_range,
        target_range=target_range,
        preparation_digest=digest,
        retained_media=config.retained_media,
        crf=config.crf,
        preset=config.preset,
    )


def prepare_frame_range(
    layout: AnnotationLayout,
    source: SourceIdentity,
    timeline: Timeline,
    *,
    source_range: FrameRange,
    target_range: FrameRange,
    preparation_digest: str,
    retained_media: Literal["video", "jpeg_q90"],
    crf: int | None = None,
    preset: str | None = None,
) -> ArtifactRef:
    """Prepare an explicit native interval without selection or inference constraints."""
    if (
        source_range.stop > len(timeline.pts)
        or target_range.stop > source_range.stop - source_range.start
    ):
        raise ValueError("preparation range lies outside the real source frames")
    if retained_media == "video" and (crf is None or preset is None):
        raise ValueError("video preparation requires explicit encoding settings")
    if retained_media == "jpeg_q90" and (crf is not None or preset is not None):
        raise ValueError("JPEG preparation must not encode an intermediate video")
    media_range = source_range
    digest = preparation_digest
    clip_id = clip_identity(source, media_range)
    provenance = (
        SourceProvenance.from_source(source) if retained_media == "jpeg_q90" else source
    )
    destination = layout.path("clips", clip_id)
    with artifact_lock(layout, "clip-" + clip_id):
        if destination.exists():
            reference = annotation_reference(layout, destination / "manifest.json")
            manifest = read_document(layout, reference, ClipManifest)
            if manifest.preparation_digest != digest or manifest.source != provenance:
                raise ValueError(
                    "existing clip differs from the immutable preparation inputs"
                )
            if (
                manifest.source_range != media_range
                or manifest.target_range != target_range
            ):
                raise ValueError(
                    "existing clip interval differs from the selected window"
                )
            check_clip(verify_reference(layout, manifest.media), manifest)
            return reference
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="building-", dir=destination.parent
        ) as temporary:
            staging = Path(temporary)
            filename = "frames.bin" if retained_media == "jpeg_q90" else "media.mp4"
            video = staging / filename
            start, stop = media_range.start, media_range.stop
            source_path = verify_reference(layout, source.media)
            jpeg = None
            if retained_media == "jpeg_q90":
                jpeg = write_jpeg_archive(video, source_path, timeline, start, stop)
            else:
                assert crf is not None and preset is not None
                encode_video(
                    video,
                    width=timeline.width,
                    height=timeline.height,
                    time_base=timeline.time_base,
                    rate=timeline.rate,
                    frames=(
                        (
                            frame,
                            timeline.pts[index] - timeline.pts[start],
                            timeline.durations[index],
                        )
                        for index, frame in enumerate(
                            decode_range(source_path, timeline, start, stop), start
                        )
                    ),
                    crf=crf,
                    preset=preset,
                )
            media = ArtifactRef(
                role="annotation",
                path=(destination / filename).relative_to(layout.root).as_posix(),
                digest=file_digest(video),
                size_bytes=video.stat().st_size,
            )
            manifest = ClipManifest(
                schema_version="annotation.clip.v2"
                if jpeg is not None
                else "annotation.clip.v1",
                source=provenance,
                media=media,
                jpeg=jpeg,
                preparation_digest=digest,
                width=timeline.width,
                height=timeline.height,
                time_base=str(timeline.time_base),
                nominal_fps=str(timeline.rate),
                source_range=media_range,
                target_range=target_range,
                frames=tuple(
                    FrameMap(
                        frame_index=index - start,
                        source_frame_index=index,
                        source_pts=timeline.pts[index],
                        clip_pts=timeline.pts[index] - timeline.pts[start],
                        duration_pts=timeline.durations[index],
                    )
                    for index in range(start, stop)
                ),
            )
            check_clip(video, manifest)
            manifest_path = staging / "manifest.json"
            manifest_path.write_bytes(manifest.canonical_bytes() + b"\n")
            for path in (video, manifest_path):
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            sync_directory(staging)
            os.rename(staging, destination)
            sync_directory(destination.parent)
        return annotation_reference(layout, destination / "manifest.json")


def prepare_source(
    layout: AnnotationLayout,
    source: SourceIdentity,
    configuration: ArtifactRef,
    config: PreparationConfig,
    selection_ref: ArtifactRef,
) -> ArtifactRef:
    selection = read_document(layout, selection_ref, SelectionReceipt)
    if (
        selection.source_id != source.canonical_id
        or selection.source_digest != source.media.digest
    ):
        raise ValueError("selection belongs to another source or encoding")
    if not selection.windows:
        raise ValueError("excluded source has no windows to prepare")
    timeline = probe_video(verify_reference(layout, source.media))
    clips = tuple(
        prepare_clip(
            layout, source, timeline, window, configuration, config, selection_ref
        )
        for window in selection.windows
    )
    receipt = PreparationReceipt(
        source_id=source.canonical_id,
        source_digest=source.media.digest,
        selection=selection_ref,
        configuration=configuration,
        clips=clips,
    )
    path = layout.path(
        "sources", source.canonical_id, configuration.digest, "prepared.json"
    )
    return write_document(layout, path, receipt)
