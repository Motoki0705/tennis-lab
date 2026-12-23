"""Append campaign observations to the Web dataset under one publication lock."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from src.tasks.ball_detection.data.datasets.contracts import (
    ClipMetadata,
    Split,
    WebClip,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    artifact_lock,
    read_document,
    sync_directory,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    PublicationReceipt,
    content_digest,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import LocalAnnotationPlan, ProductPlan, load_plan
from src.tasks.base.annotation.registry import Registry
from src.tasks.base.annotation.storage.catalog import StorageCatalog
from src.tasks.base.annotation.storage.references import protection

from .adopted import PublicationClip, load_adopted
from .contracts import (
    BallPublicationPolicy,
    PublishRequest,
    VideoPublishRequest,
    WebPublication,
)
from .partition import publication_splits
from .videos import load_video_annotations

PublicationRequest: TypeAlias = PublishRequest | VideoPublishRequest


def web_root(layout: AnnotationLayout) -> Path:
    root: Path = layout.artifact_path(
        ArtifactRef(
            role="data",
            path="ball_detection/web/hashes.json",
            size_bytes=0,
            digest="0" * 64,
        )
    ).parent
    return root


def published_web(layout: AnnotationLayout, reference: ArtifactRef) -> BallDataset:
    result = read_document(layout, reference, WebPublication)
    return BallDataset(web_root(layout), "web", expected_digest=result.digest)


@dataclass(frozen=True)
class Inputs:
    product: ProductPlan
    policy: BallPublicationPolicy
    clips: tuple[PublicationClip, ...]
    expected_videos: int | None


def _source(clip: WebClip) -> str:
    source: str = clip.source_id or content_digest(["youtube", clip.recording_id])
    return source


def _membership(clip: ClipMetadata) -> str:
    if isinstance(clip, WebClip) and clip.source_id is not None:
        return str(clip.clip_id.rsplit("__", 1)[1])
    digest: str = content_digest(clip.clip_id)
    return digest


def _existing(
    base: BallDataset | None, inputs: Inputs
) -> tuple[dict[str, Split], frozenset[str], frozenset[str]]:
    sources: dict[str, Split] = {}
    intervals: dict[tuple[str, str | None], list[tuple[int, int]]] = {}
    additions = {item.metadata.clip_id: item for item in inputs.clips}
    if len(additions) != len(inputs.clips):
        raise ValueError("Duplicate clip in publication")
    corrections: set[str] = set()
    unchanged: set[str] = set()
    if base is not None:
        for meta in base.clips:
            assert isinstance(meta, WebClip)
            split = base.split_of(meta.clip_id)
            if sources.setdefault(_source(meta), split) != split:
                raise ValueError("Existing Web source crosses splits")
            if meta.clip_id in additions:
                item = additions[meta.clip_id]
                if inputs.product.base_snapshot is None:
                    raise ValueError(
                        "Duplicate clip or correction without a pinned base"
                    )
                if meta.annotation_sha256 != item.metadata.annotation_sha256:
                    corrections.add(meta.clip_id)
                elif (
                    meta == item.metadata
                    and base.read_clip(meta.clip_id).rows == item.rows
                ):
                    unchanged.add(meta.clip_id)
                else:
                    raise ValueError("Clip identity differs from its pinned base")
            elif (
                meta.source_media_sha256
                and meta.source_time_base
                and any(
                    meta.source_media_sha256 == entry.metadata.source_media_sha256
                    for entry in inputs.clips
                )
            ):
                camera = base.read_clip(meta.clip_id)
                first = camera[0].source_frame_index
                assert first is not None
                intervals.setdefault(
                    (meta.source_media_sha256, meta.camera_id), []
                ).append((first, first + len(camera)))
    # A local correction must still cover every registered camera, including
    # those whose saved observations did not change.
    if unchanged and not corrections:
        raise ValueError("Duplicate clip without an annotation correction")
    for entry in inputs.clips:
        key = (entry.manifest.source.media.digest, entry.metadata.camera_id)
        scope = entry.manifest.source_range
        spans = intervals.setdefault(key, [])
        if any(scope.start < stop and start < scope.stop for start, stop in spans):
            raise ValueError("Publication overlaps an existing original frame range")
        spans.append((scope.start, scope.stop))
    added = {entry.source_id for entry in inputs.clips}
    splits = publication_splits(
        inputs.policy,
        sources,
        added,
        expected_new_sources=inputs.expected_videos
        if inputs.expected_videos is not None
        else len(added - sources.keys()),
    )
    return splits, frozenset(corrections), frozenset(unchanged)


def _records(directory: Path) -> tuple[Path | None, Path]:
    """The last dataset record saved before a swap, and the next unused name."""
    last, free, number = None, directory / "dataset.json", 1
    while free.exists():
        number += 1
        last, free = free, directory / f"dataset-{number}.json"
    return last, free


class BallPublisher:
    def __init__(self, layout: AnnotationLayout) -> None:
        if layout.review_namespace is not None:
            raise ValueError("benchmark review cannot publish datasets")
        self.layout = layout
        self.registry = Registry(layout)
        self.catalog = StorageCatalog(layout)
        self.registry.initialize(
            "web-publications",
            """
            CREATE TABLE IF NOT EXISTS web_publications (
                request_id TEXT PRIMARY KEY, intent TEXT NOT NULL, receipt TEXT
            );
        """,
        )

    def _inputs(self, request: PublicationRequest) -> Inputs:
        product: ProductPlan | None
        expected = None
        if isinstance(request, VideoPublishRequest):
            product = request.output
            local = read_document(self.layout, request.plan, LocalAnnotationPlan)
            if local.phase != "production" or local.annotation_root != str(
                self.layout.root
            ):
                raise ValueError(
                    "Publication requires a production plan at the fixed root"
                )
            clips = load_video_annotations(self.layout, request, local)
        else:
            plan = load_plan(verify_reference(self.layout, request.plan))
            if plan.phase != "production" or plan.annotation_root != str(
                self.layout.root
            ):
                raise ValueError(
                    "Publication requires a production plan at the fixed root"
                )
            product = next(
                (
                    p
                    for task in plan.tasks
                    if task.task == "ball"
                    for p in task.products
                    if p.product == request.product
                ),
                None,
            )
            expected = plan.counts.videos
            clips = tuple(
                load_adopted(self.layout, ref, request.plan)
                for ref in request.adoptions
            )
        if product is None or (
            product.dataset_task,
            product.component,
            product.dataset_version,
        ) != ("ball_detection", "frames", None):
            raise ValueError("Expected an unversioned ball_detection/frames product")
        policy = read_document(
            self.layout, product.generation_policy, BallPublicationPolicy
        )
        return Inputs(
            product,
            policy,
            tuple(sorted(clips, key=lambda item: item.metadata.clip_id)),
            expected,
        )

    def _build(
        self, path: Path, inputs: Inputs, request_id: str, base: BallDataset | None
    ) -> WebPublication:
        if inputs.product.base_snapshot is not None:
            expected = read_document(
                self.layout, inputs.product.base_snapshot, WebPublication
            )
            if base is None or base.digest != expected.digest:
                raise ValueError("The Web dataset changed since the pinned publication")
        splits, corrections, unchanged = _existing(base, inputs)
        records: dict[str, tuple[ClipMetadata, Split]] = {}
        if base is not None:
            records.update(
                (clip.clip_id, (clip, base.split_of(clip.clip_id)))
                for clip in base.clips
            )
        reused = tuple(
            _membership(meta)
            for key, (meta, _) in records.items()
            if key not in corrections
        )
        root = web_root(self.layout)
        for item in inputs.clips:
            clip = item.metadata
            if clip.clip_id in corrections:
                assert base is not None
                previous = base.read_clip(clip.clip_id)
                if [
                    (row.pts, row.source_frame_index, row.source_pts)
                    for row in previous
                ] != [
                    (row.pts, row.source_frame_index, row.source_pts)
                    for row in item.rows
                ]:
                    raise ValueError("A correction cannot change the source timeline")
        with dataset_writer(root, "web", base=base, corrections=corrections) as writer:
            for item in inputs.clips:
                clip = item.metadata
                if clip.clip_id in unchanged:
                    continue
                if clip.clip_id in corrections:
                    writer.correct(clip, item.rows)
                else:
                    item.write(writer)
                records[clip.clip_id] = (clip, splits[item.source_id])
            digest = writer.finish(records.values())
            result = WebPublication(
                request_id=request_id,
                digest=digest,
                previous_digest=base.digest if base else None,
                clip_ids=tuple(item.metadata.clip_id for item in inputs.clips),
                reused_ids=reused,
            )
            # Persist the exact intended digest before the atomic swap. A crash
            # before the receipt can then be distinguished from another append.
            write_document(self.layout, path, result)
            writer.commit(digest)
            sync_directory(root.parent)
            return result

    def publish(self, request: PublicationRequest) -> ArtifactRef:
        request = type(request).model_validate_json(request.canonical_bytes())
        inputs = self._inputs(request)
        root = web_root(self.layout)
        directory = self.layout.path("campaigns", "web-publications", request.sha256)
        with artifact_lock(self.layout, "ball-web"):
            intent = write_document(self.layout, directory / "intent.json", request)
            base = BallDataset(root, "web") if root.exists() else None
            last, free = _records(directory)
            path = last or free
            result = (
                read_document(
                    self.layout, annotation_reference(self.layout, path), WebPublication
                )
                if last is not None
                else None
            )
            if (
                result is not None
                and base is not None
                and result.previous_digest != base.digest
                and not {clip.clip_id for clip in base.clips}.intersection(
                    item.metadata.clip_id for item in inputs.clips
                )
            ):
                # The swap of this record never happened, and another publication
                # was appended meanwhile. Build again on the current dataset.
                path, result = free, None
            if result is None or result.previous_digest == (
                base.digest if base else None
            ):
                # An undo can restore the exact pre-publication digest. Only
                # an unfinished exchange may be retried against that digest.
                with self.registry.transaction() as db:
                    completed = db.execute(
                        "SELECT 1 FROM web_publications WHERE request_id=?",
                        (request.sha256,),
                    ).fetchone()
                if completed or (directory / "receipt.json").exists():
                    raise ValueError("Completed Web publication cannot be reapplied")
                result = self._build(path, inputs, request.sha256, base)
                base = BallDataset(root, "web", expected_digest=result.digest)
            if (
                base is None
                or result.request_id != request.sha256
                or result.clip_ids
                != tuple(entry.metadata.clip_id for entry in inputs.clips)
            ):
                raise ValueError("Web publication does not match its intent")
            for item in inputs.clips:
                if (
                    base.metadata(item.metadata.clip_id) != item.metadata
                    or base.read_clip(item.metadata.clip_id).rows != item.rows
                ):
                    raise ValueError(
                        "Published Web clip differs from the saved annotation"
                    )
                base.verify_shard(item.metadata.clip_id)
            receipt = PublicationReceipt(
                task="ball",
                product=request.product,
                request_id=request.sha256,
                base_snapshot=inputs.product.base_snapshot,
                snapshot=annotation_reference(self.layout, path),
                adoptions=request.adoptions,
                added_clips=tuple(
                    item.manifest.clip_id
                    for item in inputs.clips
                    if item.manifest.clip_id not in result.reused_ids
                ),
                reused_clips=result.reused_ids,
                annotations=tuple(item.annotation for item in request.annotations)
                if not isinstance(request, PublishRequest)
                else (),
            )
            reference = write_document(self.layout, directory / "receipt.json", receipt)
            with self.registry.transaction() as db:
                self.catalog.protect(
                    protection(
                        self.layout,
                        identity="web-publication-" + reference.digest,
                        kind="publication",
                        reason="Web observations and prepared images",
                        roots=(reference, intent),
                        documents=(
                            receipt,
                            request,
                            *(item.manifest for item in inputs.clips),
                        ),
                    ),
                    database=db,
                )
                db.execute(
                    "INSERT OR IGNORE INTO web_publications VALUES (?,?,?)",
                    (
                        request.sha256,
                        intent.model_dump_json(),
                        reference.model_dump_json(),
                    ),
                )
                saved = db.execute(
                    "SELECT * FROM web_publications WHERE request_id=?",
                    (request.sha256,),
                ).fetchone()
                if (
                    saved["intent"] != intent.model_dump_json()
                    or saved["receipt"] != reference.model_dump_json()
                ):
                    raise ValueError(
                        "Registered Web publication differs from its receipt"
                    )
            return reference
