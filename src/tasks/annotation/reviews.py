"""Campaign-wide review coverage, separate from individual worker completion."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import Field

from src.tasks.ball_detection.annotation.inference import BallPredictionAdapter
from src.tasks.ball_detection.annotation.review.worker import (
    BallReviewServices,
    BallReviewWorker,
)
from src.tasks.ball_detection.annotation.video import VideoAnnotationInput
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import PreparationReceipt
from src.tasks.base.annotation.collection.ledger import CollectionLedger
from src.tasks.base.annotation.collection.local import (
    LocalInputLedger,
    LocalInputRegistration,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    ClipManifest,
    Digest,
    Document,
    SourceProvenance,
    content_digest,
)
from src.tasks.base.annotation.editing import ReviewContext, RevisionStore
from src.tasks.base.annotation.editing.contracts import BlankAnnotationContext
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan, LocalAnnotationPlan, references
from src.tasks.base.annotation.predictions import PredictionReceipt, Predictions
from src.tasks.base.annotation.workers.contracts import (
    AttemptResult,
    Launch,
    WorkRequest,
)
from src.tasks.base.annotation.workers.ledger import WorkerLedger

from .contracts import LocalVideoManifest

# Registration binds the ball-owned blank adapter without launching a worker.
LOCAL_VIDEO_ADAPTER = "ball_video_annotation"
LOCAL_VIDEO_ADAPTER_VERSION = "3"

# Review worker states that block publication until an explicit decision.
DECISION_STATES = frozenset(
    {
        "deferred",
        "not_applicable",
        "failed",
        "cancelled",
        "quota",
        "timed_out",
        "validation_failed",
    }
)


class SourceCompletion(Document):
    source_id: Digest
    state: Literal["prepared", "excluded"]
    preparation: ArtifactRef | None
    reason: str | None


class ClipReview(Document):
    request: ArtifactRef
    result: ArtifactRef


class CampaignReview(Document):
    schema_version: Literal["annotation.campaign-review.v1"] = (
        "annotation.campaign-review.v1"
    )
    plan: ArtifactRef
    sources: tuple[SourceCompletion, ...] = Field(min_length=1)
    reviews: tuple[ClipReview, ...] = Field(min_length=1)


def require_supported(plan: CampaignPlan) -> None:
    """Enable only products whose complete review/publication path is connected."""
    if plan.phase != "production" or len(plan.tasks) != 1:
        raise ValueError("production workflow currently requires one ball task")
    task = plan.tasks[0]
    if task.learning is not None:
        raise ValueError("production ball annotation ends at publication")
    if task.task != "ball" or [
        (p.product, p.dataset_task, p.component) for p in task.products
    ] != [("frames", "ball_detection", "frames")]:
        raise ValueError(
            "production review/publication currently supports ball frames only"
        )


def requests(
    layout: AnnotationLayout,
    plan: CampaignPlan | LocalAnnotationPlan,
    plan_ref: ArtifactRef,
) -> tuple[ArtifactRef, ...]:
    """Resolve immutable requests from explicit prediction or blank input types."""
    if isinstance(plan, LocalAnnotationPlan):
        if read_document(layout, plan_ref, LocalAnnotationPlan) != plan:
            raise ValueError("local request plan differs from its immutable reference")
        entries = LocalInputLedger(layout).entries(plan)
        manifest = read_document(layout, plan.input_manifest, LocalVideoManifest)
        inputs = [
            read_local_context(layout, entry.context, plan_ref) for entry in entries
        ]
        if len(inputs) != len(manifest.videos) or set(inputs) != {
            v.annotation for v in manifest.videos
        }:
            raise ValueError(
                "local input registration does not cover the frozen video set"
            )
        for entry in entries:
            request = read_document(layout, entry.request, WorkRequest)
            if request.payload != entry.context:
                raise ValueError(
                    "local work request belongs to a different camera context"
                )
        return tuple(entry.request for entry in entries)
    require_supported(plan)
    return prediction_requests(
        layout,
        plan,
        plan_ref,
        Predictions(layout, plan).completed(BallPredictionAdapter()),
    )


def read_local_context(
    layout: AnnotationLayout, reference: ArtifactRef, plan_ref: ArtifactRef
) -> VideoAnnotationInput:
    """Task boundary for later worker/publisher consumers of a blank context."""
    context = read_document(layout, reference, BlankAnnotationContext)
    if context.plan != plan_ref or context.task != "ball":
        raise ValueError("blank context belongs to another plan/task")
    return _validate_local_context(layout, context)


def _validate_local_context(
    layout: AnnotationLayout, context: BlankAnnotationContext
) -> VideoAnnotationInput:
    plan = read_document(layout, context.plan, LocalAnnotationPlan)
    inputs = read_document(layout, plan.input_manifest, LocalVideoManifest)
    expected: VideoAnnotationInput = read_document(layout, context.task_input, VideoAnnotationInput)
    video = next((v for v in inputs.videos if v.annotation == expected), None)
    if plan.task != context.task or context.task != "ball" or video is None:
        raise ValueError("blank task input is not in the frozen plan input manifest")
    manifest = read_document(layout, context.manifest, ClipManifest)
    source = expected.source
    if (
        not isinstance(manifest.source, SourceProvenance)
        or manifest.jpeg is None
        or (
            manifest.source.provider,
            manifest.source.channel_id,
            manifest.source.video_id,
            manifest.source.origin_url,
        )
        != (
            "local",
            content_digest(source.recording_id),
            source.sha256,
            Path(video.path).as_uri(),
        )
        or (manifest.source.media.digest, manifest.source.media.size_bytes)
        != (source.media_sha256, source.size_bytes)
        or (context.source_media.digest, context.source_media.size_bytes)
        != (source.media_sha256, source.size_bytes)
        or manifest.preparation_digest != expected.sha256
        or (
            manifest.width,
            manifest.height,
            Fraction(manifest.time_base),
            Fraction(manifest.nominal_fps),
        )
        != (
            source.width,
            source.height,
            Fraction(source.time_base),
            Fraction(source.nominal_fps),
        )
        or manifest.source_range != expected.frame_range
        or (manifest.target_range.start, manifest.target_range.stop)
        != (0, len(expected.frames))
        or tuple((r.source_frame_index, r.source_pts) for r in manifest.frames)
        != tuple((r.frame_index, r.pts) for r in expected.frames)
    ):
        raise ValueError(
            "blank image manifest mixes a different camera/input/frame/PTS"
        )
    verify_reference(layout, context.source_media)
    verify_reference(layout, manifest.media)
    return expected


def local_video_request(
    layout: AnnotationLayout,
    plan: LocalAnnotationPlan,
    plan_ref: ArtifactRef,
    manifest_ref: ArtifactRef,
    task_input: ArtifactRef,
    source_media: ArtifactRef,
) -> LocalInputRegistration:
    """Bind one camera's real images and annotation input without a prediction receipt."""
    if read_document(layout, plan_ref, LocalAnnotationPlan) != plan:
        raise ValueError("local request plan differs from its immutable reference")
    context = BlankAnnotationContext(
        plan=plan_ref,
        task="ball",
        manifest=manifest_ref,
        task_input=task_input,
        source_media=source_media,
    )
    _validate_local_context(layout, context)
    manifest = read_document(layout, manifest_ref, ClipManifest)
    context_ref = write_document(
        layout,
        layout.path("annotations", "ball", manifest.clip_id, "context.json"),
        context,
    )
    request = WorkRequest(
        adapter=LOCAL_VIDEO_ADAPTER,
        adapter_version=LOCAL_VIDEO_ADAPTER_VERSION,
        stage="review",
        subject_id=manifest.clip_id,
        payload=context_ref,
        inputs=(manifest_ref, task_input, source_media),
    )
    request_ref = write_document(
        layout,
        layout.path(
            "campaigns",
            plan.campaign_id,
            "review",
            "ball",
            manifest.clip_id,
            "request.json",
        ),
        request,
    )
    return LocalInputRegistration(context=context_ref, request=request_ref)


def prediction_requests(
    layout: AnnotationLayout,
    plan: CampaignPlan,
    plan_ref: ArtifactRef,
    predictions: tuple[ArtifactRef, ...],
) -> tuple[ArtifactRef, ...]:
    """Bind validated, fixed predictions to the matching review state domain."""
    if read_document(layout, plan_ref, CampaignPlan) != plan:
        raise ValueError("review request plan differs from its immutable reference")
    results = []
    for prediction_ref in predictions:
        prediction = read_document(layout, prediction_ref, PredictionReceipt)
        root = layout.path(
            "campaigns", plan.campaign_id, "review", "ball", prediction.context.clip_id
        )
        context = ReviewContext(
            plan=plan_ref,
            task="ball",
            manifest=prediction.context.manifest,
            prediction=prediction_ref,
        )
        context_ref = RevisionStore(layout).bind_context(context, BallReviewServices())
        request = WorkRequest(
            adapter=BallReviewWorker.name,
            adapter_version=BallReviewWorker.version,
            stage="review",
            subject_id=prediction.context.clip_id,
            payload=context_ref,
            inputs=(context.manifest, context.prediction),
        )
        results.append(write_document(layout, root / "request.json", request))
    return tuple(results)


def sources(
    layout: AnnotationLayout, plan: CampaignPlan
) -> tuple[SourceCompletion, ...] | None:
    ledger = CollectionLedger(layout)
    with ledger.registry.transaction() as database:
        rows = database.execute(
            "SELECT id,state,preparation,reason FROM sources WHERE campaign_id=? ORDER BY id",
            (plan.campaign_id,),
        ).fetchall()
        pending = database.execute(
            "SELECT count(*) FROM annotation_tasks WHERE campaign_id=? AND state NOT IN ('predicted','reviewing','adopted')",
            (plan.campaign_id,),
        ).fetchone()[0]
    if (
        not rows
        or pending
        or any(row["state"] not in {"prepared", "excluded"} for row in rows)
        or sum(row["state"] == "prepared" for row in rows) != plan.counts.videos
    ):
        return None
    result = tuple(
        SourceCompletion(
            source_id=row["id"],
            state=row["state"],
            preparation=ArtifactRef.model_validate_json(row["preparation"])
            if row["preparation"] is not None
            else None,
            reason=row["reason"],
        )
        for row in rows
    )
    for row in result:
        if row.state == "prepared" and row.preparation is None:
            raise ValueError("prepared source has no preparation receipt")
        if row.state == "excluded" and not (row.reason or "").strip():
            raise ValueError("excluded source requires its reason")
        if row.preparation is not None:
            verify_reference(layout, row.preparation)
    return result


def adoption(
    layout: AnnotationLayout,
    request_ref: ArtifactRef,
    result_ref: ArtifactRef,
    plan_ref: ArtifactRef,
) -> ArtifactRef:
    request = read_document(layout, request_ref, WorkRequest)
    result = read_document(layout, result_ref, AttemptResult)
    launch = read_document(layout, result.launch, Launch)
    if (
        launch.request != request
        or launch.plan != plan_ref
        or result.outcome.status != "complete"
        or result.outcome.adoption is None
    ):
        raise ValueError(
            "campaign review requires the matching completed worker adoption"
        )
    for reference in references(result):
        verify_reference(layout, reference)
    return result.outcome.adoption


def close_reviews(
    layout: AnnotationLayout, plan: CampaignPlan, plan_ref: ArtifactRef
) -> ArtifactRef | None:
    source_rows = sources(layout, plan)
    if source_rows is None:
        return None
    expected = requests(layout, plan, plan_ref)
    _coverage(layout, source_rows, expected)
    ledger = WorkerLedger(layout)
    reviews = []
    for request_ref in expected:
        request = read_document(layout, request_ref, WorkRequest)
        row = ledger.task(request.work_id)
        if row["state"] != "complete":
            return None
        result_ref = ArtifactRef.model_validate_json(row["result"])
        adoption(layout, request_ref, result_ref, plan_ref)
        reviews.append(ClipReview(request=request_ref, result=result_ref))
    review = CampaignReview(plan=plan_ref, sources=source_rows, reviews=tuple(reviews))
    result: ArtifactRef = write_document(
        layout,
        layout.path("campaigns", plan.campaign_id, "workflow", "review.json"),
        review,
    )
    return result


def validate_closed(
    layout: AnnotationLayout,
    plan: CampaignPlan,
    plan_ref: ArtifactRef,
    reference: ArtifactRef | None = None,
) -> tuple[ArtifactRef, ...]:
    expected_path = layout.path(
        "campaigns", plan.campaign_id, "workflow", "review.json"
    )
    if not expected_path.is_file():
        raise ValueError("Missing registered campaign review closure")
    registered = annotation_reference(layout, expected_path)
    if reference is not None and reference != registered:
        raise ValueError("publication requires the registered campaign review closure")
    review = read_document(layout, registered, CampaignReview)
    expected = requests(layout, plan, plan_ref)
    if (
        review.plan != plan_ref
        or review.sources != sources(layout, plan)
        or tuple(item.request for item in review.reviews) != expected
    ):
        raise ValueError("campaign review does not cover the current source/clip set")
    _coverage(layout, review.sources, expected)
    return tuple(
        sorted(
            (
                adoption(layout, row.request, row.result, plan_ref)
                for row in review.reviews
            ),
            key=lambda item: item.digest,
        )
    )


def _coverage(
    layout: AnnotationLayout,
    source_rows: tuple[SourceCompletion, ...],
    expected: tuple[ArtifactRef, ...],
) -> None:
    prepared = []
    for source in source_rows:
        if source.preparation is None:
            continue
        preparation = read_document(layout, source.preparation, PreparationReceipt)
        if preparation.source_id != source.source_id:
            raise ValueError("source completion names a different preparation")
        if source.state == "prepared":
            prepared.extend(preparation.clips)
    reviewed = []
    for reference in expected:
        work = read_document(layout, reference, WorkRequest)
        context = read_document(layout, work.payload, ReviewContext)
        reviewed.append(context.manifest)
    if (
        len(set(prepared)) != len(prepared)
        or set(prepared) != set(reviewed)
        or len(prepared) != len(reviewed)
    ):
        raise ValueError("campaign review must cover every prepared clip exactly once")
