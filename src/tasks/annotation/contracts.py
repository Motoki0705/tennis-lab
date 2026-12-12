"""Composition inputs: fixed resource costs, concrete operations and campaign runtime."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from src.tasks.ball_detection.annotation.video import VideoAnnotationInput
from src.tasks.base.annotation.collection.contracts import (
    HistoricalSource,
    SourceCandidate,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    Digest,
    Document,
    Identifier,
    PositiveInt,
)
from src.tasks.base.annotation.execution.contracts import QueueConfiguration
from src.tasks.base.annotation.images.contracts import PageView
from src.tasks.base.annotation.reproducibility import CodeBoundDocument
from src.tasks.base.annotation.storage.comparison.contracts import ReadLimits


class StageCost(Document):
    stage: Identifier
    pss_bytes: PositiveInt
    storage_bytes: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    gpu_seconds: float = Field(ge=0)


class WorkerRuntimeSettings(Document):
    """Worker/service costs independent of collection, inference and GPU queues."""

    codex_binary: str = Field(min_length=1)
    codex_home: str = Field(min_length=1)
    costs: tuple[StageCost, ...] = Field(min_length=1)
    maximum_services_per_attempt: PositiveInt = 100

    def cost(self, stage: str) -> StageCost:
        matching = [cost for cost in self.costs if cost.stage == stage]
        if len(matching) != 1:
            raise ValueError(
                f"exactly one frozen resource cost is required for {stage}"
            )
        return matching[0]


class RuntimeSettings(WorkerRuntimeSettings):
    queue: QueueConfiguration
    maximum_clips_per_prediction_batch: PositiveInt = 4


class Runtime(RuntimeSettings, CodeBoundDocument):
    schema_version: Literal["annotation.runtime.v1"] = "annotation.runtime.v1"
    plan: ArtifactRef
    scope: ArtifactRef


class LocalAnnotationRuntime(WorkerRuntimeSettings, CodeBoundDocument):
    schema_version: Literal["annotation.local-runtime.v1"] = (
        "annotation.local-runtime.v1"
    )
    plan: ArtifactRef
    scope: ArtifactRef


class AnnotationContinuationPolicy(Document):
    """Prior authorization for this direct-annotation workflow only."""

    schema_version: Literal["annotation.automatic-continuation.v1"] = (
        "annotation.automatic-continuation.v1"
    )
    plan: ArtifactRef
    runtime: ArtifactRef
    scope: ArtifactRef
    timeout_seconds: Literal[5400] = 5400
    trigger: Literal["timed_out_with_new_processed_frames"] = (
        "timed_out_with_new_processed_frames"
    )


class AnnotationContinuation(Document):
    policy: ArtifactRef
    request: ArtifactRef
    after_attempt: str = Field(min_length=1)
    action: Literal["continue", "complete", "hold"]
    state: str
    revision: ArtifactRef | None
    processed_before: int | None = Field(ge=0)
    processed_after: int | None = Field(ge=0)
    remaining: int | None = Field(ge=0)
    reason: str = Field(min_length=1)


class LocalVideoInput(Document):
    """A scene-selected original and the task-owned exact expected input."""

    path: str = Field(min_length=1)
    annotation: VideoAnnotationInput


class LocalVideoManifest(Document):
    schema_version: Literal["annotation.local-videos.v1"] = "annotation.local-videos.v1"
    videos: tuple[LocalVideoInput, ...] = Field(min_length=1)


class HistoryEntry(Document):
    source: HistoricalSource
    evidence: ArtifactRef


class HistoryManifest(Document):
    entries: tuple[HistoryEntry, ...]


class CandidateManifest(Document):
    candidates: tuple[SourceCandidate, ...]


class HistoryOperation(Document):
    action: Literal["history"] = "history"
    manifest: ArtifactRef


class AcquireOperation(Document):
    action: Literal["acquire"] = "acquire"
    source_id: Digest
    retry: bool = False


class ScreenOperation(Document):
    action: Literal["screen_prepare"] = "screen_prepare"
    source_id: Digest


class RestoreSourceOperation(Document):
    action: Literal["restore_source"] = "restore_source"
    source_id: Digest
    attempt: Identifier


class PrepareOperation(Document):
    action: Literal["prepare"] = "prepare"
    source_id: Digest


class RetireExcludedOperation(Document):
    action: Literal["retire_excluded"] = "retire_excluded"
    source_id: Digest


class PreviewOperation(Document):
    action: Literal["screen_preview"] = "screen_preview"
    service_request: ArtifactRef


class PredictOperation(Document):
    action: Literal["predict"] = "predict"
    task: Literal["ball", "player"]
    clips: tuple[ArtifactRef, ...] = Field(min_length=1)


class PredictionPreviewOperation(Document):
    action: Literal["prediction_preview"] = "prediction_preview"
    task: Literal["ball", "player"]
    prediction: ArtifactRef
    drawing: Literal["plain", "prediction"]
    view: PageView


class ReviewOperation(Document):
    action: Literal["review_service"] = "review_service"
    service_request: ArtifactRef


class ServiceSessionOperation(Document):
    action: Literal["service_session"] = "service_session"
    session: PositiveInt
    maximum_requests: int = Field(ge=1, le=128)
    maximum_services_per_attempt: PositiveInt
    duration_seconds: float = Field(gt=0, le=600)


class PublishOperation(Document):
    action: Literal["publish_ball"] = "publish_ball"
    review: ArtifactRef


class BootstrapModelOperation(Document):
    action: Literal["bootstrap_model"] = "bootstrap_model"
    task: Identifier
    evidence: ArtifactRef


class InspectStorageOperation(Document):
    action: Literal["inspect_storage"] = "inspect_storage"
    specification: ArtifactRef
    limits: ReadLimits


class CompareStorageOperation(Document):
    action: Literal["compare_storage"] = "compare_storage"
    request: ArtifactRef


class OperationInput(Document):
    plan: ArtifactRef
    operation: Annotated[
        HistoryOperation
        | AcquireOperation
        | RestoreSourceOperation
        | ScreenOperation
        | PrepareOperation
        | RetireExcludedOperation
        | PreviewOperation
        | PredictionPreviewOperation
        | ReviewOperation
        | ServiceSessionOperation
        | PublishOperation
        | BootstrapModelOperation
        | InspectStorageOperation
        | CompareStorageOperation
        | PredictOperation,
        Field(discriminator="action"),
    ]

    @property
    def logical_id(self) -> str:
        """Retry authorizes an acquisition attempt; it does not identify new work."""
        result: str
        if isinstance(self.operation, AcquireOperation):
            result = self.model_copy(
                update={"operation": self.operation.model_copy(update={"retry": False})}
            ).sha256
        else:
            result = self.sha256
        return result

    @property
    def stage(self) -> str:
        action = self.operation.action
        if action == "restore_source":
            return "acquire"
        if action == "retire_excluded":
            return "prepare"
        if isinstance(self.operation, PredictOperation):
            return "infer_" + self.operation.task
        if action in {
            "screen_prepare",
            "screen_preview",
            "review_service",
            "service_session",
            "prediction_preview",
        }:
            return "render"
        return action


class CompletionEvidence(Document):
    review: ArtifactRef
    publication_operation: ArtifactRef
    completion: ArtifactRef


class OperationReceipt(Document):
    operation: ArtifactRef
    status: Literal["complete", "not_applicable"]
    results: tuple[ArtifactRef, ...]
    reason: str | None


class RetryWorker(Document):
    action: Literal["retry_worker"] = "retry_worker"
    request: ArtifactRef
    after_attempt: str = Field(min_length=1)


class ContinueReview(Document):
    """Authorize another attempt of a stopped review that verified new coverage."""

    action: Literal["continue_review"] = "continue_review"
    request: ArtifactRef
    after_attempt: str = Field(min_length=1)
    max_attempts: int = Field(ge=2)


class ResumeWorkers(Document):
    action: Literal["resume_workers"] = "resume_workers"


class CancelPendingStage(Document):
    action: Literal["cancel_pending_stage"] = "cancel_pending_stage"
    launch: ArtifactRef


class ReopenScreening(Document):
    action: Literal["reopen_incomplete_screening"] = "reopen_incomplete_screening"
    request: ArtifactRef
    after_attempt: str = Field(min_length=1)
    selection: ArtifactRef


class ObserveHostSpace(Document):
    action: Literal["observe_host_space"] = "observe_host_space"
    policy: ArtifactRef


class RecoveryInput(Document):
    plan: ArtifactRef
    reason: str = Field(min_length=1)
    operation: Annotated[
        RetryWorker
        | ContinueReview
        | ResumeWorkers
        | CancelPendingStage
        | ReopenScreening
        | ObserveHostSpace,
        Field(discriminator="action"),
    ]


class RecoveryReceipt(Document):
    request: ArtifactRef
    worker_attempt: str | None = None

    @model_validator(mode="before")  # type: ignore[untyped-decorator]
    @classmethod
    def accept_legacy_null_learning_request(cls, data: object) -> object:
        # Older worker recovery receipts explicitly serialized the absent request.
        if (
            isinstance(data, dict)
            and "learning_request" in data
            and data["learning_request"] is None
        ):
            data = dict(data)
            del data["learning_request"]
        return data
