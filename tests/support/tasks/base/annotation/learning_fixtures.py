from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    ModelRef,
    ProductOutcome,
    PublicationReceipt,
    content_digest,
)
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
    StageExit,
    StageLaunch,
)
from src.tasks.base.annotation.execution.runner import stage_directory
from src.tasks.base.annotation.learning import Learning
from src.tasks.base.annotation.learning.contracts import (
    CampaignCompletion,
    CompletedStage,
    DatasetPartition,
    EvaluationReceipt,
    FixedEvaluation,
    LearningIntent,
    LearningRuntime,
    SelectionVerdict,
    StageCost,
    StageFailure,
    StageInput,
    TaskProducts,
    TrainingReceipt,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan, save_plan
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)


class Crash(BaseException):
    pass


class Adapter:
    def retained_references(
        self,
        layout: AnnotationLayout,
        intent: LearningIntent,
        evaluation: EvaluationReceipt,
    ) -> tuple[ArtifactRef, ...]:
        return self.dependencies

    task = "detector"
    product = "boxes"

    def __init__(self) -> None:
        self.accept = True
        self.complete_metrics = True
        self.use_test = False
        self.selections = 0
        self.dependencies: tuple[ArtifactRef, ...] = ()
        self.result_dependencies: tuple[ArtifactRef, ...] = ()
        self.resume_dependencies: tuple[ArtifactRef, ...] = ()

    def training_partition(
        self, layout: AnnotationLayout, snapshot: ArtifactRef
    ) -> DatasetPartition:
        members = json.loads(layout.artifact_path(snapshot).read_bytes())
        return DatasetPartition(
            manifest=snapshot,
            split="train",
            sources=tuple(members["sources"]),
            clips=tuple(members["clips"]),
        )

    def validate_partition(
        self, layout: AnnotationLayout, partition: DatasetPartition
    ) -> None:
        members = json.loads(layout.artifact_path(partition.manifest).read_bytes())
        assert members == {
            "sources": list(partition.sources),
            "clips": list(partition.clips),
        }

    def validate_intent(self, layout: AnnotationLayout, intent: LearningIntent) -> None:
        assert layout.artifact_path(intent.recipe).read_bytes() == b"fresh optimizer"

    def input_references(
        self, layout: AnnotationLayout, intent: LearningIntent
    ) -> tuple[ArtifactRef, ...]:
        return self.dependencies

    def result_references(
        self, layout: AnnotationLayout, result: TrainingReceipt | EvaluationReceipt
    ) -> tuple[ArtifactRef, ...]:
        return self.result_dependencies

    def command(
        self, layout: AnnotationLayout, request: ArtifactRef, result: Path
    ) -> tuple[str, ...]:
        return (
            sys.executable,
            "fixture-only",
            str(layout.artifact_path(request)),
            str(result),
        )

    def validate_training(
        self, layout: AnnotationLayout, intent: LearningIntent, receipt: TrainingReceipt
    ) -> None:
        assert (
            layout.artifact_path(receipt.provenance).read_bytes()
            == intent.canonical_bytes()
        )

    def validate_evaluation(
        self,
        layout: AnnotationLayout,
        intent: LearningIntent,
        receipt: EvaluationReceipt,
    ) -> None:
        metrics = json.loads(layout.artifact_path(receipt.metrics).read_bytes())
        if not metrics["complete"]:
            raise ValueError("required task validation metric is missing")

    def resume_references(
        self, layout: AnnotationLayout, intent: LearningIntent, checkpoint: ArtifactRef
    ) -> tuple[ArtifactRef, ...]:
        if layout.artifact_path(checkpoint).read_bytes() != intent.canonical_bytes():
            raise ValueError("checkpoint belongs to another training intent")
        return self.resume_dependencies

    def select(
        self, layout: AnnotationLayout, intent: LearningIntent, evaluation: ArtifactRef
    ) -> SelectionVerdict:
        self.selections += 1
        assert intent.selection_policy is not None
        return SelectionVerdict(
            evaluation=evaluation,
            policy=intent.selection_policy,
            status="passed" if self.accept else "rejected",
            reason="fixture task judgment",
        )


class Executor:
    """Persist fake queue admission; never execute a command or allocate a GPU."""

    def __init__(self, layout: AnnotationLayout) -> None:
        self.layout = layout
        self.accepted: list[ArtifactRef] = []
        self.crash_after_accept = False

    def status(self, ref: ArtifactRef) -> dict[str, Any]:
        launch = read_document(self.layout, ref, StageLaunch)
        directory = stage_directory(self.layout, launch)
        if (directory / "exit.json").exists():
            exit_ref = annotation_reference(self.layout, directory / "exit.json")
            receipt = read_document(self.layout, exit_ref, StageExit)
            return {
                "state": receipt.status,
                "exit": exit_ref.model_dump(),
                "reason": receipt.reason,
            }
        return {
            "state": "queued" if (directory / "queue.accepted").exists() else "pending"
        }

    def submit(self, launch: StageLaunch) -> dict[str, Any]:
        directory = stage_directory(self.layout, launch)
        ref = write_document(self.layout, directory / "launch.json", launch)
        if not (directory / "queue.accepted").exists():
            write_asset(
                self.layout, directory / "queue.accepted", ref.canonical_bytes()
            )
            self.accepted.append(ref)
        if self.crash_after_accept:
            self.crash_after_accept = False
            raise Crash("queue accepted, parent response lost")
        return {"state": "queued"}

    def finish(
        self, ref: ArtifactRef, adapter: Adapter, *, failed: bool = False
    ) -> ArtifactRef:
        launch = read_document(self.layout, ref, StageLaunch)
        assert launch.input is not None
        request = read_document(self.layout, launch.input, StageInput)
        intent = read_document(self.layout, request.intent, LearningIntent)
        result_path = Path(launch.command[-1])
        if request.stage == "train":
            weights = write_asset(
                self.layout,
                result_path.parent / "weights.bin",
                (intent.sha256 + "weights").encode(),
            )
            candidate = ModelRef(
                task=intent.task,
                version="candidate-" + intent.sha256[:12],
                training_weights=weights,
                inference_weights=weights,
                configuration=intent.parent.model.configuration,
            )
            provenance = write_asset(
                self.layout,
                result_path.parent / "provenance.json",
                intent.canonical_bytes(),
            )
            result: TrainingReceipt | EvaluationReceipt = TrainingReceipt(
                request=launch.input, candidate=candidate, provenance=provenance
            )
        else:
            assert request.training is not None
            completed = read_document(self.layout, request.training, CompletedStage)
            training = read_document(self.layout, completed.result, TrainingReceipt)
            fixed = read_document(self.layout, intent.fixed_evaluation, FixedEvaluation)
            metrics = write_asset(
                self.layout,
                result_path.parent / "metrics.json",
                json.dumps(
                    {"complete": adapter.complete_metrics, "task_metric": 2.5}
                ).encode(),
            )
            partition = fixed.test if adapter.use_test else fixed.validation
            assert partition is not None
            result = EvaluationReceipt(
                request=launch.input,
                training=request.training,
                candidate=training.candidate,
                baseline=intent.parent,
                validation=partition,
                metrics=metrics,
            )
        result_ref = write_document(self.layout, result_path, result)
        directory = stage_directory(self.layout, launch)
        stdout = write_asset(
            self.layout, directory / "stdout.log", b"synthetic execution"
        )
        stderr = write_asset(self.layout, directory / "stderr.log", b"")
        write_document(
            self.layout,
            directory / "exit.json",
            StageExit(
                launch=ref,
                status="failed" if failed else "succeeded",
                exit_code=1 if failed else 0,
                started_at="2026-01-01T00:00:00Z",
                ended_at="2026-01-01T00:00:01Z",
                elapsed_seconds=1.0,
                stdout=stdout,
                stderr=stderr,
                reason="interrupted after checkpoint" if failed else None,
            ),
        )
        return result_ref


class Environment:
    def __init__(self, root: Path) -> None:
        self.layout = AnnotationLayout.testing(root)
        self.executor = Executor(self.layout)
        self.adapter = Adapter()
        self.learning = Learning(self.layout, executor=self.executor)
        self.common = write_asset(
            self.layout, self.layout.path("models", "fixture.bin"), b"fixture"
        )
        self.model = ModelRef(
            task="detector",
            version="initial",
            training_weights=self.common,
            inference_weights=self.common,
            configuration=self.common,
        )
        self.learning.models.bootstrap(self.model, self.common)
        self.val = self.partition("validation", "val")
        self.test = self.partition("test", "test")
        self.fixed = write_document(
            self.layout,
            self.layout.path("models", "fixed-evaluation.json"),
            FixedEvaluation(task="detector", validation=self.val, test=self.test),
        )
        self.recipe = write_asset(
            self.layout, self.layout.path("models", "recipe.txt"), b"fresh optimizer"
        )
        self.adapter.dependencies = (
            write_asset(
                self.layout,
                self.layout.path("models", "nested-input.bin"),
                b"task input",
            ),
        )
        self.runtime = LearningRuntime(
            scope=self.common,
            queue=QueueConfiguration(
                script="/fixture/queue.sh",
                script_digest=self.common.digest,
                directory="/fixture/queue",
                session="fixture",
                issue=1135,
            ),
            train=StageCost(
                stage="train",
                pss_bytes=1,
                storage_bytes=1,
                gpu_seconds=60.0,
                timeout_seconds=40.0,
            ),
            evaluate=StageCost(
                stage="evaluate",
                pss_bytes=1,
                storage_bytes=1,
                gpu_seconds=60.0,
                timeout_seconds=40.0,
            ),
        )

    def partition(
        self, split: Literal["train", "validation", "test"], identity: str
    ) -> DatasetPartition:
        source, clip = (
            content_digest(["source", identity]),
            content_digest(["clip", identity]),
        )
        ref = write_asset(
            self.layout,
            self.layout.path("models", identity + "-dataset.json"),
            json.dumps({"sources": [source], "clips": [clip]}).encode(),
        )
        return DatasetPartition(
            manifest=ref, split=split, sources=(source,), clips=(clip,)
        )

    def campaign(
        self,
        name: str = "cycle-one",
        *,
        policy: bool = True,
        configured: bool = True,
        added: bool = True,
        incomplete: bool = False,
        overlap: str | None = None,
        model: ModelRef | None = None,
        added_clips: tuple[str, ...] | None = None,
        evaluation_recipe: ArtifactRef | None = None,
    ) -> ArtifactRef:
        train = self.partition("train", overlap or name)
        ref = self.common.model_dump()
        selected = model or self.model
        products = [
            {
                "product": p,
                "dataset_task": "detector",
                "dataset_version": name,
                "component": p,
                "base_snapshot": None,
                "generation_policy": ref,
            }
            for p in ("boxes", "poses", "ball-join")
        ]
        plan = CampaignPlan.model_validate_json(
            json.dumps(
                {
                    "campaign_id": name,
                    "phase": "production",
                    "annotation_root": str(self.layout.root),
                    "counts": {
                        "channels": 1,
                        "videos_per_channel": 1,
                        "max_clips_per_video": 1,
                    },
                    "selection": ref,
                    "preparation": ref,
                    "code_commit": "a" * 40,
                    "code_diff_digest": "b" * 64,
                    "agent_model": "gpt-6.1-sol",
                    "agent_effort": "max",
                    "resources": {
                        "codex_workers": 1,
                        "additional_storage_bytes": 1_000_000,
                        "minimum_free_bytes": 1,
                        "total_pss_bytes": 2 * 1024**3,
                        "gpu_seconds": 120,
                        "stages": [
                            {
                                "stage": stage,
                                "kind": "gpu",
                                "parallel": 1,
                                "threads_per_process": 1,
                            }
                            for stage in ("train", "evaluate")
                        ],
                    },
                    "tasks": [
                        {
                            "task": "detector",
                            "model": selected.model_dump(),
                            "inference": ref,
                            "review": {
                                "policy": ref,
                                "preview_evidence": ref,
                                "decision": ref,
                            },
                            "learning": {
                                "recipe": self.recipe.model_dump(),
                                "validation": self.fixed.model_dump(),
                                "evaluation_recipe": evaluation_recipe.model_dump() if evaluation_recipe else None,
                                "selection_policy": ref if policy else None,
                            }
                            if configured
                            else None,
                            "products": products,
                        }
                    ],
                }
            )
        )
        plan_ref = annotation_reference(self.layout, save_plan(self.layout, plan))
        publication = PublicationReceipt(
            task="detector",
            product="boxes",
            request_id=content_digest(name),
            base_snapshot=None,
            snapshot=train.manifest,
            adoptions=(self.common,) if added else (),
            added_clips=(train.clips if added_clips is None else added_clips) if added else (),
            reused_clips=() if added and added_clips is None else train.clips,
        )
        publication_ref = write_document(
            self.layout,
            self.layout.path("campaigns", name, "publication.json"),
            publication,
        )
        outcomes = (
            ProductOutcome(
                product="boxes",
                status="published",
                publication=publication_ref,
                reason=None,
            ),
            ProductOutcome(
                product="poses",
                status="pending" if incomplete else "not_applicable",
                publication=None,
                reason=None if incomplete else "fixture has no pose targets",
            ),
            ProductOutcome(
                product="ball-join",
                status="not_applicable",
                publication=None,
                reason="fixture has no joined target",
            ),
        )
        return write_document(
            self.layout,
            self.layout.path("campaigns", name, "completion.json"),
            CampaignCompletion(
                plan=plan_ref, tasks=(TaskProducts(task="detector", products=outcomes),)
            ),
        )

    def register(self, **kwargs: Any) -> ArtifactRef:
        result = self.learning.register(self.campaign(**kwargs), self.adapter)
        assert result.intent is not None
        return result.intent

    def train_and_evaluate(
        self, intent: ArtifactRef, *, finish_selection: bool = True
    ) -> Any:
        outcome = self.learning.tick(intent, self.adapter, self.runtime)
        assert outcome.state == "training_pending" and outcome.launch is not None
        self.executor.finish(outcome.launch, self.adapter)
        outcome = self.learning.tick(intent, self.adapter, self.runtime)
        assert outcome.state == "evaluation_pending" and outcome.launch is not None
        self.executor.finish(outcome.launch, self.adapter)
        return (
            self.learning.tick(intent, self.adapter, self.runtime)
            if finish_selection
            else outcome
        )


@pytest.fixture
def env(tmp_path: Path) -> Environment:
    return Environment(tmp_path / "annotation")


def stale_failure(
    env: Environment, stage: Literal["train", "evaluate"]
) -> tuple[ArtifactRef, ArtifactRef, Path]:
    """Persist the false interruption produced by the previous queue observer."""
    intent = env.register()
    state = env.learning.tick(intent, env.adapter, env.runtime)
    assert state.launch is not None
    if stage == "evaluate":
        env.executor.finish(state.launch, env.adapter)
        state = env.learning.tick(intent, env.adapter, env.runtime)
        assert state.launch is not None
    launch = read_document(env.layout, state.launch, StageLaunch)
    assert launch.input is not None
    directory = env.layout.artifact_path(launch.input).parent
    write_document(
        env.layout,
        directory / "failure.json",
        StageFailure(
            request=launch.input,
            launch=state.launch,
            reason="queue registration has no unique lifecycle state",
        ),
    )
    return intent, state.launch, directory
