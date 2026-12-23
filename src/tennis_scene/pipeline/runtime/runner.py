"""Execute ready nodes and finalize clips using a shared dependency plan."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from src.tennis_scene.pipeline.runtime.batching import (
    BatchAdapter,
    BatchConfig,
    BatchJob,
    SourceMemory,
    WorkingMemory,
    drain_batch_jobs,
)
from src.tennis_scene.pipeline.runtime.cpu_workers import (
    CpuPool,
    ExportWork,
    NodeWork,
    TaskFailure,
    assemble_inputs,
    finish_interrupt_cleanup,
    load_artifact,
    worker_result,
)
from src.tennis_scene.pipeline.runtime.errors import is_clip_failure
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
    NodeDecision,
    NodeKey,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    InferenceRuntime,
    ModelBorrower,
    ModelEventHook,
)
from src.tennis_scene.pipeline.runtime.model_assets import asset_hashes
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipStore,
    artifact_memory_bytes,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import (
    adopt_scene_export,
    export_scene,
    stage_scene_export,
    validate_scene_reference,
)
from src.tennis_scene.schema import SceneResult
from src.utils.inference_recording import (
    WORKER_EVENTS_FILE,
    WorkerRecording,
    measured,
    merge_worker_events,
    recording_context,
    span,
    worker_recording_context,
)

ReadySelector = Callable[[tuple[NodeKey, ...]], NodeKey]


@dataclass(frozen=True)
class ClipCompletionResult:
    """Callback outcome, separate from completion of the clip's nodes."""

    status: Literal["succeeded", "failed"]
    error: str | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class PendingWork:
    task: NodeWork | ExportWork
    future: Future[bytes]
    staging: TemporaryDirectory[str]
    recording: WorkerRecording | None
    started: float


class PlanExecutor:
    def __init__(self, plan: ExecutionPlan, *, select_ready: ReadySelector | None = None,
                 model_event: ModelEventHook | None = None,
                 node_event: Callable[[NodeKey], AbstractContextManager[Any]] | None = None,
                 batching: BatchConfig | None = None,
                 code_commit: str | None = None) -> None:
        self.plan = plan
        self.select_ready = select_ready
        self.model_event = model_event
        self.node_event = node_event
        self.batching = BatchConfig() if batching is None else batching
        self.code_commit = code_commit
        self.working_memory = WorkingMemory(self.batching.max_working_bytes)
        self.clip_errors: dict[str, ClipCompletionResult] = {}
        self._completion_attempts: set[str] = set()
        self.completion_results: dict[str, ClipCompletionResult] = {}

    @property
    def completion_attempts(self) -> frozenset[str]:
        return frozenset(self._completion_attempts)

    def run(self, *, targets: Sequence[NodeKey] | None = None,
            on_clip_complete: Callable[[str], None] | None = None,
            continue_on_error: bool = False,
            on_clip_error: Callable[[str, Exception], None] | None = None,
            before_export: Callable[[str], None] | None = None) -> dict[NodeKey, ArtifactRef]:
        """Execute the plan and optionally export finished scenes before notification."""
        pool = CpuPool(self.batching.cpu_workers, self._worker_modules(self.plan.required))
        return self._run(pool, targets=targets, on_clip_complete=on_clip_complete,
                         continue_on_error=continue_on_error, on_clip_error=on_clip_error,
                         before_export=before_export)

    def _event(self, key: NodeKey) -> AbstractContextManager[None]:
        return nullcontext() if self.node_event is None else self.node_event(key)

    def _is_cpu_node(self, key: NodeKey) -> bool:
        node = self.plan.nodes[key]
        return node.source == "execute" and not isinstance(node.component, InferenceComponent)

    def _worker_modules(self, keys: Iterable[NodeKey]) -> list[str]:
        """Modules a worker needs before it can unpickle the CPU nodes among these keys."""
        nodes = [self.plan.nodes[key] for key in keys if self._is_cpu_node(key)]
        return sorted({owner.__module__ for node in nodes for owner in (
            type(node.component), type(node.assembler), node.io.input_type, node.io.output_type)})

    def _select_ready(self, ready: tuple[NodeKey, ...], runtime: InferenceRuntime,
                      priorities: dict[NodeKey, int]) -> NodeKey:
        if self.select_ready is not None:
            selected = self.select_ready(ready)
            if selected not in ready:
                raise ValueError(f"Selected component is not ready: {selected}")
            return selected
        if priorities:
            candidates = tuple(key for key in ready if self._is_cpu_node(key)) or ready
            longest = max(priorities[key] for key in candidates)
            ready = tuple(key for key in candidates if priorities[key] == longest)
        return runtime.select_ready(ready)

    def _priorities(self, required: frozenset[NodeKey]) -> dict[NodeKey, int]:
        # Approximate remaining work by the longest chain of selected data
        # dependencies weighted by the clip's frame count. Barriers still
        # affect readiness, independently of this priority.
        depth: dict[NodeKey, int] = {}
        for key in reversed(self.plan.order):
            if key in required and key not in self.plan.statuses:
                depth.setdefault(key, 1)
                for parent in self.plan.dependencies[key].values():
                    depth[parent] = max(depth.get(parent, 1), depth[key] + 1)
        return {key: value * self.plan.nodes[key].context.source.num_frames for key, value in depth.items()}

    def _run(self, pool: CpuPool | None, *, targets: Sequence[NodeKey] | None = None,
             on_clip_complete: Callable[[str], None] | None = None, continue_on_error: bool = False,
             on_clip_error: Callable[[str, Exception], None] | None = None,
             before_export: Callable[[str], None] | None = None) -> dict[NodeKey, ArtifactRef]:
        plan = self.plan
        required = plan.required if targets is None else plan.target_nodes(targets)
        pending: dict[str, PendingWork] = {}
        workers = self.batching.cpu_workers
        priorities = self._priorities(required) if pool is not None and workers > 1 else {}

        def notify(clip_id: str) -> None:
            self._completion_attempts.add(clip_id)
            if on_clip_complete is not None:
                try:
                    on_clip_complete(clip_id)
                except BaseException as error:
                    self.completion_results[clip_id] = ClipCompletionResult("failed", str(error), type(error).__name__)
                    raise
                else:
                    self.completion_results[clip_id] = ClipCompletionResult("succeeded")

        def clip_ready(clip_id: str) -> None:
            if (before_export is None and on_clip_complete is not None
                    and clip_id not in self._completion_attempts and plan.clip_complete(clip_id)):
                notify(clip_id)

        def failed(clip_id: str, error: Exception) -> None:
            self.clip_errors[clip_id] = ClipCompletionResult("failed", str(error), type(error).__name__)
            if continue_on_error:
                plan.block_clip(clip_id)
                runtime.discard(tuple(key for key in required if key[0] == clip_id))
            if on_clip_error is not None:
                on_clip_error(clip_id, error)
            if not continue_on_error or not runtime.healthy or not is_clip_failure(error):
                raise error

        def collect(clip_id: str) -> None:
            work = pending.pop(clip_id)
            key = work.task.key
            exporting = isinstance(work.task, ExportWork)
            try:
                if not exporting and key in plan.statuses:
                    return
                with self._event(key):
                    try:
                        self._accept_work(work, runtime, before_export=before_export)
                    finally:
                        plan.in_flight.discard(key)
                if exporting:
                    notify(clip_id)
                else:
                    clip_ready(clip_id)
            except Exception as error:
                if exporting:
                    self._completion_attempts.add(clip_id)
                    self.completion_results[clip_id] = ClipCompletionResult("failed", str(error), type(error).__name__)
                elif key not in plan.references:
                    plan.statuses[key] = "failed"
                failed(clip_id, error)
            finally:
                with finish_interrupt_cleanup():
                    plan.in_flight.discard(key)
                    work.staging.cleanup()

        completed = False
        try:
            if not required <= plan.required:
                raise ValueError("Targets are outside the execution plan")
            with self._runtime(required) as runtime:
                for clip_id in plan.clips:
                    clip_ready(clip_id)
                while True:
                    for clip_id, work in tuple(pending.items()):
                        if work.future.done():
                            collect(clip_id)

                    if before_export is not None:
                        assert pool is not None
                        for clip_id in plan.clips:
                            if len(pending) >= workers:
                                break
                            if clip_id in pending or clip_id in self._completion_attempts or not plan.clip_complete(clip_id):
                                continue
                            try:
                                with self._event(plan.scene_key(clip_id)):
                                    pending[clip_id] = self._submit_export(clip_id, pool)
                            except Exception as error:
                                self._completion_attempts.add(clip_id)
                                self.completion_results[clip_id] = ClipCompletionResult("failed", str(error), type(error).__name__)
                                failed(clip_id, error)

                    if not pending and not required - plan.statuses.keys():
                        break
                    if pending and workers == 1:
                        wait(tuple(work.future for work in pending.values()), return_when=FIRST_COMPLETED)
                        continue
                    with span("planning", operation="select_ready"):
                        ready = tuple(key for key in plan.ready(required) if key[0] not in pending
                                      and (pool is None or len(pending) < workers or not self._is_cpu_node(key)))
                        if ready:
                            key = self._select_ready(ready, runtime, priorities)
                            peers = self._batch_peers(key, ready, runtime)
                        else:
                            peers = {}
                    if not ready:
                        if not pending:
                            raise ValueError("Execution plan is blocked by a failed component")
                        wait(tuple(work.future for work in pending.values()), return_when=FIRST_COMPLETED)
                        continue
                    if peers:
                        with self._event(key):
                            self._execute_batch(peers, runtime, clip_ready, failed, continue_on_error=continue_on_error)
                        continue
                    try:
                        with self._event(key):
                            if pool is not None and self._is_cpu_node(key):
                                submitted = self._submit_node(key, pool, runtime)
                                if submitted is not None:
                                    pending[key[0]] = submitted
                                    continue
                            else:
                                self._execute(key, runtime, required=required, continue_on_error=continue_on_error)
                        clip_ready(key[0])
                    except Exception as error:
                        failed(key[0], error)
            completed = True
        finally:
            self._close_cpu_pool(pool, pending.values(), abort=not completed)
        if not continue_on_error and required - plan.references.keys():
            raise ValueError("Execution plan is blocked by a failed component")
        references: dict[NodeKey, ArtifactRef] = plan.references
        return references

    def _close_cpu_pool(self, pool: CpuPool | None, pending: Iterable[PendingWork], *, abort: bool) -> None:
        with finish_interrupt_cleanup():
            try:
                if pool is not None:
                    pool.close(abort=abort)
            finally:
                for work in pending:
                    self.plan.in_flight.discard(work.task.key)
                    work.staging.cleanup()

    def _submit_node(self, key: NodeKey, pool: CpuPool, runtime: InferenceRuntime) -> PendingWork | None:
        plan = self.plan
        node, store = plan.nodes[key], plan.clips[key[0]].store
        started = time.monotonic()
        plan.active_node = key
        try:
            decision = plan.decide(key)
            if decision.action != "execute":
                memory = SourceMemory(self.working_memory) if self.batching.enabled else None
                try:
                    with recording_context(clip_id=key[0], camera_id=node.context.camera_id, node=key[1]), span(
                        "node", source=node.source,
                    ) as event:
                        self._load_reused(key, decision, memory)
                        runtime.discard((key,))
                        self._publish(key, None, decision)
                        event["outcome"] = plan.statuses[key]
                finally:
                    if memory is not None:
                        memory.close()
                return None
            staging = store.stage_artifact(key[1])
            task = NodeWork(key, store.root, store.source_key, Path(staging.name), self.batching.max_working_bytes,
                node, decision, self._input_types(key), self._provenance(node))
            return self._submit_work(pool, task, staging, started)
        except BaseException:
            plan.statuses[key] = "failed"
            raise
        finally:
            plan.active_node = None
            if key not in plan.in_flight:
                plan.seconds[key] = time.monotonic() - started

    def _submit_work(self, pool: CpuPool, task: NodeWork | ExportWork, staging: TemporaryDirectory[str],
                     started: float) -> PendingWork:
        try:
            recording = worker_recording_context()
            future = pool.submit(task, recording)
        except BaseException:
            staging.cleanup()
            raise
        self.plan.in_flight.add(task.key)
        return PendingWork(task, future, staging, recording, started)

    def _accept_work(self, work: PendingWork, runtime: InferenceRuntime | None,
                     *, before_export: Callable[[str], None] | None = None) -> None:
        key = work.task.key
        store = self.plan.clips[key[0]].store
        try:
            result = worker_result(work.future, key)
            merge_worker_events(work.recording, work.task.staging / WORKER_EVENTS_FILE, result.event_count)
            if isinstance(result.value, TaskFailure):
                raise result.value.to_exception(key)
            if isinstance(work.task, ExportWork):
                assert isinstance(result.value, dict)
                if before_export is not None:
                    before_export(key[0])
                self.plan.exports[key[0]] = adopt_scene_export(
                    store, work.task.reference, work.task.staging, node=key[1], checksums=result.value)
            else:
                assert isinstance(result.value, ArtifactRef) and runtime is not None
                io, decision = work.task.node.io, work.task.decision
                runtime.discard((key,))
                reference = store.adopt_artifact(work.task.staging, key[1], result.value,
                    schema=io.output_schema, version=io.version, identity=decision.identity, dependencies=decision.dependencies)
                self._adopt_reference(key, reference, decision.action)
        finally:
            if isinstance(work.task, NodeWork):
                self.plan.seconds[key] = time.monotonic() - work.started

    def _batch_adapter(self, key: NodeKey) -> BatchAdapter | None:
        node = self.plan.nodes[key]
        if node.source == "execute" and isinstance(node.component, InferenceComponent):
            adapter: BatchAdapter | None = node.component.batch_adapter()
            return adapter
        return None

    def _batch_peers(self, key: NodeKey, ready: tuple[NodeKey, ...], runtime: InferenceRuntime
                     ) -> dict[NodeKey, BatchAdapter]:
        if not self.batching.enabled or (adapter := self._batch_adapter(key)) is None:
            return {}
        affinity = runtime.batch_affinity(key, adapter.batch_alias)
        counts: Counter[str] = Counter({key[0]: 1})
        peers = [(0, key, adapter)]
        for candidate in ready:
            if candidate == key or counts[candidate[0]] >= self.batching.max_sources:
                continue
            if (other := self._batch_adapter(candidate)) is None:
                continue
            if (type(other) is type(adapter)
                    and (other.batch_model, other.batch_alias) == (adapter.batch_model, adapter.batch_alias)
                    and runtime.batch_affinity(candidate, other.batch_alias) == affinity):
                peers.append((counts[candidate[0]], candidate, other))
                counts[candidate[0]] += 1
        peers.sort(key=lambda peer: peer[0])
        return {candidate: other for _, candidate, other in peers[:self.batching.max_sources]}

    def _execute_batch(self, peers: dict[NodeKey, BatchAdapter], runtime: InferenceRuntime,
                       notify: Callable[[str], None], failed: Callable[[str, Exception], None],
                       *, continue_on_error: bool) -> None:
        plan = self.plan
        starts: dict[NodeKey, float] = {}
        decisions: dict[NodeKey, NodeDecision] = {}
        jobs: list[BatchJob] = []

        def fail(key: NodeKey, error: Exception) -> None:
            if key not in plan.references:
                plan.statuses[key] = "failed"
            plan.seconds[key] = time.monotonic() - starts[key]
            failed(key[0], error)
            if not continue_on_error or not runtime.healthy or not is_clip_failure(error):
                raise error

        def complete(key: NodeKey, output: Any) -> None:
            with span("node", operation="batch_complete", source=plan.nodes[key].source) as event:
                plan.nodes[key].validate_output(output)
                runtime.discard((key,))
                self._publish(key, output, decisions[key])
                event["outcome"] = plan.statuses[key]
            plan.seconds[key] = time.monotonic() - starts[key]
            notify(key[0])

        try:
            with runtime.batch(tuple(peers)) as borrowers:
                for key, adapter in peers.items():
                    if key in plan.statuses:
                        continue
                    starts[key] = time.monotonic()
                    plan.active_node = key
                    node = plan.nodes[key]
                    memory = SourceMemory(self.working_memory)
                    try:
                        with recording_context(clip_id=key[0], camera_id=node.context.camera_id, node=key[1]), span(
                            "node", operation="batch_open", source=node.source,
                        ) as event:
                            decisions[key] = decision = plan.decide(key)
                            if decision.action != "execute":
                                self._load_reused(key, decision, memory)
                                memory.close()
                                runtime.discard((key,))
                                self._publish(key, None, decision)
                                event["outcome"] = plan.statuses[key]
                                plan.seconds[key] = time.monotonic() - starts[key]
                                notify(key[0])
                                continue
                            source = adapter.open_batch(key[0], self._assemble(key, decision, memory), borrowers[key], memory)
                            jobs.append(BatchJob(key, node.context.camera_id, adapter, borrowers[key], source, memory))
                            del source
                    except Exception as error:
                        memory.close()
                        for job in jobs:
                            if job.key[0] == key[0]:
                                job.close()
                        fail(key, error)
                for job in jobs:
                    if job.key in plan.statuses:
                        job.close()
                drain_batch_jobs([job for job in jobs if job.source is not None], self.batching,
                                 self.working_memory, complete=complete, fail=fail)
        finally:
            for job in jobs:
                job.close()
            plan.active_node = None

    @measured("planning")
    def _runtime(self, required: frozenset[NodeKey]) -> InferenceRuntime:
        declarations = {}
        for key in self.plan.order:
            if key not in required or key in self.plan.statuses:
                continue
            node = self.plan.nodes[key]
            declarations[key] = (node.component.model_specs()
                                 if node.source == "execute" and isinstance(node.component, InferenceComponent) else {})
        return InferenceRuntime(declarations,
            expected_assets={key: asset_hashes(self.plan.nodes[key].settings) for key in declarations},
            model_event=self.model_event)

    def execute(self, key: NodeKey) -> ArtifactRef:
        """Run or load one ready node; completed nodes are never reconsidered."""
        if key not in self.plan.required:
            raise ValueError("Targets are outside the execution plan")
        if key in self.plan.references:
            return self.plan.references[key]
        required = frozenset({key})
        if key not in self.plan.ready(required):
            raise ValueError(f"Component is not ready: {key}")
        with self._runtime(required) as runtime:
            if not self._is_cpu_node(key):
                return self._execute(key, runtime, required=required)
            pool = CpuPool(1, self._worker_modules(required))
            work = None
            completed = False
            try:
                work = self._submit_node(key, pool, runtime)
                if work is not None:
                    self._accept_work(work, runtime)
                completed = True
            except BaseException:
                self.plan.statuses[key] = "failed"
                raise
            finally:
                self._close_cpu_pool(pool, () if work is None else (work,), abort=not completed)
        return self.plan.references[key]

    def _execute(self, key: NodeKey, runtime: InferenceRuntime, *, required: frozenset[NodeKey] | None = None,
                 continue_on_error: bool = False) -> ArtifactRef:
        if key in self.plan.references:
            return self._execute_recorded(key, runtime, required=required, continue_on_error=continue_on_error)
        node = self.plan.nodes[key]
        with recording_context(clip_id=key[0], camera_id=node.context.camera_id, node=key[1]), span("node", source=node.source) as event:
            try:
                return self._execute_recorded(key, runtime, required=required, continue_on_error=continue_on_error)
            finally:
                event["outcome"] = self.plan.statuses.get(key, "failed")

    def _execute_recorded(self, key: NodeKey, runtime: InferenceRuntime, *, required: frozenset[NodeKey] | None,
                          continue_on_error: bool) -> ArtifactRef:
        plan = self.plan
        if key in plan.references:
            adopted: ArtifactRef = plan.references[key]
            return adopted
        if key not in plan.ready(required):
            raise ValueError(f"Component is not ready: {key}")
        plan.active_node = key
        started = time.monotonic()
        memory = SourceMemory(self.working_memory) if self.batching.enabled else None
        try:
            with runtime.node(key, continue_on_error=continue_on_error) as models:
                output, decision = self._execute_node(key, models, memory)
            reference = self._publish(key, output, decision)
            plan.active_node = None
            return reference
        except BaseException:
            plan.statuses[key] = "failed"
            raise
        finally:
            if memory is not None:
                memory.close()
            plan.seconds[key] = time.monotonic() - started

    def _publish(self, key: NodeKey, output: Any, decision: NodeDecision) -> ArtifactRef:
        plan = self.plan
        node, store = plan.nodes[key], plan.clips[key[0]].store
        reference: ArtifactRef | None = decision.reference
        if decision.action == "execute":
            reference = store.publish(key[1], output, ArtifactCodec(node.io.output_type),
                schema=node.io.output_schema, version=node.io.version, identity=decision.identity,
                dependencies=decision.dependencies, provenance=self._provenance(node))
        if reference is None:
            raise RuntimeError("Completed component has no artifact reference")
        self._adopt_reference(key, reference, decision.action)
        return reference

    def _provenance(self, node: ComponentNode) -> dict[str, Any]:
        provenance = {"origin": "component", "implementation": node.implementation}
        if self.code_commit is not None:
            provenance["code_commit"] = self.code_commit
        return provenance

    def _adopt_reference(self, key: NodeKey, reference: ArtifactRef, action: str) -> None:
        self.plan.references[key] = reference
        self.plan.statuses[key] = {"execute": "executed", "load": "loaded", "cached": "cached"}[action]

    def _load_reused(self, key: NodeKey, decision: NodeDecision, memory: SourceMemory | None) -> None:
        node, store = self.plan.nodes[key], self.plan.clips[key[0]].store
        if decision.reference is None:
            raise RuntimeError("Reused component has no artifact reference")
        node.validate_output(load_artifact(store, decision.reference, node.io.output_type, memory))

    def _input_types(self, key: NodeKey) -> dict[str, type[Any]]:
        return {port: self.plan.nodes[parent].io.output_type for port, parent in self.plan.dependencies[key].items()}

    def _assemble(self, key: NodeKey, decision: NodeDecision, memory: SourceMemory | None) -> Any:
        return assemble_inputs(self.plan.nodes[key], self.plan.clips[key[0]].store, decision, self._input_types(key), memory)

    def _execute_node(self, key: NodeKey, models: ModelBorrower, memory: SourceMemory | None) -> tuple[Any, NodeDecision]:
        plan = self.plan
        node = plan.nodes[key]
        decision = plan.decide(key)
        if decision.action != "execute":
            self._load_reused(key, decision, memory)
            return None, decision
        inputs = self._assemble(key, decision, memory)
        estimate = getattr(node.component, "estimate_working_bytes", None)
        if memory is not None and callable(estimate):
            memory.reserve(estimate(inputs))
        with span("postprocess", operation=key[1].partition("/")[0]):
            output = (node.component.process_with_models(inputs, models)
                      if isinstance(node.component, InferenceComponent) else node.component.process(inputs))
        node.validate_output(output)
        return output, decision

    def output(self, key: NodeKey) -> Any:
        return self.plan.clips[key[0]].store.load(self.plan.references[key], ArtifactCodec(self.plan.nodes[key].io.output_type))

    def _scene_reference(self, clip_id: str) -> tuple[NodeKey, ArtifactRef]:
        plan = self.plan
        key = plan.scene_key(clip_id)
        if not plan.clip_complete(clip_id) or key not in plan.references:
            raise ValueError(f"Cannot finalize an incomplete clip: {clip_id}")
        reference = plan.references[key]
        io = plan.nodes[key].io
        if not issubclass(io.output_type, SceneResult):
            raise TypeError(f"{key[1]} must produce a SceneResult")
        declared = (io.output_schema, io.version)
        stored = (reference.schema, reference.version)
        if type(io.version) is not int or stored != declared:
            raise ValueError(f"Scene artifact contract disagrees with the declared output for {key}: {stored!r} != {declared!r}")
        return key, reference

    def _submit_export(self, clip_id: str, pool: CpuPool) -> PendingWork:
        key, reference = self._scene_reference(clip_id)
        store, node = self.plan.clips[clip_id].store, self.plan.nodes[key]
        staging = stage_scene_export(store)
        task = ExportWork(key, store.root, store.source_key, Path(staging.name),
                          self.batching.max_working_bytes, reference, node.io.output_type)
        return self._submit_work(pool, task, staging, time.monotonic())

    def _load_scene(self, clip_id: str, memory: SourceMemory | None) -> tuple[NodeKey, ArtifactRef, SceneResult]:
        key, reference = self._scene_reference(clip_id)
        store, node = self.plan.clips[clip_id].store, self.plan.nodes[key]
        scene = load_artifact(store, reference, node.io.output_type, memory)
        if not isinstance(scene, SceneResult):
            raise TypeError(f"{key[1]} must produce a SceneResult")
        validate_scene_reference(scene, reference)
        if memory is not None:
            memory.reserve(artifact_memory_bytes(scene))
        return key, reference, scene

    def finalize_clip(self, clip_id: str, *, memory: SourceMemory | None = None) -> tuple[SceneResult, Path]:
        """Export in a CPU process, or load the result of an already adopted export."""
        if clip_id not in self.plan.exports:
            pool = CpuPool(1)
            pending = None
            completed = False
            try:
                pending = self._submit_export(clip_id, pool)
                self._accept_work(pending, None)
                completed = True
            finally:
                self._close_cpu_pool(pool, () if pending is None else (pending,), abort=not completed)
        _, _, scene = self._load_scene(clip_id, memory)
        return scene, self.plan.exports[clip_id]

    def _finalize_inline(self, clip_id: str, *, memory: SourceMemory | None = None) -> tuple[SceneResult, Path]:
        key, reference, scene = self._load_scene(clip_id, memory)
        if clip_id not in self.plan.exports:
            self.plan.exports[clip_id] = export_scene(self.plan.clips[clip_id].store, scene, reference, node=key[1])
        return scene, self.plan.exports[clip_id]


class ComponentRunner:
    """Existing single-clip API, backed by the same plan as multi-clip callers."""

    def __init__(self, nodes: Sequence[ComponentNode], store: ClipStore, *, overwrite: bool = False,
                 scene_node: str | None = None,
                 select_ready: ReadySelector | None = None, model_event: ModelEventHook | None = None) -> None:
        self.nodes = {node.name: node for node in nodes}
        self.store, self.overwrite = store, overwrite
        self.clip_id = nodes[0].context.source.clip_id if nodes else "standalone"
        self.plan = ExecutionPlan([ClipExecution(self.clip_id, tuple(nodes), store, overwrite=overwrite, scene_node=scene_node)])
        self.executor = PlanExecutor(self.plan, select_ready=select_ready, model_event=model_event)
        self.order = tuple(name for _, name in self.plan.order)
        self._statuses: dict[str, str] = {}
        self._seconds: dict[str, float] = {}
        self._references: dict[str, ArtifactRef] = {}

    def _sync(self) -> None:
        # Retain the existing mapping objects for callers holding run()'s result.
        self._statuses.update({name: status for (_, name), status in self.plan.statuses.items()})
        self._seconds.update({name: seconds for (_, name), seconds in self.plan.seconds.items()})
        self._references.update({name: reference for (_, name), reference in self.plan.references.items()})

    @property
    def statuses(self) -> dict[str, str]:
        self._sync()
        return self._statuses

    @property
    def seconds(self) -> dict[str, float]:
        self._sync()
        return self._seconds

    @property
    def references(self) -> dict[str, ArtifactRef]:
        self._sync()
        return self._references

    @property
    def active_node(self) -> str | None:
        return None if self.plan.active_node is None else self.plan.active_node[1]

    def run(self, targets: Sequence[str] | None = None) -> dict[str, ArtifactRef]:
        try:
            self.executor._run(None, targets=None if targets is None else [(self.clip_id, name) for name in targets])
        finally:
            self._sync()
        return self.references

    def output(self, node: str) -> Any:
        return self.executor.output((self.clip_id, node))

    def finalize_clip(self) -> tuple[SceneResult, Path]:
        return self.executor._finalize_inline(self.clip_id)
