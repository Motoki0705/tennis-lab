"""Prepare CPU artifacts in spawned processes with the index owned by the caller."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Generic, TypeVar, cast

from src.tennis_scene.archive import save_scene_result
from src.tennis_scene.pipeline.runtime.batching import SourceMemory, WorkingMemory
from src.tennis_scene.pipeline.runtime.cpu_processes import (
    CPU_WORKER_THREADS,
    STARTUP_SIGNALS,
    cpu_spawn_environment,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ComponentNode,
    NodeDecision,
    NodeKey,
)
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipArtifactReader,
    artifact_memory_bytes,
    prepare_artifact,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import validate_scene_reference
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import FileIntegrityError, dual_sha256
from src.utils.inference_recording import (
    WORKER_EVENTS_FILE,
    WorkerRecording,
    collect_worker_events,
    recording_context,
    span,
    temporary_directory,
)
from src.utils.video.reader import VideoReadError

# Bound both directions of the multiprocessing pipe. Arrays live in the store.
_MAX_MESSAGE_BYTES = 8 * 1024**2
_CANCEL_GRACE_SECONDS = 2
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class CpuWorkerError(RuntimeError):
    """A task could not be executed safely by the CPU process pool."""


class CpuWorkerComponent(ABC, Generic[InputT, OutputT]):
    """A component that accepts the CPU worker's resources for nested work."""

    @abstractmethod
    def process(self, inputs: InputT, *, workers: int = 1, memory: SourceMemory | None = None,
                staging: Path | None = None) -> OutputT: ...


class _CpuWorkerCancelled(BaseException):
    """Unwind an active node before the worker exits on SIGTERM."""


def _cancel_worker(signum: int, _frame: Any) -> None:
    signal.signal(signum, signal.SIG_IGN)
    raise _CpuWorkerCancelled


def load_artifact(reader: ClipArtifactReader, reference: ArtifactRef, output_type: type[Any],
                  memory: SourceMemory | None) -> Any:
    return reader.load(reference, ArtifactCodec(output_type), reserve=None if memory is None else memory.reserve)


def assemble_inputs(node: ComponentNode, reader: ClipArtifactReader, decision: NodeDecision,
                    input_types: Mapping[str, type[Any]], memory: SourceMemory | None) -> Any:
    artifacts = {port: load_artifact(reader, ref, input_types[port], memory) for port, ref in decision.dependencies.items()}
    with span("preprocess", operation="input_assembly"):
        inputs = node.assembler.assemble(node.context, artifacts)
    if not isinstance(inputs, node.io.input_type):
        raise TypeError(f"Assembler returned wrong input type for {node.name}")
    return inputs


@dataclass(frozen=True)
class NodeWork:
    key: NodeKey
    root: Path
    source_key: str
    staging: Path
    max_working_bytes: int
    node: ComponentNode
    decision: NodeDecision
    input_types: Mapping[str, type[Any]]
    provenance: Mapping[str, Any]
    triangulation_workers: int = 1

    def execute(self, memory: SourceMemory) -> ArtifactRef:
        reader = ClipArtifactReader(self.root, self.source_key)
        # Callable guards belong to the parent's cache/load decision. The
        # assembler and component receive only the selected dependency files.
        inputs = assemble_inputs(self.node, reader, self.decision, self.input_types, memory)
        estimate = getattr(self.node.component, "estimate_working_bytes", None)
        if callable(estimate):
            memory.reserve(estimate(inputs))
        with span("postprocess", operation=self.key[1].partition("/")[0]):
            if isinstance(self.node.component, CpuWorkerComponent):
                output = self.node.component.process(inputs, workers=self.triangulation_workers,
                                                     memory=memory, staging=self.staging)
            else:
                output = self.node.component.process(inputs)
        memory.reserve(artifact_memory_bytes(output))
        self.node.validate_output(output)
        return prepare_artifact(self.staging, self.key[1], output, ArtifactCodec(self.node.io.output_type),
            schema=self.node.io.output_schema, version=self.node.io.version, source_key=self.source_key,
            identity=self.decision.identity, dependencies=self.decision.dependencies, provenance=self.provenance)


@dataclass(frozen=True)
class ExportWork:
    key: NodeKey
    root: Path
    source_key: str
    staging: Path
    max_working_bytes: int
    reference: ArtifactRef
    output_type: type[Any]

    def execute(self, memory: SourceMemory) -> dict[str, str]:
        reader = ClipArtifactReader(self.root, self.source_key)
        scene = load_artifact(reader, self.reference, self.output_type, memory)
        if not isinstance(scene, SceneResult):
            raise TypeError(f"{self.key[1]} must produce a SceneResult")
        validate_scene_reference(scene, self.reference)
        memory.reserve(artifact_memory_bytes(scene))
        with span("save", operation="export_scene"), temporary_directory(self.staging):
            save_scene_result(scene, self.staging / "scene.npz")
            return {name: dual_sha256(self.staging / name) for name in ("scene.npz", "scene.metadata.json")}


@dataclass(frozen=True)
class TaskFailure:
    kind: str
    message: str
    traceback: str
    args: tuple[Any, ...] = ()
    reason: str | None = None
    diagnostics: dict[str, Any] | None = None

    @classmethod
    def from_error(cls, error: BaseException) -> TaskFailure:
        message, trace = str(error), traceback.format_exc()
        if isinstance(error, ReconstructionUnavailable):
            return cls("ReconstructionUnavailable", message, trace, reason=error.reason, diagnostics=error.diagnostics)
        if isinstance(error, FileIntegrityError):
            return cls("FileIntegrityError", message, trace, diagnostics=error.details)
        if isinstance(error, FileNotFoundError):
            return cls("FileNotFoundError", message, trace, args=(error.errno, error.strerror, error.filename)
                       if error.errno is not None else (message,))
        if isinstance(error, VideoReadError):
            return cls("VideoReadError", message, trace)
        if isinstance(error, ValueError):
            return cls("ValueError", message, trace)
        return cls("unexpected", f"{type(error).__name__}: {message}", trace)

    def to_exception(self, key: NodeKey) -> Exception:
        error: Exception
        if self.kind == "ReconstructionUnavailable":
            assert self.reason is not None
            error = ReconstructionUnavailable(self.reason, self.message, diagnostics=self.diagnostics)
        elif self.kind == "FileIntegrityError":
            assert self.diagnostics is not None
            error = FileIntegrityError("Worker artifact integrity", details=self.diagnostics)
            error.args = (self.message,)
        elif self.kind == "FileNotFoundError":
            error = FileNotFoundError(*self.args)
        elif self.kind == "VideoReadError":
            error = VideoReadError(self.message)
        elif self.kind == "ValueError":
            error = ValueError(self.message)
        else:
            error = CpuWorkerError(f"CPU worker failed at {key[0]}/{key[1]}: {self.message}")
        error.add_note(self.traceback)
        return error


@dataclass(frozen=True)
class TaskResult:
    value: ArtifactRef | dict[str, str] | TaskFailure
    event_count: int


def _pack(value: Any) -> bytes:
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > _MAX_MESSAGE_BYTES:
        raise CpuWorkerError(f"CPU worker message exceeds {_MAX_MESSAGE_BYTES:,} bytes")
    return data


def _require_no_cuda() -> None:
    import torch

    if torch.cuda.is_initialized() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise CpuWorkerError("CUDA was initialized or exposed in a CPU worker")


def _initialize_worker(threads: int) -> None:
    signal.signal(signal.SIGTERM, _cancel_worker)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STARTUP_SIGNALS)
    import cv2
    import torch

    _require_no_cuda()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)


def _run_work(payload: bytes) -> bytes:
    task, recording = pickle.loads(payload)
    memory = SourceMemory(WorkingMemory(task.max_working_bytes))
    camera = task.node.context.camera_id if isinstance(task, NodeWork) else None
    operation = "cpu_node" if isinstance(task, NodeWork) else "cpu_export"
    value: ArtifactRef | dict[str, str] | TaskFailure
    with collect_worker_events(recording, task.staging / WORKER_EVENTS_FILE) as recorder, recording_context(
        clip_id=task.key[0], camera_id=camera, node=task.key[1], worker_pid=os.getpid()
    ):
        try:
            with span("node", operation=operation) as record:
                _require_no_cuda()
                try:
                    value = task.execute(memory)
                finally:
                    _require_no_cuda()
                record["outcome"] = "prepared"
        except _CpuWorkerCancelled:
            # Node cleanup has completed, including any children it owned.
            os._exit(128 + signal.SIGTERM)
        except BaseException as error:
            value = TaskFailure.from_error(error)
        finally:
            memory.close()
    return _pack(TaskResult(value, 0 if recorder is None else recorder.event_count))


class CpuPool:
    """A bounded submission queue is owned by PlanExecutor; workers have no CUDA devices."""

    def __init__(self, workers: int) -> None:
        self._pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_initialize_worker, initargs=(CPU_WORKER_THREADS,))

    def submit(self, task: NodeWork | ExportWork, recording: WorkerRecording | None) -> Future[bytes]:
        if isinstance(task, NodeWork):
            task = replace(task, node=replace(task.node, require_component=None))
        try:
            payload = _pack((task, recording))
            with cpu_spawn_environment(CPU_WORKER_THREADS):
                return self._pool.submit(_run_work, payload)
        except Exception as error:
            raise CpuWorkerError(f"Could not dispatch CPU work at {task.key[0]}/{task.key[1]}: {error}") from error

    def close(self, *, abort: bool = False) -> None:
        if abort:
            # Give a coordinator time to reap its own children, then stop any
            # worker still running native code before joining the manager.
            workers = tuple((self._pool._processes or {}).values())
            for worker in workers:
                worker.terminate()
            pending = {worker.sentinel for worker in workers}
            deadline = time.monotonic() + _CANCEL_GRACE_SECONDS
            while pending and (timeout := deadline - time.monotonic()) > 0:
                pending.difference_update(wait(pending, timeout=timeout))
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
        self._pool.shutdown(wait=True, cancel_futures=True)


def worker_result(future: Future[bytes], key: NodeKey) -> TaskResult:
    try:
        return cast(TaskResult, pickle.loads(future.result()))
    except Exception as error:
        raise CpuWorkerError(f"CPU process failed at {key[0]}/{key[1]}: {error}") from error
