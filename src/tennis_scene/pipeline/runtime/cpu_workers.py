"""Prepare CPU artifacts in worker processes with the index owned by the caller."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import sys
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import forkserver
from pathlib import Path
from threading import Lock, current_thread, main_thread
from typing import Any, TypeVar, cast

from src.tennis_scene.archive import save_scene_result
from src.tennis_scene.pipeline.runtime.batching import SourceMemory, WorkingMemory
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
from src.utils.processes import exit_with_parent
from src.utils.video.reader import VideoReadError

ResultT = TypeVar("ResultT")
KeptT = TypeVar("KeptT")

# Bound both directions of the multiprocessing pipe. Arrays live in the store.
_MAX_MESSAGE_BYTES = 8 * 1024**2
_ENVIRONMENT_LOCK = Lock()


class CpuWorkerError(RuntimeError):
    """A task could not be executed safely by the CPU process pool."""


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

    def execute(self, memory: SourceMemory) -> ArtifactRef:
        reader = ClipArtifactReader(self.root, self.source_key)
        # Callable guards belong to the parent's cache/load decision. The
        # assembler and component receive only the selected dependency files.
        inputs = assemble_inputs(self.node, reader, self.decision, self.input_types, memory)
        estimate = getattr(self.node.component, "estimate_working_bytes", None)
        if callable(estimate):
            memory.reserve(estimate(inputs))
        with span("postprocess", operation=self.key[1].partition("/")[0]):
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


def _initialize_worker(threads: int, environment: dict[str, str]) -> None:
    import cv2
    import torch

    exit_with_parent()
    _require_no_cuda()
    # The server keeps the environment it was started with.
    os.environ.clear()
    os.environ.update(environment)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)


@contextmanager
def finish_interrupt_cleanup() -> Iterator[None]:
    """Suppress repeated SIGINT during cleanup in the main thread."""
    if current_thread() is not main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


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
        except BaseException as error:
            value = TaskFailure.from_error(error)
        finally:
            memory.close()
    return _pack(TaskResult(value, 0 if recorder is None else recorder.event_count))


@contextmanager
def _environment(values: Mapping[str, str]) -> Iterator[None]:
    """Apply limits that native libraries read when a new process loads them."""
    with _ENVIRONMENT_LOCK:
        original = {name: os.environ.get(name) for name in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _call_without_cuda(function: Callable[[], ResultT]) -> ResultT | TaskFailure:
    try:
        _require_no_cuda()
        try:
            return function()
        finally:
            _require_no_cuda()
    except Exception as error:
        # Not every exception survives the way back, and one that does not would break the pool.
        return TaskFailure.from_error(error)


@contextmanager
def _process_errors(key: NodeKey) -> Iterator[None]:
    try:
        yield
    except Exception as error:
        raise CpuWorkerError(f"CPU process failed at {key[0]}/{key[1]}: {error}") from error


class CpuPool:
    """The caller bounds what it submits; workers have no CUDA devices.

    Workers fork from one server, which imports the pipeline code once and serves
    every pool of this process until it exits. Starting each worker from scratch
    would repeat seconds of imports and keep a separate copy of the libraries.
    """

    def __init__(self, workers: int, *, threads: int = 2) -> None:
        self._env = {name: str(threads) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        self._env["CUDA_VISIBLE_DEVICES"] = ""
        context = multiprocessing.get_context("forkserver")
        # The first pool fixes this list for all later ones. Whatever this process has
        # loaded of its own code covers their nodes too.
        package = __name__.partition(".")[0]
        context.set_forkserver_preload(["cv2", "torch", *(name for name in sys.modules if name.partition(".")[0] == package)])
        self._pool = ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_initialize_worker,
                                         initargs=(threads, {**os.environ, **self._env}))

    def __enter__(self) -> CpuPool:
        self.start_server()
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        with finish_interrupt_cleanup():
            self.close(abort=kind is not None)

    def start_server(self) -> None:
        """Let the server import now, while the caller prepares its own models."""
        with _environment(self._env):
            forkserver.ensure_running()

    def submit(self, task: NodeWork | ExportWork, recording: WorkerRecording | None) -> Future[bytes]:
        if isinstance(task, NodeWork):
            task = replace(task, node=replace(task.node, require_component=None))
        try:
            return self._submit(_run_work, _pack((task, recording)))
        except Exception as error:
            raise CpuWorkerError(f"Could not dispatch CPU work at {task.key[0]}/{task.key[1]}: {error}") from error

    def call(self, key: NodeKey, function: Callable[..., ResultT], *arguments: Any) -> ResultT:
        """Run one function in a worker and wait for it. Threads can wait side by side."""
        ((_, result),) = self.stream(key, [(None, partial(function, *arguments))], ahead=1)
        return result

    def stream(self, key: NodeKey, work: Iterable[tuple[KeptT, Callable[[], ResultT]]], *, ahead: int
               ) -> Iterator[tuple[KeptT, ResultT]]:
        """Run each function of ``work`` in a worker and return the results in its order.

        The first part of an item stays here and comes back beside the result. This
        thread reads the items, at most ``ahead`` of them before the next result.
        """
        if ahead < 1:
            raise ValueError("A stream needs at least one item ahead of its results")
        running: deque[tuple[KeptT, Future[ResultT | TaskFailure]]] = deque()

        def oldest() -> tuple[KeptT, ResultT]:
            kept, future = running.popleft()
            with _process_errors(key):
                result = future.result()
            if isinstance(result, TaskFailure):
                raise result.to_exception(key)
            return kept, result

        for kept, function in work:
            with _process_errors(key):
                running.append((kept, self._submit(_call_without_cuda, function)))
            if len(running) == ahead:
                yield oldest()
        while running:
            yield oldest()

    def _submit(self, function: Callable[..., ResultT], *arguments: Any) -> Future[ResultT]:
        # Submitting may start a worker, and a new server if the last one died.
        with _environment(self._env):
            return self._pool.submit(function, *arguments)

    def close(self, *, abort: bool = False) -> None:
        if abort:
            # Python 3.11's shutdown cancels queued work and waits for running work.
            # Kill the processes owned by this executor before joining its manager.
            processes = self._pool._processes or {}
            for worker in tuple(processes.values()):
                if worker.is_alive():
                    worker.kill()
        self._pool.shutdown(wait=True, cancel_futures=True)


def worker_result(future: Future[bytes], key: NodeKey) -> TaskResult:
    with _process_errors(key):
        return cast(TaskResult, pickle.loads(future.result()))
