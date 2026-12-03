"""Bounded inference work across the ready sources of one component stage."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Generator, Hashable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from src.tennis_scene.pipeline.runtime.cpu_processes import CPU_WORKER_THREADS
from src.utils.inference_recording import recording_context, span
from src.utils.video.prefetch import LookaheadIterator

if TYPE_CHECKING:
    from src.tennis_scene.pipeline.runtime.inference_runtime import (
        ModelBorrower,
        NodeKey,
    )

MAX_TRIANGULATION_WORKERS = 8
# Leave space for the interpreter and numerical libraries in each spawned shard.
TRIANGULATION_WORKER_RESERVE_BYTES = 1024**3
_TRIANGULATION_OWNER_RESERVE_BYTES = 256 * 1024**2


@dataclass(frozen=True, slots=True)
class BatchSizes:
    court: int = 2
    dino: int = 2
    vitpose: int = 4
    clip: int = 16
    hmr2: int = 4
    ball: int = 1

    def __post_init__(self) -> None:
        for name in self.__slots__:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"batching.sizes.{name} must be a positive integer")

    def for_model(self, name: str) -> int:
        if name not in self.__slots__:
            raise ValueError(f"Undeclared batch size for {name}")
        return int(getattr(self, name))


@dataclass(frozen=True, slots=True)
class BatchConfig:
    enabled: bool = False
    sizes: BatchSizes = field(default_factory=BatchSizes)
    max_sources: int = 4
    max_pending_items: int = 32
    max_working_bytes: int = 3 * 1024**3
    store_cache_bytes: int = 0
    clips_per_pass: int | None = None
    cpu_workers: int = 4
    triangulation_workers: int = MAX_TRIANGULATION_WORKERS

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("batching.enabled must be a boolean")
        for name in ("max_sources", "max_pending_items", "max_working_bytes", "store_cache_bytes", "clips_per_pass", "cpu_workers"):
            value = getattr(self, name)
            if name == "clips_per_pass" and value is None:
                continue
            if type(value) is not int or value < (0 if name == "store_cache_bytes" else 1):
                raise ValueError(f"Invalid batching.{name}: {value}")
        if self.max_pending_items < max(self.sizes.for_model(name) for name in self.sizes.__slots__):
            raise ValueError("batching.max_pending_items must cover every configured batch size")
        if type(self.triangulation_workers) is not int or not 1 <= self.triangulation_workers <= MAX_TRIANGULATION_WORKERS:
            raise ValueError(f"batching.triangulation_workers must be an integer in [1, {MAX_TRIANGULATION_WORKERS}]")

    def triangulation_parallelism(self) -> int:
        """Bound each CPU slot's nested processes under simultaneous triangulations."""
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        cpu_limit = (cores - CPU_WORKER_THREADS) // self.cpu_workers
        memory_limit = (self.max_working_bytes - _TRIANGULATION_OWNER_RESERVE_BYTES) // TRIANGULATION_WORKER_RESERVE_BYTES
        return max(1, min(self.triangulation_workers, cpu_limit, memory_limit))


class BatchMemoryLimit(RuntimeError):
    """An explicit work-set reservation could not be satisfied."""


@dataclass
class WorkingMemory:
    limit: int
    used: int = field(init=False, default=0)
    peak: int = field(init=False, default=0)

    def reserve(self, size: int) -> None:
        if size < 0:
            raise ValueError("A memory reservation cannot be negative")
        if self.used + size > self.limit:
            raise BatchMemoryLimit(
                f"Inference working set needs {self.used + size:,} bytes, exceeding batching.max_working_bytes={self.limit:,}"
            )
        self.used += size
        self.peak = max(self.peak, self.used)

    def release(self, size: int) -> None:
        self.used -= size
        if self.used < 0:
            raise RuntimeError("Unbalanced inference memory reservation")


@dataclass
class SourceMemory:
    budget: WorkingMemory
    size: int = field(init=False, default=0)

    def reserve(self, size: int) -> None:
        self.budget.reserve(size)
        self.size += size

    def close(self) -> None:
        self.budget.release(self.size)
        self.size = 0

    @contextmanager
    def workspace(self, size: int) -> Iterator[None]:
        self.budget.reserve(size)
        try:
            yield
        finally:
            self.budget.release(size)


@dataclass(frozen=True, slots=True)
class BatchAddress:
    clip_id: str
    camera_id: str
    source_frame: int
    detection_row: int | None = None
    person_id: int | None = None
    segment: int | None = None
    window_end: int | None = None  # Exclusive bound on real frames before tail handling.


@dataclass(frozen=True, slots=True)
class BatchUnit:
    address: BatchAddress
    compatibility: Hashable
    payload: Any
    working_bytes: int


@dataclass(frozen=True)
class DeferredBatch:
    """An enqueued forward whose output can be collected after the next submit."""

    collect: Callable[[], Sequence[Any]]
    wait: Callable[[], None]
    close: Callable[[], None]


@dataclass(frozen=True)
class BatchSource:
    units: Generator[BatchUnit, None, None]
    write: Callable[[BatchUnit, Any], None]
    finish: Callable[[], Any]
    prefetch: bool = False
    submit: Callable[[Sequence[BatchUnit]], DeferredBatch] | None = None


class BatchAdapter(Protocol):
    """A component owns its inputs, forward pass and per-source writeback."""

    @property
    def batch_model(self) -> str: ...

    @property
    def batch_alias(self) -> str: ...

    def open_batch(self, clip_id: str, inputs: Any, models: ModelBorrower, memory: SourceMemory) -> BatchSource: ...

    def infer_batch(self, units: Sequence[BatchUnit], models: ModelBorrower) -> Sequence[Any]: ...


@dataclass
class BatchJob:
    key: NodeKey
    camera_id: str | None
    adapter: BatchAdapter
    models: ModelBorrower
    source: BatchSource | None
    memory: SourceMemory
    pending: int = 0
    exhausted: bool = False

    def close(self) -> None:
        source, self.source = self.source, None
        if source is not None:
            try:
                source.units.close()
            finally:
                self.memory.close()


_BatchEntries = list[tuple[BatchJob, BatchUnit]]


@dataclass(frozen=True)
class _PendingDispatch:
    entries: _BatchEntries
    addresses: list[NodeKey]
    deferred: DeferredBatch


def drain_batch_jobs(
    jobs: Sequence[BatchJob],
    config: BatchConfig,
    budget: WorkingMemory,
    *,
    complete: Callable[[NodeKey, Any], None],
    fail: Callable[[NodeKey, Exception], None],
) -> None:
    """Round-robin sources, buffering only compatible units in a finite queue."""
    if not jobs:
        return
    model = jobs[0].adapter.batch_model
    capacity = config.sizes.for_model(model)
    active = {job.key: job for job in jobs}
    readers = deque(jobs)
    lookahead: dict[NodeKey, LookaheadIterator[BatchUnit]] = {}
    queues: dict[Hashable, _BatchEntries] = {}
    pending = 0
    in_flight: _PendingDispatch | None = None

    def release(entries: _BatchEntries) -> None:
        budget.release(sum(unit.working_bytes for _, unit in entries))

    def retire(job: BatchJob) -> None:
        if active.pop(job.key, None) is not None:
            try:
                if reader := lookahead.pop(job.key, None):
                    reader.close()
            finally:
                job.close()

    def reject(job: BatchJob, error: Exception) -> None:
        nonlocal pending
        if in_flight is not None and any(owner.key[0] == job.key[0] for owner, _ in in_flight.entries):
            # The error callback may unload the model. Its submitted work must be finished.
            with recording_context(batch_nodes=in_flight.addresses):
                in_flight.deferred.wait()
        for other in tuple(active.values()):
            if other.key[0] == job.key[0]:
                retire(other)
        fail(job.key, error)
        for key, queue in tuple(queues.items()):
            surviving = [(owner, unit) for owner, unit in queue if owner.key in active]
            budget.release(sum(unit.working_bytes for owner, unit in queue if owner.key not in active))
            pending -= len(queue) - len(surviving)
            if surviving:
                queues[key] = surviving
            else:
                del queues[key]

    def finish(job: BatchJob) -> None:
        assert job.source is not None
        with recording_context(clip_id=job.key[0], camera_id=job.camera_id, node=job.key[1]):
            try:
                with span("postprocess", operation="batch_finish", model=model):
                    output = job.source.finish()
                complete(job.key, output)
            except Exception as error:
                reject(job, error)
            else:
                retire(job)

    def write(entries: _BatchEntries, results: Sequence[Any]) -> None:
        if len(results) != len(entries):
            raise RuntimeError("Batch adapter changed the inference unit count")
        for (job, unit), result in zip(entries, results, strict=True):
            if job.key not in active:
                # A deferred batch may still contain rows from a rejected clip.
                # Reusing the surviving rows relies on batch invariance.
                continue
            assert job.source is not None
            job.pending -= 1
            try:
                if isinstance(result, Exception):
                    raise result
                with recording_context(clip_id=job.key[0], camera_id=job.camera_id, node=job.key[1]), span(
                    "postprocess", operation="batch_write", model=model,
                ):
                    job.source.write(unit, result)
            except Exception as error:
                reject(job, error)
            else:
                if job.exhausted and not job.pending:
                    finish(job)

    def collect(dispatch: _PendingDispatch) -> None:
        try:
            with closing(dispatch.deferred), recording_context(batch_nodes=dispatch.addresses):
                results = dispatch.deferred.collect()
            write(dispatch.entries, results)
        finally:
            release(dispatch.entries)

    def flush(key: Hashable) -> None:
        nonlocal pending, in_flight
        queue = queues.pop(key)
        pending -= len(queue)
        first = queue[0][0]
        with ExitStack() as rollback:
            rollback.callback(release, queue)
            units = [unit for _, unit in queue]
            sources = {(unit.address.clip_id, unit.address.camera_id) for unit in units}
            addresses = list(dict.fromkeys(job.key for job, _ in queue))
            assert first.source is not None
            submit = first.source.submit
            deferred = None
            with recording_context(batch_nodes=addresses), span(
                      "batch_dispatch", model=model, batch_items=len(units), batch_capacity=capacity,
                      fill_fraction=len(units) / capacity, source_count=len(sources),
                      clip_count=len({clip for clip, _ in sources}), queued_items=pending + len(queue),
                      active_sources=len(active)):
                if submit is None:
                    if in_flight is not None:
                        raise RuntimeError("Batch sources disagree on deferred output")
                    results = first.adapter.infer_batch(units, first.models)
                else:
                    deferred = submit(units)
                    rollback.callback(deferred.close)
            if deferred is None:
                write(queue, results)
            else:
                previous, in_flight = in_flight, _PendingDispatch(queue, addresses, deferred)
                rollback.pop_all()
                if previous is not None:
                    collect(previous)

    def abandon() -> None:
        if in_flight is not None:
            try:
                in_flight.deferred.close()
            finally:
                release(in_flight.entries)

    with ExitStack() as cleanup:
        executor = cleanup.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference-prefetch"))
        cleanup.callback(lambda: budget.release(sum(unit.working_bytes for queue in queues.values() for _, unit in queue)))
        for job in jobs:
            cleanup.callback(retire, job)
        cleanup.callback(abandon)
        for job in jobs:
            assert job.source is not None
            if job.source.prefetch:
                with recording_context(clip_id=job.key[0], camera_id=job.camera_id, node=job.key[1]):
                    lookahead[job.key] = LookaheadIterator(job.source.units, executor)

        while readers:
            job = readers.popleft()
            if job.key not in active:
                continue
            assert job.source is not None
            try:
                with recording_context(clip_id=job.key[0], camera_id=job.camera_id, node=job.key[1]), span(
                    "preprocess", operation="batch_source", model=model,
                ):
                    unit = next(lookahead.get(job.key, job.source.units), None)
            except Exception as error:
                reject(job, error)
                continue
            if unit is None:
                job.exhausted = True
                if not job.pending:
                    finish(job)
                continue
            if unit.address.clip_id != job.key[0] or (
                job.camera_id is not None and unit.address.camera_id != job.camera_id
            ):
                raise RuntimeError(f"Inference unit belongs to another source: {unit.address}")
            budget.reserve(unit.working_bytes)
            readers.append(job)
            queue = queues.setdefault(unit.compatibility, [])
            queue.append((job, unit))
            job.pending += 1
            pending += 1
            if len(queue) == capacity:
                flush(unit.compatibility)
            elif pending == config.max_pending_items:
                flush(max(queues, key=lambda key: len(queues[key])))
            del unit, queue
        while queues:
            flush(next(iter(queues)))
        if in_flight is not None:
            last, in_flight = in_flight, None
            collect(last)
