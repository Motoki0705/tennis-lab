import os
from collections.abc import Generator, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from src.tennis_scene.pipeline.runtime.batching import (
    BatchAdapter,
    BatchAddress,
    BatchConfig,
    BatchJob,
    BatchSizes,
    BatchSource,
    BatchUnit,
    DeferredBatch,
    SourceMemory,
    WorkingMemory,
    drain_batch_jobs,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceRuntime,
    ModelSpec,
)


def test_triangulation_workers_share_cpu_and_memory_with_clip_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(12)))
    assert BatchConfig(cpu_workers=4, max_working_bytes=9 * 1024**3).triangulation_parallelism() == 2
    assert BatchConfig(cpu_workers=1).triangulation_parallelism() == 2
    assert BatchConfig(cpu_workers=1, max_working_bytes=9 * 1024**3).triangulation_parallelism() == 8
    assert BatchConfig(cpu_workers=8).triangulation_parallelism() == 1
    assert BatchConfig(cpu_workers=1, triangulation_workers=1).triangulation_parallelism() == 1


@pytest.mark.parametrize("fault", [None, "decode", "write"])
def test_deferred_batches_collect_in_order_and_drain_on_error(fault: str | None) -> None:
    key = ("clip", "person_pose_features/cam")
    spec = ModelSpec("vitpose", {}, "fake", "cpu", "float32", {}, object)
    budget = WorkingMemory(100)
    adapter = cast(BatchAdapter, SimpleNamespace(batch_model="vitpose", batch_alias="pose"))
    events: list[tuple[str, int]] = []
    published: list[list[int]] = []
    rows: list[int] = []

    def units() -> Generator[BatchUnit, None, None]:
        for frame in (3, 7, 11):
            yield BatchUnit(BatchAddress("clip", "cam", frame), "crop", None, 4)

    def dispatch(batch: Sequence[BatchUnit]) -> DeferredBatch:
        unit, = batch
        frame = unit.address.source_frame
        events.append(("submit", frame))

        def collect() -> list[int]:
            events.append(("decode", frame))
            if fault == "decode":
                raise ValueError("invalid heatmap")
            return [frame + 13]

        return DeferredBatch(collect, lambda: events.append(("wait", frame)),
                             lambda: events.append(("close", frame)))

    def write(unit: BatchUnit, row: int) -> None:
        assert row == unit.address.source_frame + 13
        if fault == "write":
            raise ValueError("invalid pose row")
        rows.append(row)

    def fail(_: tuple[str, str], error: Exception) -> None:
        events.append(("fail", 3))
        raise error

    with InferenceRuntime({key: {"pose": spec}}) as runtime, runtime.batch((key,)) as borrowers:
        source = BatchSource(units(), write, lambda: rows, submit=dispatch)
        job = BatchJob(key, "cam", adapter, borrowers[key], source, SourceMemory(budget))
        config = BatchConfig(sizes=replace(BatchSizes(), vitpose=1))

        def drain() -> None:
            drain_batch_jobs([job], config, budget, complete=lambda _key, value: published.append(value), fail=fail)

        if fault is not None:
            with pytest.raises(ValueError, match="invalid"):
                drain()
        else:
            drain()

    assert budget.used == 0 and budget.peak == 8 and job.source is None
    assert events[:4] == [("submit", 3), ("submit", 7), ("decode", 3), ("close", 3)]
    if fault == "decode":
        assert events[4:] == [("close", 7)]
        assert published == []
    elif fault == "write":
        assert events[4:] == [("wait", 7), ("fail", 3), ("close", 7)]
        assert published == []
    else:
        assert events[4:] == [("submit", 11), ("decode", 7), ("close", 7), ("decode", 11), ("close", 11)]
        assert published == [[16, 20, 24]]


@pytest.mark.parametrize("defer", [False, True], ids=["synchronous", "deferred"])
def test_clip_write_failure_preserves_surviving_batches_and_publication(defer: bool) -> None:
    """Production ViTPose rows are batch-invariant, as verified on GPU in #3300."""
    keys = (("a", "pose/cam"), ("b", "pose/cam"))
    spec = ModelSpec("vitpose", {}, "fake", "cpu", "float32", {}, object)

    def run(*, reject_a: bool) -> dict[tuple[str, str], list[int]]:
        batches: list[list[tuple[str, int]]] = []
        writes: list[tuple[str, int]] = []
        closed: list[str] = []
        published: dict[tuple[str, str], list[int]] = {}
        failures: list[tuple[tuple[str, str], str, int]] = []
        budget = WorkingMemory(100)

        def infer(units: Sequence[BatchUnit]) -> list[int]:
            batches.append([(unit.address.clip_id, unit.address.source_frame) for unit in units])
            return [int(unit.payload) for unit in units]

        def submit(units: Sequence[BatchUnit]) -> DeferredBatch:
            result = infer(units)
            return DeferredBatch(lambda: result, lambda: None, lambda: None)

        def make_source(clip: str) -> BatchSource:
            rows: list[int] = []

            def units() -> Generator[BatchUnit, None, None]:
                try:
                    for frame in range(3):
                        value = 10 * frame + (0 if clip == "a" else 1)
                        yield BatchUnit(BatchAddress(clip, "cam", frame), "crop", value, 4)
                finally:
                    closed.append(clip)

            def write(unit: BatchUnit, value: int) -> None:
                frame = unit.address.source_frame
                writes.append((clip, frame))
                if reject_a and clip == "a" and frame == 0:
                    raise ValueError("invalid pose row")
                rows.append(value)

            return BatchSource(units(), write, lambda: rows.copy(), prefetch=defer, submit=submit if defer else None)

        adapter = cast(BatchAdapter, SimpleNamespace(batch_model="vitpose", batch_alias="pose",
                                                     infer_batch=lambda units, _models: infer(units)))
        with InferenceRuntime({key: {"pose": spec} for key in keys}) as runtime, runtime.batch(keys) as borrowers:
            jobs = [
                BatchJob(key, "cam", adapter, borrowers[key], make_source(key[0]), SourceMemory(budget)) for key in keys
            ]
            config = BatchConfig(sizes=replace(BatchSizes(), vitpose=2))
            drain_batch_jobs(jobs, config, budget, complete=published.__setitem__,
                             fail=lambda key, error: failures.append((key, str(error), len(batches))))

        assert sorted(closed) == ["a", "b"] and budget.used == 0
        if reject_a:
            assert failures == [(keys[0], "invalid pose row", 2 if defer else 1)]
            if defer:
                assert ("a", 1) in batches[1]
            assert [frame for clip, frame in writes if clip == "a"] == [0]
        else:
            assert failures == []
            assert batches == [[("a", frame), ("b", frame)] for frame in range(3)]
        return published

    healthy = run(reject_a=False)
    assert healthy == {keys[0]: [0, 10, 20], keys[1]: [1, 11, 21]}
    assert run(reject_a=True) == {keys[1]: healthy[keys[1]]}
