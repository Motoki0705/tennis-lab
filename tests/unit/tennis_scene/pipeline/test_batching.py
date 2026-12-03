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
    keys = (("a", "pose/cam"), ("b", "pose/cam"))
    spec = ModelSpec("vitpose", {}, "fake", "cpu", "float32", {}, object)
    batches: list[list[tuple[str, int]]] = []
    closed: list[str] = []
    published: dict[tuple[str, str], list[int]] = {}
    failures: list[tuple[tuple[str, str], str]] = []
    budget = WorkingMemory(100)

    def infer(units: Sequence[BatchUnit]) -> list[int]:
        batches.append([(unit.address.clip_id, unit.address.source_frame) for unit in units])
        return [10 * unit.address.source_frame + row for row, unit in enumerate(units)]

    def submit(units: Sequence[BatchUnit]) -> DeferredBatch:
        result = infer(units)
        return DeferredBatch(lambda: result, lambda: None, lambda: None)

    def make_source(clip: str) -> BatchSource:
        rows: list[int] = []

        def units() -> Generator[BatchUnit, None, None]:
            try:
                for frame in range(3):
                    yield BatchUnit(BatchAddress(clip, "cam", frame), "crop", None, 4)
            finally:
                closed.append(clip)

        def write(unit: BatchUnit, value: int) -> None:
            if clip == "a" and unit.address.source_frame == 0:
                raise ValueError("invalid pose row")
            rows.append(value)

        return BatchSource(units(), write, lambda: rows.copy(), prefetch=defer, submit=submit if defer else None)

    adapter = cast(BatchAdapter, SimpleNamespace(batch_model="vitpose", batch_alias="pose",
                                                 infer_batch=lambda units, _models: infer(units)))
    with InferenceRuntime({key: {"pose": spec} for key in keys}) as runtime, runtime.batch(keys) as borrowers:
        jobs = [BatchJob(key, "cam", adapter, borrowers[key], make_source(key[0]), SourceMemory(budget)) for key in keys]
        config = BatchConfig(sizes=replace(BatchSizes(), vitpose=2))
        drain_batch_jobs(jobs, config, budget, complete=published.__setitem__,
                         fail=lambda key, error: failures.append((key, str(error))))

    assert batches == [[("a", 0), ("b", 0)], [("b", 1), ("b", 2)]]
    assert failures == [(keys[0], "invalid pose row")]
    assert published == {keys[1]: [1, 10, 21]}
    assert sorted(closed) == ["a", "b"] and budget.used == 0
