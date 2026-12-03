"""Exercise the process, disk and callback boundaries of the scene executor."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.contracts import (
    AssemblyContext,
    ClipSource,
    ComponentIO,
    InputPort,
    SourceVideo,
)
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.cpu_workers import CpuWorkerError
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
from src.tennis_scene.schema import SceneResult
from src.utils.inference_recording import InferenceRecorder
from tests.support.time_limit import time_limit


@dataclass(frozen=True)
class Number:
    values: NDArray[np.float32]


@dataclass(frozen=True)
class Assemble:
    version = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> dict[str, Any]:
        return {"clip": context.source.clip_id, **artifacts}


@dataclass(frozen=True)
class CpuStage:
    value: float = 2.
    signal: tuple[str, int] | None = None
    failure: str | None = None
    writing: Path | None = None

    def process(self, inputs: dict[str, Any]) -> Number:
        if self.writing is not None:
            (next(self.writing.glob(".writing-*")) / "partial.npy").write_bytes(b"incomplete")
        if self.signal is not None:
            with Client(self.signal) as conn:
                conn.send(os.getpid())
                assert conn.poll(10) and conn.recv() == "forward finished"
        if self.failure == "clip":
            raise ReconstructionUnavailable("unusable_clip", "Bad CPU input", diagnostics={"frames": [1, 4]})
        if self.failure == "unexpected":
            raise RuntimeError("Unexpected CPU failure")
        if self.failure == "exit":
            os._exit(73)
        if self.failure == "cuda":
            import torch

            # Simulate a component having initialized CUDA without using a GPU.
            # The worker must reject even an otherwise valid result.
            torch.cuda.is_initialized = lambda: True
        return Number(np.array([self.value, -1.], np.float32))


@dataclass(frozen=True)
class SceneStage:
    def process(self, inputs: dict[str, Any]) -> SceneResult:
        position: NDArray[np.float32] = np.zeros((1, 2, 3), np.float32)
        position[0, :, 0] = inputs["number"].values
        return SceneResult(2, 30., 64, 36, np.zeros((1, 2, 14, 2), np.float32),
                           np.zeros((1, 2, 14), np.float32), position, np.zeros((1, 2), np.float32))


class Forward(InferenceComponent[dict[str, Any], Number]):
    def __init__(self, run: Callable[[], None]) -> None:
        self.run = run

    def model_specs(self) -> Mapping[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: dict[str, Any], models: ModelBorrower) -> Number:
        self.run()
        return Number(np.array([4., -1.], np.float32))


def clip_at(root: Path, clip: str, component: CpuStage | Forward, *, deferred: bool = False) -> ClipExecution:
    context = AssemblyContext(ClipSource(clip, (SourceVideo("cam0", root / "cam.mp4", "fixed", 2, 30., 64, 36),)))
    nodes = (
        ComponentNode("number", component, ComponentIO("number", dict, Number, {}, "numbers"),
                      Assemble(), {}, context, {}, "test"),
        ComponentNode("scene", SceneStage(), ComponentIO("scene", dict, SceneResult,
                      {"number": InputPort("numbers")}, "scene_result"), Assemble(), {"number": "number"}, context, {}, "test"),
    )
    return ClipExecution(clip, nodes, ClipStore(root, {"clip": clip}, defer_adoption=deferred), scene_node="scene")


def test_ready_inference_overlaps_cpu_process_and_exports_in_processes(tmp_path: Path) -> None:
    seen: list[int] = []
    parent_pid = os.getpid()
    with Listener(("127.0.0.1", 0)) as listener:
        def forward() -> None:
            with listener.accept() as conn:
                assert conn.poll(10)
                seen.append(conn.recv())
                assert os.getpid() == parent_pid
                conn.send("forward finished")

        address = listener.address
        assert isinstance(address, tuple)
        clips = (clip_at(tmp_path / "cpu", "cpu", CpuStage(signal=address)),
                 clip_at(tmp_path / "gpu", "gpu", Forward(forward)))
        plan = ExecutionPlan(clips)
        executor = PlanExecutor(plan)
        completed: list[str] = []
        with time_limit(20), InferenceRecorder(tmp_path / "recording.json"):
            executor.run(before_export=lambda _: None, on_clip_complete=completed.append)

    assert len(seen) == 1 and seen[0] != parent_pid
    assert sorted(completed) == ["cpu", "gpu"]
    data = json.loads((tmp_path / "recording.json").read_text())
    assert data["resources"]["ram_process_tree_rss_sampled_peak_bytes"] > data["resources"]["ram_rss_sampled_peak_bytes"]
    worker_spans = [e for e in data["events"] if e["thread_role"] == "cpu_worker" and e["stage"] == "node"]
    assert {e["attributes"]["operation"] for e in worker_spans} == {"cpu_node", "cpu_export"}
    assert all(e["start_ns"] < e["end_ns"] and e["attributes"]["worker_pid"] != parent_pid for e in worker_spans)
    for clip in clips:
        store = clip.store
        assert resolve_indexed_scene(json.loads(store.index_path.read_text()), store.root) == plan.exports[clip.clip_id]


def test_worker_count_recording_and_resume_preserve_artifact_and_export_bytes(tmp_path: Path) -> None:
    def execute(root: Path, workers: int, record: bool):
        clips = [clip_at(root / clip, clip, CpuStage(value)) for clip, value in (("a", 2.), ("b", 9.))]
        executor = PlanExecutor(ExecutionPlan(clips), batching=BatchConfig(cpu_workers=workers))
        completed: list[str] = []
        recording = InferenceRecorder(root / "recording.json") if record else nullcontext()
        with recording:
            executor.run(before_export=lambda _: None, on_clip_complete=completed.append)
        assert sorted(completed) == ["a", "b"]
        return clips, executor

    with time_limit(30):
        _, serial = execute(tmp_path / "serial", 1, False)
        clips, parallel = execute(tmp_path / "parallel", 4, True)
        assert parallel.plan.references == serial.plan.references
        for key in ("a", "b"):
            before, after = serial.plan.exports[key], parallel.plan.exports[key]
            assert before.read_bytes() == after.read_bytes()
            assert before.with_suffix(".metadata.json").read_bytes() == after.with_suffix(".metadata.json").read_bytes()

        resume = PlanExecutor(ExecutionPlan(clips))
        resume.run()
        assert set(resume.plan.statuses.values()) == {"cached"}
        assert resume.plan.references == parallel.plan.references
        assert not list(tmp_path.rglob(".writing-*"))
        np.testing.assert_array_equal(resume.output(("b", "scene")).player_position[0, :, 0], [9., -1.])


@pytest.mark.parametrize("continue_on_error", [True, False])
def test_worker_clip_error_preserves_diagnostics_and_isolates_only_when_requested(tmp_path: Path, continue_on_error: bool) -> None:
    bad = clip_at(tmp_path / "bad", "bad", CpuStage(failure="clip"), deferred=True)
    good = clip_at(tmp_path / "good", "good", CpuStage(), deferred=True)
    # The failed clip's longer timeline makes it first even at worker counts > 1.
    plan = ExecutionPlan([bad, good])
    failures: dict[str, Exception] = {}
    done: list[str] = []
    executor = PlanExecutor(plan, batching=BatchConfig(cpu_workers=4 if continue_on_error else 1))
    with time_limit(20):
        if continue_on_error:
            executor.run(on_clip_complete=done.append, continue_on_error=True, on_clip_error=failures.__setitem__)
        else:
            with pytest.raises(ReconstructionUnavailable, match="Bad CPU input"):
                executor.run(on_clip_complete=done.append, on_clip_error=failures.__setitem__)
    error = failures["bad"]
    assert isinstance(error, ReconstructionUnavailable)
    assert error.reason == "unusable_clip" and error.diagnostics == {"frames": [1, 4]}
    assert plan.statuses["bad", "number"] == "failed"
    assert not bad.store.references()
    assert done == (["good"] if continue_on_error else [])
    assert bool(good.store.references()) is continue_on_error
    assert json.loads(good.store.index_path.read_text())["artifacts"] == {}
    assert not list(tmp_path.rglob(".writing-*"))


@pytest.mark.parametrize(("failure", "message"), [
    ("exit", "process .* terminated abruptly"), ("cuda", "CUDA was initialized"), ("unexpected", "Unexpected CPU failure"),
])
def test_fatal_worker_failure_withdraws_private_files(tmp_path: Path, failure: str, message: str) -> None:
    root = tmp_path / "broken"
    clip = clip_at(root, "broken", CpuStage(failure=failure, writing=root / "components" / "number"))
    plan = ExecutionPlan([clip])
    with time_limit(20), pytest.raises(CpuWorkerError, match=rf"broken/number.*{message}"):
        PlanExecutor(plan).run(continue_on_error=True)
    assert not clip.store.references()
    assert plan.in_flight == set()
    assert not list(root.rglob("partial.npy"))
    assert not list(root.rglob(".writing-*"))


def test_prepared_artifacts_require_unchanged_bytes_and_reuse_immutable_destination(tmp_path: Path) -> None:
    clip = clip_at(tmp_path / "clip", "clip", CpuStage())
    original = clip.store
    plan = ExecutionPlan([clip])
    executor = PlanExecutor(plan)

    def reject_damaged_stage(key):
        @contextmanager
        def event():
            if key in plan.in_flight:
                path, = list(original.root.glob("components/number/.writing-*/array_*.npy"))
                path.write_bytes(b"damaged")
            yield

        return event()

    executor.node_event = reject_damaged_stage
    with time_limit(20), pytest.raises(Exception, match="checksum"):
        executor.run()
    assert not original.references()
    assert not list(original.root.rglob(".writing-*"))

    with time_limit(25):
        first = PlanExecutor(ExecutionPlan([clip]))
        first.run()
        second = PlanExecutor(ExecutionPlan([replace(clip, overwrite=True)]))
        second.run()
    assert first.plan.references == second.plan.references
    assert len(list(original.root.glob("components/number/*/number.json"))) == 1
