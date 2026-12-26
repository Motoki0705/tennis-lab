"""Exercise the process, disk and callback boundaries of the scene executor."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing.connection import Client, Listener
from pathlib import Path
from threading import Event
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
from src.tennis_scene.pipeline.orchestration.video_batch import VideoBatchProgress
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.cpu_workers import (
    CpuPool,
    CpuWorkerError,
    ExportWork,
    NodeWork,
)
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
from src.tennis_scene.pipeline.runtime.runner import PendingWork, PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
from src.tennis_scene.schema import SceneResult
from src.utils.inference_recording import InferenceRecorder, span, wall_breakdown
from tests.support.process_end import running, wait_until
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
    interrupt: tuple[int, Path] | None = None
    observations: int = 0

    def process(self, inputs: dict[str, Any]) -> Number:
        if self.writing is not None:
            (next(self.writing.glob(".writing-*")) / "partial.npy").write_bytes(b"incomplete")
        if self.interrupt is not None:
            parent, pid_file = self.interrupt
            pid_file.write_text(str(os.getpid()))
            os.kill(parent, signal.SIGINT)
            Event().wait(4)
            pid_file.with_suffix(".finished").touch()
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
        for _ in range(self.observations):
            with span("inference", model="AFLink", batch_shape=[1, 1, 30, 3]):
                pass
        return Number(np.array([self.value, -1.], np.float32))


@dataclass(frozen=True)
class SceneStage:
    def process(self, inputs: dict[str, Any]) -> SceneResult:
        position: NDArray[np.float32] = np.zeros((1, 2, 3), np.float32)
        position[0, :, 0] = inputs["number"].values
        return SceneResult(
            num_frames=2, fps=30., width=64, height=36,
            court_kp=np.zeros((1, 2, 14, 2), np.float32),
            court_vis=np.zeros((1, 2, 14), np.float32),
            player_position=position,
            player_yaw=np.zeros((1, 2), np.float32),
            ball_uv=np.zeros((1, 2, 2), np.float32),
            ball_vis=np.zeros((1, 2), bool),
            ball_3d=np.zeros((2, 3), np.float32),
            human_kp_2d=np.zeros((1, 1, 2, 17, 2), np.float32),
            human_kp_vis=np.zeros((1, 1, 2, 17), np.float32),
            player_kp_3d=np.zeros((1, 2, 17, 3), np.float32),
            player_observed=np.ones((1, 2), bool),
            player_valid=np.ones((1, 2), bool),
            player_heading_valid=np.ones((1, 2), bool),
            player_kp_3d_vis=np.zeros((1, 2, 17), bool),
            player_smpl_valid=np.zeros((1, 2), bool),
            ball_3d_valid=np.zeros(2, bool),
            player_rejection_code=np.zeros((1, 2), np.uint8),
            player_kp_3d_rejection_code=np.ones((1, 2, 17), np.uint8),
            ball_rejection_code=np.ones(2, np.uint8),
            metadata={"scene_schema_version": 2, "court_reference": {"camera_ids": ["cam0"]}},
        )


@dataclass(frozen=True)
class DescribeWorker:
    """Write facts about the process that runs this component, then optionally stay busy."""

    report: Path
    busy_seconds: float = 0.

    def process(self, inputs: dict[str, Any]) -> Number:
        pages = Path("/proc/self/smaps_rollup").read_text().splitlines()
        partial = self.report.with_suffix(".partial")
        partial.write_text(json.dumps({
            "pid": os.getpid(), "server": os.getppid(), "cuda": os.environ["CUDA_VISIBLE_DEVICES"],
            "value": os.environ.get("TENNIS_TEST_WORKER_VALUE"),
            "private_mib": sum(int(line.split()[1]) for line in pages if line.startswith("Private_")) / 1024,
        }))
        partial.rename(self.report)
        Event().wait(self.busy_seconds)
        return Number(np.array([2., -1.], np.float32))


class Forward(InferenceComponent[dict[str, Any], Number]):
    def __init__(self, run: Callable[[], None]) -> None:
        self.run = run

    def model_specs(self) -> Mapping[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: dict[str, Any], models: ModelBorrower) -> Number:
        self.run()
        return Number(np.array([4., -1.], np.float32))


def clip_at(root: Path, clip: str, component: CpuStage | DescribeWorker | Forward, *, deferred: bool = False) -> ClipExecution:
    context = AssemblyContext(ClipSource(clip, (SourceVideo("cam0", root / "cam.mp4", "fixed", 2, 30., 64, 36),)))
    nodes = (
        ComponentNode("number", component, ComponentIO("number", dict, Number, {}, "numbers"),
                      Assemble(), {}, context, {}, "test"),
        ComponentNode("scene", SceneStage(), ComponentIO("scene", dict, SceneResult,
                      {"number": InputPort("numbers")}, "scene_result", version=2), Assemble(), {"number": "number"}, context, {}, "test"),
    )
    return ClipExecution(clip, nodes, ClipStore(root, {"clip": clip}, defer_adoption=deferred), scene_node="scene")


@pytest.fixture(scope="module", autouse=True)
def _loaded_server() -> None:
    """Load the pipeline code first, so that the limits below cover the behaviour alone."""
    pool = CpuPool(1)
    pool.call(("server", "start"), os.getpid)
    pool.close()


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


def test_interrupt_reaps_running_worker_and_discards_private_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "clip"
    pid_file = tmp_path / "pid"
    clip = clip_at(root, "clip", CpuStage(writing=root / "components" / "number",
                                         interrupt=(os.getpid(), pid_file)))
    plan = ExecutionPlan([clip])
    executor = PlanExecutor(plan)
    pool = CpuPool(4)
    shutdown = pool._pool.shutdown
    second_interrupt = Event()

    def interrupt_again(*args: Any, **kwargs: Any) -> None:
        if not second_interrupt.is_set():
            second_interrupt.set()
            os.kill(os.getpid(), signal.SIGINT)
        shutdown(*args, **kwargs)

    monkeypatch.setattr(pool._pool, "shutdown", interrupt_again)
    try:
        with time_limit(15), pytest.raises(KeyboardInterrupt):
            executor._run(pool)
        pid = int(pid_file.read_text())
        assert second_interrupt.is_set()
        assert pid not in {child.pid for child in multiprocessing.active_children()}
        assert not pid_file.with_suffix(".finished").exists()
        assert not clip.store.references() and not plan.in_flight
        assert not list(root.rglob(".writing-*"))
    finally:
        shutdown(wait=True, cancel_futures=True)


def _run_three_pools(root: Path) -> None:
    # The pool that starts the server may have none of the nodes that later pools run.
    export = CpuPool(1)
    export._pool.submit(os.getpid).result()
    export.close()
    os.environ.pop("TENNIS_TEST_WORKER_VALUE", None)
    for name in ("first", "second"):
        PlanExecutor(ExecutionPlan([clip_at(root / name, name, DescribeWorker(root / f"{name}.json"))])).run(targets=[(name, "number")])
        os.environ["TENNIS_TEST_WORKER_VALUE"] = "set after the server started"


def test_later_pools_share_loaded_libraries_and_use_the_callers_environment(tmp_path: Path) -> None:
    # The server belongs to a process, so this one must not have used it before.
    owner = multiprocessing.get_context("spawn").Process(target=_run_three_pools, args=(tmp_path,))
    owner.start()
    try:
        owner.join(90)
        assert owner.exitcode == 0
    finally:
        owner.kill()
    first, second = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ("first", "second"))

    assert first["value"] is None and second["value"] == "set after the server started"
    assert first["cuda"] == second["cuda"] == ""
    assert first["pid"] != second["pid"]
    assert first["server"] == second["server"] != owner.pid
    # A process that imports Torch and OpenCV by itself keeps about 280 MiB of private pages.
    assert second["private_mib"] < 150, second


def _run_long_task(root: Path) -> None:
    PlanExecutor(ExecutionPlan([clip_at(root / "clip", "clip", DescribeWorker(root / "worker.json", busy_seconds=120))])).run()


def test_workers_end_when_their_parent_is_killed(tmp_path: Path) -> None:
    report = tmp_path / "worker.json"
    parent = multiprocessing.get_context("spawn").Process(target=_run_long_task, args=(tmp_path,))
    parent.start()
    processes: list[int] = []
    try:
        wait_until(report.exists, seconds=60)
        worker = json.loads(report.read_text())
        processes = [worker["pid"], worker["server"]]
        assert all(map(running, processes))
        parent.kill()
        wait_until(lambda: not any(map(running, processes)), seconds=15)
    finally:
        parent.kill()
        parent.join(10)
        for pid in filter(running, processes):
            os.kill(pid, signal.SIGKILL)


def test_cancelled_export_can_be_retried_in_the_same_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise RuntimeError("Other clip failed")

    first = clip_at(tmp_path / "a", "a", CpuStage())
    other = clip_at(tmp_path / "b", "b", Forward(fail))
    plan = ExecutionPlan([first, other])
    executor = PlanExecutor(plan)
    completed: list[str] = []
    pending: list[Path] = []
    target = [("a", "scene")]
    executor.run(targets=target)

    def hold_export(self: CpuPool, task: ExportWork | NodeWork, recording: Any) -> Future[bytes]:
        assert isinstance(task, ExportWork) and task.key == ("a", "scene")
        pending.append(task.staging)
        (task.staging / "partial.npz").touch()
        return Future()

    with monkeypatch.context() as patch:
        patch.setattr(CpuPool, "submit", hold_export)
        with pytest.raises(RuntimeError, match="Other clip failed"):
            executor.run(before_export=lambda _: None, on_clip_complete=completed.append)
    assert len(pending) == 1 and not pending[0].exists()
    assert not completed and not plan.exports
    executor.run(targets=target, before_export=lambda _: None, on_clip_complete=completed.append)
    assert completed == ["a"]
    assert resolve_indexed_scene(json.loads(first.store.index_path.read_text()), first.store.root) == plan.exports["a"]


@pytest.mark.parametrize("fail_during", ["submit", "adopt"])
def test_failed_export_does_not_repeat_while_another_clip_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_during: str,
) -> None:
    clips = [clip_at(tmp_path / clip_id, clip_id, CpuStage()) for clip_id in ("a", "b")]
    plan = ExecutionPlan(clips)
    executor = PlanExecutor(plan)
    executor.run()
    submit_export = executor._submit_export
    attempted: set[str] = set()
    completed: list[str] = []
    failed: list[str] = []

    def submit(clip_id: str, pool: CpuPool) -> PendingWork:
        assert clip_id not in attempted, f"Export was submitted again for {clip_id}"
        attempted.add(clip_id)
        if clip_id == "a" and fail_during == "submit":
            raise ValueError("Invalid export")
        return submit_export(clip_id, pool)

    def before_export(clip_id: str) -> None:
        if clip_id == "a" and fail_during == "adopt":
            raise ValueError("Invalid export")

    monkeypatch.setattr(executor, "_submit_export", submit)
    executor.run(before_export=before_export, on_clip_complete=completed.append,
                 on_clip_error=lambda clip_id, _: failed.append(clip_id), continue_on_error=True)
    assert attempted == {"a", "b"} and failed == ["a"] and completed == ["b"]
    assert executor.completion_attempts == {"a", "b"}
    assert executor.completion_results["a"].status == "failed"
    assert set(plan.exports) == {"b"}


def test_large_cpu_recording_preserves_export_and_parent_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = clip_at(tmp_path / "plain", "cpu", CpuStage())
    expected_plan = ExecutionPlan([expected])
    PlanExecutor(expected_plan).run(before_export=lambda _: None)
    with Listener(("127.0.0.1", 0)) as listener:
        address = listener.address
        assert isinstance(address, tuple)
        cpu = clip_at(tmp_path / "recorded", "cpu", CpuStage(signal=address, observations=100_000))

        def forward() -> None:
            with listener.accept() as connection, span("inference", model="gpu", batch_shape=[1, 3]):
                assert connection.poll(10)
                connection.recv()
                connection.send("forward finished")

        plan = ExecutionPlan([cpu, clip_at(tmp_path / "gpu", "gpu", Forward(forward))])
        batching = BatchConfig()
        progress = VideoBatchProgress(tmp_path, "video", "fixture", overwrite=False, continue_on_error=False,
            recording_devices=(), batching=batching, recording_sample_interval=1., synchronize_cuda=False,
            record_preflight_failure=True)
        progress.plan = plan
        progress.flush()
        overlapped_checkpoints: list[bool] = []
        checkpoint: Callable[..., bool] = progress.recorder.checkpoint_events

        def checkpoint_during_run(**kwargs: Any) -> bool:
            pending = bool(plan.in_flight)
            saved = checkpoint(minimum_events=1, **kwargs)
            if saved:
                overlapped_checkpoints.append(pending)
            return saved

        monkeypatch.setattr(progress.recorder, "checkpoint_events", checkpoint_during_run)
        with time_limit(40), progress.recorder:
            PlanExecutor(plan, node_event=progress.node_event, batching=batching).run(before_export=lambda _: None)

    assert any(overlapped_checkpoints)
    assert cpu.store.references() == expected.store.references()
    assert plan.exports["cpu"].read_bytes() == expected_plan.exports["cpu"].read_bytes()
    record = json.loads(progress.path.with_name("recording.json").read_text())
    assert record["batch_shapes"]["AFLink"] == {"[1, 1, 30, 3]": 100_000}
    receipt = json.loads(progress.path.read_text())
    assert receipt["batch_shapes"]["AFLink"]["[1, 1, 30, 3]"]["succeeded"] == 100_000
    assert record["stage_wall_seconds"] == pytest.approx(
        wall_breakdown(record["events"], round(record["total_wall_seconds"] * 1e9)), abs=1e-8,
    )
    assert not list(tmp_path.rglob("*.jsonl")) and not list(tmp_path.rglob(".writing-*"))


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


def _meet(directory: Path, number: int, partner: int) -> tuple[int, int]:
    """Return once the partner runs too, so that two calls must overlap."""
    (directory / str(number)).touch()
    wait_until((directory / str(partner)).exists, seconds=20)
    return number, os.getpid()


def test_stream_keeps_the_order_and_reads_no_further_than_asked(tmp_path: Path) -> None:
    read: list[int] = []

    def work() -> Iterator[tuple[str, Callable[[], tuple[int, int]]]]:
        for number in range(6):
            read.append(number)
            yield f"item {number}", partial(_meet, tmp_path, number, number ^ 1)

    processes = set()
    with time_limit(60), CpuPool(2, threads=1) as pool:
        for expected, (kept, (number, pid)) in enumerate(pool.stream(("clip", "fits"), work(), ahead=2)):
            assert (kept, number) == (f"item {expected}", expected)
            assert len(read) <= expected + 2
            processes.add(pid)
    assert read == list(range(6))
    assert len(processes) == 2 and os.getpid() not in processes


def _record_and_sleep(pid_file: Path) -> None:
    pid_file.write_text(str(os.getpid()))
    Event().wait(300)


def _fail_beside(pid_file: Path) -> None:
    wait_until(lambda: pid_file.exists() and bool(pid_file.read_text()), seconds=20)
    raise ValueError("no court in this crop")


def test_failure_in_a_stream_ends_the_other_workers(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    work = [(None, partial(call, pid_file)) for call in (_fail_beside, _record_and_sleep)]
    with (
        time_limit(60),
        pytest.raises(ValueError, match="no court in this crop"),
        CpuPool(2, threads=1) as pool,
    ):
        for _ in pool.stream(("clip", "fits"), work, ahead=2):
            pytest.fail("A failed call has no result")
    assert not running(int(pid_file.read_text()))
