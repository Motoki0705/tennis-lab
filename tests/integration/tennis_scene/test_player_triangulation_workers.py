"""Exercise the real triangulation solver behind both spawn boundaries."""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerTriangulationInput,
    PlayerTriangulationModule,
    triangulate_players,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext, ClipSource, SourceVideo
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.tennis_scene.pipeline.runtime.batching import (
    BatchConfig,
    BatchMemoryLimit,
    SourceMemory,
    WorkingMemory,
)
from src.tennis_scene.pipeline.runtime.cpu_workers import CpuPool, CpuWorkerError
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.geometry.triangulation import PinholeCamera, PointRejection
from src.utils.inference_recording import InferenceRecorder
from tests.support.time_limit import time_limit
from tests.unit.tennis_scene.pipeline.test_assembly import geometry
from tests.unit.utils.geometry.test_point_triangulation import scene_cameras

NODE = "player_triangulation"


@dataclass(frozen=True)
class SolveInterruption(PinholeCamera):
    owner: int
    evidence: Path
    crash: bool

    @property
    def matrix(self) -> NDArray[np.float64]:
        (self.evidence / f"worker-{os.getpid()}").touch()
        try:
            (self.evidence / "started").mkdir()
        except FileExistsError:
            pass
        else:
            if self.crash:
                os._exit(73)
            os.kill(self.owner, signal.SIGINT)
        Event().wait(30)
        (self.evidence / "finished").touch()
        return super().matrix


@dataclass(frozen=True)
class AssembleTriangulation:
    inputs: PlayerTriangulationInput
    version = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> PlayerTriangulationInput:
        return self.inputs


def inputs_for(root: Path, *, crash: bool | None = None) -> tuple[PlayerTriangulationInput, NDArray[np.float64]]:
    model = geometry()
    cameras = tuple(replace(camera, camera_id=name) for name, camera in zip(model.camera_ids, scene_cameras(), strict=True))
    xyz: NDArray[np.float64] = np.empty((2, 5, 17, 3), np.float64)
    xyz[..., 0] = np.arange(2)[:, None, None] * 3 - np.arange(5)[None, :, None] * .2
    xyz[..., 1] = np.arange(17)[None, None, :] * .1
    xyz[..., 2] = .5 + np.arange(5)[None, :, None] * .3 + np.arange(17)[None, None, :] * .025
    uv = np.stack([camera.project(xyz)[0] for camera in cameras], axis=1).astype(np.float32)
    visible = np.ones(uv.shape[:-1], bool)
    confidence = np.ones(uv.shape[:-1], np.float32)
    visible[0, 1:, 1, 4] = False
    confidence[1, :2, 3, 11] = 0.1
    grouped = GroupedObservations(np.array([17, 61]), uv, confidence, visible, np.zeros((2, 3, 5), np.int64))
    if crash is not None:
        first = cameras[0]
        cameras = (SolveInterruption(first.camera_id, first.intrinsic, first.rotation, first.translation,
                                     os.getpid(), root, crash), *cameras[1:])
    source = ClipSource("clip", tuple(SourceVideo(name, Path(f"{name}.mp4"), "fixed", 5, 30., 1280, 720)
                                       for name in model.camera_ids))
    return PlayerTriangulationInput(source, CameraAlignmentOutput(replace(model, cameras=cameras)), grouped), xyz


def plan_for(root: Path, inputs: PlayerTriangulationInput) -> ExecutionPlan:
    component = PlayerTriangulationModule(inputs.source.camera_ids, reprojection_px=2., joint_confidence=.3)
    node = ComponentNode(NODE, component, replace(component.io, inputs={}), AssembleTriangulation(inputs), {},
                         AssemblyContext(inputs.source), {}, "fixed")
    return ExecutionPlan([ClipExecution("clip", (node,), ClipStore(root, {"clip": "clip"}), overwrite=False)])


def test_split_preserves_arrays_artifact_key_and_nested_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(4)))
    inputs, xyz = inputs_for(tmp_path)
    key = ("clip", NODE)
    references = []
    outputs = []
    for workers in (1, 2):
        plan = plan_for(tmp_path / str(workers), inputs)
        executor = PlanExecutor(plan, batching=BatchConfig(cpu_workers=1, triangulation_workers=workers))
        with time_limit(20), InferenceRecorder(tmp_path / f"recording-{workers}.json"):
            references.append(executor.run()[key])
        assert plan.statuses == {key: "executed"}
        outputs.append(executor.output(key).skeleton)
    before, after = outputs
    assert references[0] == references[1]
    for field in fields(before):
        a, b = getattr(before, field.name), getattr(after, field.name)
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
    np.testing.assert_allclose(after.positions[after.valid], xyz[after.valid], atol=5e-6, rtol=0)
    assert after.valid.sum() == 2 * 5 * 17 - 2
    assert after.reasons[0, 1, 4] == after.reasons[1, 3, 11] == PointRejection.INSUFFICIENT_VIEWS

    events = json.loads((tmp_path / "recording-2.json").read_text())["events"]
    by_id = {event["id"]: event for event in events}
    windows = [event for event in events if event["attributes"].get("operation") == "triangulate_points"]
    assert sorted((e["attributes"]["frame_start"], e["attributes"]["frame_stop"]) for e in windows) == [(0, 3), (3, 5)]
    assert len(by_id) == len(events)
    for event in windows:
        parent = by_id[event["parent_id"]]
        assert parent["attributes"]["operation"] == NODE
        assert event["attributes"]["worker_pid"] != parent["attributes"]["worker_pid"]
        assert parent["start_ns"] <= event["start_ns"] < event["end_ns"] <= parent["end_ns"]
        assert event["process_cpu_ns"] > 0

    cached = plan_for(tmp_path / "1", inputs)
    assert PlanExecutor(cached, batching=BatchConfig(cpu_workers=1)).run()[key] == references[0]
    assert cached.statuses == {key: "cached"}


@pytest.mark.parametrize("crash", [False, True], ids=["interrupt", "abrupt-exit"])
def test_failed_solve_reaps_triangulation_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash: bool) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(4)))
    inputs, _ = inputs_for(tmp_path, crash=crash)
    plan = plan_for(tmp_path / "store", inputs)
    executor = PlanExecutor(plan, batching=BatchConfig(cpu_workers=1))
    pool = CpuPool(1)
    close = pool.close
    second_interrupt = Event()

    def interrupt_again(*, abort: bool = False) -> None:
        second_interrupt.set()
        os.kill(os.getpid(), signal.SIGINT)
        close(abort=abort)

    if not crash:
        monkeypatch.setattr(pool, "close", interrupt_again)
    failure = pytest.raises(CpuWorkerError, match="terminated abruptly") if crash else pytest.raises(KeyboardInterrupt)
    with time_limit(15), failure:
        executor._run(pool)
    pids = [int(path.name.split("-")[1]) for path in tmp_path.glob("worker-*")]
    assert pids and all(not Path(f"/proc/{pid}").exists() for pid in pids)
    assert (tmp_path / "started").is_dir() and not (tmp_path / "finished").exists()
    assert crash or second_interrupt.is_set()
    assert not plan.in_flight and not plan.clips["clip"].store.references()
    assert not list(tmp_path.rglob(".writing-*"))


def test_shard_reservation_fails_before_starting_processes(tmp_path: Path) -> None:
    inputs, _ = inputs_for(tmp_path, crash=False)
    assert inputs.alignment.geometry is not None
    memory = SourceMemory(WorkingMemory(1024**3))
    with pytest.raises(BatchMemoryLimit, match="batching.max_working_bytes"):
        triangulate_players(inputs.observations, inputs.alignment.geometry.cameras, reprojection_px=2.,
                            workers=2, memory=memory)
    assert memory.size == 0 and not (tmp_path / "started").exists()
