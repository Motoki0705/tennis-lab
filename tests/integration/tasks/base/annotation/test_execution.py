from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    StageExit,
)
from src.tasks.base.annotation.execution.queue import (
    queue_owner,
)
from src.tasks.base.annotation.execution.runner import (
    StageRunner,
    stage_directory,
)
from src.tasks.base.annotation.plan import (
    references,
)
from src.tasks.base.annotation.resources import (
    CapacityUnavailable,
)
from src.tasks.base.annotation.workers.processes import owned_members, process_snapshot
from tests.support.tasks.annotation_execution import queue_config, wait_exit, wait_for
from tests.support.tasks.annotation_execution import setup as setup


def test_cpu_receipt_resume_and_accounted_runtime_caches(setup: tuple) -> None:
    layout, manager, launch = setup
    input_ref = write_asset(
        layout, layout.path("campaigns", "operation-input"), b"input"
    )
    dependency = write_asset(layout, layout.path("campaigns", "input-media"), b"media")
    code = "import json,os;print(json.dumps({k:os.environ[k] for k in ('TMPDIR','TORCH_HOME','CUDA_CACHE_PATH','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS')}))"
    launch = launch.model_copy(
        update={
            "command": (sys.executable, "-c", code),
            "input": input_ref,
            "dependencies": (dependency,),
        }
    )
    runner = StageRunner(layout)
    result = runner.submit(launch)
    ref = ArtifactRef.model_validate(result["launch"])
    assert wait_exit(runner, ref)["state"] == "succeeded"
    directory = stage_directory(layout, launch)
    receipt = read_document(
        layout, annotation_reference(layout, directory / "exit.json"), StageExit
    )
    environment = json.loads(layout.artifact_path(receipt.stdout).read_text())
    assert environment["CUDA_VISIBLE_DEVICES"] == ""
    assert environment["OMP_NUM_THREADS"] == "1"
    assert all(
        environment[k].startswith(str(layout.root / "cache/runtime"))
        for k in ("TMPDIR", "TORCH_HOME", "CUDA_CACHE_PATH")
    )
    before = (directory / "exit.json").read_bytes()
    assert StageRunner(layout).submit(launch)["state"] == "succeeded"
    assert (directory / "exit.json").read_bytes() == before
    assert manager.sample().gpu_charged_seconds == 0
    retained = {
        reference
        for record in manager.storage.catalog.snapshot().protections
        for reference in record.references
    }
    assert {ref, input_ref, dependency} <= retained


def test_watchdog_emergency_terminates_the_stage_child(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, manager, launch = setup
    original = subprocess.Popen

    def with_emergency(command: list[str], **kwargs: Any) -> Any:
        if command[1:3] == ["-m", "src.tasks.base.annotation.execution"]:
            injected = (
                "import runpy; from src.tasks.base.annotation.resources import ResourceManager, BudgetStopped\n"
                "def emergency(self): raise BudgetStopped('synthetic observed host space emergency')\n"
                "ResourceManager.watch = emergency\n"
                "runpy.run_module('src.tasks.base.annotation.execution', run_name='__main__')\n"
            )
            command = [command[0], "-c", injected, *command[3:]]
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", with_emergency)
    launch = launch.model_copy(
        update={
            "command": (sys.executable, "-c", "import time; time.sleep(60)"),
            "timeout_seconds": 90.0,
        }
    )
    runner = StageRunner(layout)
    result = runner.submit(launch)
    ref = ArtifactRef.model_validate(result["launch"])
    state = wait_exit(runner, ref)
    assert state["state"] == "failed"
    directory = stage_directory(layout, launch)
    receipt = read_document(
        layout, annotation_reference(layout, directory / "exit.json"), StageExit
    )
    assert "synthetic observed host space emergency" in receipt.reason
    assert receipt.elapsed_seconds < 15
    from src.tasks.base.annotation.workers.processes import ProcessIdentity

    owner = ProcessIdentity.from_document(
        json.loads((directory / "owner.json").read_text())
    )
    assert not owned_members(owner)
    assert manager.sample().active_by_stage == {}


def test_timeout_reaps_all_operation_descendants(setup: tuple) -> None:
    layout, manager, launch = setup
    script = "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);time.sleep(60)"
    launch = launch.model_copy(
        update={"command": (sys.executable, "-c", script), "timeout_seconds": 0.3}
    )
    runner = StageRunner(layout)
    ref = ArtifactRef.model_validate(runner.submit(launch)["launch"])
    assert wait_exit(runner, ref)["state"] == "timed_out"
    assert manager.sample().active_by_stage == {}
    assert runner.submit(launch)["state"] == "timed_out"


def test_stage_capacity_and_missing_receipt_are_explicit(setup: tuple) -> None:
    layout, manager, launch = setup
    marker = layout.repository / "operation.pid"
    code = "import os,sys,time;from pathlib import Path;p=Path(sys.argv[1]);t=p.with_suffix('.pending');t.write_text(str(os.getpid()));t.replace(p);time.sleep(60)"
    launch = launch.model_copy(
        update={"command": (sys.executable, "-c", code, str(marker))}
    )
    runner = StageRunner(layout)
    first = ArtifactRef.model_validate(runner.submit(launch)["launch"])
    second = launch.model_copy(
        update={"resource": launch.resource.model_copy(update={"request_id": "second"})}
    )
    with pytest.raises(CapacityUnavailable):
        runner.submit(second)
    process = runner.children[first.digest]
    snap = process_snapshot(process.pid)
    assert snap is not None
    from src.tasks.base.annotation.workers.processes import signal_owned

    try:
        # owner.json precedes Popen: wait for the operation itself to acknowledge
        # startup so the kill snapshot cannot miss a concurrently spawned child.
        wait_for(marker.exists)
        operation = process_snapshot(int(marker.read_text()))
        assert operation is not None and operation[0] in owned_members(snap[0])
    finally:
        signal_owned(snap[0], signal.SIGKILL)
        process.wait(timeout=5)
    # wait() reaps only the supervisor, not its separately killed child.
    wait_for(lambda: not owned_members(snap[0]))
    assert wait_exit(runner, first)["state"] == "failed"
    assert StageRunner(layout).status(first)["state"] == "interrupted"
    assert manager.sample().gpu_charged_seconds == 0


def test_gpu_stage_requires_queue_and_keeps_queue_process_group(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A synthetic GPU reservation: no CUDA import, inference or training occurs here.
    layout, manager, launch = setup
    config = queue_config(layout)
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    with pytest.raises(ValueError, match="job identity"):
        queue_owner(layout, config)
    launch = launch.model_copy(
        update={
            "queue": config,
            "resource": launch.resource.model_copy(
                update={"stage": "gpu", "gpu_seconds": 30.0}
            ),
            "command": (
                sys.executable,
                "-c",
                "import os,json;print(json.dumps({'pgid':os.getpgrp(),'sid':os.getsid(0)}))",
            ),
        }
    )
    ref = write_document(
        layout, stage_directory(layout, launch) / "launch.json", launch
    )
    manager.submit(launch.resource, inputs=(ref, *references(launch)))
    repro = Path(config.directory) / "repro/synthetic"
    repro.mkdir(parents=True)
    (repro / "run.json").write_text(
        json.dumps({"provider": "codex", "session": config.session, "resource": "all"})
    )
    environment = {
        **os.environ,
        "TENNIS_RUN_ID": "synthetic",
        "TENNIS_REPRO_DIR": str(repro),
        "TENNIS_GPU_RESOURCE": "all",
    }
    command = [
        sys.executable,
        "-m",
        "src.tasks.base.annotation.execution",
        "--launch",
        str(layout.artifact_path(ref)),
        "--sha256",
        ref.digest,
        "--queued",
        "--test-root",
        str(layout.root),
    ]
    wrapper = "import subprocess,sys;sys.exit(subprocess.call(sys.argv[1:]))"
    owner = subprocess.Popen(
        [sys.executable, "-c", wrapper, *command],
        env=environment,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = owner.communicate(timeout=15)
    assert owner.returncode == 0, (stdout, stderr)
    assert StageRunner(layout).status(ref)["state"] == "succeeded"
    receipt = read_document(
        layout,
        annotation_reference(layout, stage_directory(layout, launch) / "exit.json"),
        StageExit,
    )
    identity = json.loads(layout.artifact_path(receipt.stdout).read_text())
    assert identity == {"pgid": owner.pid, "sid": owner.pid}
    assert 0 < manager.sample().gpu_charged_seconds < 30
