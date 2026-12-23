from __future__ import annotations

import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    artifact_lock,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.resources import (
    CapacityUnavailable,
)
from tests.support.tasks.annotation_resources import (
    attempt_is_protected,
    make_plan,
    manager,
    request,
    retained,
)
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)

_CHILD = r"""
import json, os, pathlib, subprocess, sys, time
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.resources import ResourceManager, ResourceRequest
from src.tasks.base.annotation.workers.processes import capture_supervisor
root, ref, req, fd, mode = sys.argv[1:]
manager = ResourceManager(AnnotationLayout.testing(pathlib.Path(root)), ArtifactRef.model_validate_json(ref))
request = ResourceRequest.model_validate_json(req)
owner = capture_supervisor(os.getpid())
if mode == "coordinated":
    # Cross a binary exponent boundary: (254.1 + 2.5) - 254.1 != 2.5.
    time.monotonic = lambda: 254.1
manager.attach(request, int(fd), owner)
pathlib.Path(root, "attached").write_text(str(os.getpid()))
if mode == "orphan":
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    os._exit(0)
assert sys.stdin.read(1) == "f"
completed_at = manager._row(request)["started"] + 2.5
time.monotonic = lambda: completed_at
manager.finish(request, reason="fixture completed")
if mode == "draining":
    os.close(int(fd))
    pathlib.Path(root, "finished").write_text("lease released; process remains")
    while not pathlib.Path(root, "may_exit").exists():
        time.sleep(.02)
"""


@pytest.mark.parametrize("mode", ["normal", "orphan", "draining"])
def test_inherited_lease_and_orphan_recovery_charge_gpu_conservatively(
    tmp_path: Path, mode: str
) -> None:
    # Synthetic GPU lease with pipe synchronization and an injected clock.
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan)
    item = request(layout, plan, "gpu-op", stage="gpu", gpu=5.0)
    with guard.lease(item) as fd:
        assert attempt_is_protected(guard, item)
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _CHILD,
                str(layout.root),
                guard.reference.model_dump_json(),
                item.model_dump_json(),
                str(fd),
                mode,
            ],
            stdin=subprocess.PIPE,
            pass_fds=(fd,),
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 120
        while not (layout.root / "attached").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (layout.root / "attached").exists()
        assert guard.sample().active_by_stage == {"gpu": 1}
        if mode != "orphan":
            assert child.stdin is not None
            child.stdin.write(b"f")
            child.stdin.flush()
        if mode == "draining":
            deadline = time.monotonic() + 120
            while (
                not (layout.root / "finished").exists() and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert (layout.root / "finished").exists()
            assert guard.sample().active_by_stage == {"gpu": 1}
            assert guard._row(item)["state"] == "draining"
            assert attempt_is_protected(guard, item)
            (layout.root / "may_exit").touch()
        child.wait(timeout=120)
        if mode == "orphan":
            assert guard.sample().active_by_stage == {"gpu": 1}
            assert attempt_is_protected(guard, item)
        deadline = time.monotonic() + 120
        while guard.sample().active_by_stage and time.monotonic() < deadline:
            time.sleep(0.02)
        sample = guard.sample()
        assert sample.active_by_stage == {}
        assert not attempt_is_protected(guard, item)
        assert item.plan in retained(guard)
        assert sample.gpu_charged_seconds == pytest.approx(
            5 if mode == "orphan" else 2.5, rel=0, abs=1e-9
        )
        # A new campaign inherits consumed time from this same budget scope.
        next_plan = make_plan(layout, "next")
        too_much = request(layout, next_plan, "next", stage="gpu", gpu=100.0)
        with pytest.raises(CapacityUnavailable, match="GPU"), guard.lease(too_much):
            pytest.fail("a new campaign reset cumulative GPU usage")
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGKILL)
        child.wait(timeout=120)
        if child.stdin is not None:
            child.stdin.close()


@pytest.mark.parametrize("stage", ["gpu", "decode"])
def test_recovery_preserves_finish_record_written_before_lease_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan)
    item = request(
        layout, plan, "finishing", stage=stage, gpu=100.0 if stage == "gpu" else 0.0
    )
    with guard.lease(item) as fd:
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _CHILD,
                str(layout.root),
                guard.reference.model_dump_json(),
                item.model_dump_json(),
                str(fd),
                "coordinated",
            ],
            stdin=subprocess.PIPE,
            pass_fds=(fd,),
            start_new_session=True,
        )
    expected_charge = pytest.approx(2.5 if stage == "gpu" else 0.0, rel=0, abs=1e-9)

    @contextmanager
    def finish_before_lock(layout, name, *, blocking=True):
        if name == guard.lock_name(item):
            assert guard._row(item)["state"] == "running"
            assert child.stdin is not None
            child.stdin.write(b"f")
            child.stdin.flush()
            assert child.wait(timeout=120) == 0
            finished = guard._row(item)
            assert finished["state"] == "draining"
            assert finished["charged"] == expected_charge
        with artifact_lock(layout, name, blocking=blocking) as descriptor:
            yield descriptor

    try:
        deadline = time.monotonic() + 120
        while not (layout.root / "attached").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (layout.root / "attached").exists()
        assert guard._row(item)["state"] == "running"
        with monkeypatch.context() as patch:
            patch.setattr(
                "src.tasks.base.annotation.resources.scheduler.artifact_lock",
                finish_before_lock,
            )
            sample = guard.sample()
        row = guard._row(item)
        assert row["state"] == "complete"
        assert row["charged"] == expected_charge
        assert row["charge_kind"] == "measured_wall_seconds"
        assert row["reason"] == "fixture completed"
        assert sample.active_by_stage == {}
        assert sample.gpu_charged_seconds == expected_charge
        assert sample.stopped_reason is None
        assert guard.sample().gpu_charged_seconds == expected_charge
        next_item = request(layout, plan, "next-gpu", stage="gpu", gpu=50.0)
        with guard.lease(next_item):
            assert guard._row(next_item)["state"] == "running"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=120)
        if child.stdin is not None:
            child.stdin.close()
