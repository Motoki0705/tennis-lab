from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
    StageLaunch,
)
from src.tasks.base.annotation.execution.queue import (
    enqueue,
    queue_state,
)
from src.tasks.base.annotation.execution.runner import (
    StageRunner,
    stage_directory,
    stage_lock,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    file_digest,
)
from src.tasks.base.annotation.reproducibility import require_frozen_code
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import RETENTION_NS
from tests.support.d_capacity import PROBE_PATH
from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.tasks.annotation_execution import queue_config, wait_exit, wait_for
from tests.support.tasks.annotation_execution import setup as setup


@pytest.fixture
def live_queue_config(
    setup: tuple, monkeypatch: pytest.MonkeyPatch, fake_d_drive: Path
) -> QueueConfiguration:
    layout, _manager, _launch = setup
    config = queue_config(layout)
    script = Path(config.script)
    subprocess.run(
        [
            "bash",
            str(PROJECT_ROOT / "scripts/github_actions/install_queue_bundle.sh"),
            str(script.parent),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    # Keep the real repro capture, but do not scan the developer checkout on
    # every job before the resource-wait assertions can start.
    repro_source = layout.repository / "repro-source"
    subprocess.run(["git", "init", "-q", str(repro_source)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
        cwd=repro_source,
        check=True,
    )
    # Every namespace, including the system-lock probe, belongs to this test.
    monkeypatch.setenv("PYTHONPATH", PROBE_PATH, prepend=os.pathsep)
    monkeypatch.delenv("TRAINING_QUEUE_CAPACITY_STATUS_FILE", raising=False)
    for name in tuple(os.environ):
        if name.startswith("TRAINING_QUEUE_TEST_"):
            monkeypatch.delenv(name)
    for name, value in {
        "TRAINING_QUEUE_DIR": config.directory,
        "TRAINING_QUEUE_LOCK_FILE": str(layout.repository / "gpu.lock"),
        "TRAINING_QUEUE_SYSTEM_LOCK_FILE": str(layout.repository / "system.lock"),
        "TRAINING_QUEUE_TEST_TERM_GRACE_SECONDS": "1",
        "GIT_CEILING_DIRECTORIES": str(PROJECT_ROOT),
        "GIT_DIR": str(repro_source / ".git"),
        "GIT_WORK_TREE": str(repro_source),
        "CUDA_VISIBLE_DEVICES": "",
    }.items():
        monkeypatch.setenv(name, value)
    binaries = layout.repository / "bin"
    binaries.mkdir()
    telemetry = binaries / "nvidia-smi"
    telemetry.write_text(
        "#!/bin/sh\necho 'synthetic test: no GPU telemetry' >&2\nexit 1\n"
    )
    telemetry.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    return config.model_copy(update={"script_digest": file_digest(script)})


@contextmanager
def running_queue(
    layout: AnnotationLayout, config: QueueConfiguration
) -> Iterator[None]:
    with (layout.repository / "worker.log").open("wb") as log:
        worker = subprocess.Popen(
            ["bash", config.script, "serve", "--idle-timeout", "30"],
            cwd=layout.repository,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            wait_for(lambda: (Path(config.directory) / "worker.pid").exists())
            yield
        finally:
            worker.terminate()
            worker.wait(timeout=15)


def gpu_launch(launch: StageLaunch, config: QueueConfiguration) -> StageLaunch:
    return launch.model_copy(
        update={
            "queue": config,
            "resource": launch.resource.model_copy(
                update={"stage": "gpu", "gpu_seconds": 30.0}
            ),
        }
    )


@pytest.mark.parametrize("capacity", ["pss", "storage"])
def test_queued_capacity_wait_reuses_unexecuted_request(
    setup: tuple,
    monkeypatch: pytest.MonkeyPatch,
    capacity: str,
    live_queue_config: QueueConfiguration,
) -> None:
    layout, manager, launch = setup
    config = live_queue_config
    reservation = launch.resource.model_copy(
        update={
            "request_id": "reservation",
            "pss_bytes": 1_500_000_000 if capacity == "pss" else 100_000_000,
            "storage_bytes": 70_000_000 if capacity == "storage" else 100_000,
        }
    )
    launch = gpu_launch(launch, config)
    launch = launch.model_copy(
        update={
            "resource": launch.resource.model_copy(
                update={
                    "pss_bytes": 1_000_000_000 if capacity == "pss" else 100_000_000,
                    "storage_bytes": 40_000_000 if capacity == "storage" else 100_000,
                }
            )
        }
    )
    runner = StageRunner(layout)
    with ExitStack() as reservations:
        reservations.enter_context(manager.lease(reservation))
        result = runner.submit(launch)
        ref = ArtifactRef.model_validate(result["launch"])
        job = result["queue_job"]
        with running_queue(layout, config):
            wait_for(
                lambda: (
                    runner.status(ref)["state"] == "failed"
                    or "reservations do not fit"
                    in (runner.status(ref).get("reason") or "")
                )
            )
            state = runner.status(ref)
            assert state["state"] == "waiting", state
            assert "reservations do not fit" in state["reason"]
            assert not (stage_directory(layout, launch) / "owner.json").exists()
            assert not (stage_directory(layout, launch) / "exit.json").exists()
            assert (Path(config.directory) / "running" / job).exists()
            reservations.close()
            assert wait_exit(runner, ref)["state"] == "succeeded"
            wait_for(lambda: (Path(config.directory) / "done" / job).exists())
            assert runner.submit(launch)["state"] == "succeeded"
    assert (
        len(list((Path(config.directory) / "control/registrations").glob("*.receipt")))
        == 1
    )
    assert not list((Path(config.directory) / "failed").glob("*.job"))
    assert (stage_directory(layout, launch) / "stdout.log").read_text() == "completed\n"
    completion = Path(config.directory) / "control/completions" / f"{Path(job).stem}.json"
    ended = json.loads(completion.read_text())["finished_at_ns"]
    monkeypatch.setenv("TRAINING_QUEUE_TEST_NOW_NS", str(ended + RETENTION_NS + 1))
    subprocess.run(["bash", config.script, "status"], cwd=layout.repository,
                   check=True, capture_output=True, text=True)
    assert not (Path(config.directory) / "done" / job).exists()
    assert runner.submit(launch)["state"] == "succeeded"
    repro = json.loads(
        (Path(config.directory) / "repro" / Path(job).stem / "run.json").read_text()
    )
    assert repro["repo_root"] == str(layout.repository / "repro-source")
    assert repro["commit"]


@pytest.mark.parametrize("action", ["budget_stop", "resource_cancel", "queue_cancel"])
def test_queued_capacity_wait_does_not_retry_stop_or_cancel(
    setup: tuple, action: str, live_queue_config: QueueConfiguration
) -> None:
    layout, manager, launch = setup
    config = live_queue_config
    reservation = launch.resource.model_copy(
        update={"request_id": "reservation", "storage_bytes": 70_000_000}
    )
    launch = gpu_launch(launch, config)
    launch = launch.model_copy(
        update={
            "resource": launch.resource.model_copy(update={"storage_bytes": 40_000_000})
        }
    )
    runner = StageRunner(layout)
    with manager.lease(reservation):
        result = runner.submit(launch)
        ref = ArtifactRef.model_validate(result["launch"])
        job = result["queue_job"]
        with running_queue(layout, config):
            wait_for(
                lambda: (
                    manager.request_status(launch.resource)
                    == ("pending", "storage reservations do not fit")
                )
            )
            assert runner.status(ref)["state"] == "waiting"
            if action == "budget_stop":
                # Simulate an already-persisted watchdog stop, not the separate
                # admission/watchdog transaction race covered by another issue.
                with manager.registry.transaction() as db:
                    db.execute(
                        "UPDATE resource_scopes SET stop_reason=? WHERE id=?",
                        ("synthetic budget stop", manager.scope.scope_id),
                    )
            elif action == "resource_cancel":
                manager.cancel_pending(launch.resource, reason="synthetic cancellation")
            else:
                subprocess.run(
                    ["bash", config.script, "cancel", job],
                    cwd=layout.repository,
                    check=True,
                    capture_output=True,
                    timeout=10,
                )
            expected = "cancelled" if action == "queue_cancel" else "failed"
            assert wait_exit(runner, ref)["state"] == expected
            assert (Path(config.directory) / expected / job).exists()
            directory = stage_directory(layout, launch)
            assert not (directory / "owner.json").exists()
            assert not (directory / "stdout.log").exists()
            assert not (directory / "exit.json").exists()
            state, reason = manager.request_status(launch.resource)
            if action == "budget_stop":
                assert (state, reason) == ("pending", "synthetic budget stop")
                log = (
                    Path(config.directory) / "logs" / (Path(job).stem + ".log")
                ).read_text()
                assert "BudgetStopped: synthetic budget stop" in log
            elif action == "resource_cancel":
                assert (state, reason) == ("cancelled", "synthetic cancellation")
    assert manager.sample().gpu_charged_seconds == 0


def test_live_queue_waits_for_registration_lock_handoff(
    setup: tuple, monkeypatch: pytest.MonkeyPatch, live_queue_config: QueueConfiguration
) -> None:
    layout, _manager, launch = setup
    config = live_queue_config
    launch = gpu_launch(launch, config)
    runner = StageRunner(layout)
    registered, release = Event(), Event()

    def hold_registration(
        layout: AnnotationLayout,
        config: QueueConfiguration,
        ref: ArtifactRef,
        code_root: Path,
    ) -> str:
        job: str = enqueue(layout, config, ref, code_root)
        registered.set()
        assert release.wait(timeout=15), "registration was not released"
        return job

    monkeypatch.setattr(
        "src.tasks.base.annotation.execution.runner.enqueue", hold_registration
    )
    with running_queue(layout, config), ThreadPoolExecutor(max_workers=1) as pool:
        submitted = pool.submit(runner.submit, launch)
        try:
            assert registered.wait(timeout=10)
            ref = annotation_reference(
                layout, stage_directory(layout, launch) / "launch.json"
            )
            lock = layout.path("cache", "locks", stage_lock(launch) + ".lock")
            inode = lock.stat().st_ino

            def blocked_on_registration() -> bool:
                return any(
                    "-> FLOCK" in line and f":{inode} " in line
                    for line in Path("/proc/locks").read_text().splitlines()
                )

            wait_for(
                lambda: (
                    blocked_on_registration()
                    or queue_state(config, ref)["state"] == "failed"
                )
            )
            assert blocked_on_registration(), queue_state(config, ref)
            assert not (stage_directory(layout, launch) / "owner.json").exists()
        finally:
            release.set()
        result = submitted.result(timeout=10)
        assert wait_exit(runner, ref)["state"] == "succeeded"
        job = result["queue_job"]
        wait_for(lambda: (Path(config.directory) / "done" / job).exists())
        assert runner.submit(launch)["state"] == "succeeded"
    assert (stage_directory(layout, launch) / "stdout.log").read_text() == "completed\n"


def test_frozen_code_rejects_dirty_commit_and_untracked_sources(
    setup: tuple, tmp_path: Path
) -> None:
    layout, _manager, launch = setup
    plan = read_document(layout, launch.resource.plan, CampaignPlan)
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "source.py").write_text("value = 1\n")
    subprocess.run(["git", "add", "source.py"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=root,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    plan = plan.model_copy(
        update={
            "code_commit": commit,
            "code_diff_digest": hashlib.sha256(b"").hexdigest(),
        }
    )
    require_frozen_code(root, plan)
    (root / "extra.py").write_text("unexpected = True\n")
    with pytest.raises(ValueError, match="source checkout"):
        require_frozen_code(root, plan)
    (root / "extra.py").unlink()
    (root / "source.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="source checkout"):
        require_frozen_code(root, plan)
