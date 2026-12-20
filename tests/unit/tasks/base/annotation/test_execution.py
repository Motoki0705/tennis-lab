from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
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
    QueueConfiguration,
    StageExit,
    StageLaunch,
)
from src.tasks.base.annotation.execution.queue import (
    enqueue,
    queue_state,
    validate_queue,
)
from src.tasks.base.annotation.execution.runner import (
    StageRunner,
    stage_directory,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import RETENTION_NS
from tests.support.tasks.annotation_execution import queue_config
from tests.support.tasks.annotation_execution import setup as setup
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)


def test_queue_wait_protects_launch_and_explicit_input_dependencies(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, manager, launch = setup
    input_ref = write_asset(
        layout, layout.path("campaigns", "operation-input"), b"input"
    )
    dependency = write_asset(layout, layout.path("campaigns", "input-media"), b"media")
    launch = launch.model_copy(
        update={
            "queue": queue_config(layout),
            "resource": launch.resource.model_copy(
                update={"stage": "gpu", "gpu_seconds": 30.0}
            ),
            "input": input_ref,
            "dependencies": (dependency,),
        }
    )

    def queued(
        layout: AnnotationLayout,
        config: QueueConfiguration,
        reference: ArtifactRef,
        code: Path,
    ) -> str:
        assert manager._row(launch.resource)["state"] == "pending"
        protections = manager.storage.catalog.snapshot().protections
        retained = {ref for record in protections for ref in record.references}
        assert {reference, input_ref, dependency, manager.scope.baseline} <= retained
        assert not any(
            record.protection_id.startswith("resource-attempt-v1-")
            for record in protections
        )
        return "fixture.job"

    monkeypatch.setattr("src.tasks.base.annotation.execution.runner.enqueue", queued)
    result = StageRunner(layout).submit(launch)
    assert result["state"] == "queued"
    before = manager.storage.catalog.snapshot().digest
    assert StageRunner(layout).submit(launch) == result
    assert manager.storage.catalog.snapshot().digest == before


def test_missing_explicit_dependency_rejects_stage_before_admission(
    setup: tuple,
) -> None:
    layout, manager, launch = setup
    dependency = write_asset(layout, layout.path("campaigns", "input-media"), b"media")
    layout.artifact_path(dependency).unlink()
    launch = launch.model_copy(update={"dependencies": (dependency,)})
    with pytest.raises(ValueError, match="artifact missing"):
        StageRunner(layout).submit(launch)
    with pytest.raises(ValueError, match="missing"):
        manager._row(launch.resource)


def test_queue_registration_is_pinned_and_idempotent(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _manager, launch = setup
    config = queue_config(layout)
    ref = write_document(
        layout, stage_directory(layout, launch) / "launch.json", launch
    )
    calls: list[list[str]] = []

    def register(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        assert command[command.index("--resource") + 1] == "all"
        assert command[command.index("--session") + 1] == config.session
        assert kwargs["cwd"] == PROJECT_ROOT
        key = command[command.index("--idempotency-key") + 1]
        receipt = (
            Path(config.directory)
            / "control/registrations"
            / (hashlib.sha256(key.encode()).hexdigest() + ".receipt")
        )
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text("a" * 64 + " synthetic.job\n")
        pending = Path(config.directory) / "jobs/synthetic.job"
        pending.parent.mkdir(exist_ok=True)
        pending.write_text("fixture")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        "src.tasks.base.annotation.execution.queue.subprocess.run", register
    )
    assert enqueue(layout, config, ref, PROJECT_ROOT) == "synthetic.job"
    assert enqueue(layout, config, ref, PROJECT_ROOT) == "synthetic.job"
    assert calls[0] == calls[1]
    assert queue_state(config, ref)["state"] == "queued"
    Path(config.script).write_text("changed --idempotency-key")
    with pytest.raises(ValueError, match="changed"):
        validate_queue(layout, config)


@pytest.mark.parametrize("registered_before_loss", [False, True])
def test_stage_retry_recovers_lost_queue_registration_response(
    setup: tuple, monkeypatch: pytest.MonkeyPatch, registered_before_loss: bool
) -> None:
    layout, manager, launch = setup
    config = queue_config(layout)
    launch = launch.model_copy(
        update={
            "queue": config,
            "resource": launch.resource.model_copy(
                update={"stage": "gpu", "gpu_seconds": 30.0}
            ),
        }
    )
    calls: list[list[str]] = []
    queue = Path(config.directory)
    run = subprocess.run

    def register(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if command[:2] != ["bash", config.script]:
            return run(command, **kwargs)
        calls.append(command)
        first = len(calls) == 1
        if not first or registered_before_loss:
            key = command[command.index("--idempotency-key") + 1]
            receipt = queue / "control/registrations" / (
                hashlib.sha256(key.encode()).hexdigest() + ".receipt"
            )
            if not receipt.exists():
                receipt.parent.mkdir(parents=True, exist_ok=True)
                receipt.write_text("a" * 64 + " recovered.job\n")
                pending = queue / "jobs/recovered.job"
                pending.parent.mkdir(exist_ok=True)
                pending.write_text("fixture")
        if first:
            raise subprocess.CalledProcessError(1, command, stderr="response lost")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        "src.tasks.base.annotation.execution.queue.subprocess.run", register
    )
    with pytest.raises(subprocess.CalledProcessError):
        StageRunner(layout).submit(launch)
    ref = annotation_reference(layout, stage_directory(layout, launch) / "launch.json")
    expected = "queued" if registered_before_loss else "pending"
    assert StageRunner(layout).status(ref)["state"] == expected
    pinned = manager.storage.catalog.snapshot().digest
    result = StageRunner(layout).submit(launch)
    assert result["state"] == "queued"
    assert result["queue_job"] == "recovered.job"
    assert ArtifactRef.model_validate(result["launch"]) == ref
    assert manager.storage.catalog.snapshot().digest == pinned
    assert calls[0] == calls[1]
    assert len(tuple((queue / "control/registrations").iterdir())) == 1
    assert len(tuple((queue / "jobs").iterdir())) == 1


def registered_queue(
    layout: AnnotationLayout, launch: StageLaunch
) -> tuple[QueueConfiguration, ArtifactRef]:
    config = queue_config(layout)
    ref = write_document(
        layout, stage_directory(layout, launch) / "launch.json", launch
    )
    queue = Path(config.directory)
    registration = (
        queue
        / "control/registrations"
        / (
            hashlib.sha256(("annotation-stage:" + ref.digest).encode()).hexdigest()
            + ".receipt"
        )
    )
    registration.parent.mkdir(parents=True)
    registration.write_text("a" * 64 + " moving.job\n")
    for state in ("jobs", "running", "done", "failed", "cancelled"):
        (queue / state).mkdir()
    return config, ref


@pytest.mark.parametrize("state", ["done", "failed", "cancelled"])
def test_expired_queue_does_not_claim_stage_success_without_receipt(setup: tuple, state: str) -> None:
    layout, _manager, launch = setup
    config, ref = registered_queue(layout, launch)
    path = Path(config.directory) / "control/completions/moving.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(version=1, job="moving.job", state=state,
                                   finished_at_ns=1, retention_started_at_ns=1,
                                   time_source="recorded", expired_at_ns=RETENTION_NS + 2)))
    result = queue_state(config, ref)
    assert result["state"] == ("cancelled" if state == "cancelled" else "failed")
    assert result["history"] == "expired"
    assert "did not publish completion" in result["reason"]


@pytest.mark.parametrize(
    ("transitions", "expected"),
    [
        ([("jobs", "running")], "running"),
        ([("running", "jobs")], "running"),
        ([("jobs", "running"), ("running", "done")], "failed"),
    ],
)
def test_queue_state_reconciles_job_moves_during_observation(
    setup: tuple,
    monkeypatch: pytest.MonkeyPatch,
    transitions: list[tuple[str, str]],
    expected: str,
) -> None:
    layout, _manager, launch = setup
    config, ref = registered_queue(layout, launch)
    queue = Path(config.directory)
    (queue / transitions[0][0] / "moving.job").write_text("fixture; never executed")
    real_exists = Path.exists
    moves: list[str] = []

    def move_after_observation(path: Path) -> bool:
        exists = real_exists(path)
        # Model the worker's atomic renames immediately after a positive stat.
        if exists and len(moves) < len(transitions):
            source, target = transitions[len(moves)]
            if path == queue / source / "moving.job":
                path.rename(queue / target / "moving.job")
                moves.append(target)
        return exists

    monkeypatch.setattr(Path, "exists", move_after_observation)
    result = queue_state(config, ref)
    assert moves == [target for _source, target in transitions]
    assert result["state"] == expected
    if expected == "failed":
        assert "queue is done" in result["reason"]
    else:
        # A single observation may precede the rename; it remains nonterminal.
        current = "queued" if transitions[-1][1] == "jobs" else "running"
        assert queue_state(config, ref)["state"] == current


def test_queue_state_reports_continuous_moves_as_unfinished(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _manager, launch = setup
    config, ref = registered_queue(layout, launch)
    queue = Path(config.directory)
    (queue / "jobs/moving.job").write_text("fixture; never executed")
    real_exists = Path.exists

    def move_on_every_observation(path: Path) -> bool:
        exists = real_exists(path)
        if exists and path in (queue / "jobs/moving.job", queue / "running/moving.job"):
            target = "running" if path.parent.name == "jobs" else "jobs"
            path.rename(queue / target / path.name)
        return exists

    monkeypatch.setattr(Path, "exists", move_on_every_observation)
    result = queue_state(config, ref)
    assert result["state"] == "unfinished"
    assert "no unique lifecycle state" in result["reason"]


@pytest.mark.parametrize("states", [(), ("jobs", "running")])
def test_queue_state_does_not_hide_stable_inconsistency(
    setup: tuple, states: tuple[str, ...]
) -> None:
    layout, _manager, launch = setup
    config, ref = registered_queue(layout, launch)
    for state in states:
        (Path(config.directory) / state / "moving.job").write_text("fixture")
    result = queue_state(config, ref)
    assert result["state"] == "unfinished"
    assert "inspect queue if this persists" in result["reason"]


def test_stage_status_collects_receipt_published_after_initial_check(
    setup: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _manager, launch = setup
    directory = stage_directory(layout, launch)
    ref = write_document(layout, directory / "launch.json", launch)
    stdout = write_asset(layout, directory / "stdout.log", b"completed")
    stderr = write_asset(layout, directory / "stderr.log", b"")
    receipt = StageExit(
        launch=ref,
        status="succeeded",
        exit_code=0,
        started_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:00:01Z",
        elapsed_seconds=1.0,
        stdout=stdout,
        stderr=stderr,
        reason=None,
    )
    from src.tasks.base.annotation.execution import runner

    real_lock = runner.artifact_lock
    published = False

    @contextmanager
    def finish_before_lock(
        root: AnnotationLayout, name: str, *, blocking: bool = True
    ) -> Iterator[int]:
        nonlocal published
        if name == runner.stage_lock(launch) and not published:
            published = True
            write_document(layout, directory / "exit.json", receipt)
        with real_lock(root, name, blocking=blocking) as descriptor:
            yield descriptor

    monkeypatch.setattr(runner, "artifact_lock", finish_before_lock)
    state = StageRunner(layout).status(ref)
    assert published
    assert state["state"] == "succeeded"
    assert (
        read_document(layout, ArtifactRef.model_validate(state["exit"]), StageExit)
        == receipt
    )
    with real_lock(layout, runner.stage_lock(launch)):
        assert StageRunner(layout).status(ref)["state"] == "draining"
    assert StageRunner(layout).status(ref)["state"] == "succeeded"

    def forbid_launch(*args: object, **kwargs: object) -> None:
        pytest.fail("a completed stage must not start a new supervisor")

    monkeypatch.setattr(runner.subprocess, "Popen", forbid_launch)
    assert StageRunner(layout).submit(launch) == state
    changed = launch.model_copy(update={"timeout_seconds": launch.timeout_seconds + 1})
    with pytest.raises(ValueError, match="different launch"):
        StageRunner(layout).submit(changed)
