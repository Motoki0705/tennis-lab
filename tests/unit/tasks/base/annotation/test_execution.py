from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    write_asset,
)
from src.tasks.base.annotation.execution.queue import (
    queue_state,
)
from src.tasks.base.annotation.execution.runner import (
    StageRunner,
)
from tests.support.tasks.annotation_execution import setup as setup
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.base.annotation.execution_inputs import registered_queue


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
