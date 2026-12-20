from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.annotation.contracts import (
    LocalAnnotationRuntime,
)
from src.tasks.annotation.local_controller import LocalAnnotationController
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from tests.support.tasks.blank_agent import BlankSession


@pytest.fixture
def session(tmp_path: Path) -> BlankSession:
    return BlankSession(tmp_path / "annotation", timeout_seconds=5400)


def controller_for(session: BlankSession) -> LocalAnnotationController:
    runtime = read_document(
        session.layout, session.receipt.runtime, LocalAnnotationRuntime
    )
    return LocalAnnotationController(session.layout, runtime)


def save(session: BlankSession, count: int = 1) -> None:
    annotation = session.store.annotation(session.store.current()[0])
    session.edit(
        tuple(
            row.model_copy(update={"state": "unknown"})
            for row in annotation.frames[:count]
        )
    )


def ended(session: BlankSession, state: str = "timed_out") -> None:
    execution = session.execution().model_copy(
        update={
            "status": state,
            "exit_code": 124 if state == "timed_out" else 1,
            "reason": "synthetic " + state,
        }
    )
    write_document(session.layout, session.directory / "exit.json", execution)
