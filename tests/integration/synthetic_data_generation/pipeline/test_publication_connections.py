"""Atomicity and recovery tests for whole-owner stage publication."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.synthetic_data_generation.pipeline import (
    StageName,
)
from src.synthetic_data_generation.pipeline.publication import (
    StagePublisher,
)
from tests.support.synthetic_data_generation.pipeline.publication_fixtures import (
    _registry,
    _workspace,
    _write_inventory,
)


def _payload(root: Path, name: str) -> str:
    path = root / name
    return (
        (path / "payload.txt").read_text(encoding="utf-8")
        if path.is_dir()
        else path.read_text(encoding="utf-8")
    )


def test_recovery_rejects_transaction_that_lost_prior_owner(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    publisher = StagePublisher(workspace, definition)
    publisher.owner.mkdir(parents=True)
    _write_inventory(publisher.owner, "old")
    staging = publisher.prepare()
    _write_inventory(staging, "new")

    def fail_before_exchange(source: Path, destination: Path, flags: int) -> None:
        raise KeyboardInterrupt

    interrupted = StagePublisher(
        workspace,
        definition,
        rename_operation=fail_before_exchange,
    )
    with pytest.raises(KeyboardInterrupt):
        interrupted.publish()
    for child in publisher.owner.iterdir():
        if child.is_dir():
            for nested in child.iterdir():
                nested.unlink()
            child.rmdir()
        else:
            child.unlink()
    publisher.owner.rmdir()

    with pytest.raises(ValueError, match="lost the prior canonical owner"):
        StagePublisher(workspace, definition).recover_interrupted_publication()
