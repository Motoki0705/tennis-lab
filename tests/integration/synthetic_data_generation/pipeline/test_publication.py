from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from src.synthetic_data_generation.pipeline import (
    StageName,
)
from src.synthetic_data_generation.pipeline.publication import (
    AtomicPublicationUnavailableError,
    StagePublisher,
    _renameat2,
)
from tests.support.synthetic_data_generation.pipeline.publication_fixtures import (
    _registry,
    _workspace,
    _write_inventory,
)

_RENAME_EXCHANGE = 2


def _snapshot_from_directory_fd(owner: Path) -> tuple[str, str, str]:
    descriptor = os.open(owner, os.O_RDONLY | os.O_DIRECTORY)
    try:
        values: list[str] = []
        for name in ("dataset.json", "samples/payload.txt", "diagnostics/payload.txt"):
            file_descriptor = os.open(name, os.O_RDONLY, dir_fd=descriptor)
            try:
                values.append(os.read(file_descriptor, 64).decode())
            finally:
                os.close(file_descriptor)
        return values[0], values[1], values[2]
    finally:
        os.close(descriptor)


def test_publish_uses_external_transaction_root_and_fixed_owner_reruns(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    publisher = StagePublisher(workspace, definition)
    first_staging = publisher.prepare()
    _write_inventory(first_staging, "first")

    first = publisher.publish()

    assert first.owner_path == publisher.owner
    assert not first.replaced_existing
    assert first_staging == workspace.transaction_root / "court_dataset/snapshot"
    assert not first_staging.is_relative_to(publisher.owner)
    assert _snapshot_from_directory_fd(publisher.owner) == ("first",) * 3

    second_staging = publisher.prepare()
    _write_inventory(second_staging, "second")
    second = publisher.publish()

    assert second.replaced_existing
    assert publisher.owner == workspace.root / "datasets/court"
    assert _snapshot_from_directory_fd(publisher.owner) == ("second",) * 3
    assert not workspace.transaction_root.exists()
    assert publisher.owner.relative_to(workspace.root) == Path("datasets/court")


def test_exchange_observers_see_only_one_complete_owner_snapshot(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    initial = StagePublisher(workspace, definition)
    staging = initial.prepare()
    _write_inventory(staging, "old")
    initial.publish()

    exchange_started = threading.Event()
    allow_exchange = threading.Event()

    def delayed_exchange(source: Path, destination: Path, flags: int) -> None:
        if flags == _RENAME_EXCHANGE:
            exchange_started.set()
            assert allow_exchange.wait(timeout=120)
        _renameat2(source, destination, flags=flags)

    publisher = StagePublisher(
        workspace,
        definition,
        rename_operation=delayed_exchange,
    )
    staging = publisher.prepare()
    _write_inventory(staging, "new")
    errors: list[BaseException] = []

    def publish() -> None:
        try:
            publisher.publish()
        except BaseException as error:  # pragma: no cover - diagnostic capture
            errors.append(error)

    thread = threading.Thread(target=publish)
    thread.start()
    assert exchange_started.wait(timeout=120)
    observations = {_snapshot_from_directory_fd(publisher.owner)}
    allow_exchange.set()
    while thread.is_alive():
        observations.add(_snapshot_from_directory_fd(publisher.owner))
    thread.join(timeout=120)
    observations.add(_snapshot_from_directory_fd(publisher.owner))

    assert not errors
    assert observations <= {("old",) * 3, ("new",) * 3}
    assert ("old",) * 3 in observations
    assert ("new",) * 3 in observations


def test_publish_removes_stale_entries_with_the_old_snapshot(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    publisher = StagePublisher(workspace, definition)
    publisher.owner.mkdir(parents=True)
    _write_inventory(publisher.owner, "old")
    stale = publisher.owner / "legacy-chunks"
    stale.mkdir()
    (stale / "stale.json").write_text("stale", encoding="utf-8")
    staging = publisher.prepare()
    _write_inventory(staging, "current")

    publisher.publish()

    assert not stale.exists()
    assert _snapshot_from_directory_fd(publisher.owner) == ("current",) * 3


def test_recovery_after_interrupted_exchange_keeps_a_complete_new_owner(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    initial = StagePublisher(workspace, definition)
    staging = initial.prepare()
    _write_inventory(staging, "old")
    initial.publish()

    def exchange_then_interrupt(source: Path, destination: Path, flags: int) -> None:
        _renameat2(source, destination, flags=flags)
        if flags == _RENAME_EXCHANGE:
            raise KeyboardInterrupt("simulated process interruption")

    interrupted = StagePublisher(
        workspace,
        definition,
        rename_operation=exchange_then_interrupt,
    )
    staging = interrupted.prepare()
    _write_inventory(staging, "new")

    with pytest.raises(KeyboardInterrupt, match="simulated"):
        interrupted.publish()

    assert _snapshot_from_directory_fd(interrupted.owner) == ("new",) * 3
    assert interrupted.transaction.exists()

    StagePublisher(workspace, definition).recover_interrupted_publication()

    assert _snapshot_from_directory_fd(interrupted.owner) == ("new",) * 3
    assert not workspace.transaction_root.exists()


def test_publish_fails_closed_when_atomic_exchange_authority_is_unavailable(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    definition = _registry().definition(StageName.COURT_DATASET)
    initial = StagePublisher(workspace, definition)
    staging = initial.prepare()
    _write_inventory(staging, "old")
    initial.publish()

    flags_seen: list[int] = []

    def unavailable(source: Path, destination: Path, flags: int) -> None:
        flags_seen.append(flags)
        raise AtomicPublicationUnavailableError("exchange unavailable")

    publisher = StagePublisher(
        workspace,
        definition,
        rename_operation=unavailable,
    )
    staging = publisher.prepare()
    _write_inventory(staging, "new")

    with pytest.raises(AtomicPublicationUnavailableError, match="unavailable"):
        publisher.publish()
    publisher.abandon()

    assert flags_seen == [_RENAME_EXCHANGE]
    assert _snapshot_from_directory_fd(publisher.owner) == ("old",) * 3
    assert not workspace.transaction_root.exists()
