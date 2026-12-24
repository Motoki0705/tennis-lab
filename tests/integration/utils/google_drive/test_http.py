"""The client over real sockets: many at once, broken, silent, and interrupted."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.utils.google_drive import DriveClient, DriveLogin, connection, local_tree
from tests.support.google_drive import FakeDrive
from tests.support.time_limit import time_limit


@pytest.fixture
def drive() -> FakeDrive:
    return FakeDrive()


@pytest.fixture
def client(
    drive: FakeDrive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[DriveClient]:
    monkeypatch.setattr(connection, "PAUSES", (0.0,))
    with drive.serve() as origin:
        yield DriveClient(DriveLogin.read(drive.login(tmp_path, origin), "gdrive"))


def test_a_folder_arrives_unchanged_there_and_back_although_connections_break(
    client: DriveClient, drive: FakeDrive, tmp_path: Path
) -> None:
    source = tmp_path / "source"
    for number in range(60):
        path = source / f"group-{number % 4}/file-{number}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(os.urandom(number * 5000))
    drive.fail("^PUT /session", "cut", after=20_000, times=5)
    drive.fail("^PUT /session", "lost", times=5)
    drive.fail("alt=media", "cut", after=20_000, times=5)

    sent = client.send(local_tree(source), drive.top.id, {})
    client.fetch(client.tree(sent["group-1/file-1"].parent), tmp_path / "back")

    expected = {n: p.read_bytes() for n, p in local_tree(source).items() if p.is_file()}
    assert drive.files() == expected
    assert {
        f"group-1/{path.name}": path.read_bytes()
        for path in (tmp_path / "back").iterdir()
    } == {name: data for name, data in expected.items() if name.startswith("group-1/")}


def test_a_silent_connection_is_replaced(
    client: DriveClient, drive: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive.put("file", bytes(300_000))
    monkeypatch.setattr(connection, "SILENCE_SECONDS", 0.2)
    drive.fail("in parents", "silent")
    drive.fail("alt=media", "stalled", after=100_000)
    with time_limit(20):
        file = client.tree(drive.top.id)["file"]
        assert client.read(file) == bytes(300_000)


def test_an_interruption_ends_requests_that_wait_for_an_answer(
    client: DriveClient, drive: FakeDrive
) -> None:
    drive.fail("in parents", "silent", times=1000)

    def interrupt() -> None:
        raise KeyboardInterrupt

    with time_limit(10), pytest.raises(KeyboardInterrupt):
        client.connection.each(
            lambda _: client.children([drive.top.id]), range(100), tick=interrupt
        )
