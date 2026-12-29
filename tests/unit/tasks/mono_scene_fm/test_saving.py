"""Sending the files of a run, with a Drive that is out for some of the attempts."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.training import saving
from src.tasks.mono_scene_fm.training.ending import Progress
from src.tasks.mono_scene_fm.training.saving import (
    LAST,
    LOG,
    MANIFEST,
    RECOVERY,
    Saver,
)
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStoreError, LocalArtifactStore


class Drive(LocalArtifactStore):
    """Refuses the attempts whose numbers, from 1, are in ``out``."""

    def __init__(self, root: Path, out: range) -> None:
        super().__init__(root)
        self.out, self.attempts = out, 0
        self.sent: list[str] = []

    def publish_file(self, path: Path) -> None:
        super().publish_file(path)
        self.attempts += 1
        if self.attempts in self.out:
            raise ArtifactStoreError(f"no answer {self.attempts}")
        self.sent.append(path.name)


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    paths = [tmp_path / name for name in ("log", "weights", "manifest")]
    for path in paths:
        path.write_text(path.name)
    return paths


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(saving.time, "sleep", slept.append)
    return slept


def test_a_short_outage_only_delays_the_files(
    files: list[Path], pauses: list[float], tmp_path: Path
) -> None:
    # The second file needs all of its attempts, and the third starts over.
    drive = Drive(tmp_path, range(2, 5))
    assert saving.send_or_warn(drive, files, 2500) is None
    assert drive.sent == ["log", "weights", "manifest"]
    assert pauses == list(saving.PAUSES) and len(pauses) == 3


def test_a_long_outage_leaves_a_warning_and_no_manifest(
    files: list[Path],
    pauses: list[float],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drive = Drive(tmp_path, range(2, 100))
    failure = saving.send_or_warn(drive, files, 2500)
    assert failure is not None and failure["step"] == 2500
    assert failure["error"] == "no answer 5"
    # A manifest without its file would point Drive at other weights.
    assert drive.sent == ["log"] and pauses == list(saving.PAUSES)
    warning = capsys.readouterr().err
    assert "after update 2500 is NOT on Drive" in warning and str(tmp_path) in warning


def test_what_has_to_arrive_ends_in_an_error(
    files: list[Path], pauses: list[float], tmp_path: Path
) -> None:
    with pytest.raises(ArtifactStoreError, match="no answer 4") as error:
        saving.send(Drive(tmp_path, range(1, 100)), files)
    assert str(files[0]) in error.value.__notes__[0]
    assert all(path.exists() for path in files)


def test_a_slow_drive_is_no_stuck_disk(tmp_path: Path, files: list[Path]) -> None:
    """An attempt may take 80 minutes, and no read ends the wait for it earlier."""
    progress = Progress()
    seen: list[float] = []

    class Slow(Drive):
        def publish_file(self, path: Path) -> None:
            progress.beat()  # a read ahead of the training comes to its end
            seen.append(progress.quiet())
            super().publish_file(path)

    slow = Slow(tmp_path, range(2, 3))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(saving, "PAUSES", (0.0,))
        saving.send(slow, files, progress)
    assert len(seen) == 4 and all(-4800 <= quiet < -4790 for quiet in seen)
    assert 0 <= progress.quiet() < 10


def test_only_the_store_may_fail(
    files: list[Path], pauses: list[float], tmp_path: Path
) -> None:
    class Broken(Drive):
        def publish_file(self, path: Path) -> None:
            raise KeyError(path.name)

    with pytest.raises(KeyError):
        saving.send_or_warn(Broken(tmp_path, range(0)), files, 1)
    assert not pauses


class Gate(LocalArtifactStore):
    """Keeps what it gets, once ``open`` is set. ``out`` are steps that it refuses."""

    def __init__(self, root: Path, out: tuple[int, ...] = ()) -> None:
        super().__init__(root)
        self.open, self.asked = threading.Event(), threading.Event()
        self.out = out
        self.got: list[tuple[str, bytes]] = []

    def publish_file(self, path: Path) -> None:
        super().publish_file(path)
        self.asked.set()
        assert self.open.wait(30)
        if path.name == MANIFEST and json.loads(path.read_text())["step"] in self.out:
            raise ArtifactStoreError("no answer")
        self.got.append((str(self.relative_path(path)), path.read_bytes()))

    def steps(self) -> list[int]:
        return [json.loads(x)["step"] for name, x in self.got if name == MANIFEST]


def state_at(step: int, weights: torch.Tensor) -> dict[str, Any]:
    slots = [dict(momentum=weights * 2)]
    return dict(step=step, model=dict(w=weights), optimizer=dict(state=slots))


def on_server(root: Path) -> tuple[int, dict[str, Any]]:
    """As a restart reads it."""
    doc = json.loads((root / MANIFEST).read_text())
    path = root / LAST.parent / doc["file"]
    assert file_sha256(path) == doc["sha256"]
    state = torch.load(path, weights_only=True)
    assert state["step"] == doc["step"]
    return doc["step"], state


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / LAST.parent).mkdir(parents=True)
    (tmp_path / LOG).write_text("row 5\n")
    return tmp_path


def finish(saver: Saver) -> dict[str, Any]:
    ended(saver)
    return saver.news()


def ended(saver: Saver) -> None:
    assert saver._work is not None
    saver._work[0].join(30)


def test_the_updates_go_on_while_a_checkpoint_is_sent(root: Path) -> None:
    """The file is mostly written before the weights change, so this rarely finds out
    that the state was not copied. ``selfcorrect/test_run.py`` and ``test_snapshot.py``
    write it later and do."""
    drive, weights = Gate(root), torch.arange(4.0)
    saver = Saver(drive, [root], 5, None)
    with saver:
        saver.save([state_at(5, weights)], last=False)
        # The next updates change the weights in place, and write to the log.
        weights += 100
        with (root / LOG).open("a") as log:
            log.write("row 6\n")
        assert drive.asked.wait(30)
        # The server has all of it before Drive has anything.
        step, state = on_server(root)
        assert step == 5 and not drive.got and saver.news() == {}
        torch.testing.assert_close(state["model"]["w"], torch.arange(4.0))
        momentum = state["optimizer"]["state"][0]["momentum"]
        torch.testing.assert_close(momentum, 2 * torch.arange(4.0))
        drive.open.set()
        found = finish(saver)
        assert found.keys() == {"checkpoint"} and found["checkpoint"]["step"] == 5
        assert saver.news() == {}  # told once
    names = [name for name, _ in drive.got]
    assert names == [str(LOG), str(RECOVERY[1]), MANIFEST]
    # Drive has the log up to the checkpoint. Nothing of the copy stays on the server.
    assert drive.got[0][1] == b"row 5\n"
    assert not list(root.glob("sending-*")) and not list(root.rglob("*.tmp"))
    assert not saver.unsent and saver.stopped_seconds > 0


def test_the_next_checkpoint_waits_for_the_one_before_it(root: Path) -> None:
    drive = Gate(root)
    with Saver(drive, [root], 5, None) as saver:
        saver.save([state_at(5, torch.zeros(2))], last=False)
        assert drive.asked.wait(30)
        second = threading.Thread(
            target=saver.save,
            args=([state_at(10, torch.ones(2))],),
            kwargs=dict(last=False),
        )
        second.start()
        second.join(0.3)
        assert second.is_alive() and on_server(root)[0] == 5
        assert not (root / RECOVERY[0]).exists()
        drive.open.set()
        second.join(30)
        assert not second.is_alive()
        # The log hears of each of them.
        assert saver.news()["checkpoint"]["step"] == 5
        assert finish(saver)["checkpoint"]["step"] == 10
        # The last one is there when ``save`` returns.
        saver.save([state_at(15, torch.ones(2))], last=False)
        saver.save([state_at(17, torch.ones(2))], last=True)
        assert drive.steps() == [5, 10, 15, 17]
        assert on_server(root)[0] == 17 and (root / LAST).exists()


def test_a_checkpoint_that_drive_does_not_take_is_told(
    root: Path, pauses: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    drive = Gate(root, out=(5, 10))
    drive.open.set()
    with Saver(drive, [root], 5, None) as saver:
        saver.save([state_at(5, torch.zeros(2))], last=False)
        found = finish(saver)
        assert found["checkpoint_not_sent"]["step"] == 5
        assert found["checkpoint_not_sent"]["error"] == "no answer"
        # The second one fails right before the end, when no update can tell it.
        saver.save([state_at(10, torch.zeros(2))], last=False)
        saver.save([state_at(12, torch.zeros(2))], last=True)
    assert [x["step"] for x in saver.unsent] == [5, 10] and drive.steps() == [12]
    text = capsys.readouterr().err
    assert "after update 5 is NOT on Drive" in text and str(root) in text
    assert "sending-" not in text


@pytest.mark.parametrize("when", ["news", "save", "last"])
def test_a_checkpoint_that_the_server_cannot_keep_ends_the_run(
    when: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = Gate(root)
    drive.open.set()
    saver = Saver(drive, [root], 5, None)
    saver.save([state_at(5, torch.zeros(2))], last=False)
    finish(saver)

    def full(state: object, path: Path) -> None:
        path.write_bytes(b"half")
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(saving.torch, "save", full)
        saver.save([state_at(10, torch.zeros(2))], last=False)
        ended(saver)
    with pytest.raises(OSError, match="no space left"):
        if when == "news":
            saver.news()
        else:
            saver.save([state_at(15, torch.zeros(2))], last=when == "last")
    # A restart finds the checkpoint before it, whole.
    assert on_server(root)[0] == 5 and drive.steps() == [5]


def test_runs_side_by_side_are_kept_together_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = [tmp_path / name for name in ("a", "b")]
    for own in roots:
        (own / LAST.parent).mkdir(parents=True)
        (own / LOG).write_text(own.name)
    drive = Gate(tmp_path)
    drive.open.set()
    saver = Saver(drive, roots, 5, None)
    saver.save([state_at(5, torch.zeros(2)), state_at(5, torch.ones(2))], last=False)
    assert finish(saver)["checkpoint"]["step"] == 5 and saver.news() == {}
    assert [name for name, _ in drive.got] == [
        f"{own}/{path}" for path in (LOG, RECOVERY[1], MANIFEST) for own in "ab"
    ]
    assert [on_server(own)[1]["model"]["w"].tolist() for own in roots] == [
        [0, 0],
        [1, 1],
    ]

    # The disk takes the second checkpoint of the first run, and that of the other not.
    write = torch.save

    def full(state: object, path: Path) -> None:
        if roots[1] in path.parents:
            raise OSError("no space left")
        write(state, path)

    monkeypatch.setattr(saving.torch, "save", full)
    saver.save([state_at(10, torch.zeros(2))] * 2, last=False)
    ended(saver)
    with pytest.raises(OSError, match="no space left"):
        saver.news()
    assert (roots[0] / RECOVERY[0]).exists()
    assert [on_server(own)[0] for own in roots] == [5, 5] and len(drive.got) == 6


def test_a_run_that_fails_lets_its_checkpoint_come_to_an_end(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drive = Gate(root)
    threading.Timer(0.3, drive.open.set).start()
    with pytest.raises(KeyError), Saver(drive, [root], 5, None) as saver:
        saver.save([state_at(5, torch.zeros(2))], last=False)
        raise KeyError("the next update")
    assert drive.steps() == [5] and "latest checkpoint" not in capsys.readouterr().err

    # But not for ever.
    monkeypatch.setattr(saving, "RECORD_SECONDS", 0.2)
    drive.open.clear()
    with pytest.raises(KeyError), Saver(drive, [root], 5, None) as saver:
        saver.save([state_at(10, torch.zeros(2))], last=False)
        raise KeyError("the next update")
    assert "The latest checkpoint: is not finished" in capsys.readouterr().err
    drive.open.set()


def test_the_check_of_the_written_file_counts_as_a_read(root: Path) -> None:
    drive, disk = Gate(root), saving.SharedDisk(1e6)
    drive.open.set()
    with Saver(drive, [root], 5, disk) as saver:
        saver.save([state_at(5, torch.zeros(1000))], last=False)
        finish(saver)
    assert disk.bytes == (root / RECOVERY[1]).stat().st_size
    assert on_server(root)[0] == 5
