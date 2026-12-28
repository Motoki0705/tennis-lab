"""Sending the files of a run, with a Drive that is out for some of the attempts."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.training import saving
from src.tasks.mono_scene_fm.training.ending import Progress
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
