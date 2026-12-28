"""The guard that keeps these tests away from a real Drive."""

import multiprocessing as mp
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.training import ending
from tests.support.tasks.mono_scene_fm.no_rclone import forbidden_rclone


def test_it_stands_before_every_test(no_rclone: Path) -> None:
    assert shutil.which("rclone") == str(no_rclone)
    assert not Path(os.environ["RCLONE_CONFIG"]).exists()


def publish(path: Path) -> None:
    ending.publish([path])  # prints the error, and goes on


def in_a_shell(path: Path) -> None:
    command = f'rclone copyto "{path}" "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS/{path.name}"'
    assert subprocess.run(["bash", "-c", command]).returncode == 1


def in_a_child(path: Path) -> None:
    child = mp.get_context("spawn").Process(target=publish, args=(path,))
    child.start()
    child.join()
    assert child.exitcode == 0


@pytest.mark.parametrize("call", [publish, in_a_shell, in_a_child])
def test_a_call_fails_the_test_although_the_code_goes_on(
    call: Callable[[Path], None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", "no-such-remote:test")
    record = tmp_path / "failed.json"
    record.write_text("{}")
    guard = tmp_path / "guard"
    guard.mkdir()

    def guarded() -> None:
        with forbidden_rclone(guard):
            call(record)

    with pytest.raises(pytest.fail.Exception, match="no-such-remote:test/failed.json"):
        guarded()
    with forbidden_rclone(guard):  # the next test does not fail for this one
        pass
