"""A failed job ends with its records, whatever cannot be ended."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.mono_scene_fm.training import ending
from src.tasks.mono_scene_fm.training.ending import Outlook

REPO = Path(__file__).resolve().parents[4]
START = """
import multiprocessing.process, sys, threading, time
from pathlib import Path
from src.tasks.mono_scene_fm.training import ending, placement

out = Path(sys.argv[1])
def record(text="failed"):
    (out / "record").write_text(text)
"""
# A read that the kernel holds: SIGKILL is sent and nothing happens.
HELD = """
killed = []
multiprocessing.process.BaseProcess.kill = lambda self: killed.append(self.pid)
placement.KILLED_SECONDS = 0.5
"""


def run(tmp_path: Path, body: str, seconds: float = 60) -> tuple[int, str, float]:
    """The end of a Python process of its own, and how long it took."""
    start = time.monotonic()
    with (tmp_path / "stderr").open("w") as errors:
        # Not a pipe: a process that is left behind would keep it open.
        code = subprocess.run(
            [sys.executable, "-c", START + body, str(tmp_path)],
            cwd=REPO,
            stdout=errors,
            stderr=errors,
            timeout=seconds,
            env=os.environ | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
        ).returncode
    return code, (tmp_path / "stderr").read_text(), time.monotonic() - start


def end(pid: int) -> None:
    """The process was left on purpose. It is still the one that the test started."""
    command = Path(f"/proc/{pid}/cmdline").read_bytes()
    assert b"spawn_main" in command
    os.kill(pid, signal.SIGKILL)


def test_a_child_that_survives_sigkill_does_not_keep_the_job(tmp_path: Path) -> None:
    body = """
if __name__ == "__main__":
    try:
        placement.spawn_and_join(time.sleep, 300, limit=1)
    except TimeoutError as exc:
        (out / "pid").write_text(str(killed[0]))
        ending.end_failed(lambda: record(str(exc)), "did not start")
"""
    try:
        code, errors, _ = run(tmp_path, HELD + body)
    finally:
        end(int((tmp_path / "pid").read_text()))
    assert code == 1 and "did not start. A process is left" in errors
    record = (tmp_path / "record").read_text()
    assert record == "no end within 1 s, killed (gone=False)"


def test_records_that_never_end_do_not_keep_the_job(tmp_path: Path) -> None:
    body = """
ending.end_failed(threading.Event().wait, "did not start", 1)
"""
    code, errors, _ = run(tmp_path, body)
    assert code == 1 and "did not start" in errors


def test_an_ordinary_failure_ends_in_the_ordinary_way() -> None:
    done: list[int] = []
    for message in ("did not start", 1):
        with pytest.raises(SystemExit) as stop:
            ending.end_failed(lambda: done.append(1), message)
        assert stop.value.code == message
    # Finished evaluations are sent to the end, however long it takes.
    with pytest.raises(SystemExit):
        ending.end_failed(lambda: done.append(1), 1, None)
    assert done == [1, 1, 1]


@pytest.mark.parametrize("place", ["thread", "child"])
def test_a_job_without_reads_ends_itself(place: str, tmp_path: Path) -> None:
    """A read of this process has no end, or a child is stuck and survives SIGKILL."""
    stuck = dict(
        thread="threading.Thread(target=threading.Event().wait).start()",
        child="placement.spawn_and_join(time.sleep, 300)",
    )[place]
    body = f"""
if __name__ == "__main__":
    multiprocessing.process.BaseProcess.kill = lambda self: (
        (out / "pid").write_text(str(self.pid)))
    progress = ending.Progress()
    with ending.guard(progress, record, quiet=2):
        for _ in range(8):  # reads for longer than that change nothing
            time.sleep(0.5)
            progress.beat()
        (out / "alive").touch()
        {stuck}
        threading.Event().wait()
"""
    try:
        code, errors, seconds = run(tmp_path, body)
    finally:
        if place == "child":
            end(int((tmp_path / "pid").read_text()))
    assert (tmp_path / "alive").exists() and seconds >= 6
    reason = "stuck: no read has ended for 2 s"
    assert code == 1 and reason in errors
    assert (tmp_path / "record").read_text() == reason


def test_work_with_its_own_limit_may_take_longer_but_not_forever(
    tmp_path: Path,
) -> None:
    body = """
progress = ending.Progress()
with ending.guard(progress, record, quiet=1):
    with progress.without_reads(300):
        time.sleep(3)
    (out / "alive").touch()
    with progress.without_reads(2):
        threading.Event().wait()
"""
    code, errors, seconds = run(tmp_path, body)
    assert (tmp_path / "alive").exists() and seconds >= 6
    assert code == 1 and "stuck: no read has ended for 1 s" in errors


def test_a_guard_leaves_nothing_behind() -> None:
    progress = ending.Progress()
    with ending.guard(progress, lambda _: pytest.fail("stuck"), quiet=0.2):
        progress.beat()
    time.sleep(0.5)


def test_the_outlook_follows_the_pace_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """One update takes 1 s, and 3 s from update 4000 on."""
    clock = SimpleNamespace(now=1000.0)
    fake = SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now + 5e8)
    monkeypatch.setattr(ending, "time", fake)
    hours = 5.0
    outlook = Outlook(0, 12000, 1000 + 5e8 + 3600 * hours)
    found = {}
    for step in range(1, 12001):
        clock.now += 1 if step <= 4000 else 3
        if (row := outlook.after(step)) is not None:
            found[step] = row
    assert list(found) == list(range(500, 12000, 500))
    assert found[4000]["seconds_per_update"] == 1
    assert found[4000]["hours_needed"] == pytest.approx(8000 / 3600)
    # The end of the job, without ten minutes for what follows the last update.
    left = hours - (4000 + 600) / 3600
    assert found[4000]["hours_left"] == pytest.approx(left)
    # Of the 4000 latest updates, a quarter is slow. After 4000 slow ones all are.
    assert found[5000]["seconds_per_update"] == (3000 + 3 * 1000) / 4000
    assert found[8000]["seconds_per_update"] == 3
    fits = [step for step, row in found.items() if row["fits"]]
    assert fits == list(range(500, 5000, 500))
    warnings = capsys.readouterr().err
    assert warnings.count("The job") == 0 and warnings.count("their number stays") == (
        len(found) - len(fits)
    )
