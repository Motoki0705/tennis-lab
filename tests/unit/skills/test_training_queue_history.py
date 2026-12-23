"""What a completion record keeps of the log, which expires after seven days."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
JOB = "1792368000000000000_1_logged.job"


@pytest.fixture
def job_outcome(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/skills/training-queue/scripts"))
    return importlib.import_module("queue_history").job_outcome


@pytest.mark.parametrize(
    ("log", "exit_code", "reason", "tail"),
    [
        ("loading\nout of memory\nexit_code=1\n", 1, None, ["loading", "out of memory"]),
        (
            "[queue] not started: its directory is missing\nexit_code=97\n",
            97,
            "not started: its directory is missing",
            [],
        ),
        # Earlier versions appended the code to an unfinished last line.
        ("Killedexit_code=137\n", 137, None, ["Killed"]),
        # The wrapper itself was killed, or the program printed something similar.
        ("loading\n", None, None, ["loading"]),
        ("exit_code=1\nloading\n", None, None, ["exit_code=1", "loading"]),
        ("exit_code=999\n", None, None, []),
        ("[queue] said by the program\nend\nexit_code=2\n", 2, None, ["[queue] said by the program", "end"]),
        # What a terminal would show: the last state of a progress bar, in black and white.
        ("0%\r 50%\r100%\r\n\x1b[31mred\x1b[0m\n\n\nexit_code=1\n", 1, None, ["100%", "red"]),
        ("caf\udce9\nexit_code=1\n", 1, None, ["caf\ufffd"]),
        ("", None, None, []),
    ],
)
def test_end_of_a_failed_log_is_kept(
    tmp_path: Path,
    job_outcome: Any,
    log: str,
    exit_code: int | None,
    reason: str | None,
    tail: list[str],
) -> None:
    (tmp_path / "logs").mkdir()
    (tmp_path / f"logs/{JOB[:-4]}.log").write_bytes(log.encode(errors="surrogateescape"))
    assert job_outcome(tmp_path, JOB, "failed") == dict(
        exit_code=exit_code, reason=reason, log_tail=tail
    )


def test_kept_part_of_a_log_is_small_and_ends_with_its_end(
    tmp_path: Path, job_outcome: Any
) -> None:
    (tmp_path / "logs").mkdir()
    log = tmp_path / f"logs/{JOB[:-4]}.log"
    log.write_text("".join(f"line {i}\n" for i in range(100_000)) + "exit_code=1\n")
    assert job_outcome(tmp_path, JOB, "failed")["log_tail"] == [
        f"line {i}" for i in range(99_980, 100_000)
    ]
    log.write_text("".join(f"{i:02}" + "字" * 700 + "\n" for i in range(30)) + "exit_code=1\n")
    tail = job_outcome(tmp_path, JOB, "failed")["log_tail"]
    assert [line[:2] for line in tail] == ["28", "29"]
    assert all(len(line) == 500 for line in tail)


def test_successful_and_missing_logs(tmp_path: Path, job_outcome: Any) -> None:
    (tmp_path / "logs").mkdir()
    nothing: dict[str, Any] = dict(exit_code=None, reason=None, log_tail=[])
    assert job_outcome(tmp_path, JOB, "failed") == nothing
    (tmp_path / f"logs/{JOB[:-4]}.log").write_text("exit_code=3\n")
    assert job_outcome(tmp_path, JOB, "done") == dict(nothing, exit_code=0)
