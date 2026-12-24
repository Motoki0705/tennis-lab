"""Check run states, GPU totals, option rules and the documented commands of the meiji-ia CLI."""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
from datetime import date
from pathlib import Path
from string import Template
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
SKILL = ROOT / ".agents/skills/tennis-meiji-ia"
RUN = "20261001T123456Z-123a"
START = 1_790_858_096  # 2026-10-01T12:34:56Z


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("meiji_ia")


def _record(state: str, *, job: str | None = "123", ended: str | None = None) -> dict:
    """Return a record queued at 12:34:56, started at 12:40:00 and last written at 13:00:00."""
    history = [{"state": "submitted", "at": "2026-10-01T12:34:56Z"}]
    if state != "submitted":
        history += [{"state": "preflight", "at": "2026-10-01T12:40:00Z"}, {"state": state, "at": "2026-10-01T12:41:00Z"}]
    return {
        "schema_version": 1, "run_id": RUN, "session": "test", "issue": 4899, "lsf_job_id": job, "state": state,
        "reason": None, "resources": {}, "history": history, "heartbeat_at": "2026-10-01T13:00:00Z", "ended_at": ended,
    }


@pytest.mark.parametrize(("state", "job", "lsf", "silence", "expected", "seconds"), [
    ("submitted", "123", "PSUSP", 36_000, "pending", 0),
    ("running", "123", "RUN", 36_000, "running", 37_200),
    ("running", "123", "EXIT", 0, "lost", 1_200),
    # LSF and the record are not read at the same instant, so a new job may not be listed yet.
    ("submitted", "123", "", 59, "submitted", 0),
    ("running", "123", "", 60, "lost", 1_200),
    # Creating the worktree takes minutes, and no LSF job exists meanwhile.
    ("submitted", None, "", 1_799, "submitted", 0),
    ("submitted", None, "", 1_800, "lost", 0),
    # Drive alone cannot tell a stopped job from a lost connection.
    ("running", "123", None, 599, "running", 1_799),
    ("running", "123", None, 600, "unknown", 1_200),
    ("completed", "123", "", 36_000, "completed", 1_500),
])
def test_state_combines_the_record_with_lsf(
    cli: ModuleType, state: str, job: str | None, lsf: str | None, silence: int, expected: str, seconds: int,
) -> None:
    ended = "2026-10-01T13:05:00Z" if state == "completed" else None
    now = START + 1_504 + silence  # 13:00:00 plus the silence
    view = cli.describe(_record(state, job=job, ended=ended), now, lsf)
    assert (view["state"], view["seconds"]) == (expected, seconds)
    assert view["queue"] == "gpu"  # Records from before the cpu queue was supported.


def test_usage_counts_only_gpu_time_and_separates_unsuccessful_runs(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(issue: int, state: str, seconds: int, queue: str = "gpu", day: str = "2026-12-20") -> dict:
        return {"issue": issue, "session": f"s-{issue}", "state": state, "seconds": seconds, "queue": queue,
                "submitted_at": day + "T00:00:00Z"}

    runs = [run(1, "completed", 3_600), run(1, "failed", 1_800), run(1, "completed", 7_200, "cpu"),
            run(2, "running", 900), run(2, "completed", 36_000, day="2026-12-19")]
    monkeypatch.setattr(cli, "survey", lambda via: {"source": via, "runs": runs, "unreadable": []})
    report = cli.usage(argparse.Namespace(via="ssh", issue=None, since=date(2026, 12, 20)))
    assert report["gpu_hours"] == 1.75
    assert report["groups"] == [
        {"issue": 1, "session": "s-1", "runs": 3, "gpu_hours": 1.5, "unsuccessful_gpu_hours": 0.5},
        {"issue": 2, "session": "s-2", "runs": 1, "gpu_hours": 0.25, "unsuccessful_gpu_hours": 0.0},
    ]
    only = cli.usage(argparse.Namespace(via="ssh", issue=2, since=None))
    assert (only["gpu_hours"], len(only["groups"])) == (10.25, 1)


@pytest.mark.parametrize(("states", "processes", "refused"), [
    (["PSUSP"], [], False), (["PEND"], [], True), (["RUN"], [], True), ([], [4321], True),
])
def test_if_idle_refuses_while_anyone_holds_or_waits_for_the_gpu(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, states: list[str], processes: list[int], refused: bool,
) -> None:
    submission = cli.submission
    monkeypatch.setattr(submission, "gpu_queue", lambda: [{"state": state} for state in states])
    monkeypatch.setattr(submission, "gpu_sample", lambda _query: {"compute_pids": processes})
    if not refused:
        submission.require_idle_gpu()
        return
    with pytest.raises(submission.Refused) as error:
        submission.require_idle_gpu()
    assert (error.value.reason, error.value.exit_code) == ("gpu_in_use", 75)


def _parse(cli: ModuleType, words: list[str]) -> argparse.Namespace:
    parser = cli.build_parser()
    args: argparse.Namespace = parser.parse_args(words)
    if args.action == "submit":
        cli.submission.finish_arguments(parser, args)
    return args


def test_submit_defaults_fit_the_queue_and_unusable_requests_stop_early(
    cli: ModuleType, capsys: pytest.CaptureFixture[str],
) -> None:
    submit = ["submit", "--root", "r", "--session", "s"]
    gpu = _parse(cli, [*submit, "--", "python", "--root", "job"])
    assert (gpu.cpus, gpu.mem, gpu.queue, gpu.command) == (1, 65_536, "gpu", ["python", "--root", "job"])
    assert _parse(cli, [*submit, "--queue", "cpu", "--", "true"]).mem == 8_192
    for words, message in (
        (submit, "provide a command after --"),
        ([*submit, "--input", "data/a", "--input", "data/a/b", "--", "true"], "input paths must not overlap"),
        ([*submit, "--outputs", "outputs/a", "--", "true"], "Drive-root-relative"),
        (["submit", "--root", "/hpc_share/x/r", "--session", "s", "--", "true"], "--root"),
        (["cancel", "latest"], "run ID"),
    ):
        with pytest.raises(SystemExit):
            _parse(cli, words)
        assert message in capsys.readouterr().err


def test_printed_text_hides_the_server_account(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_ssh_fields", lambda: {"user": "ab12345"})
    assert cli._public('{"dir": "/hpc_share/ab12345/r"}') == '{"dir": "/hpc_share/$USER/r"}'
    monkeypatch.setattr(cli, "_ssh_fields", dict)
    assert cli._public("unchanged") == "unchanged"


def test_every_way_a_job_can_fail_names_the_next_step(cli: ModuleType) -> None:
    supervisor = (SKILL / "scripts/remote/lsf_job.py").read_text(encoding="utf-8")
    reasons = set(re.findall(r'(?:JobFailure\(|"failed", )"([a-z_]+)"', supervisor))
    assert {"command_failed", "gpu_busy", "outputs_missing", "dependency_failed"} <= reasons
    assert reasons - set(cli.NEXT_STEP) == set()


def test_worktree_that_nothing_removed_is_reported_after_a_while(cli: ModuleType, tmp_path: Path) -> None:
    probes = importlib.import_module("probes")
    ended = "2026-10-01T13:05:00Z"
    now = probes.parse_time(ended)
    assert probes.worktree_kept(tmp_path, ended, now + 600) is None
    (tmp_path / "checkout").mkdir()
    assert probes.worktree_kept(tmp_path, None, now) is None
    assert probes.worktree_kept(tmp_path, ended, now + 599) is None  # The removal may still be going on.
    kept = probes.worktree_kept(tmp_path, ended, now + 600)
    assert kept == {"reason": "cleanup_missing"}
    assert "cleanup" in cli.NEXT_STEP[kept["reason"]]


VALUES = {
    "root": "qwen4-4891", "session": "mono-fm-4891", "issue": "4891", "commit": "4d" * 20, "run_id": RUN,
    "previous_run_id": RUN, "dir": "/tmp/results", "task": "a1", "purpose": "eval", "experiment": "e001", "module": "src.x",
    "mode": "greedy", "minutes": "60", "workload": "job.sh", "checkpoint": "/x", "checkpoint_sha256": "0" * 64,
}


def _documented_commands() -> list[tuple[str, list[str]]]:
    documents = [*SKILL.rglob("*.md"), *(ROOT / "src/tasks/event_vlm").rglob("*.md")]
    commands = []
    for path in documents:
        for block in re.findall(r"^```bash\n(.*?)^```", path.read_text(encoding="utf-8"), re.M | re.S):
            for line in block.replace("\\\n", " ").splitlines():
                if "scripts/meiji_ia.py " in line:
                    words = shlex.split(Template(line.split("scripts/meiji_ia.py ", 1)[1]).substitute(VALUES))
                    commands.append((path.name, words))
    return commands


def test_documented_commands_are_accepted_by_the_cli(cli: ModuleType) -> None:
    commands = _documented_commands()
    for _, words in commands:
        _parse(cli, words)
    assert {words[0] for name, words in commands if name == "SKILL.md"} >= {"doctor", "submit", "wait", "fetch"}

    page = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    options = re.findall(r"^\| [^|]+ \| `(--[^`]+)`", page, re.M)
    assert options
    for option in options:
        words = shlex.split(option.replace("RUN_ID", RUN).replace("…", "x"))
        _parse(cli, ["submit", "--root", "r", "--session", "s", *words, "--", "true"])
    listed = set(re.findall(r"^\| `([a-z]+)", page, re.M))
    subcommands = next(action for action in cli.build_parser()._actions if action.dest == "action").choices
    assert listed == set(subcommands or ())
