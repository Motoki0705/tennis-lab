"""The Colab skill from its command line to the worker on the VM.

``world`` replaces only what is outside: the official CLI, SSH, Google Drive, and the
GPU query. ``worker`` runs the VM's part in this process.
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_colab import ColabWorld
from tests.support.tennis_colab import modules as modules
from tests.support.tennis_colab import world as world
from tests.support.time_limit import time_limit


def test_a_session_from_start_to_stop(world: ColabWorld) -> None:
    ready = world("start", "s")
    assert ready["status"] == "ready" and "L4" in ready["gpu"]
    assert list(world.vms.values()) == ["L4"]
    login = world.vm / ".tennis-colab/s/secrets/rclone.conf"
    assert login.stat().st_mode & 0o777 == 0o600
    assert "[gdrive]" in login.read_text() and "[other]" not in login.read_text()

    code = "open('outputs/run/metrics.json', 'w').write('{}'); print('epoch 1')"
    (world.checkout / "outputs/run").mkdir(parents=True)
    command = ("exec", "s", "--job", "train", "--persist", "outputs/run", "--wait")
    done = world(*command, "--", "python3", "-c", code)
    assert (done["status"], done["returncode"]) == ("completed", 0)
    assert done["last_output"] == ["epoch 1"]
    assert world.drive.files("outputs") == {"run/metrics.json": b"{}"}
    assert world.record("s", "train")["status"] == "completed"
    assert world.text("logs", "s") == "epoch 1\n"
    assert [job["job_id"] for job in world("status", "s")["jobs"]] == ["train"]
    assert world("doctor")["sessions"][0]["session"] == "s"

    released = world("stop", "s")
    assert released["status"] == "released"
    assert released["source_changes"]["output"] is None
    assert not world.vms
    assert world("status", "s")["phase"] == "stopped"
    assert "operations/colab/s" in world("logs", "s", expected=1)["next_step"]
    assert world("stop", "s")["status"] == "released"


@pytest.mark.parametrize("problem", ["unpushed", "drive", "version"])
def test_nothing_is_allocated_before_every_check_has_passed(
    world: ColabWorld, problem: str
) -> None:
    words = ["start", "s"]
    if problem == "unpushed":
        world.commit("model.py", "local only", push=False)
    elif problem == "drive":
        words += ["--rclone-config", str(world.state_dir / "absent.conf")]
    else:
        world.account(version="0.7.4")
    answer = world(*words, expected=1)
    assert {
        "unpushed": "Push the commit",
        "drive": "does not exist",
        "version": "colab.py install",
    }[problem] in answer.get("next_step", answer["error"])
    assert not world.vms
    assert not world.state_dir.joinpath("s/state.json").exists()


def test_a_missing_gpu_is_worth_the_same_command_later(world: ColabWorld) -> None:
    full = "Backend returned HTTP 503 while allocating L4."
    world.account(refuse=full, refusals=1)
    advice = world("start", "s", expected=4)["next_step"]
    assert "later" in advice and "start s --vm" in advice and "terms" in advice
    assert world("exec", "s", "--", "true", expected=1)["next_step"]
    world.account(refuse="Allocation request for L4 timed out.", refusals=1)
    assert "later" in world("start", "s", "--wait", "1", expected=4)["next_step"]
    world.account(refuse=full, refusals=2)
    assert world("start", "s", "--wait", "600")["status"] == "ready"
    assert world.account()["created"] == 1


def test_waiting_for_a_gpu_does_not_repeat_a_refusal(world: ColabWorld) -> None:
    world.account(refuse="Backend rejected accelerator 'L4'.", refusals=1)
    refused = world("start", "s", "--wait", "600", expected=1)
    assert "rejected accelerator" in refused["error"] and not world.vms


def test_a_vm_that_colab_allocates_after_an_error_is_reported(
    world: ColabWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = "Backend returned HTTP 503 while allocating L4."
    world.account(vms={"cpu-notebook": "CPU"}, refuse=full, refusals=5)
    assert "Nothing is allocated" in world("start", "s", expected=4)["error"]

    sleep = time.sleep

    def meanwhile(seconds: float) -> None:
        if seconds < 1:  # Not the command: subprocess waits with the same function.
            sleep(seconds)
        else:
            world.account(vms={**world.vms, "gpu-late": "L4"})

    monkeypatch.setattr(time, "sleep", meanwhile)
    answer = world("start", "s", "--wait", "6000", expected=1)
    assert "gpu-late" in answer["error"] and "cpu-notebook" not in answer["error"]
    assert "colab.py stop gpu-late --discard" in answer["next_step"]
    assert world.account()["refusals"] == 3  # Each request could allocate another one.


def test_a_vm_that_the_user_connected_in_the_browser_is_taken_over(
    world: ColabWorld,
) -> None:
    world.account(vms={"gpu-web-1": "L4", "gpu-web-2": "T4"}, refuse="no", refusals=9)
    assert "start NAME --vm gpu-web-1" in world("doctor")["next_step"]
    refused = world("start", "s", "--vm", "gpu-web-2", expected=1)
    assert "gpu-web-1" in refused["error"] and "--gpu" in refused["next_step"]
    assert world("start", "s", "--vm", "gpu-web-1")["gpu"].startswith("NVIDIA L4")
    assert world("exec", "s", "--wait", "--", "true")["status"] == "completed"
    assert world.account()["created"] == 0
    assert "gpu-web-2" in world("start", "t", "--vm", "gpu-web-1", expected=1)["error"]
    assert world("stop", "s")["status"] == "released"
    assert list(world.vms) == ["gpu-web-2"]


def test_a_vm_whose_records_are_lost_continues_on_the_requested_commit(
    world: ColabWorld,
) -> None:
    world("start", "s")
    shutil.rmtree(world.state_dir / "s")
    commit = world.commit("model.py", "second")
    (vm,) = world.vms
    assert world("start", "t", "--vm", vm)["commit"] == commit
    assert (world.checkout / "model.py").read_text() == "second"


@pytest.fixture
def terminated(world: ColabWorld) -> Iterator[None]:
    """Handle the signal of a time limit like the program itself does."""
    previous = signal.signal(signal.SIGTERM, sys.modules["json_cli"].interrupt)
    yield
    signal.signal(signal.SIGTERM, previous)


def test_a_vm_from_an_interrupted_start_is_found_and_released(
    world: ColabWorld, terminated: None
) -> None:
    world.account(cut=True)
    assert "doctor" in world("start", "s", expected=130)["next_step"]
    (vm,) = world.vms
    refused = world("start", "s", expected=1)
    assert vm in refused["error"] and world.account()["created"] == 1
    assert world("start", "s", "--vm", vm, "--dry-run")["status"] == "can start"
    advice = f"colab.py stop {vm} --discard"
    assert advice in refused["next_step"] and advice in world("doctor")["next_step"]
    assert "Unknown session" in world("stop", vm, expected=1)["error"]
    assert world.vms
    assert world("stop", vm, "--discard") == {"ok": True, "schema_version": 1} | {
        "vm": vm,
        "status": "released",
    }
    assert not world.vms
    world("stop", "absent", "--discard", expected=1)
    world.account(cut=False)
    assert world("start", "s")["status"] == "ready"
    assert world("stop", world("doctor")["sessions"][0]["session"])["status"]


def test_an_interrupted_start_can_continue_with_its_vm(
    world: ColabWorld, terminated: None
) -> None:
    world.account(cut=True)
    world("start", "s", expected=130)
    (vm,) = world.vms
    assert world("start", "s", "--vm", vm)["status"] == "ready"
    assert list(world.vms) == [vm] and world.account()["created"] == 1


def test_an_interrupted_start_can_be_closed(
    world: ColabWorld, terminated: None
) -> None:
    world.account(cut=True)
    world("start", "s", expected=130)
    world.account(vms={"gpu-t4-other": "T4"})
    closed = world("stop", "s")
    assert closed["status"] == "released"
    assert closed["vms_without_a_session_here"] == {"gpu-t4-other": "T4"}
    assert world.vms and world("doctor")["sessions"] == []


@pytest.mark.parametrize("decision", ["setup", "stop"])
def test_a_failed_setup_can_be_continued_or_released(
    world: ColabWorld, decision: str
) -> None:
    world.account(ssh="Forbidden (HTTP 403)")
    failed = world("start", "s", expected=1)
    assert "HTTP 403" in failed["error"]
    assert "still allocated and billed" in failed["next_step"]
    refused = world("exec", "s", "--", "true", expected=1)
    assert refused["next_step"] == "Run: colab.py setup s"
    if decision == "setup":
        world.account(ssh="ok")
        assert world("setup", "s")["status"] == "ready"
        assert world.account()["created"] == 1
    else:
        # Nothing of value can be on a VM that never accepted a command.
        assert world("stop", "s")["status"] == "released"
        assert not world.vms


def test_an_unreachable_vm_is_released_only_on_explicit_request(
    world: ColabWorld,
) -> None:
    world("start", "s")
    world.account(ssh="Bad gateway (HTTP 502)")
    refused = world("stop", "s", expected=1)
    assert "HTTP 502" in refused["error"] and "--discard" in refused["next_step"]
    assert world.vms
    assert world("stop", "s", "--discard")["status"] == "released"
    assert not world.vms


def test_a_vm_that_colab_ended_is_reported_and_never_replaced(
    world: ColabWorld,
) -> None:
    world("start", "s")
    world("exec", "s", "--job", "first", "--wait", "--", "true")
    world.account(vms={"elsewhere": "T4"})
    lost = world("exec", "s", "--", "true", expected=1)
    assert "has ended the VM" in lost["error"]
    assert "operations/colab/s" in lost["next_step"]
    assert world("status", "s")["jobs"] == ["first"]
    assert "already ended" in world("stop", "s")["detail"]
    assert world("doctor")["vms_without_a_session_here"] == {"elsewhere": "T4"}
    assert world.vms == {"elsewhere": "T4"} and world.account()["created"] == 1


@pytest.mark.parametrize("command", ["start", "diff"])
def test_a_vm_that_ends_during_a_command_is_not_called_billed(
    world: ColabWorld, tmp_path: Path, command: str
) -> None:
    if command == "diff":
        world("start", "s")
    world.account(ends=True)
    words = {"start": ["start", "s"], "diff": ["diff", "s", str(tmp_path / "changes")]}
    lost = world(*words[command], expected=1)
    assert "Colab has ended the VM" in lost["error"]
    assert "tell the user before allocating another" in lost["next_step"]
    assert "new name" in world("start", "s", expected=1)["next_step"]
    assert world.account()["created"] == 1


def test_doctor_notices_a_lost_vm(world: ColabWorld) -> None:
    world("start", "s")
    world.account(vms={})
    assert world("doctor")["ended_by_colab"] == ["s"]
    assert "ended_by_colab" not in world("doctor")


def test_doctor_shows_a_billed_vm_even_when_drive_does_not_answer(
    world: ColabWorld,
) -> None:
    world("start", "s")
    world.drive.revoked = True
    answer = world("doctor", expected=1)
    assert "accept the Drive login" in answer["error"] and answer["account"]
    assert [(row["session"], row["gpu"]) for row in answer["sessions"]] == [("s", "L4")]


def test_a_dead_connection_is_replaced_on_the_same_vm(world: ColabWorld) -> None:
    world("start", "s")
    core = sys.modules["colab_core"]
    session = core.Session("s", state_root=world.state_dir)
    session.socket.touch()
    world.account(stale=True)
    assert world("status", "s")["phase"] == "ready"
    assert not session.socket.exists() and world.account()["created"] == 1


def test_the_vm_is_told_once_to_end_connections_that_broke(world: ColabWorld) -> None:
    # Otherwise Colab counts one until the running job ends, and allows no other.
    world.account(shares=True)
    world("start", "s")
    settings = "ClientAliveInterval 10\nClientAliveCountMax 3\nPort 2222\n"
    assert world.ssh_server.read_text() == settings
    assert world.account()["opened_under"] == settings
    world("setup", "s")
    assert world.ssh_server.read_text() == settings
    assert world.ssh_reloads.read_text().splitlines() == ["reload"]


def test_a_connection_that_colab_still_counts_is_waited_for(
    world: ColabWorld,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world("start", "s")
    world.account(held=3)
    capsys.readouterr()
    assert world("status", "s")["phase"] == "ready"
    assert capsys.readouterr().err.count("still counts the last connection") == 1
    world.account(held=1000)
    monkeypatch.setattr(sys.modules["colab_core"], "HELD_SECONDS", 0)
    refused = world("status", "s", expected=1)
    assert "another is open" in refused["error"] and "--force" not in str(refused)
    assert "colab.py stop s --discard" in refused["next_step"]


@pytest.mark.parametrize("kernel", ["Kernel connection failed", "lost"])
def test_a_command_that_the_kernel_never_takes_is_cancelled(
    world: ColabWorld, kernel: str
) -> None:
    world("start", "s")
    world.account(kernel=kernel)
    with time_limit(30):
        answer = world("exec", "s", "--job", "lost", "--", "touch", "ran", expected=1)
    assert ("Connection was lost" if kernel == "lost" else kernel) in answer["error"]
    assert world.record("s", "lost")["status"] == "cancelled"
    sender = json.loads((world.state_dir / "s/state.json").read_text())["jobs"]["lost"]
    assert sys.modules["colab_remote"].process_token(sender["transport_pid"]) is None
    world.account(kernel="ok")
    assert world("exec", "s", "--wait", "--", "true")["status"] == "completed"
    assert not (world.checkout / "ran").exists()


@pytest.mark.parametrize("end", ["killed", "gave up"])
def test_a_job_that_nothing_will_start_is_noticed(
    world: ColabWorld, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    world("start", "s")
    world.account(kernel="busy")
    monkeypatch.setattr(sys.modules["colab_jobs"], "DISPATCH_SECONDS", 1)
    waiting = world("exec", "s", "--job", "held", "--", "touch", "ran", expected=4)
    assert waiting["status"] == "pending"
    assert "next_step" not in world("status", "s")["jobs"][0]
    sender = json.loads((world.state_dir / "s/state.json").read_text())["jobs"]["held"]
    if end == "killed":
        os.kill(sender["transport_pid"], signal.SIGKILL)
    else:
        with Path(sender["local_dir"], "transport.log").open("a") as log:
            log.write("RuntimeError: Connection was lost.")
    advice = "never started: colab.py cancel s held"
    with time_limit(30):
        assert advice in world("wait", "s", expected=3)["next_step"]
    assert advice in world("status", "s")["jobs"][0]["next_step"]
    assert world("cancel", "s")["status"] == "cancelled"
    assert not (world.checkout / "ran").exists()


def test_a_script_runs_unchanged_and_stops_at_its_first_error(
    world: ColabWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MPLBACKEND", "module://only_in_the_notebook")
    world("start", "s")
    script = tmp_path / "run.sh"
    script.write_text("echo \"it's $1${MPLBACKEND:-}\"\nfalse | cat\necho never\n")
    words = ("exec", "s", "--wait", "--script")
    failed = world(*words, str(script), "--", "one  two", expected=3)
    assert failed["status"] == "failed" and failed["last_output"] == ["it's one  two"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("pwd"))
    assert world(*words, "-")["last_output"] == [str(world.checkout)]


def test_exec_does_not_report_an_already_failed_job_as_started(
    world: ColabWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world("start", "s")
    absent = ("--", ".venv/bin/python")
    failed = world("exec", "s", "--job", "run", "--wait", *absent, expected=3)
    message = "Cannot start .venv/bin/python: No such file or directory"
    assert failed["last_output"] == [message]
    quick = {"job_id": "run", "status": "failed"}
    monkeypatch.setattr(sys.modules["colab_jobs"], "_submit", lambda *_: quick)
    assert world("exec", "s", *absent, expected=3)["returncode"] == 127


def test_waiting_tells_an_unfinished_job_from_a_failed_one(world: ColabWorld) -> None:
    world("start", "s")
    begun = world("exec", "s", "--job", "long", "--", "sleep", "60")
    assert begun["next_step"] == "colab.py wait s long"
    waited = world("wait", "s", "--timeout", "1", expected=4)
    assert waited["job_id"] == "long" and waited["status"] in {"starting", "running"}
    blocked = world("exec", "s", "--", "true", expected=1)
    assert "colab.py cancel s long" in blocked["error"]
    assert "colab.py cancel s long" in world("stop", "s", expected=1)["error"]
    assert world("cancel", "s")["status"] == "cancelled"
    assert world.record("s", "long")["status"] == "cancelled"
    assert world("wait", "s", expected=3)["status"] == "cancelled"
    assert world("status", "s", "absent", expected=1)["error"].endswith("here: long")


def test_cancel_waits_for_what_a_script_has_started(
    world: ColabWorld, tmp_path: Path
) -> None:
    training = """
import signal, sys, time
def finish(*_):
    time.sleep(1)
    open("outputs/run/last.ckpt", "w").write("last step")
    sys.exit()
signal.signal(signal.SIGTERM, finish)
print("training", flush=True)
time.sleep(60)
"""
    script = tmp_path / "train.sh"
    # bash replaces itself with the last command of a script, so one more follows.
    script.write_text(
        "mkdir -p outputs/run\n"
        f"{shlex.join([sys.executable, '-c', training])}\n"
        "echo finished\n"
    )
    world("start", "s")
    world("exec", "s", "--persist", "outputs/run", "--script", str(script))
    with time_limit(20):
        while "training" not in world.text("logs", "s"):
            time.sleep(0.1)
    assert world("cancel", "s")["status"] == "cancelled"
    assert world.drive.files("outputs") == {"run/last.ckpt": b"last step"}


def test_the_checkout_moves_to_a_pushed_commit_but_keeps_edits(
    world: ColabWorld, tmp_path: Path
) -> None:
    world("start", "s")
    (world.checkout / "model.py").write_text("fix")
    (world.checkout / "added.py").write_text("new")
    commit = world.commit("model.py", "second")
    refused = world("setup", "s", "--ref", "HEAD", expected=1)
    assert "colab.py diff s" in refused["error"]
    assert (world.checkout / "model.py").read_text() == "fix"

    saved = world("diff", "s", str(tmp_path / "changes"))
    assert (saved["changed_files"], saved["new_files"]) == (1, 1)
    assert "+fix" in (tmp_path / "changes/changes.patch").read_text()
    assert (tmp_path / "changes/untracked/added.py").read_text() == "new"
    world("exec", "s", "--wait", "--", "git", "reset", "-q", "--hard")
    assert world("setup", "s", "--ref", "HEAD")["commit"] == commit
    assert (world.checkout / "model.py").read_text() == "second"


@pytest.mark.parametrize(
    "name", ["data/images.bin", "fix.py", "private.key", "work/images.bin"]
)
def test_stop_recovers_new_code_and_refuses_to_lose_any(
    world: ColabWorld, name: str
) -> None:
    world("start", "s")
    path = world.checkout / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("content")
    if path.suffix == ".bin":
        os.truncate(path, 17 * 1024 * 1024)
        assert world("exec", "s", "--wait", "--", "true")["status"] == "completed"
    if name in {"private.key", "work/images.bin"}:
        refused = world("stop", "s", expected=1)
        assert name in refused["error"] and "stop s --discard" in refused["next_step"]
        assert world.vms
        return
    changes = world("stop", "s")["source_changes"]
    assert not world.vms
    assert changes["new_files"] == (name == "fix.py")
    if name == "fix.py":
        assert (Path(changes["output"]) / "untracked/fix.py").read_text() == "content"


def test_stop_keeps_results_until_they_are_on_drive(world: ColabWorld) -> None:
    world("start", "s")
    # A file from Drive keeps its earlier time.
    earlier = world.checkout / "outputs/earlier/best.ckpt"
    earlier.parent.mkdir(parents=True)
    earlier.touch()
    os.utime(earlier, (1e9, 1e9))
    new = "outputs/new run"
    write = f"mkdir -p '{new}/plots'; echo 1 | tee '{new}/a.json' '{new}/plots/b.png'"
    for command in (write, f"echo 2 > '{new}/a.json'"):
        world("exec", "s", "--wait", "--", "bash", "-c", command)
        refused = world("stop", "s", expected=1)
        assert new in refused["error"] and "earlier" not in refused["error"]
        advice = re.search(r"colab\.py (exec .* -- true);", refused["next_step"])
        assert advice is not None
        assert world(*shlex.split(advice[1]))["status"] == "completed"
    assert world.drive.files(new) == {"a.json": b"2\n", "plots/b.png": b"1\n"}
    assert world("stop", "s")["status"] == "released"


def test_a_failed_save_blocks_the_release_until_it_succeeds(world: ColabWorld) -> None:
    world("start", "s")
    command = "echo started; until [ -e go ]; do sleep 0.1; done; echo ended"
    world("exec", "s", "--job", "run", "--", "bash", "-c", command)
    with time_limit(20):
        while "started" not in world.text("logs", "s"):
            time.sleep(0.1)
    world.drive.limit = 0
    (world.checkout / "go").touch()
    failed = world("wait", "s", expected=3)
    assert failed["status"] == "save_failed"
    assert "storageQuotaExceeded" in failed["error"]
    assert "colab.py save s run" in failed["next_step"]
    assert "colab.py save s run" in world("stop", "s", expected=1)["error"]
    world.drive.limit = None
    assert world("save", "s")["status"] == "completed"
    assert world.record("s", "run")["drive_saved_at"]
    assert world("stop", "s")["status"] == "released"


def test_a_job_that_starts_rclone_fails_before_it_costs_the_vm(
    world: ColabWorld,
) -> None:
    world("start", "s")
    words = ("exec", "s", "--wait", "--", "rclone", "copy", "a", "gdrive:b")
    assert world(*words, expected=3)["returncode"] == 1
    assert "Colab takes a GPU away" in world.text("logs", "s")


def test_small_files_move_in_both_directions(world: ColabWorld, tmp_path: Path) -> None:
    world("start", "s")
    source = tmp_path / "tool.sh"
    source.write_text("echo tool")
    source.chmod(0o755)
    sent = world("upload", "s", str(source), "scripts/")
    assert sent["path"] == str(world.checkout / "scripts/tool.sh")
    assert (world.checkout / "scripts/tool.sh").stat().st_mode & 0o777 == 0o755
    (tmp_path / "back").mkdir()
    world("download", "s", "scripts/tool.sh", str(tmp_path / "back"))
    assert (tmp_path / "back/tool.sh").read_text() == "echo tool"
    secret = "../.tennis-colab/s/secrets/rclone.conf"
    refused = world("download", "s", secret, str(tmp_path / "x"), expected=1)
    assert "credentials" in refused["error"]


def test_bootstrap_fetch_failure_leaves_setup_retryable_and_preserves_edits(
    modules: tuple[ModuleType, ModuleType], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core, remote = modules
    origin = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", str(origin)], check=True, timeout=15)
    for value in ["requested", "newer"]:
        (origin / "model.py").write_text(value)
        subprocess.run(["git", "-C", str(origin), "add", "model.py"], check=True, timeout=15)
        subprocess.run(["git", "-C", str(origin), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", value], check=True, timeout=15)
        if value == "requested":
            commit = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], text=True).strip()
    root = tmp_path / "session"
    repo = tmp_path / "checkout"
    core.atomic_json(root / "session.json", {
        "repo_root": str(repo), "repo_url": "https://github.com/test/project.git",
        "commit": commit, "gpu": "L4",
    })
    monkeypatch.setattr(remote, "drive_free_bytes", lambda cfg: 1000)
    monkeypatch.setattr(remote, "ROOT", root)
    monkeypatch.setattr(remote.shutil, "which", lambda name: "/bin/" + name)
    fail_fetch = True

    def checked(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        nonlocal fail_fetch
        if argv[0] == "nvidia-smi":
            return subprocess.CompletedProcess(argv, 0, b"NVIDIA L4, 23034 MiB")
        if argv[1] == "clone":
            argv = [*argv[:-2], str(origin), argv[-1]]
        if "fetch" in argv and fail_fetch:
            fail_fetch = False
            raise core.ColabError("temporary fetch failure")
        result: subprocess.CompletedProcess[bytes] = core.checked(argv, **kwargs)
        return result

    monkeypatch.setattr(remote, "checked", checked)
    with pytest.raises(core.ColabError, match="temporary fetch"):
        remote.bootstrap({})
    assert not repo.exists()
    assert not list(tmp_path.glob(".tennis-colab-checkout-*"))
    assert remote.bootstrap({})["commit"] == commit
    assert (repo / "model.py").read_text() == "requested"
    (repo / "model.py").write_text("remote fix")
    assert remote.bootstrap({})["edited_files"] == 1
    assert (repo / "model.py").read_text() == "remote fix"


@pytest.fixture
def worker(
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[tuple[ModuleType, Path, list[dict[str, Any]]]]:
    core, remote = modules
    root = tmp_path / "session"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, timeout=15)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
        check=True,
        timeout=15,
    )
    core.atomic_json(
        root / "session.json",
        {
            "session": "test",
            "repo_root": str(repo),
            "drive_remote": "test",
            "drive_root": "project",
            "sync_interval_seconds": 60,
        },
    )
    monkeypatch.setattr(remote, "ROOT", root)
    published: list[dict[str, Any]] = []

    class Store:
        def sync_tree(self) -> None:
            pass

        def publish_file(self, path: Path) -> None:
            state = json.loads(path.read_text())
            if state["status"] in {"completed", "failed", "cancelled", "abandoned"}:
                local = json.loads((path.parent.parent / "status.json").read_text())
                assert local["status"] == "finalizing", (
                    "Do not expose completion before durable publication"
                )
            published.append(state)

    monkeypatch.setattr(remote, "_store", lambda *a: Store())
    # Tests call the worker in-process; restore the test runner's signal handlers.
    handlers = {
        sig: signal.getsignal(sig)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    try:
        yield remote, repo, published
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@pytest.mark.parametrize("exit_code", [0, 17])
def test_remote_exit_code_and_completion_follow_final_persistence(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
    exit_code: int,
) -> None:
    remote, repo, published = worker
    remote.prepare(
        {
            "job_id": "cpu-command",
            "argv": [
                sys.executable,
                "-c",
                f"print('result'); raise SystemExit({exit_code})",
            ],
            "persist": [],
        }
    )
    cfg = json.loads((remote.ROOT / "session.json").read_text())
    cfg["rclone_config"] = str(repo / "unused-test-config")
    (remote.ROOT / "session.json").write_text(json.dumps(cfg))
    assert remote.run_job("cpu-command") == exit_code
    state = json.loads((remote.ROOT / "jobs/cpu-command/status.json").read_text())
    assert state["returncode"] == exit_code
    assert state["status"] == ("completed" if exit_code == 0 else "failed")
    assert state["drive_saved_at"]
    assert published[0]["status"] == "starting"
    assert published[-1]["status"] == state["status"]
    assert remote.process_token(state["pid"]) is None
    assert "result" in remote.rpc({"action": "logs", "job_id": "cpu-command"})["text"]


def test_storage_failure_stops_running_process_and_never_reports_completion(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote, repo, _ = worker
    cfg_path = remote.ROOT / "session.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.update(
        sync_interval_seconds=0.01, rclone_config=str(repo / "unused-test-config")
    )
    cfg_path.write_text(json.dumps(cfg))
    # The shell ends at once, and its child does not end by itself.
    child = (
        "import pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path('started').touch(); time.sleep(120)"
    )
    script = shlex.join([sys.executable, "-c", child]) + "; true"
    argv = ["bash", "-c", script]
    remote.prepare({"job_id": "running", "argv": argv, "persist": []})

    def fail_while_it_runs(*args: Any, **kwargs: Any) -> None:
        if (repo / "started").exists():
            raise RuntimeError("storage unavailable")

    monkeypatch.setattr(remote, "sync_job", fail_while_it_runs)
    monkeypatch.setattr(remote, "STOP_SECONDS", 0.2)
    assert remote.run_job("running") == 1
    state = json.loads((remote.ROOT / "jobs/running/status.json").read_text())
    assert state["status"] == "save_failed"
    assert not state.get("drive_saved_at")
    assert not remote.group_alive(state["pid"])


def test_pending_cancel_is_saved_and_prevents_execution(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, _, published = worker
    remote.prepare(
        {
            "job_id": "pending",
            "argv": [sys.executable, "-c", "raise RuntimeError('must not run')"],
            "persist": [],
        }
    )
    assert remote.rpc({"action": "cancel", "job_id": "pending"})["requested"]
    assert published[-1]["status"] == "cancelled"
    with pytest.raises(RuntimeError, match="pending job"):
        remote.run_job("pending")


def test_killed_worker_orphan_can_be_recovered_and_saved(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, repo, published = worker
    cfg_path = remote.ROOT / "session.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["rclone_config"] = str(repo / "unused")
    cfg_path.write_text(json.dumps(cfg))
    started = repo / "started"
    remote.prepare({"job_id": "orphan", "persist": [], "argv": [sys.executable, "-c",
        f"from pathlib import Path; import time; Path({str(started)!r}).touch(); time.sleep(120)"]})
    worker_pid = os.fork()
    if worker_pid == 0:
        os._exit(remote.run_job("orphan"))
    reaped = False
    command_pid: int | None = None
    command_token: str | None = None
    try:
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert started.exists()
        state = json.loads((remote.job_dir("orphan") / "status.json").read_text())
        command_pid, command_token = state["pid"], state["process_token"]
        with pytest.raises(remote.JobBusy):
            remote.rpc({"action": "recover", "job_id": "orphan"})
        os.kill(worker_pid, signal.SIGKILL)
        with time_limit(5):
            os.waitpid(worker_pid, 0)
        reaped = True
        assert remote.process_token(command_pid) == command_token
        assert remote.jobs()[0]["status"] == "unknown"
        with pytest.raises(RuntimeError, match="use recover"):
            remote.rpc({"action": "cancel", "job_id": "orphan"})
        assert "colab.py recover test orphan" in remote.obstacles("test", remote.jobs())
        receipt = remote.rpc({"action": "recover", "job_id": "orphan"})
        assert remote.process_token(command_pid) is None
        assert receipt["status"] == "abandoned" and receipt["returncode"] is None
        assert receipt["drive_saved_at"] and receipt["recovery"]["command_pid"] == command_pid
        assert published[-1]["status"] == "abandoned"
        assert not remote.obstacles("test", remote.jobs())
        assert remote.prepare({"job_id": "next", "argv": ["true"]})["status"] == "pending"
    finally:
        if not reaped:
            os.kill(worker_pid, signal.SIGKILL)
            with time_limit(5):
                os.waitpid(worker_pid, 0)
        if command_pid and remote.process_token(command_pid) == command_token:
            os.killpg(command_pid, signal.SIGKILL)


@pytest.mark.parametrize("token", [None, "reused-pid"])
def test_recovery_never_signals_an_unverified_command(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]], token: str | None,
) -> None:
    remote, _, published = worker
    state = remote.prepare({"job_id": "unverified", "argv": ["true"]})
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        state.update(status="running", worker_pid=99_999_999, worker_token="gone",
                     pid=process.pid, process_token=token)
        remote.atomic_json(remote.job_dir("unverified") / "status.json", state)
        with pytest.raises(RuntimeError, match="identity"):
            remote.rpc({"action": "recover", "job_id": "unverified"})
        assert process.poll() is None
        assert not published
    finally:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def test_failed_recovery_save_blocks_new_execution_and_keeps_unknown_outcome(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote, _, _ = worker
    state = remote.prepare({"job_id": "interrupted", "argv": ["true"]})
    state.update(status="starting", worker_pid=99_999_999, worker_token="gone")
    remote.atomic_json(remote.job_dir("interrupted") / "status.json", state)
    real_sync = remote.sync_job

    def failed_sync(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Drive unavailable")

    monkeypatch.setattr(remote, "sync_job", failed_sync)
    with pytest.raises(RuntimeError, match="Drive unavailable"):
        remote.rpc({"action": "recover", "job_id": "interrupted"})
    saved = remote.jobs()[0]
    assert saved["status"] == "save_failed" and not saved.get("drive_saved_at")
    with pytest.raises(RuntimeError, match="earlier job"):
        remote.prepare({"job_id": "next", "argv": ["true"]})
    monkeypatch.setattr(remote, "sync_job", real_sync)
    receipt = remote.rpc({"action": "save", "job_id": "interrupted"})
    assert receipt["status"] == "abandoned" and receipt["returncode"] is None
    assert receipt["drive_saved_at"]


def test_interrupted_pending_cancel_can_finish_persistence(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, _, _ = worker
    state = remote.prepare({"job_id": "cancel-save", "argv": ["false"]})
    state.update(status="finalizing", completion_target="cancelled", returncode=130)
    remote.atomic_json(remote.job_dir("cancel-save") / "status.json", state)
    assert remote.jobs()[0]["status"] == "unknown"
    receipt = remote.rpc({"action": "recover", "job_id": "cancel-save"})
    assert receipt["status"] == "cancelled" and receipt["drive_saved_at"]
    with pytest.raises(RuntimeError, match="pending job"):
        remote.run_job("cancel-save")


def test_launch_gate_does_not_run_command_when_worker_disappears_before_permission(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, repo, _ = worker
    marker = repo / "must-not-run"
    remote.prepare({"job_id": "gate", "argv": [sys.executable, "-c",
        f"from pathlib import Path; Path({str(marker)!r}).touch()"]})
    assert remote.__file__ is not None
    result = subprocess.run([sys.executable, remote.__file__, "launch",
        str(remote.job_dir("gate") / "request.json")], input=b"", capture_output=True, timeout=15)
    assert result.returncode == 125 and not marker.exists()


def test_recovery_refuses_remaining_children_without_a_verifiable_group_leader(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, _, _ = worker
    state = remote.prepare({"job_id": "lost-leader", "argv": ["true"]})
    code = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
        "stdout=subprocess.DEVNULL)\n"
        "print(child.pid, flush=True)\n"
        "sys.stdin.read(1)\n"
    )
    leader = subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert leader.stdout is not None and leader.stdin is not None
        child_pid = int(leader.stdout.readline())
        token = remote.process_token(leader.pid)
        assert token is not None
        state.update(status="running", worker_pid=99_999_999, worker_token="gone",
                     pid=leader.pid, process_token=token)
        remote.atomic_json(remote.job_dir("lost-leader") / "status.json", state)
        leader.stdin.close()
        leader.wait(timeout=5)
        with pytest.raises(RuntimeError, match="leader is absent"):
            remote.rpc({"action": "recover", "job_id": "lost-leader"})
        assert remote.process_token(child_pid) is not None
    finally:
        os.killpg(leader.pid, signal.SIGKILL)
        leader.wait(timeout=5)
        if leader.stdout is not None:
            leader.stdout.close()


def test_sensitive_untracked_files_are_excluded_and_artifact_escape_rejected(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, repo, _ = worker
    (repo / ".env").write_text("PRIVATE")
    (repo / "client_secret.json").write_text("PRIVATE")
    (repo / "tokenizer.py").write_text("# model code")
    (repo / "credentials.py").write_text("# credentials handling code")
    (repo / "fix.py").write_text("print('fix')")
    recovered = remote.diff({"include_untracked": True})
    assert ".env" in recovered["excluded"] and ".env" not in recovered["untracked"]
    assert "fix.py" in recovered["untracked"]
    assert "client_secret.json" in recovered["excluded"]
    assert "tokenizer.py" in recovered["untracked"]
    assert "credentials.py" in recovered["untracked"]
    with pytest.raises(RuntimeError, match="relative path"):
        remote._persist_path(remote.config(), "../session/secrets")


def test_input_assets_do_not_block_source_snapshot_or_next_command(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
) -> None:
    remote, repo, _ = worker
    asset = repo / "data/example/shards/images.bin"
    asset.parent.mkdir(parents=True)
    with asset.open("wb") as stream:
        stream.truncate(17 * 1024 * 1024)
    (repo / "fix.py").write_text("print('fix')")
    state = remote.prepare({"job_id": "after-inputs", "argv": [sys.executable, "-c", "pass"], "persist": []})
    assert state["status"] == "pending"
    changes = json.loads((remote.ROOT / "jobs/after-inputs/source_changes.json").read_text())
    assert "fix.py" in changes["untracked"]
    assert "data/example/shards/images.bin" in changes["excluded"]
    assert "Drive" in changes["exclusion_reasons"]["data/example/shards/images.bin"]


def test_failed_source_snapshot_does_not_reserve_a_job_id(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, _, _ = worker

    def fail_snapshot(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("snapshot failure")

    monkeypatch.setattr(remote, "diff", fail_snapshot)
    with pytest.raises(RuntimeError, match="snapshot failure"):
        remote.prepare({"job_id": "not-created", "argv": [sys.executable], "persist": []})
    assert not (remote.ROOT / "jobs/not-created").exists()


def test_runner_output_has_one_live_writer_and_is_salvaged_after_exit(
    worker: tuple[ModuleType, Path, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote, repo, _ = worker
    output = repo / "outputs/run"
    output.mkdir(parents=True)
    (output / "last.ckpt").write_bytes(b"finished checkpoint")
    copied: list[Path] = []

    class Store:
        def __init__(self, path: Path) -> None:
            self.path = path

        def sync_tree(self) -> None:
            copied.append(self.path)

        def publish_file(self, path: Path) -> None:
            pass

    monkeypatch.setattr(remote, "_store", lambda local, target: Store(local))
    remote.prepare(
        {
            "job_id": "runner",
            "argv": ["true"],
            "persist": [],
            "runner_outputs": ["outputs/run"],
        }
    )
    directory = remote.job_dir("runner")
    remote.sync_job(remote.config(), directory)
    assert output not in copied
    remote.sync_job(remote.config(), directory, final=True, completion="completed")
    assert output in copied
    with pytest.raises(RuntimeError, match="earlier job"):
        remote.prepare({"job_id": "another", "argv": ["true"], "persist": []})
