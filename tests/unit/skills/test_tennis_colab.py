"""Decisions of the Colab skill that need no VM: names, addresses, and reports."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import shlex
import subprocess
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_colab import modules as modules

Modules = tuple[ModuleType, ModuleType]


@pytest.fixture
def cli(modules: Modules) -> ModuleType:
    return importlib.import_module("colab")


@pytest.fixture
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A short path, because the skill puts an SSH socket below it."""
    path: Path = tmp_path_factory.mktemp("s")
    return path


def _connection(session: Any, folder: Path, transport: str) -> list[str]:
    argv: list[str] = (
        session.ssh_argv(["true"])
        if transport == "ssh"
        else session.kernel_argv(folder / "worker.py")
    )
    return argv


@pytest.mark.parametrize("transport", ["ssh", "kernel"])
@pytest.mark.parametrize("registry", [None, {"different": {"endpoint": "vm-1"}}])
def test_a_missing_vm_is_never_allocated_implicitly(
    modules: Modules, folder: Path, transport: str, registry: dict[str, Any] | None
) -> None:
    core, _ = modules
    session = core.Session("owned", state_root=folder)
    session.save(phase="ready")
    if registry is not None:
        core.atomic_json(session.registry, registry)
    with pytest.raises(core.ColabError, match="refusing an implicit allocation"):
        _connection(session, folder, transport)


@pytest.mark.parametrize("transport", ["ssh", "kernel"])
@pytest.mark.parametrize("phase", ["stopped", "lost", "not_allocated"])
def test_a_session_without_a_vm_says_how_to_continue(
    modules: Modules, folder: Path, transport: str, phase: str
) -> None:
    core, _ = modules
    session = core.Session("owned", state_root=folder)
    session.save(phase=phase)
    core.atomic_json(session.registry, {"owned": {"endpoint": "vm-1"}})
    with pytest.raises(core.ColabError) as failure:
        _connection(session, folder, transport)
    assert "tart" in failure.value.next_step
    assert isinstance(failure.value, core.SessionLost) == (phase != "not_allocated")


def test_ssh_preserves_argv_and_uses_owned_registry_and_single_transport(
    modules: Modules, folder: Path
) -> None:
    core, _ = modules
    session = core.Session(
        "owned", state_root=folder / "a b", colab_bin=folder / "colab"
    )
    session.save(phase="ready")
    core.atomic_json(
        session.registry, {"owned": {"endpoint": "vm-1", "token": "PRIVATE"}}
    )
    command = ["python3", "-c", "print('quoted $HOME `literal`')"]
    argv = session.ssh_argv(command)
    assert shlex.split(argv[-1]) == command
    proxy = next(item for item in argv if item.startswith("ProxyCommand="))
    words = shlex.split(proxy.removeprefix("ProxyCommand="))
    assert words[words.index("--config") + 1] == str(session.registry)
    assert words[words.index("--auth") + 1] == "oauth2"
    assert "--proxy-mode" in words and "--rm" not in words
    assert words[-1] == f"2>{session.proxy_log}"
    assert "ControlMaster=auto" in argv
    assert "PRIVATE" not in " ".join(argv)


@pytest.mark.parametrize(
    "url",
    [
        "https://token@github.com/x/y",
        "git@github.com:x/y",
        "https://github.com/x/y?token=x",
        "https://github.com/../x",
    ],
)
def test_git_credentials_and_ambiguous_urls_rejected(
    modules: Modules, url: str
) -> None:
    core, _ = modules
    with pytest.raises(core.ColabError):
        core.github_url(url)


def test_running_vms_reads_owned_and_foreign_entries(modules: Modules) -> None:
    core, _ = modules
    listing = (
        "[mine] gpu-l4-s-1 | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
        "[?] gpu-t4-s-2 | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
    )
    assert core.running_vms(listing) == {"gpu-l4-s-1": "L4", "gpu-t4-s-2": "T4"}
    assert core.running_vms("[colab] No active sessions found on server.\n") == {}
    # An unreadable answer must not look like an account without any VM.
    with pytest.raises(core.ColabError, match="Unexpected"):
        core.running_vms("Something new\n")


@pytest.mark.parametrize(
    "secret",
    ["token=PRIVATE", '"access_token": "PRIVATE"', "Authorization: Bearer PRIVATE"],
)
def test_shown_program_output_hides_access_tokens(
    modules: Modules, secret: str
) -> None:
    core, _ = modules
    shown = core.readable(f"request failed\n{secret}\nHTTP 403".encode())
    assert "PRIVATE" not in shown
    assert "request failed" in shown and "HTTP 403" in shown


def test_output_is_shown_like_on_a_terminal(modules: Modules, tmp_path: Path) -> None:
    _, remote = modules
    log = tmp_path / "stdout.log"
    log.write_bytes(
        b"start\r\n"
        + b"".join(b"\r%3d%%|##" % done for done in range(101))
        + b"\n\x1b[32mdone\x1b[0m\n"
    )
    assert remote.tail(log, 10) == ["start", "100%|##", "done"]
    assert remote.tail(log, 1) == ["done"]
    assert remote.tail(log, 0) == []
    assert remote.tail(tmp_path / "absent", 10) == []


@pytest.mark.parametrize(
    ("job", "advice"),
    [
        ({"status": "completed", "drive_saved_at": "now"}, ""),
        ({"status": "failed", "drive_saved_at": "now"}, ""),
        ({"status": "running"}, "job is running: wait for it, or colab.py cancel s job"),
        ({"status": "save_failed"}, "job is not on Drive: colab.py save s job"),
        ({"status": "completed"}, "job is not on Drive: colab.py save s job"),
        ({"status": "unknown"}, "job lost its worker: colab.py recover s job"),
    ],
)
def test_every_unfinished_or_unsaved_job_names_its_next_command(
    modules: Modules, job: dict[str, Any], advice: str
) -> None:
    _, remote = modules
    assert remote.obstacles("s", [{"job_id": "job", **job}]) == advice


@pytest.mark.parametrize("case", ["present", "replaced", "damaged"])
def test_the_vm_gets_the_pinned_rclone_or_nothing(
    modules: Modules, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    core, remote = modules
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("rclone-v2/rclone", "new program")
    content = archive.getvalue()
    pin = {
        "version": "v2",
        "url": "https://example.invalid/rclone.zip",
        "sha256": hashlib.sha256(content).hexdigest(),
        "member": "rclone-v2/rclone",
    }
    downloads = []

    def checked(argv: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        if argv == ["rclone", "version"]:
            version = b"rclone v2\n" if case == "present" else b"rclone v1.53.3-DEV\n"
            return subprocess.CompletedProcess(argv, 0, version)
        assert argv[0] == "curl" and argv[-1] == pin["url"]
        downloads.append(argv)
        Path(argv[argv.index("-o") + 1]).write_bytes(
            content[:-1] if case == "damaged" else content
        )
        return subprocess.CompletedProcess(argv, 0, b"")

    monkeypatch.setattr(remote, "checked", checked)
    monkeypatch.setattr(remote.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(remote, "TOOLS", tmp_path)
    if case == "damaged":
        with pytest.raises(core.ColabError, match="SHA-256"):
            remote._install_rclone(pin)
    else:
        remote._install_rclone(pin)
    installed = tmp_path / "rclone"
    assert installed.exists() == (case == "replaced")
    assert bool(downloads) == (case != "present")
    if case == "replaced":
        assert installed.read_text() == "new program"
        assert installed.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize(
    ("words", "problem"),
    [
        (["exec", "work"], "write the command after --"),
        (["exec", "work", "nvidia-smi"], "unrecognized arguments: nvidia-smi"),
        (["exec", "--", "nvidia-smi"], "required: SESSION"),
        (["stop", "work", "--", "now"], "only exec takes a command"),
        (["status", "--session", "work"], "unrecognized arguments: --session"),
        (["wait", "work", "--timeout", "0"], "at least 1"),
        (["begin"], "invalid choice"),
    ],
)
def test_a_wrong_command_line_shows_the_right_form(
    cli: ModuleType, capsys: pytest.CaptureFixture[str], words: list[str], problem: str
) -> None:
    assert cli.main(words) == 2
    answer = json.loads(capsys.readouterr().out)
    assert answer["ok"] is False
    assert problem in answer["error"]
    assert answer["usage"].startswith("colab.py")


def test_the_remote_command_keeps_its_own_options(cli: ModuleType) -> None:
    command = ["python3", "-m", "tool", "--job", "inner", "--wait", "--", "-x"]
    args = cli.parse_command_line(
        ["exec", "work", "--job", "outer", "--persist", "a", "--persist", "b", "--"]
        + command
    )
    assert args.argv == command
    assert (args.session, args.job, args.persist) == ("work", "outer", ["a", "b"])
    assert args.wait is None


@pytest.mark.parametrize("place", ["before", "after"])
def test_shared_options_work_before_and_after_the_command(
    cli: ModuleType, place: str
) -> None:
    option = ["--remote-root", "gdrive:other"]
    words = ["start", "work"]
    args = cli.parse_command_line(
        [*option, *words] if place == "before" else [*words, *option]
    )
    assert args.remote_root == "gdrive:other"


@pytest.mark.parametrize(
    "target",
    [
        "/content/.tennis-colab/work/remote.py",
        "../.tennis-colab/work/secrets/rclone.conf",
        "/content/.tennis-colab/work",
    ],
)
def test_upload_cannot_replace_the_managed_files(
    cli: ModuleType, folder: Path, capsys: pytest.CaptureFixture[str], target: str
) -> None:
    core = importlib.import_module("colab_core")
    session = core.Session("work", state_root=folder)
    session.save(phase="ready", repo_root="/content/tennis-lab")
    core.atomic_json(session.registry, {"work": {"endpoint": "vm-1"}})
    (folder / "file").touch()
    words = ["--state-dir", str(folder), "upload", "work", str(folder / "file")]
    assert cli.main([*words, target]) == 1
    assert "managed files" in json.loads(capsys.readouterr().out)["error"]
