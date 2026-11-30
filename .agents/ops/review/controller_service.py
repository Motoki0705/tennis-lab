"""Pin the merge controller's code for the lifetime of a user service."""

from __future__ import annotations

import os
import re
import subprocess
import uuid
from pathlib import Path

from lib.checkout_lock import common_directory
from lib.d_capacity import CONFIG_ENV
from lib.git_environment import GIT_REPOSITORY_ENV
from lib.worktree_service import OPS_SOURCE_PATHS, worktree_properties
from parent.local_jobs import LOCAL_JOB_ENV_VAR
from parent.snapshot import git
from runtime.context import (
    GENERATION_FD_ENV,
    HOME_ENV,
    child_command,
    code_root,
    current,
    detached_environment,
    launcher_active,
)

FORWARDED_ENV = (
    "AGENT_AUTO_MERGE",
    "PATH",
    "HOME",
    "CODEX_HOME",
    "CODEX_SQLITE_HOME",
    "OPENAI_API_KEY",
    "GH_CONFIG_DIR",
    "GH_HOST",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "SSH_AUTH_SOCK",
    "GIT_SSH_COMMAND",
    CONFIG_ENV,
)


def _checkout(state_path: Path, launch_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", launch_id):
        raise ValueError("invalid merge controller launch ID")
    return state_path.parents[2] / "merge-gate-checkouts" / launch_id


def _checkout_command(
    checkout: Path, common: Path, args: list[str]
) -> tuple[list[str], list[str]]:
    source = code_root()
    head = git("rev-parse", "--verify", "HEAD^{commit}", cwd=source)
    if git(
        "--no-optional-locks",
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--",
        *OPS_SOURCE_PATHS,
        cwd=source,
    ).strip():
        raise ValueError(
            "commit the merge controller source before starting progression"
        )
    venv = (source / ".venv").resolve()
    python = venv / "bin/python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"merge controller requires an executable Python in {venv}")
    setup = worktree_properties(
        checkout, common=common, head=head.decode().strip(), venv=venv
    )
    ops = checkout / ".agents/ops"
    return (
        [f"--setenv=PYTHONPATH={ops}{os.pathsep}{checkout}", *setup],
        [str(python), str(ops / "review/merge_gate.py"), *args],
    )


def launch(state_path: Path, repository: Path) -> None:
    launch_id = uuid.uuid4().hex
    context = current()
    common = common_directory(context.repo_root)
    if not repository.is_absolute() or common_directory(repository) != common:
        raise ValueError("merge controller state belongs to another Git repository")
    args = ["--state", str(state_path), "--launch-id", launch_id]
    if launcher_active():
        setup = [f"--setenv={HOME_ENV}={context.runtime_home}"]
        command = child_command("merge-gate", *args).argv
    else:
        setup, command = _checkout_command(_checkout(state_path, launch_id), common, args)
    log = state_path.with_name("controller.log")
    unit = f"tennis-lab-merge-gate-{launch_id}"
    forward = [f"--setenv={name}" for name in FORWARDED_ENV if name in os.environ]
    # In particular, a manager-wide AGENT_AUTO_MERGE must not enable a launch
    # whose caller left it unset. Checkout lock descriptors are process-local.
    unset = [
        *(name for name in FORWARDED_ENV if name not in os.environ),
        *sorted(GIT_REPOSITORY_ENV),
        "PYTHONHOME",
        GENERATION_FD_ENV,
        "TENNIS_LAB_CHECKOUT_ROOT",
        "TENNIS_LAB_CHECKOUT_FD",
        "TENNIS_LAB_CHECKOUT_PARENT_FD",
        "TENNIS_LAB_CHECKOUT_PARENT_DIRECTORY",
    ]
    for name in ("TRAINING_QUEUE_DIR", LOCAL_JOB_ENV_VAR):
        if value := os.environ.get(name):
            forward.append(f"--setenv={name}={Path(value).resolve()}")
        else:
            unset.append(name)
    result = subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            f"--unit={unit}",
            "--service-type=notify",
            "--expand-environment=no",
            "--property=TimeoutStartSec=30s",
            "--property=UMask=0077",
            # Git commands still use the registered repository. Every ops
            # entry point and Python import uses the service's fixed source.
            f"--property=WorkingDirectory=-{repository}",
            f"--property=StandardOutput=append:{log}",
            f"--property=StandardError=append:{log}",
            f"--property=UnsetEnvironment={' '.join(unset)}",
            *setup,
            *forward,
            "--",
            *command,
        ],
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
        env=detached_environment(),
    )
    if result.returncode:
        raise ValueError(
            f"user service {unit} failed to start; inspect {log}: "
            f"{result.stderr.strip()[:600]}"
        )


def require_checkout(state_path: Path, launch_id: str, repository: Path) -> None:
    context = current()
    checkout = _checkout(state_path, launch_id)
    if launcher_active():
        common = common_directory(context.repo_root)
    else:
        if checkout != context.code_root:
            raise ValueError("start the merge controller service from its pinned worktree")
        git_dir, raw_common, branch = git(
            "rev-parse",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
            "--abbrev-ref",
            "HEAD",
            cwd=context.code_root,
        ).splitlines()
        if git_dir == raw_common or branch != b"HEAD":
            raise ValueError("merge controller checkout must be a detached worktree")
        common = Path(os.fsdecode(raw_common))
    if Path.cwd() != repository.resolve() or common != common_directory(repository):
        raise ValueError("merge controller repository differs from its saved checkout")
    if not os.environ.get("NOTIFY_SOCKET"):
        raise ValueError("merge controller service needs a systemd notification socket")
