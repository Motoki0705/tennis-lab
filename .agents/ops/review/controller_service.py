"""Run each merge controller as a user service pinned to the caller's generation."""

from __future__ import annotations

import os
import re
import subprocess
import uuid
from pathlib import Path

from lib.d_capacity import CONFIG_ENV
from lib.git_environment import GIT_REPOSITORY_ENV, common_directory
from parent.local_jobs import LOCAL_JOB_ENV_VAR
from runtime.context import (
    GENERATION_FD_ENV,
    HOME_ENV,
    child_command,
    current,
    detached_environment,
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


def launch(state_path: Path, repository: Path) -> None:
    launch_id = uuid.uuid4().hex
    context = current()
    common = common_directory(context.repo_root)
    if not repository.is_absolute() or common_directory(repository) != common:
        raise ValueError("merge controller state belongs to another Git repository")
    args = ["--state", str(state_path), "--launch-id", launch_id]
    setup = [f"--setenv={HOME_ENV}={context.runtime_home}"]
    command = child_command("merge-gate", *args).argv
    log = state_path.with_name("controller.log")
    unit = f"tennis-lab-merge-gate-{launch_id}"
    forward = [f"--setenv={name}" for name in FORWARDED_ENV if name in os.environ]
    # In particular, a manager-wide AGENT_AUTO_MERGE must not enable a launch
    # whose caller left it unset. The generation descriptor is process-local.
    unset = [
        *(name for name in FORWARDED_ENV if name not in os.environ),
        *sorted(GIT_REPOSITORY_ENV),
        "PYTHONHOME",
        GENERATION_FD_ENV,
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


def require_service(launch_id: str, repository: Path) -> None:
    """The controller runs in the unit launch() started for this repository."""
    if not re.fullmatch(r"[0-9a-f]{32}", launch_id):
        raise ValueError("invalid merge controller launch ID")
    common = common_directory(current().repo_root)
    if Path.cwd() != repository.resolve() or common != common_directory(repository):
        raise ValueError("merge controller repository differs from its saved checkout")
    if not os.environ.get("NOTIFY_SOCKET"):
        raise ValueError("merge controller service needs a systemd notification socket")
