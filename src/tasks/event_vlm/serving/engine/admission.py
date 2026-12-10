"""Require membership in the repository queue's active exclusive workload."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import completion_path, regular


def queue_root() -> Path:
    git_dir = subprocess.check_output(
        [
            "git",
            "-C",
            str(PROJECT_ROOT),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        text=True,
    ).strip()
    return Path(git_dir).parent / ".training_queue"


def _fields(path: Path) -> dict[str, str]:
    if not regular(path):
        return {}
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def require_admission(root: Path) -> str:
    run = os.environ.get("TENNIS_RUN_ID", "")
    job = f"{run}.job"
    message = "Use enqueue to start vLLM in an active training queue allocation (resource=all)"
    try:
        state_path = root / "state" / completion_path(root, job).stem
        if Path(os.environ.get("TENNIS_REPRO_DIR", "")) != root / "repro" / run:
            raise ValueError(message)
        if not regular(root / "running" / job):
            raise ValueError(message)
        state = _fields(state_path.with_name(f"{state_path.name}.state"))
        owner = _fields(state_path.with_name(f"{state_path.name}.owner"))
        leader = os.getsid(0)
        wrapper = int(owner["pid"])
        # /proc stat fields following comm start at field 3.
        leader_stat = Path(f"/proc/{leader}/stat").read_text().rsplit(")", 1)[1].split()
        wrapper_stat = (
            Path(f"/proc/{wrapper}/stat").read_text().rsplit(")", 1)[1].split()
        )
        if (
            (state["state"], state["resource"], state["slot"])
            != ("running", "all", "all")
            or state["pid"] != state["pgid"]
            or int(state["pgid"]) != leader
            or os.getpgrp() != leader
            or int(leader_stat[1]) != wrapper
            or wrapper_stat[19] != owner["start_time"]
            or owner["job"] != job
        ):
            raise ValueError(message)
    except (OSError, IndexError, KeyError, ValueError) as exc:
        raise RuntimeError(message) from exc
    return run
