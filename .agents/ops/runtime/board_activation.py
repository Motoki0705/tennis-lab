"""Keep generations predating the board and Herdr compatibility rollout out."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from board.errors import BoardError
from lib.git_environment import git_environment

from .context import GENERATION_ID, SOURCE_SHA, RuntimeContext

# Main's merge of the Herdr/hook compatibility stage, after the v8 readers.
COMPATIBLE_FROM = "c5508b3120313540adfdf1d6fe9ed734849c117f"
_FIXED_UNITS = (
    "tennis-lab-merge-gate-*",
    "tennis-lab-worker-wait-*",
    "tennis-lab-local-job-*",
)


def _predecessor(home: Path) -> str | None:
    for pointer in ("active", "active.disabled"):
        try:
            target = os.readlink(home / pointer)
        except FileNotFoundError:
            continue
        prefix, separator, generation = target.partition("/")
        if (
            prefix != "generations"
            or not separator
            or not GENERATION_ID.fullmatch(generation)
        ):
            raise BoardError("could not verify the active board-compatible generation")
        return generation
    return None


def _compatible(context: RuntimeContext, generation: Path) -> bool:
    manifest = json.loads((generation / ".tl-generation.json").read_bytes())
    sha = manifest.get("source_sha")
    if (
        manifest.get("id") != generation.name
        or not isinstance(sha, str)
        or not SOURCE_SHA.fullmatch(sha)
        or not generation.name.endswith(sha[:12])
    ):
        raise BoardError("could not verify a generation's source for board migration")
    result = subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "-C",
            str(context.repo_root),
            "merge-base",
            "--is-ancestor",
            COMPATIBLE_FROM,
            sha,
        ],
        env={**git_environment(), "GIT_NO_LAZY_FETCH": "1"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=5,
        check=False,
    )
    return result.returncode == 0


def _systemd(*args: str) -> str:
    return subprocess.run(
        ["systemctl", "--user", "--no-pager", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
        check=True,
    ).stdout


def _check_fixed_services(incompatible: set[str]) -> None:
    if not incompatible:
        return
    # An accepted transient unit can be between ExecStart and ExecStopPost
    # with neither process holding a directory lock at this instant.
    try:
        units = _systemd(
            "list-units",
            "--plain",
            "--no-legend",
            "--full",
            "--state=active,activating,deactivating,reloading,refreshing",
            *_FIXED_UNITS,
        )
        names = [line.split()[0] for line in units.splitlines() if line.strip()]
        if not names:
            return
        commands = _systemd("show", "-p", "ExecStart", "-p", "ExecStopPost", *names)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise BoardError("could not verify fixed-generation services") from None
    for command in commands.splitlines():
        if command not in ("", "ExecStart=", "ExecStopPost="):
            match = re.search(r"\s--generation\s+([^ ;]+)", command)
            if match is None:
                raise BoardError(
                    "could not verify the generation of a fixed-generation service"
                )
            if match[1] in incompatible:
                raise BoardError(
                    f"a fixed-generation service still uses the old board schema ({match[1]})"
                )


@contextmanager
def guard(context: RuntimeContext) -> Iterator[bool]:
    """Require compatible active code and fence incompatible launches through commit."""
    home = context.runtime_home
    with ExitStack() as locks:
        try:
            predecessor = _predecessor(home)
            generations = home / "generations"
            if predecessor is not None and not _compatible(
                context, generations / predecessor
            ):
                raise BoardError(
                    f"active generation {predecessor} must include the board and Herdr compatibility stages"
                )
            incompatible = set()
            # Supervisor holds update.lock, so GC and pointer changes are excluded.
            # The Launcher and its descendants hold a shared flock on the directory.
            for generation in sorted(generations.iterdir()):
                if (
                    not GENERATION_ID.fullmatch(generation.name)
                    or generation.name in (context.generation, predecessor)
                    or _compatible(context, generation)
                ):
                    continue
                fd = os.open(generation, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                locks.callback(os.close, fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise BoardError(
                        f"a fixed-generation process still uses the old board schema ({generation.name})"
                    ) from None
                incompatible.add(generation.name)
            _check_fixed_services(incompatible)
        except BoardError:
            raise
        except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
            raise BoardError(
                "could not verify board migration generation readiness"
            ) from None
        yield predecessor is not None
