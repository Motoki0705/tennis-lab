"""No test of ``mono_scene_fm`` may reach a real Drive.

Jobs publish their records with ``rclone``, also when they fail, and a developer's machine
has a login for it. So a test whose job fails unexpectedly would write to that Drive.

Here every ``rclone`` that a test, its shell scripts or its child processes start by name
is a stand-in, which refuses and leaves a record. A test with such a record fails, even if
the code that called it went on. A test with a stand-in of its own puts it further in
front on ``PATH``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

SCRIPT = """#!/bin/sh
printf '%s\\n' "$*" >> "{record}"
echo "rclone $*: refused, this is a test" >&2
exit 1
"""


@contextmanager
def forbidden_rclone(directory: Path) -> Iterator[Path]:
    """Fail at the end if ``rclone`` was called. ``directory`` may be used again."""
    record, script = directory / "calls.txt", directory / "rclone"
    record.unlink(missing_ok=True)
    script.write_text(SCRIPT.format(record=record))
    script.chmod(0o755)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
        # One that is started by its full path finds no login either.
        patch.setenv("RCLONE_CONFIG", str(directory / "no-login.conf"))
        yield script
    if record.exists():
        pytest.fail(f"The test called the real rclone:\n{record.read_text()}")


@pytest.fixture(scope="session")
def _rclone_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("no-rclone")


@pytest.fixture(autouse=True)
def no_rclone(_rclone_directory: Path) -> Iterator[Path]:
    with forbidden_rclone(_rclone_directory) as script:
        yield script
