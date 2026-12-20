"""A pinned previous generation lacks the new research entry."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("pinned", [False, True])
def test_standalone_research_launcher_uses_new_checkout_during_migration(
    tmp_path: Path, pinned: bool
) -> None:
    root = Path(__file__).resolve().parents[3]
    launcher = tmp_path / ".local/bin/tl"
    launcher.parent.mkdir(parents=True)
    launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    launcher.chmod(0o700)
    if pinned:
        pin = tmp_path / ".config/agent-workflows/legacy-generation"
        pin.parent.mkdir(parents=True)
        pin.write_text("000001-000000000001\n")
    output = subprocess.check_output(
        [
            "/usr/bin/env",
            "-i",
            f"HOME={tmp_path}",
            "PATH=/usr/bin:/bin",
            "bash",
            root / ".agents/ops/lib/research_run.sh",
            "status",
            "--run-dir",
            "some dir",
        ],
        text=True,
        cwd=tmp_path,
    )
    expected = ["--dev", str(root)] if pinned else []
    assert output.splitlines() == [
        *expected,
        "research-run",
        "status",
        "--run-dir",
        "some dir",
    ]
