"""The standalone research launcher always starts the active tl generation."""

import subprocess
from pathlib import Path


def test_standalone_research_launcher_uses_the_active_generation(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[3]
    launcher = tmp_path / ".local/bin/tl"
    launcher.parent.mkdir(parents=True)
    launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    launcher.chmod(0o700)
    # A file left from the retired migration must not switch to this checkout.
    marker = tmp_path / ".config/agent-workflows/legacy-generation"
    marker.parent.mkdir(parents=True)
    marker.write_text("000001-000000000001\n")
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
    assert output.splitlines() == ["research-run", "status", "--run-dir", "some dir"]
