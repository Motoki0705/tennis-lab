"""Verify the Bash command line before it reaches the control comparison."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize("resume", [False, True])
def test_sequence_control_launcher_passes_only_parser_arguments(
    tmp_path: Path,
    resume: bool,
) -> None:
    # Stub Compose and timeout so the test needs neither the fixed V6 data nor a DB.
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/bash\n"
        'case "$4" in up) test "$RESUME" = no ;; port) echo 127.0.0.1:54321 ;; *) exit 1 ;; esac\n',
        encoding="utf-8",
    )
    timeout = tmp_path / "timeout"
    timeout.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\n", encoding="utf-8")
    for stub in (docker, timeout):
        stub.chmod(0o700)

    run = Path("knowledge/runs/run-i3449-sequence-error-propagation")
    overlay, meiji, players, review, output = (
        str(tmp_path / name)
        for name in (
            "overlay",
            "Meiji V6",
            "match-default.json",
            "C21 review",
            "output",
        )
    )
    resume_args = [
        "--saved-controls",
        str(tmp_path / "saved controls"),
        "--saved-receipt-sha256",
        "a" * 64,
        "--prior-wall-seconds",
        "406.043",
    ]
    args = ["--resume-c15", *resume_args] if resume else []
    script = ["resume_c15.py"] if resume else ["control_parity.py", "parity"]
    result = subprocess.run(
        [
            "bash",
            str(PROJECT_ROOT / run / "parity.sh"),
            overlay,
            meiji,
            players,
            review,
            output,
            "fixture",
            *args,
        ],
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "RESUME": "yes" if resume else "no",
        },
        capture_output=True,
        check=True,
    )
    assert result.stdout.decode().split("\0")[:-1] == [
        "21600",
        ".venv/bin/python",
        "-B",
        str(run / script[0]),
        *script[1:],
        "--meiji",
        meiji,
        "--players",
        players,
        "--fixed-c18",
        f"{review}/audit/c18-observed-facts.json",
        "--fixed-statistics",
        f"{review}/meiji/statistics.json",
        "--output",
        output,
        "--compose-project",
        "fixture",
        *(resume_args if resume else []),
    ]
