from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-codetr-dinov3-detection"
)


@pytest.mark.parametrize("failure", ["", "build", "parity"])
def test_four_gib_qualification_runs_parity_only_for_a_built_plan(tmp_path, failure):
    entrypoint = tmp_path / "codino_trt16_qualify.sh"
    entrypoint.write_bytes((RUN / entrypoint.name).read_bytes())
    (tmp_path / "codino_run.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\t%s\\n' "$1" "$2" >> "$ATTEMPTS"
if [[ $1 == codino-swin-l && $2 == "$FAILURE" ]]; then
    printf 'Exceeded mem budget of 123. Need 456\\n'
    exit 7
fi
"""
    )
    out = tmp_path / "out"
    inputs = tmp_path / "timing inputs"
    repro = tmp_path / "repro"
    repro.mkdir()
    attempts = tmp_path / "attempts.txt"
    swin = out / "codino-swin-l" / "trt-workspace-4gib"
    vit = out / "codino-vit-l" / "trt-workspace-4gib"
    for path in (swin, vit):
        (path / "engine-b1").mkdir(parents=True)

    result = subprocess.run(
        ["bash", str(entrypoint), str(out), str(inputs)],
        env={
            **os.environ,
            "TENNIS_RUN_ID": "test-job",
            "TENNIS_REPRO_DIR": str(repro),
            "ATTEMPTS": str(attempts),
            "FAILURE": failure,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    expected = ["codino-swin-l\tbuild", "codino-vit-l\tbuild", "codino-vit-l\tparity"]
    if failure != "build":
        expected.insert(1, "codino-swin-l\tparity")
    assert attempts.read_text().splitlines() == expected
    assert result.returncode == bool(failure)
    assert (repro / "output_dir.txt").read_text().strip() == str(out)
    if failure == "build":
        assert (
            "Exceeded mem budget of 123. Need 456"
            in (swin / "build-b1.log").read_text()
        )
        assert "Exceeded mem budget of 123. Need 456" in result.stdout
