"""The rehearsal delegates preparation to the cloned checkout and stops there."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize("bootstrap_exit", [0, 17])
def test_clean_install_delegates_to_scene_bootstrap_in_isolated_clone(
    tmp_path: Path, bootstrap_exit: int
) -> None:
    origin = tmp_path / "source"
    origin.mkdir()
    assets = tmp_path / "user acquired assets"
    assets.mkdir()
    workspace = tmp_path / "verification '$(command)'"
    toolkit = tmp_path / "cuda"
    setup_args = f"--profile scene --no-hooks --assets-from {assets} --cuda-home {toolkit} --cuda-arch 8.6"
    (origin / ".spin").mkdir()
    (origin / ".spin/bootstrap.sh").write_text(
        f"""#!/bin/bash
set -euo pipefail
[[ ! -e .venv ]]
[[ $CUDA_VISIBLE_DEVICES == '0' ]]
[[ ! -v PYTHONPATH && ! -v TENNIS_LAB_DINO_EXTENSION && ! -v UV_PROJECT_ENVIRONMENT && ! -v VIRTUAL_ENV ]]
[[ $UV_CACHE_DIR == {shlex.quote(str(workspace / "cache/uv"))} ]]
[[ $HF_HOME == {shlex.quote(str(workspace / "cache/huggingface"))} && ! -v HF_HUB_CACHE ]]
[[ $* == {shlex.quote(setup_args)} ]]
if (( {bootstrap_exit} )); then exit {bootstrap_exit}; fi
mkdir -p .venv/bin outputs/spin-setup/run.fake
printf '#!/bin/sh\\nprintf "%s\\\\n" "$PWD/.venv"\\n' > .venv/bin/python
chmod +x .venv/bin/python
printf '{{"status":"ok"}}\\n' > outputs/spin-setup/run.fake/preflight.log
printf 'Verified engine bundles\\n' > outputs/spin-setup/run.fake/tensorrt-engines.log
printf '[]\\n' > outputs/spin-setup/run.fake/local-assets.json
printf '# fixture environment\\n' > .spin/scene.env
""",
        encoding="utf-8",
    )

    def git(*args: str) -> str:
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=Tester",
                "-c",
                "user.email=test@example.org",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=origin,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", ".spin/bootstrap.sh")
    git("commit", "-qm", "Fixture bootstrap")
    revision = git("rev-parse", "HEAD")
    environment = {
        **os.environ,
        "PYTHONPATH": str(tmp_path / "foreign"),
        "VIRTUAL_ENV": str(origin / ".venv"),
        "TENNIS_LAB_DINO_EXTENSION": str(origin / "old.so"),
        "HF_HUB_CACHE": str(origin / "hf-cache"),
        "UV_PROJECT_ENVIRONMENT": str(origin / ".venv"),
        "CUDA_VISIBLE_DEVICES": "0",
    }
    command = [
        sys.executable,
        "-B",
        str(PROJECT_ROOT / "scripts/prepare_clean_install.py"),
        "--workspace",
        str(workspace),
        "--repository",
        str(origin),
        "--revision",
        revision,
        "--local-checkpoint-root",
        str(assets),
        "--cuda-home",
        str(toolkit),
        "--cuda-arch",
        "8.6",
    ]
    result = subprocess.run(
        command, env=environment, check=False, capture_output=True, text=True
    )
    report = json.loads((workspace / "preparation.json").read_text())
    assert report["commit"] == revision and report["gpu_executed"] is False
    assert "--no-local" in report["steps"][0]["command"]
    assert report["steps"][3]["name"] == "scene-setup"
    assert report["steps"][3]["exit_code"] == bootstrap_exit, (
        result.stdout,
        result.stderr,
    )
    assert not (origin / ".venv").exists()
    if bootstrap_exit:
        assert result.returncode != 0 and report["status"] == "failed"
        assert not (workspace / "run_pipeline.sh").exists()
        return

    assert result.returncode == 0, (result.stdout, result.stderr)
    assert report["status"] == "ready_for_gpu"
    assert json.loads(Path(report["preflight_log"]).read_text()) == {"status": "ok"}
    assert Path(report["tensorrt_engines_log"]).is_file()
    repo = workspace / "repo"
    pipeline = shlex.split(report["pipeline_command"])
    assert pipeline[:5] == [
        "cd",
        str(repo),
        "&&",
        "source",
        str(repo / ".spin/scene.env"),
    ]
    assert (
        str(repo / ".venv/bin/python") in pipeline
        and "event_detection.method=rule" in pipeline
    )
    assert (
        "src.tennis_scene.scripts.run_pipeline" in pipeline
        and "CUDA_VISIBLE_DEVICES=" not in pipeline
    )
    assert "CUDA_VISIBLE_DEVICES=" in shlex.split(report["visualization_command"])
    assert "style.player_representation=smpl" in report["visualization_command"]
    existing = subprocess.run(
        command, env=environment, check=False, capture_output=True, text=True
    )
    assert existing.returncode != 0 and "Use a new workspace" in existing.stderr
    assert json.loads((workspace / "preparation.json").read_text()) == report
