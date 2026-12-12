#!/usr/bin/env python3
"""Rehearse docs/installation in an independent clone and stop before inference.

Run with system python3. Every executed Python project command uses the newly
synced clone's .venv. User-acquired third-party files are read from an explicit
checkpoint root, verified, copied (never linked), and verified again.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

SAMPLE_PIPELINE_OVERRIDES = ("event_detection.method=rule",)


def gpu_commands(repo: Path) -> tuple[str, str]:
    """Return shell-safe, explicit commands for the sample and its visualization."""
    prefix = f"cd {shlex.quote(str(repo))} && "
    python = shlex.quote(str(repo / ".venv/bin/python"))
    pipeline = (f"{prefix}source {shlex.quote(str(repo / '.spin/scene.env'))} && "
                "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
                f"{python} -m src.tennis_scene.scripts.run_pipeline "
                "output_directory=tennis_scene/generate/clean_install output_name=scene "
                f"cache.directory=tennis_scene/cache/clean_install {shlex.join(SAMPLE_PIPELINE_OVERRIDES)}")
    visualization = (f"{prefix}CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg {python} "
                     "-m src.tennis_scene.scripts.visualization "
                     "input=tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/scene.npz "
                     "output=tennis_scene/visualize/clean_install/scene.mp4 "
                     "style.player_representation=smpl")
    return pipeline, visualization


def prepare(args: argparse.Namespace) -> None:
    workspace: Path = args.workspace.resolve()
    if workspace.exists():
        raise FileExistsError(f"Use a new workspace; existing runs are never overwritten: {workspace}")
    source_root: Path = args.local_checkpoint_root.resolve(strict=True)
    workspace.mkdir(parents=True)
    repo = workspace / "repo"
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "MAX_JOBS": "2", "UV_CACHE_DIR": str(workspace / "cache/uv"),
           "HF_HOME": str(workspace / "cache/huggingface"), "HF_HUB_DISABLE_PROGRESS_BARS": "1",
           "TORCH_HOME": str(workspace / "cache/torch"), "XDG_CACHE_HOME": str(workspace / "cache"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    # Do not inherit an extension or a Python environment from the caller.
    for variable in ("PYTHONPATH", "TENNIS_LAB_DINO_EXTENSION", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT",
                     "PYTHONHOME", "PYTHONPYCACHEPREFIX", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                     "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE"):
        env.pop(variable, None)
    report: dict[str, Any] = {"status": "running", "gpu_executed": False, "steps": [], "workspace": str(workspace)}
    started = time.monotonic()

    def save() -> None:
        report["elapsed_seconds"] = time.monotonic() - started
        (workspace / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(name: str, command: list[str], *, cwd: Path = workspace) -> str:
        step: dict[str, Any] = {"name": name, "command": command, "cwd": str(cwd)}
        report["steps"].append(step)
        save()
        print(f"[{name}] {shlex.join(command)}", flush=True)
        tick = time.monotonic()
        log = workspace / f"{name}.log"
        with log.open("w") as output:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
        step.update(seconds=time.monotonic() - tick, exit_code=result.returncode, log=str(log))
        save()
        if result.returncode:
            raise RuntimeError(f"{name} failed with exit {result.returncode}; see {log}")
        return log.read_text()

    try:
        run("clone", ["git", "clone", "--no-local", "--no-checkout", args.repository, str(repo)])
        run("checkout", ["git", "checkout", "--detach", args.revision], cwd=repo)
        report["commit"] = run("commit", ["git", "rev-parse", "HEAD"], cwd=repo).strip()
        # No inherited symlink to the main environment is ever installed.
        if (repo / ".venv").exists() or (repo / ".venv").is_symlink():
            raise FileExistsError("Fresh clone unexpectedly contains .venv")
        run("scene-setup", ["bash", ".spin/bootstrap.sh", "--profile", "scene", "--no-hooks",
                            "--assets-from", str(source_root), "--cuda-home", str(args.cuda_home.resolve()),
                            "--cuda-arch", args.cuda_arch], cwd=repo)
        (setup_logs,) = (repo / "outputs/spin-setup").glob("run.*")
        report["setup_logs"] = str(setup_logs)
        report["preflight_log"] = str(setup_logs / "preflight.log")
        report["tensorrt_engines_log"] = str(setup_logs / "tensorrt-engines.log")
        report["local_asset_copies"] = json.loads((setup_logs / "local-assets.json").read_text(encoding="utf-8"))
        python = str(repo / ".venv/bin/python")
        run("python-environment", [python, "-c",
            "import sys,torch; from pathlib import Path; "
            "assert Path(sys.prefix) == Path.cwd()/'.venv'; assert not Path('.venv').is_symlink(); "
            "print(sys.prefix); print(torch.__version__,torch.version.cuda)"], cwd=repo)
        run("git-status", ["git", "status", "--short", "--untracked-files=all"], cwd=repo)
        pipeline, visualization = gpu_commands(repo)
        for filename, command in (("run_pipeline.sh", pipeline), ("visualize.sh", visualization)):
            (workspace / filename).write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + command + "\n")
        report.update(status="ready_for_gpu", pipeline_command=pipeline, visualization_command=visualization,
                      disk_apparent_bytes=int(subprocess.check_output(["du", "-sb", str(workspace)], text=True).split()[0]),
                      disk_allocated_bytes=int(subprocess.check_output(["du", "-sB1", str(workspace)], text=True).split()[0]))
        save()
        print(f"Ready for the parent to enqueue (scene reconstruction has not run):\nbash {shlex.quote(str(workspace / 'run_pipeline.sh'))}")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repository", default="https://github.com/Motoki0705/tennis-lab.git")
    parser.add_argument("--revision", required=True, help="Commit to rehearse; it must exist in the clone")
    parser.add_argument("--local-checkpoint-root", type=Path, required=True, help="User-acquired assets for this rehearsal only")
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--cuda-arch", required=True, help="Explicit TORCH_CUDA_ARCH_LIST, e.g. 12.0 for RTX 5060 Ti")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
