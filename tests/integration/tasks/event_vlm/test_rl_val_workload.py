from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize(
    ("task", "mode", "batch", "n", "temperature"),
    [
        ("a1", "greedy", "32", "1", "0.0"),
        ("a1", "sampled", "16", "8", "0.7"),
        ("db-qa", "greedy", "24", "1", "0.0"),
        ("db-qa", "sampled", "16", "8", "0.7"),
    ],
)
def test_meiji_ia_command_pins_the_comparison(
    tmp_path: Path, task: str, mode: str, batch: str, n: str, temperature: str
) -> None:
    intercept = tmp_path / "record_command"
    intercept.write_text("exec() { printf '%s\\0' \"$@\"; }\n", encoding="utf-8")
    checkpoint = str(tmp_path / "merged weights")
    pin = "a" * 64
    completed = subprocess.run(
        [
            "bash",
            "src/tasks/event_vlm/evaluation/meiji_ia_rl_val.sh",
            task,
            mode,
            checkpoint,
            pin,
        ],
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "USER": "eval-user",
            "BASH_ENV": str(intercept),
            "LSB_JOBID": "1234",
            "TENNIS_MEIJI_IA_OUTPUT_DIR": str(tmp_path),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    argv = completed.stdout.rstrip("\0").split("\0")
    options = {"--checkpoint": checkpoint, "--expected-model-files-sha256": pin}
    assert argv[0] == "/hpc_share/eval-user/eval-3585/vllm-venv/bin/python"
    if task == "a1":
        assert argv[1:5] == ["-u", "-m", "src.tasks.event_vlm.evaluation", "rl-val"]
        options["--sha256"] = (
            "e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db"
        )
    else:
        assert argv[1:5] == ["-u", "-m", "src.tasks.event_vlm.db_qa", "eval-vllm"]
        assert "--enable-thinking" in argv and "--legacy-val-bundle" in argv
        options.update(
            {
                "--records-sha256": "65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543",
                "--bundle-sha256": "37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c",
            }
        )
    options.update(
        {
            "--batch-size": batch,
            "--max-length": "11920",
            "--max-new-tokens": "5120",
            "--max-num-batched-tokens": "32768",
            "--n-samples": n,
            "--temperature": temperature,
            "--output": str(tmp_path / f"{task}-{mode}"),
        }
    )
    if mode == "sampled":
        options.update({"--top-p": "0.8", "--top-k": "20", "--seed": "0"})
    for flag, value in options.items():
        assert argv.count(flag) == 1
        assert argv[argv.index(flag) + 1] == value
