"""Only render the local plan. Never invoke the submission or GPU checks."""

import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
ENTRY = "src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh"


@pytest.mark.parametrize(
    ("arguments", "shared"),
    [
        ("train m001-qwen4-v1 match001-v1 fm_d384_l6", False),
        ("train-group match001-v1 1 e003a e003b", False),
        ("train-group match001-v1 3 e003a e003b e003d e003e e003f", True),
        ("evaluate-group match001-v1 2 e003a@20261222T015100Z-00ff", True),
        ("time-group match001-v1 2 e003c", True),
    ],
)
def test_only_parallel_groups_request_sharing(arguments: str, shared: bool) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *arguments.split()], cwd=REPO, text=True, timeout=5
    )
    command = shlex.split(plan)
    options = command[: command.index("--")]
    assert command.count("--gpu-mode") == int(shared)
    if shared:
        assert options[options.index("--gpu-mode") + 1] == "shared"
