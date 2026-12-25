"""The gpu queue of the server has one job slot per host. Only render the plan."""

import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
ENTRY = "src/tasks/mono_scene_fm/scripts/meiji/submit.sh"
STAGES = [
    *(f"{s} m001-qwen4-v1 1024" for s in ("s0", "s1", "s1diag", "s2", "all")),
    *("smoke q35", "subset q38", "extremes da3", "all dinov3", "all vjepa"),
    *(f"e020 {s}" for s in ("val", "a512", "a768", "a1024", "b1024")),
    *("e021 pilot", "e027 pilot", "e026 vjepa"),
    *(f"e028 {s}{t}" for s in ("vjepa", "ball", "people") for t in ("-trial", "")),
    "e028 bodies",
    "e028 fills",
]


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_asks_for_the_only_slot(stage: str) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *stage.split()], cwd=REPO, text=True, timeout=5
    )
    command = shlex.split(plan)
    options = command[: command.index("--")]
    # The submission tool asks for eight CPUs by default: such a job never starts.
    assert options.count("--cpus") == 1
    assert options[options.index("--cpus") + 1] == "1"
