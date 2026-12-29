"""Only render the local plan of the stages of a match. Nothing is submitted."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
ENTRY = "src/tasks/mono_scene_fm/scripts/meiji/submit.sh"


def plan(arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", ENTRY, "plan", "match", *arguments.split()],
        cwd=REPO,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("arguments", "minutes"),
    [
        ("people match_006 undecided-split", "90"),
        ("drawn match_007 rtmpose-x undecided-split", "30"),
        ("drawn match_001 vitpose-h", "30"),
        ("bodies match_007 pytorch undecided-split", "60"),
        ("bodies match_001 match-build", "60"),
        ("bodies-trial match_001 match-build clip_005", "60"),
    ],
)
def test_the_job_gets_the_match_the_model_and_the_split(
    arguments: str, minutes: str
) -> None:
    command = shlex.split(plan(arguments).stdout)
    assert command[command.index("--wall-minutes") + 1] == minutes
    stage, match = arguments.split()[:2]
    assert command[command.index("--outputs") + 1].endswith(f"/{match}-{stage}")
    script = "src/tasks/mono_scene_fm/scripts/meiji/match_people.sh"
    assert command[command.index(script) + 1 :] == arguments.split()


@pytest.mark.parametrize(
    "arguments",
    [
        "people match_006",  # nobody has decided on the split of a record
        "people match_006 vitpose-h",
        "people match_006 vitpose-h undecided-split",
        "drawn match_007",  # no model
        "drawn match_007 vitpose",
        "drawn 007 rtmpose-x",
        "bodies match_007 rtmpose-x",
        "bodies match_007 undecided-split",  # no runtime
        "bodies match_007 pytorch undecided",
        "bodies match_007 pytorch clip_005",
        "bodies-trial match_007 pytorch",
        "players match_007",
    ],
)
def test_an_unclear_request_gives_no_plan(arguments: str) -> None:
    result = plan(arguments)
    assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize(
    ("script", "arguments", "stage", "name"),
    [
        (
            "match_people.sh",
            "drawn match_007 rtmpose-x",
            "match_poses drawn",
            "drawn",
        ),
        (
            "match_people.sh",
            "bodies-trial match_001 pytorch clip_005",
            "match_poses bodies",
            "bodies-trial",
        ),
        ("meiji3_people.sh", "bodies", "people recover", "bodies"),
        ("meiji3_people.sh", "fills", "fill_poses --boxes", "drawn"),
    ],
)
def test_a_stage_writes_straight_to_the_results_on_the_shared_disk(
    script: str, arguments: str, stage: str, name: str, tmp_path: Path
) -> None:
    """A stand-in for Python prints its arguments. Nothing else is replaced, but for the
    checksum of a manifest that only the server has."""
    root = tmp_path / "root"
    for path, lines in (
        (root / "venv/bin/python", 'echo "$*"'),
        (tmp_path / "bin/sha256sum", "cat > /dev/null; echo abc -"),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(f"#!/usr/bin/env bash\n{lines}\n")
        path.chmod(0o755)
    text = (REPO / "src/tasks/mono_scene_fm/scripts/meiji" / script).read_text()
    here = tmp_path / script
    here.write_text(text.replace("/hpc_share/$USER", str(tmp_path / "share")))
    (tmp_path / "stages.sh").symlink_to(
        REPO / "src/tasks/mono_scene_fm/scripts/meiji/stages.sh"
    )
    manifest = tmp_path / "share/data/mono_scene_fm/meiji3/videos/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    environment = dict(
        os.environ,
        PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        USER="player1",
        LSB_JOBID="1",
        LSB_QUEUE="gpu",
        TENNIS_MEIJI_IA_ROOT=str(root),
        TENNIS_MEIJI_IA_OUTPUT_DIR=str(tmp_path / "out"),
        TENNIS_LAB_DINO_EXTENSION=str(tmp_path),
    )
    words = arguments.split() + [""] * (script == "meiji3_people.sh")
    shown = subprocess.check_output(
        ["bash", str(here), *words], cwd=REPO, env=environment, text=True
    )
    command, summary = shown.splitlines()
    assert command.startswith(f"-u -m src.tasks.mono_scene_fm.multiview.{stage}")
    assert f"--output {tmp_path / 'out' / name} --external " in command
    assert summary.startswith(f"[people] {stage.split()[0]} ")
    assert f" {tmp_path / 'out' / name}: " in summary
