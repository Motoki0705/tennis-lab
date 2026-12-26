"""Only render the local plan of the stages of a match. Nothing is submitted."""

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
