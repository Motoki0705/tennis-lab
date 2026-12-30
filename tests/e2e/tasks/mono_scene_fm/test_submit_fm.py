"""Only render the local plan. Never invoke the submission or GPU checks."""

import shlex
import subprocess
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.allmatch.job import LIMIT_HOURS

REPO = Path(__file__).resolve().parents[4]
ENTRY = "src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh"


@pytest.mark.parametrize(
    ("arguments", "shared"),
    [
        (
            "train-group match001-v1 3 --feature-placement pinned "
            "e017-vjepa-x0-temporal e019-vjepa-half e017-vjepa-x0 e018-vjepa-videodrop",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e017-vjepa-x0-temporal@20261224T015100Z-00ff "
            "e019-vjepa-half@20261224T015100Z-00ff e017-vjepa-x0@20261224T015100Z-00ff "
            "e018-vjepa-videodrop@20261224T015100Z-00ff",
            False,
        ),
        ("train m001-qwen4-v1 match001-v1 fm_d384_l6", False),
        ("train-group match001-v1 1 --feature-placement host e003a e003b", False),
        (
            "train-group match001-v1 3 --feature-placement gpu e003a e003b e003d e003e e003f",
            True,
        ),
        ("evaluate-group match001-v1 1 e003a@20261222T015100Z-00ff", False),
        ("train-group match001-v1 1 --feature-placement gpu e010d-fm", True),
        ("evaluate-group match001-v1 1 e010d-fm@20261223T015100Z-00ff", False),
        ("time-group match001-v1 3 --feature-placement gpu e003c", True),
        ("train-group match001-v1 1 --feature-placement gpu e003c", True),
        ("time-group match001-v1 1 --feature-placement host e003c", False),
        ("time-group match001-v1 1 --feature-placement pinned e004-27b-fm", True),
        ("time-group match001-v1 2 --feature-placement pinned e005-dinov3-fm", True),
        (
            "time-group match001-v1 3 --feature-placement pinned e011-vjepa-diffusion",
            True,
        ),
        (
            "train-group match001-v1 3 --feature-placement pinned "
            "e005-vjepa-fm e005-vjepa-diffusion e011-vjepa-fm e011-vjepa-diffusion",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e011-vjepa-fm@20261223T015100Z-00ff "
            "e011-vjepa-diffusion@20261223T015100Z-00ff",
            False,
        ),
        ("time-group match001-v1 3 --feature-placement gpu e004-4b-fm", True),
        (
            "train-group match001-v1 3 --feature-placement gpu e012a-fm e012b-fm e012b-diffusion e012c-fm",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e012a-fm@20261223T015100Z-00ff "
            "e012b-fm@20261223T015100Z-00ff e012b-diffusion@20261223T015100Z-00ff "
            "e012c-fm@20261223T015100Z-00ff",
            False,
        ),
        (
            "train-group match001-v1 2 --feature-placement gpu e013b-fm-43 e013c-fm-43",
            True,
        ),
        ("train-group match001-v1 1 --feature-placement gpu e013-4b-fm", True),
        ("train-group match001-v1 1 --feature-placement pinned e013-vjepa-fm", True),
        (
            "evaluate-group match001-v1 1 e013b-fm-43@20261223T015100Z-00ff "
            "e013c-fm-43@20261223T015100Z-00ff e013-4b-fm@20261223T025100Z-00aa "
            "e013-vjepa-fm@20261223T035100Z-00bb",
            False,
        ),
        (
            "train-group match001-v1 3 --feature-placement gpu e014-fm e014-fm-43 e014-diffusion",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e014-fm@20261223T015100Z-00ff "
            "e014-fm-43@20261223T015100Z-00ff e014-diffusion@20261223T015100Z-00ff",
            False,
        ),
        (
            "train-group match001-v1 3 --feature-placement pinned "
            "e015-vjepa-fm-43 e015-vjepa-diffusion e015-vjepa-fm-l",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e015-vjepa-fm-43@20261223T015100Z-00ff "
            "e015-vjepa-diffusion@20261223T015100Z-00ff e015-vjepa-fm-l@20261223T015100Z-00ff",
            False,
        ),
        (
            "train-group match001-v1 3 --feature-placement pinned e015-vjepa-fm-l "
            "e015-vjepa-fm-43 e015-vjepa-diffusion e016-vjepa-fm-ai2d",
            True,
        ),
        (
            "evaluate-group match001-v1 1 e015-vjepa-fm-l@20261223T015100Z-00ff "
            "e015-vjepa-fm-43@20261223T015100Z-00ff e015-vjepa-diffusion@20261223T015100Z-00ff "
            "e016-vjepa-fm-ai2d@20261223T015100Z-00ff",
            False,
        ),
        ("time-group match001-v1 1 --feature-placement host e005-da3-fm", False),
        (
            "train-group match001-v1 1 --feature-placement pinned e026-vjepa-web",
            True,
        ),
        (
            "train-group match001-v1 2 --feature-placement pinned "
            "e029-vjepa-comb-web e029-vjepa-comb-web-43 "
            "e029-vjepa-comb e029-vjepa-comb-43",
            True,
        ),
        (
            "train-group match001-v1 3 --feature-placement pinned "
            "e030-vjepa-general e030-vjepa-general-43 "
            "e030-vjepa-point e030-vjepa-point-43",
            True,
        ),
        (
            "train-group m001-common-new-v1 2 --feature-placement pinned "
            "e033-b e033-m e033-s e033-ms e033-b-43 e033-m-43 e033-s-43 e033-ms-43",
            True,
        ),
        (
            "train-group m001-common-old-v1 1 --feature-placement pinned e033-apair",
            True,
        ),
        (
            "train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video",
            True,
        ),
        (
            "evaluate-group allmatch-v1 1 e034-allmatch-video@20261228T015100Z-00ff",
            False,
        ),
        (
            "evaluate-group match001-v1 1 --web-val "
            "e013-vjepa-fm@20261223T015100Z-00ff e026-vjepa-web@20261225T015100Z-00ff",
            False,
        ),
        (
            "evaluate-group match001-v1 1 --web-val "
            "e026-vjepa-web@20261225T015100Z-00ff",
            False,
        ),
        (
            "evaluate-group match001-v1 1 --meiji-val "
            "e013-vjepa-fm@20261223T015100Z-00ff",
            False,
        ),
    ],
)
def test_sharing_includes_the_gpu_feature_producer(
    arguments: str, shared: bool
) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *arguments.split()], cwd=REPO, text=True, timeout=5
    )
    command = shlex.split(plan)
    options = command[: command.index("--")]
    assert command.count("--gpu-mode") == int(shared)
    if shared:
        assert options[options.index("--gpu-mode") + 1] == "shared"
    assert command[-len(arguments.split()) :] == arguments.split()
    if "--feature-placement pinned" in arguments:
        assert options[options.index("--mem") + 1] == "256G"
    elif arguments.startswith("time-group"):
        assert options[options.index("--mem") + 1] == "96G"
    on_gpu = ("--feature-placement gpu", "train-group allmatch-v1")
    expandable = not any(words in arguments for words in on_gpu)
    assert f"PYTORCH_ALLOC_CONF=expandable_segments:{expandable}" in command


@pytest.mark.parametrize(
    "arguments",
    [
        "train-group match001-v1 2 e003c",
        "time-group match001-v1 1 --feature-placement typo e003c",
        "evaluate-group match001-v1 2 --feature-placement gpu e003c@20261222T015100Z-00ff",
        "evaluate-group match001-v1 2 --web-val",
        # Each of their processes reads the shared disk, whose limit is that of one.
        "evaluate-group match001-v1 2 e003a@20261222T015100Z-00ff",
        "evaluate-group match001-v1 3 --meiji-val e003a@20261222T015100Z-00ff",
        "time-group match001-v1 2 --feature-placement host e003c",
        "train-group match001-v1 3 --feature-placement host e003a e003b e003d",
    ],
)
def test_invalid_feature_placement_is_rejected_before_submission(
    arguments: str,
) -> None:
    result = subprocess.run(
        ["bash", ENTRY, "plan", *arguments.split()],
        cwd=REPO,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2


@pytest.mark.parametrize(
    "arguments",
    [
        "train-group m001-common-new-v1 2 --feature-placement pinned e033-b e033-apair",
        "train-group m001-common-old-v1 1 --feature-placement pinned e033-b",
        "train-group match001-v1 1 --feature-placement pinned e033-ms",
        "time-group m001-common-new-v1 1 --feature-placement pinned e029-vjepa-comb",
    ],
)
def test_training_on_another_teacher_version_is_rejected_before_submission(
    arguments: str,
) -> None:
    result = subprocess.run(
        ["bash", ENTRY, "plan", *arguments.split()],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2 and "teacher_version" in result.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        # The RAM is planned for one process, and only pinned grids can stay on disk.
        "train-group allmatch-v1 2 --feature-placement pinned e034-allmatch-video",
        "train-group allmatch-v1 1 --feature-placement gpu e034-allmatch-video",
        "train-group match001-v1 1 --feature-placement pinned e034-allmatch-video",
        "train-group allmatch-v1 1 --feature-placement pinned e029-vjepa-comb",
        "train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video e033-b",
        # It is timed at the start of its own job.
        "time-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video",
        # There is one run on all matches.
        "train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video-43",
        "train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-c",
        "evaluate-group match001-v1 1 e034-allmatch-video@20261228T015100Z-00ff",
        "evaluate-group allmatch-v1 1 e033-b@20261228T015100Z-00ff",
        "evaluate-group allmatch-v1 1 e031-vjepa-meiji-a@20261228T015100Z-00ff",
        "train-group allmatch-v1 1 --feature-placement pinned e033-b",
        # Others do not read from the shared disk all the time.
        "train-group match001-v1 1 --feature-placement pinned --read-limit 300 e033-b",
        "train-group allmatch-v1 1 --feature-placement pinned --read-limit 0 "
        "e034-allmatch-video",
        "train-group allmatch-v1 1 --feature-placement pinned --read-limit 300",
    ],
)
def test_all_matches_need_their_own_data_and_placement(arguments: str) -> None:
    command = ["bash", ENTRY, "plan", *arguments.split()]
    result = subprocess.run(command, cwd=REPO, capture_output=True, timeout=5)
    assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize("run", ["", "@20261229T015100Z-00ff"])
def test_the_run_on_all_matches_gets_two_days(run: str) -> None:
    """The check at its start allows 44 hours for the updates."""

    def options(arguments: str) -> list[str]:
        command = ["bash", ENTRY, "plan", *arguments.split()]
        plan = shlex.split(subprocess.check_output(command, cwd=REPO, text=True))
        return plan[: plan.index("--")]

    placed = "1 --feature-placement pinned"
    found = options(f"train-group allmatch-v1 {placed} e034-allmatch-video{run}")
    assert found[found.index("--wall-minutes") + 1] == "2880" == str(48 * 60)
    assert LIMIT_HOURS == 44
    assert found[found.index("--cpus") + 1] == "1"
    assert ("--resume-of" in found) == bool(run)
    assert found[found.index("--mem") + 1] == "256G"
    # The other groups keep theirs.
    found = options(f"train-group match001-v1 {placed} e029-vjepa-comb")
    assert found[found.index("--wall-minutes") + 1] == "600"


def test_all_matches_share_the_gpu_and_can_read_slower() -> None:
    def command(arguments: str) -> list[str]:
        words = ["bash", ENTRY, "plan", *arguments.split()]
        plan = shlex.split(subprocess.check_output(words, cwd=REPO, text=True))
        return plan[plan.index("env") :]

    placed = "1 --feature-placement pinned"
    plain = command(f"train-group allmatch-v1 {placed} e034-allmatch-video")
    # Grids on the GPU go to another process, which expandable segments do not allow.
    assert "PYTORCH_ALLOC_CONF=expandable_segments:False" in plain
    other = command(f"train-group match001-v1 {placed} e029-vjepa-comb")
    assert "PYTORCH_ALLOC_CONF=expandable_segments:True" in other
    for stage, run in (
        (f"train-group allmatch-v1 {placed}", ""),
        ("evaluate-group allmatch-v1 1", "@20261229T015100Z-00ff"),
    ):
        name = f"e034-allmatch-video{run}"
        slower = command(f"{stage} --read-limit 300 {name}")
        assert slower[-3:] == ["--read-limit", "300", name]
