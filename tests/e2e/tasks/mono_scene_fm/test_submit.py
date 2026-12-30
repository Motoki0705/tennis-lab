"""The gpu queue of the server has one job slot per host. Only render the plan."""

import argparse
import importlib
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
ENTRY = "src/tasks/mono_scene_fm/scripts/meiji/submit.sh"
REMOTE = ".agents/skills/tennis-meiji-ia/scripts/remote"
STAGES = [
    *(f"{s} m001-qwen4-v1 1024" for s in ("s0", "s1", "s1diag", "s2", "all")),
    *("smoke q35", "subset q38", "extremes da3", "all dinov3", "all vjepa"),
    *(f"e020 {s}" for s in ("val", "a512", "a768", "a1024", "b1024")),
    *("e021 pilot", "e027 pilot", "e026 vjepa"),
    *(f"e028 {s}{t}" for s in ("vjepa", "ball", "people") for t in ("-trial", "")),
    "e028 bodies",
    "e028 fills",
    "allmatch vjepa match_003-1of2",
    "allmatch ball match_006 20261228T080000Z-a1b2",
    "allmatch people match_003-4of4",
    "allmatch people-trial match_003-clip_020",
]


RUN, OTHER = "20261230T010203Z-ab12", "20261230T010204Z-ab12"
CONDITIONS = {
    "e036-b train 256G": "--mem 256G --mem-later 40G@90m train e036-b",
    f"e036-a train 288G --after {RUN}": f"--mem 288G --after {RUN} train e036-a",
    f"e036-b train 256G --resume {RUN} --after {OTHER}": (
        f"--resume-of {RUN} --after {OTHER} train e036-b --resume {RUN}"
    ),
    f"e036-a evaluate {RUN} main": f"--mem 96G evaluate e036-a {RUN} main",
    "e036-d train 256G": "--mem 256G --mem-later 40G@90m train e036-d",
    f"e036-e evaluate {RUN} all": f"--mem 96G evaluate e036-e {RUN} all",
    f"e036-b evaluate {RUN} all --after {OTHER}": (
        f"--after {OTHER} evaluate e036-b {RUN} all"
    ),
    f"e036-e train 256G --checked-by {RUN} --after {RUN}": (
        f"--mem 256G --after {RUN} train e036-e --checked-by {RUN}"
    ),
    f"e036-ae train 256G --after {RUN}": (
        f"--mem 256G --mem-later 40G@90m --after {RUN} train e036-ae"
    ),
    f"e036-ae train 256G --resume {RUN}": (
        f"--resume-of {RUN} train e036-ae --resume {RUN}"
    ),
    f"e036-e train 256G --resume {RUN} --trained-in e036-ae": (
        f"--resume-of {RUN} train e036-e --resume {RUN} --trained-in e036-ae"
    ),
    f"e036-a train 288G --trained-in e036-ae --after {OTHER} --resume {RUN}": (
        f"--mem 288G --resume-of {RUN} --after {OTHER} "
        f"train e036-a --resume {RUN} --trained-in e036-ae"
    ),
    f"e036-a evaluate {RUN} main --trained-in e036-ae --after {RUN}": (
        f"--after {RUN} evaluate e036-a {RUN} main --trained-in e036-ae"
    ),
}
STAGES += CONDITIONS


@pytest.mark.parametrize("stage", CONDITIONS)
def test_a_condition_gets_its_memory_its_place_in_line_and_its_run(stage: str) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *stage.split()], cwd=REPO, text=True, timeout=5
    )
    command, expected = shlex.split(plan), CONDITIONS[stage].split()
    where = next(i for i, x in enumerate(expected) if x in ("train", "evaluate"))
    assert command[command.index("--") :][-len(expected[where:]) :] == expected[where:]
    for option, value in zip(expected[:where:2], expected[1:where:2], strict=True):
        assert command[command.index(option) + 1] == value
    name, purpose = stage.split()[:2]
    outputs = f"outputs/mono_scene_fm/{purpose}/{name}-{purpose}"
    assert command[command.index("--outputs") + 1] == outputs
    assert ("--mem-later" in command) == (purpose == "train")


@pytest.mark.parametrize(
    "stage",
    [
        "e036-b train",
        "e036-b train 300G",
        "e036-c train 256G",  # that is E035
        "e036-b train 256G --after",
        "e036-b train 256G --after yesterday",
        f"e036-b train 256G --resume {RUN} --resume {OTHER}",
        f"e036-b evaluate {RUN}",
        f"e036-b evaluate {RUN} main --resume {OTHER}",
        "e036-b evaluate 256G main",
        f"e036-a evaluate {RUN} all",  # it has the registered sampler alone
        f"e036-ae evaluate {RUN} main",  # each of the two by itself
        f"e036-b evaluate {RUN} main --trained-in e036-ae",
        f"e036-e evaluate {RUN} main --trained-in e036-e",
        "e036-a train 256G --trained-in e036-ae",  # from which run?
        "e036-e train 256G --checked-by",
        f"e036-e train 256G --checked-by {RUN} --resume {OTHER}",  # needs no check
        f"e036-ae train 256G --checked-by {RUN}",  # nothing has tried the pair
        f"e036-e evaluate {RUN} main --checked-by {OTHER}",
        f"e036-b train 256G --resume {RUN} --trained-in e036-ae",
        f"e036-ae train 256G --resume {RUN} --trained-in e036-ae",
        f"e036-e train 256G --resume {RUN} --trained-in e036-a",
    ],
)
def test_no_condition_starts_from_an_incomplete_line(stage: str) -> None:
    done = subprocess.run(
        ["bash", ENTRY, "plan", *stage.split()],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert done.returncode == 2 and not done.stdout


def test_a_job_that_would_not_find_its_checkpoint_is_not_submitted(
    tmp_path: Path,
) -> None:
    """The record of the earlier run says what it trained, also while that run waits."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True)
    record = tmp_path / "runs" / RUN / "record/status.json"
    record.parent.mkdir(parents=True)
    pair, alone = "e036-ae-train", "e036-a-train"
    alone_from_pair = f"train 256G --resume {RUN} --trained-in e036-ae"
    for stage, trained, at, message in (
        (f"e036-a evaluate {RUN} main", alone, "a" * 40, None),
        (f"e036-a evaluate {RUN} main", pair, commit, f"not a {alone}"),
        (f"e036-a evaluate {RUN} main --trained-in e036-ae", pair, "a" * 40, None),
        (f"e036-a evaluate {RUN} main --trained-in e036-ae", alone, commit, pair),
        (f"e036-ae train 256G --resume {RUN}", pair, commit, None),
        (f"e036-ae train 256G --resume {RUN}", pair, "a" * 40, "ran at aaaa"),
        # One of the two goes on by itself, if that is what it asks for.
        (f"e036-e train 256G --resume {RUN}", pair, commit, "not a e036-e-train"),
        (f"e036-e {alone_from_pair}", pair, commit, None),
        (f"e036-e {alone_from_pair}", pair, "a" * 40, "ran at aaaa"),
        (f"e036-a {alone_from_pair}", alone, commit, f"not a {pair}"),
    ):
        outputs = f"outputs/mono_scene_fm/train/{trained}/{RUN}"
        doc = dict(git=dict(commit=at.strip()), outputs=dict(drive_path=outputs))
        record.write_text(json.dumps(doc))
        done = subprocess.run(
            ["bash", ENTRY, "plan", *stage.split()],
            cwd=REPO,
            env=os.environ | dict(TENNIS_MEIJI_IA_ROOT=str(tmp_path)),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert done.returncode == (message is not None), (stage, done.stderr)
        assert bool(done.stdout) == (message is None)
        assert message in done.stderr if message else not done.stderr


def test_a_training_relies_on_a_whole_check_of_its_own_past(tmp_path: Path) -> None:
    def commit(name: str) -> str:
        command = ["git", "rev-parse", name]
        return subprocess.check_output(command, cwd=REPO, text=True).strip()

    run = tmp_path / "runs" / RUN
    for part in ("record", "result-files"):
        (run / part).mkdir(parents=True)
    whole = dict(passed=True, recovery=dict(failed=False))
    here, no_commit = commit("HEAD"), "a" * 40
    for report, at, message in (
        (whole, here, None),
        (whole, no_commit, f"ran at {no_commit}"),
        (whole | dict(passed=False), here, "No whole check"),
        (dict(passed=True), here, "No whole check"),  # the features alone, so far
        # It has relied on another one.
        (whole | dict(recovery=dict(failures=[])), here, "No whole check"),
    ):
        (run / "result-files/check.json").write_text(json.dumps(report))
        (run / "record/status.json").write_text(json.dumps(dict(git=dict(commit=at))))
        done = subprocess.run(
            ["bash", ENTRY, "plan", "e036-e", "train", "256G", "--checked-by", RUN],
            cwd=REPO,
            env=os.environ | dict(TENNIS_MEIJI_IA_ROOT=str(tmp_path)),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert (done.returncode == 0) == (message is None), (report, done.stderr)
        assert bool(done.stdout) == (message is None)
        assert message in done.stderr if message else not done.stderr


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_asks_for_the_only_slot(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *stage.split()], cwd=REPO, text=True, timeout=5
    )
    command = shlex.split(plan)
    assert command[:2] == ["bash", f"{REMOTE}/submit.sh"]
    # The submission tool itself reads the options: it must know each of them.
    monkeypatch.syspath_prepend(str(REPO / REMOTE))
    submission = importlib.import_module("submission")
    parser = argparse.ArgumentParser()
    submission.add_arguments(parser)
    args = parser.parse_args(command[2:])
    submission.finish_arguments(parser, args)
    assert (args.queue, args.cpus) == ("gpu", 1)


def test_a_share_of_the_matches_reaches_the_job() -> None:
    def plan(stage: str) -> list[str]:
        command = ["bash", ENTRY, "plan", "allmatch", *stage.split()]
        return shlex.split(subprocess.check_output(command, cwd=REPO, text=True))

    vjepa = plan("vjepa match_003-2of2")
    assert vjepa[-4:] == ["all", "vjepa", "allmatch", "match_003-2of2"]
    ball = plan("ball match_002 20261228T080000Z-a1b2")
    assert ball[-3:] == ["ball", "match_002", "20261228T080000Z-a1b2"]
    assert plan("people-trial match_003-clip_020")[-3:] == [
        "people-trial",
        "match_003-clip_020",
        "",
    ]
    outputs = [c[c.index("--outputs") + 1] for c in (vjepa, ball)]
    assert outputs[0].endswith("/allmatch-vjepa-match_003-2of2")
    assert outputs[1].endswith("/allmatch-ball-match_002")


@pytest.mark.parametrize(
    "stage",
    [
        "vjepa match_001",  # has its features
        "vjepa match_008",  # practice
        "vjepa",
        "ball match_003-1of1",
        "people match_006",  # has the observations of the same models
        "people-trial match_003",
        "people-trial match_003-clip_021",  # its cost has nothing to compare with
        "vjepa match_002 20261228T080000Z-a1b2",  # continues by itself
    ],
)
def test_other_matches_give_no_plan(stage: str) -> None:
    command = ["bash", ENTRY, "plan", "allmatch", *stage.split()]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            ["ball", "match_002", "20261228T080000Z-a1b2"],
            ["ball2d detect", "--part match_002", "a1b2/result-files", "e020/i935"],
        ),
        (
            ["people", "match_003-2of4", "20261228T080000Z-a1b2"],
            ["people observe", "--part match_003-2of4", "allmatch-v1", "/ckpt"],
        ),
        (
            ["people-trial", "match_003-clip_020", ""],
            ["--part match_003 --clip match_003-clip_020", "allmatch.people_cost"],
        ),
    ],
)
def test_the_script_calls_each_stage(
    arguments: list[str], expected: list[str], tmp_path: Path
) -> None:
    """A stand-in for Python prints its arguments. Nothing else is replaced."""
    python = tmp_path / "root/venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/usr/bin/env bash\necho "$*"\n')
    python.chmod(0o755)
    earlier = tmp_path / "root/runs/20261228T080000Z-a1b2/result-files/observations"
    earlier.mkdir(parents=True)
    (earlier / "scene.json").write_text("{}")
    out = tmp_path / "out"
    out.mkdir()
    environment = dict(
        os.environ,
        USER="player1",
        LSB_JOBID="1",
        LSB_QUEUE="gpu",
        TENNIS_MEIJI_IA_ROOT=str(tmp_path / "root"),
        TENNIS_MEIJI_IA_OUTPUT_DIR=str(out),
        TENNIS_MEIJI_IA_DRIVE_OUTPUTS="outputs/x",
        TENNIS_LAB_DINO_EXTENSION=str(tmp_path),
    )
    script = "src/tasks/mono_scene_fm/scripts/meiji/allmatch.sh"
    shown = subprocess.check_output(
        ["bash", script, *arguments], cwd=REPO, env=environment, text=True
    )
    for text in expected:
        assert text in shown
    # Only the people continue from a copy. The ball reads the earlier run itself.
    assert (out / "observations/scene.json").exists() == (arguments[0] == "people")
