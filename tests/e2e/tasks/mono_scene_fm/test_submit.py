"""The gpu queue of the server has one job slot per host. Only render the plan."""

import argparse
import hashlib
import importlib
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.selfcorrect.score import LASTING, REGISTERED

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
SHA = "0123456789abcdef" * 4
KEPT = [s.name for s in LASTING]  # generations that E035 can choose for D and E
ALSO = ("geometry", "halfway", "curves", "causes", "lasting")  # evaluations of E035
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
    f"e035 geometry {RUN} {OTHER}": (
        f"--mem 64G --wall-minutes 90 --after {OTHER} "
        f"evaluate e035-selfcorrect {RUN} geometry --beside {OTHER}"
    ),
    f"e035 halfway {RUN} 20000 {SHA} --after {OTHER}": (
        f"--mem 64G --wall-minutes 90 --after {OTHER} "
        f"evaluate e035-selfcorrect {RUN} main --at 20000 {SHA}"
    ),
    f"e035 curves {RUN} --after {OTHER}": (
        f"--mem 64G --wall-minutes 75 --after {OTHER} curves e035-selfcorrect {RUN}"
    ),
    f"e035 causes {RUN} --after {OTHER}": (
        f"--mem 64G --wall-minutes 120 --after {OTHER} "
        f"evaluate e035-selfcorrect {RUN} causes"
    ),
    f"e035 lasting {RUN} --after {OTHER}": (
        f"--mem 64G --wall-minutes 150 --after {OTHER} "
        f"evaluate e035-selfcorrect {RUN} lasting"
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
    **{
        f"e036-d evaluate {RUN} chosen {name} --after {OTHER}": (
            f"--mem 64G --wall-minutes 90 --after {OTHER} "
            f"evaluate e036-d {RUN} chosen --generation {name}"
        )
        for name in KEPT
    },
    f"e036-e evaluate {RUN} chosen {KEPT[1]} --trained-in e036-ae": (
        f"--mem 64G --wall-minutes 90 "
        f"evaluate e036-e {RUN} chosen --generation {KEPT[1]} --trained-in e036-ae"
    ),
}
STAGES += CONDITIONS
THIRD = "20261230T010205Z-ab12"
DECODED = f"e037 fixed {RUN} {OTHER} {THIRD}"
SHORT = f"e037 short {RUN} Q2"
HELD_OUT = f"e037 held-out {RUN} {OTHER} {THIRD}"
STAGES += [f"{DECODED} Q1", f"{DECODED} Q1 Qc QL-zstd1-bytes-channel", SHORT]
STAGES += [f"{HELD_OUT} Q1"]


@pytest.mark.parametrize("stage", CONDITIONS)
def test_a_condition_gets_its_memory_its_place_in_line_and_its_run(stage: str) -> None:
    plan = subprocess.check_output(
        ["bash", ENTRY, "plan", *stage.split()], cwd=REPO, text=True, timeout=5
    )
    command, expected = shlex.split(plan), CONDITIONS[stage].split()
    where = next(
        i for i, x in enumerate(expected) if x in ("train", "evaluate", "curves")
    )
    assert command[command.index("--") :][-len(expected[where:]) :] == expected[where:]
    for option, value in zip(expected[:where:2], expected[1:where:2], strict=True):
        assert command[command.index(option) + 1] == value
    name, purpose = stage.split()[:2]
    kind = "evaluate" if purpose in ALSO else purpose
    outputs = f"outputs/mono_scene_fm/{kind}/{name}-{purpose}"
    outputs += "-chosen" * (" chosen " in stage)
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
        "e035 geometry",
        f"e035 geometry {RUN}",
        f"e035 geometry {RUN} --after {OTHER}",
        f"e035 halfway {RUN} 20000 {SHA}",
        f"e035 halfway {RUN} 20000 {SHA[1:]} --after {OTHER}",
        f"e035 halfway {RUN} {SHA} 20000 --after {OTHER}",
        f"e035 evaluate {RUN} --after {OTHER}",
        f"e035 curves {RUN}",
        f"e035 curves {RUN} {OTHER}",
        f"e035 curves {RUN} --after",
        f"e035 causes {RUN}",
        f"e035 causes {RUN} {OTHER}",
        f"e035 lasting {RUN}",
        f"e036-b evaluate {RUN}",
        f"e036-b evaluate {RUN} main --resume {OTHER}",
        "e036-b evaluate 256G main",
        f"e036-a evaluate {RUN} all",  # it has the registered sampler alone
        f"e036-a evaluate {RUN} chosen {KEPT[1]}",
        f"e036-a evaluate {RUN} chosen {KEPT[1]} --trained-in e036-ae",
        f"e036-b evaluate {RUN} chosen {KEPT[1]}",  # it was never trained
        f"e036-ae evaluate {RUN} chosen {KEPT[1]}",
        f"e036-d evaluate {RUN} chosen",
        f"e036-d evaluate {RUN} chosen --after {OTHER}",
        f"e036-d evaluate {RUN} chosen {REGISTERED.name}",
        f"e036-d evaluate {RUN} chosen steps-16-geometry-only-every-4",
        f"e036-d evaluate {RUN} chosen {KEPT[1]} {KEPT[2]}",
        f"e036-d evaluate {RUN} main {KEPT[1]}",
        f"e036-d train 256G chosen {KEPT[1]}",
        f"e035 evaluate {RUN} chosen {KEPT[1]}",  # C has them from lasting
        f"e036-ae evaluate {RUN} main",  # each of the two by itself
        f"e036-b evaluate {RUN} main --trained-in e036-ae",
        f"e036-e evaluate {RUN} main --trained-in e036-e",
        "e036-a train 256G --trained-in e036-ae",  # from which run?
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
        (f"e035 geometry {RUN} {OTHER}", "e035-train", "a" * 40, None),
        (f"e035 geometry {RUN} {OTHER}", alone, commit, "not a e035-train"),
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


def test_decoded_features_reach_the_finished_network(tmp_path: Path) -> None:
    """From the line to submit to the arguments of Python, and no other line."""

    def plan(stage: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", ENTRY, "plan", *stage.split()],
            cwd=REPO,
            env=os.environ | dict(TENNIS_MEIJI_IA_ROOT=str(tmp_path)),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

    installed = tmp_path / "cache/nvdiffrast-0.4.0/installed.sha256"
    installed.parent.mkdir(parents=True)
    installed.write_text(f"{hashlib.sha256(b'').hexdigest()}  empty\n")
    (installed.parent / "empty").touch()
    python = tmp_path / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/usr/bin/env bash\necho "$*"\n')
    python.chmod(0o755)

    def started(stage: str, memory: str, minutes: str) -> str:
        """What the job calls Python with."""
        command = shlex.split(plan(stage).stdout)
        for option, value in (
            ("--issue", "5089"),
            ("--mem", memory),
            ("--wall-minutes", minutes),
            ("--outputs", f"outputs/mono_scene_fm/evaluate/e037-{stage.split()[1]}"),
        ):
            assert command[command.index(option) + 1] == value
        return subprocess.check_output(
            command[command.index("--") + 3 :],
            cwd=REPO,
            env=os.environ
            | dict(
                TENNIS_MEIJI_IA_ROOT=str(tmp_path),
                TENNIS_MEIJI_IA_OUTPUT_DIR=str(tmp_path),
                LSB_JOBID="1",
                LSB_QUEUE="gpu",
            ),
            text=True,
        )

    for names, steps in (("Q1 QL-lz4-bytes-token", ""), ("Q1 Qc", " --steps")):
        shown = started(f"{DECODED} {names}", "64G", "110")
        expected = (
            f"-u -m src.tasks.mono_scene_fm.compression.fixed {RUN} {names} "
            f"--predictions {OTHER} --estimates {THIRD}{steps}"
        )
        assert shown.startswith(expected)
        file = f"{tmp_path}/cache/e037-steps.safetensors"
        assert shown.removeprefix(expected).strip() == (file if steps else "")
    assert started(f"{HELD_OUT} Q1", "64G", "45").strip() == (
        f"-u -m src.tasks.mono_scene_fm.compression.fixed {RUN} Q1 "
        f"--predictions {OTHER} --estimates {THIRD} --held-out"
    )
    for given, limit in (("", "150"), (" 90", "90")):
        assert started(SHORT + given, "160G", "175").strip() == (
            f"-u -m src.tasks.mono_scene_fm.compression.short {RUN} Q2 "
            f"--mb-per-s {limit}"
        )
    for line in (
        "e037",
        f"e037 fixed {RUN} {OTHER} {THIRD}",
        HELD_OUT,
        f"{HELD_OUT} Q1 Q2",
        f"{HELD_OUT} Qc",
        f"e037 held-out {RUN} {OTHER} Q1",
        f"e037 fixed {RUN} {OTHER} Q1",
        f"{DECODED} Q1;ls",
        f"{DECODED} --steps",
        f"e037 train {RUN} {OTHER} {THIRD} Q1",
        f"e037 short {RUN}",
        "e037 short Q2",
        f"{SHORT} 151",
        f"{SHORT} 90 Q1",
        f"{SHORT};ls",
    ):
        done = plan(line)
        assert done.returncode == 2 and not done.stdout, line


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
