"""E021 submission contracts. All commands run in an isolated fake checkout."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

MEIJI = Path("src/tasks/mono_scene_fm/scripts/meiji")
ENTRY = MEIJI / "submit.sh"
RUN = "20261224T123456Z-a567"


def executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o700)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / MEIJI).mkdir(parents=True)
    for name in ("submit.sh", "pilot.sh", "hires.sh"):
        shutil.copyfile(MEIJI / name, tmp_path / MEIJI / name)
    executable(tmp_path / "git", "if [[ $1 == rev-parse ]]; then echo REV; fi")
    executable(tmp_path / "nvidia-smi", "touch gpu-checked; exit 88")
    monkeypatch.setenv("TENNIS_MEIJI_IA_ROOT", str(tmp_path))
    monkeypatch.setenv("USER", "worker")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_plans_and_argument_validation(host: Path) -> None:
    def plan(*args: str) -> list[str]:
        return shlex.split(
            subprocess.check_output(["bash", ENTRY, "plan", *args], text=True)
        )

    for args in [
        ("e021",),
        ("e021", "val"),
        ("e027", "val"),
        ("e021", "pilot", ""),
        ("e021", "pilot", "../a"),
        ("e021", "pilot", RUN, "x"),
    ]:
        with pytest.raises(subprocess.CalledProcessError):
            plan(*args)
    remote = ".agents/skills/tennis-meiji-ia/scripts/remote"
    for args, minutes, experiment, job in [
        (("e020", "a1024"), 100, "e020-a1024", ["hires.sh", "a1024", ""]),
        (("e020", "val"), 100, "e020-val", ["hires.sh", "val", ""]),
        (("all", "vjepa"), 240, "vjepa-all", ["feature_env.sh", "all", "vjepa"]),
        (
            ("s1diag", "v1", "1024"),
            60,
            "qwen4-s1diag",
            ["job.sh", "s1diag", "v1", "1024"],
        ),
        (("e027", "pilot"), 60, "e027-pilot", ["pilot.sh", "run", "", "--ball-ray"]),
        (("e021", "pilot"), 60, "e021-pilot", ["pilot.sh", "run", ""]),
    ]:
        expected = shlex.split(
            f"bash {remote}/submit.sh --session mono-fm-4891 --issue 4891 --provider codex "
            f"--commit REV --cpus 1 --gpu-wait 15m --mem 192G --wall-minutes {minutes} "
            f"--outputs outputs/mono_scene_fm/generate/{experiment} "
            f"-- bash {remote}/run_with_outputs.sh bash {MEIJI / job[0]}"
        )
        assert plan(*args) == [*expected, *job[1:]]
    cmd = plan("e021", "pilot", RUN)
    assert cmd[cmd.index("--resume-of") + 1] == cmd[-1] == RUN


def test_missing_or_wrong_manifest_stops_before_gpu_checks(host: Path) -> None:
    manifest = host / "e021/synth-2048/manifest.json"
    for missing in (True, False):
        if not missing:
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}")
        result = subprocess.run(
            ["bash", ENTRY, "submit", "e021", "pilot"], capture_output=True, text=True
        )
        assert result.returncode == 1 and str(manifest) in result.stdout + result.stderr
        assert not (host / "gpu-checked").exists()


def stub_digest(host: Path) -> None:
    executable(
        host / "sha256sum",
        'read -r pin file; [[ $file == "$TENNIS_MEIJI_IA_ROOT/e021/synth-2048/manifest.json" ]]',
    )


@pytest.mark.parametrize("stage", ["e021", "e027"])
def test_preflight_failure_never_reaches_gpu(host: Path, stage: str) -> None:
    stub_digest(host)
    executable(
        host / "venv/bin/python",
        "[[ $1 == -m && $2 == src.tasks.mono_scene_fm.scripts.synthetic && $3 == check ]]\n"
        + (
            "[[ ${!#} == --ball-ray ]]\n"
            if stage == "e027"
            else "[[ ${!#} != --ball-ray ]]\n"
        )
        + '[[ $CUDA_VISIBLE_DEVICES == "" ]]\nexit 42',
    )
    result = subprocess.run(["bash", ENTRY, "submit", stage, "pilot"])
    assert result.returncode == 42 and not (host / "gpu-checked").exists()


@pytest.mark.parametrize("variant", [[], ["--ball-ray"]])
def test_job_resume_and_final_only(
    host: Path, monkeypatch: pytest.MonkeyPatch, variant: list[str]
) -> None:
    stub_digest(host)
    executable(
        host / "venv/bin/python",
        r"""
echo "$@" >> calls
[[ "$1 $2 $3" == "-u -m src.tasks.mono_scene_fm.scripts.synthetic" ]]
work="$TENNIS_MEIJI_IA_OUTPUT_DIR/training"
case "$4" in
    train)
        mkdir "$work"
        touch "$work"/{config.json,metrics.jsonl,step-1000.pt,step-6000.pt} ;;
    score)
        [[ $5 == --checkpoint && $6 == "$work/step-6000.pt" && -f $6 ]]
        touch "$TENNIS_MEIJI_IA_OUTPUT_DIR/score.json" ;;
    *) exit 2 ;;
esac
""",
    )
    for k, v in dict(
        LSB_QUEUE="gpu", LSB_JOBID="1", TENNIS_MEIJI_IA_DRIVE_OUTPUTS="fake"
    ).items():
        monkeypatch.setenv(k, v)
    prev = host / "runs" / RUN / "result-files/training"
    prev.mkdir(parents=True)
    for step in (1000, 4000):
        (prev / f"step-{step}.pt").write_bytes(b"saved")
    (prev / "step-5000.tmp").touch()
    for mode in ("fresh", "resume", "score"):
        out = host / mode
        out.mkdir()
        monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(out))
        if mode == "score":
            for name in ("config.json", "metrics.jsonl", "step-6000.pt"):
                (prev / name).touch()
        calls = host / "calls"
        calls.write_text("")
        subprocess.run(
            [
                "bash",
                MEIJI / "pilot.sh",
                "run",
                "" if mode == "fresh" else RUN,
                *variant,
            ],
            check=True,
        )
        lines = calls.read_text().splitlines()
        assert all(("--ball-ray" in line) == bool(variant) for line in lines)
        assert len(lines) == (1 if mode == "score" else 2)
        assert all("--device cuda --ckpt /hpc_share/worker/ckpt" in x for x in lines)
        if mode == "fresh":
            assert " train " in lines[0] and "--resume" not in lines[0]
        if mode == "resume":
            assert f"--resume {prev}/step-4000.pt" in lines[0]
        assert (
            "--teacher-dir /hpc_share/worker/data/mono_scene_fm/match001-v1/teacher"
            in lines[-1]
        )
        assert (
            "--ball-dir /hpc_share/worker/data/4891-match001-v1/mono_scene_fm/match001-v1/m001-ball-i935-v1"
            in lines[-1]
        )
        assert {p.name for p in out.iterdir()} == {
            "config.json",
            "metrics.jsonl",
            "step-6000.pt",
            "score.json",
        }


def test_train_extraction_selects_only_a1024(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable(host / "venv/bin/python", 'echo "$@"')
    for k, v in dict(
        LSB_QUEUE="gpu",
        LSB_JOBID="1",
        TENNIS_MEIJI_IA_DRIVE_OUTPUTS="fake",
        TENNIS_MEIJI_IA_OUTPUT_DIR="out",
    ).items():
        monkeypatch.setenv(k, v)
    args = shlex.split(
        subprocess.check_output(["bash", MEIJI / "hires.sh", "a1024", ""], text=True)
    )
    assert args[2] == "src.tasks.mono_scene_fm.ball.hires_run"
    assert args[-4:] == ["--split", "train", "--methods", "a1024"]
