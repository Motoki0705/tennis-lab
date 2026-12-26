"""Exercise the queued CPU script locally, without LSF or external storage."""

import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ENTRY = (
    Path(__file__).resolve().parents[4]
    / "src/tasks/mono_scene_fm/scripts/meiji/save_features.sh"
)
DRIVE = ".agents/skills/tennis-drive/scripts/drive.py"
VERSION = "m001-dinov3-l-v1"
SHA = "a" * 64


@pytest.mark.parametrize(
    "args", [[], ["save", VERSION], ["plan", "../x"], ["plan", "-q"]]
)
def test_invalid_save_arguments(args: list[str]) -> None:
    assert subprocess.run(["bash", ENTRY, *args], timeout=5).returncode == 2


@pytest.mark.parametrize(
    ("count", "failure", "status", "calls"),
    [
        (0, "", 1, 0),
        (2, "", 1, 0),
        (1, "copy-features", 17, 1),
        (1, "verify-features", 17, 2),
        (1, "upload", 17, 3),
        (1, "", 0, 3),
    ],
)
def test_save_features_job(
    tmp_path: Path, count: int, failure: str, status: int, calls: int
) -> None:
    root = tmp_path / "meiji root"
    job = tmp_path / "job"
    commit = "1" * 40
    env = dict(
        HOME=str(tmp_path),
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        TENNIS_MEIJI_IA_ROOT=str(root),
        USER="worker",
        TMPDIR=str(tmp_path),
        REV=commit,
        REAL_PY=sys.executable,
        CUDA_VISIBLE_DEVICES="0",
        FAIL=failure,
    )

    def stub(name: str, script: str) -> None:
        path = tmp_path / name
        path.write_text("#!/bin/bash\nset -eu\n" + script)
        path.chmod(0o700)

    stub("hostname", "[[ $1 == -s ]] && echo node")
    stub("bsub", 'printf "%s\\n" "$@" > args\ncat > job')
    stub(
        "git",
        """case "$1" in
    rev-parse) echo "$REV" ;;
    diff) exit 0 ;;
    -C) [[ $3 == archive && $5 == -- ]]; tar -C "$2/$4" -cf - "${@:6}" ;;
    *) exit 2 ;;
esac""",
    )
    # Only the submitted revision contains the requested source files.
    tree = tmp_path / commit
    (tree / "src").mkdir(parents=True)
    (tree / ".agents/skills/tennis-drive/scripts").mkdir(parents=True)
    setup = tree / ".agents/skills/tennis-meiji-ia/scripts/remote/env.sh"
    setup.parent.mkdir(parents=True)
    setup.write_text(
        '[[ $1 == --job && $CUDA_VISIBLE_DEVICES == "" && $(umask) == 0077 ]]\nexport READY=1\n'
    )
    stub(
        "python",
        """
[[ $READY == 1 ]]
if [[ $1 == - ]]; then exec "$REAL_PY" "$@"; fi
[[ $PYTHONDONTWRITEBYTECODE == 1 && $RCLONE_CONFIG == "$HOME/.config/tennis-lab/rclone-drive.conf" ]]
echo "$*" >> "$TMPDIR/calls"
if [[ -n $FAIL && $* == *"$FAIL"* ]]; then exit 17; fi""",
    )

    def run(*args: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )

    plan = run(ENTRY, "plan", VERSION)
    assert plan.returncode == 0 and not job.exists()
    assert run(ENTRY, "submit", VERSION).returncode == 0
    options = (tmp_path / "args").read_text().splitlines()
    assert options == [
        *f"-q cpu -n 1 -m node -J save-{VERSION} -o".split(),
        f"{root}/save-{VERSION}.%J.log",
    ]
    assert shlex.split(plan.stdout.split("<<", 1)[0]) == ["bsub", *options]
    assert job.read_text() in plan.stdout and commit in job.read_text()

    def record(name: str, state: str, stage: str, version: str) -> None:
        folder = root / "runs" / name
        (folder / "record").mkdir(parents=True)
        (folder / "record/status.json").write_text(json.dumps(dict(state=state)))
        (folder / "result-files").mkdir()
        doc = dict(stage=stage, identity=dict(version=version), manifest_sha256=SHA)
        (folder / "result-files/summary.json").write_text(json.dumps(doc))

    record("failed", "failed", "all", VERSION)
    record("partial", "completed", "subset", VERSION)
    record("other", "completed", "all", "m001-qwen38-27b-v1")
    for i in range(count):
        record(str(i), "completed", "all", VERSION)
    env["REV"] = "2" * 40
    result = run(job)
    assert result.returncode == status, result.stderr
    assert not list(tmp_path.glob("save-features.*"))
    if not calls:
        assert f"found {count}" in result.stderr
        assert not (tmp_path / "calls").exists()
        return
    share = f"/hpc_share/worker/data/mono_scene_fm_features/{VERSION}"
    transfer = "-m src.tasks.mono_scene_fm.features.transfer --data /hpc_share/worker/data/4891-match001-v1"
    made = (tmp_path / "calls").read_text().splitlines()
    assert made == [
        f"{transfer} copy-features all /var/tmp/worker/mono_scene_fm_features/{VERSION} {share} {SHA}",
        f"{transfer} verify-features {share} {SHA}",
        f"{DRIVE} upload {share} outputs/mono_scene_fm/features/{VERSION}",
    ][:calls]


def test_the_drive_tool_knows_the_options(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, rest = ENTRY.read_text().partition(f"python {DRIVE} ")
    words = shlex.split(rest.split("\nJOB\n")[0].replace("\\\n", " "))
    monkeypatch.syspath_prepend(str(ENTRY.parents[5] / DRIVE).removesuffix("/drive.py"))
    args = importlib.import_module("drive").build_parser().parse_args(words)
    assert (args.command, args.source) == ("upload", "$share")
