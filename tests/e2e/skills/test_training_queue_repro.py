"""The record of a run restores its code, and old outputs can be removed safely."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support import training_queue
from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.training_queue import (
    DAY_NS,
    END_NS,
    ROOT,
    add_job,
    commit_queue_runtime,
    drain,
    git,
    make_repository,
    outcome,
    queue_env,
    run_queue,
    shim,
)

MIB = 2**20
BINARY = bytes(range(256)) * 8


@pytest.fixture(autouse=True)
def _isolate_capacity_probe(fake_d_drive: Path) -> None:
    pass


@pytest.fixture
def queue(tmp_path: Path) -> Path:
    return tmp_path / "queue"


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    return tmp_path / "gpu.lock"


@pytest.fixture
def main(tmp_path: Path) -> Path:
    """A checkout with one linked worktree, ``topic``, at the same commit."""
    repository = make_repository(
        tmp_path / "main",
        **{"edit.txt": "old\n", "remove.txt": "old\n", "tool.sh": "echo\n", ".gitignore": "ignored\n"},
    )
    (repository / "data.bin").write_bytes(BINARY)
    (repository / "package").mkdir()
    (repository / "package/train.py").write_text("print('trained')\n")
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "content")
    git(repository, "worktree", "add", "-q", "-b", "topic", str(tmp_path / "topic"))
    return repository


def contents(root: Path) -> dict[str, tuple[str, bytes]]:
    """Every file with its kind; the executable bit is part of the code."""
    found = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if name == ".git" or name.startswith(".git/"):
            continue
        if path.is_symlink():
            found[name] = ("link", os.readlink(path).encode())
        elif path.is_file():
            kind = "program" if os.access(path, os.X_OK) else "file"
            found[name] = (kind, path.read_bytes())
    return found


def restore(record: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(record / "repro.sh"), *options],
        capture_output=True,
        text=True,
        check=False,
    )


def restored_worktrees(main: Path) -> list[Path]:
    return sorted((main / ".claude/worktrees").glob("repro-*"))


def test_restored_worktree_holds_exactly_the_code_that_ran(
    tmp_path: Path, queue: Path, lock: Path, main: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Settings that change the form of a diff must not reach the record.
    settings = tmp_path / "gitconfig"
    settings.write_text(
        "[diff]\n noprefix = true\n external = false\n[color]\n ui = always\n"
        "[status]\n short = true\n branch = true\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    topic = tmp_path / "topic"
    (topic / "edit.txt").write_text("new \r\nwithout newline at end")
    (topic / "data.bin").write_bytes(BINARY[::-1])
    (topic / "remove.txt").unlink()
    (topic / "tool.sh").chmod(0o755)
    (topic / "staged.txt").write_text("staged\n")
    git(topic, "add", "staged.txt")
    (topic / "new files").mkdir()
    (topic / "new files/日本 語.py").write_text("print('untracked')\n")
    (topic / "start.sh").write_text("echo\n")
    (topic / "start.sh").chmod(0o755)
    (topic / "link").symlink_to("new files")
    code = contents(topic)
    unsaved = {"ignored": "x", ".env": "KEY=secret", "api_token.txt": "secret", "big.npy": "x" * 3 * MIB}
    for name, text in unsaved.items():
        (topic / name).write_text(text)
    job = add_job(
        queue,
        lock,
        f"{sys.executable} train.py > result.txt; cat ../new*/* ../edit.txt >> result.txt",
        cwd=topic / "package",
        name="restore",
        resource="half",
    )
    drain(queue, lock)
    assert outcome(queue, job) == ("done", 0, None)
    result = (topic / "package/result.txt").read_bytes()
    record = queue / "repro" / job[:-4]
    for file in record.iterdir():
        assert b"secret" not in file.read_bytes(), file
    git(main, "worktree", "remove", "--force", str(topic))

    restored = restore(record)
    assert restored.returncode == 0, restored.stderr
    (worktree,) = restored_worktrees(main)
    assert contents(worktree) == code
    for name in (".env (named like a credential)", "api_token.txt (named", "big.npy (too large"):
        assert f"not recorded: {name}" in restored.stdout
    assert "ignored" not in restored.stdout
    assert restore(record).returncode == 1
    assert contents(worktree) == code

    # The command runs in the restored copy, not where it ran before.
    assert restore(record, "--run").returncode == 0
    assert (worktree / "package/result.txt").read_bytes() == result
    assert not topic.exists()


def test_incomplete_or_damaged_record_restores_nothing(
    tmp_path: Path, queue: Path, lock: Path, main: Path
) -> None:
    topic = tmp_path / "topic"
    (topic / "edit.txt").write_text("new\n")
    (topic / "untracked.txt").write_text("new\n")
    job = add_job(queue, lock, "true", cwd=topic, name="copy", resource="all")
    drain(queue, lock)
    # Public records do not contain the archive.
    copy = tmp_path / "copy"
    shutil.copytree(queue / "repro" / job[:-4], copy)
    (copy / "untracked.tar.gz").unlink()
    refused = restore(copy)
    assert refused.returncode == 1
    assert "lacks the 1 untracked files" in refused.stderr
    assert not restored_worktrees(main)

    patch = (copy / "uncommitted.patch").read_bytes()
    (copy / "uncommitted.patch").write_bytes(patch.replace(b"-old", b"-other"))
    assert restore(copy, "--without-untracked").returncode != 0
    assert not restored_worktrees(main)
    assert str(main / ".claude") not in git(main, "worktree", "list")

    (copy / "uncommitted.patch").write_bytes(patch)
    assert restore(copy, "--without-untracked").returncode == 0
    (worktree,) = restored_worktrees(main)
    assert (worktree / "edit.txt").read_text() == "new\n"
    assert not (worktree / "untracked.txt").exists()
    # The same place with other code is never used for a run.
    git(worktree, "commit", "-aqm", "other work")
    assert "not a restored copy" in restore(copy, "--run").stderr


def test_knowledge_check_finds_the_scripts_of_a_recorded_run(
    tmp_path: Path, queue: Path, lock: Path, main: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topic = tmp_path / "topic"
    (topic / "probe.py").write_text("print('not committed')\n")
    command = f"{sys.executable} package/train.py && {sys.executable} probe.py"
    job = add_job(queue, lock, command, cwd=topic, name="check", resource="all")
    drain(queue, lock)
    assert outcome(queue, job)[0] == "done"
    published = main / "knowledge/runs/run-check"
    published.mkdir(parents=True)
    for name in ("repro.sh", "run.json", "uncommitted.patch"):
        shutil.copy(queue / "repro" / job[:-4] / name, published)
    monkeypatch.syspath_prepend(str(ROOT / ".agents/skills/knowledge-control/scripts"))
    check_run: Any = importlib.import_module("kg_repro_paths").check_run
    findings = check_run(main, published / "repro.sh")
    status = {finding.reference: finding.status for finding in findings}
    assert (status["package/train.py"], status["probe.py"]) == ("ok", "missing")


def test_only_replaceable_outputs_of_old_runs_are_deleted(tmp_path: Path) -> None:
    main = make_repository(tmp_path / "main")
    script = commit_queue_runtime(main)
    git(main, "worktree", "add", "-q", "-b", "topic", str(tmp_path / "topic"))
    queue = main / ".training_queue"
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "last.ckpt").touch()

    def run(name: str, *, days: int = 40, output: Path | None = checkpoints) -> Path:
        directory = queue / "repro" / f"{END_NS - days * DAY_NS}_1_{name}"
        (directory / "predictions").mkdir(parents=True)
        (directory / "predictions/pred_test.npz").write_bytes(b"p" * 3 * MIB)
        (directory / "predictions/metrics.json").write_text("{}")
        (directory / "uncommitted.patch").write_bytes(b"c" * 2 * MIB)
        if output is not None:
            (directory / "output_dir.txt").write_text(f"{output}\n")
        return directory

    replaceable, young = run("replaceable"), run("young", days=29)
    published, drafted, active = run("published"), run("drafted"), run("active")
    last, unplaced = run("last", output=tmp_path / "gone"), run("unplaced", output=None)
    (main / "knowledge").mkdir()
    (main / "knowledge/note.md").write_text(f"see {published.name} for details\n")
    git(main, "add", "knowledge")
    git(main, "commit", "-qm", "note")
    (tmp_path / "topic/knowledge").mkdir()
    (tmp_path / "topic/knowledge/draft.md").write_text(f"{drafted.name}\n")
    (queue / "running").mkdir()
    (queue / "running" / f"{active.name}.job").touch()

    def prune(*arguments: str) -> subprocess.CompletedProcess[str]:
        environment = queue_env(queue, tmp_path / "gpu.lock")
        environment["TRAINING_QUEUE_TEST_NOW_NS"] = str(END_NS)
        return subprocess.run(
            ["bash", str(script), "prune-repro", "--min-size", "1", *arguments],
            cwd=main,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    before = contents(queue)
    listing = prune()
    assert listing.returncode == 0, listing.stderr
    assert contents(queue) == before
    decisions = {
        line.rsplit("  ", 1)[1].rsplit("_", 1)[1]: line.rsplit("  ", 2)[1]
        for line in listing.stdout.splitlines()[:-1]
    }
    assert {name for name, text in decisions.items() if text == "would delete"} == {"replaceable"}
    for name, reason in (
        ("young", "not older than 30 days"),
        ("published", "named in knowledge/"),
        ("drafted", "named in knowledge/"),
        ("active", "active job"),
        ("last", "its checkpoints are gone"),
        ("unplaced", "the place of its checkpoints is unknown"),
    ):
        assert reason in decisions[name]

    assert prune("--delete").returncode == 0
    output = f"repro/{replaceable.name}/predictions/pred_test.npz"
    after = contents(queue)
    assert before.keys() - after.keys() == {output}
    (entry,) = json.loads(after.pop(f"repro/{replaceable.name}/pruned.json")[1])
    assert entry["path"] == "predictions/pred_test.npz"
    assert entry["size_bytes"] == 3 * MIB
    assert entry["sha256"] == hashlib.sha256(before.pop(output)[1]).hexdigest()
    assert after == before

    # Naming a run overrides doubts about its value, never its use.
    chosen = [word for run in (last, published, active) for word in ("--job", run.name)]
    assert prune("--delete", *chosen).returncode == 0
    remaining = contents(queue)
    assert before.keys() - remaining.keys() == {f"repro/{last.name}/predictions/pred_test.npz"}
    assert young.name in str(remaining.keys()) and unplaced.name in str(remaining.keys())
    unknown = prune("--job", "1790000000000000000_1_unknown")
    assert unknown.returncode == 1 and "no such run" in unknown.stderr


def test_cleanup_outside_a_checkout_is_refused(
    tmp_path: Path, queue: Path, lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed bundle cannot see which runs knowledge/ still needs."""
    bundle = install_bundle(tmp_path, monkeypatch)
    run_queue(queue, lock, "status", cwd=tmp_path)
    refused = run_queue(queue, lock, "prune-repro", cwd=tmp_path, check=False)
    assert refused.returncode == 1 and "use the queue of a checkout" in refused.stderr
    assert (bundle / "queue_repro.py").exists()


def install_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bundle = tmp_path / "opt/bin"
    subprocess.run(
        ["bash", str(ROOT / "scripts/github_actions/install_queue_bundle.sh"), str(bundle)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(training_queue, "QUEUE_SCRIPT", bundle / "training_queue.sh")
    return bundle


@pytest.mark.parametrize("scenes", [0, 2])
def test_installed_bundle_deletes_checkpoints_only_after_saved_predictions(
    tmp_path: Path, queue: Path, lock: Path, monkeypatch: pytest.MonkeyPatch, scenes: int
) -> None:
    """Outside a checkout, and with a system Python that has no NumPy."""
    install_bundle(tmp_path, monkeypatch)
    # -S also drops the stand-in for D:, so the capacity check keeps its site.
    shim(
        tmp_path / "bin",
        "python3",
        'case "$*" in *d_capacity.py*) exec python3 "$@" ;; esac\nexec python3 -S "$@"',
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    predictions, checkpoint = tmp_path / "pred_test.npz", tmp_path / "run/last.ckpt"
    np.savez_compressed(predictions, scene_ids=np.array(["a", "b"])[:scenes])
    checkpoint.parent.mkdir()
    checkpoint.write_text("weights")
    command = (
        'mkdir "$TENNIS_REPRO_DIR/predictions" && '
        f'cp {predictions} "$TENNIS_REPRO_DIR/predictions/" && '
        f'echo {shlex.quote(str(checkpoint.parent))} > "$TENNIS_REPRO_DIR/output_dir.txt"'
    )
    added = run_queue(queue, lock, "add", command, "--prune-ckpt", cwd=tmp_path)
    job = added.stdout.split()[1]
    log = drain(queue, lock)
    assert outcome(queue, job)[0] == "done"
    assert checkpoint.exists() == (scenes == 0), log
    assert (queue / "repro" / job[:-4] / "predictions/pred_test.npz").exists()
