"""Actions must preserve CPU test coverage and propagate pytest failures."""

from __future__ import annotations

import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from click.testing import CliRunner

from scripts.ci_metrics.runner import test_environment as headless_environment

REPO_ROOT = Path(__file__).resolve().parents[3]


def _workflow(name: str = "ci.yml") -> dict[str, Any]:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows" / name).read_text())
    # PyYAML treats the unquoted key `on` as a YAML 1.1 boolean.
    if True in workflow:
        workflow["on"] = workflow.pop(True)
    return cast(dict[str, Any], workflow)


def _matches_actions_path(path: str, pattern: str) -> bool:
    # The documented Actions operators used by these paths-ignore lists.
    atoms = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "[a-z0-9]+": "[a-z0-9]+"}
    parts = re.split(r"(\*\*/|\*\*|\*|\[a-z0-9\]\+)", pattern)
    return (
        re.fullmatch("".join(atoms.get(part, re.escape(part)) for part in parts), path)
        is not None
    )


@pytest.mark.parametrize(
    "changes",
    [
        "logs",
        "decision_logs",
        "readmes",
        "existing_event_edit",
        "handwritten_readme",
        "mixed_log_formats",
        "code",
        "mixed",
    ],
)
def test_labeler_ignores_only_record_paths(changes: str) -> None:
    labeler = _workflow("pull-request-labeler.yml")
    labeler_events = labeler["on"]
    assert "push" not in labeler_events
    selected = labeler_events["pull_request_target"]
    assert selected["types"] == [
        "opened",
        "synchronize",
        "reopened",
        "ready_for_review",
    ]
    assert "paths" not in selected
    ignored = selected["paths-ignore"]
    expected_ignored = {
        f".agents/logs/parents/**/{n}"
        for n in ("instruction.md", "final.md", "meta.json")
    } | {
        ".agents/logs/parents/parent-*/activity-*/event-*.json",
        ".agents/logs/parents/README.md",
        ".agents/logs/parents/parent-*/README.md",
        ".agents/logs/parents/parent-*/activity-*/README.md",
        ".agents/logs/parents/parent-*/child-*/README.md",
        ".agents/logs/parents/parent-*/child-*/d-*/README.md",
        ".agents/logs/parents/parent-*/child-*/d-*/*-*/README.md",
    }
    assert set(ignored) == expected_ignored

    log = ".agents/logs/parents/parent-1/child-10/d-abc/0001-initial/"
    worker_logs = [log + n for n in ("instruction.md", "final.md", "meta.json")]
    decision_logs = [".agents/logs/parents/parent-1/activity-public/event-public.json"]
    readmes = [
        ".agents/logs/parents/README.md",
        ".agents/logs/parents/parent-1/README.md",
        ".agents/logs/parents/parent-1/activity-public/README.md",
        ".agents/logs/parents/parent-index-legacy-0001/README.md",
        ".agents/logs/parents/parent-1/activity-index-activities-0001/README.md",
        ".agents/logs/parents/parent-1/activity-public-records-0001/README.md",
        ".agents/logs/parents/parent-1/child-10/README.md",
        ".agents/logs/parents/parent-1/child-10/d-abc/README.md",
        ".agents/logs/parents/parent-1/child-10/d-abc/turn-0001/README.md",
        ".agents/logs/parents/parent-1/child-10/d-index-activities-0001/README.md",
        ".agents/logs/parents/parent-1/child-10/d-abc/page-children-0001/README.md",
        log + "README.md",
    ]
    code = ["src/utils/example.py"]
    files = {
        "logs": worker_logs,
        "decision_logs": decision_logs,
        "readmes": readmes,
        "existing_event_edit": decision_logs,
        "handwritten_readme": [readmes[1]],
        "mixed_log_formats": [*worker_logs, *decision_logs, *readmes],
        "code": code,
        "mixed": [*worker_logs, *decision_logs, *readmes, *code],
    }[changes]
    should_run = changes in {"code", "mixed"}
    assert (
        any(
            not any(_matches_actions_path(p, pattern) for pattern in ignored)
            for p in files
        )
        is should_run
    )
    for ordinary in (
        ".agents/ops/issues/evidence.py",
        ".agents/ops/lib/publication.py",
        ".agents/ops/cleanup/README.md",
        "tests/e2e/agents_ops/test_agents_docs.py",
        ".github/workflows/ci.yml",
        log + "stderr.log",
        ".agents/logs/parents/parent-1/activity-public/private.json",
    ):
        assert not any(_matches_actions_path(ordinary, pattern) for pattern in ignored)


def _check_triggers(workflow: dict[str, Any]) -> None:
    # A pause must be explicit in the Actions UI. Never accept a lost trigger
    # or a partial return to service as an intentional maintenance window.
    if workflow.get("run-name") == "Manual CI (automatic runs paused)":
        assert workflow["on"] == {"workflow_dispatch": None}
        return
    assert workflow["on"] == {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    }


def test_ci_pause_and_recovery_require_an_explicit_transition() -> None:
    automatic = {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    }
    manual = {"workflow_dispatch": None}
    paused = "Manual CI (automatic runs paused)"
    _check_triggers({"on": automatic})
    _check_triggers({"on": manual, "run-name": paused})
    for invalid in (
        {"on": manual},
        {"on": automatic, "run-name": paused},
        {"on": {**manual, "push": automatic["push"]}},
        {"on": {**manual, "pull_request": None}},
        {"on": {**automatic, "pull_request": {"paths": ["src/**"]}}},
        {"on": {}, "run-name": paused},
    ):
        with pytest.raises(AssertionError):
            _check_triggers(invalid)


def test_all_pr_and_main_events_require_lint_and_cpu_units() -> None:
    workflow = _workflow()
    _check_triggers(workflow)
    jobs = workflow["jobs"]
    assert set(jobs) == {"lint", "tests", "python"}
    for name in ("lint", "tests"):
        job = jobs[name]
        assert "needs" not in job and "if" not in job
        assert not job.get("continue-on-error")
        assert any(
            step.get("run") == "uv sync --locked --no-group gpu --group cpu"
            for step in job["steps"]
        )
    lint = "\n".join(step.get("run", "") for step in jobs["lint"]["steps"])
    assert "spin lint" in lint
    assert all(cmd in lint for cmd in ("cargo fmt", "cargo clippy", "cargo test"))
    unit = jobs["tests"]
    assert "services" not in unit
    assert all(
        not re.search(r"\b(?:cargo|rustup)\b|\.native/bin", step.get("run", ""))
        for step in unit["steps"]
    )
    assert unit["env"]["CUDA_VISIBLE_DEVICES"] == ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert unit["env"][variable] == "1"
    steps = {step["name"]: step for step in unit["steps"]}
    test = steps["Test"]
    assert "if" not in test and not test.get("continue-on-error")
    assert steps["Summarize test measurements"]["if"] == "always()"
    upload = steps["Upload test measurements"]
    assert upload["if"] == "always()"
    assert upload["with"]["if-no-files-found"] == "error"
    assert "github.run_attempt" in upload["with"]["name"]
    assert "--unit-ci" in shlex.split(test["run"])
    for path in ("knowledge.yml", "tennis-web.yml"):
        for other in _workflow(path)["jobs"].values():
            for step in other["steps"]:
                run = step.get("run", "")
                assert not any(
                    cmd in run
                    for cmd in (
                        "tests/e2e/",
                        "tests/integration/",
                        "test:e2e",
                        "test:startup",
                    )
                ), (path, run)


@pytest.mark.parametrize("failure", ["install", "backend", "test", "missing_summary"])
def test_unit_summary_distinguishes_preparation_from_test_failure(
    tmp_path: Path, failure: str
) -> None:
    job = _workflow()["jobs"]["tests"]
    steps = {step["name"]: step for step in job["steps"]}
    summary = steps["Summarize test measurements"]
    directory = tmp_path / steps["Upload test measurements"]["with"]["path"]
    env = {
        **os.environ,
        "GITHUB_STEP_SUMMARY": str(tmp_path / "job.md"),
        "GITHUB_SHA": "a" * 40,
        "GITHUB_RUN_ID": "17",
        "GITHUB_RUN_ATTEMPT": "2",
        "RUNNER_OS": "Linux",
        "RUNNER_ARCH": "X64",
    }
    preparation = failure in {"install", "backend"}
    for name, variable in (
        ("Checkout", "CHECKOUT"),
        ("Set up uv and Python 3.11", "SETUP_UV"),
        ("Install locked CPU environment", "INSTALL"),
        ("Verify CPU backend", "BACKEND"),
        ("Test", "TEST"),
    ):
        step_id = steps[name]["id"]
        assert summary["env"][variable] == "${{ steps." + step_id + ".outcome }}"
        env[variable] = "failure" if failure == variable.lower() else "success"
    if preparation:
        env["TEST"] = "skipped"
        if failure == "install":
            env["BACKEND"] = "skipped"
    elif failure == "test":
        directory.mkdir(parents=True)
        (directory / "summary.md").write_text("1 test failed")
    result = subprocess.run(
        ["bash", "-c", summary["run"]], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=5,
    )
    assert (result.returncode == 0) == (failure != "missing_summary"), result.stderr
    record = (directory / "preparation.md").read_text()
    assert env["GITHUB_SHA"] in record
    assert ("pytest did not start" in record) == preparation
    if failure != "missing_summary":
        assert f"{failure}=failure" in record
    body = (tmp_path / "job.md").read_text()
    assert record in body
    assert ("1 test failed" in body) == (failure == "test")


def test_spin_hides_cuda_only_for_direct_unit_ci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test = runpy.run_path(str(REPO_ROOT / ".spin/cmds.py"))["test"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    observed = []

    def capture(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env = kwargs["env"] if kwargs["env"] is not None else os.environ
        observed.append(env["CUDA_VISIBLE_DEVICES"])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", capture)
    for args in (["--unit-ci"], ["--all", "-m", "cuda"]):
        result = CliRunner().invoke(test, args)
        assert result.exit_code == 0, result.exception
    assert observed == ["", "0"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("existing", [False, True])
def test_retired_plan_command_fails_without_writing(
    tmp_path: Path, existing: bool
) -> None:
    output = tmp_path / "plan.json"
    if existing:
        output.write_text("previous plan")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ci_metrics.plan", "--output", str(output)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert "retired" in result.stderr and "--unit-ci" in result.stderr
    if existing:
        assert output.read_text() == "previous plan"
    else:
        assert not output.exists()


def test_python_check_rejects_failed_skipped_or_cancelled_jobs() -> None:
    from itertools import product

    job = _workflow()["jobs"]["python"]
    assert job["name"] == "Python"
    assert job["if"] == "always()"
    assert set(job["needs"]) == {"lint", "tests"}
    (step,) = job["steps"]
    assert "if" not in step and not step.get("continue-on-error")
    assert step["env"] == {
        "LINT": "${{ needs.lint.result }}",
        "UNIT": "${{ needs.tests.result }}",
    }
    for lint, unit in product(("success", "failure", "skipped", "cancelled"), repeat=2):
        result = subprocess.run(
            ["bash", "-ec", step["run"]],
            env={**os.environ, "LINT": lint, "UNIT": unit},
            capture_output=True,
            timeout=5,
        )
        assert (result.returncode == 0) == (lint == unit == "success"), (lint, unit)


@pytest.mark.parametrize(
    ("option", "via_environment"),
    [
        ("python_files=test_preview.py", False),
        ("python_functions=test_preview_rejects_*", True),
        ("python_classes=TestPreview", False),
    ],
)
def test_direct_unit_ci_rejects_collection_overrides(
    tmp_path: Path, option: str, via_environment: bool
) -> None:
    _copy_unit_command(tmp_path)
    for directory in ("tests/unit", "src/tennis_web/tests"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "tests/unit/test_preview.py").write_text(
        "def test_preview_rejects_invalid(): pass\n"
    )
    (tmp_path / "src/tennis_web/tests/test_web.py").write_text(
        "class TestWeb:\n    def test_routes(self): pass\n"
    )
    env = headless_environment(dict(os.environ))
    command = [sys.executable, "-m", "spin", "test", "--unit-ci", "--serial", "--no-cov"]
    if via_environment:
        env["PYTEST_ADDOPTS"] = f"-o {option}"
    else:
        command.extend(["-o", option])
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert f"CPU Unit requires {option.split('=')[0]} from pyproject.toml" in output


@pytest.mark.parametrize(("flag", "via_environment"), [("--lf", False), ("--last-failed", True)])
def test_unit_ci_rejects_cached_failure_selection(
    tmp_path: Path, flag: str, via_environment: bool
) -> None:
    _copy_unit_command(tmp_path)
    for relative in ("tests/unit/test_retry.py", "src/tennis_web/tests/test_other.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_text("def test_passes(): pass\n")
    cache = tmp_path / ".pytest_cache/v/cache/lastfailed"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"tests/unit/test_retry.py::test_passes": True}))
    env = headless_environment(dict(os.environ))
    command = [sys.executable, "-m", "spin", "test", "--unit-ci", "--serial", "--no-cov"]
    if via_environment:
        env["PYTEST_ADDOPTS"] = flag
    else:
        command.append(flag)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "CPU Unit cannot use --lf/--last-failed" in output, output


@pytest.mark.parametrize(
    ("flag", "via_environment"),
    [("--collect-only", True), ("--setup-only", False), ("--setup-plan", True)],
)
def test_unit_ci_rejects_execution_omission(
    tmp_path: Path, flag: str, via_environment: bool
) -> None:
    _copy_unit_command(tmp_path)
    for relative in ("tests/unit/test_one.py", "src/tennis_web/tests/test_two.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_text("def test_required(): raise AssertionError('must run')\n")
    env = headless_environment(dict(os.environ))
    command = [sys.executable, "-m", "spin", "test", "--unit-ci", "--serial", "--no-cov"]
    if via_environment:
        env["PYTEST_ADDOPTS"] = flag
    else:
        command.append(flag)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert f"CPU Unit cannot use {flag}" in output, output


def _copy_unit_command(tmp_path: Path) -> None:
    (tmp_path / ".spin").mkdir()
    for source in ("pyproject.toml", ".spin/cmds.py"):
        shutil.copyfile(REPO_ROOT / source, tmp_path / source)
    shutil.copytree(
        REPO_ROOT / "scripts/ci_metrics",
        tmp_path / "scripts/ci_metrics",
        ignore=shutil.ignore_patterns("__pycache__", "node_modules"),
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "ok",
        "test_failure",
        "unit_boundaries",
        "collection_error",
        "zero",
        "skip",
        "module_skip",
        "missing_file",
        "missing_node",
        "extra_node",
    ],
)
def test_actions_unit_command_enforces_collection_and_execution(
    tmp_path: Path, scenario: str
) -> None:
    job = _workflow()["jobs"]["tests"]
    command = shlex.split(
        next(step["run"] for step in job["steps"] if step["name"] == "Test")
    )
    assert command[:4] == [".venv/bin/python", "-m", "scripts.ci_metrics", "run"]
    workers = command.index("--workers") + 1
    assert command[workers] == "4"
    # Keep the local probe within two workers while exercising cross-worker checks.
    command[workers] = "2"
    _copy_unit_command(tmp_path)
    # Exercise both filename patterns, unmarked units and a mixed Web module.
    # Accidental imports of other layers fail before marker selection.
    samples = {
        "tests/unit/new_test.py": "def test_plain(): pass\n@pytest.mark.unit\ndef test_marked(): pass",
        "src/tennis_web/tests/test_web.py": "def test_web(): pass",
        "tests/integration/test_db.py": 'raise AssertionError("imported excluded layer")',
        "tests/e2e/test_cli.py": 'raise AssertionError("imported excluded layer")',
    }
    if scenario == "zero":
        samples["tests/unit/new_test.py"] = samples[
            "src/tennis_web/tests/test_web.py"
        ] = ""
    samples["tests/unit/test_resources.py"] = "\n".join(
        f"@pytest.mark.{marker}\ndef test_{marker}(): assert False"
        for marker in ("local_data", "cuda", "system_deps", "e2e")
    )
    samples["src/tennis_web/tests/test_web.py"] += (
        "\n@pytest.mark.postgres\ndef test_postgres(): assert False"
        "\n@pytest.mark.integration\ndef test_http(): assert False"
    )
    if scenario == "test_failure":
        samples["tests/unit/test_bad.py"] = (
            "def test_bad(): assert False\n"
            "@pytest.fixture\ndef broken(): raise RuntimeError('setup failure')\n"
            "def test_setup(broken): pass"
        )
    elif scenario == "unit_boundaries":
        # Each operation would reach a real boundary if its guard went missing.
        samples["tests/unit/test_boundaries.py"] = """
import multiprocessing
import socket
import subprocess
import sys

import av
import torch
from pytorch_lightning import LightningModule, Trainer
from starlette.testclient import TestClient
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def test_process():
    subprocess.run([sys.executable, "-c", "pass"], check=True, timeout=5)


def test_process_pool():
    process = multiprocessing.Process()
    process.start()
    process.join(timeout=5)


def test_server():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))


@pytest.mark.parametrize("method", ["fit", "validate", "test", "predict", "save_checkpoint"])
def test_trainer(method):
    getattr(Trainer, method)(None)


def test_video_encoding(tmp_path):
    with av.open(str(tmp_path / "clip.mp4"), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.encode(av.VideoFrame(16, 16, "yuv420p"))


def test_video_decoding():
    av.CodecContext.create("mpeg4", "r").decode(None)


def test_direct_restore(tmp_path):
    source = torch.nn.Linear(1, 1)
    target = torch.nn.Linear(1, 1)
    path = tmp_path / "model.pt"
    torch.save({"state_dict": source.state_dict()}, path)
    target.load_state_dict(torch.load(path, weights_only=True)["state_dict"])


def test_in_memory_equivalence():
    torch.nn.Linear(1, 1).load_state_dict(torch.nn.Linear(1, 1).state_dict())


def test_lightning_restore():
    LightningModule.load_from_checkpoint("unused.ckpt")


@pytest.mark.parametrize("owner", [Optimizer, LRScheduler])
def test_restore_training(owner):
    owner.load_state_dict(None, {})


def test_loopback_http():
    TestClient(None)
"""
    elif scenario == "collection_error":
        samples["tests/unit/test_bad.py"] = 'raise ImportError("broken unit import")'
    elif scenario == "skip":
        samples["tests/unit/test_bad.py"] = 'def test_skip(): pytest.skip("no input")'
    elif scenario == "module_skip":
        samples["tests/unit/test_bad.py"] = (
            'pytest.skip("no module", allow_module_level=True)'
        )
    elif scenario == "missing_file":
        command.append("--ignore=src/tennis_web/tests/test_web.py")
    elif scenario == "missing_node":
        command.extend(["-k", "not test_web"])
    elif scenario == "extra_node":
        command.extend(["-m", "not cuda"])
    for relative, text in samples.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import pytest\n" + text + "\n")
    completed = subprocess.run(
        [sys.executable, *command[1:]],
        cwd=tmp_path,
        env={**headless_environment(dict(os.environ)), **job["env"]},
        capture_output=True,
        text=True,
        timeout=90,
    )
    output = completed.stdout + completed.stderr
    directory = tmp_path / command[command.index("--output") + 1]
    summary = json.loads((directory / "summary.json").read_text())
    assert (directory / "pytest.log").read_text() in output
    assert "imported excluded layer" not in output
    assert (completed.returncode == 0) == (scenario == "ok"), output
    assert summary["successful_test_baseline"] == (scenario == "ok")
    if scenario == "ok":
        assert summary["issues"] == []
        assert summary["counts"] == {"passed": 3}
        assert set(json.loads((directory / "inventory.json").read_text())) == {
            "tests/unit/new_test.py::test_plain",
            "tests/unit/new_test.py::test_marked",
            "src/tennis_web/tests/test_web.py::test_web",
        }
    elif scenario == "test_failure":
        assert summary["counts"] == {"failed": 2, "passed": 3}
        assert "setup failure" in output and "AssertionError" in output
    elif scenario == "unit_boundaries":
        assert summary["counts"] == {"passed": 4, "failed": 15}
        for operation in (
            "subprocess.Popen", "multiprocessing.Process.start", "socket.bind",
            "Trainer.fit", "Trainer.validate", "Trainer.test", "Trainer.predict",
            "Trainer.save_checkpoint", "LightningModule.load_from_checkpoint",
            "Optimizer.load_state_dict", "LRScheduler.load_state_dict", "TestClient",
            "torch.load -> Module.load_state_dict", "VideoStream.encode",
            "VideoCodecContext.decode",
        ):
            assert f"CPU Unit cannot execute {operation}" in output, output
    elif scenario == "collection_error":
        assert summary["collection_results"]
        assert "broken unit import" in output
    elif scenario == "skip":
        assert summary["counts"] == {"passed": 3, "skipped": 1}
    elif scenario == "module_skip":
        assert any(
            result["outcome"] == "skipped"
            and result["nodeid"] == "tests/unit/test_bad.py"
            for result in summary["collection_results"]
        )
    else:
        reason = {
            "zero": "no CPU units selected",
            "missing_file": "uncollected files",
            "missing_node": "missing CPU units",
            "extra_node": "unexpected tests",
        }[scenario]
        assert reason in output, output


@pytest.mark.parametrize(
    "scenario, expected, reason",
    [
        ("download", 0, None),
        ("cached", 0, None),
        ("corrupt_download", 1, "SHA-256 mismatch"),
        ("corrupt_cache", 1, "SHA-256 mismatch"),
        ("dangling_cache_link", 1, "cache archive is a symlink"),
        ("live_cache_link", 1, "cache archive is a symlink"),
        ("interrupted_cache_download", 28, "interrupted cache download"),
        ("download_failure", 42, "download unavailable"),
        ("timeout", 28, "download timed out"),
        ("bad_archive", 1, "preparation failed"),
        ("version_failure", 44, "broken executable"),
        ("missing_codec", 1, "libx264"),
        ("missing_probe", 1, "ffprobe"),
        ("bad_probe_version", 1, "unexpected ffprobe version"),
        ("signature_failure", 43, "invalid signature"),
        ("wrong_signer", 1, "pinned signer"),
        ("signed_pin_mismatch", 1, "differs from signed SHA256SUMS"),
    ],
)
def test_system_dependencies_are_verified_and_failures_are_not_hidden(
    tmp_path: Path, scenario: str, expected: int, reason: str | None
) -> None:
    import hashlib
    import io
    import tarfile
    import zipfile

    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "python3").symlink_to(sys.executable)
    log = tmp_path / "calls.jsonl"
    manifest = json.loads(
        (REPO_ROOT / "scripts/ci_metrics/system-deps.json").read_text()
    )
    archives = tmp_path / "archives"
    archives.mkdir()
    for row in manifest["binaries"]:
        source = (
            f"#!{sys.executable}\nimport sys\n"
            + (
                "print('broken executable', file=sys.stderr); sys.exit(44)\n"
                if scenario == "version_failure"
                else ""
            )
            + (
                f"print({('' if scenario == 'missing_codec' else 'libx264')!r} if '-encoders' in sys.argv else 'ffmpeg version {row['version']} fixture')\n"
                if row["name"] == "ffmpeg"
                else f"print('rclone {row['version']}')\n"
            )
        ).encode()
        archive = archives / row["url"].rsplit("/", 1)[-1]
        if row["format"] == "tar.xz":
            with tarfile.open(archive, "w:xz") as tar:
                info = tarfile.TarInfo(row["member"])
                info.size = len(source)
                tar.addfile(info, io.BytesIO(source))
                if scenario != "missing_probe":
                    probe_source = (
                        f"#!{sys.executable}\nimport sys\n"
                        + (
                            "print('invalid probe version')\n"
                            if scenario == "bad_probe_version"
                            else f"print('ffprobe version {row['version']} fixture')\n"
                        )
                    ).encode()
                    probe_info = tarfile.TarInfo(
                        row["member"].removesuffix("ffmpeg") + "ffprobe"
                    )
                    probe_info.size = len(probe_source)
                    tar.addfile(probe_info, io.BytesIO(probe_source))
        else:
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr(row["member"], source)
        if scenario == "bad_archive" and row["name"] == "ffmpeg":
            archive.write_bytes(b"not an archive")
        row["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest["rclone_sums"] = "sums"
    manifest["rclone_key"] = "key"
    (tmp_path / "key").write_text("fixture key verified by fake gpg")
    rclone = manifest["binaries"][1]
    (tmp_path / "sums").write_text(
        f"{rclone['sha256']}  {rclone['url'].rsplit('/', 1)[-1]}\n"
    )
    if scenario == "signed_pin_mismatch":
        rclone["sha256"] = "0" * 64
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache = tmp_path / "cache"
    ffmpeg_archive = manifest["binaries"][0]["url"].rsplit("/", 1)[-1]
    outside_cache = tmp_path / "outside-cache"
    interruption = tmp_path / "interrupted"
    common = (
        "import json, os, sys, shutil\nfrom pathlib import Path\n"
        f"scenario = {scenario!r}\n"
        f"with open({str(log)!r}, 'a') as stream: "
        "stream.write(json.dumps(sys.argv) + chr(10))\n"
    )

    def executable(name: str, source: str) -> None:
        path = binary / name
        path.write_text(f"#!{sys.executable}\n" + common + source)
        path.chmod(0o755)

    executable("sudo", "sys.exit('Ubuntu unavailable: sudo must never run')\n")
    executable("apt-get", "sys.exit('Ubuntu unavailable: apt must never run')\n")
    executable("ffmpeg", "sys.exit('unverified host binary must never run')\n")
    executable("ffprobe", "sys.exit('unverified host binary must never run')\n")
    executable("rclone", "sys.exit('unverified host binary must never run')\n")
    executable(
        "curl",
        "assert sys.argv[sys.argv.index('--max-time') + 1] == '180'\n"
        "assert sys.argv[sys.argv.index('--retry') + 1] == '0'\n"
        "assert sys.argv[sys.argv.index('--proto-redir') + 1] == '=https'\n"
        "if scenario == 'download_failure': print('download unavailable', file=sys.stderr); sys.exit(42)\n"
        "if scenario == 'timeout': print('download timed out', file=sys.stderr); sys.exit(28)\n"
        "destination = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "if scenario == 'interrupted_cache_download':\n"
        f"    assert destination.parent == Path({str(cache)!r})\n"
        "    assert destination.name != sys.argv[-1].rsplit('/', 1)[-1]\n"
        f"    interruption = Path({str(interruption)!r})\n"
        "    if not interruption.exists():\n"
        "        destination.write_bytes(b'partial archive')\n"
        "        interruption.touch()\n"
        "        print('interrupted cache download', file=sys.stderr)\n"
        "        sys.exit(28)\n"
        f"shutil.copyfile(Path({str(archives)!r}) / sys.argv[-1].rsplit('/', 1)[-1], destination)\n"
        "if scenario == 'corrupt_download': destination.write_bytes(b'corrupt')\n",
    )
    executable(
        "gpg",
        "assert '--no-auto-key-retrieve' in sys.argv and '--no-autostart' in sys.argv\n"
        "if '--decrypt' in sys.argv:\n"
        "    if scenario == 'signature_failure': print('invalid signature', file=sys.stderr); sys.exit(43)\n"
        f"    print('[GNUPG:] VALIDSIG {('0' * 40 if scenario == 'wrong_signer' else manifest['rclone_signer'])} 2026 fixture')\n"
        "    shutil.copyfile(sys.argv[-1], sys.argv[sys.argv.index('--output') + 1])\n",
    )
    if scenario in {"cached", "corrupt_cache"}:
        shutil.copytree(archives, cache)
        if scenario == "corrupt_cache":
            (cache / ffmpeg_archive).write_bytes(b"corrupt")
    if scenario in {"dangling_cache_link", "live_cache_link"}:
        cache.mkdir()
        if scenario == "live_cache_link":
            shutil.copyfile(archives / ffmpeg_archive, outside_cache)
        (cache / ffmpeg_archive).symlink_to(outside_cache)
    output = tmp_path / "installed"
    github_path = tmp_path / "github-path"
    installer = REPO_ROOT / "scripts/ci_metrics/install_system_deps.sh"

    def install() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "/bin/bash",
                str(installer),
                "--manifest",
                str(manifest_path),
                "--cache",
                str(cache),
                "--output",
                str(output),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PATH": str(binary), "GITHUB_PATH": str(github_path)},
            capture_output=True,
            text=True,
            timeout=10,
        )

    completed = install()
    assert completed.returncode == expected, completed.stdout + completed.stderr
    if reason:
        assert reason in completed.stdout + completed.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any(
        Path(row[0]).name in {"apt-get", "sudo", "ffmpeg", "ffprobe", "rclone"}
        for row in calls
    )
    if scenario in {
        "cached",
        "corrupt_cache",
        "dangling_cache_link",
        "live_cache_link",
        "signature_failure",
        "wrong_signer",
        "signed_pin_mismatch",
    }:
        assert not any(Path(row[0]).name == "curl" for row in calls)
    if expected == 0:
        assert github_path.read_text().strip() == str(output / "bin")
        assert all(
            (output / "bin" / name).is_file()
            for name in ("ffmpeg", "ffprobe", "rclone")
        )
        assert "Verified rclone SHA256SUMS signature" in completed.stdout
    else:
        assert not github_path.exists()
        assert not (output / "bin").exists()
    if scenario == "dangling_cache_link":
        assert not outside_cache.exists() and (cache / ffmpeg_archive).is_symlink()
    if scenario == "live_cache_link":
        assert outside_cache.read_bytes() == (archives / ffmpeg_archive).read_bytes()
        assert (cache / ffmpeg_archive).is_symlink()
    if scenario == "interrupted_cache_download":
        assert interruption.is_file()
        assert not list(cache.iterdir())
        # An installer killed without unwinding can leave an unpublished part.
        (cache / f".{ffmpeg_archive}.previous.part").write_bytes(b"partial archive")
        retry = install()
        assert retry.returncode == 0, retry.stdout + retry.stderr
        assert (cache / ffmpeg_archive).read_bytes() == (
            archives / ffmpeg_archive
        ).read_bytes()
        assert github_path.read_text().strip() == str(output / "bin")


def test_cpu_dependency_group_preserves_default_gpu_environment() -> None:
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    assert "gpu" in config["tool"]["uv"]["default-groups"]
    assert [{"group": "cpu"}, {"group": "gpu"}] in config["tool"]["uv"]["conflicts"]
    for name in ("torch", "torchvision"):
        registries = {
            package["source"]["registry"]
            for package in lock["package"]
            if package["name"] == name
        }
        assert registries == {
            "https://pypi.org/simple",
            "https://download.pytorch.org/whl/cpu",
        }
