"""Every ops entry starts as a tl launch; direct checkout launches are refused.

Two checks keep the switch to ``tl`` complete:

* Each module of ``runtime/entries.json`` refuses a launch that neither ``tl``
  nor an explicit development launch prepared, with exit 78 and a reason code.
* The tracked files contain no other way to start an entry. Tests (fixtures),
  history records and the explicit development launches listed in
  ``ALLOWED`` are the exceptions, each with its reason.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import unmanaged_launch

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"
ENTRIES: dict[str, dict[str, str]] = json.loads(
    (OPS / "runtime/entries.json").read_bytes()
)["entries"]
# Run by path from the training queue and deployed alone in the CI queue bundle
# (.agents/skills/training-queue, scripts/github_actions/install_queue_bundle.sh).
# It reads only its own measurement inputs; the tl entry also serves it.
UNGUARDED = {"d-capacity"}
# Fixtures, and records of past runs and decisions, are not launch paths.
RECORDS = ("tests/", ".agents/memory/", ".agents/logs/", "knowledge/")
WORKFLOW_DEV_LAUNCH = "TL_RUNTIME_ROOT: ${{ github.workspace }}"
ALLOWED = {
    # The Stable Core's own verification child of a candidate generation.
    ".agents/ops/native/README.md": "tl-runtime runs runtime.verify",
    ".agents/ops/runtime/README.md": "tl-runtime runs runtime.verify",
    ".agents/ops/native/tl-runtime/src/verify.rs": "tl-runtime runs runtime.verify",
    # Describe the GitHub Actions entry, an explicit development launch.
    ".agents/ops/issue_supplement/README.md": "CI workflow entry",
    ".agents/ops/issue_supplement/__init__.py": "CI workflow entry",
    # Standalone path runs outside any generation (see UNGUARDED).
    ".agents/skills/training-queue/scripts/training_queue.sh": "d_capacity.py by path",
    "scripts/github_actions/install_queue_bundle.sh": "d_capacity.py bundle",
}

_modules = sorted({row["module"] for row in ENTRIES.values()} | {"runtime.verify"})
_module = "|".join(map(re.escape, _modules))
LAUNCH = re.compile(
    # python -m <entry module>, also as an argv list.
    rf"\bpython3?(?:\s+-[A-Za-z]+)*\s+-m\s+(?:{_module})\b"
    rf"|[\"']-m[\"'],\s*[\"'](?:{_module})[\"']"
    # python .agents/ops/<module>.py, or a helper path that a shell runs.
    r"|\bpython3?(?:\s+-[A-Za-z]+)*\s+[\"']?\S*\.agents/ops/\S+\.py"
    r"|\.agents/ops/lib/d_capacity\.py"
)


def _tracked() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [name for name in os.fsdecode(listed).split("\0") if name]


def _launches() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for name in _tracked():
        if name.startswith(RECORDS):
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        lines = [line.strip() for line in text.splitlines() if LAUNCH.search(line)]
        if lines:
            found[name] = lines
    return found


@pytest.mark.parametrize("entry", sorted(set(ENTRIES) - UNGUARDED))
def test_direct_entry_launch_is_refused_with_a_reason(
    entry: str, tmp_path: Path
) -> None:
    command, env = unmanaged_launch(ENTRIES[entry]["module"], "--help", env=os.environ)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 78, result.stdout + result.stderr
    assert result.stdout == ""
    refusal = json.loads(result.stderr.strip().splitlines()[-1])
    assert refusal["error"] == "runtime_launch_refused"
    assert refusal["code"] == "runtime_launcher_required"


def test_launch_from_another_source_tree_is_refused(tmp_path: Path) -> None:
    command, env = unmanaged_launch("parent", "--help", env=os.environ)
    env.update(
        TL_RUNTIME_ROOT=str(tmp_path),
        TL_REPO_ROOT=str(ROOT),
        TL_RUNTIME_HOME=str(tmp_path / "runtime"),
    )
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 78
    assert json.loads(result.stderr.strip().splitlines()[-1])["code"] == (
        "runtime_environment_invalid"
    )


def test_tracked_files_start_entries_only_through_tl() -> None:
    found = _launches()
    workflows = {
        name
        for name in found
        if name.startswith(".github/workflows/")
        and WORKFLOW_DEV_LAUNCH in (ROOT / name).read_text(encoding="utf-8")
    }
    unexpected = {
        name: lines
        for name, lines in found.items()
        if name not in ALLOWED and name not in workflows
    }
    assert not unexpected, json.dumps(unexpected, ensure_ascii=False, indent=2)
    # Keep the exceptions current: each still names a launch it explains.
    assert set(ALLOWED) <= set(found), sorted(set(ALLOWED) - set(found))


def test_units_and_agent_hooks_start_the_installed_tl() -> None:
    units = [
        name
        for name in _tracked()
        if name.startswith(".agents/") and name.endswith(".service")
    ]
    assert units
    for name in units:
        text = (ROOT / name).read_text(encoding="utf-8")
        starts = [line for line in text.splitlines() if line.startswith("ExecStart=")]
        assert starts, name
        for line in starts:
            if name.endswith("tennis-lab-runtime-update.service"):
                expected = "ExecStart=%h/.local/state/tennis-lab-agents/runtime/bin/tl-runtime "
            else:
                expected = "ExecStart=%h/.local/bin/tl "
            assert line.startswith(expected), (name, line)
        assert "PYTHONPATH" not in text, name
    settings = json.loads((ROOT / ".claude/settings.json").read_text())
    commands = [
        hook["command"]
        for groups in settings["hooks"].values()
        for group in groups
        for hook in group["hooks"]
    ]
    assert commands
    assert all(command.startswith('"$HOME/.local/bin/tl" ') for command in commands)
