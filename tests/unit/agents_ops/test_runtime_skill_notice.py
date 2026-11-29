"""runtime.skill_notice reports each Skill change once per session, from local files."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))

skill_notice = importlib.import_module("runtime.skill_notice")
_context = importlib.import_module("runtime.context")
RuntimeContext = _context.RuntimeContext
RuntimeContextError = _context.RuntimeContextError

SKILL = """---
name: parent-session
---
# 親セッション

導入。

## 委任

ワーカーへ渡す。

## 待機

Monitorで待つ。
"""


def generation(
    base: Path, seq: int, files: dict[str, str], tree: str | None
) -> Any:
    gid = f"{seq:06d}-{seq:012x}"
    root = base / "generations" / gid
    for name, text in files.items():
        path = root / ".agents/skills" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    tree_ids = {".agents/ops": "a" * 40, **({".agents/skills": tree} if tree else {})}
    (root / ".tl-generation.json").write_text(json.dumps({"tree_ids": tree_ids}))
    return RuntimeContext(
        "generation", root, base / "repo", base, gid, f"{seq:040x}"
    )


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "parent-sessions"


def test_first_observation_records_a_baseline_without_notice(
    tmp_path: Path, state: Path
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    assert skill_notice.observe(state, "claude:a", first) is None
    (saved,) = (state / "skill-notices").iterdir()
    data = json.loads(saved.read_text())
    assert data["generation"] == first.generation
    assert ".agents/skills/parent-session/SKILL.md" in data["sections"]
    assert saved.stat().st_mode & 0o077 == 0


def test_changed_sections_are_reported_once_per_session(
    tmp_path: Path, state: Path
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    changed = SKILL.replace("Monitorで待つ。", "Monitorで待ち、sleepしない。")
    second = generation(
        tmp_path,
        2,
        {
            "parent-session/SKILL.md": changed,
            "parent-session/references/workers.md": "# 委任先\n\nSol\n",
        },
        "2" * 40,
    )
    assert skill_notice.observe(state, "claude:a", first) is None
    assert skill_notice.observe(state, "codex:b", first) is None
    notice = skill_notice.observe(state, "claude:a", second)
    assert notice is not None
    assert notice["generation"] == second.generation
    assert notice["since_generation"] == first.generation
    assert notice["changes"] == [
        {
            "path": ".agents/skills/parent-session/SKILL.md",
            "change": "modified",
            "sections": ["親セッション > 待機"],
        },
        {
            "path": ".agents/skills/parent-session/references/workers.md",
            "change": "added",
            "sections": ["委任先"],
        },
    ]
    assert notice["reread"] == [
        ".agents/skills/parent-session/SKILL.md",
        ".agents/skills/parent-session/references/workers.md",
    ]
    assert "parent-session/SKILL.md: 親セッション > 待機" in notice["summary"]
    # Delivered once: the same session is not told again.
    assert skill_notice.observe(state, "claude:a", second) is None
    # Another session acknowledges independently.
    assert skill_notice.observe(state, "codex:b", second)["changes"] == notice["changes"]


def test_removed_files_and_sections_are_named_but_not_reread(
    tmp_path: Path, state: Path
) -> None:
    first = generation(
        tmp_path,
        1,
        {"parent-session/SKILL.md": SKILL, "old/SKILL.md": "# 旧\n"},
        "1" * 40,
    )
    second = generation(
        tmp_path,
        2,
        {"parent-session/SKILL.md": SKILL.split("## 待機")[0]},
        "2" * 40,
    )
    skill_notice.observe(state, "claude:a", first)
    notice = skill_notice.observe(state, "claude:a", second)
    assert notice is not None
    assert notice["changes"] == [
        {
            "path": ".agents/skills/old/SKILL.md",
            "change": "removed",
            "sections": [],
        },
        {
            "path": ".agents/skills/parent-session/SKILL.md",
            "change": "modified",
            "sections": ["親セッション > 待機 (removed)"],
        },
    ]
    assert notice["reread"] == [".agents/skills/parent-session/SKILL.md"]


def test_unchanged_generation_and_skills_tree_skip_hashing(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    # Another generation whose manifest records the same Skills tree.
    same_tree = generation(tmp_path, 2, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    skill_notice.observe(state, "claude:a", first)

    def forbidden(root: Path) -> Any:
        raise AssertionError("the fast path must not read the Skill files")

    monkeypatch.setattr(skill_notice, "snapshot", forbidden)
    assert skill_notice.observe(state, "claude:a", first) is None
    assert skill_notice.observe(state, "claude:a", same_tree) is None
    (saved,) = (state / "skill-notices").iterdir()
    assert json.loads(saved.read_text())["generation"] == same_tree.generation


def test_development_launch_has_no_notice(tmp_path: Path, state: Path) -> None:
    dev = RuntimeContext("dev", ROOT, ROOT, tmp_path)
    assert skill_notice.observe(state, "claude:a", dev) is None
    assert not state.exists()


@pytest.mark.parametrize("content", ["{", '{"schema_version": 2}', "[]"])
def test_corrupt_state_is_an_explicit_error(
    tmp_path: Path, state: Path, content: str
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    second = generation(tmp_path, 2, {"parent-session/SKILL.md": SKILL}, "2" * 40)
    skill_notice.observe(state, "claude:a", first)
    (saved,) = (state / "skill-notices").iterdir()
    saved.write_text(content)
    with pytest.raises(RuntimeContextError) as error:
        skill_notice.observe(state, "claude:a", second)
    assert error.value.code == "skill_notice_state_invalid"
    assert saved.read_text() == content


def test_headings_inside_code_fences_do_not_split_sections() -> None:
    digests = skill_notice.sections("# A\n\n```bash\n# comment\n```\n## B\nx\n")
    assert list(digests) == ["A", "A > B"]
