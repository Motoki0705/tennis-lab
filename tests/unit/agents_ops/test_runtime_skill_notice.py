"""runtime.skill_notice reports each Skill change once per session, from local files.

A response observes, writes itself out, then acknowledges (``deliver``).
"""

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


def generation(base: Path, seq: int, files: dict[str, str], tree: str | None) -> Any:
    gid = f"{seq:06d}-{seq:012x}"
    root = base / "generations" / gid
    for name, text in files.items():
        path = root / ".agents/skills" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    tree_ids = {".agents/ops": "a" * 40, **({".agents/skills": tree} if tree else {})}
    (root / ".tl-generation.json").write_text(json.dumps({"tree_ids": tree_ids}))
    return RuntimeContext("generation", root, base / "repo", base, gid, f"{seq:040x}")


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "parent-sessions"


def deliver(state: Path, session: str, context: Any) -> dict[str, Any] | None:
    """One response: observe, write the response out, then acknowledge."""
    observation = skill_notice.observe(state, session, context)
    if observation is None:
        return None
    assert skill_notice.acknowledge(observation)
    notice: dict[str, Any] | None = observation.notice
    return notice


def test_a_session_without_state_is_told_once_to_reread_its_skills(
    tmp_path: Path, state: Path
) -> None:
    # A session that read its Skills before notices existed has no state.
    first = generation(
        tmp_path,
        1,
        {"parent-session/SKILL.md": SKILL, "parent-session/references/a.md": "# A\n"},
        "1" * 40,
    )
    observation = skill_notice.observe(state, "claude:a", first)
    assert observation is not None
    notice = observation.notice
    assert notice["generation"] == first.generation
    assert notice["since_generation"] is None
    assert notice["changes"] == []
    # The Skill entry points, in the notified generation's own tree.
    assert notice["reread"] == [
        str(first.code_root / ".agents/skills/parent-session/SKILL.md")
    ]
    assert "Re-read the Skills" in notice["summary"]
    assert not state.exists()  # Observing saves nothing.
    assert skill_notice.acknowledge(observation)
    (saved,) = (state / "skill-notices").glob("*.json")
    data = json.loads(saved.read_text())
    assert data["generation"] == first.generation
    assert ".agents/skills/parent-session/SKILL.md" in data["sections"]
    assert saved.stat().st_mode & 0o077 == 0
    assert deliver(state, "claude:a", first) is None


def test_an_undelivered_notice_is_reported_again(tmp_path: Path, state: Path) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    second = generation(
        tmp_path, 2, {"parent-session/SKILL.md": SKILL + "\n## 追加\n"}, "2" * 40
    )
    deliver(state, "claude:a", first)
    # The response that carried this was interrupted before it was written.
    lost = skill_notice.observe(state, "claude:a", second)
    assert lost is not None and lost.notice is not None
    again = deliver(state, "claude:a", second)
    assert again == lost.notice
    assert deliver(state, "claude:a", second) is None


def test_a_slower_response_does_not_move_the_session_back(
    tmp_path: Path, state: Path
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    second = generation(
        tmp_path, 2, {"parent-session/SKILL.md": SKILL + "\n## 二\n"}, "2" * 40
    )
    third = generation(
        tmp_path, 3, {"parent-session/SKILL.md": SKILL + "\n## 三\n"}, "3" * 40
    )
    deliver(state, "claude:a", first)
    slow = skill_notice.observe(state, "claude:a", second)
    assert deliver(state, "claude:a", third) is not None
    assert slow is not None and not skill_notice.acknowledge(slow)
    (saved,) = (state / "skill-notices").glob("*.json")
    assert json.loads(saved.read_text())["generation"] == third.generation
    assert deliver(state, "claude:a", third) is None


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
            "parent-session/references/dispatch.md": "# 自律親\n\n予約を照合する。\n",
        },
        "2" * 40,
    )
    deliver(state, "claude:a", first)
    deliver(state, "codex:b", first)
    notice = deliver(state, "claude:a", second)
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
            "path": ".agents/skills/parent-session/references/dispatch.md",
            "change": "added",
            "sections": ["自律親"],
        },
    ]
    assert notice["reread"] == [
        str(second.code_root / ".agents/skills/parent-session/SKILL.md"),
        str(second.code_root / ".agents/skills/parent-session/references/dispatch.md"),
    ]
    assert "parent-session/SKILL.md: 親セッション > 待機" in notice["summary"]
    # Delivered once: the same session is not told again.
    assert deliver(state, "claude:a", second) is None
    # Another session acknowledges independently.
    other = deliver(state, "codex:b", second)
    assert other is not None and other["changes"] == notice["changes"]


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
    deliver(state, "claude:a", first)
    notice = deliver(state, "claude:a", second)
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
    assert notice["reread"] == [
        str(second.code_root / ".agents/skills/parent-session/SKILL.md")
    ]


def test_unchanged_generation_and_skills_tree_skip_hashing(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = generation(tmp_path, 1, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    # Another generation whose manifest records the same Skills tree.
    same_tree = generation(tmp_path, 2, {"parent-session/SKILL.md": SKILL}, "1" * 40)
    deliver(state, "claude:a", first)

    def forbidden(root: Path) -> Any:
        raise AssertionError("the fast path must not read the Skill files")

    monkeypatch.setattr(skill_notice, "snapshot", forbidden)
    assert skill_notice.observe(state, "claude:a", first) is None
    assert deliver(state, "claude:a", same_tree) is None
    (saved,) = (state / "skill-notices").glob("*.json")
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
    deliver(state, "claude:a", first)
    (saved,) = (state / "skill-notices").glob("*.json")
    saved.write_text(content)
    with pytest.raises(RuntimeContextError) as error:
        skill_notice.observe(state, "claude:a", second)
    assert error.value.code == "skill_notice_state_invalid"
    assert saved.read_text() == content


def test_headings_inside_code_fences_do_not_split_sections() -> None:
    digests = skill_notice.sections("# A\n\n```bash\n# comment\n```\n## B\nx\n")
    assert list(digests) == ["A", "A > B"]
