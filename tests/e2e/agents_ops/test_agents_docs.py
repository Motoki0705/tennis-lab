"""Validate the AI-operations entry points (AGENTS.md -> .agents/README.md -> skills and ops).

These checks keep the cross-document links, the published skills and the CLI
examples in the guidance from silently drifting.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))

AGENTS_MD = ROOT / "AGENTS.md"
AGENTS_README = ROOT / ".agents/README.md"
SKILLS_DIR = ROOT / ".agents/skills"
DOCS = [
    AGENTS_MD,
    AGENTS_README,
    ROOT / "CLAUDE.md",
    *(ROOT / ".agents/ops").glob("*/README*.md"),
    *(ROOT / ".agents/ops/storage_tier").glob("wsl-vhdx*.md"),
    ROOT / ".agents/ops/lead/worker_preamble.md",
    *(SKILLS_DIR / "lead-session").rglob("*.md"),
    *(SKILLS_DIR / "research-session").rglob("*.md"),
    SKILLS_DIR / "training-queue/SKILL.md",
    SKILLS_DIR / "tennis-colab/SKILL.md",
    ROOT / ".github/copilot-instructions.md",
    *(ROOT / ".github/agents").glob("*.md"),
]

# A link may point at a sibling issue's file that is not merged yet, but only when
# the same line says so explicitly ("#1057で実装中").
PENDING_MARK = re.compile(r"#\d+で実装中")
LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def _lines_outside_fences(text: str) -> list[str]:
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return lines


def _slug(heading: str) -> str:
    """GitHub-style heading anchor: lowercase, drop punctuation, spaces -> '-'."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    return {
        _slug(line.lstrip("#"))
        for line in _lines_outside_fences(path.read_text(encoding="utf-8"))
        if line.startswith("#")
    }


def _links(path: Path) -> list[tuple[str, str, str]]:
    """Return (text, target, line) for every Markdown link outside code fences."""
    found: list[tuple[str, str, str]] = []
    for line in _lines_outside_fences(path.read_text(encoding="utf-8")):
        for match in LINK.finditer(line):
            found.append((match.group(1), match.group(2), line))
    return found


def _frontmatter(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, f"{path.name}: missing YAML frontmatter"
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict), f"{path.name}: frontmatter must be a mapping"
    return data


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc: Path) -> None:
    broken: list[str] = []
    for _text, target, line in _links(doc):
        if re.match(r"^[a-z]+:", target):
            continue  # external URL
        file_part, _, anchor = target.partition("#")
        resolved = (doc.parent / file_part).resolve() if file_part else doc
        if not resolved.exists():
            if not PENDING_MARK.search(line):
                broken.append(f"{target} (missing file)")
            continue
        if anchor and resolved.suffix == ".md" and anchor not in _anchors(resolved):
            broken.append(f"{target} (missing anchor)")
    assert not broken, f"{doc.relative_to(ROOT)}: broken links: {broken}"


def test_entry_chain_from_agents_md_to_the_operations_readme() -> None:
    agents_targets = {target for _, target, _ in _links(AGENTS_MD)}
    assert ".agents/README.md" in agents_targets
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()[
        0
    ] == "@AGENTS.md"


@pytest.mark.parametrize(
    "skill", sorted(SKILLS_DIR.glob("*/SKILL.md")), ids=lambda p: p.parent.name
)
def test_skill_is_discoverable_from_both_agents(skill: Path) -> None:
    meta = _frontmatter(skill)
    name = meta.get("name")
    assert isinstance(name, str) and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert name == skill.parent.name and len(name) <= 64
    description = meta.get("description")
    assert isinstance(description, str) and description.strip()
    assert len(description) <= 1024
    claude_skills = ROOT / ".claude/skills"
    assert claude_skills.is_symlink()
    assert claude_skills.resolve() == SKILLS_DIR.resolve()
    assert (claude_skills / name / "SKILL.md").samefile(skill)


def _resolved_links(doc: Path) -> set[Path]:
    return {
        (doc.parent / target.partition("#")[0]).resolve()
        for _, target, _ in _links(doc)
        if not re.match(r"^[a-z]+:", target)
    }


def test_lead_session_skill_and_its_cli_are_discoverable_from_agents() -> None:
    """A session told to work on an issue finds the lead skill, then its CLI."""
    skill = ROOT / ".agents/skills/lead-session/SKILL.md"
    assert skill in _resolved_links(AGENTS_MD)
    assert skill in _resolved_links(AGENTS_README)
    assert skill in _resolved_links(SKILLS_DIR / "research-session/SKILL.md")
    assert set((skill.parent / "references").glob("*.md")) <= _resolved_links(skill)
    assert ROOT / ".agents/ops/lead/README.md" in _resolved_links(skill)


def test_retired_entries_are_unavailable() -> None:
    ops = ROOT / ".agents/ops"
    entries = json.loads((ops / "runtime/entries.json").read_text())["entries"]
    assert "lead" in entries
    assert not {"board", "herdr-labels"} & entries.keys()
    for retired in (
        "parent",
        "dispatcher",
        "worker-status",
        "merge-gate",
        "project-progress",
    ):
        assert not any(k == retired or k.startswith(retired + "-") for k in entries)
    for path in (
        "parent",
        "dispatcher",
        "worker_status",
        "review",
        "lib/ops_review",
        "../skills/parent-session",
    ):
        assert not (ops / path).is_symlink() and not (ops / path).exists()
    for doc in DOCS:
        assert not re.search(
            r"tl (?:parent|dispatcher|merge-gate|worker-status)\b|skills/parent-session/",
            doc.read_text(),
        )
