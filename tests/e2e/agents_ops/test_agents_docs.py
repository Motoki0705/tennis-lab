"""Validate the AI-operations entry points (AGENTS.md -> memory SUMMARY -> layer index -> entry).

The shared memory is meant to be cheap to edit and delete, so these checks keep
the summary, the layer indexes, the entry files and the cross-document links from
silently drifting, and keep the always-read files small.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))
memory_schema = importlib.import_module("shared_memory.schema")
memory_checks = importlib.import_module("shared_memory.validate")

AGENTS_MD = ROOT / "AGENTS.md"
AGENTS_README = ROOT / ".agents/README.md"
WORKER_PROMPT = ROOT / ".agents/ops/parent/worker_prompt.md"
PARENT_README = WORKER_PROMPT.with_name("README.md")
REVIEW_README = ROOT / ".agents/ops/review/README.md"
MEMORY_DIR = ROOT / memory_schema.MEMORY_DIR
MEMORY_SUMMARY = ROOT / memory_schema.SUMMARY_PATH
MEMORY_SKILL = ROOT / ".agents/skills/memory/SKILL.md"
DSH_SKILL = ROOT / ".agents/skills/deepseek-harness/SKILL.md"
PARENT_SKILL = ROOT / ".agents/skills/parent-session/SKILL.md"
BOARD_REFERENCE = PARENT_SKILL.parent / "references/board.md"
DISPLAY_REFERENCE = PARENT_SKILL.parent / "references/display.md"
# Skills merged into parent-session (#2930). Their names must not survive as
# skills, publications or references; historical logs keep what was true then.
MERGED_SKILLS = ("parent-board", "herdr-session-label")
HISTORY_PATHSPECS = (":!.agents/logs", ":!knowledge")
# The agy hook group in herdr_labels/agy_board_hooks.json is named after the
# board feature, not after the skill.
AGY_HOOK_KEY = "tennis-lab-parent-board"
LAYERS = memory_schema.SHARED_LAYERS
DEDICATED_DIR = MEMORY_DIR / memory_schema.DEDICATED_AREA
LAYER_INDEX = memory_schema.INDEX_NAME

DOCS = [
    AGENTS_MD,
    ROOT / "CLAUDE.md",
    AGENTS_README,
    MEMORY_SKILL,
    DSH_SKILL,
    DSH_SKILL.with_name("task-template.md"),
    PARENT_README,
    WORKER_PROMPT,
    ROOT / ".agents/ops/worker_logs/README.md",
    ROOT / ".agents/ops/shared_memory/README.md",
    ROOT / ".agents/ops/decision_logs/README.md",
    ROOT / ".agents/ops/decision_logs/README.ja.md",
    ROOT / ".agents/ops/decision_logs/README.zh-CN.md",
    ROOT / ".agents/ops/lib/README.md",
    REVIEW_README,
    *sorted(REVIEW_README.parent.glob("evaluation/README*.md")),
    ROOT / ".agents/ops/storage_tier/README.md",
    ROOT / ".agents/ops/storage_tier/README.ja.md",
    ROOT / ".agents/ops/storage_tier/README.zh-CN.md",
    ROOT / ".agents/ops/storage_tier/wsl-vhdx.md",
    ROOT / ".agents/ops/storage_tier/wsl-vhdx.ja.md",
    ROOT / ".agents/ops/storage_tier/wsl-vhdx.zh-CN.md",
    ROOT / ".agents/ops/dispatcher/parent_bootstrap.md",
    ROOT / ".agents/ops/dispatcher/README.md",
    ROOT / ".agents/ops/issue_supplement/README.md",
    ROOT / ".agents/ops/issues/README.md",
    ROOT / ".agents/ops/ops-report/README.md",
    ROOT / ".agents/ops/worker_status/README.md",
    *sorted((ROOT / ".agents/skills/parent-session/references").glob("*.md")),
    ROOT / ".agents/ops/board/README.md",
    ROOT / ".agents/ops/native/README.md",
    ROOT / ".agents/ops/ops_control/README.md",
    ROOT / ".agents/ops/herdr_labels/README.md",
    PARENT_SKILL,
    ROOT / ".agents/skills/parent-feedback/SKILL.md",
    *sorted((ROOT / ".agents/skills/research-session/references").glob("*.md")),
    ROOT / ".agents/skills/tennis-colab/SKILL.md",
    ROOT / ".agents/skills/training-queue/SKILL.md",
    ROOT / ".agents/skills/explain-html/SKILL.md",
    ROOT / ".agents/skills/explain-html/references/authoring.md",
    ROOT / ".agents/skills/explain-html/references/claim-review.md",
    DEDICATED_DIR / "SUMMARY.md",
    DEDICATED_DIR / LAYER_INDEX,
    ROOT / ".github/copilot-instructions.md",
    *sorted((ROOT / ".github/agents").glob("*.md")),
]

DEDICATED_KEYS = (
    "title",
    "applies_to",
    "source",
    "created",
    "last_verified",
    "evidence",
)
DEDICATED_APPLIES_TO = {"all", "claude", "codex"}
DEDICATED_SUMMARY_MAX_LINES = 40
DEDICATED_INDEX_MAX_ENTRIES = 30
DEDICATED_ENTRY_MAX_LINES = 40

# A link may point at a sibling issue's file that is not merged yet, but only when
# the same line says so explicitly ("#1057で実装中").
PENDING_MARK = re.compile(r"#\d+で実装中")
LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(```|~~~)")
SECRET_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),  # e-mail address
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub token
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),  # API key
)


def _dedicated_entries() -> list[Path]:
    return sorted(
        path
        for path in DEDICATED_DIR.glob("*.md")
        if path.name not in {LAYER_INDEX, "SUMMARY.md"}
    )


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


def _as_date(value: object, field: str, name: str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    raise AssertionError(
        f"{name}: {field} must be an ISO date (YYYY-MM-DD), got {value!r}"
    )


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


def test_worker_prepush_guidance_uses_the_local_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepush = importlib.import_module("scripts.ci_metrics.prepush")
    with pytest.raises(SystemExit) as exit_info:
        prepush.main(["--help"])
    assert exit_info.value.code == 0
    assert "--no-resource-wait" in capsys.readouterr().out
    guidance = WORKER_PROMPT.read_text(encoding="utf-8")
    for entry in (
        ".venv/bin/python -m scripts.ci_metrics.prepush",
        "git fetch origin main",
        "--no-resource-wait",
        'kind: "local"',
    ):
        assert entry in guidance


def test_worker_wait_is_reachable_from_the_operational_entry_points() -> None:
    assert {"開発ルール", "学習の実行"} <= _anchors(AGENTS_MD)
    for doc in (AGENTS_MD, AGENTS_README, PARENT_README):
        assert any(
            (doc.parent / target.partition("#")[0]).resolve() == WORKER_PROMPT
            and target.endswith("#長時間の作業と結果の受け渡し")
            for _, target, _ in _links(doc)
        )
    gotcha = "queue-worker-reaped-with-agent-exec-child.md"
    assert not (MEMORY_DIR / "gotcha" / gotcha).exists()
    assert gotcha not in (MEMORY_DIR / "gotcha/index.md").read_text(encoding="utf-8")
    legacy = "workers-do-not-wait-on-queue-jobs.md"
    assert not (MEMORY_DIR / "decision" / legacy).exists()
    assert legacy not in {
        target for _, target, _ in _links(MEMORY_DIR / "decision/index.md")
    }
    assert "親が完了イベントで再開" not in MEMORY_SUMMARY.read_text(encoding="utf-8")
    assert ROOT / ".agents/skills/tennis-colab/SKILL.md" in _resolved_links(AGENTS_MD)


def test_worker_report_example_matches_the_parser() -> None:
    parser = importlib.import_module("parent.worker_result")
    example = next(
        line
        for line in WORKER_PROMPT.read_text(encoding="utf-8").splitlines()
        if line.startswith("PARENT_RESULT ")
    )
    assert parser.parse_report(example)["schema_version"] == 2


def test_knowledge_pr_execution_evidence_guidance_matches_parser() -> None:
    issue_format = importlib.import_module("issues.format")
    evidence = importlib.import_module("lib.ops_review.knowledge_evidence")
    guidance = issue_format.raw_section(
        REVIEW_README.read_text(encoding="utf-8"), "記録専用PRの実行証拠"
    )
    example = re.search(r"^````markdown\n(.*?)^````$", guidance, re.M | re.S)
    assert example is not None
    proof = evidence._execution_body(
        example[1], "0123456789abcdef0123456789abcdef01234567"
    )
    assert proof["status"] == "passed"


def test_common_worker_workflow_is_reachable_from_parent_readme() -> None:
    assert "agyの手動親" in _anchors(PARENT_README)
    assert {PARENT_SKILL, WORKER_PROMPT} <= _resolved_links(PARENT_README)


def test_parent_cli_help_examples_match_the_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    cli = importlib.import_module("parent.cli_impl")
    guidance = importlib.import_module("parent.cli_help")
    service = importlib.import_module("herdr_labels.service")
    root = cli.parser()
    for name, example in guidance.EXAMPLES.items():
        tokens = shlex.split(example.splitlines()[0])
        args = root.parse_args(["--parent", "1216", *tokens])
        assert args.command == name
        if name in {"register", "handoff"}:
            assert service.validate_summary(args.summary) == args.summary
        if name == "review-request":
            assert args.review_model is None and args.model_reason_file is None
        if name == "merge-knowledge":
            evidence = importlib.import_module("lib.ops_review.knowledge_evidence")
            assert set(
                evidence.read_evidence(example.splitlines()[1], args.prs)
            ) == set(args.prs)


def test_parent_cli_completion_examples_direct_parents_to_the_generated_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    examples = importlib.import_module("parent.cli_help").EXAMPLES
    notifications = importlib.import_module("parent.notifications")
    notice = json.loads(examples["notify"].splitlines()[-1])
    assert notifications.validate(notice)["kind"] == "completion"
    assert "acceptance-template" in examples["release"]
    assert "acceptance-template" in examples["workflow-report"]


def test_parent_cli_help_routes_the_standard_workflow_to_one_skill_page(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    topics = importlib.import_module("parent.cli_help").TOPICS
    cli = importlib.import_module("parent.cli_impl")
    parser = cli.parser()
    routes = {}
    for _, _, commands in topics:
        for command in commands.split():
            if command in {"board", "display"}:
                continue  # These commands forward help to their own CLI.
            with pytest.raises(SystemExit) as exit_info:
                parser.parse_args([command, "--help"])
            assert exit_info.value.code == 0
            help_text = capsys.readouterr().out
            match = re.search(r"(?m)^判断の要点\s+(\S+)$", help_text)
            assert match is not None, command
            target, _, anchor = match[1].partition("#")
            path = ROOT / target
            assert path.is_file(), command
            if anchor:
                assert anchor in _anchors(path), command
            routes[command] = path
    standard = {
        "inbox",
        "register",
        "agreement-template",
        "agree",
        "create-child-template",
        "create-child",
        "delegate",
        "receive-worker",
        "review-request",
        "acceptance-template",
        "release",
    }
    assert {routes[name] for name in standard} == {PARENT_SKILL}


def test_retired_parent_references_and_flags_are_absent_from_current_guidance() -> None:
    names = "finish", "ownership", "recovery", "review", "workers"
    for name in names:
        assert not (PARENT_SKILL.parent / "references" / f"{name}.md").exists()
    pattern = r"parent-session/references/(" + "|".join(names) + r")\.md"
    result = subprocess.run(
        [
            "git",
            "grep",
            "-nIE",
            "-e",
            pattern,
            "-e",
            r"(^|[^[:alnum:]_-])--rereview([^[:alnum:]_-]|$)",
            "--",
            "AGENTS.md",
            ".agents",
            ".github",
            *HISTORY_PATHSPECS,
            ":!.agents/ops/review/evaluation/cases",
            ":!.agents/memory/ops-report",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout or result.stderr


def test_entry_chain_from_agents_md_to_memory_summary() -> None:
    agents_targets = {target for _, target, _ in _links(AGENTS_MD)}
    assert ".agents/README.md" in agents_targets
    assert ".agents/memory/SUMMARY.md" in agents_targets
    assert ".agents/skills/memory/SKILL.md" in agents_targets
    readme_targets = {target for _, target, _ in _links(AGENTS_README)}
    assert "memory/SUMMARY.md" in readme_targets
    summary_targets = {target for _, target, _ in _links(MEMORY_SUMMARY)}
    missing = [
        layer for layer in LAYERS if f"{layer}/{LAYER_INDEX}" not in summary_targets
    ]
    assert not missing, f"SUMMARY.md does not link the layer indexes {missing}"
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()[
        0
    ] == "@AGENTS.md"


def test_decision_record_entry_is_reachable_from_operational_docs() -> None:
    specification = ROOT / ".agents/ops/decision_logs/README.ja.md"
    for name in (
        ".agents/ops/parent/README.md",
        ".agents/ops/worker_logs/README.md",
        ".agents/ops/lib/README.md",
    ):
        doc = ROOT / name
        assert any(
            (doc.parent / target.partition("#")[0]).resolve() == specification
            for _, target, _ in _links(doc)
        )


def test_deepseek_harness_skill_is_discoverable_from_both_agents() -> None:
    meta = _frontmatter(DSH_SKILL)
    name = meta.get("name")
    assert isinstance(name, str) and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert name == DSH_SKILL.parent.name and len(name) <= 64
    description = meta.get("description")
    assert isinstance(description, str) and description.strip()
    assert len(description) <= 1024
    claude_skills = ROOT / ".claude/skills"
    assert claude_skills.is_symlink()
    assert claude_skills.resolve() == DSH_SKILL.parent.parent.resolve()
    assert (claude_skills / name / "SKILL.md").samefile(DSH_SKILL)


def _resolved_links(doc: Path) -> set[Path]:
    return {
        (doc.parent / target.partition("#")[0]).resolve()
        for _, target, _ in _links(doc)
        if not re.match(r"^[a-z]+:", target)
    }


def test_board_and_display_are_reachable_from_the_parent_entry_points() -> None:
    assert BOARD_REFERENCE in _resolved_links(AGENTS_MD)
    for doc in (AGENTS_README, PARENT_SKILL):
        assert {BOARD_REFERENCE, DISPLAY_REFERENCE} <= _resolved_links(doc)
    assert BOARD_REFERENCE in _resolved_links(ROOT / ".agents/ops/board/README.md")
    assert DISPLAY_REFERENCE in _resolved_links(
        ROOT / ".agents/ops/herdr_labels/README.md"
    )
    description = _frontmatter(PARENT_SKILL)["description"]
    assert isinstance(description, str)
    assert "掲示板" in description and "Herdr" in description
    assert len(description) <= 1024


def test_merged_skills_are_neither_published_nor_referenced() -> None:
    claude_skills = ROOT / ".claude/skills"
    assert claude_skills.is_symlink()
    assert claude_skills.resolve() == PARENT_SKILL.parent.parent.resolve()
    for name in MERGED_SKILLS:
        assert not (PARENT_SKILL.parent.parent / name).exists()
        assert not (claude_skills / name).exists()
    listed = subprocess.run(
        [
            "git",
            "grep",
            "-n",
            "-I",
            *(f"-e{name}" for name in MERGED_SKILLS),
            "--",
            ".",
            *HISTORY_PATHSPECS,
            f":!{Path(__file__).resolve().relative_to(ROOT)}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert listed.returncode in {0, 1}, listed.stderr
    remaining = [
        line
        for line in listed.stdout.splitlines()
        if any(name in line.replace(AGY_HOOK_KEY, "") for name in MERGED_SKILLS)
    ]
    assert not remaining, "\n".join(remaining)


@pytest.mark.parametrize(
    "doc",
    [
        AGENTS_MD,
        ROOT / "CLAUDE.md",
        AGENTS_README,
        *sorted((ROOT / ".agents/skills").glob("*/**/*.md")),
        ROOT / ".agents/ops/parent/README.md",
        WORKER_PROMPT,
        ROOT / ".agents/ops/board/README.md",
        ROOT / ".agents/ops/herdr_labels/README.md",
    ],
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_guidance_uses_the_parent_entry_for_board_and_display(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    assert not re.findall(r"-m (?:board|herdr_labels)(?=[\s`]|$)", text)
    assert not re.findall(
        r"(?<![\w./-])(?<!parent )board (?:whoami|agents|post|reply|inbox|read|thread|ack|react|status|receipts|dispatch|rename)\b",
        text,
    )
    assert not re.findall(r"(?<![\w./-])herdr_labels (?:sync|clear|bind)\b", text)


def test_parent_session_skill_is_discoverable_from_agents() -> None:
    assert str(PARENT_SKILL.relative_to(ROOT)) in {
        target for _, target, _ in _links(AGENTS_MD)
    }
    assert PARENT_SKILL.is_file()


def test_shared_memory_matches_the_generated_contract() -> None:
    problems = memory_checks.validate(ROOT)
    assert not problems, "\n".join(
        f"{problem.path}: [{problem.code}] {problem.message}" for problem in problems
    )


def test_dino_polling_observation_describes_the_measured_stop() -> None:
    path = MEMORY_DIR / "environment/wsl2-nvidia-smi-polling-stalls-gpu.md"
    meta = _frontmatter(path)
    title, summary = meta["title"], meta["summary"]
    assert isinstance(title, str) and isinstance(summary, str)
    assert all(
        term in summary for term in ("タイムアウト", "監視", "0.17秒前", "heartbeat")
    )
    assert all(term not in title + summary for term in ("画面", "フリーズ", "固ま"))
    body = path.read_text(encoding="utf-8").split("---\n", 2)[2]
    assert "235/235" in body and "53フレーム目" in body
    assert "0.17秒前" in body and "過去のGPU停止の原因は未特定" in body
    assert f"- {summary}\n" in MEMORY_SUMMARY.read_text(encoding="utf-8")


def test_shared_memory_is_fresh() -> None:
    report = memory_checks.audit(ROOT)
    assert not report.stale, "\n".join(
        f"{entry.path}: {entry.age_days} days since {entry.last_verified}"
        for entry in report.stale
    )


def test_dedicated_memory_dir_holds_only_markdown_files() -> None:
    stray = [
        path.name
        for path in DEDICATED_DIR.iterdir()
        if path.suffix != ".md" or not path.is_file()
    ]
    assert not stray, f"{DEDICATED_DIR.name}/ must hold only Markdown files: {stray}"


def test_dedicated_memory_index_matches_entry_files() -> None:
    index = DEDICATED_DIR / LAYER_INDEX
    indexed = [
        (text, target, line)
        for text, target, line in _links(index)
        if line.startswith("- ")
    ]
    indexed_files = [target for _, target, _ in indexed]
    assert len(indexed_files) == len(set(indexed_files)), (
        "ops-report/index.md lists an entry twice"
    )
    assert set(indexed_files) == {path.name for path in _dedicated_entries()}, (
        "ops-report/index.md and entry files differ"
    )
    assert len(indexed) <= DEDICATED_INDEX_MAX_ENTRIES, (
        f"ops-report/ has {len(indexed)} entries; compress it"
    )
    for text, target, line in indexed:
        meta = _frontmatter(DEDICATED_DIR / target)
        assert text == meta["title"], (
            f"ops-report/index.md link text for {target} must equal its title"
        )
        scope = meta["applies_to"]
        assert line.endswith(f" ({scope})") == (scope != "all"), (
            f"ops-report/index.md line for {target} must end with ' ({scope})' only when not 'all'"
        )


def test_memory_is_not_empty() -> None:
    assert any(
        path.name != LAYER_INDEX
        for layer in LAYERS
        for path in (MEMORY_DIR / layer).glob("*.md")
    ), "shared memory has no entries"


def test_dedicated_memory_summary_stays_small() -> None:
    summary = DEDICATED_DIR / "SUMMARY.md"
    lines = len(summary.read_text(encoding="utf-8").splitlines())
    assert lines <= DEDICATED_SUMMARY_MAX_LINES, (
        f"{summary}: {lines} lines; compress it"
    )


def test_dedicated_memory_is_not_in_the_always_loaded_summary() -> None:
    assert "ops-report" not in MEMORY_SUMMARY.read_text(encoding="utf-8")
    summary = DEDICATED_DIR / "SUMMARY.md"
    assert LAYER_INDEX in {target for _, target, _ in _links(summary)}


def test_dedicated_memory_entry_frontmatter() -> None:
    for entry in _dedicated_entries():
        meta = _frontmatter(entry)
        missing = [key for key in DEDICATED_KEYS if not meta.get(key)]
        assert not missing, f"{entry.name}: missing frontmatter keys {missing}"
        assert "type" not in meta, (
            f"{entry.name}: the layer directory is the type; drop the 'type' key"
        )
        lines = len(entry.read_text(encoding="utf-8").splitlines())
        assert lines <= DEDICATED_ENTRY_MAX_LINES, (
            f"{entry.name}: {lines} lines; split or compress it"
        )
        assert meta["applies_to"] in DEDICATED_APPLIES_TO, (
            f"{entry.name}: unknown applies_to {meta['applies_to']!r}"
        )
        created = _as_date(meta["created"], "created", entry.name)
        verified = _as_date(meta["last_verified"], "last_verified", entry.name)
        assert created <= verified <= dt.date.today(), (
            f"{entry.name}: need created <= last_verified <= today"
        )
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*\.md", entry.name), (
            f"{entry.name}: use kebab-case"
        )


def test_dedicated_memory_has_no_personal_data() -> None:
    entries = [
        DEDICATED_DIR / "SUMMARY.md",
        DEDICATED_DIR / LAYER_INDEX,
        *_dedicated_entries(),
    ]
    for entry in entries:
        text = entry.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            assert not pattern.search(text), (
                f"{entry.name}: looks like personal data or a secret ({pattern.pattern})"
            )
        assert "/home/" not in text, (
            f"{entry.name}: do not write machine-specific home paths"
        )
