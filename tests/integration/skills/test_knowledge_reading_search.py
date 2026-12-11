"""Search through the JSON entry point against the reading library and Git history."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".agents/skills/knowledge-control/scripts"
QUERIES = json.loads((ROOT / "tests/fixtures/knowledge/reading-search-queries.json").read_text(encoding="utf-8"))
PAPER_A = "paper-2024-ecliptic"
PAPER_B = "paper-2024-focusing"
PAPER_C = "paper-2024-tangent"
NODE = "run-fixture"
USER_NOTE = "note-" + "1" * 32
AI_NOTE = "note-" + "2" * 32
Search = Callable[..., dict[str, Any]]


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Search:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    main = importlib.import_module("kg_search_reading").main

    def invoke(*args: str, status: int = 0) -> dict[str, Any]:
        assert main(list(args)) == status
        captured = capsys.readouterr()
        assert not captured.err
        result: dict[str, Any] = json.loads(captured.out)
        assert result["ok"] is (status == 0)
        return result

    return invoke


@pytest.mark.parametrize("case", QUERIES, ids=[case["paper_id"] for case in QUERIES])
def test_migrated_papers_rank_in_top_five(
    case: dict[str, str], search: Search, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KNOWLEDGE_DIR", str(ROOT / "knowledge"))
    result = search("--limit", "5", "--", case["query"])
    assert case["paper_id"] in [paper["id"] for paper in result["results"]]


@pytest.mark.parametrize(("target", "expected"), [
    ("issue:2520", {"paper-2024-gvhmr", "paper-2026-htd-refine"}),
    ("code:src/tennis_scene/configs/pipeline.yaml", {"paper-2024-gvhmr"}),
    ("code:src/tennis_scene/configs", {"paper-2024-gvhmr"}),
])
def test_related_finds_existing_references(
    target: str, expected: set[str], search: Search, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KNOWLEDGE_DIR", str(ROOT / "knowledge"))
    result = search("--related", target, "--limit", "0")
    assert expected <= {paper["id"] for paper in result["results"]}


def test_search_finds_the_registered_bibliographic_author(search: Search, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KNOWLEDGE_DIR", str(ROOT / "knowledge"))
    result = search("--limit", "1", "--", "Huaijin Pi")["results"][0]
    assert result["id"] == "paper-2024-gvhmr"
    assert result["exact_match"]
    assert "authors" in result["matched_fields"]


def _record(path: Path, meta: dict[str, Any], body: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{yaml.safe_dump(meta)}---\n\n{body}\n", encoding="utf-8")


def _reading(author: str, status: str, date: str | None = None) -> dict[str, str]:
    return {"author": author, "status": status} | ({"date": date} if date is not None else {})


def _paper(root: Path, identity: str, title: str, summary: str, **fields: Any) -> Path:
    doi = f"10.5555/{identity}"
    path = root / f"reading_library/papers/{identity}.md"
    _record(path, {
        "id": identity, "type": "paper", "schema_version": 1, "author": "ai",
        "title": title, "year": 2024, "authors": ["Fixture Author"], "source": f"https://doi.org/{doi}",
        "external_ids": {"doi": doi}, "summaries": [summary], "registrations": [{"source": "user_request"}],
        "reading": [_reading("ai", "unverified")],
    } | fields)
    return path


def _note(root: Path, identity: str, author: str, body: str) -> None:
    _record(root / f"reading_library/notes/{identity}.md", {
        "id": identity, "type": "note", "schema_version": 1, "author": author,
        "recorded_at": "2026-12-10T10:00:00Z", "papers": [PAPER_A], "edited_by_ai": author == "user",
    }, body)


def _link(
    root: Path, serial: int, source: tuple[str, str], target: tuple[str, str | int], evidence: str,
    *, status: str = "confirmed",
) -> None:
    identity = f"relation-{serial:032x}"
    _record(root / f"reading_library/relations/{identity}.md", {
        "id": identity, "type": "relation", "schema_version": 1, "author": "ai", "kind": "used_in", "status": status,
        "from": {"type": source[0], "id": source[1]}, "to": {"type": target[0], "id": target[1]}, "evidence": evidence,
    })


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "knowledge"
    monkeypatch.setenv("KNOWLEDGE_DIR", str(root))
    _paper(root, PAPER_A, "Ecliptic Deconvolution", "Calibration workflow", reading=[
        _reading("ai", "unverified"), _reading("user", "read", "2026-10-02"), _reading("user", "read", "2026-12-27"),
    ], adoptions={"event_vlm": [{"author": "ai", "reason": "Comparison under colored illumination"}]})
    _paper(root, PAPER_B, "Focusing Methods", "Temporal frequency estimate", reading=[
        _reading("ai", "read", "2026-11-15"), _reading("ai", "unverified"),
    ])
    _paper(root, PAPER_C, "Tangent Lens", "Curved lens model")
    _note(root, USER_NOTE, "user", "Bloom transport")
    _note(root, AI_NOTE, "ai", "Retroreflective")
    for directory in ("tracker", "tracker_extra"):
        source = tmp_path / f"src/{directory}/solver.py"
        source.parent.mkdir(parents=True)
        source.touch()
    _record(root / f"nodes/fixture/000001-{NODE}.md", {"id": NODE, "type": "run", "papers": [PAPER_B]})
    _link(root, 1, ("note", USER_NOTE), ("code", "src/tracker/solver.py"), "Specular glints")
    _link(root, 2, ("paper", PAPER_A), ("node", NODE), "Used in calibration run")
    _link(root, 3, ("paper", PAPER_B), ("issue", 42), "Related issue")
    _link(root, 4, ("paper", PAPER_A), ("pr", 42), "Related PR")
    _link(root, 5, ("paper", PAPER_C), ("issue", 42), "Possible issue", status="proposed")
    _link(root, 6, ("paper", PAPER_B), ("code", "src/tracker_extra/solver.py"), "Alternative code")
    _link(root, 7, ("paper", PAPER_B), ("note", USER_NOTE), "Comparison related to the note")
    return root


@pytest.mark.parametrize(("args", "expected"), [
    pytest.param(["--reading-status", "read"], [PAPER_A], id="current-status"),
    pytest.param(["--read-from", "2026-11-15", "--read-to", "2026-11-15"], [PAPER_B], id="same-event-inclusive"),
    pytest.param(["--read-to", "2026-10-31"], [PAPER_A], id="read-upper-only"),
    pytest.param(["--author", "user"], [PAPER_A], id="user-writer"),
    pytest.param(["--author", "ai"], [PAPER_A, PAPER_B], id="ai-writer"),
    pytest.param(["--task", "event_vlm"], [PAPER_A], id="adopted-task"),
    pytest.param(["--related", "code:src/tracker/solver.py"], [PAPER_A], id="exact-file-via-note"),
    pytest.param(["--related", "code:src/tracker"], [PAPER_A], id="path-directory-boundary"),
    pytest.param(["--related", f"node:{NODE}"], [PAPER_A, PAPER_B], id="node-relation-and-backlink"),
    pytest.param(["--related", "issue:42"], [PAPER_B], id="issue-confirmed-only"),
    pytest.param(["--related", "pr:42"], [PAPER_A], id="pr-distinct-from-issue"),
    pytest.param(["--related", f"paper:{PAPER_B}"], [PAPER_A], id="target-note-reverse-link"),
    pytest.param(["--related", "issue:42", "--related", f"node:{NODE}", "--author", "ai"], [PAPER_B], id="filters-conjoin"),
])
def test_structured_filters(
    library: Path, search: Search, args: list[str], expected: list[str],
) -> None:
    result = search(*args)
    assert result["total"] == len(expected)
    assert [paper["id"] for paper in result["results"]] == expected


@pytest.mark.parametrize(("query", "field", "expected"), [
    ("ＥＣＬＩＰＴＩＣ deconvolution", "title", PAPER_A),
    ("frequency estimate", "summary", PAPER_B),
    ("bloom transport", "note", PAPER_A),
    ("specular glints", "relation", PAPER_A),
])
def test_indexes_each_searchable_field(
    library: Path, search: Search, query: str, field: str, expected: str,
) -> None:
    result = search("--limit", "1", "--", query)["results"][0]
    assert result["id"] == expected
    assert field in result["matched_fields"]


def test_author_controls_which_notes_match_text(library: Path, search: Search) -> None:
    assert search("--author", "ai", "--", "retroreflective")["results"][0]["id"] == PAPER_A
    assert search("--author", "user", "--", "retroreflective")["results"] == []


@pytest.mark.parametrize(("args", "diagnostic"), [
    (["--registered-from", "2026-02-30"], "valid YYYY-MM-DD"),
    (["--read-from", "2026-12-01", "--read-to", "2026-11-30"], "start must be on or before"),
    (["--related", "code:../private"], "expected code:PATH"),
])
def test_invalid_filters_fail_as_json(search: Search, args: list[str], diagnostic: str) -> None:
    assert diagnostic in search(*args, status=2)["error"]


def _git(repo: Path, *args: str, date: str = "2026-12-12T12:00:00+09:00") -> None:
    subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, timeout=10,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "GIT_AUTHOR_NAME": "Fixture", "GIT_COMMITTER_NAME": "Fixture",
             "GIT_AUTHOR_EMAIL": "fixture@example.test", "GIT_COMMITTER_EMAIL": "fixture@example.test",
             "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
    )


def test_registered_dates_follow_first_parent_integration_not_edit_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search: Search,
) -> None:
    repo = tmp_path / "repository"
    repo.mkdir()
    root = repo / "knowledge"
    monkeypatch.setenv("KNOWLEDGE_DIR", str(root))
    _git(repo, "init", "--initial-branch=main")
    _paper(root, PAPER_A, "First", "Base paper")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial registration", date="2026-10-28T12:00:00+09:00")
    _git(repo, "checkout", "-b", "import")
    paper_b = _paper(root, PAPER_B, "Second", "Imported paper")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Prepare import", date="2026-11-02T12:00:00+09:00")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "--no-edit", "import", date="2026-12-01T00:05:00+09:00")
    paper_b.write_text(paper_b.read_text(encoding="utf-8") + "New explanation.\n", encoding="utf-8")
    _git(repo, "commit", "-am", "Revise the card")
    _paper(root, PAPER_C, "Third", "Uncommitted card")
    assert search()["total"] == 3
    current = search("--registered-from", "2026-12-01", "--registered-to", "2026-12-01")["results"]
    assert [(paper["id"], paper["registered_date"]) for paper in current] == [(PAPER_B, "2026-12-01")]
    older = search("--registered-to", "2026-11-30")["results"]
    assert [(paper["id"], paper["registered_date"]) for paper in older] == [(PAPER_A, "2026-10-28")]

    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "--depth", "1", repo.as_uri(), str(shallow))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(shallow / "knowledge"))
    assert search()["total"] == 2
    assert "full Git history" in search("--registered-from", "2026-12-01", status=2)["error"]
