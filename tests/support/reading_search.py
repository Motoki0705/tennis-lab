"""Write reading-library cards and call the search CLI in the test process."""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".agents/skills/knowledge-control/scripts"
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


def write_record(path: Path, meta: dict[str, Any], body: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{yaml.safe_dump(meta)}---\n\n{body}\n", encoding="utf-8")


def reading_event(author: str, status: str, date: str | None = None) -> dict[str, str]:
    return {"author": author, "status": status} | ({"date": date} if date is not None else {})


def write_paper(root: Path, identity: str, title: str, summary: str, **fields: Any) -> Path:
    doi = f"10.5555/{identity}"
    path = root / f"reading_library/papers/{identity}.md"
    write_record(path, {
        "id": identity, "type": "paper", "schema_version": 1, "author": "ai",
        "title": title, "year": 2024, "authors": ["Fixture Author"], "source": f"https://doi.org/{doi}",
        "external_ids": {"doi": doi}, "summaries": [summary], "registrations": [{"source": "user_request"}],
        "reading": [reading_event("ai", "unverified")],
    } | fields)
    return path
