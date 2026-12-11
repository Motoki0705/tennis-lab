"""The CLI fills only bibliographic metadata and joins external aliases."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".agents/skills/knowledge-control/scripts"

ARXIV_URL = "https://arxiv.org/abs/2401.00001"
DOI_URL = "https://api.crossref.org/works/10.5555/fixture"
LANDING_URL = "https://example.org/article/123"
OPENALEX_URL = "https://api.openalex.org/works/W123"

HTML = b"""
<meta name="citation_title" content="Fixture Paper">
<meta name="citation_author" content="Fixture Author">
<meta name="citation_date" content="2024/01/01">
"""
ARXIV = HTML + b'<meta name="citation_arxiv_id" content="2401.00001">'
LANDING = ARXIV + b'<meta name="citation_doi" content="10.5555/fixture">'
CROSSREF = json.dumps({
    "message": {
        "DOI": "10.5555/FIXTURE", "type": "journal-article", "title": ["Fixture Paper"],
        "author": [{"given": "Fixture", "family": "Author"}], "published": {"date-parts": [[2024]]},
    },
}).encode()
OPENALEX = json.dumps({
    "id": "https://openalex.org/W123", "type": "article", "display_name": "Fixture Paper",
    "publication_year": 2024, "authorships": [{"author": {"display_name": "Fixture Author"}}],
    "primary_location": {"landing_page_url": LANDING_URL},
}).encode()


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(tmp_path))
    monkeypatch.delenv("OPENALEX_EMAIL", raising=False)
    return importlib.import_module("kg_reading")


@pytest.mark.parametrize(("locator", "url", "response", "expected"), [
    ("arXiv:2401.00001v3", ARXIV_URL, ARXIV, {"arxiv": "2401.00001"}),
    ("10.5555/FIXTURE", DOI_URL, CROSSREF, {"doi": "10.5555/fixture"}),
    (LANDING_URL, LANDING_URL, LANDING, {"arxiv": "2401.00001", "doi": "10.5555/fixture"}),
    ("W123", OPENALEX_URL, OPENALEX, {"openalex": "W123"}),
])
def test_cli_completes_bibliography(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], locator: str,
    url: str, response: bytes, expected: dict[str, str],
) -> None:
    def fetch(request: str, headers: dict[str, str], timeout: float) -> bytes:
        assert request == url
        return response

    assert cli.main(["add-paper", locator, "--summary", "AI research summary"], fetch=fetch) == 0
    result = json.loads(capsys.readouterr().out)
    data = yaml.safe_load((tmp_path / result["path"]).read_text().split("---", 2)[1])
    assert data["title"] == "Fixture Paper"
    assert data["authors"] == ["Fixture Author"]
    assert data["year"] == 2024
    assert data["external_ids"] == expected
    assert "adoptions" not in data


def test_cli_resolves_a_second_locator_and_keeps_the_same_card(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    responses = {ARXIV_URL: ARXIV, LANDING_URL: LANDING}

    assert cli.main(["add-paper", "2401.00001", "--summary", "First summary"],
                    fetch=lambda url, headers, timeout: responses.pop(url)) == 0
    created = json.loads(capsys.readouterr().out)
    assert cli.main(["add-paper", LANDING_URL, "--summary", "Second summary"],
                    fetch=lambda url, headers, timeout: responses.pop(url)) == 0
    updated = json.loads(capsys.readouterr().out)
    assert created["id"] == updated["id"]
    assert updated["action"] == "updated"
    assert cli.main(["add-paper", "https://doi.org/10.48550/arXiv.2401.00001"],
                    fetch=lambda url, headers, timeout: responses.pop(url)) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "unchanged"
    records = list((tmp_path / "reading_library/papers").glob("*.md"))
    assert len(records) == 1
    data = yaml.safe_load(records[0].read_text().split("---", 2)[1])
    assert data["source"] == ARXIV_URL
    assert data["external_ids"] == {"arxiv": "2401.00001", "doi": "10.5555/fixture"}
    assert data["summaries"] == ["First summary", "Second summary"]


def test_cli_rejects_a_landing_page_without_a_paper_id(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    status = cli.main(["add-paper", LANDING_URL, "--summary", "A summary"], fetch=lambda *_: HTML)
    assert status == 2
    assert "no bibliographic ID" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "reading_library").exists()


@pytest.mark.parametrize(("work_type", "status"), [("conference-paper", 0), ("book-chapter", 2)])
def test_cli_checks_an_ambiguous_crossref_chapter(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], work_type: str, status: int,
) -> None:
    work = json.loads(OPENALEX) | {"type": work_type, "doi": "https://doi.org/10.5555/fixture"}
    responses = {
        DOI_URL: b'{"message":{"type":"book-chapter"}}',
        "https://api.openalex.org/works/https://doi.org/10.5555/fixture": json.dumps(work).encode(),
    }
    result = cli.main(["add-paper", "10.5555/fixture", "--summary", "Research contribution"],
                      fetch=lambda url, headers, timeout: responses[url])
    output = json.loads(capsys.readouterr().out)
    assert result == status
    if status == 0:
        assert (tmp_path / output["path"]).is_file()
    else:
        assert "does not describe a paper" in output["error"]
        assert not (tmp_path / "reading_library").exists()
