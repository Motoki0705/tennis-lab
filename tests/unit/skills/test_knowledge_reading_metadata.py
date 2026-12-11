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
OPENREVIEW_URL = "https://openreview.net/forum?id=Paper_123"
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
    (OPENREVIEW_URL, OPENREVIEW_URL, ARXIV, {"arxiv": "2401.00001"}),
    ("W123", OPENALEX_URL, OPENALEX, {"openalex": "W123"}),
])
def test_cli_completes_bibliography(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], locator: str,
    url: str, response: bytes, expected: dict[str, str],
) -> None:
    responses = {url: response}
    if locator == LANDING_URL:
        responses[DOI_URL] = CROSSREF
    elif locator == OPENREVIEW_URL:
        responses[ARXIV_URL] = ARXIV

    def fetch(request: str, headers: dict[str, str], timeout: float) -> bytes:
        return responses.pop(request)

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
    responses = {ARXIV_URL: ARXIV, LANDING_URL: LANDING, DOI_URL: CROSSREF}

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


@pytest.mark.parametrize(("title", "expected"), [
    ("An Empirical Evaluation of Multiview Pose Transfer with Uncalibrated Cameras", "multiview-pose-transfer"),
    ("DeepPoseX: Studying Several Ways to Transfer Poses between Uncalibrated Views", "deepposex"),
])
def test_cli_creates_short_ids_for_long_titles(
    cli: Any, capsys: pytest.CaptureFixture[str], title: str, expected: str,
) -> None:
    assert cli.main([
        "add-paper", "10.5555/slug", "--title", title, "--year", "2024", "--authors", "Fixture Author",
        "--summary", "A paper with a long title.",
    ], fetch=lambda *_: pytest.fail("verified bibliography should not require a network lookup")) == 0
    identity = json.loads(capsys.readouterr().out)["id"]
    assert identity == f"paper-2024-{expected}"
    assert len(identity.removeprefix("paper-2024-")) <= 30


def test_cli_resolves_same_year_slug_collisions_within_length_budget(
    cli: Any, capsys: pytest.CaptureFixture[str],
) -> None:
    def register(doi: str, subtitle: str) -> str:
        assert cli.main([
            "add-paper", doi, "--title", "Differentiable Motion Tracking: " + subtitle,
            "--year", "2024", "--authors", "Fixture Author", "--summary", "A paper about tracking.",
        ], fetch=lambda *_: pytest.fail("verified bibliography should not require a network lookup")) == 0
        return str(json.loads(capsys.readouterr().out)["id"])

    assert register("10.5555/first", "A") == "paper-2024-differentiable-motion-tracking"
    second = register("10.5555/second", "B")
    third = register("10.5555/third", "C")
    assert second == "paper-2024-differentiable-motion-tracki-2"
    assert third == "paper-2024-differentiable-motion-tracki-3"
    assert register("10.5555/second", "B") == second


@pytest.mark.parametrize("value", ["motion--transfer", "a" * 31])
def test_cli_rejects_invalid_preferred_slugs(
    cli: Any, capsys: pytest.CaptureFixture[str], value: str,
) -> None:
    assert cli.main(["add-paper", "10.5555/slug", "--preferred-slug", value]) == 2
    assert "expected a slug" in json.loads(capsys.readouterr().out)["error"]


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


@pytest.mark.parametrize("argument", ["locator", "source", "url_alias"])
def test_cli_rejects_credential_bearing_urls_without_fetching_or_echoing(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], argument: str,
) -> None:
    url = LANDING_URL + "?access_token=fixture-session-secret"
    options = {
        "locator": [url],
        "source": ["10.5555/fixture", "--source", url],
        "url_alias": ["10.5555/fixture", "--external-id", f"url={url}"],
    }
    args = ["add-paper", *options[argument], "--title", "Fixture Paper", "--year", "2024",
            "--authors", "Fixture Author", "--summary", "AI research summary"]
    assert cli.main(args, fetch=lambda *_: pytest.fail("credential URL reached the network")) == 2
    captured = capsys.readouterr()
    assert "query parameters" in json.loads(captured.out)["error"]
    assert "fixture-session-secret" not in captured.out + captured.err
    assert not (tmp_path / "reading_library").exists()


def test_cli_resolves_saved_url_alias_before_lookup(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    def no_lookup(*_: object) -> bytes:
        raise AssertionError("a saved URL alias should not need bibliographic lookup")

    args = ["add-paper", "10.5555/fixture", "--source", "https://example.org/article/primary",
            "--external-id", f"url={LANDING_URL}", "--title", "Fixture Paper", "--year", "2024",
            "--authors", "Fixture Author", "--summary", "First summary"]
    assert cli.main(args, fetch=no_lookup) == 0
    created = json.loads(capsys.readouterr().out)
    assert cli.main(["add-paper", LANDING_URL, "--summary", "Second summary"], fetch=no_lookup) == 0
    updated = json.loads(capsys.readouterr().out)
    assert updated["id"] == created["id"] and updated["action"] == "updated"
    data = yaml.safe_load((tmp_path / created["path"]).read_text().split("---", 2)[1])
    assert data["source"] == "https://example.org/article/primary"
    assert data["summaries"] == ["First summary", "Second summary"]


def test_cli_rejects_a_book_with_complete_publisher_citation_tags(
    cli: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    responses = {
        LANDING_URL: LANDING,
        DOI_URL: b'{"message":{"type":"book"}}',
    }
    assert cli.main(["add-paper", LANDING_URL, "--summary", "AI summary"],
                    fetch=lambda url, *_: responses.pop(url)) == 2
    assert not responses
    assert "does not describe a paper" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "reading_library").exists()
