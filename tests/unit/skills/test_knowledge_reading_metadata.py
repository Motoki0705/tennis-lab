"""The CLI fills only bibliographic metadata and joins external aliases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.reading_metadata import (
    DOI_URL,
    HTML,
    LANDING,
    LANDING_URL,
)
from tests.support.reading_metadata import cli as cli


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
