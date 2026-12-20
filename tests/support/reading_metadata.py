from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


SCRIPTS = ROOT / ".agents/skills/knowledge-control/scripts"


DOI_URL = "https://api.crossref.org/works/10.5555/fixture"


LANDING_URL = "https://example.org/article/123"


HTML = b"""
<meta name="citation_title" content="Fixture Paper">
<meta name="citation_author" content="Fixture Author">
<meta name="citation_date" content="2024/01/01">
"""


ARXIV = HTML + b'<meta name="citation_arxiv_id" content="2401.00001">'


LANDING = ARXIV + b'<meta name="citation_doi" content="10.5555/fixture">'


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(tmp_path))
    monkeypatch.delenv("OPENALEX_EMAIL", raising=False)
    return importlib.import_module("kg_reading")
