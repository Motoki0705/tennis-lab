"""Ranking weighs each query word once and discounts long fields, so a growing library keeps its order."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.reading_search import Search, write_paper
from tests.support.reading_search import search as search

TARGET = "paper-2024-distillation"
LONG = "paper-2024-alpha"
SHORT = "paper-2024-beta"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "knowledge"
    monkeypatch.setenv("KNOWLEDGE_DIR", str(root))
    return root


def test_overlapping_grams_of_a_common_word_do_not_outweigh_a_rare_word(root: Path, search: Search) -> None:
    # 事前学習 yields ten overlapping n-gram terms. Summing them independently let any
    # paper with this common word outrank the only paper with the rarer 蒸留.
    write_paper(root, TARGET, "Target", "知識の蒸留を使う。")
    write_paper(root, "paper-2024-common-word", "Common", "事前学習を長く続ける。")
    for index in ("a", "b"):
        write_paper(root, f"paper-2024-filler-{index}", f"Filler {index}", "事前学習の比較。")
    results = search("--", "事前学習と蒸留")["results"]
    assert results[0]["id"] == TARGET
    assert results[0]["score"] > results[1]["score"]


def test_the_same_match_counts_less_in_a_longer_field(root: Path, search: Search) -> None:
    # Without length normalization the two papers tie, and the ID order puts the long one first.
    filler = " ".join(f"unrelated{index}" for index in range(400))
    write_paper(root, LONG, "Alpha", f"蒸留の手順。 {filler}")
    write_paper(root, SHORT, "Beta", "蒸留の手順。")
    results = search("--", "蒸留")["results"]
    assert [paper["id"] for paper in results] == [SHORT, LONG]
    assert results[0]["score"] > results[1]["score"]
