"""Test exact and approximate deduplication without filesystem or network."""

from __future__ import annotations

from hashlib import sha256

import pytest

from src.tasks.event_vlm.domain_corpus.dedup import (
    MinHashProfile,
    UnitRef,
    scan_duplicates,
)
from src.tasks.event_vlm.domain_corpus.extract import normalize_text
from src.tasks.event_vlm.domain_corpus.schemas import (
    CleanDocument,
    CleanSection,
    Language,
)


def _doc(
    name: str, text: str, *, language: Language = "en", edition: str = "2026"
) -> CleanDocument:
    section = CleanSection(locator="#page=1", text=text)
    return CleanDocument(
        source_id=name,
        raw_hash=sha256(name.encode()).hexdigest(),
        content_hash=sha256(section.text.encode()).hexdigest(),
        language=language,
        sport="tennis",
        edition=edition,
        effective_year=int(edition),
        extractor="test",
        sections=(section,),
    )


def test_normalization_keeps_polarity_rule_number_and_edition() -> None:
    assert normalize_text(
        "2026\t Rule 19(a)\r\nDo not serve.\n\n\n第１９条\u3000打たない。"
    ) == ("2026 Rule 19(a)\nDo not serve.\n\n第１９条 打たない。")


def test_exact_text_representative_preserves_distinct_editions_and_provenance() -> None:
    first = _doc("a", "Rule 19 does not apply")
    same = _doc("b", "Rule 19   does not apply")
    new_edition = _doc("c", "Rule 19 does not apply", edition="2027")
    report = scan_duplicates([new_edition, same, first])
    assert report.representatives == (UnitRef("a"), UnitRef("c"))
    assert [
        (item.left.source_id, item.right.source_id, item.method)
        for item in report.exact
    ] == [
        ("a", "b", "text_exact"),
        ("a", "c", "text_exact"),
    ]
    assert not report.review


@pytest.mark.parametrize(
    ("language", "text", "variant"),
    [
        (
            "en",
            "The receiver must stay ready before the motion starts under Rule nineteen. "
            "A serve crosses the net toward the opposite service court before the bounce. "
            "The umpire checks the order of play after completing an outdoor point.",
            ("nineteen", "twenty"),
        ),
        (
            "ja",
            "サービス順とポイントの開始条件を先に確かめる。球がネットに接触した場合は飛行経路と着地点を確認する。"
            "第十九条では適正なサービスコートの判定と打ち直しの条件を扱う。画角から外れる場合の判断は保留する。",
            ("十九", "二十"),
        ),
    ],
)
def test_minhash_requires_review_and_supports_per_language_calibration(
    language: Language, text: str, variant: tuple[str, str]
) -> None:
    originals = [
        _doc("a", text, language=language),
        _doc("b", text.replace(*variant), language=language),
    ]
    profile = MinHashProfile(3 if language == "en" else 5, 8, 128, 0.60, 1000)
    report = scan_duplicates(reversed(originals), profiles={language: profile})
    assert report.representatives == (UnitRef("a"), UnitRef("b"))
    (candidate,) = report.review
    assert candidate.method == "minhash" and candidate.similarity is not None
    assert 0.60 < candidate.similarity < 1
    reviewed = scan_duplicates(
        originals, profiles={language: profile}, confirmed={UnitRef("b"): UnitRef("a")}
    )
    assert reviewed.review == report.review
    assert reviewed.representatives == (UnitRef("a"),)


def test_long_shared_section_is_flagged_without_removing_either_document() -> None:
    common = "before contact take account of the order of play and the position of the court boundary "
    docs = [
        _doc("a", common + "letter " * 40),
        _doc("b", common + "numeral " * 40),
    ]
    report = scan_duplicates(
        docs, scope="section", profiles={"en": MinHashProfile(5, 5, 32, 1.0, 16)}
    )
    (match,) = report.review
    assert match.method == "long_overlap" and match.similarity is None
    assert match.left.locator == match.right.locator == "#page=1"
    assert len(report.representatives) == 2
