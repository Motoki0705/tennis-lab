from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

from src.tasks.event_vlm.domain_corpus.dedup import UnitRef
from src.tasks.event_vlm.domain_corpus.schemas import SourceAssignment, SourceRecord
from src.tasks.event_vlm.domain_corpus.wide_extract import WideSection
from src.tasks.event_vlm.domain_corpus.wide_inputs import WideSource
from src.tasks.event_vlm.domain_corpus.wide_pilot import deduplicate_candidates
from src.tasks.event_vlm.domain_corpus.wide_screen import Selection
from src.tasks.event_vlm.domain_corpus.wide_supply import licensed_source


def test_wide_exact_duplicates_preserve_sport_edition_and_effective_year() -> None:
    now = datetime(2026, 12, 3, tzinfo=UTC)
    url = "https://publisher.example/rules"
    text = "The server places both feet behind the baseline."
    raw = text.encode()
    base = licensed_source(
        "rules",
        url,
        "https://publisher.example/terms",
        "Public license",
        "CC BY 4.0",
        checked_at=now,
    ).model_dump() | {
        "status": "acquired",
        "raw": {
            "content_hash": sha256(raw).hexdigest(),
            "media_type": "text/html",
            "size_bytes": len(raw),
            "acquired_at": now,
        },
        "robots": {
            "target_url": url,
            "url": "https://publisher.example/robots.txt",
            "checked_at": now,
            "user_agent": "Collector test",
            "status_code": 200,
            "content_hash": "a" * 64,
            "verdict": "allow",
            "reason": "allowed",
            "min_interval_seconds": 1,
        },
    }
    decisions = {}
    assignments = {}
    sources = []
    for key, edition, year, sport in (
        ("a-copy", "v1", 2025, "tennis"),
        ("b-new-edition", "v2", 2025, "tennis"),
        ("c-new-edition-copy", "v2", 2025, "tennis"),
        ("d-new-year", "v1", 2026, "tennis"),
        ("e-soft", "v1", 2025, "soft_tennis"),
        ("z-existing", "v1", 2025, "tennis"),
    ):
        record = SourceRecord.model_validate(
            base
            | {"id": key, "edition": edition, "effective_year": year, "sport": sport}
        )
        section = WideSection("rule-1", "Service", text)
        sources.append(
            WideSource(
                record,
                "existing" if key == "z-existing" else "wikipedia",
                key,
                (),
                record.sport,
                (section,),
                {},
                raw,
            )
        )
        assignments[key] = SourceAssignment(group_id=key, split="train")
        decisions[UnitRef(key, section.locator)] = Selection(
            "en", record.sport, "rules", "candidate", "context_relevant"
        )

    overlaps = deduplicate_candidates(sources, assignments, decisions)
    assert {
        ref.source_id
        for ref, choice in decisions.items()
        if choice.disposition == "candidate"
    } == {"b-new-edition", "d-new-year", "e-soft", "z-existing"}
    assert {
        ref.source_id: choice.reason
        for ref, choice in decisions.items()
        if choice.disposition == "excluded"
    } == {"a-copy": "exact_duplicate", "c-new-edition-copy": "exact_duplicate"}
    assert any(
        item["method"] == "text_exact"
        and item["overlap"]["source_id"] == "b-new-edition"
        for item in overlaps
    )
