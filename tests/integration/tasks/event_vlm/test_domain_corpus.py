"""Exercise the corpus libraries with fake HTTP and real local artifacts."""

from __future__ import annotations

import importlib
import json
from concurrent.futures import Future
from datetime import UTC, datetime
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread, get_ident

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scripts.analysis.audit_domain_corpus_pilot import (
    SectionEvidence,
    SourceSelection,
    audit_pilot,
)
from src.tasks.event_vlm.domain_corpus import store as corpus_storage
from src.tasks.event_vlm.domain_corpus.collector import Collector, Response
from src.tasks.event_vlm.domain_corpus.curation_records import (
    Draft,
    ItemCheck,
    Lesson,
    Review,
    Sentence,
    SentenceCheck,
)
from src.tasks.event_vlm.domain_corpus.curation_release import apply_review
from src.tasks.event_vlm.domain_corpus.dedup import HoldoutIndex, scan_duplicates
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    TrainingExclusion,
    load_meiji_evaluation,
)
from src.tasks.event_vlm.domain_corpus.extract import extract
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    DatasetOrigin,
    KnowledgeItem,
    SourceAssignment,
    SourceCandidate,
    SourceRecord,
    TrainingRow,
    TrainingRowV1,
)
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.tasks.event_vlm.domain_corpus.training import (
    validate_training_rows,
    write_shard,
    write_training_manifest,
)
from tests.support.agents_ops.storage_tier import OPS
from tests.support.time_limit import time_limit

_ROBOTS_URL = "https://publisher.example/robots.txt"
_ROBOTS_BODY = b"User-agent: *\nAllow: /\n"
_HTML_BODY = (
    b"<html><body><aside><article><p>Recommendation</p></article></aside>"
    b"<main><h1 id='rules'>Rules: 2026 edition</h1><nav>Unrelated navigation</nav>"
    b"<p>Rule <b>19</b>(a) does not apply.</p>"
    b"<div id='boundary'><h2>Boundaries</h2>"
    b"<p>Ball contact before the first bounce.</p></div></main></body></html>"
)


@pytest.mark.parametrize(
    "meiji",
    # The match case reads the evaluation split and AI annotations under data/.
    [pytest.param(False, id="fixture"), pytest.param(True, id="match", marks=pytest.mark.local_data)],
)
def test_training_admission_rejects_short_gt_and_misattributed_holdout(
    meiji: bool,
) -> None:
    short = "Contact is hidden."
    if meiji:
        plan_path = (
            Path(__file__).resolve().parents[4]
            / "knowledge/runs/run-i3146-tennis-domain-corpus-curation/plan.json"
        )
        root = plan_path.parents[3]
        plan = json.loads(plan_path.read_text())
        match_directory = root / "data/tennis_multiview/matches/match_001"
        split_path = match_directory / "evaluation/splits.json"
        annotations = match_directory / "ai_annotation/ball_events"
        teachers = [root / path for path in plan["meiji_teacher_files"]]
        if not all(path.exists() for path in (split_path, annotations)):
            pytest.skip("local match evaluation assets are unavailable")
        evaluation = load_meiji_evaluation(match_directory, [path for path in teachers if path.is_file()])
        shorts = [phrase for phrase in evaluation.texts if 8 <= len(phrase) < 32]
        assert shorts
        assert len(evaluation.text_matches(shorts)) == len(shorts)
        short = min(shorts, key=len)
    else:
        evaluation = EvaluationIndex(
            frozenset(), frozenset(), (short.casefold(),), {}, 1, 0
        )

    held_passage = "The racket face remained open throughout the high backhand volley."
    screen = TrainingExclusion(evaluation, HoldoutIndex([("en", held_passage)]))
    citation = Citation(source_id="train-guide", locator="section:0")
    grounded = Citation(source_id=citation.source_id, locator="section:1")
    item = KnowledgeItem(
        id="volley",
        rule_version=None,
        sport="tennis",
        language="en",
        definition="After the approach, the player intercepts the ball in the air.",
        topic_path=("technique", "volley", "timing"),
        citations=(citation, grounded),
    )
    packet: dict[str, object] = {
        "train_sources": {
            citation.source_id: {
                "sport": item.sport,
                "language": item.language,
                "evidence": {},
                "held_rule_locators": [],
                "sections": {
                    citation.locator: {"text": item.definition},
                    grounded.locator: {"text": f"Observation. {short}"},
                },
            },
        },
    }
    candidates = ((short, citation), (held_passage, citation), (short, grounded))
    lesson = Lesson(
        id="observations",
        kind="faq",
        language=item.language,
        anchor_id=item.id,
        sentences=tuple(
            Sentence(text=value, citations=(source,), knowledge_ids=(item.id,))
            for value, source in candidates
        ),
    )
    review = Review(
        items=(ItemCheck(key="volley.en", status="pass", reason="source checked"),),
        sections=(),
        sentences=tuple(
            SentenceCheck(
                lesson_id=lesson.id,
                number=number,
                status="pass",
                reason="claimed support",
            )
            for number in range(1, len(candidates) + 1)
        ),
    )

    result = apply_review(
        "technique",
        packet,
        Draft(items=(item,), lessons=(lesson,)),
        review,
        evidence={},
        screen=screen,
    )

    assert result.approved_sentences == 1
    assert {
        entry["sentence"]: entry["reason"]
        for entry in result.exclusions
        if entry["layer"] == "synthetic"
    } == {1: "evaluation_text_exact", 2: "holdout_text_exact"}


def _candidate(source_id: str = "rules", /, **updates: object) -> SourceCandidate:
    values = {
        "id": source_id,
        "url": f"https://publisher.example/{source_id}",
        "title": "Competition rules",
        "language": "en",
        "sport": "tennis",
        "publisher": "Example federation",
        "edition": "2026",
        "effective_year": 2026,
        "access": "public",
        "terms_status": "permits",
        "terms_url": "https://publisher.example/terms",
        "terms_checked_at": datetime(2026, 12, 1, tzinfo=UTC),
        "terms_evidence": "Public access and collection confirmed in §2.",
        "license": "CC-BY-4.0",
        "permission_basis": "explicit_license",
        "permission_evidence": "Attribution and license in the publication notice.",
    }
    candidate: SourceCandidate = SourceCandidate.model_validate(values | updates)
    return candidate


class OfflineHTTP:
    def __init__(
        self, robots: Response | None = None, document: Response | None = None
    ) -> None:
        self.robots: Response = robots or Response(
            200, {"content-type": "text/plain"}, _ROBOTS_BODY
        )
        self.document = document or Response(
            200, {"content-type": "text/html"}, _HTML_BODY
        )
        self.calls: list[tuple[str, float]] = []
        self.now = datetime(2026, 12, 2, tzinfo=UTC).timestamp()

    def request(self, url: str, limit: int) -> Response:
        self.calls.append((url, self.now))
        return self.robots if url == _ROBOTS_URL else self.document

    def clock(self) -> float:
        return self.now

    def wait(self, seconds: float) -> None:
        self.now += seconds

    def collector(self, store: CorpusStore) -> Collector:
        return Collector(store, fetch=self.request, clock=self.clock, wait=self.wait)


@pytest.fixture
def store(tmp_path: Path) -> CorpusStore:
    return CorpusStore("v1", root=tmp_path / "corpus", create=True)


def _pin_clean_documents(store: CorpusStore) -> None:
    manifest = {
        "schema_version": "domain_corpus.collection_manifest.v1",
        "version": store.registry_dir.parent.name,
        "clean_sha256": {
            path.stem: sha256(path.read_bytes()).hexdigest()
            for path in (store.training_dir.parent / "clean").glob("*.json")
        },
    }
    (store.registry_dir.parent / "collection-manifest.json").write_text(
        json.dumps(manifest)
    )


def test_pilot_counts_source_families_and_requires_official_scope(
    store: CorpusStore,
) -> None:
    sections = {
        "english": ("en", b"Net contact", "rule-family"),
        "translation": ("ja", b"Japanese translation", "rule-family"),
        "explainer": ("en", b"Rally procedure", "other-family"),
    }
    selection = {}
    for source_id, (language, body, group_id) in sections.items():
        http = OfflineHTTP(
            document=Response(
                200, {"content-type": "text/html"}, b"<main>" + body + b"</main>"
            )
        )
        http.collector(store).collect(_candidate(source_id, language=language))
        extract(store, source_id)
        selection[source_id] = SourceSelection(
            group_id=group_id,
            kind="official_explainer",
            sections={"section:0": ("rules", "boundaries")},
            evidence={
                "net_in": SectionEvidence(
                    locators=("section:0",),
                    official_scope="Ordinary rally, as an independent comparison",
                    rule_qualification="supporting",
                ),
                "service_let": SectionEvidence(
                    locators=("section:0",),
                    official_scope="Example federation, 2026 singles",
                    rule_qualification="target_rules",
                ),
            },
        )
    _pin_clean_documents(store)

    report = audit_pilot(store, selection, lambda value: len(value.split()))

    assert report["selected_independent_sources"] == 2
    assert report["selected_sections"] == 3
    assert report["selected_tokens"] == 6
    assert report["training_files"] == 0
    coverage = report["coverage"]
    assert isinstance(coverage, list) and len(coverage) == 34
    by_cell = {(row["sport"], row["cell"]): row for row in coverage}
    assert by_cell["tennis", "net_in"]["source_groups"] == [
        "other-family",
        "rule-family",
    ]
    assert not by_cell["tennis", "net_in"]["source_floor_met"]
    assert by_cell["tennis", "service_let"]["source_floor_met"]
    assert not by_cell["soft_tennis", "service_let"]["source_floor_met"]
    breakdown = report["domain_language_kind"]
    assert isinstance(breakdown, list)
    rules = [row for row in breakdown if row["domain"] == "rules"]
    assert [
        (row["language"], row["independent_sources"], row["selected_tokens"])
        for row in rules
    ] == [
        ("en", 2, 4),
        ("ja", 1, 2),
    ]


def test_expansion_keeps_competition_and_unconfirmed_rule_evidence_scoped(
    store: CorpusStore,
) -> None:
    local = OfflineHTTP()
    local.collector(store).collect(_candidate("campus"))
    extract(store, "campus")
    general = OfflineHTTP(
        document=Response(
            200, {"content-type": "text/html"}, b"<main>Standard route.</main>"
        )
    )
    general.collector(store).collect(_candidate("federation"))
    extract(store, "federation")
    selections = {
        "campus": SourceSelection(
            group_id="campus",
            kind="official_rules",
            sections={"section:1#rules": ("rules",)},
            evidence={
                "service_let": SectionEvidence(
                    locators=("section:1#rules",),
                    official_scope="2026 campus tournament",
                    rule_qualification="competition_limited",
                ),
            },
        ),
        "federation": SourceSelection(
            group_id="federation",
            kind="official_explainer",
            sections={"section:0": ("rules",)},
            evidence={
                "service_let": SectionEvidence(
                    locators=("section:0",),
                    official_scope="National association guide, date unconfirmed",
                    rule_qualification="edition_unconfirmed",
                ),
            },
        ),
    }
    _pin_clean_documents(store)

    def hard_let() -> dict[str, object]:
        coverage = audit_pilot(store, selections, len)["coverage"]
        assert isinstance(coverage, list)
        return next(
            row
            for row in coverage
            if (row["sport"], row["cell"]) == ("tennis", "service_let")
        )

    result = hard_let()
    assert result["status"] == "edition_unconfirmed"
    assert result["source_groups"] == []
    assert not result["source_floor_met"]
    assert result["competition_limited_sources"] == {"campus": "2026 campus tournament"}
    assert result["edition_unconfirmed_sources"] == {
        "federation": "National association guide, date unconfirmed"
    }

    selections["federation"].evidence["service_let"] = SectionEvidence(
        locators=("section:0",), official_scope="National association 2026 standard"
    )
    result = hard_let()
    assert result["status"] == "insufficient"
    assert result["unclassified_rule_sources"] == {
        "federation": "missing rule_qualification"
    }

    selections["federation"].evidence["service_let"] = SectionEvidence(
        locators=("section:0",),
        official_scope="Regular net-top let, with no post or strap cases",
        rule_qualification="partial",
    )
    result = hard_let()
    assert result["status"] == "insufficient"
    assert result["source_groups"] == []
    assert result["partial_rule_sources"] == {
        "federation": "Regular net-top let, with no post or strap cases"
    }

    selections["federation"].evidence["service_let"] = SectionEvidence(
        locators=("section:0",),
        official_scope="National association 2026 standard",
        rule_qualification="target_rules",
    )
    result = hard_let()
    assert result["status"] == "met"
    assert result["source_groups"] == ["federation"]
    assert result["official_scope_source_ids"] == ["federation"]
    assert result["competition_limited_sources"] == {"campus": "2026 campus tournament"}


def test_audit_keeps_unclassified_rule_evidence_out_of_general_count(
    store: CorpusStore,
) -> None:
    OfflineHTTP().collector(store).collect(_candidate("campus"))
    extract(store, "campus")
    OfflineHTTP(
        document=Response(
            200, {"content-type": "text/html"}, b"<main>Rally rule.</main>"
        )
    ).collector(store).collect(_candidate("federation"))
    extract(store, "federation")
    _pin_clean_documents(store)
    selection = {
        "campus": SourceSelection(
            group_id="campus",
            kind="official_rules",
            sections={"section:1#rules": ("rules",)},
            evidence={"net_in": SectionEvidence(locators=("section:1#rules",))},
        ),
        "federation": SourceSelection(
            group_id="federation",
            kind="official_explainer",
            sections={"section:0": ("rules",)},
            evidence={
                "net_in": SectionEvidence(
                    locators=("section:0",),
                    official_scope="National association, general hard tennis",
                    rule_qualification="target_rules",
                )
            },
        ),
    }

    coverage = audit_pilot(store, selection, len)["coverage"]

    assert isinstance(coverage, list)
    cell = next(
        row for row in coverage if (row["sport"], row["cell"]) == ("tennis", "net_in")
    )
    assert cell["source_groups"] == ["federation"]
    assert cell["status"] == "insufficient"
    assert cell["unclassified_rule_sources"] == {
        "campus": "missing official_scope, rule_qualification"
    }


def test_collection_audit_rejects_same_token_clean_change(store: CorpusStore) -> None:
    OfflineHTTP(
        document=Response(
            200, {"content-type": "text/html"}, b"<main>Place the serve left.</main>"
        )
    ).collector(store).collect(_candidate())
    document = extract(store, "rules")
    _pin_clean_documents(store)
    selection = {
        "rules": SourceSelection(
            group_id="rules",
            kind="coaching_manual",
            sections={"section:0": ("technique",)},
        )
    }

    def word_count(text: str) -> int:
        return len(text.split())

    assert audit_pilot(store, selection, word_count)["selected_tokens"] == 4
    changed = "Place the serve right."
    assert word_count(document.text) == word_count(changed)
    store.save_clean(
        document.model_copy(
            update={
                "sections": (
                    document.sections[0].model_copy(update={"text": changed}),
                ),
                "content_hash": sha256(changed.encode()).hexdigest(),
            }
        )
    )
    assert store.load_clean("rules").text == changed

    with pytest.raises(ValueError, match="clean manifest SHA-256 mismatch for rules"):
        audit_pilot(store, selection, word_count)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("corrupt", "clean manifest SHA-256 mismatch for reference"),
        ("missing", "private clean layer and manifest differ"),
    ],
)
def test_collection_audit_rejects_unselected_clean_damage(
    store: CorpusStore, fault: str, message: str
) -> None:
    OfflineHTTP().collector(store).collect(_candidate("reference"))
    extract(store, "reference")
    _pin_clean_documents(store)
    selection = {
        "reference": SourceSelection(
            group_id="reference", kind="official_rules", note="Unselected comparison."
        )
    }
    report = audit_pilot(store, selection, len)
    assert report["selected_sections"] == 0
    assert report["verified_clean_documents"] == 1
    path = store.training_dir.parent / "clean" / "reference.json"
    if fault == "missing":
        path.unlink()
    else:
        path.write_bytes(b"{")

    with pytest.raises(ValueError, match=message):
        audit_pilot(store, selection, len)


def test_collection_audit_counts_past_the_historical_token_limit(
    store: CorpusStore,
) -> None:
    OfflineHTTP().collector(store).collect(_candidate("rules"))
    extract(store, "rules")
    selections = {
        "rules": SourceSelection(
            group_id="rules",
            kind="official_rules",
            sections={"section:1#rules": ("rules",)},
        ),
    }
    _pin_clean_documents(store)
    report = audit_pilot(store, selections, lambda _: 400_001)
    assert report["selected_tokens"] == 400_001
    assert report["selected_sections"] == 1
    assert report["selected_independent_sources"] == 1


@pytest.mark.parametrize(
    ("fault", "expect"),
    [
        ("held_selection", "blocked source entered"),
        ("wrong_locator", "invalid section selection"),
        ("training", "training layer must be empty"),
        ("orphan_raw", "private raw layer and acquired registry artifacts differ"),
    ],
)
def test_pilot_checks_payload_isolation(
    store: CorpusStore, fault: str, expect: str
) -> None:
    collector = OfflineHTTP().collector(store)
    collector.collect(_candidate("held", terms_status="unknown"))
    collector.collect(_candidate("acquired"))
    document = extract(store, "acquired")
    _pin_clean_documents(store)
    selection = {
        "held": SourceSelection(group_id="held", kind="glossary"),
        "acquired": SourceSelection(
            group_id="acquired",
            kind="official_rules",
            sections={document.sections[0].locator: ("rules",)},
        ),
    }
    if fault == "held_selection":
        selection["held"].sections["section:0"] = ("terminology",)
    elif fault == "wrong_locator":
        selection["acquired"].sections["not-in-source"] = ("rules",)
    elif fault == "training":
        (store.training_dir / "train.jsonl").touch()
    elif fault == "orphan_raw":
        (store.training_dir.parent / "raw" / "orphan.html").touch()

    with pytest.raises(ValueError, match=expect):
        audit_pilot(store, selection, len)


@pytest.mark.parametrize(
    ("overrides", "state", "reason"),
    [
        (
            {"terms_status": "unknown"},
            "held",
            "terms/permission evidence is incomplete",
        ),
        ({"license": None}, "held", "terms/permission evidence is incomplete"),
        ({"access": "restricted"}, "excluded", "prohibit collection"),
        ({"terms_status": "prohibits"}, "excluded", "prohibit collection"),
        (
            {"terms_status": "personal_use_only"},
            "excluded",
            "personal, private, non-commercial use",
        ),
    ],
)
def test_collect_quarantines_unreviewed_rights_without_request(
    store: CorpusStore, overrides: dict[str, object], state: str, reason: str
) -> None:
    http = OfflineHTTP()
    record = http.collector(store).collect(_candidate(**overrides))
    assert http.calls == []
    stored = store.source(record.id)
    assert stored.status == state and reason in (stored.reason or "")
    assert record.robots is None and record.raw is None
    with pytest.raises(ValueError, match="only an acquired source"):
        store.save_source(record, payload=b"blocked")
    with pytest.raises(ValueError, match="requires an acquired"):
        store.read_raw(record.id)
    assert not list(store.registry_dir.parent.parent.glob(".private/v1/raw/*"))


@pytest.mark.parametrize(
    ("status", "mime", "body", "state"),
    [
        (200, "text/plain", b"User-agent: *\nDisallow: /*/private$\n", "excluded"),
        (
            200,
            "text/plain",
            b"User-agent: CorpusCollector\nContent-Signal: search=yes\n"
            b"User-agent: OtherBot\nDisallow: /rules\n",
            "excluded",
        ),
        (
            200,
            "text/plain",
            b"User-agent: CorpusCollector\nDisallow: /rules\n"
            b"User-agent: CorpusCollector/1.0\nAllow: /\n",
            "held",
        ),
        (
            200,
            "text/plain",
            b"User-agent: *\nContent-Signal: search=yes, ai-train=no\n",
            "excluded",
        ),
        (200, "text/html", b"<html>blocked</html>", "held"),
        (200, "text/plain", b"<!doctype html>\n", "held"),
        (200, "text/plain", b"User-agent: *\nRequest-rate: often\n", "held"),
        (403, "text/plain", b"denied", "held"),
        (429, "text/plain", b"slow down", "held"),
        (503, "text/plain", b"unavailable", "held"),
        (302, "text/plain", b"redirecting", "held"),
    ],
)
def test_collect_stops_on_disallow_or_uninterpretable_robots(
    store: CorpusStore, status: int, mime: str, body: bytes, state: str
) -> None:
    http = OfflineHTTP(robots=Response(status, {"content-type": mime}, body))
    record = http.collector(store).collect(
        _candidate(url="https://publisher.example/rules/private")
    )
    assert [url for url, _ in http.calls] == [_ROBOTS_URL]
    stored = store.source(record.id)
    assert stored.status == state and stored.raw is None and stored.reason
    check = stored.robots
    assert check is not None
    assert check.verdict == ("deny" if state == "excluded" else "unknown")
    assert stored.reason == check.reason
    assert check.status_code == status
    assert check.content_hash == sha256(body).hexdigest()
    assert check.checked_at == datetime(2026, 12, 2, tzinfo=UTC)
    assert not list(store.registry_dir.parent.parent.glob(".private/v1/raw/*"))


@pytest.mark.parametrize(
    ("rates", "interval"),
    [
        (b"Crawl-delay: 3\nRequest-rate: 2/10\n", 5),
        (
            b"Crawl-delay: 30\nRequest-rate: 1/60\nCrawl-delay: 1\nRequest-rate: 1/1\n",
            60,
        ),
        (
            b"Crawl-delay: 60\nRequest-rate: 1/30\nCrawl-delay: 1\nRequest-rate: 1/1\n",
            60,
        ),
    ],
)
def test_robots_specific_exception_and_persistent_host_interval(
    store: CorpusStore, rates: bytes, interval: int
) -> None:
    body = b"User-agent: *\nDisallow: /\nAllow: /rules$\nAllow: /other$\n" + rates
    http = OfflineHTTP(
        robots=Response(200, {"content-type": "text/plain; charset=UTF-8"}, body)
    )
    first = http.collector(store).collect(_candidate("rules"))
    second_store = CorpusStore("v2", root=store.registry_dir.parent.parent, create=True)
    second = http.collector(second_store).collect(_candidate("other"))
    assert first.status == second.status == "acquired"
    assert [url for url, _ in http.calls] == [
        _ROBOTS_URL,
        "https://publisher.example/rules",
        _ROBOTS_URL,
        "https://publisher.example/other",
    ]
    origins = [stamp for _, stamp in http.calls]
    assert [stamp - origins[0] for stamp in origins] == [
        0,
        interval,
        2 * interval,
        3 * interval,
    ]
    assert first.robots is not None and first.robots.min_interval_seconds == interval


@pytest.mark.parametrize("retry_after", ["90", "0000000090"])
def test_retry_after_prevents_another_request_to_the_host(
    store: CorpusStore, retry_after: str
) -> None:
    http = OfflineHTTP(
        robots=Response(
            429, {"retry-after": retry_after, "content-type": "text/plain"}, b"slow"
        )
    )
    assert http.collector(store).collect(_candidate()).status == "held"
    held = http.collector(store).collect(_candidate("other"))
    assert held.status == "held" and held.reason and "cooldown" in held.reason
    assert len(http.calls) == 1
    http.wait(89)
    assert http.collector(store).collect(_candidate("other")).status == "held"
    assert len(http.calls) == 1
    http.wait(1)
    http.robots = Response(404, {"content-type": "text/html"}, b"not found")
    assert http.collector(store).collect(_candidate("other")).status == "acquired"
    assert len(http.calls) == 3
    assert http.calls[1][1] - http.calls[0][1] == 90


def test_concurrent_collectors_fetch_the_same_source_once(
    store: CorpusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = OfflineHTTP()
    source = _candidate()
    peer = CorpusStore("v1", root=store.registry_dir.parent.parent)
    first_body_started = Event()
    second_lock_attempted = Event()
    second_ident: int | None = None
    flock = corpus_storage.fcntl.flock

    def observe_lock(fd: int, operation: int) -> None:
        if get_ident() == second_ident:
            second_lock_attempted.set()
        flock(fd, operation)

    def first_request(url: str, limit: int) -> Response:
        response = http.request(url, limit)
        if url == source.url:
            first_body_started.set()
            assert second_lock_attempted.wait(timeout=3)
        return response

    monkeypatch.setattr(corpus_storage.fcntl, "flock", observe_lock)
    first = Collector(store, fetch=first_request, clock=http.clock, wait=http.wait)
    second = http.collector(peer)

    def collect(collector: Collector, result: Future[SourceRecord]) -> None:
        nonlocal second_ident
        if collector is second:
            second_ident = get_ident()
        try:
            result.set_result(collector.collect(source))
        except BaseException as exc:
            result.set_exception(exc)

    first_result: Future[SourceRecord] = Future()
    second_result: Future[SourceRecord] = Future()
    Thread(target=collect, args=(first, first_result), daemon=True).start()
    assert first_body_started.wait(timeout=3)
    Thread(target=collect, args=(second, second_result), daemon=True).start()
    record = first_result.result(timeout=3)
    assert second_result.result(timeout=3) == record == store.source(source.id)
    assert record.status == "acquired"
    assert [url for url, _ in http.calls] == [_ROBOTS_URL, source.url]


def test_default_transport_stops_at_redirect_without_credentials(
    store: CorpusStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, str | None, str | None, str | None]] = []

    class Publisher(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(
                (
                    self.path,
                    self.headers.get("User-Agent"),
                    self.headers.get("Cookie"),
                    self.headers.get("Authorization"),
                )
            )
            if self.path == "/robots.txt":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Set-Cookie", "fixture=example")
                self.end_headers()
                self.wfile.write(_ROBOTS_BODY)
            else:
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with HTTPServer(("127.0.0.1", 0), Publisher) as server, time_limit(5):
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            http = OfflineHTTP()
            source = _candidate(url=f"http://127.0.0.1:{server.server_port}/rules")
            record = Collector(store, clock=http.clock, wait=http.wait).collect(source)
        finally:
            server.shutdown()
            thread.join(timeout=2)
        assert not thread.is_alive()
    assert record.status == "held" and record.raw is None
    assert "HTTP 302" in (record.reason or "")
    assert requests == [
        ("/robots.txt", "CorpusCollector/1.0", None, None),
        ("/rules", "CorpusCollector/1.0", None, None),
    ]


def test_html_round_trip_pins_raw_and_selects_main_over_recommendations(
    store: CorpusStore,
) -> None:
    http = OfflineHTTP()
    source = _candidate()
    record = http.collector(store).collect(source)
    assert record.raw is not None
    assert record.raw.content_hash == sha256(_HTML_BODY).hexdigest()
    assert store.read_raw(source.id) == _HTML_BODY
    http.document = Response(503, {}, b"temporarily unavailable")
    assert http.collector(store).collect(source) == record
    assert len(http.calls) == 2
    with pytest.raises(ValueError, match="pinned"):
        http.collector(store).collect(_candidate(title="Changed title"))
    with pytest.raises(ValueError, match="selector is missing"):
        extract(store, source.id, html_selector="#does-not-exist")

    dry_run = extract(store, source.id, persist=False)
    with pytest.raises(FileNotFoundError):
        store.load_clean(source.id)
    document = extract(store, source.id)
    assert document == dry_run
    assert [section.locator for section in document.sections] == [
        "section:1#rules",
        "section:2#boundary",
    ]
    assert document.text == (
        "Rules: 2026 edition\n\nRule 19(a) does not apply.\n\n"
        "Boundaries\n\nBall contact before the first bounce."
    )
    assert "Recommendation" not in document.text
    assert store.load_clean(source.id) == document

    raw_path = next(store.registry_dir.parent.parent.glob(".private/v1/raw/*.html"))
    assert raw_path.stat().st_mode & 0o077 == 0
    raw_path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="integrity"):
        extract(store, source.id)


def _pdf(*, encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=216, height=216)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    ),
                }
            ),
        }
    )
    text = DecodedStreamObject()
    text.set_data(b"BT /F1 12 Tf 10 150 Td (2026 Rule 19. Do not proceed.) Tj ET")
    page.replace_contents(text)
    writer.add_blank_page(width=216, height=216)
    if encrypted:
        writer.encrypt("fixture-password", algorithm="RC4-128")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pdf_pages_remain_citable_and_encryption_is_held(store: CorpusStore) -> None:
    http = OfflineHTTP(
        document=Response(200, {"content-type": "application/pdf"}, _pdf())
    )
    collector = http.collector(store)
    assert collector.collect(_candidate("manual")).status == "acquired"
    document = extract(store, "manual")
    assert [section.locator for section in document.sections] == ["#page=1"]
    assert document.text == "2026 Rule 19. Do not proceed."
    assert document.empty_pages == (2,)
    http.document = Response(
        200, {"content-type": "application/pdf"}, _pdf(encrypted=True)
    )
    record = collector.collect(_candidate("encrypted"))
    assert (
        record.status == "held"
        and record.raw is None
        and "encrypted" in (record.reason or "")
    )


def _row(
    row_id: str,
    source_id: str,
    text: str = "Match the observation to Rule 19.",
    **extra: object,
) -> TrainingRow:
    fields = dict(
        id=row_id,
        text=text,
        source_ids=(source_id,),
        sport="tennis",
        language="en",
        topic_path=("rules", "serve", "service-fault"),
        label_links=("net_fault",),
        content_hash=sha256(text.encode()).hexdigest(),
        split="train",
        data_type="natural",
        admission_layer="verified_knowledge",
        audit_level="full_gate",
        license="CC-BY-4.0",
        quality_status="approved",
    )
    row: TrainingRow = TrainingRow.model_validate(fields | extra)
    return row


def test_knowledge_and_shard_schemas_with_source_provenance(store: CorpusStore) -> None:
    http = OfflineHTTP()
    http.collector(store).collect(_candidate())
    document = extract(store, "rules")
    assert scan_duplicates([document]).representatives[0].source_id == "rules"
    item = KnowledgeItem(
        id="contact-condition",
        sport="tennis",
        language="en",
        rule_version={"organization": "Example federation", "edition": "2026"},
        definition="The timing of contact is relevant to Rule 19.",
        topic_path=("rules", "service", "contact"),
        label_links=("net_fault",),
        citations=(Citation(source_id="rules", locator=document.sections[0].locator),),
    )
    store.save_knowledge(item)
    store.save_knowledge(item.model_copy(update={"language": "ja"}))
    knowledge_dir = store.training_dir.parent / "knowledge"
    assert {path.name for path in knowledge_dir.iterdir()} == {
        "contact-condition.en.json",
        "contact-condition.ja.json",
    }
    assert (
        store.source(item.citations[0].source_id).url
        == "https://publisher.example/rules"
    )
    row = _row("section-01", "rules")
    assignments = {"rules": SourceAssignment(group_id="group-a", split="train")}
    jsonl = write_shard(store, "train-00.jsonl", [row], assignments)
    parquet = write_shard(store, "train-00.parquet", [row], assignments)
    expected = {
        "id",
        "text",
        "source_ids",
        "sport",
        "language",
        "topic_path",
        "label_links",
        "data_type",
        "admission_layer",
        "audit_level",
        "license",
        "quality_status",
        "content_hash",
        "split",
    }
    json_row = json.loads(jsonl.read_text())
    table = pq.read_table(parquet)
    assert set(json_row) == expected and set(table.column_names) == expected
    assert table.to_pylist() == [json_row]
    assert json_row["text"] == "Match the observation to Rule 19."
    assert json_row["source_ids"] == ["rules"]
    assert json_row["admission_layer"] == "verified_knowledge"
    assert json_row["audit_level"] == "full_gate"
    assert not table.schema.field("source_ids").nullable
    assert str(table.schema.field("source_ids").type.value_type) == "string"
    assert not table.schema.field("admission_layer").nullable
    assert not table.schema.field("audit_level").nullable
    assert jsonl.parent.name == parquet.parent.name == "training"
    with pytest.raises(FileExistsError):
        write_shard(store, "train-00.jsonl", [_row("different", "rules")], assignments)
    assert json.loads(jsonl.read_text()) == json_row


def test_training_manifest_preserves_wide_and_full_gate_admission(
    store: CorpusStore,
) -> None:
    OfflineHTTP().collector(store).collect(_candidate())
    assignments = {"rules": SourceAssignment(group_id="group-a", split="train")}
    wide = _row(
        "wide",
        "rules",
        "A tennis commentary.",
        admission_layer="wide_text",
        audit_level="group_sampled",
    )
    verified = _row("verified", "rules")
    jsonl = write_shard(store, "wide.jsonl", [wide], assignments)
    parquet = write_shard(store, "verified.parquet", [verified], assignments)
    audit_hashes = {"audit-plan": "a" * 64, "audit-result": "b" * 64}
    names = (jsonl.name, parquet.name)
    path = write_training_manifest(store, names, assignments, audit_hashes)
    assert path.parent == store.registry_dir.parent
    assert json.loads(path.read_bytes()) == {
        "schema_version": "domain_corpus.training.v2",
        "version": store.registry_dir.parent.name,
        "audit_artifacts_sha256": audit_hashes,
        "shards": {
            jsonl.name: {
                "split": "train",
                "sha256": sha256(jsonl.read_bytes()).hexdigest(),
                "row_admissions": {
                    "wide": {
                        "admission_layer": "wide_text",
                        "audit_level": "group_sampled",
                    }
                },
            },
            parquet.name: {
                "split": "train",
                "sha256": sha256(parquet.read_bytes()).hexdigest(),
                "row_admissions": {
                    "verified": {
                        "admission_layer": "verified_knowledge",
                        "audit_level": "full_gate",
                    }
                },
            },
        },
    }
    assert (
        write_training_manifest(store, reversed(names), assignments, audit_hashes)
        == path
    )
    with pytest.raises(ValueError, match="existing training manifest differs"):
        write_training_manifest(
            store, names, assignments, audit_hashes | {"audit-result": "c" * 64}
        )
    duplicate = write_shard(store, "duplicate.parquet", [wide], assignments)
    with pytest.raises(ValueError, match="repeated row ID: wide"):
        write_training_manifest(
            store, (*names, duplicate.name), assignments, audit_hashes
        )


def test_legacy_training_shard_requires_explicit_schema(store: CorpusStore) -> None:
    OfflineHTTP().collector(store).collect(_candidate())
    assignments = {"rules": SourceAssignment(group_id="group-a", split="train")}
    fields = _row("legacy", "rules").model_dump(
        exclude={"admission_layer", "audit_level"}
    )
    legacy = TrainingRowV1.model_validate(fields)
    with pytest.raises(ValueError, match="training row schema differs"):
        write_shard(store, "legacy.jsonl", [legacy], assignments)
    shard = write_shard(
        store, "legacy.jsonl", [legacy], assignments, row_schema=TrainingRowV1
    )
    assert shard.read_text() == legacy.model_dump_json() + "\n"
    parquet = write_shard(
        store, "legacy.parquet", [legacy], assignments, row_schema=TrainingRowV1
    )
    assert pq.read_table(parquet).to_pylist() == [json.loads(shard.read_bytes())]
    with pytest.raises(ValueError, match="admission_layer"):
        write_training_manifest(store, [shard.name], assignments, {"audit": "a" * 64})
    assert not (store.registry_dir.parent / "training-manifest.json").exists()


def test_training_checks_all_synthetic_parents_and_exact_text_leakage(
    store: CorpusStore,
) -> None:
    http = OfflineHTTP()
    collector = http.collector(store)
    collector.collect(_candidate())
    http.document = Response(
        200, {"content-type": "text/html"}, b"<main>Dev source</main>"
    )
    collector.collect(_candidate("dev"))
    store.save_source(
        SourceRecord(
            id="derivative",
            title="Sourced synthesis",
            sport="tennis",
            language="en",
            origin="synthetic",
            status="derived",
            parent_source_ids=("rules", "dev"),
        )
    )
    store.save_source(
        SourceRecord(
            id="evaluation",
            title="Cites an evaluation clip",
            sport="soft_tennis",
            language="ja",
            origin="synthetic",
            status="derived",
            parent_source_ids=("rules",),
            dataset_origin=DatasetOrigin(
                dataset="meiji_4cam", split="val", locator="fixture"
            ),
        )
    )
    definitions = {
        "rules": SourceAssignment(group_id="g-train", split="train"),
        "dev": SourceAssignment(group_id="g-dev", split="dev"),
        "derivative": SourceAssignment(group_id="g-train", split="train"),
        "evaluation": SourceAssignment(group_id="g-train", split="train"),
    }
    sources = store.sources()
    with pytest.raises(ValueError, match="dev crosses splits"):
        validate_training_rows(
            [
                _row(
                    "mixed",
                    "derivative",
                    data_type="synthetic",
                    admission_layer="synthetic",
                )
            ],
            sources,
            definitions,
        )
    with pytest.raises(ValueError, match="evaluation is ineligible"):
        validate_training_rows(
            [
                _row(
                    "from-val",
                    "evaluation",
                    data_type="synthetic",
                    admission_layer="synthetic",
                )
            ],
            sources,
            definitions,
        )
    with pytest.raises(ValueError, match="exact training text crosses splits"):
        validate_training_rows(
            [_row("train", "rules"), _row("dev", "dev", split="dev")],
            sources,
            definitions,
        )


def test_storage_tier_sees_only_metadata_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    layout = importlib.import_module("storage_tier.layout")
    data = tmp_path / "data"
    data.mkdir()
    checkout = tmp_path / "worktree"
    checkout.mkdir()
    (checkout / "data").symlink_to(data, target_is_directory=True)
    caller = tmp_path / "caller"
    (caller / "data").mkdir(parents=True)
    monkeypatch.setattr(corpus_storage, "PROJECT_ROOT", checkout, raising=False)
    monkeypatch.chdir(caller)
    with pytest.raises(FileNotFoundError):
        CorpusStore("edition")
    assert not (data / "tennis_domain_corpus").exists()
    store = CorpusStore("edition", create=True)
    with pytest.raises(FileExistsError, match="version already exists"):
        CorpusStore("edition", create=True)
    assert not (caller / "data" / "tennis_domain_corpus").exists()
    OfflineHTTP().collector(store).collect(_candidate())
    extract(store, "rules")
    config = layout.Config.load(tmp_path, OPS / "storage_tier/config.toml")
    inventory = layout.discover(config, tmp_path)
    corpus_units = [
        unit.path for unit in inventory.units if "tennis_domain_corpus" in unit.path
    ]
    assert corpus_units == ["data/tennis_domain_corpus/edition"]
    assert "data/tennis_domain_corpus/.private" in inventory.unmanaged
    expected = tmp_path / corpus_units[0]
    assert list(expected.rglob("*.json")) == [store.registry_dir / "rules.json"]
    assert not list(expected.rglob("*.html"))

    # Move only the managed version, as storage-tier eviction does.
    archived = tmp_path / "archived"
    expected.rename(archived)
    for create in (False, True):
        with pytest.raises(RuntimeError, match="storage-tier hydrate"):
            CorpusStore("edition", create=create)
        assert not expected.exists()
    http = OfflineHTTP()
    with pytest.raises(RuntimeError, match="storage-tier hydrate"):
        http.collector(store).collect(_candidate())
    assert http.calls == []
    assert not expected.exists()
    archived.rename(expected)
    restored = CorpusStore("edition")
    assert restored.source("rules").status == "acquired"
    assert restored.read_raw("rules") == _HTML_BODY
