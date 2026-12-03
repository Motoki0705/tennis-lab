"""Check source inventory counting and stop decisions without network access."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.collector import Collector, Response
from src.tasks.event_vlm.domain_corpus.store import CorpusStore

inventory = import_module("knowledge.reports.tennis-vlm-cpt.inventory_supply")
_URL = "https://publisher.example/api"
_ROBOTS = "https://publisher.example/robots.txt"
_OAI = b"""<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<GetRecord><record><metadata>
<article xml:lang="en" xmlns:xlink="http://www.w3.org/1999/xlink">
<front><article-meta>
<article-id pub-id-type="pmc">123</article-id>
<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
<abstract><p>Abstract</p></abstract>
</article-meta></front>
<body>
<sec><title>Method</title><p>Contact<xref rid="r1">1</xref> before bounce.</p>
<fig><caption><p>Third-party caption</p></caption></fig>
<disp-quote><p>Quoted text</p></disp-quote>
<p>One case. <list><list-item><p>Serve.</p></list-item></list></p></sec>
</body><back><ref-list><p>References</p></ref-list></back>
</article></metadata></record></GetRecord></OAI-PMH>"""


def test_pmc_frame_is_unique_license_filtered_and_complete() -> None:
    en = {"pmcid": "PMC8", "language": "eng", "license": "cc by"}
    ja = {"pmcid": "PMC19", "language": "jpn", "license": "cc by"}
    rows = [
        en,
        en.copy(),
        ja,
        dict(en, pmcid="PMC7", license="cc by-nc"),
        dict(ja, pmcid=""),
    ]
    frame = {"hitCount": 5, "resultList": {"result": rows}}
    hits, articles = inventory.pmc_frame(json.dumps(frame).encode())
    assert hits == 5
    assert articles == {"en": {"PMC8": en}, "ja": {"PMC19": ja}}

    frame["hitCount"] = 6
    with pytest.raises(ValueError, match="incomplete Europe PMC frame"):
        inventory.pmc_frame(json.dumps(frame).encode())


def test_oai_counts_only_body_paragraphs_once() -> None:
    assert inventory.pmc_paragraphs(_OAI, "PMC123", "en") == [
        "Contact before bounce.",
        "One case. Serve.",
    ]


@pytest.mark.parametrize(
    ("payload", "pmcid", "language", "reason"),
    [
        (_OAI.replace(b"/by/4.0/", b"/by-nc/4.0/"), "PMC123", "en", "CC BY"),
        (
            _OAI.replace(
                b"</permissions>",
                b"<license><license-p>Article text reuse requires prior approval.</license-p></license></permissions>",
            ),
            "PMC123",
            "en",
            "CC BY",
        ),
        (
            _OAI.replace(
                b"</permissions>",
                b"<license-ref>https://publisher.example/limited-reuse</license-ref></permissions>",
            ),
            "PMC123",
            "en",
            "CC BY",
        ),
        (
            _OAI.replace(
                b'/by/4.0/"/>',
                b'/by/4.0/"><license-p>Automated reuse is prohibited.</license-p></license>',
            ),
            "PMC123",
            "en",
            "CC BY",
        ),
        (_OAI, "PMC456", "en", "identifier"),
        (_OAI, "PMC123", "ja", "language"),
    ],
)
def test_oai_holds_inconsistent_license_or_identity(
    payload: bytes, pmcid: str, language: str, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        inventory.pmc_paragraphs(payload, pmcid, language)


def test_api_does_not_fetch_unreviewed_or_disallowed_payloads(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str, _: int) -> Response:
        calls.append(url)
        assert url == _ROBOTS
        return Response(
            200, {"content-type": "text/plain"}, b"User-agent: *\nDisallow: /api\n"
        )

    store = CorpusStore("api", root=tmp_path / "store", create=True)
    survey = inventory.ApiSurvey(Collector(store, fetch=fetch), tmp_path, replay=False)
    reviewed = inventory.reviewed("item", _URL, _URL, "Licensed API", "CC BY 4.0")
    unreviewed = reviewed.model_copy(
        update={"id": "unknown", "terms_status": "unknown"}
    )
    result, payload = survey.read(unreviewed, {"application/json"}, parse=json.loads)
    assert result["status"] == "held"
    assert payload is None
    assert calls == []

    result, payload = survey.read(reviewed, {"application/json"}, parse=json.loads)
    assert result["status"] == "excluded"
    assert result["robots"]["verdict"] == "deny"
    assert payload is None
    assert calls == [_ROBOTS]
    assert list(tmp_path.glob("*.payload")) == []


def test_replay_refuses_replaced_payload(tmp_path: Path) -> None:
    store = CorpusStore("api", root=tmp_path / "store", create=True)
    replies = {
        _ROBOTS: Response(404, {}, b""),
        _URL: Response(200, {"content-type": "application/json"}, b'{"count": 12}'),
    }
    time = 100.0

    def advance(seconds: float) -> None:
        nonlocal time
        time += seconds

    online = Collector(
        store, fetch=lambda url, _: replies[url], clock=lambda: time, wait=advance
    )
    candidate = inventory.reviewed("item", _URL, _URL, "Licensed API", "CC BY 4.0")
    record, count = inventory.ApiSurvey(online, tmp_path, replay=False).read(
        candidate, {"application/json"}, parse=json.loads
    )
    assert record["status"] == "measured"
    assert count == {"count": 12}

    def unexpected_fetch(url: str, _: int) -> Response:
        pytest.fail(f"replay sent a network request to {url}")

    replay = inventory.ApiSurvey(
        Collector(store, fetch=unexpected_fetch), tmp_path, replay=True
    )
    assert replay.read(candidate, {"application/json"}, parse=json.loads) == (
        record,
        count,
    )
    (tmp_path / "item.payload").write_bytes(b'{"count": 50}')
    with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
        replay.read(candidate, {"application/json"}, parse=json.loads)


def test_projection_keeps_unresolved_draws_in_denominator() -> None:
    result = inventory.length_summary(
        4, [{"tokens": 100}, {"route": {"status": "held"}}]
    )
    assert result["measured"] == 1
    assert result["measured_tokens"] == 100
    assert result["projected_body_tokens"] == 200
    assert result["projected_se_tokens"] == 141
