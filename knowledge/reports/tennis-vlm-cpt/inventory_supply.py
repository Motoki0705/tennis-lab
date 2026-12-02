"""Measure a bounded sample of tennis source supply (issue #3261)."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from statistics import mean, stdev
from typing import TypeVar
from urllib.parse import quote, urlencode, urlsplit
from xml.etree import ElementTree as ET

from src.tasks.event_vlm.domain_corpus.collector import Collector
from src.tasks.event_vlm.domain_corpus.curation_release import BodyTokenizer
from src.tasks.event_vlm.domain_corpus.extract import extract
from src.tasks.event_vlm.domain_corpus.pmc_sources import (
    EPMC_TERMS,
    HARD,
    PMC_TERMS,
    SOFT,
    pmc_frame,
    pmc_oai_url,
    pmc_paragraphs,
    pmc_search_url,
)
from src.tasks.event_vlm.domain_corpus.schemas import (
    Language,
    RobotsCheck,
    SourceCandidate,
    SourceRecord,
    Sport,
)
from src.tasks.event_vlm.domain_corpus.store import CorpusStore, validate_id
from src.utils.io import write_json_atomic

COLLECTION = "expanded-3145-v2"
MANIFEST_SHA = "9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718"
SELECTION_SHA = "40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe"
NDL_TERMS = "https://ndlsearch.ndl.go.jp/help/api/provider"
WIKI_TERMS = "https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy"
UGA_TERMS = "https://open.online.uga.edu/tennis/"
SEED = 3261
Parsed = TypeVar("Parsed")


def read_pinned_json(path: Path, digest: str) -> dict:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def measure_collection(count: BodyTokenizer) -> list[dict]:
    store = CorpusStore(COLLECTION)
    root = store.registry_dir.parent
    manifest = read_pinned_json(root / "collection-manifest.json", MANIFEST_SHA)
    selection = read_pinned_json(root / "collection-selection.json", SELECTION_SHA)
    groups: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    tokens: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for source_id, chosen in sorted(selection.items()):
        if not chosen["sections"]:
            continue
        item = SourceRecord.model_validate(
            read_pinned_json(
                store.registry_dir / f"{source_id}.json",
                manifest["registry_sha256"][source_id],
            )
        )
        if item.status != "acquired":
            raise ValueError(f"selection includes non-acquired source: {source_id}")
        clean = store.load_clean(
            source_id, expected_sha256=manifest["clean_sha256"][source_id]
        )
        text_by_locator = {section.locator: section.text for section in clean.sections}
        key = (chosen["kind"], item.sport, item.language, str(item.permission_basis))
        groups[key].add(chosen["group_id"])
        tokens[key] += sum(count(text_by_locator[s]) for s in chosen["sections"])
    summary = []
    for key in sorted(groups):
        kind, sport, language, permission = key
        summary.append(
            dict(
                kind=kind,
                sport=sport,
                language=language,
                permission=permission,
                groups=len(groups[key]),
                tokens=tokens[key],
            )
        )
    return summary


def robots_for(collector: Collector, url: str) -> RobotsCheck:
    parts = urlsplit(url)
    _, robots = collector._request(
        f"{parts.scheme}://{parts.netloc}/robots.txt",
        collector.min_interval,
        robots_for=url,
    )
    assert robots is not None
    return robots


def reviewed(
    source_id: str,
    url: str,
    terms_url: str,
    evidence: str,
    license_name: str,
    *,
    sport: Sport = "tennis",
    language: Language = "en",
) -> SourceCandidate:
    return SourceCandidate(
        id=source_id,
        url=url,
        title=source_id,
        sport=sport,
        language=language,
        access="public",
        terms_status="permits",
        terms_url=terms_url,
        terms_checked_at=datetime.now(UTC),
        terms_evidence=evidence,
        permission_basis="explicit_license",
        license=license_name,
        permission_evidence=evidence,
    )


class ApiSurvey:
    """Use the same transport, robots parser and host lock as #3143 for API responses."""

    def __init__(self, collector: Collector, cache: Path, *, replay: bool) -> None:
        self.collector = collector
        self.cache = cache
        self.replay = replay

    def read(
        self,
        candidate: SourceCandidate,
        content_types: set[str],
        *,
        parse: Callable[[bytes], Parsed],
    ) -> tuple[dict, Parsed | None]:
        record_path = self.cache / f"{candidate.id}.json"
        payload_path = self.cache / f"{candidate.id}.payload"
        if self.replay:
            cached = json.loads(record_path.read_bytes())
            if cached["url"] != candidate.url:
                raise ValueError(f"recorded URL differs: {candidate.id}")
            if cached["status"] != "measured":
                return cached, None
            payload = payload_path.read_bytes()
            if sha256(payload).hexdigest() != cached["sha256"]:
                raise ValueError(f"payload SHA-256 mismatch: {candidate.id}")
            return cached, parse(payload)

        block = candidate.collection_block()
        record: dict = {"url": candidate.url, "status": "held"}
        parsed = None
        assert candidate.url is not None
        if block:
            record["status"], record["reason"] = block
        else:
            try:
                robots = robots_for(self.collector, candidate.url)
                record["robots"] = robots.model_dump(mode="json")
                if robots.verdict != "allow":
                    record["status"] = (
                        "excluded" if robots.verdict == "deny" else "held"
                    )
                    raise ValueError(robots.reason)
                response, _ = self.collector._request(
                    candidate.url, robots.min_interval_seconds
                )
                record["http"] = response.status
                if response.status != 200:
                    raise ValueError(f"document HTTP {response.status}")
                content_type = (
                    response.header("content-type").split(";", 1)[0].strip().lower()
                )
                if (
                    content_type not in content_types
                    or not 0 < len(response.body) <= 32 * 1024**2
                ):
                    raise ValueError("unexpected API content type or length")
                parsed = parse(response.body)
            except (OSError, HTTPException, ValueError, ET.ParseError) as error:
                record["reason"] = str(error)
            else:
                payload_path.write_bytes(response.body)
                record.update(
                    status="measured",
                    sha256=sha256(response.body).hexdigest(),
                    size=len(response.body),
                )
        write_json_atomic(record_path, record)
        return record, parsed


def sampled_pmcids(frame: dict[str, dict], limit: int) -> list[str]:
    return sorted(random.Random(SEED).sample(sorted(frame), min(limit, len(frame))))


def length_summary(population: int, results: list[dict]) -> dict:
    measured = [row["tokens"] for row in results if "tokens" in row]
    summary = dict(
        population=population,
        sampled=len(results),
        measured=len(measured),
        measured_tokens=sum(measured),
    )
    if measured:
        # Zero credit for an unresolved draw gives a conservative planning scenario.
        # Raw body length still precedes topical, duplicate and split screening.
        draws = [row.get("tokens", 0) for row in results]
        summary.update(
            sample_min_tokens=min(measured),
            sample_max_tokens=max(measured),
            projected_body_tokens=round(population * mean(draws)),
            projected_se_tokens=(
                round(
                    population
                    * stdev(draws)
                    / len(draws) ** 0.5
                    * (1 - len(draws) / population) ** 0.5
                )
                if len(draws) > 1
                else (0 if len(draws) == population else None)
            ),
        )
    return summary


def measure_pmc(
    survey: ApiSurvey, count: BodyTokenizer, sport: Sport, topic: str
) -> dict:
    query, url = pmc_search_url(topic)
    request = reviewed(
        f"pmc-{sport}",
        url,
        EPMC_TERMS,
        "Europe PMC authorizes automated retrieval via its REST API",
        "CC BY search metadata",
        sport=sport,
    )
    record, parsed = survey.read(request, {"application/json"}, parse=pmc_frame)
    if parsed is None:
        return {"query": query, "route": record, "strata": {}}
    hits, frame = parsed
    by_language = {}
    languages: tuple[Language, ...] = ("en", "ja")
    for language in languages:
        articles = frame[language]
        rows = []
        for pmcid in sampled_pmcids(
            articles, 10 if sport == "tennis" and language == "en" else 4
        ):
            url = pmc_oai_url(pmcid)
            candidate = reviewed(
                pmcid.lower(),
                url,
                PMC_TERMS,
                "PMC OAI-PMH authorized for automated retrieval, with Europe PMC CC BY metadata",
                "CC BY",
                sport=sport,
                language=language,
            )

            paragraphs = partial(pmc_paragraphs, pmcid=pmcid, language=language)

            result, body = survey.read(
                candidate, {"application/xml", "text/xml"}, parse=paragraphs
            )
            row: dict = {
                "id": pmcid,
                "doi": articles[pmcid].get("doi"),
                "route": result,
            }
            if body is not None:
                row.update(
                    paragraphs=len(body),
                    characters=sum(map(len, body)),
                    tokens=sum(map(count, body)),
                )
            rows.append(row)
        by_language[language] = {
            "summary": length_summary(len(articles), rows),
            "sample": rows,
        }
    return {"query": query, "api_hits": hits, "route": record, "strata": by_language}


def ndl_count(payload: bytes) -> int:
    matches = [
        node.text
        for node in ET.fromstring(payload).iter()
        if node.tag.rsplit("}", 1)[-1] == "totalResults"
    ]
    if len(matches) != 1 or not (matches[0] or "").isdigit():
        raise ValueError("NDL totalResults is missing")
    return int(matches[0] or "")


def measure_ndl(survey: ApiSurvey) -> dict:
    url = "https://ndlsearch.ndl.go.jp/api/opensearch?" + urlencode(
        dict(title="ソフトテニス", dpid="zassaku", cnt=1)
    )
    request = reviewed(
        "ndl-soft-ja",
        url,
        NDL_TERMS,
        "NDL magazine article index metadata",
        "CC BY metadata",
        sport="soft_tennis",
        language="ja",
    )
    route, hits = survey.read(
        request,
        {"application/xml", "application/rss+xml", "text/xml"},
        parse=ndl_count,
    )
    return {"hit_count": hits, "route": route}


def measure_wiki(collector: Collector, cache: Path, *, replay: bool) -> list[dict]:
    path = cache / "wiki-routes.json"
    if replay:
        saved = json.loads(path.read_bytes())
        if not isinstance(saved, list):
            raise ValueError(f"expected saved Wikipedia route list: {path}")
        return saved
    rows = []
    for language, sport, title in (
        ("en", "tennis", "Tennis"),
        ("en", "soft_tennis", "Soft_tennis"),
        ("ja", "tennis", "テニス"),
        ("ja", "soft_tennis", "ソフトテニス"),
    ):
        url = f"https://{language}.wikipedia.org/wiki/{quote(title)}"
        api = f"https://{language}.wikipedia.org/w/api.php"
        row: dict = dict(
            sport=sport,
            language=language,
            url=url,
            api=api,
            terms=WIKI_TERMS,
            status="held",
        )
        try:
            row["robots"] = {
                target: robots_for(collector, target).model_dump(mode="json")
                for target in (url, api)
            }
        except (OSError, HTTPException) as error:
            row["reason"] = str(error)
        rows.append(row)
    write_json_atomic(path, rows)
    return rows


def measure_open_textbook(
    collector: Collector, count: BodyTokenizer, cache: Path, *, replay: bool
) -> dict:
    path = cache / "uga-route.json"
    source_id = "uga-tennis-rules"
    report: dict
    if replay:
        report = json.loads(path.read_bytes())
        record = collector.store.source(source_id)
    else:
        record = collector.collect(
            reviewed(
                source_id,
                f"{UGA_TERMS}chapter/rules/",
                UGA_TERMS,
                "UGA PEDB author text is CC BY 4.0 except where otherwise noted",
                "CC BY 4.0",
            )
        )
        report = {"route": record.model_dump(mode="json")}
    if record.status == "acquired":
        # Raw bytes are pinned by CorpusStore. A chapter length is gross, prior to
        # reviewing separately licensed passages and the accuracy of its rules.
        chapter = extract(collector.store, source_id, html_selector="div.entry-content")
        report["characters"] = sum(len(section.text) for section in chapter.sections)
        report["tokens"] = sum(count(section.text) for section in chapter.sections)
    if not replay:
        write_json_atomic(path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, help="name under the git-ignored .private directory"
    )
    parser.add_argument("--hub-cache", type=Path, required=True)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="verify and recount the recorded private snapshot offline",
    )
    args = parser.parse_args()

    workdir = Path(".private")
    if workdir.is_symlink() or workdir.stat().st_mode & 0o077:
        raise ValueError(".private must be a directory accessible only to its owner")
    run = workdir / validate_id(args.run)
    if run.is_symlink():
        raise ValueError("survey run must be a real directory under .private")
    subprocess.run(
        ["git", "check-ignore", "-q", "--", str(run / "inventory.json")], check=True
    )
    if not args.replay:
        run.mkdir(mode=0o700)
        (run / "api").mkdir(mode=0o700)
    store = CorpusStore("routes", root=run / "collector", create=not args.replay)
    collector = Collector(store)
    survey = ApiSurvey(collector, run / "api", replay=args.replay)
    count = BodyTokenizer("M2", args.hub_cache)
    report = {
        "tokenizer": count.evidence,
        "collection": measure_collection(count),
        "wikipedia": measure_wiki(collector, run, replay=args.replay),
        "uga": measure_open_textbook(collector, count, run, replay=args.replay),
        "ndl": measure_ndl(survey),
        "europe_pmc": {
            "tennis": measure_pmc(survey, count, "tennis", HARD),
            "soft_tennis": measure_pmc(survey, count, "soft_tennis", SOFT),
        },
    }
    name = "inventory.replay.json" if args.replay else "inventory.json"
    write_json_atomic(run / name, report)
    print(run / name)


if __name__ == "__main__":
    main()
