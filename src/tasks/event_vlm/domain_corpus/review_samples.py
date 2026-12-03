"""Freeze source-anchored samples and prepare blinded audit evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from src.utils.io import load_json

from .curation_records import Draft, Lesson, Review, Sentence
from .curation_release import _load_review_records, _render_lesson, item_key
from .review_release import Release, checked_json, digest_text, read_worker_record
from .schemas import Citation, Identifier, KnowledgeItem, Language, Sport
from .store import validate_id

Disposition = Literal["admitted", "excluded", "held", "composition"]


@dataclass(frozen=True)
class Claim:
    id: str
    kind: Literal["natural", "synthetic", "knowledge"]
    sport: Sport
    language: Language
    text: str
    citations: tuple[Citation, ...]
    row: str
    labels: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    context: str | None = None
    disposition: Disposition = "admitted"
    reason: str | None = None
    mixtures: tuple[str, ...] = ()
    contrast_labels: tuple[str, ...] = ()
    changed_fact: str | None = None

    def anchor(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "sport": self.sport,
            "language": self.language,
            "claim_sha256": digest_text(self.text),
            "citations": [
                c.model_dump() for c in sorted(self.citations, key=_citation_key)
            ],
            "row": self.row,
            "knowledge_ids": list(self.knowledge_ids),
            "labels": list(self.labels),
            "disposition": self.disposition,
            "reason": self.reason,
            "mixtures": list(self.mixtures),
        }


def _citation_key(citation: Citation) -> tuple[str, str]:
    return citation.source_id, citation.locator


def _claim_id(*parts: str) -> str:
    return "claim-" + digest_text("\0".join(parts))[:24]


def _sentence_body(sentence: Sentence) -> str:
    text: str = sentence.text
    return f"{sentence.cue}\n{text}" if sentence.cue else text


class SourceFirstSentence(Sentence):
    positive_labels: tuple[Identifier, ...] | None = None
    contrast_labels: tuple[Identifier, ...] = ()
    changed_fact: Identifier | None = None


class SourceFirstLesson(Lesson):
    sentences: Annotated[tuple[SourceFirstSentence, ...], Field(min_length=1)]


class SourceFirstDraft(Draft):
    lessons: tuple[SourceFirstLesson, ...]


@dataclass(frozen=True)
class History:
    lessons: dict[str, Lesson]
    items: dict[str, KnowledgeItem]
    sources: dict[str, Any]
    sections: dict[tuple[str, str], Literal["pass", "hold", "exclude"]]
    sentences: dict[tuple[str, int], Literal["pass", "hold", "exclude"]]
    knowledge: dict[str, Literal["pass", "hold", "exclude"]]


def load_history(release: Release) -> History:
    history = History({}, {}, {}, {}, {}, {})
    for batch, receipt in release.knowledge["review"].items():
        version = receipt.get("predecessor_version", release.version)
        prior = release.private.parent / validate_id(version) / "curation"
        packet: dict[str, Any]
        draft: Draft
        review: Review
        if release.is_v2:
            packet, draft, review, evidence = _load_review_records(
                prior,
                batch,
                draft_reader=lambda path: read_worker_record(path, SourceFirstDraft),
                review_reader=lambda path: read_worker_record(
                    path, Review, extra="ignore"
                ),
            )
        else:
            packet, draft, review, evidence = _load_review_records(prior, batch)
        if any(
            receipt[key] != evidence[key]
            for key in (
                "draft_sha256",
                "review_sha256",
                "author_receipt_sha256",
                "review_receipt_sha256",
            )
        ):
            raise ValueError(f"audit history differs from the pinned release: {batch}")
        for lesson in draft.lessons:
            if lesson.id in history.lessons:
                raise ValueError(f"duplicate draft lesson ID: {lesson.id}")
            history.lessons[lesson.id] = lesson
        history.items.update({item_key(item): item for item in draft.items})
        history.sources.update(packet["train_sources"])
        history.sections.update(
            {(s.source_id, s.locator): s.status for s in review.sections}
        )
        history.sentences.update(
            {(s.lesson_id, s.number): s.status for s in review.sentences}
        )
        history.knowledge.update({s.key: s.status for s in review.items})
    return history


def admitted_claims(release: Release, history: History) -> dict[str, Claim]:
    result: dict[str, Claim] = {}
    for name, mixture in release.mixtures.items():
        for row in mixture.rows:
            trace = mixture.provenance[row.id]
            if row.data_type == "natural":
                (cite,) = mixture.row_citations(row)
                claim_id = _claim_id("natural", *_citation_key(cite))
                claim = Claim(
                    id=claim_id,
                    kind="natural",
                    sport=row.sport,
                    language=row.language,
                    text=row.text,
                    citations=(cite,),
                    row=row.id,
                    labels=row.label_links,
                    knowledge_ids=tuple(trace["knowledge_ids"]),
                    mixtures=(name,),
                )
                if claim_id in result:
                    original = result[claim_id]
                    claim = replace(claim, mixtures=(*original.mixtures, name))
                    if replace(claim, mixtures=original.mixtures) != original:
                        raise ValueError(
                            f"mixtures use different natural excerpts: {row.id}"
                        )
                result[claim_id] = claim
                continue
            lesson = history.lessons[row.id]
            sentences = trace["reviewed_sentence_citations"]
            numbers = [line["number"] for line in sentences]
            if (
                len(set(numbers)) != len(numbers)
                or _render_lesson(lesson, numbers) != row.text
            ):
                raise ValueError(
                    f"published lesson differs from its reviewed sentences: {row.id}"
                )
            for line in sentences:
                number = line["number"]
                sentence = lesson.sentences[number - 1]
                body = _sentence_body(sentence)
                cites = tuple(Citation.model_validate(c) for c in line["citations"])
                if (
                    digest_text(body) != line["text_sha256"]
                    or cites != sentence.citations
                    or not set(line["knowledge_ids"]) <= set(sentence.knowledge_ids)
                ):
                    raise ValueError(
                        f"unexpected lesson claim provenance: {row.id}/{number}"
                    )
                claim_id = _claim_id(
                    "synthetic", row.id, str(number), line["text_sha256"]
                )
                ids = tuple(line["knowledge_ids"])
                labels = (
                    tuple(line["positive_labels"])
                    if release.is_v2
                    else tuple(
                        sorted(
                            {
                                label
                                for key in ids
                                for label in release.knowledge_items[
                                    f"{key}.{row.language}"
                                ].label_links
                            }
                        )
                    )
                )
                result[claim_id] = Claim(
                    id=claim_id,
                    kind="synthetic",
                    sport=row.sport,
                    language=row.language,
                    text=body,
                    citations=cites,
                    row=row.id,
                    labels=labels,
                    knowledge_ids=ids,
                    context=row.text,
                    mixtures=(name,),
                    contrast_labels=tuple(line["contrast_labels"])
                    if release.is_v2
                    else (),
                    changed_fact=line["changed_fact"] if release.is_v2 else None,
                )
    return result


def _knowledge_text(item: KnowledgeItem) -> str:
    sections = item.model_dump(
        exclude={
            "citations",
            "id",
            "sport",
            "language",
            "topic_path",
            "label_links",
        }
    )
    return "\n".join(f"{key}: {value}" for key, value in sections.items() if value)


def _exclusion_claim(
    row: dict[str, Any],
    release: Release,
    history: History,
    sections: Mapping[tuple[str, str], str],
) -> Claim:
    layer, reason = row["layer"], row["reason"]
    if layer == "natural":
        key = (row["source_id"], row["locator"])
        source = release.sources[key[0]]
        held = (
            reason == "rule_edition_unconfirmed" or history.sections.get(key) == "hold"
        )
        return Claim(
            _claim_id("natural", *key),
            "natural",
            source.sport,
            source.language,
            sections[key],
            (Citation(source_id=key[0], locator=key[1]),),
            key[0],
            disposition="held" if held else "excluded",
            reason=reason,
        )
    if layer == "knowledge":
        key = row["item"]
        item = history.items[key]
        return Claim(
            _claim_id(layer, key),
            "knowledge",
            item.sport,
            item.language,
            _knowledge_text(item),
            item.citations,
            key,
            item.label_links,
            disposition="held" if history.knowledge.get(key) == "hold" else "excluded",
            reason=reason,
        )
    if layer != "synthetic":
        raise ValueError(f"unexpected review exclusion layer: {layer}")
    if "row_id" in row:
        lesson = history.lessons[row["row_id"]]
        item = history.items[f"{lesson.anchor_id}.{lesson.language}"]
        # This comparison unit tests whole-lesson mixture policy.
        return Claim(
            _claim_id("composition", lesson.id),
            "synthetic",
            item.sport,
            item.language,
            _render_lesson(lesson, list(range(1, len(lesson.sentences) + 1))),
            tuple(dict.fromkeys(c for s in lesson.sentences for c in s.citations)),
            lesson.id,
            item.label_links,
            disposition="composition",
            reason=reason,
        )
    lesson_id = row["lesson_id"]
    number = row["sentence"]
    lesson = history.lessons[lesson_id]
    item = history.items[f"{lesson.anchor_id}.{lesson.language}"]
    sentence = lesson.sentences[number - 1]
    body = _sentence_body(sentence)
    source_first = sentence if isinstance(sentence, SourceFirstSentence) else None
    return Claim(
        _claim_id("synthetic", lesson_id, str(number), digest_text(body)),
        "synthetic",
        item.sport,
        item.language,
        body,
        sentence.citations,
        lesson_id,
        (source_first.positive_labels or ()) if source_first else item.label_links,
        sentence.knowledge_ids,
        disposition="held"
        if history.sentences.get((lesson_id, number)) == "hold"
        else "excluded",
        reason=reason,
        contrast_labels=source_first.contrast_labels if source_first else (),
        changed_fact=source_first.changed_fact if source_first else None,
    )


def source_sections(release: Release, history: History) -> dict[tuple[str, str], str]:
    # A removed locator can only be audited against the verified predecessor packet.
    sections = {
        (source_id, locator): section["text"]
        for source_id, source in history.sources.items()
        for locator, section in source["sections"].items()
    }
    sections.update(
        {
            (doc.source_id, section.locator): section.text
            for doc in release.clean_documents.values()
            for section in doc.sections
        }
    )
    return sections


def exclusion_claims(
    release: Release, history: History, sections: Mapping[tuple[str, str], str]
) -> dict[str, Claim]:
    result = {}
    for row in release.exclusions:
        claim = _exclusion_claim(row, release, history, sections)
        if claim.id in result:
            raise ValueError(f"excluded claim occurs twice: {claim.row}/{row['layer']}")
        result[claim.id] = claim
    return result


def strata(release: Release, claims: Iterable[Claim]) -> dict[str, tuple[str, ...]]:
    gaps = {
        (r["sport"], r["cell"])
        for r in release.collection["coverage"]
        if r["status"] != "met"
    }
    result = {}
    for claim in claims:
        scopes: set[str] = set()
        tags = set(claim.labels)
        for cite in claim.citations:
            selection = release.selection.get(cite.source_id, {})
            source = release.sources.get(cite.source_id)
            if (
                source is None
                or (
                    selection.get("kind") == "official_explainer"
                    and source.effective_year is None
                )
                or selection.get("kind") in {"technical_explainer", "coaching_manual"}
            ):
                scopes.add("limited")
            for tag, evidence in selection.get("evidence", {}).items():
                if cite.locator in evidence["locators"]:
                    tags.add(tag)
                    if evidence.get("rule_qualification") in {
                        "partial",
                        "competition_limited",
                        "edition_unconfirmed",
                    }:
                        scopes.add("limited")
        boundary = any(
            tag
            in {
                "service_let",
                "net_in",
                "net_fault",
                "bounce",
                "unknown",
                "volley_center",
            }
            for tag in tags
        ) or claim.row.startswith(("boundaries-", "physics-"))
        result[claim.id] = tuple(
            sorted(
                {
                    f"group:{claim.sport}/{claim.language}/{claim.kind}",
                    f"decision:{claim.disposition}/{claim.kind}",
                    f"boundary:{'yes' if boundary else 'no'}",
                    f"source_context:{'limited' if scopes or not claim.citations else 'regular'}",
                    *("cell:" + claim.sport + "/" + tag for tag in tags),
                    *(
                        "gap:" + claim.sport + "/" + tag
                        for tag in tags
                        if (claim.sport, tag) in gaps
                    ),
                }
            )
        )
    return result


def pick(
    population: Mapping[str, tuple[str, ...]],
    size: int,
    seed: int,
    *,
    census: bool = True,
    thin_max: int = 3,
    mandatory: Iterable[str] = (),
) -> tuple[list[str], dict[str, Any]]:
    counts = Counter(tag for tags in population.values() for tag in tags)
    thin = {tag for tag, count in counts.items() if count <= thin_max}
    ordered = sorted(population, key=lambda key: digest_text(f"{seed}:{key}"))
    chosen = set(mandatory)
    if census:
        chosen.update(key for key in ordered if thin.intersection(population[key]))
    if not chosen <= population.keys() or not len(chosen) <= size <= len(population):
        raise ValueError(
            f"{len(chosen)} mandatory cases, {size} sample slots, {len(population)} candidates"
        )
    represented = Counter(tag for key in chosen for tag in population[key])
    selected = [key for key in ordered if key in chosen]
    while len(selected) < size:
        candidate = max(
            (key for key in ordered if key not in chosen),
            key=lambda key: sum(
                1 / ((1 + represented[tag]) ** 2 * counts[tag] ** 0.5)
                for tag in population[key]
            ),
        )
        selected.append(candidate)
        chosen.add(candidate)
        represented.update(population[candidate])
    return selected, {
        "population": len(population),
        "population_by_stratum": dict(sorted(counts.items())),
        "selected_by_stratum": dict(sorted(represented.items())),
        "thin_strata": sorted(thin) if census else [],
    }


def align_fixed(
    anchor: dict[str, Any], current: Mapping[str, Claim], explicit: str | None = None
) -> tuple[str, Claim | None]:
    """Match a fixed claim by source and meaning candidates, never by ordinal alone."""
    citations = {Citation.model_validate(x) for x in anchor["citations"]}
    scope = (anchor["kind"], anchor["sport"], anchor["language"])
    covered = [
        c
        for c in current.values()
        if (c.kind, c.sport, c.language) == scope
        and citations.intersection(c.citations)
    ]
    exact = [
        c
        for c in covered
        if citations == set(c.citations)
        and digest_text(c.text) == anchor["claim_sha256"]
    ]
    if explicit is None and len(exact) == 1:
        return "unchanged", exact[0]
    possible = [
        c
        for c in covered
        if c.id == anchor["id"]
        or c.row == anchor["row"]
        or set(c.knowledge_ids).intersection(anchor["knowledge_ids"])
    ]
    if explicit is not None:
        match = next((c for c in covered if c.id == explicit), None)
        if match is None:
            raise ValueError(f"successor must share a source locator: {anchor['id']}")
        return "changed", match
    if len(possible) == 1:
        return "changed", possible[0]
    if possible or exact:
        return "ambiguous", None
    return "missing", None


def _judge_case(
    case_id: str,
    claim: Claim,
    release: Release,
    status: str,
    baseline_text: str | None,
) -> dict[str, Any]:
    sources = []
    for source_id in sorted({c.source_id for c in claim.citations}):
        source = release.sources.get(source_id)
        if source is None:
            sources.append({"id": source_id, "registry_available": False})
            continue
        raw_verified = False
        if source.raw is not None:
            release.store.read_raw(source_id)
            raw_verified = True
        sources.append(
            {
                "id": source_id,
                **source.model_dump(
                    mode="json",
                    include={
                        "url",
                        "title",
                        "license",
                        "edition",
                        "sport",
                        "language",
                        "publisher",
                        "permission_basis",
                        "permission_evidence",
                        "terms_url",
                        "terms_status",
                        "terms_evidence",
                        "terms_checked_at",
                        "access",
                        "robots",
                        "raw",
                    },
                ),
                "assignment": release.assignments[source_id].model_dump(),
                "raw_hash_verified": raw_verified,
            }
        )
    return {
        "id": case_id,
        "kind": claim.kind,
        "sport": claim.sport,
        "language": claim.language,
        "text": claim.text,
        "lesson_context": claim.context,
        "label_links": claim.labels,
        **(
            {
                "contrast_label_links": claim.contrast_labels,
                "changed_fact": claim.changed_fact,
            }
            if release.is_v2 and claim.kind == "synthetic"
            else {}
        ),
        "citations": [c.model_dump() for c in claim.citations],
        "sources": sources,
        "baseline_text": baseline_text,
        "alignment": status,
    }


def synthetic_census(
    admitted: Mapping[str, Claim],
    fixed_matched: Mapping[str, Claim],
    expected: Mapping[str, int],
) -> list[tuple[Claim, str]]:
    reviews = {claim.id: key for key, claim in fixed_matched.items()}
    if len(reviews) != len(fixed_matched):
        raise ValueError("multiple fixed claims align with the same revised case")
    examples = sorted(
        (claim for claim in admitted.values() if claim.kind == "synthetic"),
        key=lambda claim: (claim.knowledge_ids, claim.row, claim.id),
    )
    by_family = Counter(key for claim in examples for key in claim.knowledge_ids)
    if (
        by_family != expected
        or len(by_family) > 30
        or any(not claim.knowledge_ids for claim in examples)
    ):
        raise ValueError(
            "saved synthetic examples disagree with the initial family census"
        )
    return [(claim, reviews.get(claim.id, claim.id)) for claim in examples]


def prepare_samples(
    release: Release,
    *,
    seed: int,
    fixed_from: Path | None,
    successors: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    history = load_history(release)
    original = source_sections(release, history)
    admitted = admitted_claims(release, history)
    rejected = exclusion_claims(release, history, original)
    if admitted.keys() & rejected.keys():
        raise ValueError("both admitted and rejected the same audit claim")
    all_claims = admitted | rejected
    tags = strata(release, all_claims.values())
    fixed: list[dict[str, Any]] = []
    fixed_matched: dict[str, Claim] = {}
    baseline_texts: dict[str, str] = {}
    earlier_fresh: set[str] = set()
    fixed_stats: dict[str, Any] | None = None
    if fixed_from is None:
        ids, fixed_stats = pick({key: tags[key] for key in admitted}, 48, seed)
        for key in ids:
            anchor = admitted[key].anchor()
            fixed.append(
                {"baseline": anchor, "current": anchor, "alignment": "unchanged"}
            )
            fixed_matched[key] = admitted[key]
            baseline_texts[key] = admitted[key].text
    else:
        previous = load_json(fixed_from)
        earlier_fresh.update(previous.get("earlier_fresh_ids", []))
        earlier_fresh.update(row["id"] for row in previous["fresh"])
        saved = checked_json(
            fixed_from.with_name("case-packets.json"), previous["case_packets_sha256"]
        )["baseline_texts"]
        anchors = [case["baseline"] for case in previous["fixed"]]
        if len(anchors) != 48 or len({x["id"] for x in anchors}) != 48:
            raise ValueError("previous fixed sample must have 48 distinct case IDs")
        if not successors.keys() <= {x["id"] for x in anchors}:
            raise ValueError("successor refers to a case outside the fixed sample")
        for anchor in anchors:
            key = anchor["id"]
            status, found = align_fixed(anchor, admitted, successors.get(key))
            if key in saved:
                baseline_texts[key] = saved[key]
            if (
                key not in baseline_texts
                or digest_text(baseline_texts[key]) != anchor["claim_sha256"]
            ):
                raise ValueError(f"fixed claim text does not match its anchor: {key}")
            if found is not None:
                fixed_matched[key] = found
            fixed.append(
                {
                    "baseline": anchor,
                    "current": found.anchor() if found else None,
                    "alignment": status,
                }
            )
    reserved = {entry["baseline"]["id"] for entry in fixed} | {
        claim.id for claim in fixed_matched.values()
    }
    remaining = {
        key: tags[key]
        for key in all_claims
        if key not in earlier_fresh and key not in reserved
    }
    # Cover every unversioned rule locator and the small mixture-policy group.
    mandatory = [
        key
        for key, claim in rejected.items()
        if key in remaining
        and (
            claim.reason == "rule_edition_unconfirmed"
            or claim.disposition == "composition"
        )
    ]
    new, new_stats = pick(remaining, 24, seed + 1, mandatory=mandatory)
    pilot, _ = pick(
        {key: tags[claim.id] for key, claim in fixed_matched.items()},
        min(12, len(fixed_matched)),
        seed + 2,
        census=False,
    )
    cases = {
        record["baseline"]["id"]: _judge_case(
            record["baseline"]["id"],
            fixed_matched[record["baseline"]["id"]],
            release,
            record["alignment"],
            baseline_texts[record["baseline"]["id"]]
            if record["alignment"] == "changed"
            else None,
        )
        for record in fixed
        if record["current"] is not None
    }
    cases.update(
        {key: _judge_case(key, all_claims[key], release, "new", None) for key in new}
    )
    census = []
    if release.is_v2:
        for claim, review_id in synthetic_census(
            admitted, fixed_matched, release.layout["synthetic_family_examples"]
        ):
            census.append({**claim.anchor(), "review_id": review_id})
            if review_id not in cases:
                cases[review_id] = _judge_case(review_id, claim, release, "new", None)
    cited_sources = {
        cite["source_id"] for case in cases.values() for cite in case["citations"]
    }
    evidence = {
        source_id: {
            loc: body for (sid, loc), body in original.items() if sid == source_id
        }
        for source_id in sorted(cited_sources)
    }
    return {
        "schema_version": 1,
        "version": release.version,
        "manifest_sha256": release.pins,
        "seed": seed,
        "fixed_stats": fixed_stats,
        "fresh_stats": new_stats,
        "fixed": fixed,
        "fresh": [all_claims[key].anchor() for key in new],
        "pilot": pilot,
        **({"earlier_fresh_ids": sorted(earlier_fresh)} if fixed_from else {}),
        **({"synthetic_census": census} if release.is_v2 else {}),
        "strata": {
            key: tags[fixed_matched[key].id if key in fixed_matched else key]
            for key in cases
        },
    }, {
        "cases": cases,
        "primary_source_sections": evidence,
        "baseline_texts": baseline_texts,
    }
