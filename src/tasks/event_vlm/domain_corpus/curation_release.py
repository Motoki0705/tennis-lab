"""Apply independent review, then assemble and measure curation releases."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, TypeVar

from tokenizers import Tokenizer

from src.tasks.event_vlm.vlm_inputs.processors import MODEL_SPECS
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4
from src.utils.io import load_json

from .claim_audit import ClaimProof, claim_proof_failure
from .curation_coverage import eligible_cell_locators, source_floor_report
from .curation_jobs import (
    cost_receipts,
    evidence_predecessor,
    pilot_predecessor,
    private_work_dir,
    publish_json,
    read_draft,
    read_review,
)
from .curation_records import (
    ClaimCheck,
    Draft,
    Finding,
    Lesson,
    LessonFormat,
    Review,
    SectionCheck,
)
from .curation_scope import (
    attributed_heading,
    claim_scope_failure,
    inventory_scope_failure,
    study_scope_failure,
)
from .dedup import HoldoutIndex
from .evaluation_exclusion import EvaluationIndex, TrainingExclusion, file_hash
from .extract import normalize_text
from .retention import (
    FACT_FIELDS,
    recompute_retention,
    retention_counts,
    retention_ledger,
)
from .schemas import (
    Citation,
    CorpusRecord,
    KnowledgeItem,
    SourceAssignment,
    SourceRecord,
    TrainingRow,
    TrainingRowV1,
)
from .source_inventory import (
    INVENTORY_SCHEMA,
    contains,
    excerpt_requirements,
    inventory_summary,
)
from .store import CorpusStore, exclusive_file, validate_id
from .training import validate_training_rows, write_shard, write_training_manifest

_TOKENIZER_HASHES = {
    "M1": "365b6935e3b773e160ba07b3f0e31e1a7e048fa3032ee6113aace9f4cbb70843",
    "M2": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "M3": "a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7",
    "M4": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
}
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_MAX_INITIAL_FAMILIES = 30
_MAX_INITIAL_EXAMPLES = 3
Item = TypeVar("Item")
Key = TypeVar("Key")
Check = TypeVar("Check", bound=Finding)


class BodyTokenizer:
    def __init__(self, model: str, cache: Path) -> None:
        spec = MODEL_SPECS[model]
        snapshot = (
            cache
            / ("models--" + spec.repo_id.replace("/", "--"))
            / "snapshots"
            / spec.revision
        )
        path = snapshot / "tokenizer.json"
        digest = file_hash(path)
        if digest != _TOKENIZER_HASHES[model]:
            raise ValueError(f"unexpected tokenizer SHA-256 for {model}")
        self.tokenizer = Tokenizer.from_file(str(path))
        config_path = snapshot / "tokenizer_config.json"
        config = load_json(config_path)
        self.controls = set(self.tokenizer.get_added_tokens_decoder()) | {
            int(key) for key in config.get("added_tokens_decoder", {})
        }
        self.evidence = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "tokenizer_sha256": digest,
            "tokenizer_config_sha256": file_hash(config_path),
            "add_special_tokens": False,
        }

    def __call__(self, text: str) -> int:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not token_ids or self.controls.intersection(token_ids):
            raise ValueError("empty or control-token text in corpus")
        return len(token_ids)


@dataclass(frozen=True)
class ReviewedSentence:
    number: int
    text_sha256: str
    citations: tuple[Citation, ...]
    knowledge_ids: tuple[str, ...]
    retained: tuple[str, ...]
    positive_labels: tuple[str, ...] | None = None
    contrast_labels: tuple[str, ...] = ()
    changed_fact: str | None = None
    parent_source_ids: tuple[str, ...] = ()
    proof: ClaimProof | None = None


@dataclass(frozen=True)
class ApprovedMaterial:
    id: str
    text: str
    anchor: KnowledgeItem | None
    source_ids: tuple[str, ...]
    topic_path: tuple[str, str, str]
    knowledge_ids: tuple[str, ...]
    retained: tuple[str, ...]
    natural_locator: str | None = None
    lesson_format: LessonFormat | None = None
    reviewed_sentences: tuple[ReviewedSentence, ...] = ()
    excerpt_lines: tuple[int, int] | None = None
    attribution_heading: str | None = None
    positive_labels: tuple[str, ...] | None = None
    draft_lesson: Lesson | None = None
    proof: ClaimProof | None = None

    @property
    def reviewed_citations(self) -> tuple[tuple[int, tuple[Citation, ...]], ...]:
        return tuple((line.number, line.citations) for line in self.reviewed_sentences)


@dataclass(frozen=True)
class ReviewedBatch:
    items: dict[str, KnowledgeItem]
    natural: tuple[ApprovedMaterial, ...]
    synthetic: tuple[ApprovedMaterial, ...]
    exclusions: tuple[dict[str, Any], ...]
    draft_sentences: int
    approved_sentences: int
    evidence: dict[str, str]
    item_retention: dict[str, tuple[str, ...]] = field(default_factory=dict)


def item_key(item: KnowledgeItem) -> str:
    return f"{item.id}.{item.language}"


def _indexed(values: Iterable[Item], key_of: Callable[[Item], Key]) -> dict[Key, Item]:
    result: dict[Key, Item] = {}
    for value in values:
        key = key_of(value)
        if key in result:
            raise ValueError(f"duplicate curation key: {key}")
        result[key] = value
    return result


def _known_checks(checks: Mapping[Any, CorpusRecord], keys: Iterable[Any]) -> None:
    if unexpected := checks.keys() - set(keys):
        raise ValueError(f"review refers to unknown keys: {sorted(unexpected)}")


def _source_locator(value: Citation) -> tuple[str, str]:
    return value.source_id, value.locator


def _facts(items: Iterable[KnowledgeItem]) -> set[str]:
    return {
        f"{item_key(item)}.{field}.{index}"
        for item in items
        for field in FACT_FIELDS
        for index, _ in enumerate(getattr(item, field))
    }


def _valid_item(
    item: KnowledgeItem,
    sources: Mapping[str, Any],
    sections: Mapping[Any, Any],
    unqualified_rule_cells: Mapping[str, list[str]],
    *,
    attributed: bool = False,
) -> str | None:
    if not all(_source_locator(citation) in sections for citation in item.citations):
        return "missing_or_held_source_locator"
    if item.sport not in {sources[c.source_id]["sport"] for c in item.citations}:
        return "no_source_for_item_sport"
    for citation in item.citations:
        limit = sources[citation.source_id].get("scope_limit")
        if limit and set(item.label_links).intersection(limit["excluded_label_links"]):
            return "label_beyond_collection_source_scope"
    qualifications = {
        evidence.get("rule_qualification")
        for citation in item.citations
        for evidence in sources[citation.source_id]["evidence"].values()
        if citation.locator in evidence["locators"]
    }
    if item.rule_version or (item.topic_path[0] == "rules" and not attributed):
        if not item.rule_version or not item.scope:
            return "rule_version_or_scope_missing"
        if not qualifications & {"target_rules", "competition_limited"}:
            return "no_qualified_rule_source"
        rule_cells = set(item.label_links)
        if item.topic_path[0] == "rules" and not rule_cells:
            rule_cells.add("rules_progress")
        if rule_cells.intersection(unqualified_rule_cells.get(item.sport, ())) and (
            "competition_limited" not in qualifications
            or "target_rules" in qualifications
        ):
            return "insufficient_general_rule_evidence"
    if "competition_limited" in qualifications and "target_rules" not in qualifications:
        scope = (item.scope or "").casefold()
        if not all(value in scope for value in ("lsu", "2025", "intramural")):
            return "competition_scope_missing"
    return None


def _inventory_fact_failure(
    check: ClaimCheck,
    citations: tuple[Citation, ...],
    sections: Mapping[Any, Any],
) -> str | None:
    available = {
        key
        for citation in citations
        for key in sections[_source_locator(citation)]["inventory"]["facts"]
    }
    retained = set(check.retained)
    if not retained <= available:
        return "retained_fact_lacks_cited_source"
    if not set(check.required_facts) <= retained:
        return "required_condition_or_exception_missing"
    return None


def _item_claim_text(item: KnowledgeItem) -> str:
    parts = item.model_dump(
        exclude={
            "id",
            "sport",
            "language",
            "rule_version",
            "topic_path",
            "label_links",
            "citations",
        }
    )
    return "\n".join(
        text
        for value in parts.values()
        for text in ((value,) if isinstance(value, str) else value or ())
    )


def _known_positive_labels(
    labels: tuple[str, ...] | None, items: Iterable[KnowledgeItem]
) -> bool:
    return labels is not None and set(labels) <= {
        label for item in items for label in item.label_links
    }


def _natural_fact_failure(
    check: SectionCheck,
    section: Mapping[str, Any],
    lines: tuple[int, int],
    needed: set[str],
) -> str | None:
    facts = section["inventory"]["facts"]
    retained = set(check.retained)
    supplemental = {
        key for key, value in facts.items() if value.get("requires_span_check")
    }
    scoped = set(check.out_of_scope_facts)
    attested = set(check.verified_fact_lines)
    if (
        attested | scoped != supplemental
        or attested & scoped
        or attested != retained & supplemental
    ):
        return "supplemented_source_fact_not_accounted_for"
    if not needed <= retained or any(
        (span := check.verified_fact_lines.get(key, facts[key]["explicit"])) is None
        or not (span[0] <= span[1] and contains(lines, span))
        for key in retained
    ):
        return "excerpt_fact_not_verified_in_preserved_text"
    return None


def _render_lesson(lesson: Lesson, accepted: list[int]) -> str:
    sentences = [lesson.sentences[index - 1] for index in accepted]
    if lesson.kind == "comparison":
        header = (
            ("観点", "説明") if lesson.language == "ja" else ("Aspect", "Explanation")
        )
        rows = [header, ("---", "---")]
        rows.extend((sentence.cue or "", sentence.text) for sentence in sentences)
        return "\n".join(
            "| " + " | ".join(part.replace("|", "\\|") for part in row) + " |"
            for row in rows
        )
    return "\n\n".join(
        (sentence.cue + "\n" if sentence.cue else "") + sentence.text
        for sentence in sentences
    )


def apply_review(
    batch: str,
    packet: dict[str, Any],
    draft: Draft,
    review: Review,
    *,
    evidence: dict[str, str],
    screen: TrainingExclusion | None = None,
    enforce_claim_scope: bool = True,
) -> ReviewedBatch:
    sources = packet["train_sources"]
    source_first = "retention_ledger_sha256" in packet
    revision = "revision_sha256" in packet
    unqualified = packet.get("unqualified_rule_cells", {})
    sections = {
        (source_id, locator): section
        for source_id, source in sources.items()
        for locator, section in source["sections"].items()
    }
    candidates = _indexed(draft.items, item_key)
    lessons = _indexed(draft.lessons, lambda lesson: lesson.id)
    item_reviews = _indexed(review.items, lambda check: check.key)
    section_reviews = _indexed(
        review.sections, lambda check: (check.source_id, check.locator)
    )
    sentence_reviews = _indexed(
        review.sentences, lambda check: (check.lesson_id, check.number)
    )
    _known_checks(item_reviews, candidates)
    _known_checks(section_reviews, sections)
    _known_checks(
        sentence_reviews,
        (
            (lesson.id, index)
            for lesson in draft.lessons
            for index in range(1, len(lesson.sentences) + 1)
        ),
    )
    items = {}
    item_retention = {}
    natural = []
    synthetic = []
    exclusions: list[dict[str, Any]] = []
    for key, item in candidates.items():
        review_item = item_reviews.get(key)
        attributed = (
            source_first
            and review_item is not None
            and review_item.scope_kind == "attributed"
        )
        failure = _valid_item(
            item, sources, sections, unqualified, attributed=attributed
        )
        if failure is None and enforce_claim_scope:
            for citation in item.citations:
                if limit := sources[citation.source_id].get("scope_limit"):
                    failure = study_scope_failure(
                        " ".join((item.definition, item.scope or "", *item.conditions)),
                        set(item.label_links),
                        limit,
                    )
                    if failure:
                        break
        if (
            source_first
            and failure is None
            and review_item
            and review_item.status == "pass"
        ):
            failure = _inventory_fact_failure(
                review_item, item.citations, sections
            ) or inventory_scope_failure(
                _item_claim_text(item),
                item.citations,
                review_item.scope_kind,
                sources,
                topic=item.topic_path[0],
                sport=item.sport,
                labels=set(item.label_links),
                has_rule_version=item.rule_version is not None,
            )
        if (
            revision
            and failure is None
            and review_item
            and review_item.status == "pass"
        ):
            failure = claim_proof_failure(
                _item_claim_text(item),
                review_item.proof,
                item.citations,
                set(item.label_links),
                sources,
            )
        if review_item is None or review_item.status != "pass" or failure:
            exclusions.append(
                {
                    "layer": "knowledge",
                    "item": key,
                    "reason": failure
                    or (review_item.reason if review_item else "unreviewed"),
                }
            )
        else:
            items[key] = item
            if source_first:
                item_retention[key] = tuple(sorted(set(review_item.retained)))

    for (source_id, locator), section in sections.items():
        check = section_reviews.get((source_id, locator))
        if check is None or check.status != "pass":
            exclusions.append(
                {
                    "layer": "natural",
                    "source_id": source_id,
                    "locator": locator,
                    "reason": check.reason if check else "unreviewed",
                }
            )
            continue
        if check.topic_path is None:
            raise ValueError(
                f"approved natural section lacks a topic: {source_id} {locator}"
            )
        text = section["text"]
        excerpt_lines = (1, len(text.splitlines()))
        if check.lines is not None:
            lines = text.splitlines()
            first, last = check.lines
            if not 1 <= first <= last <= len(lines):
                raise ValueError(
                    f"natural excerpt lies outside clean section: {source_id} {locator}"
                )
            text = "\n".join(lines[first - 1 : last]).strip()
            excerpt_lines = check.lines
        heading = None
        if (
            source_first
            and check.scope_kind == "attributed"
            and sources[source_id].get("attributed_scope")
        ):
            heading = attributed_heading(sources[source_id])
            text = f"{heading}\n\n{text}"
        if not text or _EMAIL.search(text):
            exclusions.append(
                {
                    "layer": "natural",
                    "source_id": source_id,
                    "locator": locator,
                    "reason": "empty_excerpt_or_contact_information",
                }
            )
            continue
        equivalent_items = [
            item
            for item in items.values()
            if item.id in check.knowledge_ids
            and item.language == sources[source_id]["language"]
            and Citation(source_id=source_id, locator=locator) in item.citations
        ]
        citations = (Citation(source_id=source_id, locator=locator),)
        reason = None
        natural_retained = _facts(equivalent_items).intersection(check.retained)
        if source_first:
            needed, reason = excerpt_requirements(section, excerpt_lines)
            natural_retained = set(check.retained)
            if reason is None:
                reason = _inventory_fact_failure(check, citations, sections)
            if reason is None:
                reason = _natural_fact_failure(check, section, excerpt_lines, needed)
            if reason is None and not _known_positive_labels(
                check.positive_labels, equivalent_items
            ):
                reason = "excerpt_label_lacks_verified_knowledge"
            if reason is None:
                reason = inventory_scope_failure(
                    text,
                    citations,
                    check.scope_kind,
                    sources,
                    topic=check.topic_path[0],
                    sport=sources[source_id]["sport"],
                    labels=set(check.positive_labels or ()),
                    has_rule_version=any(
                        item.rule_version for item in equivalent_items
                    ),
                    natural=True,
                )
            if revision and reason is None:
                reason = claim_proof_failure(
                    text,
                    check.proof,
                    citations,
                    set(check.positive_labels or ()),
                    sources,
                )
        if (
            reason is None
            and enforce_claim_scope
            and not (source_first and check.scope_kind == "attributed")
        ):
            reason = claim_scope_failure(
                text,
                citations,
                equivalent_items,
                rule_topic=check.topic_path[0] == "rules",
                sport=sources[source_id]["sport"],
                sources=sources,
                unqualified_cells=unqualified,
            )
        if screen is not None:
            reason = (
                screen.match(text, sources[source_id]["language"], (section["text"],))
                or reason
            )
        if reason:
            exclusions.append(
                {
                    "layer": "natural",
                    "source_id": source_id,
                    "locator": locator,
                    "reason": reason,
                }
            )
            continue
        identity = sha256(f"{source_id}\0{locator}".encode()).hexdigest()[:24]
        natural.append(
            ApprovedMaterial(
                f"nat-{identity}",
                text,
                None,
                (source_id,),
                check.topic_path,
                tuple(sorted({item.id for item in equivalent_items})),
                tuple(sorted(natural_retained)),
                locator,
                excerpt_lines=check.lines,
                attribution_heading=heading,
                positive_labels=check.positive_labels if source_first else None,
                proof=check.proof if revision else None,
            )
        )

    for source_id, source in sources.items():
        exclusions.extend(
            {
                "layer": "natural",
                "source_id": source_id,
                "locator": locator,
                "reason": "rule_edition_unconfirmed",
            }
            for locator in source["held_rule_locators"]
        )

    approved_sentences = 0
    for lesson in lessons.values():
        anchor = items.get(f"{lesson.anchor_id}.{lesson.language}")
        retained: set[str] = set()
        knowledge_ids: set[str] = set()
        parents: set[str] = set()
        indices = []
        reviewed_sentences = []
        for number, sentence in enumerate(lesson.sentences, 1):
            check = sentence_reviews.get((lesson.id, number))
            links = [
                linked_item
                for key in sentence.knowledge_ids
                if (linked_item := items.get(f"{key}.{lesson.language}")) is not None
                and linked_item.sport == getattr(anchor, "sport", None)
            ]
            valid_cites = sentence.citations and all(
                _source_locator(citation) in sections for citation in sentence.citations
            )
            text = (sentence.cue + "\n" if sentence.cue else "") + sentence.text
            linked_by_citation = [
                item
                for item in links
                if not enforce_claim_scope
                or set(item.citations).intersection(sentence.citations)
            ]
            scope_failure = None
            if anchor is not None and valid_cites and check and check.status == "pass":
                if source_first:
                    positive = set(sentence.positive_labels or ())
                    contrasts = set(sentence.contrast_labels)
                    if (
                        not _known_positive_labels(
                            sentence.positive_labels, linked_by_citation
                        )
                        or check.positive_labels is None
                        or positive != set(check.positive_labels)
                        or contrasts != set(check.contrast_labels)
                        or positive & contrasts
                        or not contrasts <= set(EVENT_SUBTYPES_V4)
                        or (
                            sentence.changed_fact is not None
                            and (
                                not contrasts
                                or sentence.changed_fact not in check.retained
                            )
                        )
                    ):
                        scope_failure = (
                            "sentence_positive_or_contrast_label_not_supported"
                        )
                    else:
                        scope_failure = _inventory_fact_failure(
                            check, sentence.citations, sections
                        ) or inventory_scope_failure(
                            text,
                            sentence.citations,
                            check.scope_kind,
                            sources,
                            topic=anchor.topic_path[0],
                            sport=anchor.sport,
                            labels=positive,
                            has_rule_version=any(
                                item.rule_version for item in linked_by_citation
                            ),
                        )
                    if revision and scope_failure is None:
                        scope_failure = claim_proof_failure(
                            text, check.proof, sentence.citations, positive, sources
                        )
                if (
                    scope_failure is None
                    and enforce_claim_scope
                    and not (source_first and check.scope_kind == "attributed")
                ):
                    scope_failure = claim_scope_failure(
                        text,
                        sentence.citations,
                        links,
                        rule_topic=anchor.topic_path[0] == "rules",
                        sport=anchor.sport,
                        sources=sources,
                        unqualified_cells=unqualified,
                    )
                if screen is not None:
                    scope_failure = (
                        screen.match(
                            text,
                            lesson.language,
                            tuple(
                                sections[_source_locator(citation)]["text"]
                                for citation in sentence.citations
                            ),
                        )
                        or scope_failure
                    )
            valid = (
                anchor is not None
                and linked_by_citation
                and valid_cites
                and not _EMAIL.search(text)
                and not scope_failure
            )
            if not valid or check is None or check.status != "pass":
                exclusions.append(
                    {
                        "layer": "synthetic",
                        "batch": batch,
                        "lesson_id": lesson.id,
                        "sentence": number,
                        "reason": (
                            "missing_or_held_source_locator"
                            if not valid_cites
                            else scope_failure
                            if scope_failure
                            else check.reason
                            if check and check.status != "pass"
                            else "unreviewed"
                            if check is None
                            else "invalid_provenance_or_knowledge_anchor"
                        ),
                    }
                )
                continue
            indices.append(number)
            sentence_parents = {cite.source_id for cite in sentence.citations}
            sentence_parents.update(
                c.source_id for item in linked_by_citation for c in item.citations
            )
            parents.update(sentence_parents)
            ids = tuple(sorted({item.id for item in linked_by_citation}))
            facts = tuple(
                sorted(
                    set(check.retained)
                    if source_first
                    else _facts(linked_by_citation).intersection(check.retained)
                )
            )
            knowledge_ids.update(ids)
            retained.update(facts)
            reviewed_sentences.append(
                ReviewedSentence(
                    number,
                    sha256(text.encode()).hexdigest(),
                    sentence.citations,
                    ids,
                    facts,
                    sentence.positive_labels if source_first else None,
                    sentence.contrast_labels if source_first else (),
                    sentence.changed_fact if source_first else None,
                    tuple(sorted(sentence_parents)),
                    check.proof if revision else None,
                )
            )
        if indices and anchor is not None:
            approved_sentences += len(indices)
            synthetic.append(
                ApprovedMaterial(
                    lesson.id,
                    _render_lesson(lesson, indices),
                    anchor,
                    tuple(sorted(parents)),
                    anchor.topic_path,
                    tuple(sorted(knowledge_ids)),
                    tuple(sorted(retained)),
                    lesson_format=lesson.kind,
                    reviewed_sentences=tuple(reviewed_sentences),
                    draft_lesson=lesson if source_first else None,
                    positive_labels=tuple(
                        sorted(
                            {
                                label
                                for line in reviewed_sentences
                                for label in line.positive_labels or ()
                            }
                        )
                    )
                    if source_first
                    else None,
                )
            )
    return ReviewedBatch(
        items,
        tuple(natural),
        tuple(synthetic),
        tuple(exclusions),
        sum(len(lesson.sentences) for lesson in lessons.values()),
        approved_sentences,
        evidence,
        item_retention,
    )


def _load_review_records(
    work: Path, batch: str
) -> tuple[dict[str, Any], Draft, Review, dict[str, str]]:
    base = work / "runs" / validate_id(batch)
    packet = work / f"packet-{batch}.json"
    author = load_json(base / "author.json")
    reviewer = load_json(base / "review.json")
    author_root = base / validate_id(author["directory"])
    review_root = base / validate_id(reviewer["directory"])
    author_run = load_json(author_root / "result.json")
    reviewer_run = load_json(review_root / "result.json")
    author_session = author_run["runtime"]["session_id"]
    reviewer_session = reviewer_run["runtime"]["session_id"]
    if (
        author_root == review_root
        or not author_session
        or not reviewer_session
        or author_session == reviewer_session
        or author_run["result"] != "completed"
        or reviewer_run["result"] != "completed"
        or file_hash(packet) != author["packet_sha256"]
        or author["packet_sha256"] != reviewer["packet_sha256"]
        or file_hash(author_root / "final.md") != author["sha256"]
        or author["sha256"] != reviewer["draft_sha256"]
        or file_hash(review_root / "final.md") != reviewer["sha256"]
    ):
        raise ValueError(
            f"review does not authenticate its author and input packet: {batch}"
        )
    evidence = {
        "packet_sha256": author["packet_sha256"],
        "draft_sha256": author["sha256"],
        "review_sha256": reviewer["sha256"],
        "author_receipt_sha256": file_hash(author_root / "result.json"),
        "review_receipt_sha256": file_hash(review_root / "result.json"),
        "author_run_id": author_run["run_id"],
        "review_run_id": reviewer_run["run_id"],
        "clean_manifest_sha256": file_hash(
            work.parents[2] / work.parent.name / "clean-manifest.json"
        ),
    }
    packet_data = _load_packet(work, packet)
    return (
        packet_data,
        read_draft(author_root / "final.md"),
        read_review(review_root / "final.md", revised="revision_sha256" in packet_data),
        evidence,
    )


def _load_packet(work: Path, path: Path) -> dict[str, Any]:
    packet: dict[str, Any] = load_json(path)
    manifest = work.parents[2] / work.parent.name / "clean-manifest.json"
    if packet["clean_manifest_sha256"] != file_hash(manifest):
        raise ValueError(f"packet does not match its clean manifest: {path.name}")
    if "retention_ledger_sha256" in packet and packet[
        "retention_ledger_sha256"
    ] != file_hash(work / "retention-ledger.json"):
        raise ValueError(f"packet does not match its source-first ledger: {path.name}")
    return packet


def _restrict_approval(check: Check, allowed: bool) -> Check:
    if check.status == "pass" and not allowed:
        retained: Check = check.model_copy(
            update={"status": "hold", "reason": "not_admitted_by_predecessor"}
        )
        return retained
    return check


def reconcile_review(
    batch: str,
    original_packet: dict[str, Any],
    current_packet: dict[str, Any],
    draft: Draft,
    review: Review,
    identical_registries: set[str],
    *,
    evidence: dict[str, str],
    screen: TrainingExclusion | None = None,
) -> tuple[ReviewedBatch, dict[str, Any]]:
    """Replay only prior admissions whose cited input is still eligible."""
    earlier = apply_review(
        batch,
        original_packet,
        draft,
        review,
        evidence=evidence,
        enforce_claim_scope=False,
    )
    original_sources = original_packet["train_sources"]
    revised_sources = current_packet["train_sources"]
    eligible_locators = set()
    revision_exclusions = []
    for source_id, source in original_sources.items():
        revised = revised_sources.get(source_id, {}).get("sections", {})
        for locator, section in source["sections"].items():
            if source_id in identical_registries and revised.get(locator) == section:
                eligible_locators.add((source_id, locator))
                continue
            reason = (
                "section_removed_by_collection_review"
                if locator not in revised
                else "section_or_source_record_changed"
            )
            revision_exclusions.append(
                {
                    "layer": "natural",
                    "source_id": source_id,
                    "locator": locator,
                    "reason": reason,
                }
            )
    for source_id, source in revised_sources.items():
        previous_locators = original_sources.get(source_id, {}).get("sections", {})
        for locator in sorted(source["sections"].keys() - previous_locators.keys()):
            revision_exclusions.append(
                {
                    "layer": "natural",
                    "source_id": source_id,
                    "locator": locator,
                    "reason": "section_added_without_independent_review",
                }
            )
    restricted_sources = {
        source_id: source
        | {
            "sections": {
                locator: section
                for locator, section in source["sections"].items()
                if (source_id, locator) in eligible_locators
            },
        }
        for source_id, source in revised_sources.items()
    }
    restricted = current_packet | {"train_sources": restricted_sources}
    approved_sections = {
        (row.source_ids[0], row.natural_locator) for row in earlier.natural
    }
    approved_sentences = {
        (row.id, number)
        for row in earlier.synthetic
        for number, _ in row.reviewed_citations
    }
    status = Review(
        items=tuple(
            _restrict_approval(check, check.key in earlier.items)
            for check in review.items
        ),
        sections=tuple(
            _restrict_approval(
                check, (check.source_id, check.locator) in approved_sections
            )
            for check in review.sections
            if (check.source_id, check.locator) in eligible_locators
        ),
        sentences=tuple(
            _restrict_approval(
                check, (check.lesson_id, check.number) in approved_sentences
            )
            for check in review.sentences
        ),
    )
    current = apply_review(
        batch, restricted, draft, status, evidence=evidence, screen=screen
    )
    unsupported = {
        (row["source_id"], row["locator"]): row["reason"] for row in revision_exclusions
    }
    affected_items = {
        item_key(item): [
            cite.model_dump()
            for cite in item.citations
            if _source_locator(cite) in unsupported
        ]
        for item in draft.items
        if any(_source_locator(cite) in unsupported for cite in item.citations)
    }
    affected_sentences = [
        {
            "lesson_id": lesson.id,
            "sentence": number,
            "citations": [
                cite.model_dump()
                for cite in sentence.citations
                if _source_locator(cite) in unsupported
            ],
        }
        for lesson in draft.lessons
        for number, sentence in enumerate(lesson.sentences, 1)
        if any(_source_locator(cite) in unsupported for cite in sentence.citations)
    ]
    receipt = {
        "predecessor_admissions": {
            "items": len(earlier.items),
            "natural": len(earlier.natural),
            "sentences": earlier.approved_sentences,
        },
        "retained_admissions": {
            "items": len(current.items),
            "natural": len(current.natural),
            "sentences": current.approved_sentences,
        },
        "eligible_sections": len(eligible_locators),
        "removed_or_changed_sections": revision_exclusions,
        "draft_items_with_changed_citations": affected_items,
        "draft_sentences_with_changed_citations": affected_sentences,
        "changed_scope_sources": sorted(
            source_id
            for source_id, source in revised_sources.items()
            if source["evidence"] != original_sources.get(source_id, {}).get("evidence")
            or source.get("scope_limit")
            != original_sources.get(source_id, {}).get("scope_limit")
        ),
    }
    return replace(
        current, exclusions=current.exclusions + tuple(revision_exclusions)
    ), receipt


def reusable_source_ids(old: Mapping[str, Any], current: Mapping[str, Any]) -> set[str]:
    old_assignments, new_assignments = old["assignments"], current["assignments"]
    old_sources, new_sources = old["clean_sources"], current["clean_sources"]
    changed_groups: set[str] = set()
    for source_id in old_assignments.keys() & new_assignments.keys():
        before, after = old_assignments[source_id], new_assignments[source_id]
        if before != after:
            changed_groups.update((before["group_id"], after["group_id"]))
    return {
        source_id
        for source_id in old_sources.keys() & new_sources.keys()
        if source_id in old_assignments
        and source_id in new_assignments
        and old_assignments[source_id] == new_assignments[source_id]
        and old_assignments[source_id]["split"] == "train"
        and old_assignments[source_id]["group_id"] not in changed_groups
        and (digest := old_sources[source_id]["collection_clean_sha256"])
        and digest == new_sources[source_id]["collection_clean_sha256"]
    }


def load_reviewed_batch(
    work: Path,
    batch: str,
    *,
    screen: TrainingExclusion | None = None,
) -> ReviewedBatch:
    batch = validate_id(batch)
    plan = load_json(work / "plan.json")
    predecessor = (
        pilot_predecessor(work)
        if batch in plan["pilot"]
        else evidence_predecessor(work, "review_predecessor")
    )
    if predecessor is None:
        packet, draft, review, evidence = _load_review_records(work, batch)
        return apply_review(
            batch, packet, draft, review, evidence=evidence, screen=screen
        )
    packet, draft, review, history = _load_review_records(predecessor, batch)
    path = work / f"packet-{batch}.json"
    current = _load_packet(work, path)
    root = work.parents[2]
    old_registry = root / predecessor.parent.name / "registry"
    new_registry = root / work.parent.name / "registry"
    old_clean = old_registry.parent / "clean-manifest.json"
    new_clean = new_registry.parent / "clean-manifest.json"
    eligible = reusable_source_ids(load_json(old_clean), load_json(new_clean))
    identical = {
        source_id
        for source_id in current["train_sources"].keys()
        & packet["train_sources"].keys()
        if source_id in eligible
        and file_hash(old_registry / f"{validate_id(source_id)}.json")
        == file_hash(new_registry / f"{source_id}.json")
    }
    evidence = history | {
        "packet_sha256": file_hash(path),
        "predecessor_packet_sha256": history["packet_sha256"],
        "predecessor_version": predecessor.parent.name,
        "predecessor_clean_manifest_sha256": file_hash(old_clean),
    }
    result, receipt = reconcile_review(
        batch,
        packet,
        current,
        draft,
        review,
        identical,
        evidence=evidence,
        screen=screen,
    )
    receipt_path = work / f"reconciliation-{batch}.json"
    publish_json(receipt_path, evidence | receipt)
    return replace(
        result, evidence=evidence | {"reconciliation_sha256": file_hash(receipt_path)}
    )


def _exclude_unreviewed_batch(work: Path, batch: str) -> ReviewedBatch:
    """Describe a sealed draft whose review could not be started."""
    batch = validate_id(batch)
    base = work / "runs" / batch
    author = load_json(base / "author.json")
    path = base / validate_id(author["directory"]) / "final.md"
    packet_path = work / f"packet-{batch}.json"
    if (
        file_hash(path) != author["sha256"]
        or file_hash(packet_path) != author["packet_sha256"]
        or load_json(path.parent / "result.json")["result"] != "completed"
    ):
        raise ValueError(f"could not verify the unreviewed draft: {batch}")
    draft = read_draft(path)
    packet = _load_packet(work, packet_path)
    exclusions = tuple(
        [
            {"layer": "knowledge", "item": item_key(item), "reason": "unreviewed"}
            for item in draft.items
        ]
        + [
            {
                "layer": "natural",
                "source_id": key,
                "locator": locator,
                "reason": "unreviewed",
            }
            for key, source in packet["train_sources"].items()
            for locator in source["sections"]
        ]
        + [
            {
                "layer": "natural",
                "source_id": key,
                "locator": locator,
                "reason": "rule_edition_unconfirmed",
            }
            for key, source in packet["train_sources"].items()
            for locator in source["held_rule_locators"]
        ]
        + [
            {
                "layer": "synthetic",
                "batch": batch,
                "lesson_id": lesson.id,
                "sentence": number,
                "reason": "unreviewed",
            }
            for lesson in draft.lessons
            for number in range(1, len(lesson.sentences) + 1)
        ]
    )
    return ReviewedBatch(
        {},
        (),
        (),
        exclusions,
        sum(len(lesson.sentences) for lesson in draft.lessons),
        0,
        {},
    )


def measure_pilot(store: CorpusStore, batches: list[str], hub_cache: Path) -> None:
    work = private_work_dir(store)
    results = [load_reviewed_batch(work, batch) for batch in batches]
    knowledge = tuple({item.id for result in results for item in result.items.values()})
    qwen = BodyTokenizer("M2", hub_cache)
    totals = sum(result.draft_sentences for result in results)
    kept = sum(result.approved_sentences for result in results)
    if totals == 0 or kept == 0 or not knowledge:
        raise ValueError("pilot has no verified knowledge and teaching material")
    report = {
        "batches": batches,
        "clean_manifest_sha256": file_hash(
            store.registry_dir.parent / "clean-manifest.json"
        ),
        "knowledge_ids": sorted(knowledge),
        "material_formats": sorted(
            {
                row.lesson_format
                for result in results
                for row in result.synthetic
                if row.lesson_format is not None
            }
        ),
        "synthetic_body_tokens_M2": sum(
            qwen(row.text) for result in results for row in result.synthetic
        ),
        "draft_sentences": totals,
        "approved_sentences": kept,
        "excluded_sentences": totals - kept,
        "exclusion_fraction": (totals - kept) / totals,
        "cost": cost_receipts(work, knowledge, batches),
    }
    publish_json(work / "pilot-metrics.json", report)
    print(
        f"pilot: {len(knowledge)} verified IDs, {kept}/{totals} approved sentences, "
        f"{report['synthetic_body_tokens_M2']} M2 synthetic body tokens",
        flush=True,
    )


@dataclass(frozen=True)
class GroupSums:
    prior_groups: int
    rows: list[tuple[int, int]]
    prefixes: list[int]


def _grouped_subsets(
    values: Sequence[tuple[str, int]], limit: int
) -> tuple[int, list[GroupSums]]:
    """Represent all achievable sums using at least one whole row per group."""
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, (group, length) in enumerate(values):
        grouped[group].append((index, length))
    mask = (1 << (limit + 1)) - 1
    all_groups = 1
    histories = []
    for rows in grouped.values():
        prefixes = [0]
        for _, length in rows:
            previous = prefixes[-1]
            prefixes.append((previous | ((all_groups | previous) << length)) & mask)
        histories.append(GroupSums(all_groups, rows, prefixes))
        all_groups = prefixes[-1]
    return all_groups, histories


def _subset_indices(groups: Sequence[GroupSums], target: int) -> list[int]:
    picked = []
    for group in reversed(groups):
        picked_from_group = False
        for index in reversed(range(len(group.rows))):
            allowed = group.prefixes[index]
            if picked_from_group:
                allowed |= group.prior_groups
            if allowed & (1 << target):
                continue
            row_index, length = group.rows[index]
            picked.append(row_index)
            picked_from_group = True
            target -= length
    return sorted(picked)


def choose_mixture(
    natural: Sequence[tuple[str, int]],
    synthetic: Sequence[tuple[LessonFormat, int]],
) -> tuple[list[int], list[int]]:
    """Find the largest exact 80/20 Qwen mixture with all originals and forms represented."""
    if not natural or not synthetic or any(n <= 0 for _, n in (*natural, *synthetic)):
        raise ValueError("mixing requires positive token counts from both text types")
    target = min(sum(n for _, n in natural) // 4, sum(n for _, n in synthetic))
    n_sums, n_groups = _grouped_subsets(natural, 4 * target)
    s_sums, s_groups = _grouped_subsets(synthetic, target)
    for synth_tokens in range(target, 0, -1):
        natural_tokens = 4 * synth_tokens
        if (n_sums >> natural_tokens) & (s_sums >> synth_tokens) & 1:
            return (
                _subset_indices(n_groups, natural_tokens),
                _subset_indices(s_groups, synth_tokens),
            )
    raise ValueError(
        "no exact Qwen 80/20 mixture retains every original source group and lesson format"
    )


@dataclass(frozen=True)
class MeasuredRow:
    row: TrainingRowV1
    material: ApprovedMaterial
    groups: frozenset[str]
    token_counts: dict[str, int]


def _source_ancestors(
    ids: Iterable[str], sources: Mapping[str, SourceRecord]
) -> set[str]:
    parents = set(ids)
    stack = list(parents)
    while stack:
        for ancestor in sources[stack.pop()].parent_source_ids:
            if ancestor not in parents:
                parents.add(ancestor)
                stack.append(ancestor)
    return parents


def _measure_row(
    material: ApprovedMaterial,
    sources: Mapping[str, SourceRecord],
    assignments: Mapping[str, SourceAssignment],
    knowledge: Mapping[str, KnowledgeItem],
    tokenizers: Mapping[str, BodyTokenizer],
    *,
    source_first: bool = False,
) -> MeasuredRow:
    parent_ids = _source_ancestors(material.source_ids, sources)
    parents = [sources[key] for key in sorted(parent_ids)]
    if any(assignments[source.id].split != "train" for source in parents):
        raise ValueError(f"mixed or non-train source ancestry: {material.id}")
    source = sources[material.source_ids[0]]
    if material.anchor:
        sport, language = material.anchor.sport, material.anchor.language
    else:
        sport, language = source.sport, source.language
    # Keep each applicable permission and terms reference. Redistribution is
    # disabled at version level, including when one of the sources permits it.
    rights = " | ".join(
        f"{record.id} [{record.license or record.permission_basis}; {record.terms_url}]"
        for record in parents
    )
    labels = material.positive_labels
    if labels is None:
        labels = tuple(
            sorted(
                {
                    label
                    for id in material.knowledge_ids
                    if (item := knowledge.get(f"{id}.{language}"))
                    and item.sport == sport
                    for label in item.label_links
                }
            )
        )
    row: TrainingRowV1 = TrainingRowV1(
        id=material.id,
        text=material.text,
        source_ids=tuple(sorted(parent_ids)),
        sport=sport,
        language=language,
        topic_path=material.topic_path,
        label_links=labels,
        data_type="synthetic" if material.anchor else "natural",
        license=rights,
        quality_status="approved",
        content_hash=sha256(material.text.encode()).hexdigest(),
        split="train",
    )
    if source_first:
        row = TrainingRow.model_validate(
            row.model_dump()
            | {
                "admission_layer": "synthetic"
                if material.anchor
                else "verified_knowledge",
                "audit_level": "full_gate",
            }
        )
    return MeasuredRow(
        row,
        material,
        frozenset(assignments[key].group_id for key in parent_ids),
        {key: count(row.text) for key, count in tokenizers.items()},
    )


def _totals(rows: Sequence[MeasuredRow]) -> dict[str, Any]:
    groups = {key for item in rows for key in item.groups}
    ids = {key for item in rows for key in item.material.knowledge_ids}
    counts = {key: sum(row.token_counts[key] for row in rows) for key in MODEL_SPECS}
    return {
        "rows": len(rows),
        "independent_original_sources": len(groups),
        "source_groups": sorted(groups),
        "verified_knowledge_ids": len(ids),
        "body_tokens": counts,
        "density": {
            key: {
                "knowledge_id_count": len(ids),
                "body_tokens": n,
                "D_m": len(ids) * 1000 / n if n else None,
            }
            for key, n in counts.items()
        },
    }


def _coverage(
    rows: Sequence[MeasuredRow],
    retention: dict[str, Any],
) -> dict[str, Any]:
    sports = ("tennis", "soft_tennis")
    languages = ("en", "ja")
    by_sport = {}
    by_language = {}
    by_subtype = {}
    by_domain: dict[str, list[MeasuredRow]] = defaultdict(list)
    for row in rows:
        by_domain[row.row.topic_path[0]].append(row)
    for sport in sports:
        scoped = [row for row in rows if row.row.sport == sport]
        by_sport[sport] = _totals(scoped)
        subtype = {
            subtype: _totals([row for row in scoped if subtype in row.row.label_links])
            for subtype in EVENT_SUBTYPES_V4
        }
        by_subtype[sport] = {
            "numerator": sum(
                value["verified_knowledge_ids"] > 0 for value in subtype.values()
            ),
            "denominator": len(EVENT_SUBTYPES_V4),
            "subtypes": subtype,
        }
    for lang in languages:
        by_language[lang] = _totals([row for row in rows if row.row.language == lang])
    document_rows: dict[str, list[MeasuredRow]] = defaultdict(list)
    for row in rows:
        key = row.material.source_ids[0] if row.material.natural_locator else row.row.id
        document_rows[key].append(row)
    return {
        "by_sport": {
            "numerator": sum(bool(v["rows"]) for v in by_sport.values()),
            "denominator": len(sports),
            "counts": by_sport,
        },
        "by_language": {
            "numerator": sum(bool(v["rows"]) for v in by_language.values()),
            "denominator": len(languages),
            "counts": by_language,
        },
        "by_sport_and_subtype": by_subtype,
        "by_domain": {
            key: _totals(values) for key, values in sorted(by_domain.items())
        },
        "by_document": {
            key: _totals(values) for key, values in sorted(document_rows.items())
        },
        "by_section": {row.row.id: _totals([row]) for row in rows},
        "retention": retention,
    }


def _write_shard_once(
    store: CorpusStore,
    filename: str,
    measured: Sequence[MeasuredRow],
    assignments: Mapping[str, SourceAssignment],
    *,
    row_schema: type[TrainingRowV1] = TrainingRowV1,
) -> Path:
    rows = validate_training_rows(
        (item.row for item in measured),
        store.sources(),
        assignments,
        row_schema=row_schema,
    )
    destination: Path = store.training_dir / filename
    if destination.exists():
        expected = b"".join(row.model_dump_json().encode() + b"\n" for row in rows)
        if destination.read_bytes() != expected:
            raise ValueError(f"existing shard differs from reviewed inputs: {filename}")
        return destination
    result: Path = write_shard(
        store, filename, rows, assignments, row_schema=row_schema
    )
    return result


def _origin(evidence: Mapping[str, str], version: str) -> dict[str, str]:
    return {
        "version": evidence.get("predecessor_version", version),
        "clean_manifest_sha256": evidence.get(
            "predecessor_clean_manifest_sha256",
            evidence["clean_manifest_sha256"],
        ),
        "author_run_id": evidence["author_run_id"],
        "review_run_id": evidence["review_run_id"],
    }


def _row_provenance(row: MeasuredRow, origin: Mapping[str, str]) -> dict[str, Any]:
    material = row.material
    result = {
        "content_hash": row.row.content_hash,
        "source_ids": row.row.source_ids,
        "locator": material.natural_locator,
        "excerpt_lines": material.excerpt_lines,
        "knowledge_ids": material.knowledge_ids,
        "lesson_format": material.lesson_format,
        "retained_fact_ids": material.retained,
        "origin": dict(origin),
        "reviewed_sentence_citations": [
            {
                "number": line.number,
                "text_sha256": line.text_sha256,
                "citations": [cite.model_dump(mode="json") for cite in line.citations],
                "knowledge_ids": line.knowledge_ids,
                "retained_fact_ids": line.retained,
                "origin": dict(origin),
            }
            for line in material.reviewed_sentences
        ],
    }
    if material.positive_labels is not None:
        result["attribution_heading"] = material.attribution_heading
        for line, trace in zip(
            material.reviewed_sentences,
            result["reviewed_sentence_citations"],
            strict=True,
        ):
            trace.update(
                positive_labels=line.positive_labels,
                contrast_labels=line.contrast_labels,
                changed_fact=line.changed_fact,
                parent_source_ids=line.parent_source_ids,
            )
            if line.proof is not None:
                trace["claim_proof_sha256"] = sha256(
                    line.proof.model_dump_json().encode()
                ).hexdigest()
    if material.proof is not None:
        result["claim_proof_sha256"] = sha256(
            material.proof.model_dump_json().encode()
        ).hexdigest()
    return result


def _material_citations(material: ApprovedMaterial) -> tuple[Citation, ...]:
    if material.natural_locator is not None:
        return (
            Citation(
                source_id=material.source_ids[0], locator=material.natural_locator
            ),
        )
    return tuple(
        cite for line in material.reviewed_sentences for cite in line.citations
    )


def _paired_examples(
    row: ApprovedMaterial, exclusions: list[dict[str, Any]]
) -> list[tuple[ReviewedSentence, ...]]:
    pairs: dict[tuple[str, str], list[ReviewedSentence]] = defaultdict(list)
    groups: list[tuple[ReviewedSentence, ...]] = []
    for line in row.reviewed_sentences:
        ambiguity = line.proof.ambiguity if line.proof else None
        if ambiguity is None:
            groups.append((line,))
        else:
            pairs[ambiguity.pair, ambiguity.question].append(line)
    for lines in pairs.values():
        evidence = [
            ambiguity
            for line in lines
            if line.proof and (ambiguity := line.proof.ambiguity) is not None
        ]
        if len(evidence) == 2:
            resolved, unresolved = sorted(
                evidence, key=lambda item: len(item.remaining)
            )
            if (
                len(resolved.remaining) == 1
                and set(resolved.remaining) < set(unresolved.remaining)
                and set(resolved.cues) != set(unresolved.cues)
                and set(lines[0].citations).intersection(lines[1].citations)
            ):
                groups.append(tuple(lines))
                continue
        exclusions.extend(
            {
                "layer": "synthetic",
                "lesson_id": row.id,
                "sentence": line.number,
                "reason": "missing_supported_observation_contrast",
            }
            for line in lines
        )
    return groups


def select_initial_lessons(
    candidates: Sequence[ApprovedMaterial], exclusions: list[dict[str, Any]]
) -> list[ApprovedMaterial]:
    """Count each standalone reviewed example against every knowledge family it uses."""
    ordered = sorted(
        (
            (row.id, group)
            for row in candidates
            for group in _paired_examples(row, exclusions)
        ),
        key=lambda entry: (
            all(line.changed_fact is None for line in entry[1]),
            entry[0],
            entry[1][0].number,
        ),
    )
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    included: dict[str, list[ReviewedSentence]] = defaultdict(list)
    for row_id, group in ordered:
        if any(not line.knowledge_ids or not line.parent_source_ids for line in group):
            raise ValueError(f"reviewed example lacks verified parents: {row_id}")
        families = Counter(key for line in group for key in set(line.knowledge_ids))
        digests = {line.text_sha256 for line in group}
        reason = None
        if len(digests) != len(group) or digests & seen:
            reason = "repeated_reviewed_example"
        elif len(counts.keys() | families.keys()) > _MAX_INITIAL_FAMILIES:
            reason = "synthetic_parent_family_limit"
        elif any(
            counts[key] + count > _MAX_INITIAL_EXAMPLES
            for key, count in families.items()
        ):
            reason = "synthetic_parent_example_limit"
        if reason:
            exclusions.extend(
                {
                    "layer": "synthetic",
                    "lesson_id": row_id,
                    "sentence": line.number,
                    "reason": reason,
                }
                for line in group
            )
            continue
        counts.update(families)
        seen.update(digests)
        included[row_id].extend(group)

    result = []
    for material in candidates:
        if material.id not in included:
            continue
        lesson = material.draft_lesson
        if lesson is None:
            raise ValueError(f"missing reviewed draft for {material.id}")
        selected = sorted(included[material.id], key=lambda line: line.number)
        result.append(
            replace(
                material,
                text=_render_lesson(lesson, [line.number for line in selected]),
                source_ids=tuple(
                    sorted({key for line in selected for key in line.parent_source_ids})
                ),
                knowledge_ids=tuple(
                    sorted({key for line in selected for key in line.knowledge_ids})
                ),
                retained=tuple(
                    sorted({key for line in selected for key in line.retained})
                ),
                reviewed_sentences=tuple(selected),
                positive_labels=tuple(
                    sorted(
                        {
                            label
                            for line in selected
                            for label in line.positive_labels or ()
                        }
                    )
                ),
            )
        )
    return result


def _legacy_mixtures(
    natural: list[MeasuredRow],
    synthetic: Sequence[MeasuredRow],
    exclusions: list[dict[str, Any]],
) -> dict[str, list[MeasuredRow]]:
    n_groups = {group for row in natural for group in row.groups}
    same_groups = []
    for measured in synthetic:
        if measured.groups <= n_groups:
            same_groups.append(measured)
        else:
            exclusions.append(
                {
                    "layer": "synthetic",
                    "row_id": measured.row.id,
                    "source_ids": measured.row.source_ids,
                    "reason": "parent_group_absent_from_natural_release",
                }
            )
    if {item.material.lesson_format for item in same_groups} != {
        "chapter",
        "faq",
        "comparison",
        "case_study",
    }:
        raise ValueError("approved synthetic pool is missing a teaching format")
    m_originals, m_synthetic = choose_mixture(
        [(next(iter(item.groups)), item.token_counts["M2"]) for item in natural],
        [
            (kind, item.token_counts["M2"])
            for item in same_groups
            if (kind := item.material.lesson_format) is not None
        ],
    )
    return {
        "N": natural,
        "M": [natural[index] for index in m_originals]
        + [same_groups[index] for index in m_synthetic],
    }


def _release_claim_audit(
    natural: Sequence[MeasuredRow],
    synthetic: Sequence[MeasuredRow],
    sources: Mapping[str, SourceRecord],
) -> dict[str, Any]:
    """Save individual gate evidence after source, split and evaluation checks."""
    natural_audits = {}
    for measured in natural:
        row = measured.row
        material = measured.material
        proof = material.proof
        source = sources[material.source_ids[0]]
        if proof is None or source.raw is None or row.split != "train":
            raise ValueError(f"missing full gate evidence for {row.id}")
        natural_audits[row.id] = {
            "content_sha256": row.content_hash,
            "locator": material.natural_locator,
            "excerpt_lines": material.excerpt_lines,
            "source_id": source.id,
            "raw_sha256": source.raw.content_hash,
            "gates": {
                "rights_provenance": "pass",
                "evaluation_exclusion": "pass",
                "split": "pass",
                "sport_edition": "pass",
                "source_support": "pass",
                "personal_information": "pass",
            },
            "proof": proof.model_dump(mode="json"),
        }
    lessons = {}
    for row in synthetic:
        proofs = {}
        for line in row.material.reviewed_sentences:
            if line.proof is None:
                raise ValueError(
                    f"missing revised sentence proof: {row.row.id}/{line.number}"
                )
            proofs[str(line.number)] = line.proof.model_dump(mode="json")
        lessons[row.row.id] = proofs
    return {"natural": natural_audits, "synthetic": lessons}


def publish_release(
    store: CorpusStore,
    batches: Sequence[str],
    cache: Path,
    evaluation: EvaluationIndex,
    *,
    collection_coverage: Sequence[dict[str, Any]],
    collection_selection: Mapping[str, Any] | None = None,
    allow_missing_reviews: bool = False,
) -> dict[str, str]:
    work = private_work_dir(store)
    visible = store.registry_dir.parent
    clean_path = visible / "clean-manifest.json"
    clean = load_json(clean_path)
    plan = load_json(work / "plan.json")
    source_first = "source_inventory" in plan
    revision = "revision" in plan
    if allow_missing_reviews and not source_first:
        raise ValueError(
            "releasing with unreviewed exclusions requires a source inventory"
        )
    unreviewed_batches = {
        batch
        for batch in batches
        if allow_missing_reviews
        and not (work / "runs" / validate_id(batch) / "review.json").is_file()
    }
    documents = {
        source_id: store.load_clean(source_id) for source_id in clean["clean_sources"]
    }
    passages = {
        (source_id, section.locator): section.text
        for source_id, document in documents.items()
        for section in document.sections
    }
    holdouts = [
        (document.language, text)
        for key, document in documents.items()
        if clean["assignments"][key]["split"] in {"dev", "test"}
        for text in (document.text, *(section.text for section in document.sections))
    ]
    screen = TrainingExclusion(evaluation, HoldoutIndex(holdouts))
    results = {
        batch: (
            _exclude_unreviewed_batch(work, batch)
            if batch in unreviewed_batches
            else load_reviewed_batch(work, batch, screen=screen)
        )
        for batch in batches
    }
    items = _indexed(
        (item for result in results.values() for item in result.items.values()),
        item_key,
    )
    if not items:
        raise ValueError("no verified train knowledge in the reviewed batches")
    # A semantic ID may be shared by supported translations within one sport
    # and rule scope. Different rules or sports require distinct identities.
    scoped_items: dict[str, KnowledgeItem] = {}
    for item in items.values():
        original = scoped_items.setdefault(item.id, item)
        if (original.sport, original.rule_version) != (item.sport, item.rule_version):
            raise ValueError(f"one knowledge ID crosses sports or editions: {item.id}")

    sources = store.sources()
    assignments = {
        key: SourceAssignment.model_validate(value)
        for key, value in clean["assignments"].items()
    }
    tokenizers = {model: BodyTokenizer(model, cache) for model in MODEL_SPECS}
    exclusions = [e for result in results.values() for e in result.exclusions]
    evidence = {
        key: result.evidence
        for key, result in results.items()
        if key not in unreviewed_batches
    }
    version = visible.name
    batch_origins = {key: _origin(value, version) for key, value in evidence.items()}
    item_origins = {
        key: batch_origins[batch]
        for batch, result in results.items()
        for key in result.items
    }
    material_origins = {
        material.id: batch_origins[batch]
        for batch, result in results.items()
        for material in (*result.natural, *result.synthetic)
    }
    ledger_path = work / "retention-ledger.json"
    ledger = (
        load_json(ledger_path) if source_first else retention_ledger(items.values())
    )
    if source_first and (
        ledger["schema_version"] != INVENTORY_SCHEMA or collection_selection is None
    ):
        raise ValueError(
            "source-first release requires the fixed inventory and collection selection"
        )
    if not source_first:
        with exclusive_file(work / "publish.lock"):
            publish_json(ledger_path, ledger)
    ledger_hash = file_hash(ledger_path)
    natural: list[MeasuredRow] = []
    synthetic: list[MeasuredRow] = []
    lessons = [material for result in results.values() for material in result.synthetic]
    if source_first:
        lessons = select_initial_lessons(lessons, exclusions)
    materials = [
        *[material for result in results.values() for material in result.natural],
        *lessons,
    ]
    if not all(
        evaluation.input_hashes.get(key) == clean["input_hashes"].get(key)
        for key in evaluation.input_hashes
    ):
        raise ValueError("evaluation assets changed since the clean split")
    hashes = set()
    blocked_rows = 0
    for material in materials:
        source = sources[material.source_ids[0]]
        language = material.anchor.language if material.anchor else source.language
        cited = (
            tuple(
                passages[_source_locator(cite)]
                for line in material.reviewed_sentences
                for cite in line.citations
            )
            if material.anchor
            else (passages[(source.id, material.natural_locator)],)
        )
        reason = screen.match(material.text, language, cited)
        blocked_rows += bool(reason)
        normalized_hash = sha256(normalize_text(material.text).encode()).hexdigest()
        if normalized_hash in hashes:
            reason = "repeated_normalized_text"
        if "lsu-intramural-tennis-2025" in material.source_ids and not all(
            term in material.text.casefold() for term in ("lsu", "2025", "intramural")
        ):
            reason = "competition_scope_missing_from_body"
        if reason:
            exclusions.append(
                {
                    "layer": "synthetic" if material.anchor else "natural",
                    "row_id": material.id,
                    "source_ids": material.source_ids,
                    "locator": material.natural_locator,
                    "reason": reason,
                }
            )
            continue
        row = _measure_row(
            material, sources, assignments, items, tokenizers, source_first=source_first
        )
        hashes.add(normalized_hash)
        (synthetic if material.anchor else natural).append(row)

    eligible = {}
    if source_first and collection_selection is not None:
        eligible = eligible_cell_locators(
            collection_coverage, collection_selection, sources
        )
    if any(len(item.groups) != 1 for item in natural):
        raise ValueError("one natural excerpt must belong to one source group")
    if not natural:
        raise ValueError(
            "no approved natural excerpts for the verified knowledge shard"
        )
    mixtures = (
        {"N": natural, **({"M": natural + synthetic} if synthetic else {})}
        if source_first
        else _legacy_mixtures(natural, synthetic, exclusions)
    )
    verified_ids = tuple(sorted(scoped_items))
    inputs = {
        **clean["input_hashes"],
        "clean-manifest.json": file_hash(clean_path),
        "curation-plan.json": file_hash(work / "plan.json"),
    }
    placed: dict[str, str] = {"clean-manifest.json": file_hash(clean_path)}
    if source_first:
        inputs["retention-ledger.json"] = ledger_hash
    with exclusive_file(work / "publish.lock"):
        publish_json(work / "exclusions.json", exclusions)
        if revision:
            publish_json(
                work / "claim-audit.json",
                _release_claim_audit(natural, synthetic, sources),
            )
        cost_path = visible / "cost-curation.json"
        publish_json(cost_path, cost_receipts(work, verified_ids))

        private = work.parent
        item_hashes = {}
        for key, item in sorted(items.items()):
            filename = key + ".json"
            target = private / "knowledge" / filename
            if (
                target.exists()
                and KnowledgeItem.model_validate_json(target.read_bytes()) != item
            ):
                raise ValueError(
                    f"existing knowledge item differs from reviewed evidence: {key}"
                )
            if not target.exists():
                store.save_knowledge(item)
            item_hashes[filename] = file_hash(target)
        knowledge_path = visible / "knowledge-manifest.json"
        publish_json(
            knowledge_path,
            {
                "schema_version": "domain_corpus.knowledge.v1",
                "version": version,
                "input_hashes": inputs,
                "review": evidence,
                "item_origins": item_origins,
                "retention_ledger_sha256": ledger_hash,
                "item_files_sha256": item_hashes,
                "verified_knowledge_ids": verified_ids,
                "knowledge_locations": {
                    key: [cite.model_dump() for cite in item.citations]
                    for key, item in sorted(items.items())
                },
                **(
                    {
                        "source_inventory": inventory_summary(ledger),
                        "retained_facts_by_item": {
                            key: retained
                            for result in results.values()
                            for key, retained in result.item_retention.items()
                        },
                    }
                    if source_first
                    else {}
                ),
                "held_edition_cells": [
                    {
                        "sport": cell["sport"],
                        "cell": cell["cell"],
                        "sources": cell["edition_unconfirmed_sources"],
                    }
                    for cell in collection_coverage
                    if cell["status"] == "edition_unconfirmed"
                ],
                "insufficient_input_cells": [
                    {
                        "sport": cell["sport"],
                        "cell": cell["cell"],
                        "source_groups": cell["source_groups"],
                        "required_source_count": cell["minimum_independent_sources"],
                    }
                    for cell in collection_coverage
                    if cell["status"] == "insufficient"
                ],
                "held_or_excluded_knowledge": sum(
                    e["layer"] == "knowledge" for e in exclusions
                ),
                "private_exclusions_sha256": file_hash(work / "exclusions.json"),
                "cost_sha256": file_hash(cost_path),
            },
        )
        placed[knowledge_path.name] = file_hash(knowledge_path)

        layer_paths: list[Path] = []
        if source_first:
            for filename, rows in (
                ("n-train.jsonl", natural),
                ("synthetic-train.jsonl", synthetic),
            ):
                if rows:
                    layer_paths.append(
                        _write_shard_once(
                            store,
                            filename,
                            sorted(rows, key=lambda item: item.row.id),
                            assignments,
                            row_schema=TrainingRow,
                        )
                    )
            admission = write_training_manifest(
                store,
                (path.name for path in layer_paths),
                assignments,
                {
                    "retention-ledger": ledger_hash,
                    "knowledge-manifest": placed[knowledge_path.name],
                    "exclusions": file_hash(work / "exclusions.json"),
                    **(
                        {"claim-audit": file_hash(work / "claim-audit.json")}
                        if revision
                        else {}
                    ),
                    **{
                        f"review-{batch}": entry["review_sha256"]
                        for batch, entry in evidence.items()
                    },
                },
            )
            placed[admission.name] = file_hash(admission)

        natural_groups = {group for row in natural for group in row.groups}
        for name, rows in mixtures.items():
            rows.sort(key=lambda item: item.row.id)
            if source_first:
                paths = layer_paths if name == "M" else layer_paths[:1]
                shard_ref = {"shards": {path.name: file_hash(path) for path in paths}}
            else:
                if {group for row in rows for group in row.groups} != natural_groups:
                    raise ValueError(
                        f"{name} does not retain the same train source groups"
                    )
                shard = _write_shard_once(
                    store, f"{name.lower()}-train.jsonl", rows, assignments
                )
                paths = [shard]
                shard_ref = {"shard": {"name": shard.name, "sha256": file_hash(shard)}}
            meta = visible / f"{name.lower()}-manifest.json"
            totals = _totals(rows)
            source_totals = {
                data_type: _totals(
                    [row for row in rows if row.row.data_type == data_type]
                )
                for data_type in ("natural", "synthetic")
            }
            provenance = {
                row.row.id: _row_provenance(row, material_origins[row.row.id])
                for row in rows
            }
            retention = retention_counts(ledger, (row.row for row in rows), provenance)
            coverage = _coverage(rows, retention)
            if source_first and collection_selection is not None:
                coverage["required_cells"] = source_floor_report(
                    collection_coverage,
                    collection_selection,
                    eligible,
                    (
                        cite
                        for row in rows
                        for cite in _material_citations(row.material)
                    ),
                )
            publish_json(
                meta,
                {
                    "schema_version": "domain_corpus.mixture.v2"
                    if source_first
                    else "domain_corpus.mixture.v1",
                    "version": version,
                    "mixture": name,
                    "split": "train",
                    "input_hashes": inputs
                    | {knowledge_path.name: placed[knowledge_path.name]},
                    **shard_ref,
                    "tokenizers": {
                        key: value.evidence for key, value in tokenizers.items()
                    },
                    "totals": totals,
                    "by_data_type": source_totals,
                    "synthetic_token_share": {
                        key: {
                            "numerator": source_totals["synthetic"]["body_tokens"][key],
                            "denominator": count,
                            "fraction": source_totals["synthetic"]["body_tokens"][key]
                            / count,
                        }
                        for key, count in totals["body_tokens"].items()
                    },
                    "coverage": coverage,
                    "retention_ledger_sha256": ledger_hash,
                    "row_provenance": provenance,
                },
            )
            if recompute_retention(ledger_path, paths, meta) != retention:
                raise ValueError(f"saved retention disagrees with the {name} release")
            placed[meta.name] = file_hash(meta)

        training = visible / (
            "release-manifest.json" if source_first else "training-manifest.json"
        )
        publish_json(
            training,
            {
                "schema_version": "domain_corpus.release.v2"
                if source_first
                else "domain_corpus.training.v1",
                "version": version,
                "input_version": clean["input_version"],
                "input_hashes": inputs,
                "manifest_sha256": placed.copy(),
                "reference_clean_files_sha256": {
                    key: file_hash(private / "clean" / f"{key}.json")
                    for key in clean["clean_sources"]
                },
                "approval": {
                    "draft_sentences": sum(
                        result.draft_sentences for result in results.values()
                    ),
                    "independently_approved_sentences": sum(
                        result.approved_sentences for result in results.values()
                    ),
                    "exclusion_counts": dict(Counter(e["layer"] for e in exclusions)),
                    **(
                        {
                            "exclusion_reasons_by_layer": {
                                layer: dict(
                                    Counter(
                                        e["reason"]
                                        for e in exclusions
                                        if e["layer"] == layer
                                    )
                                )
                                for layer in ("knowledge", "natural", "synthetic")
                            },
                            "unreviewed_batches": sorted(unreviewed_batches),
                        }
                        if source_first
                        else {}
                    ),
                },
                **(
                    {
                        "source_groups_by_mixture": {
                            name: sorted(
                                {group for row in rows for group in row.groups}
                            )
                            for name, rows in mixtures.items()
                        },
                        "synthetic_family_examples": dict(
                            Counter(
                                knowledge_id
                                for row in synthetic
                                for line in row.material.reviewed_sentences
                                for knowledge_id in line.knowledge_ids
                            )
                        ),
                    }
                    if source_first
                    else {"same_train_source_groups": sorted(natural_groups)}
                ),
                "evaluation_gate": {
                    "release_texts_screened": len(materials),
                    "row_matches": blocked_rows,
                    "holdout_documents": sum(
                        assignment.split in {"dev", "test"}
                        for key, assignment in assignments.items()
                        if key in documents
                    ),
                    "gt_exact_strings": len(evaluation.texts),
                    "exclusion_reasons": dict(
                        Counter(
                            entry["reason"]
                            for entry in exclusions
                            if entry["reason"].startswith(("holdout_", "evaluation_"))
                        )
                    ),
                },
                "release_policy": "private_internal_training_only",
                "dependency_versions": {
                    name: package_version(name)
                    for name in (
                        "beautifulsoup4",
                        "numpy",
                        "pypdf",
                        "pydantic",
                        "pyarrow",
                        "tokenizers",
                    )
                },
            },
        )
        placed[training.name] = file_hash(training)
    return placed
