"""Reuse a pinned release and its independently checked source facts for revision."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import load_json

from .curation_jobs import private_work_dir, publish_json
from .curation_records import Draft
from .curation_release import _load_review_records, item_key
from .evaluation_exclusion import file_hash
from .source_inventory import INVENTORY_SCHEMA, inventory_summary
from .store import CorpusStore, validate_id


def extend_source_inventory(
    existing: Mapping[str, Any], adjudication: Mapping[str, Any]
) -> dict[str, Any]:
    """Register missing source facts in their own locator and condition/exception field."""
    if existing["schema_version"] != INVENTORY_SCHEMA:
        raise ValueError("revision requires a source-first inventory")
    sections = deepcopy(existing["sections"])
    facts = deepcopy(existing["facts"])
    occurrences: Counter[str] = Counter()
    for decision in adjudication["decisions"]:
        vote = decision["vote"]
        for fact, match in zip(
            vote["source_facts"], decision["ledger_checks"], strict=True
        ):
            citation, kind, statement = (
                fact[key] for key in ("citation", "kind", "statement")
            )
            source, locator = citation["source_id"], citation["locator"]
            if kind not in {"conditions", "exceptions"} or locator not in sections.get(
                source, {}
            ):
                raise ValueError(
                    f"review fact lies outside the pinned train inventory: {source} {locator}"
                )
            converted = sections[source][locator]
            if match["status"] == "present":
                if not match["ids"] or any(
                    key not in converted["facts"]
                    or facts[key]["field"] != kind
                    or citation not in facts[key]["citations"]
                    for key in match["ids"]
                ):
                    raise ValueError(
                        "the prior review points to a different locator or fact field"
                    )
                continue
            if match["status"] != "absent":
                raise ValueError(f"unexpected source fact status: {match['status']}")
            occurrences[kind] += 1
            statement_hash = sha256(statement.encode()).hexdigest()
            identity = sha256(
                f"{source}\0{locator}\0{kind}\0{statement_hash}".encode()
            ).hexdigest()[:16]
            key = f"fact-{identity}"
            if key not in facts:
                converted["facts"] = sorted([*converted["facts"], key])
                facts[key] = {
                    "field": kind,
                    "statement": statement,
                    "statement_sha256": statement_hash,
                    "citations": [citation],
                    "trigger": None,
                    "explicit": None,
                    "context": [],
                    "known": [],
                    "requires_span_check": True,
                }
            elif facts[key]["field"] != kind or citation not in facts[key]["citations"]:
                raise ValueError("source fact identity collision")
    return dict(existing) | {
        "sections": sections,
        "facts": facts,
        "reregistered_review_occurrences": dict(occurrences),
        "additional_facts": len(facts) - len(existing["facts"]),
    }


def _previous_material(
    draft: Draft, released_items: set[str], published_sentences: Mapping[str, set[int]]
) -> dict[str, Any]:
    return {
        "items": [
            item.model_dump(mode="json")
            for item in draft.items
            if item_key(item) in released_items
        ],
        "lessons": [
            {
                "id": lesson.id,
                "kind": lesson.kind,
                "anchor_id": lesson.anchor_id,
                "language": lesson.language,
                "sentences": [
                    {"previous_number": number, **sentence.model_dump(mode="json")}
                    for number, sentence in enumerate(lesson.sentences, 1)
                    if number in published_sentences[lesson.id]
                ],
            }
            for lesson in draft.lessons
            if lesson.id in published_sentences
        ],
    }


def prepare_revision(
    store: CorpusStore, plan: Mapping[str, Any], evidence_dir: Path, v4_rules: Path
) -> None:
    work = private_work_dir(store)
    spec = plan["revision"]
    root = store.registry_dir.parent.parent
    old = CorpusStore(validate_id(spec["version"]), root=root)
    old_visible = old.registry_dir.parent
    if old_visible == store.registry_dir.parent:
        raise ValueError("a revision must have its own version")
    for name, digest in spec["manifest_sha256"].items():
        if file_hash(old_visible / validate_id(name)) != digest:
            raise ValueError(f"prior release manifest changed: {name}")
    for name, digest in spec["evidence_sha256"].items():
        if file_hash(evidence_dir / validate_id(name)) != digest:
            raise ValueError(f"prior review evidence changed: {name}")
    if file_hash(v4_rules) != spec["v4_reference_sha256"]:
        raise ValueError("V4 event reference changed")
    v4 = v4_rules.read_text().partition("\n## 1. ")[2].partition("\n## 2. ")[0]
    if not v4:
        raise ValueError(
            "could not isolate the V4 definitions from evaluation examples"
        )
    publish_json(work / "v4-rules.json", "## 1. " + v4)
    old_work = private_work_dir(old)
    old_ledger = old_work / "retention-ledger.json"
    knowledge = load_json(old_visible / "knowledge-manifest.json")
    if file_hash(old_ledger) != knowledge["retention_ledger_sha256"]:
        raise ValueError("prior release source inventory changed")
    ledger = extend_source_inventory(
        load_json(old_ledger), load_json(evidence_dir / "adjudication-round2.json")
    ) | {"revision_evidence_sha256": spec["evidence_sha256"]}
    ledger_path = work / "retention-ledger.json"
    publish_json(ledger_path, ledger)
    publish_json(
        work / "inventory-complete.json",
        inventory_summary(ledger) | {"retention_ledger_sha256": file_hash(ledger_path)},
    )

    natural = load_json(old_visible / "n-manifest.json")["row_provenance"]
    mixed = load_json(old_visible / "m-manifest.json")["row_provenance"]
    released_items = {
        name.removesuffix(".json") for name in knowledge["item_files_sha256"]
    }
    published_sentences = {
        row_id: {line["number"] for line in trace["reviewed_sentence_citations"]}
        for row_id, trace in mixed.items()
        if trace["reviewed_sentence_citations"]
    }
    missing = [
        entry["baseline"]
        for entry in load_json(evidence_dir / "samples.json")["fixed"]
        if entry["alignment"] == "missing"
    ]
    for name, config in plan["batches"].items():
        batch = validate_id(name)
        _, draft, _, _ = _load_review_records(old_work, batch)
        source_ids = set(config["source_ids"])
        lost = {
            (citation["source_id"], citation["locator"])
            for entry in missing
            for citation in entry["citations"]
            if citation["source_id"] in source_ids
        }
        for cell in load_json(evidence_dir / "coverage-loss-sources.json").values():
            lost.update(
                (entry["source_id"], entry["locator"])
                for entry in cell["lost_group_locators"]
                if entry["source_id"] in source_ids
            )
        publish_json(
            work / f"revision-{batch}.json",
            _previous_material(draft, released_items, published_sentences)
            | {
                "prior_natural_spans": [
                    {
                        "source_id": trace["source_ids"][0],
                        "locator": trace["locator"],
                        "lines": trace["excerpt_lines"],
                    }
                    for trace in natural.values()
                    if trace["source_ids"][0] in source_ids
                ],
                "inspect_for_recovery": [
                    {"source_id": source, "locator": locator}
                    for source, locator in sorted(lost)
                ],
            },
        )
