"""Inventory decision-relevant facts in train sources before writing lessons."""

from __future__ import annotations

import subprocess
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from src.utils.io import load_json

from .curation_records import read_worker_output
from .evaluation_exclusion import file_hash
from .schemas import CorpusRecord, Identifier, NonEmpty
from .store import CorpusStore

INVENTORY_SCHEMA = "domain_corpus.retention.v2"
LineSpan = tuple[int, int]
FactField = Literal["conditions", "exceptions"]


class SourceFact(CorpusRecord):
    field: FactField
    statement: NonEmpty
    trigger: LineSpan
    explicit: LineSpan | None
    context: tuple[NonEmpty, ...] = ()
    known: tuple[Identifier, ...] = ()


class BlockedPassage(CorpusRecord):
    lines: LineSpan
    reason: NonEmpty


class SectionInventory(CorpusRecord):
    source_id: Identifier
    locator: NonEmpty
    facts: tuple[SourceFact, ...]
    unchecked: tuple[NonEmpty, ...] = ()
    blocked: tuple[BlockedPassage, ...] = ()
    study_roles: tuple[Literal["methods", "results"], ...] = ()


class SourceInventory(CorpusRecord):
    sections: tuple[SectionInventory, ...]


def known_review_facts(path: Path, expected_sha256: str) -> dict[str, Any]:
    if file_hash(path) != expected_sha256:
        raise ValueError("known source facts do not match the fixed review")
    unique = {
        (
            fact["citation"]["source_id"],
            fact["citation"]["locator"],
            fact["kind"],
            fact["statement"],
        )
        for decision in load_json(path)["decisions"]
        for fact in decision["vote"]["source_facts"]
    }
    return {
        f"known-{index:03d}": {
            "source_id": source_id,
            "locator": locator,
            "field": field,
            "statement": statement,
        }
        for index, (source_id, locator, field, statement) in enumerate(
            sorted(unique), 1
        )
    }


def _in_text(span: LineSpan, line_count: int) -> bool:
    return 1 <= span[0] <= span[1] <= line_count


def _intersects(left: LineSpan, right: LineSpan) -> bool:
    return max(left[0], right[0]) <= min(left[1], right[1])


def contains(outer: LineSpan, inner: LineSpan) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def excerpt_requirements(
    section: Mapping[str, Any], lines: LineSpan
) -> tuple[set[str], str | None]:
    inventory = section["inventory"]
    if any(_intersects(lines, block["lines"]) for block in inventory["blocked"]):
        return set(), "excerpt_intersects_unsupported_source_claim"
    needed = {
        key
        for key, fact in inventory["facts"].items()
        if fact["trigger"] is not None and _intersects(lines, fact["trigger"])
    }
    for key in needed:
        span = inventory["facts"][key]["explicit"]
        if span is None or not contains(lines, span):
            return needed, "excerpt_omits_source_condition_or_exception"
    return needed, None


def excerpt_options(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Propose maximal spans that meet the mechanical source-fact constraints."""
    result = {}
    for source_id, source in packet["train_sources"].items():
        locators = {}
        for locator, section in source["sections"].items():
            count = len(section["text"].splitlines())
            spans = []
            longest_end = 0
            for start in range(1, count + 1):
                for end in range(count, max(start - 1, longest_end), -1):
                    required, failure = excerpt_requirements(section, (start, end))
                    if failure is None:
                        spans.append(
                            {"lines": [start, end], "required_facts": sorted(required)}
                        )
                        longest_end = end
                        break
            locators[locator] = spans
        result[source_id] = locators
    return result


def inventory_entries(
    packet: Mapping[str, Any], output: SourceInventory
) -> tuple[dict[str, Any], dict[str, Any]]:
    sources = packet["train_sources"]
    expected = {
        (source_id, locator)
        for source_id, source in sources.items()
        for locator in source["sections"]
    }
    known = packet["known_source_facts"]
    checked: set[str] = set()
    parts: dict[str, dict[str, Any]] = {}
    facts = {}
    inventory = {(part.source_id, part.locator): part for part in output.sections}
    if inventory.keys() != expected or len(inventory) != len(output.sections):
        raise ValueError(
            f"inventory section mismatch: missing={sorted(expected - inventory.keys())}, "
            f"unexpected={sorted(inventory.keys() - expected)}"
        )
    for (source_id, locator), part in sorted(inventory.items()):
        source = sources[source_id]
        text = source["sections"][locator]["text"]
        text_sha256 = sha256(text.encode()).hexdigest()
        line_count = len(text.splitlines())
        if any(not _in_text(block.lines, line_count) for block in part.blocked):
            raise ValueError(f"blocked span outside source text: {source_id} {locator}")
        if part.study_roles and source["source_kind"] != "research":
            raise ValueError(f"nonresearch source has study roles: {source_id}")
        part_ids = []
        for fact in part.facts:
            if not _in_text(fact.trigger, line_count) or (
                fact.explicit is not None and not _in_text(fact.explicit, line_count)
            ):
                raise ValueError(
                    f"fact span outside source text: {source_id} {locator}"
                )
            for key in fact.known:
                entry = known.get(key)
                if (
                    key in checked
                    or entry is None
                    or (entry["source_id"], entry["locator"], entry["field"])
                    != (source_id, locator, fact.field)
                ):
                    raise ValueError(f"inventory misplaced or duplicated {key}")
                checked.add(key)
            statement_sha256 = sha256(fact.statement.encode()).hexdigest()
            identity = sha256(
                f"{source_id}\0{locator}\0{fact.field}\0{statement_sha256}".encode()
            ).hexdigest()[:16]
            fact_id = f"fact-{identity}"
            if fact_id in facts:
                raise ValueError(
                    f"duplicate condition or exception: {source_id} {locator}"
                )
            facts[fact_id] = fact.model_dump(mode="json") | {
                "statement_sha256": statement_sha256,
                "citations": [{"source_id": source_id, "locator": locator}],
            }
            part_ids.append(fact_id)
        parts.setdefault(source_id, {})[locator] = {
            "text_sha256": text_sha256,
            "facts": sorted(part_ids),
            "unchecked": list(part.unchecked),
            "blocked": [block.model_dump(mode="json") for block in part.blocked],
            "study_roles": sorted(set(part.study_roles)),
        }
    if missing := known.keys() - checked:
        raise ValueError(
            f"inventory omitted {len(missing)} known facts: {sorted(missing)}"
        )
    return parts, facts


def inventory_ledger(
    inventories: Mapping[str, tuple[Path, Path]], known_sha256: str | None
) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    facts: dict[str, Any] = {}
    receipts = {}
    for batch, (packet_path, output_path) in sorted(inventories.items()):
        packet = load_json(packet_path)
        output = read_worker_output(output_path, SourceInventory)
        parts, entries = inventory_entries(packet, output)
        if sections.keys() & parts.keys() or facts.keys() & entries.keys():
            raise ValueError("a train source was inventoried twice")
        sections.update(parts)
        facts.update(entries)
        receipts[batch] = {
            "packet_sha256": file_hash(packet_path),
            "inventory_sha256": file_hash(output_path),
            "receipt_sha256": file_hash(output_path.parent / "result.json"),
        }
    return {
        "schema_version": INVENTORY_SCHEMA,
        "coverage": "decision-relevant conditions and exceptions in selected train source passages",
        "review_reference_sha256": known_sha256,
        "known_facts_accounted_for": sum(len(fact["known"]) for fact in facts.values()),
        "unverified_source_locator_count": sum(
            bool(part["unchecked"])
            for source in sections.values()
            for part in source.values()
        ),
        "inventory_receipts": receipts,
        "sections": sections,
        "facts": facts,
    }


def freeze_originals(
    store: CorpusStore, packet: Mapping[str, Any], destination: Path
) -> None:
    """Provide the audited train originals and nearby PDF pages without network I/O."""
    destination.mkdir()
    for source_id, source in packet["train_sources"].items():
        record = store.source(source_id)
        assert record.raw is not None
        if record.raw.media_type == "text/html":
            (destination / f"{source_id}.html").write_bytes(store.read_raw(source_id))
            continue
        path = destination / f"{source_id}.pdf"
        path.write_bytes(store.read_raw(source_id))
        wanted = {int(locator.removeprefix("#page=")) for locator in source["sections"]}
        nearby = {
            near for page in wanted for near in (page - 1, page, page + 1) if near > 0
        }
        for page in sorted(nearby):
            result = subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "-singlefile",
                    "-jpeg",
                    "-scale-to",
                    "1500",
                    str(path),
                    str(destination / f"{source_id}-page-{page}"),
                ],
                capture_output=True,
                check=False,
            )
            # An adjacent page beyond the end of the document does not exist.
            if result.returncode and (
                page in wanted or b"Wrong page range" not in result.stderr
            ):
                raise RuntimeError(
                    f"could not render {source_id} page {page}: {result.stderr.decode(errors='replace')}"
                )


def inventory_summary(ledger: Mapping[str, Any]) -> dict[str, Any]:
    parts = [part for source in ledger["sections"].values() for part in source.values()]
    return {
        "train_locators": len(parts),
        "known_facts_accounted_for": ledger["known_facts_accounted_for"],
        "unverified_source_locator_count": ledger["unverified_source_locator_count"],
        "facts": dict(Counter(fact["field"] for fact in ledger["facts"].values())),
    }
