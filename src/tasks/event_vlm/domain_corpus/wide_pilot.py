"""Prepare a private, measurable wide-text population before group audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import load_json
from src.utils.paths import PROJECT_ROOT

from .curation_jobs import publish_json
from .curation_release import BodyTokenizer
from .dedup import DEFAULT_PROFILES, HoldoutIndex, UnitRef, scan_duplicates
from .evaluation_exclusion import (
    EvaluationIndex,
    file_hash,
    load_meiji_evaluation,
    with_sft_evaluation,
)
from .schemas import (
    CleanDocument,
    CleanSection,
    Language,
    SourceAssignment,
    Split,
    TrainingRow,
)
from .store import CorpusStore, exclusive_file, validate_id
from .wide_inputs import WideSource, existing_sources, pmc_sources, wiki_sources
from .wide_screen import DEFAULT_SETTINGS, Selection, screen_section
from .wide_supply import DISK_LIMIT

SPLIT_SEED = "3275-wide-text-split-v1"
TRAIN_TOKEN_LIMIT = 400_000
_CORRECTIONS = {"correction", "retraction", "expression-of-concern"}


def assign_groups(
    sources: Sequence[WideSource], inherited: Mapping[str, Split]
) -> tuple[dict[str, SourceAssignment], frozenset[str]]:
    """Combine verified source identities before assigning provisional splits."""
    parent = {source.group: source.group for source in sources}

    def root(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    aliases: dict[str, str] = {}
    for source in sources:
        raw = source.record.raw
        if raw is None:
            raise ValueError(f"source lacks raw evidence: {source.record.id}")
        for name in (*source.aliases, f"raw:{raw.content_hash}"):
            established = aliases.setdefault(name, source.group)
            parent[root(source.group)] = root(established)

    components: dict[str, list[str]] = defaultdict(list)
    for group in parent:
        components[root(group)].append(group)
    by_group = {}
    conflicted = set()
    for groups in components.values():
        anchored = sorted(group for group in groups if group in inherited)
        splittings = {inherited[group] for group in anchored}
        if len(splittings) > 1:
            conflicted.update(groups)
            continue
        group = anchored[0] if anchored else min(groups)
        bucket = (
            int.from_bytes(sha256(f"{SPLIT_SEED}\0{group}".encode()).digest(), "big")
            % 20
        )
        split: Split = (
            splittings.pop()
            if splittings
            else "dev"
            if bucket == 0
            else "test"
            if bucket == 1
            else "train"
        )
        for original in groups:
            by_group[original] = SourceAssignment(group_id=group, split=split)
    return (
        {
            source.record.id: by_group[source.group]
            for source in sources
            if source.group in by_group
        },
        frozenset(source.record.id for source in sources if source.group in conflicted),
    )


def _wide_document(
    source: WideSource, sections: Iterable[CleanSection]
) -> CleanDocument:
    kept = tuple(sections)
    record = source.record
    raw = record.raw
    assert raw is not None
    return CleanDocument(
        source_id=record.id,
        raw_hash=raw.content_hash,
        content_hash=sha256(
            "\n\n".join(section.text for section in kept).encode()
        ).hexdigest(),
        language=record.language,
        sport=record.sport,
        edition=record.edition,
        effective_year=record.effective_year,
        extractor=f"wide_text/v1:{source.route}",
        sections=kept,
    )


def _selection(
    source: WideSource, evaluation: EvaluationIndex, blocked_split: bool
) -> list[Selection]:
    record = source.record
    matches = evaluation.text_matches([section.text for section in source.sections])
    block = (
        "evaluation_asset_provenance"
        if evaluation.blocked_source(record)
        else "conflicting_source_split"
        if blocked_split
        else "paper_correction_or_retraction"
        if source.detail.get("article_type") in _CORRECTIONS
        else None
    )
    title = " ".join(
        (
            record.title,
            *(
                str(cat).replace("_", " ")
                for cat in source.detail.get("categories", ())
            ),
        )
    )
    decisions = []
    for index, section in enumerate(source.sections):
        result = screen_section(
            section.text,
            declared_language=record.language,
            declared_sport=source.sport_hint,
            title=title,
            heading=section.heading,
            version=record.edition,
            additional_risks=section.extraction_risks,
        )
        if reason := block or matches.get(index):
            result = replace(result, disposition="excluded", reason=reason)
        elif section.locator in source.known_held:
            result = replace(
                result, disposition="held", reason="prior_review_rule_version_unknown"
            )
        decisions.append(result)
    return decisions


def _priority(
    source: WideSource, assignments: Mapping[str, SourceAssignment]
) -> tuple[int, int, str]:
    return (
        int(assignments[source.record.id].split == "train"),
        int(source.route != "existing"),
        source.record.id,
    )


def deduplicate_candidates(
    sources: Sequence[WideSource],
    assignments: Mapping[str, SourceAssignment],
    decisions: dict[UnitRef, Selection],
) -> list[dict[str, Any]]:
    # Grouping uses actual original identities. Text similarity alone is
    # evidence for holding the overlapping candidate, with both locators retained.
    docs = []
    by_source = {source.record.id: source for source in sources}
    for source in sources:
        sections = [
            CleanSection(locator=section.locator, text=section.text)
            for section in source.sections
            if decisions[UnitRef(source.record.id, section.locator)].disposition
            == "candidate"
        ]
        if sections:
            docs.append(_wide_document(source, sections))
    records = []
    for scope, report in (
        ("document", scan_duplicates(docs)),
        ("section", scan_duplicates(docs, scope="section")),
    ):
        for match in (*report.exact, *report.review):
            first, second = sorted(
                (match.left, match.right),
                key=lambda unit: (
                    *_priority(by_source[unit.source_id], assignments),
                    unit.locator or "",
                ),
            )
            # A long correspondence or MinHash similarity leaves the comparison
            # evidence available for review, including scope and edition differences.
            right = by_source[second.source_id]
            for section in right.sections:
                if second.locator is not None and section.locator != second.locator:
                    continue
                key = UnitRef(second.source_id, section.locator)
                if decisions[key].disposition == "candidate":
                    exact = match.method in {"raw_exact", "text_exact"}
                    decisions[key] = replace(
                        decisions[key],
                        disposition="excluded" if exact else "held",
                        reason="exact_duplicate" if exact else "near_duplicate_review",
                    )
            records.append(
                {
                    "scope": scope,
                    "method": match.method,
                    "similarity": match.similarity,
                    "reference": asdict(first),
                    "overlap": asdict(second),
                }
            )
    return records


def _section_id(source: str, locator: str) -> str:
    return f"{source}-{sha256(locator.encode()).hexdigest()[:16]}"


def _statistics(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], set[str]] = defaultdict(set)
    tokens: Counter[tuple[str, ...]] = Counter()
    sections: Counter[tuple[str, ...]] = Counter()
    fields = ("route", "sport", "language", "topic", "disposition", "reason", "split")
    for row in rows:
        key = tuple(row[field] or "unassigned" for field in fields)
        groups[key].add(row["group_id"])
        tokens[key] += row["tokens"] or 0
        sections[key] += 1
    return [
        dict(
            zip(fields, key, strict=True),
            groups=len(groups[key]),
            sections=sections[key],
            tokens=tokens[key],
        )
        for key in sorted(sections)
    ]


def _hold_above_budget(rows: list[dict[str, Any]], limit: int) -> set[str]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["disposition"] == "candidate" and row["split"] == "train":
            groups[row["group_id"]].append(row)
    weights = {
        group: sum(item["tokens"] for item in members)
        for group, members in groups.items()
    }
    if sum(weights.values()) <= limit:
        return set()
    strata = {
        group: {(row["sport"], row["language"]) for row in members}
        for group, members in groups.items()
    }
    counts = Counter(stratum for group in strata.values() for stratum in group)
    order = sorted(
        groups,
        key=lambda group: (
            min(counts[stratum] for stratum in strata[group]),
            sha256(f"3275-wide-text-limit-v1\0{group}".encode()).digest(),
        ),
    )
    held = set()
    for group in order:
        if weights[group] <= limit:
            limit -= weights[group]
        else:
            for row in groups[group]:
                row.update(disposition="held", reason="pilot_token_budget")
                held.add(row["id"])
    return held


def prepare_population(
    store: CorpusStore,
    sources: Sequence[WideSource],
    evaluation: EvaluationIndex,
    count: BodyTokenizer,
    inherited: Mapping[str, Split],
    evidence: dict[str, Any],
    *,
    stage: str,
) -> dict[str, Any]:
    if len({source.record.id for source in sources}) != len(sources):
        raise ValueError("repeated wide-text source identity")
    assignments, conflicts = assign_groups(sources, inherited)
    decisions = {}
    all_sections = {}
    holdout: list[tuple[Language, str]] = []
    for source in sources:
        source_id = source.record.id
        for section, result in zip(
            source.sections,
            _selection(source, evaluation, source_id in conflicts),
            strict=True,
        ):
            key = UnitRef(source_id, section.locator)
            if key in decisions:
                raise ValueError(f"repeated source locator: {key}")
            decisions[key] = result
            all_sections[key] = section
            if source.group in inherited and inherited[source.group] != "train":
                holdout.append((source.record.language, section.text))
    holdout_index = HoldoutIndex(holdout)
    for key, decision in decisions.items():
        assignment = assignments.get(key.source_id)
        if (
            decision.disposition != "candidate"
            or assignment is None
            or assignment.split != "train"
        ):
            continue
        assert decision.language is not None
        match = holdout_index.unsupported_overlap(
            all_sections[key].text, decision.language, ()
        )
        if match:
            decisions[key] = replace(decision, disposition="excluded", reason=match)
    overlaps = deduplicate_candidates(sources, assignments, decisions)

    root = store.request_state_dir.parent / store.registry_dir.parent.name
    output = root / validate_id(stage)
    output.mkdir(mode=0o700, exist_ok=True)
    if output.is_symlink() or output.stat().st_mode & 0o077:
        raise ValueError("population directory must be owner-only")
    rows = []
    private_text = {}
    originals = {}
    training = []
    metadata = {}
    for source in sources:
        record = source.record
        source_id = record.id
        assignment = assignments.get(source_id)
        raw = record.raw
        assert raw is not None
        metadata[source_id] = {
            "record": record.model_dump(mode="json"),
            "route": source.route,
            "original_group": source.group,
            "aliases": source.aliases,
            "evidence": source.detail,
        }
        for section in source.sections:
            result = decisions[UnitRef(source_id, section.locator)]
            try:
                tokens = count(section.text)
            except ValueError:
                tokens = None
                if result.disposition == "candidate":
                    result = replace(
                        result, disposition="held", reason="tokenizer_control_or_empty"
                    )
            section_id = _section_id(source_id, section.locator)
            detail = {
                "id": section_id,
                "source_id": source_id,
                "locator": section.locator,
                "heading": section.heading,
                "route": source.route,
                "declared_language": record.language,
                "declared_sport": record.sport,
                "group_id": assignment.group_id if assignment else source.group,
                "split": assignment.split if assignment else None,
                "text_sha256": sha256(section.text.encode()).hexdigest(),
                "tokens": tokens,
                **asdict(result),
            }
            if section_id in private_text:
                raise ValueError(f"repeated sample ID: {section_id}")
            rows.append(detail)
            private_text[section_id] = section.text
            originals[section_id] = section.original
            if result.disposition == "candidate":
                assert (
                    result.language is not None
                    and result.sport is not None
                    and assignment is not None
                )
                row = TrainingRow(
                    id=section_id,
                    text=section.text,
                    source_ids=(source_id,),
                    sport=result.sport,
                    language=result.language,
                    topic_path=(
                        "wide_text",
                        result.topic,
                        section.heading or record.title,
                    ),
                    data_type="natural",
                    license=record.license or "article_30_4_internal",
                    quality_status="pending",
                    content_hash=detail["text_sha256"],
                    split=assignment.split,
                    admission_layer="wide_text",
                    audit_level="group_sampled",
                )
                training.append(row.model_dump(mode="json"))

    held_for_budget = _hold_above_budget(rows, TRAIN_TOKEN_LIMIT)
    training = [row for row in training if row["id"] not in held_for_budget]
    total = sum(
        item["tokens"]
        for item in rows
        if item["tokens"] is not None
        and item["disposition"] == "candidate"
        and item["split"] == "train"
    )
    needed_bytes = sum(len(text.encode()) for text in private_text.values()) * 4
    needed_bytes += sum(len(text.encode()) * 2 for text in originals.values() if text)
    needed_bytes += sum(len(source.raw) for source in sources) + 2 * 1024**2
    present_bytes = sum(
        path.stat().st_size for path in root.rglob("*") if path.is_file()
    )
    if present_bytes + needed_bytes > DISK_LIMIT:
        raise ValueError("disk budget reached before saving corpus population")
    candidate_ids = {row["source_ids"][0] for row in training}
    for source in sources:
        if source.record.id in candidate_ids:
            store.save_source(source.record, payload=source.raw)
    # These are audit inputs, so even the proposed rows remain private and pending.
    parts = {
        "section-text.json": private_text,
        "section-original.json": originals,
        "pending-rows.json": training,
        "source-evidence.json": metadata,
        "overlaps.json": overlaps,
    }
    for name, content in parts.items():
        publish_json(output / name, content)
    report: dict[str, Any] = {
        "stage": stage,
        "schema_version": "domain_corpus.wide_pilot.v1",
        "evidence": evidence
        | {"evaluation": evaluation.input_hashes, "tokenizer": count.evidence},
        "evaluation_counts": {
            "clips": len(evaluation.clip_ids),
            "assets": len(evaluation.asset_hashes),
            "gt_annotations": evaluation.gt_annotations,
            "teacher_files": evaluation.teacher_files,
            "reference_segments": len(evaluation.texts),
            "prior_holdout_sections": len(holdout),
            "sft_evaluation_examples": evaluation.sft_evaluation_examples,
        },
        "settings": DEFAULT_SETTINGS.manifest(),
        "dedup": {
            language: asdict(profile) for language, profile in DEFAULT_PROFILES.items()
        },
        "split": {"seed": SPLIT_SEED, "inherited": inherited},
        "assignments": {
            key: value.model_dump(mode="json") for key, value in assignments.items()
        },
        "sections": rows,
        "counts": _statistics(rows),
        "candidate_train_tokens": total,
        "candidate_train_limit": TRAIN_TOKEN_LIMIT,
        "budget_held_sections": len(held_for_budget),
        "empty_extractions": sorted(
            source.record.id for source in sources if not source.sections
        ),
        "artifact_sha256": {name: file_hash(output / name) for name in parts},
    }
    publish_json(output / "population.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--hub-cache", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--pmc-manifest-sha256", required=True)
    parser.add_argument("--wiki-ja-manifest-sha256")
    parser.add_argument("--wiki-en-manifest-sha256")
    args = parser.parse_args()
    config = load_json(args.inputs)
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    lang_manifests: dict[Language, str | None] = {
        "ja": args.wiki_ja_manifest_sha256,
        "en": args.wiki_en_manifest_sha256,
    }
    with exclusive_file(root / "locks" / f"{validate_id(args.stage)}.lock"):
        previous = config["collection"]
        existing, blocked, hashes = existing_sources(
            store.registry_dir.parent.parent,
            previous["version"],
            previous["selection_sha256"],
            previous["manifest_sha256"],
        )
        sources = [*existing, *pmc_sources(root, args.pmc_manifest_sha256)]
        for language, digest in lang_manifests.items():
            if digest is not None:
                sources.extend(wiki_sources(root, language, digest))
        pinned = config["meiji"]
        evaluation = load_meiji_evaluation(
            PROJECT_ROOT / pinned["manifest"],
            [PROJECT_ROOT / dirname for dirname in pinned["gt_dirs"]],
            [PROJECT_ROOT / name for name in pinned["teacher_files"]],
        )
        sft = config["known_sft_evaluation"]
        evaluation = with_sft_evaluation(
            evaluation,
            PROJECT_ROOT / sft["manifest"],
            manifest_sha256=sft["manifest_sha256"],
            checksums_sha256=sft["sha256sums_sha256"],
        )
        reference = config["previous_holdout_groups"]
        inherited: dict[str, Split] = {source.group: "train" for source in existing}
        inherited.update({name: "dev" for name in reference["dev"]})
        inherited.update({name: "test" for name in reference["test"]})
        if set(reference["dev"]) & set(reference["test"]):
            parser.error("previous dev and test groups overlap")
        result = prepare_population(
            store,
            sources,
            evaluation,
            BodyTokenizer("M2", args.hub_cache),
            inherited,
            {
                "config_sha256": file_hash(args.inputs),
                "collection": hashes,
                "collection_not_selected": blocked,
                "pmc_manifest_sha256": args.pmc_manifest_sha256,
                "wikimedia_manifest_sha256": lang_manifests,
            },
            stage=args.stage,
        )
    path = root / args.stage / "population.json"
    print(
        f"{result['candidate_train_tokens']} candidate train tokens; SHA-256 {file_hash(path)}"
    )


if __name__ == "__main__":
    main()
