"""Freeze collection inputs, citable clean documents and source-group splits."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

from src.utils.io import json_value, load_json, write_json_atomic

from .dedup import DEFAULT_PROFILES, UnitRef, scan_duplicates
from .evaluation_exclusion import EvaluationIndex, file_hash
from .extract import EXTRACTOR_VERSION, extract, normalize_text
from .schemas import CleanDocument, CleanSection, SourceAssignment, SourceRecord, Split
from .store import CorpusStore, exclusive_file, validate_id

_PDF_RUNNING_HEADER = re.compile(
    r"--部活動指導の手引き--|[\w .]+, et al\./ JPES \d+ \(\d+\)(?: \(\d{4}\))?"
)


@dataclass(frozen=True)
class Collection:
    store: CorpusStore
    selection: dict[str, Any]
    sources: dict[str, SourceRecord]
    hashes: dict[str, str]
    ocr_content_hashes: dict[str, str]
    extraction_file_hashes: dict[str, str]


def load_collection(
    store: CorpusStore, expected_selection: str, expected_manifest: str
) -> Collection:
    visible = store.registry_dir.parent
    selection_path = visible / "collection-selection.json"
    if file_hash(selection_path) != expected_selection:
        raise ValueError("collection selection does not match the pinned SHA-256")
    manifest_path = visible / "collection-manifest.json"
    manifest_digest = file_hash(manifest_path)
    if manifest_digest != expected_manifest:
        raise ValueError("collection manifest does not match the pinned SHA-256")
    manifest = load_json(manifest_path)
    if manifest["version"] != visible.name:
        raise ValueError("collection manifest version differs from its directory")
    hashes = {
        name: file_hash(visible / name)
        for name in (
            "collection-selection.json",
            "collection-dedup.json",
            "collection-coverage-review.json",
            "collection-audit.json",
        )
    }
    revision_file = "collection-review-delta.json"
    if revision_file in manifest["stable_metadata_sha256"]:
        hashes[revision_file] = file_hash(visible / revision_file)
    if any(
        manifest["stable_metadata_sha256"].get(name) != digest
        for name, digest in hashes.items()
    ):
        raise ValueError("collection metadata does not match its manifest")
    sources = store.sources()
    registry_hashes = {
        path.stem: file_hash(path) for path in sorted(store.registry_dir.glob("*.json"))
    }
    if registry_hashes != manifest["registry_sha256"]:
        raise ValueError("collection source registry changed")
    selection = load_json(selection_path)
    if selection.keys() != sources.keys():
        raise ValueError("collection selection and registry IDs differ")
    ocr_content_hashes = {}
    for name, digest in manifest["stable_metadata_sha256"].items():
        if name.endswith("-ocr.json"):
            path = visible / name
            if file_hash(path) != digest:
                raise ValueError(f"collection OCR evidence changed: {name}")
            receipt = load_json(path)
            ocr_content_hashes[receipt["raw_sha256"]] = receipt["normalized_sha256"]
    hashes["collection-manifest.json"] = manifest_digest
    return Collection(
        store,
        selection,
        sources,
        hashes,
        ocr_content_hashes,
        manifest.get("clean_sha256", {}),
    )


def section_document(
    document: CleanDocument, sections: Iterable[CleanSection]
) -> CleanDocument:
    kept = tuple(sections)
    digest = sha256("\n\n".join(section.text for section in kept).encode()).hexdigest()
    result: CleanDocument = CleanDocument.model_validate(
        document.model_dump() | {"sections": kept, "content_hash": digest}
    )
    return result


def clean_selection(
    collection: Collection, source_id: str
) -> tuple[CleanDocument, dict[str, Any]]:
    store, source = collection.store, collection.sources[source_id]
    selected = collection.selection[source_id]["sections"]
    if source.raw is None or source.status != "acquired":
        raise ValueError(f"selected source is not acquired: {source_id}")
    if collection.extraction_file_hashes:
        visible = store.registry_dir.parent
        extraction = (
            visible.parent / ".private" / visible.name / "clean" / f"{source_id}.json"
        )
        if file_hash(extraction) != collection.extraction_file_hashes.get(source_id):
            raise ValueError(f"selected extraction file changed: {source_id}")
    pinned = store.load_clean(source_id)
    if pinned.raw_hash != source.raw.content_hash or (
        pinned.sport,
        pinned.language,
        pinned.edition,
        pinned.effective_year,
    ) != (source.sport, source.language, source.edition, source.effective_year):
        raise ValueError(f"selected extraction has different provenance: {source_id}")
    standard = f"{source.raw.media_type}@{EXTRACTOR_VERSION}"
    settings = pinned.extractor
    if settings == standard or (
        source.raw.media_type == "text/html"
        and settings.startswith(standard + " selector=")
    ):
        selector = settings.partition(" selector=")[2] or None
        document = extract(store, source_id, html_selector=selector, persist=False)
        if document != pinned:
            raise ValueError(
                f"raw re-extraction differs from collection snapshot: {source_id}"
            )
    elif source.raw.media_type == "application/pdf" and settings.startswith(
        standard + " + tesseract "
    ):
        if collection.ocr_content_hashes.get(pinned.raw_hash) != pinned.content_hash:
            raise ValueError(
                f"selected OCR does not match its pinned receipt: {source_id}"
            )
        store.read_raw(source_id)
        document = pinned
    else:
        raise ValueError(
            f"unrecognized extraction settings for {source_id}: {settings}"
        )

    sections = [section for section in document.sections if section.locator in selected]
    if {section.locator for section in sections} != set(selected):
        raise ValueError(f"selected locator missing from extraction: {source_id}")
    lines = Counter(
        line for section in sections for line in set(section.text.splitlines())
    )
    removable = {
        line
        for line, count in lines.items()
        if count > 1
        and source.raw.media_type == "application/pdf"
        and _PDF_RUNNING_HEADER.fullmatch(line)
    }
    normalized = [
        CleanSection(
            locator=section.locator,
            text=normalize_text(
                "\n".join(
                    line for line in section.text.splitlines() if line not in removable
                )
            ),
        )
        for section in sections
    ]
    return section_document(document, normalized), {
        "raw_sha256": document.raw_hash,
        "collection_clean_sha256": document.content_hash,
        "extractor": settings,
        "selected_sections": len(sections),
        "boilerplate_lines_removed": sum(lines[line] for line in removable),
        "removed_line_sha256": sorted(
            sha256(line.encode()).hexdigest() for line in removable
        ),
    }


def assign_sources(
    collection: Collection,
    dev_groups: set[str],
    test_groups: set[str],
    blocked: set[str],
) -> dict[str, SourceAssignment]:
    groups = {
        source_id: row["group_id"]
        for source_id, row in collection.selection.items()
        if collection.sources[source_id].status == "acquired"
    }
    if dev_groups & test_groups or not (dev_groups | test_groups) <= set(
        groups.values()
    ):
        raise ValueError("holdout source groups must be known and disjoint")
    assignments: dict[str, SourceAssignment] = {}
    visiting: set[str] = set()

    def resolve(source_id: str) -> SourceAssignment | None:
        if source_id in blocked or source_id not in groups:
            return None
        if source_id in assignments:
            return assignments[source_id]
        if source_id in visiting:
            raise ValueError(f"cycle in collection provenance: {source_id}")
        visiting.add(source_id)
        group = groups[source_id]
        split: Split = (
            "dev"
            if group in dev_groups
            else "test"
            if group in test_groups
            else "train"
        )
        assignment = SourceAssignment(group_id=group, split=split)
        for ancestor in collection.sources[source_id].parent_source_ids:
            if resolve(ancestor) != assignment:
                blocked.add(source_id)
        visiting.remove(source_id)
        if source_id in blocked:
            return None
        assignments[source_id] = assignment
        return assignment

    for source_id in sorted(groups):
        resolve(source_id)
    return assignments


def review_duplicates(
    documents: Iterable[CleanDocument],
    assignments: Mapping[str, SourceAssignment],
    confirmed: Mapping[UnitRef, UnitRef] | None = None,
) -> tuple[dict[str, CleanDocument], dict[str, Any]]:
    docs = tuple(documents)
    full = scan_duplicates(docs)
    sections = scan_duplicates(docs, scope="section", confirmed=confirmed)
    for report in (full, sections):
        for match in (*report.exact, *report.review):
            if assignments[match.left.source_id] != assignments[match.right.source_id]:
                raise ValueError(
                    f"review cross-group overlap before assigning splits: {match.left} / {match.right}"
                )
    kept = set(sections.representatives)
    result = {}
    for document in docs:
        survivors = [
            section
            for section in document.sections
            if UnitRef(document.source_id, section.locator) in kept
        ]
        if survivors:
            result[document.source_id] = section_document(document, survivors)
    return result, {
        "profiles": {
            lang: asdict(profile) for lang, profile in DEFAULT_PROFILES.items()
        },
        "document": asdict(full),
        "section": asdict(sections),
        "direct_confirmed": [
            {"removed": asdict(key), "kept": asdict(value)}
            for key, value in (confirmed or {}).items()
        ],
    }


def calibrate_duplicates() -> list[dict[str, Any]]:
    """Exercise the production settings against copy and meaning-changing controls."""
    bases = {
        "en": (
            "Under the published conditions for a standard outdoor tennis match, "
            "on the first attempt during the point, Rule 19 of the 2025 edition "
            "does not permit a second bounce. Observe the sequence of contacts and "
            "the court lines in relation to the positions of the players. Wait for "
            "the receiver to be ready before beginning the next service motion.",
            ("19", "20"),
            ("2025", "2026"),
            ("does not permit", "does permit"),
        ),
        "ja": (
            "この大会方式では、ポイントが始まる前にサーバーとレシーバーの位置を確認する。"
            "2025年版の第19条は、ラリー中に球が二度バウンドすることを認めない。"
            "カメラの映像から球の着地点、ラケットの向き、ネットの向こう側に移動した時刻を順番に調べる。"
            "球が遮蔽された場合は前後の軌道だけで打球の種類を確定せず、別の視点で確認する。"
            "次のサービス動作が始まる前に、受け手が準備を終えていることも確かめる。",
            ("19", "20"),
            ("2025", "2026"),
            ("認めない", "認める"),
        ),
    }
    results = []
    for language, (body, *edits) in bases.items():
        section = CleanSection(locator="section:1", text=body)
        first = CleanDocument(
            source_id="reference",
            raw_hash="0" * 64,
            content_hash=sha256(body.encode()).hexdigest(),
            language=language,
            sport="tennis",
            edition="2025",
            effective_year=2025,
            extractor="calibration",
            sections=(section,),
        )
        cases = [
            ("copy", "  " + body.replace(" ", "  ") + "\n", "2025"),
            ("rule_number", body.replace(*edits[0]), "2025"),
            ("edition", body.replace(*edits[1]), "2026"),
            ("negation", body.replace(*edits[2]), "2025"),
        ]
        for name, variant, edition in cases:
            text = normalize_text(variant)
            second = section_document(
                first, (CleanSection(locator="section:1", text=text),)
            )
            second = second.model_copy(
                update={
                    "source_id": "variant",
                    "raw_hash": "1" * 64,
                    "edition": edition,
                    "effective_year": int(edition),
                }
            )
            report = scan_duplicates((first, second), scope="section")
            match = (
                (report.exact + report.review)[0]
                if report.exact or report.review
                else None
            )
            results.append(
                {
                    "language": language,
                    "case": name,
                    "same_meaning": name == "copy",
                    "match": asdict(match) if match else None,
                    "automatically_removed": len(report.representatives) == 1,
                }
            )
    return results


def prepare_clean(
    collection: Collection,
    version: str,
    evaluation: EvaluationIndex,
    *,
    dev_groups: set[str],
    test_groups: set[str],
    family_review: dict[str, Any],
) -> CorpusStore:
    """Build only from the pinned input, and publish the clean manifest last."""
    version = validate_id(version)
    visible_input = collection.store.registry_dir.parent
    root = visible_input.parent
    if version == visible_input.name:
        raise ValueError("curation output must be a different version from collection")
    if (
        family_review["collection_dedup_sha256"]
        != collection.hashes["collection-dedup.json"]
    ):
        raise ValueError(
            "source-family review refers to a different deduplication result"
        )
    if family_review.get("review_delta_sha256") != collection.hashes.get(
        "collection-review-delta.json"
    ):
        raise ValueError(
            "source-family review refers to a different collection revision"
        )

    extracted = {}
    evidence = {}
    blocked = {
        source_id
        for source_id, source in collection.sources.items()
        if evaluation.blocked_source(source)
    }
    sections: list[tuple[str, CleanSection]] = []
    for source_id, entry in collection.selection.items():
        if entry["sections"] and source_id not in blocked:
            extracted[source_id], evidence[source_id] = clean_selection(
                collection, source_id
            )
            sections.extend(
                (source_id, section) for section in extracted[source_id].sections
            )
    text_matches = evaluation.text_matches(
        [section.text for _, section in sections],
        min_exact_chars=32,
    )
    blocked.update(sections[idx][0] for idx in text_matches)
    assignments = assign_sources(collection, dev_groups, test_groups, blocked)
    confirmed = {
        UnitRef(**pair["removed"]): UnitRef(**pair["kept"])
        for pair in family_review.get("confirmed_near_sections", ())
    }
    reviewed, dedup = review_duplicates(
        (doc for key, doc in extracted.items() if key in assignments),
        assignments,
        confirmed,
    )
    inputs = {
        **collection.hashes,
        **evaluation.input_hashes,
        "selected_extraction_sha256": {
            key: entry["collection_clean_sha256"] for key, entry in evidence.items()
        },
    }
    visible = root / version
    expected = {
        "schema_version": "domain_corpus.clean.v1",
        "version": version,
        "input_version": visible_input.name,
        "input_hashes": inputs,
        "assignments": {
            key: value.model_dump(mode="json") for key, value in assignments.items()
        },
        "group_audit": family_review,
        "evaluation_exclusion": {
            "clip_count": len(evaluation.clip_ids),
            "asset_hash_count": len(evaluation.asset_hashes),
            "gt_annotation_count": evaluation.gt_annotations,
            "teacher_file_count": evaluation.teacher_files,
            "reference_text_count": len(evaluation.texts),
            "quarantined_sources": sorted(blocked),
            "text_matches": [
                {
                    "source_id": sections[idx][0],
                    "locator": sections[idx][1].locator,
                    "reason": reason,
                }
                for idx, reason in text_matches.items()
            ],
        },
        "dedup": dedup,
        "calibration": calibrate_duplicates(),
        "clean_sources": {
            key: evidence[key]
            | {
                "content_sha256": doc.content_hash,
                "retained_sections": len(doc.sections),
            }
            for key, doc in reviewed.items()
        },
    }
    if (
        load_collection(
            collection.store,
            collection.hashes["collection-selection.json"],
            collection.hashes["collection-manifest.json"],
        ).hashes
        != collection.hashes
    ):
        raise ValueError("collection changed during curation")
    with exclusive_file(root / ".private" / (version + ".curation.lock")):
        output = CorpusStore(version, root=root, create=not visible.exists())
        target = output.registry_dir.parent / "clean-manifest.json"
        if target.exists() and load_json(target) != json_value(expected):
            raise ValueError("curation version is pinned to different clean inputs")
        for key in assignments:
            record = collection.sources[key]
            output.save_source(record, payload=collection.store.read_raw(key))
        for document in reviewed.values():
            output.save_clean(document)
        if not target.exists():
            write_json_atomic(target, expected)
    return output
