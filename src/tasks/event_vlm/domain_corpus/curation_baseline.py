"""Remeasure an earlier release with the current source-fact denominator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import load_json, read_jsonl

from .curation_jobs import private_work_dir, publish_json, read_draft, run_batches
from .curation_records import Lesson, RetentionReview, read_worker_output
from .evaluation_exclusion import file_hash
from .retention import FACT_FIELDS
from .schemas import Citation, TrainingRowV1
from .source_inventory import contains
from .store import CorpusStore, validate_id


def _checked_json(path: Path, digest: str) -> dict[str, Any]:
    if file_hash(path) != digest:
        raise ValueError(f"different baseline evidence: {path.name}")
    result: dict[str, Any] = load_json(path)
    return result


def _lessons(root: Path, history: Mapping[str, Any]) -> dict[str, dict[str, Lesson]]:
    lessons: dict[str, dict[str, Lesson]] = {}
    for batch, origin in history.items():
        version = validate_id(origin["predecessor_version"])
        work = root / ".private" / version / "curation"
        base = work / "runs" / validate_id(batch)
        pointer = load_json(base / "author.json")
        path = base / validate_id(pointer["directory"]) / "final.md"
        if (
            file_hash(path) != origin["draft_sha256"]
            or load_json(path.parent / "result.json")["run_id"]
            != origin["author_run_id"]
        ):
            raise ValueError("baseline sentence draft changed after publication")
        lessons[origin["author_run_id"]] = {
            lesson.id: lesson for lesson in read_draft(path).lessons
        }
    return lessons


def _natural_facts(
    row: TrainingRowV1,
    trace: Mapping[str, Any],
    store: CorpusStore,
    ledger: Mapping[str, Any],
) -> set[str]:
    source, locator = trace["source_ids"][0], trace["locator"]
    part = ledger["sections"].get(source, {}).get(locator)
    if part is None or not part["facts"]:
        return set()
    section = next(
        section
        for section in store.load_clean(source).sections
        if section.locator == locator
    )
    if sha256(section.text.encode()).hexdigest() != part["text_sha256"]:
        raise ValueError(f"baseline source passages differ: {source} {locator}")
    lines = section.text.splitlines()
    start, end = trace["excerpt_lines"] or (1, len(lines))
    expected = "\n".join(lines[start - 1 : end]).strip()
    if heading := trace.get("attribution_heading"):
        expected = f"{heading}\n\n{expected}"
    if row.text != expected:
        raise ValueError(f"baseline excerpt differs from clean text: {row.id}")
    return {
        key
        for key in part["facts"]
        if (span := ledger["facts"][key]["explicit"]) is not None
        and contains((start, end), span)
        and contains((start, end), ledger["facts"][key]["trigger"])
    }


def _sentence_inputs(
    row: TrainingRowV1,
    lines: Sequence[dict[str, Any]],
    lessons: Mapping[str, Mapping[str, Lesson]],
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    result = {}
    for line in lines:
        sentence = lessons[line["origin"]["author_run_id"]][row.id].sentences[
            line["number"] - 1
        ]
        body = (sentence.cue + "\n" if sentence.cue else "") + sentence.text
        citations = tuple(Citation.model_validate(value) for value in line["citations"])
        if (
            sha256(body.encode()).hexdigest() != line["text_sha256"]
            or citations != sentence.citations
        ):
            raise ValueError(
                f"baseline sentence provenance differs: {row.id}/{line['number']}"
            )
        result[f"{row.id}/{line['number']}"] = {
            "text": body,
            "facts": {
                key: ledger["facts"][key]["statement"]
                for cite in citations
                for key in ledger["sections"]
                .get(cite.source_id, {})
                .get(cite.locator, {})
                .get("facts", ())
            },
        }
    return result


def measure_baseline_retention(
    project: Path,
    store: CorpusStore,
    ledger: Mapping[str, Any],
    baseline: str,
    pins: Mapping[str, str],
    reservation: Mapping[str, int],
    *,
    parallel: int,
    retry: bool,
) -> dict[str, Any]:
    work = private_work_dir(store)
    root = work.parents[2]
    baseline = validate_id(baseline)
    if pins.keys() != {
        "clean-manifest.json",
        "knowledge-manifest.json",
        "training-manifest.json",
        "n-manifest.json",
        "m-manifest.json",
    }:
        raise ValueError("baseline measurement requires five pinned release manifests")
    old = CorpusStore(baseline, root=root)
    visible = root / baseline
    manifests = {
        filename: _checked_json(visible / filename, digest)
        for filename, digest in pins.items()
    }
    knowledge = manifests["knowledge-manifest.json"]
    histories = {
        key: info | {"predecessor_version": info.get("predecessor_version", baseline)}
        for key, info in knowledge["review"].items()
    }
    lessons = _lessons(root, histories)
    synthetic: dict[str, Any] = {}
    kept: dict[str, set[str]] = {}
    ledger_hash = file_hash(work / "retention-ledger.json")
    for name in ("N", "M"):
        manifest = manifests[f"{name.lower()}-manifest.json"]
        shard = old.training_dir / validate_id(manifest["shard"]["name"])
        if file_hash(shard) != manifest["shard"]["sha256"]:
            raise ValueError(f"baseline {name} shard does not match its manifest")
        kept[name] = set()
        for data in read_jsonl(shard):
            row = TrainingRowV1.model_validate(data)
            trace = manifest["row_provenance"][row.id]
            if (
                row.quality_status != "approved"
                or row.content_hash != trace["content_hash"]
            ):
                raise ValueError(f"baseline row differs from trace: {row.id}")
            if row.data_type == "natural":
                kept[name].update(_natural_facts(row, trace, old, ledger))
            elif name == "M":
                synthetic.update(
                    _sentence_inputs(
                        row, trace["reviewed_sentence_citations"], lessons, ledger
                    )
                )
            else:
                raise ValueError("baseline N shard must contain only natural rows")

    batches = []
    keys = sorted(key for key, value in synthetic.items() if value["facts"])
    for number, start in enumerate(range(0, len(keys), 30), 1):
        batch = f"baseline-{number}"
        batches.append(batch)
        publish_json(
            work / f"baseline-{batch}.json",
            {
                "retention_ledger_sha256": ledger_hash,
                "baseline_pins": pins,
                "sentences": {key: synthetic[key] for key in keys[start : start + 30]},
            },
        )
    run_batches(
        project,
        work,
        batches,
        parallel=parallel,
        retry=retry,
        reservations={"baseline": reservation},
        roles=("baseline",),
    )
    worker_evidence = {}
    for batch in batches:
        base = work / "runs" / batch
        pointer = load_json(base / "baseline.json")
        path = base / validate_id(pointer["directory"]) / "final.md"
        if (
            file_hash(path) != pointer["sha256"]
            or file_hash(work / f"baseline-{batch}.json") != pointer["packet_sha256"]
        ):
            raise ValueError(f"baseline assessment changed: {batch}")
        worker_evidence[batch] = pointer
        review = read_worker_output(path, RetentionReview)
        kept["M"].update(
            key for keys in review.retained_by_sentence.values() for key in keys
        )
    return {
        "baseline": baseline,
        "manifest_sha256": pins,
        "retention_ledger_sha256": ledger_hash,
        "worker_evidence": worker_evidence,
        "synthetic_sentences_assessed": len(keys),
        "scope": "Baseline natural lines with explicit anchored spans and per-sentence synthetic retention assessment",
        "mixtures": {
            mixture: {
                field: {
                    "numerator": sum(
                        ledger["facts"][key]["field"] == field for key in values
                    ),
                    "denominator": sum(
                        entry["field"] == field for entry in ledger["facts"].values()
                    ),
                }
                for field in FACT_FIELDS
            }
            for mixture, values in kept.items()
        },
    }
