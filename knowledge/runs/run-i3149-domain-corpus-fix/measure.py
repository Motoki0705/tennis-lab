"""Count candidate decisions and compare the two fixed corpus releases."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.domain_corpus.curation_baseline import (
    _lessons,
    _natural_facts,
    _sentence_inputs,
)
from src.tasks.event_vlm.domain_corpus.curation_jobs import read_draft
from src.tasks.event_vlm.domain_corpus.curation_records import Review
from src.tasks.event_vlm.domain_corpus.curation_release import (
    BodyTokenizer,
    _item_claim_text,
    _load_packet,
    _load_review_records,
    item_key,
)
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.schemas import TrainingManifest, TrainingRowV1
from src.tasks.event_vlm.domain_corpus.source_inventory import known_review_facts
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.utils.io import load_json, read_jsonl


def baseline_retention(
    old: CorpusStore, ledger: Mapping[str, Any], mixture: str
) -> dict[str, Any]:
    private = old.training_dir.parent
    source_review = private / "review-round-1"
    adjudication = source_review / "adjudication-round1-verified.json"
    known = known_review_facts(adjudication, ledger["review_reference_sha256"])
    lookup = {
        (f["source_id"], f["locator"], f["field"], f["statement"]): key
        for key, f in known.items()
    }
    ids = {
        key: fact_id
        for fact_id, item in ledger["facts"].items()
        for key in item["known"]
    }
    sample_path = source_review / "samples.json"
    if (
        file_hash(sample_path)
        != "b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81"
    ):
        raise ValueError("round 1 sample manifest changed")
    samples = load_json(sample_path)
    case_path = source_review / "case-packets.json"
    if file_hash(case_path) != samples["case_packets_sha256"]:
        raise ValueError("round 1 case packet changed")
    cases = load_json(case_path)["cases"]
    manifest = load_json(old.registry_dir.parent / f"{mixture}-manifest.json")
    shard = old.training_dir / manifest["shard"]["name"]
    if file_hash(shard) != manifest["shard"]["sha256"]:
        raise ValueError("baseline shard differs from its manifest")
    history = _lessons(
        old.registry_dir.parent.parent,
        load_json(old.registry_dir.parent / "knowledge-manifest.json")["review"],
    )
    kept: set[str] = set()
    bodies: set[str] = set()
    for value in read_jsonl(shard):
        row = TrainingRowV1.model_validate(value)
        trace = manifest["row_provenance"][row.id]
        if row.data_type == "natural":
            kept.update(_natural_facts(row, trace, old, ledger))
        else:
            bodies.update(
                entry["text"]
                for entry in _sentence_inputs(
                    row, trace["reviewed_sentence_citations"], history, ledger
                ).values()
            )
    seen = set()
    for decision in load_json(adjudication)["decisions"]:
        vote = decision["vote"]
        case = cases[vote["id"]]
        if case["kind"] != "synthetic" or case["text"] not in bodies:
            continue
        seen.add(case["text"])
        for fact in vote["source_facts"]:
            if fact["retained"] == "pass":
                cite = fact["citation"]
                kept.add(
                    ids[
                        lookup[
                            (
                                cite["source_id"],
                                cite["locator"],
                                fact["kind"],
                                fact["statement"],
                            )
                        ]
                    ]
                )
    return {
        "counts": dict(Counter(ledger["facts"][key]["field"] for key in kept)),
        "matched_reviewed_synthetic_sentences": len(seen),
        "synthetic_sentences": len(bodies),
    }


def candidate_decisions(store: CorpusStore, tokenizer: BodyTokenizer) -> dict[str, Any]:
    visible = store.registry_dir.parent
    work = store.training_dir.parent / "curation"
    knowledge = load_json(visible / "knowledge-manifest.json")
    layout = load_json(visible / "release-manifest.json")
    natural = load_json(visible / "n-manifest.json")["row_provenance"]
    mixed = (
        load_json(visible / "m-manifest.json")["row_provenance"]
        if "m-manifest.json" in layout["manifest_sha256"]
        else {}
    )
    accepted = {
        "knowledge": {
            filename.removesuffix(".json")
            for filename in knowledge["item_files_sha256"]
        },
        "natural": {
            (entry["source_ids"][0], entry["locator"]) for entry in natural.values()
        },
        "synthetic": {
            (key, line["number"])
            for key, entry in mixed.items()
            for line in entry["reviewed_sentence_citations"]
        },
    }
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(dict)

    def count(
        layer: str, key: Any, text: str, *, reviewed: bool, held: bool = False
    ) -> None:
        if key in accepted[layer]:
            if not reviewed:
                raise ValueError(f"unreviewed candidate in release: {layer} {key}")
            status = "admitted"
        elif held:
            status = "held_at_input"
        else:
            status = "rejected" if reviewed else "unreviewed"
        stats = counters[layer].setdefault(status, Counter())
        stats["count"] += 1
        stats["qwen_body_tokens"] += len(
            tokenizer.tokenizer.encode(text, add_special_tokens=False).ids
        )

    for batch in load_json(work / "plan.json")["batches"]:
        base = work / "runs" / batch
        if (base / "review.json").is_file():
            packet, draft, review, _ = _load_review_records(work, batch)
        else:
            author = load_json(base / "author.json")
            path = base / author["directory"] / "final.md"
            if file_hash(path) != author["sha256"]:
                raise ValueError("unreviewed draft changed")
            packet = _load_packet(work, work / f"packet-{batch}.json")
            draft = read_draft(path)
            review = Review(items=(), sections=(), sentences=())
        items = {check.key for check in review.items}
        sentences = {(check.lesson_id, check.number) for check in review.sentences}
        sections = {
            (check.source_id, check.locator): check for check in review.sections
        }
        for item in draft.items:
            key = item_key(item)
            count("knowledge", key, _item_claim_text(item), reviewed=key in items)
        for lesson in draft.lessons:
            for number, sentence in enumerate(lesson.sentences, 1):
                key = (lesson.id, number)
                text = (
                    f"{sentence.cue}\n{sentence.text}"
                    if sentence.cue
                    else sentence.text
                )
                count("synthetic", key, text, reviewed=key in sentences)
        for source_id, source in packet["train_sources"].items():
            for locator, section in source["sections"].items():
                key = (source_id, locator)
                check = sections.get(key)
                text = section["text"]
                if check and check.lines:
                    first, last = check.lines
                    text = "\n".join(text.splitlines()[first - 1 : last])
                count("natural", key, text, reviewed=key in sections)
            if source["held_rule_locators"]:
                for section in store.load_clean(source_id).sections:
                    if section.locator in source["held_rule_locators"]:
                        count(
                            "natural",
                            (source_id, section.locator),
                            section.text,
                            reviewed=False,
                            held=True,
                        )
    return counters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-cache", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/tennis_domain_corpus"))
    args = parser.parse_args()
    old = CorpusStore("curated-3146-v2-r1", root=args.root)
    new = CorpusStore("curated-3149-r1", root=args.root)
    pins = load_json(Path(__file__).with_name("baseline-pins.json"))
    if any(
        file_hash(old.registry_dir.parent / name) != digest
        for name, digest in pins.items()
    ):
        raise ValueError("baseline manifests changed")
    visible = new.registry_dir.parent
    pins = load_json(Path(__file__).with_name("manifest-pins.json"))
    if any(file_hash(visible / name) != digest for name, digest in pins.items()):
        raise ValueError("fixed release manifests changed")
    release = load_json(visible / "release-manifest.json")
    for name, digest in release["manifest_sha256"].items():
        if file_hash(visible / name) != digest:
            raise ValueError(f"release manifest changed: {name}")
    training = TrainingManifest.model_validate_json(
        (visible / "training-manifest.json").read_bytes()
    )
    for name, shard in training.shards.items():
        if file_hash(new.training_dir / name) != shard.sha256:
            raise ValueError(f"training shard changed: {name}")
    ledger_path = new.training_dir.parent / "curation/retention-ledger.json"
    if file_hash(ledger_path) != training.audit_artifacts_sha256["retention-ledger"]:
        raise ValueError("release source inventory changed")
    ledger = load_json(ledger_path)
    print(
        json.dumps(
            {
                "baseline_retention": {
                    name: baseline_retention(old, ledger, name) for name in ("n", "m")
                },
                "candidate_decisions": candidate_decisions(
                    new, BodyTokenizer("M2", args.hub_cache)
                ),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
