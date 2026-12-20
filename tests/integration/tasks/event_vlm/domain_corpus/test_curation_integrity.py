from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.retention import (
    recompute_retention,
    retention_ledger,
)
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    KnowledgeItem,
    TrainingRowV1,
)
from src.utils.io import load_json, write_json_atomic


def test_saved_shard_manifest_and_ledger_reproduce_retention(tmp_path: Path) -> None:
    citation = Citation(source_id="guide", locator="section:2")
    item = KnowledgeItem(
        id="volley",
        sport="tennis",
        language="en",
        rule_version=None,
        topic_path=("technique", "volley", "timing"),
        definition="Airborne interception.",
        conditions=("Check contact.", "Check prior bounce."),
        exceptions=("The camera can be obscured.",),
        citations=(citation,),
    )
    ledger, shard, manifest = (
        tmp_path / name for name in ("ledger.json", "m.jsonl", "m.json")
    )
    write_json_atomic(ledger, retention_ledger((item,)))
    text = "Check contact in the footage."
    row = TrainingRowV1(
        id="lesson",
        text=text,
        source_ids=("guide",),
        sport="tennis",
        language="en",
        topic_path=item.topic_path,
        data_type="synthetic",
        license="test",
        quality_status="approved",
        content_hash=sha256(text.encode()).hexdigest(),
        split="train",
    )
    shard.write_text(row.model_dump_json() + "\n")
    key = "volley.en.conditions.0"
    provenance = {
        "lesson": {
            "content_hash": row.content_hash,
            "retained_fact_ids": [key],
            "reviewed_sentence_citations": [{"number": 3, "retained_fact_ids": [key]}],
        },
    }
    write_json_atomic(
        manifest,
        {
            "schema_version": "domain_corpus.mixture.v1",
            "retention_ledger_sha256": file_hash(ledger),
            "shard": {"sha256": file_hash(shard)},
            "row_provenance": provenance,
        },
    )
    counts = recompute_retention(ledger, shard, manifest)
    assert (counts["conditions"]["numerator"], counts["conditions"]["denominator"]) == (
        1,
        2,
    )
    assert (counts["exceptions"]["numerator"], counts["exceptions"]["denominator"]) == (
        0,
        1,
    )
    assert load_json(ledger)["facts"][key]["citations"] == [citation.model_dump()]
    shard.write_text(json.dumps(row.model_dump() | {"text": "Changed."}) + "\n")
    with pytest.raises(ValueError, match="differ from the manifest"):
        recompute_retention(ledger, shard, manifest)
