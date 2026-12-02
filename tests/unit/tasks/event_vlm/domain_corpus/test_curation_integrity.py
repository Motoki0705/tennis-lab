"""Exercise fixed input pins, budget reservation, and persisted retention."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.analysis import curate_domain_corpus
from src.tasks.event_vlm.domain_corpus import curation_jobs
from src.tasks.event_vlm.domain_corpus.curation_release import reusable_source_ids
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


@pytest.mark.parametrize(
    "missing", ["source-version", "selection-sha256", "collection-manifest-sha256"]
)
def test_cli_requires_collection_version_and_both_hashes(
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    args = ["curate", "prepare", "--plan", "unused.json"]
    for flag in ("source-version", "selection-sha256", "collection-manifest-sha256"):
        if flag != missing:
            args.extend((f"--{flag}", "value"))
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        curate_domain_corpus.main()
    assert exc.value.code == 2


def test_input_pin_must_also_exist_in_plan(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    write_json_atomic(plan, {"source_version": "v2", "selection_sha256": "a" * 64})
    with pytest.raises(ValueError, match="same collection version and both SHA-256"):
        curate_domain_corpus._prepare(
            tmp_path,
            plan,
            source_version="v2",
            selection_sha256="a" * 64,
            collection_manifest_sha256="b" * 64,
        )


def test_reuse_requires_extraction_hash_and_unchanged_train_group() -> None:
    assignments = {
        "stable": {"group_id": "stable", "split": "train"},
        "edited": {"group_id": "edited", "split": "train"},
        "moved": {"group_id": "shared", "split": "train"},
        "companion": {"group_id": "shared", "split": "train"},
    }
    clean = {key: {"collection_clean_sha256": key} for key in assignments}
    old = {"clean_sources": clean, "assignments": assignments}
    new = {
        "clean_sources": clean | {"edited": {"collection_clean_sha256": "changed"}},
        "assignments": assignments
        | {"moved": {"group_id": "retired", "split": "test"}},
    }
    assert reusable_source_ids(old, new) == {"stable"}


@pytest.mark.parametrize("estimate, expected_calls", [(2, 0), (1, 2)])
def test_parallel_budget_reservation_and_last_wave_overrun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    estimate: int,
    expected_calls: int,
) -> None:
    # With three input tokens left, two reservations of two cannot start.
    # If the estimates are one each, actual use of two each exceeds the cap.
    monkeypatch.setattr(
        curation_jobs,
        "_LIMITS",
        dict.fromkeys(
            ("input_tokens", "uncached_input_tokens", "output_tokens"),
            10,
        ),
    )
    usage = [7]
    started: list[str] = []

    def worker(
        _project: Path,
        work: Path,
        batch: str,
        role: str,
        *,
        retry: bool,
        focused_review: bool = False,
    ) -> Path:
        started.append(batch)
        dest = work / "runs" / batch / f"{role}-01"
        dest.mkdir(parents=True)
        (dest / "final.md").write_text("{}")
        usage.append(2)
        return dest

    monkeypatch.setattr(curation_jobs, "_worker", worker)
    monkeypatch.setattr(curation_jobs, "_completed_attempt", lambda *args: None)
    monkeypatch.setattr(
        curation_jobs,
        "cost_receipts",
        lambda work: {
            "token_totals": {
                "input_tokens": sum(usage),
                "uncached_input_tokens": 0,
                "output_tokens": 0,
            },
        },
    )
    for name in ("one", "two"):
        (tmp_path / f"packet-{name}.json").write_text("{}")
    reservation = {
        "input_tokens": estimate,
        "uncached_input_tokens": 1,
        "output_tokens": 1,
    }
    with pytest.raises(RuntimeError, match="token limit"):
        curation_jobs.run_batches(
            tmp_path,
            tmp_path,
            ["one", "two"],
            parallel=2,
            retry=False,
            reservations={"author": reservation, "review": reservation},
        )
    status = load_json(tmp_path / "budget-status.json")
    assert len(started) == expected_calls
    assert status["status"] == "limit_reached"
    assert status["observed"]["input_tokens"] == (11 if expected_calls else 7)
    assert status["reservation"]["input_tokens"] == (0 if expected_calls else 4)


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
