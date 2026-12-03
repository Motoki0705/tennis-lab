"""Exercise fixed input pins, budget reservation, and persisted retention."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.analysis import curate_domain_corpus
from src.tasks.event_vlm.domain_corpus import curation_jobs
from src.tasks.event_vlm.domain_corpus.curation_release import (
    _exclude_unreviewed_batch,
    reusable_source_ids,
)
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.retention import (
    recompute_retention,
    retention_ledger,
)
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    KnowledgeItem,
    TrainingRow,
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


def test_revised_review_quarantines_conflicting_checks_and_both_sentence_numbers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "final.md"
    passed = {"status": "pass", "reason": "directly supported"}
    same = passed | {"key": "same.en"}
    changed = passed | {"key": "changed.en"}
    sentence = passed | {"lesson_id": "lesson"}
    section = passed | {"source_id": "guide", "locator": "section:2"}
    payload = {
        "items": [
            same | {"revision": same | {"reason": "equivalent finding"}},
            changed | {"revision": changed | {"status": "hold"}},
        ],
        "sentences": [
            sentence | {"number": 1, "revision": sentence | {"number": 2}},
            sentence | {"number": 2},
            sentence | {"number": 3, "revision": None},
            sentence | {"number": 4},
        ],
        "sections": [section],
    }
    write_json_atomic(path, payload)
    sha = file_hash(path)

    with pytest.raises(ValidationError, match="Extra inputs"):
        curation_jobs.read_review(path)
    review = curation_jobs.read_review(path, revised=True)
    assert [check.status for check in review.items] == ["pass", "hold"]
    assert [check.status for check in review.sentences] == [
        "hold",
        "hold",
        "hold",
        "pass",
    ]
    assert review.sections[0].status == "pass"
    assert review.items[1].reason == "conflicting_revision_review"
    assert file_hash(path) == sha

    write_json_atomic(path, payload | {"sections": [section | {"unrecognized": True}]})
    with pytest.raises(ValidationError, match="Extra inputs"):
        curation_jobs.read_review(path, revised=True)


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


def test_v2_retention_requires_every_referenced_layer_shard(tmp_path: Path) -> None:
    ledger, manifest = tmp_path / "ledger.json", tmp_path / "mixture.json"
    write_json_atomic(ledger, retention_ledger(()))
    provenance = {}
    saved = []
    for data_type, layer in (
        ("natural", "verified_knowledge"),
        ("synthetic", "synthetic"),
    ):
        text = f"Scoped {data_type} candidate."
        row = TrainingRow.model_validate(
            {
                "id": data_type,
                "text": text,
                "source_ids": ("guide",),
                "sport": "tennis",
                "language": "en",
                "topic_path": ("technique", "volley", "timing"),
                "data_type": data_type,
                "admission_layer": layer,
                "audit_level": "full_gate",
                "license": "test",
                "quality_status": "approved",
                "split": "train",
                "content_hash": sha256(text.encode()).hexdigest(),
            }
        )
        path = tmp_path / f"{data_type}.jsonl"
        path.write_text(row.model_dump_json() + "\n")
        saved.append(path)
        provenance[data_type] = {
            "content_hash": row.content_hash,
            "retained_fact_ids": [],
            "reviewed_sentence_citations": [],
        }
    write_json_atomic(
        manifest,
        {
            "schema_version": "domain_corpus.mixture.v2",
            "retention_ledger_sha256": file_hash(ledger),
            "shards": {path.name: file_hash(path) for path in saved},
            "row_provenance": provenance,
        },
    )
    assert (
        recompute_retention(ledger, saved, manifest)["conditions"]["denominator"] == 0
    )
    with pytest.raises(ValueError, match="differ from the manifest"):
        recompute_retention(ledger, saved[:1], manifest)


def test_budget_limited_release_excludes_every_candidate_of_unreviewed_batch(
    tmp_path: Path,
) -> None:
    root = tmp_path
    visible = root / "version"
    visible.mkdir()
    work = root / ".private" / "version" / "curation"
    base = work / "runs" / "volley"
    run = base / "author-01"
    run.mkdir(parents=True)
    clean = visible / "clean-manifest.json"
    write_json_atomic(clean, {})
    packet = work / "packet-volley.json"
    write_json_atomic(
        packet,
        {
            "clean_manifest_sha256": file_hash(clean),
            "train_sources": {
                "guide": {"sections": {"section:2": {}}, "held_rule_locators": []}
            },
        },
    )
    write_json_atomic(run / "result.json", {"result": "completed"})
    draft = run / "final.md"
    write_json_atomic(
        draft,
        {
            "items": [],
            "lessons": [
                {
                    "id": "guide-lesson",
                    "kind": "chapter",
                    "anchor_id": "guide-item",
                    "language": "en",
                    "sentences": [{"text": "An unreviewed example."}],
                }
            ],
        },
    )
    write_json_atomic(
        base / "author.json",
        {
            "directory": run.name,
            "sha256": file_hash(draft),
            "packet_sha256": file_hash(packet),
        },
    )
    result = _exclude_unreviewed_batch(work, "volley")
    assert (result.draft_sentences, result.approved_sentences) == (1, 0)
    assert not (result.natural or result.synthetic or result.items)
    assert {(entry["layer"], entry["reason"]) for entry in result.exclusions} == {
        ("natural", "unreviewed"),
        ("synthetic", "unreviewed"),
    }
