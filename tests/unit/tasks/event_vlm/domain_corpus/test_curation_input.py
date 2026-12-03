"""Check leakage guards and meaning-preserving near-duplicate calibration."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.curation_input import calibrate_duplicates
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    file_hash,
    with_sft_evaluation,
)
from src.tasks.event_vlm.domain_corpus.schemas import SourceRecord


def test_calibration_identifies_true_copy_and_preserves_rule_variants() -> None:
    rows = calibrate_duplicates()
    assert {(row["language"], row["case"]) for row in rows} == {
        (language, case)
        for language in ("en", "ja")
        for case in ("copy", "rule_number", "edition", "negation")
    }
    assert {row["case"] for row in rows if row["automatically_removed"]} == {"copy"}
    near = [row for row in rows if row["case"] != "copy"]
    assert all(row["match"]["method"] == "minhash" for row in near)


def test_meiji_contamination_screen_finds_lineage_exact_text_and_near_variant() -> None:
    # A long, specific held-out annotation has few n-grams in common with
    # independent public prose. Replacing only the player color preserves
    # most of the evaluation annotation and must still trigger the screen.
    evaluation_sentence = (
        "the player in a red shirt hits the ball near the doubles sideline "
        "before the far camera cuts."
    )
    index = EvaluationIndex(
        frozenset({"video_000/clip_041"}),
        frozenset(),
        (evaluation_sentence,),
        {},
        1,
        0,
    )
    assert index.text_matches(
        [
            "Copied annotation. " + evaluation_sentence.upper(),
            evaluation_sentence.replace("red shirt", "blue shirt"),
            "Use video_000%2Fclip_041 for the replay.",
            "A doubles sideline is a court marking.",
        ]
    ) == {
        0: "evaluation_text_exact",
        1: "evaluation_text_near",
        2: "evaluation_clip_id",
    }


def test_known_sft_eval_requires_pinned_partitions_and_excludes_training_rows(
    tmp_path: Path,
) -> None:
    partitions = {}
    checksums = []
    expected_assets = set()
    web_assets = {}
    for split in ("train", "val", "test"):
        example = tmp_path / split / "examples.jsonl"
        example.parent.mkdir()
        info = {"clip_id": f"WebClip-{split}42", "split": split}
        example.write_text(
            json.dumps(
                {
                    "candidate": info,
                    "window": info,
                    "explanation": f"The exact {split} annotation is stored here.",
                }
            )
            + "\n"
        )
        path = f"{split}/examples.jsonl"
        digest = file_hash(example)
        lineage = {
            "split": split,
            "source_url": f"https://media.example/watch/{split}",
            **{
                key: sha256(f"{split}:{key}".encode()).hexdigest()
                for key in ("source_sha256", "prepared_clip_sha256", "labels_sha256")
            },
        }
        web_assets[split] = lineage
        partitions[split] = {
            "candidate_count": 1,
            "examples": {"path": path, "sha256": digest},
            "web_clips": {info["clip_id"]: lineage},
            "meiji_clips": {},
        }
        checksums.append(f"{digest}  {path}")
        if split != "train":
            expected_assets.update(
                {
                    digest,
                    *(
                        value
                        for key, value in lineage.items()
                        if key.endswith("_sha256")
                    ),
                }
            )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "event_vlm.sft_dataset.v1",
                "partitions": partitions,
                "meiji_recordings": {},
            }
        )
    )
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("\n".join(checksums))
    base = EvaluationIndex(frozenset(), frozenset(), (), {}, 0, 0)
    kwargs = dict(manifest_sha256=file_hash(manifest), checksums_sha256=file_hash(sums))
    index = with_sft_evaluation(base, manifest, **kwargs)
    assert index.sft_evaluation_examples == 2
    assert index.asset_hashes == expected_assets
    assert index.asset_urls == {
        web_assets[split]["source_url"] for split in ("val", "test")
    }
    held_url = SourceRecord(
        id="evaluation-alias",
        url=web_assets["val"]["source_url"],
        title="Source with a different ID",
        language="en",
        sport="tennis",
        status="candidate",
    )
    assert index.blocked_source(held_url)
    copied_record = SourceRecord.model_validate(
        held_url.model_dump()
        | {
            "id": "copied-source",
            "url": "https://archive.example/copy",
            "status": "acquired",
            "access": "public",
            "terms_status": "permits",
            "terms_url": "https://archive.example/terms",
            "terms_evidence": "Attribution allowed",
            "terms_checked_at": "2026-12-01T00:00:00Z",
            "license": "CC BY 4.0",
            "permission_basis": "explicit_license",
            "permission_evidence": "License notice",
            "robots": {
                "target_url": "https://archive.example/copy",
                "url": "https://archive.example/robots.txt",
                "checked_at": "2026-12-01T00:00:00Z",
                "user_agent": "Test collector",
                "status_code": 200,
                "content_hash": "a" * 64,
                "verdict": "allow",
                "reason": "allowed",
                "min_interval_seconds": 1,
            },
            "raw": {
                "content_hash": web_assets["test"]["source_sha256"],
                "media_type": "text/html",
                "size_bytes": 30,
                "acquired_at": "2026-12-01T00:00:00Z",
            },
        }
    )
    assert index.blocked_source(copied_record)
    assert not index.blocked_source(
        held_url.model_copy(update={"url": web_assets["train"]["source_url"]})
    )
    assert index.text_matches(
        [
            "replay webclip-VAL42",
            "The exact test annotation is stored here.",
            "The exact train annotation is stored here.",
        ]
    ) == {0: "evaluation_clip_id", 1: "evaluation_text_exact"}
    (tmp_path / "val/examples.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="examples changed: val"):
        with_sft_evaluation(base, manifest, **kwargs)
