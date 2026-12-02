"""Check leakage guards and meaning-preserving near-duplicate calibration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.curation_input import calibrate_duplicates
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    file_hash,
    with_sft_evaluation,
)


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
        partitions[split] = {
            "candidate_count": 1,
            "examples": {"path": path, "sha256": digest},
        }
        checksums.append(f"{digest}  {path}")
        if split != "train":
            expected_assets.add(digest)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"schema_version": "event_vlm.sft_dataset.v1", "partitions": partitions}
        )
    )
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("\n".join(checksums))
    base = EvaluationIndex(frozenset(), frozenset(), (), {}, 0, 0)
    kwargs = dict(manifest_sha256=file_hash(manifest), checksums_sha256=file_hash(sums))
    index = with_sft_evaluation(base, manifest, **kwargs)
    assert index.sft_evaluation_examples == 2
    assert index.asset_hashes == expected_assets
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
