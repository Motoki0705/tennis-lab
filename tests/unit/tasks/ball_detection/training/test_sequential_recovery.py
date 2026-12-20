"""Recovery must keep committed state and reject a silent rollback or reset."""

import json

import pytest

from src.utils.checksum import dual_sha256
from tests.support.tasks.ball_detection.sequential import load_script


def receipt(directory, generation, **changes):
    saved = dict(
        schema="verified_artifact_snapshot.v1",
        status="verified",
        generation=generation,
        manifest_sha256="a" * 64,
    )
    saved.update(changes)
    path = directory / f"{generation}.json"
    path.write_text(json.dumps(saved))
    return path


def test_select_committed_completion_and_reject_corrupt_newest(tmp_path):
    recover = load_script("recover")
    receipt(tmp_path, "checkpoint-00002500-aaaaaaaa")
    receipt(tmp_path, "checkpoint-00003000-bbbbbbbb")
    completed = receipt(tmp_path, "completed-00003000-cccccccc")
    assert recover.select_snapshot(tmp_path)[0] == completed
    receipt(tmp_path, "checkpoint-00003500-dddddddd", status="partial")
    with pytest.raises(ValueError, match="Invalid committed"):
        recover.select_snapshot(tmp_path)


def test_ambiguous_generations_do_not_choose_arbitrarily(tmp_path):
    recover = load_script("recover")
    receipt(tmp_path, "checkpoint-00003000-aaaaaaaa")
    receipt(tmp_path, "checkpoint-00003000-bbbbbbbb")
    with pytest.raises(ValueError, match="Ambiguous"):
        recover.select_snapshot(tmp_path)


def test_copy_reuses_identical_bytes_and_preserves_different_local_file(tmp_path):
    recover = load_script("recover")
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"committed metadata")
    recover.copy_exact(source, target)
    recover.copy_exact(source, target)
    target.write_bytes(b"new local work")
    with pytest.raises(ValueError, match="Existing local metadata differs"):
        recover.copy_exact(source, target)
    assert target.read_bytes() == b"new local work"


def test_repeated_restore_rejects_a_stage_that_has_advanced(tmp_path):
    recover = load_script("recover")
    stage = tmp_path / "stage"
    stage.mkdir()
    log = stage / "train.jsonl"
    log.write_bytes(b"original")
    marker = tmp_path / "_SNAPSHOT.json"
    marker.write_text(
        json.dumps(
            dict(
                schema="verified_artifact_snapshot.v1",
                generation="checkpoint-00003000-aaaaaaaa",
                files={"train.jsonl": dict(size_bytes=8, sha256=dual_sha256(log))},
            )
        )
    )
    saved = dict(
        manifest_sha256=dual_sha256(marker), generation="checkpoint-00003000-aaaaaaaa"
    )
    recover.verify_existing(stage, marker, saved)
    log.write_bytes(b"new updates")
    with pytest.raises(ValueError, match="Existing local stage differs"):
        recover.verify_existing(stage, marker, saved)
    assert log.read_bytes() == b"new updates"
