"""Recovery must keep committed state and reject a silent rollback or reset."""

import json

import pytest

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
