"""No silently invented frame, no promotion to a human review."""

import json

import pytest

from src.tasks.mono_scene_fm.generate_dataset.contacts import Release
from src.tasks.mono_scene_fm.toss.pipeline import Row, _decision, release


def _task(frame: int | str, conf: int) -> Row:
    return dict(
        clip="clip_058",
        serve_id="e015",
        serve_frame=479,
        task_id="T051",
        camera="cam2",
        estimate=407,
        estimate_reason="crossing",
        wrist=9,
        batch="batch_03",
        image=dict(frames=[406, 407, 408]),
        answer=dict(frame=frame, conf=conf, reason="occluded" if conf == 0 else None),
    )


def test_revisit_only_zero_or_out_and_keep_both_windows() -> None:
    first = _task(408, 0)
    retry = dict(_task(406, 1), batch="batch_retry", image=dict(frames=[404, 406, 408]))
    with pytest.raises(ValueError):
        _decision(first, None)
    with pytest.raises(ValueError):
        _decision(_task(408, 1), retry)
    row = _decision(first, retry)
    item = release(row, "run1")
    assert Release.model_validate_json(item.model_dump_json()) == item
    assert item.provenance == "ai_proposed" and item.reviewer is None
    assert item.release_frame == item.ai_proposal == 406 and item.confidence == 0.5
    evidence = json.loads(item.evidence)
    assert evidence["run_id"] == "run1" and evidence["estimate"] == 407
    assert evidence["attempts"][0]["reason"] == "occluded"
    assert evidence["attempts"][1]["frames"] == [404, 406, 408]
    out = _decision(_task("out", 1), _task("out", 0))
    assert out["proposal"] == "out"
    with pytest.raises(ValueError):
        release(out, "run1")


def test_only_explicit_clip_start_exception_gets_fixed_frame() -> None:
    special = dict(
        _task(408, 1),
        clip="clip_039",
        serve_id="e001",
        serve_frame=0,
        batch=None,
        estimate=None,
        wrist=None,
    )
    row = _decision(special, None)
    assert row["special"] and not row["attempts"]
    item = release(row, "v1")
    assert item.release_before_clip
    assert item.release_frame == 0 and item.evidence == "クリップ開始時点でリリース済み"
    with pytest.raises(ValueError):
        _decision(dict(special, clip="clip_058"), None)
