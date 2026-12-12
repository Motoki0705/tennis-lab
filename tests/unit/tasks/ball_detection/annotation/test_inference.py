from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.tasks.ball_detection.annotation.contracts import (
    read_predictions,
)
from src.tasks.ball_detection.annotation.inference import BallPredictionAdapter
from src.tasks.ball_detection.annotation.validation import validate_predictions
from src.tasks.ball_detection.annotation.windows import window_owners
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.contracts import (
    AdoptionReceipt,
    ArtifactRef,
    canonical_bytes,
)
from src.tasks.base.annotation.media import decode_clip, decode_range
from src.tasks.base.annotation.predictions import PredictionReceipt, Predictions
from tests.support.tasks.annotation_predictions import Fixture, example
from tests.support.tasks.ball_detection.heatmap_annotation import (
    SpyPredictor,
    inference,
)


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    return prediction_fixture(tmp_path, monkeypatch)


def prediction_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, jpeg: bool = False
) -> Fixture:
    SpyPredictor.loads = 0
    SpyPredictor.calls = []
    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.load_predictor", SpyPredictor
    )
    return example(tmp_path, count=17, jpeg=jpeg)


@pytest.mark.parametrize(
    "count,length,stride",
    [(8, 8, 8), (9, 8, 8), (13, 8, 4), (16, 8, 8), (17, 8, 4), (19, 5, 3), (21, 8, 1)],
)
def test_windows_cover_only_real_frames(count: int, length: int, stride: int) -> None:
    starts = {*range(0, count - length + 1, stride), count - length}
    owners = window_owners(count, length, stride)
    assert len(owners) == count
    for frame, owner in enumerate(owners):
        candidates = [start for start in starts if start <= frame < start + length]
        assert owner == min(
            candidates, key=lambda start: (abs(frame - start - (length - 1) / 2), start)
        )
    with pytest.raises(ValueError, match="padding"):
        window_owners(length - 1, length, stride)
    with pytest.raises(ValueError, match="stride"):
        window_owners(count, length, length + 1)


def test_presence_uses_the_scene_fp32_threshold_including_ties() -> None:
    config = inference().model_copy(update={"score_threshold": 0.7})
    threshold = np.float32(0.7)
    assert float(threshold) < 0.7
    assert config.presence(float(threshold)) == "present"
    assert config.presence(float(np.nextafter(threshold, np.float32(0)))) == "absent"


@pytest.mark.parametrize("jpeg", [False, True])
def test_native_pixels_vfr_and_cache_skip_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jpeg: bool
) -> None:
    fixture = prediction_fixture(tmp_path, monkeypatch, jpeg=jpeg)
    if jpeg:
        assert not list(fixture.layout.root.rglob("*.mp4"))
    result = fixture.service.run(fixture.reference, BallPredictionAdapter())
    receipt = read_document(fixture.layout, result, PredictionReceipt)
    document = read_predictions(fixture.layout, receipt.prediction.artifact)
    assert len(document.rows) == 17
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4
    # Independently resize RGB from the original bytes, without a second normalization.
    path = fixture.layout.artifact_path(fixture.manifest.media)
    expected = (
        torch.from_numpy(
            np.stack(
                [
                    cv2.resize(
                        frame.to_ndarray(format="rgb24"),
                        (48, 32),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    for frame in decode_clip(path, fixture.manifest, 0, 17)
                ]
            )
        )
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    for start, batch in zip((0, 4, 8, 9), SpyPredictor.calls, strict=True):
        torch.testing.assert_close(
            batch[0], expected[start : start + 8], rtol=0, atol=0
        )
    for row, owner, frame in zip(
        document.rows, window_owners(17, 8, 4), fixture.manifest.frames, strict=True
    ):
        local = frame.frame_index - owner
        assert row.x == pytest.approx(local / 7 * 63, abs=1e-5)
        assert row.y == 31.0 and row.window_start == owner
        assert row.score == (0.125 if local % 2 else 0.5)
        assert row.presence == ("absent" if local % 2 else "present")
        assert row.center == (None if local % 2 else (row.x, row.y))
        assert row.source_pts == frame.source_pts and row.clip_pts == frame.clip_pts
        assert row.source_frame_index == frame.source_frame_index
    assert fixture.service.run(fixture.reference, BallPredictionAdapter()) == result
    with fixture.service.registry.transaction() as database:
        database.execute("UPDATE annotation_tasks SET state='published'")
    assert fixture.service.run(fixture.reference, BallPredictionAdapter()) == result
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4


def test_streamed_windows_decode_once_and_validate_before_publication(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    intervals = []

    def invalid_decode(path, clock, start, stop):
        intervals.append((start, stop))
        yield from decode_range(path, clock, start, stop)
        raise ValueError("final decoder validation failed")

    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.decode_range", invalid_decode
    )
    with pytest.raises(ValueError, match="final decoder validation failed"):
        fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert intervals == [(0, 17)]
    assert not list(fixture.layout.root.rglob("heatmap.json"))


@pytest.mark.parametrize(
    "change",
    [
        {"source_pts": -1},
        {"window_start": 1},
        {"y": 32.0},
        {"presence": "present"},
        {"score": 0.75},
        {"score": -0.1},
        {"score": 1.01},
        {"x": None},
    ],
)
def test_saved_evidence_is_validated_even_on_absent_frames(
    fixture: Fixture, change: dict[str, object]
) -> None:
    ref = fixture.service.run(fixture.reference, BallPredictionAdapter())
    receipt = read_document(fixture.layout, ref, PredictionReceipt)
    doc = read_predictions(fixture.layout, receipt.prediction.artifact)
    rows = list(doc.rows)
    assert rows[1].presence == "absent"
    rows[1] = rows[1].model_copy(update=change)
    altered = write_document(
        fixture.layout,
        fixture.layout.path("campaigns", "altered.json"),
        doc.model_copy(update={"rows": tuple(rows)}),
    )
    with pytest.raises(ValueError):
        validate_predictions(fixture.layout, receipt.context, fixture.manifest, altered)
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4


def test_heatmap_publication_requires_both_files(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.ball_detection.annotation import inference as adapter

    original = adapter.write_document

    def interrupted(layout, path, document):
        if path.name == "heatmap.ref.json":
            assert path.with_name("heatmap.json").is_file()
            raise OSError("reference write failed")
        return original(layout, path, document)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "write_document", interrupted)
        with pytest.raises(OSError, match="reference write failed"):
            fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert not list(fixture.layout.path("predictions").rglob("*.json"))
    assert fixture.service.completed(BallPredictionAdapter()) == ()
    result = fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert fixture.service.completed(BallPredictionAdapter()) == (result,)
    assert len(SpyPredictor.calls) == 8


def _interrupt_receipt(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, *, after_write: bool
) -> Path:
    from src.tasks.base.annotation import predictions

    original = predictions.write_document

    def interrupted(*args, **kwargs):
        if after_write:
            original(*args, **kwargs)
        raise OSError("receipt gap")

    with monkeypatch.context() as patch:
        patch.setattr(predictions, "write_document", interrupted)
        with pytest.raises(OSError, match="receipt gap"):
            fixture.service.run(fixture.reference, BallPredictionAdapter())
    path: Path
    (path,) = fixture.layout.root.rglob("heatmap.json")
    return path


@pytest.mark.parametrize("after_write", [False, True])
def test_prediction_receipt_gap_reuses_heatmap(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, after_write: bool
) -> None:
    path = _interrupt_receipt(fixture, monkeypatch, after_write=after_write)
    saved = path.read_bytes()
    receipt_ref = fixture.service.run(fixture.reference, BallPredictionAdapter())
    receipt = fixture.service.require_completed(receipt_ref, BallPredictionAdapter())
    assert (
        fixture.layout.artifact_path(receipt.prediction.artifact).read_bytes() == saved
    )
    assert len(SpyPredictor.calls) == 4 and SpyPredictor.loads == 1


@pytest.mark.parametrize("change", ["score", "x", "missing_reference", "redirect"])
def test_receipt_gap_rejects_changed_heatmap_before_registration(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path = _interrupt_receipt(fixture, monkeypatch, after_write=False)
    marker = path.with_name("heatmap.ref.json")
    target = path if change in {"score", "x"} else marker
    saved = target.read_bytes()
    payload = json.loads(saved)
    if change == "missing_reference":
        marker.unlink()
    else:
        if change == "score":
            assert payload["rows"][1]["score"] == 0.125
            payload["rows"][1]["score"] = 0.375  # Still absent.
        elif change == "x":
            assert payload["rows"][0]["x"] == 0.0
            payload["rows"][0]["x"] = 1.0  # Still in bounds.
        else:
            copy = path.with_name("another.json")
            copy.write_bytes(path.read_bytes())
            payload["path"] = copy.relative_to(fixture.layout.root).as_posix()
        changed = canonical_bytes(payload) + b"\n"
        assert len(changed) == len(saved)
        target.write_bytes(changed)
    with pytest.raises(ValueError, match="hash|digest|heatmap reference"):
        fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert not path.with_name("receipt.json").exists()
    assert fixture.service.completed(BallPredictionAdapter()) == ()
    if change != "missing_reference":
        assert target.read_bytes() == changed
    target.write_bytes(saved)
    result = fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert fixture.service.completed(BallPredictionAdapter()) == (result,)
    assert len(SpyPredictor.calls) == 4 and SpyPredictor.loads == 1


@pytest.mark.parametrize("after_commit", [False, True])
def test_database_gap_reuses_prediction_receipt(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, after_commit: bool
) -> None:
    original = fixture.service._commit

    def interrupted(*args, **kwargs):
        if after_commit:
            original(*args, **kwargs)
        raise RuntimeError("database gap")

    with monkeypatch.context() as patch:
        patch.setattr(fixture.service, "_commit", interrupted)
        with pytest.raises(RuntimeError, match="database gap"):
            fixture.service.run(fixture.reference, BallPredictionAdapter())
    fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4


def test_concurrent_inference_has_one_model_call_sequence(fixture: Fixture) -> None:
    def run(_number: int) -> ArtifactRef | None:
        try:
            result: ArtifactRef = fixture.service.run(
                fixture.reference, BallPredictionAdapter()
            )
            return result
        except BlockingIOError:
            return None

    with ThreadPoolExecutor(max_workers=4) as executor:
        receipts = [ref for ref in executor.map(run, range(4)) if ref is not None]
    assert receipts and len(set(receipts)) == 1
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4


def test_different_model_unknown_clip_and_tamper_are_not_reinferred(
    fixture: Fixture,
) -> None:
    first = fixture.service.run(fixture.reference, BallPredictionAdapter())
    changed = fixture.plan.tasks[0].model.model_copy(update={"version": "v2"})
    task = fixture.plan.tasks[0].model_copy(update={"model": changed})
    original = fixture.service.plan
    fixture.service.plan = original.model_copy(update={"tasks": (task,)})
    with pytest.raises(ValueError, match="newly registered"):
        fixture.service.run(fixture.reference, BallPredictionAdapter())
    fixture.service.plan = original
    source = fixture.manifest.source.model_copy(update={"video_id": "new"})
    manifest = fixture.manifest.model_copy(update={"source": source})
    unknown = write_document(
        fixture.layout,
        fixture.layout.path("campaigns", "inputs", "unknown.json"),
        manifest,
    )
    with pytest.raises(ValueError, match="newly registered"):
        fixture.service.run(unknown, BallPredictionAdapter())
    receipt = read_document(fixture.layout, first, PredictionReceipt)
    fixture.layout.artifact_path(receipt.prediction.artifact).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        fixture.service.run(fixture.reference, BallPredictionAdapter())
    assert SpyPredictor.loads == 1 and len(SpyPredictor.calls) == 4


def test_short_clip_fails_without_model_or_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = example(tmp_path, 7)
    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.load_predictor",
        lambda *_: pytest.fail("no model needed"),
    )
    with pytest.raises(ValueError, match="padding"):
        fixture.service.run(fixture.reference, BallPredictionAdapter())


def test_mixed_published_pending_and_interrupted_clips_preserve_teachers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.ball_detection.annotation.review.contracts import (
        BallEdits,
        ConfirmAbsence,
    )
    from src.tasks.base.annotation.contracts import FrameRange
    from src.tasks.base.annotation.editing import Revision
    from tests.support.tasks.ball_detection.annotation import Environment

    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.load_predictor", SpyPredictor
    )
    SpyPredictor.loads, SpyPredictor.calls = 0, []
    root = tmp_path / "a"

    def create(video_id: str, frame_count: int = 8) -> Environment:
        return Environment(
            root,
            video_id=video_id,
            frame_count=frame_count,
            inference_config=inference(),
            prediction_adapter=BallPredictionAdapter(),
        )

    old = create("old")
    image = old.page((1,))
    old.apply(
        BallEdits(
            operations=(
                ConfirmAbsence(
                    scope=FrameRange(start=1, stop=2),
                    out_of_frame_tracks=(),
                    evidence=(image.sha256,),
                ),
            ),
            images=(image,),
        )
    )
    adoption = old.adapter.prepare_adoption(
        old.layout,
        old.context,
        old.manifest,
        old.head(),
        (old.telemetry((image,)),),
        reason="synthetic reviewed absence",
    )
    old.store.seal(old.head(), adoption, old.adapter)
    revision = read_document(old.layout, old.head(), Revision)
    adopted = read_document(old.layout, adoption, AdoptionReceipt)
    protected = (
        old.context.prediction,
        old.head(),
        revision.payload,
        adoption,
        adopted.teacher_mask,
    )
    before = {ref: old.layout.artifact_path(ref).read_bytes() for ref in protected}
    service = Predictions(old.layout, old.plan)
    with service.registry.transaction() as db:
        db.execute(
            "UPDATE annotation_tasks SET state='published' WHERE clip_id=?",
            (old.manifest.clip_id,),
        )
    with monkeypatch.context() as patch:
        patch.setattr(
            "src.tasks.base.annotation.predictions.write_document",
            lambda *_: (_ for _ in ()).throw(OSError("receipt gap")),
        )
        with pytest.raises(OSError, match="receipt gap"):
            create("interrupted", 9)
    with monkeypatch.context() as patch:
        patch.setattr(
            BallPredictionAdapter,
            "produce",
            lambda *_: (_ for _ in ()).throw(OSError("not started")),
        )
        with pytest.raises(OSError, match="not started"):
            create("new", 10)
    with service.registry.transaction() as db:
        registered = [
            ArtifactRef.model_validate_json(row[0])
            for row in db.execute("SELECT manifest FROM clips ORDER BY id")
        ]
    calls_before = len(SpyPredictor.calls)
    shared = BallPredictionAdapter()
    receipts = tuple(service.run(ref, shared) for ref in registered)
    assert (
        len(registered) == 3 and len(SpyPredictor.calls) == calls_before + 2
    )  # Only new clip's two windows.
    assert (
        tuple(service.run(ref, BallPredictionAdapter()) for ref in registered)
        == receipts
    )
    assert len(SpyPredictor.calls) == calls_before + 2
    assert {
        ref: old.layout.artifact_path(ref).read_bytes() for ref in protected
    } == before
    changed = old.plan.tasks[0].model_copy(
        update={"model": old.plan.tasks[0].model.model_copy(update={"version": "next"})}
    )
    service.plan = old.plan.model_copy(update={"tasks": (changed,)})
    for ref in registered:
        with pytest.raises(ValueError, match="newly registered"):
            service.run(ref, BallPredictionAdapter())
    assert len(SpyPredictor.calls) == calls_before + 2
