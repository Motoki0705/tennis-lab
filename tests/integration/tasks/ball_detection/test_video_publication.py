"""Real registration, publication, replay and corrections on synthetic VFR video."""

from pathlib import Path

import pytest

from src.tasks.ball_detection.annotation.video import read_annotation, write_annotation
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.generate_dataset.frame_store.publishing.contracts import (
    BallPublicationPolicy,
    SourceSplit,
)
from src.tasks.ball_detection.generate_dataset.frame_store.publishing.publisher import (
    BallPublisher,
    published_web,
)
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.contracts import PublicationReceipt, content_digest
from tests.support.tasks.ball_detection.video_publication import incremental_case


def test_append_preserves_images_and_support(tmp_path: Path) -> None:
    env, request, root = incremental_case(tmp_path, include_related=True)
    old = BallDataset(root, "web")
    meta = old.clips[0]
    paths = [root / name for name in (meta.shard, meta.image_index, meta.annotation)]
    before = [(path.stat().st_ino, path.read_bytes()) for path in paths]
    publisher = BallPublisher(env.layout)
    ref = publisher.publish(request)
    assert publisher.publish(request) == ref
    receipt = read_document(env.layout, ref, PublicationReceipt)
    store = published_web(env.layout, receipt.snapshot)
    store.verify()
    assert old.digest != store.digest and store.clips[0] == meta
    assert [(path.stat().st_ino, path.read_bytes()) for path in paths] == before
    assert len(store.split_clips("val")) == 3
    first = store.read_clip(meta.clip_id)
    assert (
        first[0].recording_id == "recording-a"
        and first[0].annotated
        and first[0].reviewed is None
    )
    assert [row.pts for row in first] == [640, 1920]
    assert first[1].balls[0].kind == "estimated"
    assert first[1].balls[0].support_frames == (1, 3)
    assert first[1].balls[0].xy_native == (22.5, 7.25)
    camera = next(
        store.read_clip(m.clip_id) for m in store.clips if m.camera_id == "cam2"
    )
    assert camera[1].balls[0].support_frames == (0, 2)
    assert camera[3].balls[0].occluded and camera[4].absence_reason == "out_of_frame"
    tail = next(
        store.read_clip(m.clip_id) for m in store.clips[1:] if m.camera_id == "cam0"
    )
    assert (
        tail[0].balls[0].kind == "unresolved"
        and tail[1].absence_reason == "no_active_ball"
    )
    assert len(receipt.added_clips) == 2 and len(receipt.reused_clips) == 1
    assert not any(
        word in (root / "clips.jsonl").read_text()
        for word in ("schema_version", "teacher_mask", "target_semantics")
    )


def test_pinned_correction_updates_only_the_annotation(tmp_path: Path) -> None:
    env, request, root = incremental_case(tmp_path)
    publisher = BallPublisher(env.layout)
    original = read_document(env.layout, publisher.publish(request), PublicationReceipt)
    dataset = published_web(env.layout, original.snapshot)
    meta = dataset.clips[-1]
    inode = (root / meta.shard).stat().st_ino
    (saved,) = request.annotations
    annotation = read_annotation(env.layout.artifact_path(saved.annotation))
    new = annotation.model_copy(
        update={
            "frames": (
                annotation.frames[0].model_copy(update={"notes": "corrected"}),
                *annotation.frames[1:],
            )
        }
    )
    changed = write_annotation(
        env.layout, env.layout.path("annotations", "fixed.json"), new
    )
    request = request.model_copy(
        update={"annotations": (saved.model_copy(update={"annotation": changed}),)}
    )
    with pytest.raises(ValueError, match="pinned"):
        publisher.publish(request)
    fixed = request.model_copy(
        update={
            "output": request.output.model_copy(
                update={"base_snapshot": original.snapshot}
            )
        }
    )
    result = read_document(env.layout, publisher.publish(fixed), PublicationReceipt)
    updated = published_web(env.layout, result.snapshot)
    assert updated.digest != dataset.digest and len(updated.clips) == 2
    assert updated.read_clip(meta.clip_id)[0].notes == "corrected"
    assert (root / meta.shard).stat().st_ino == inode
    updated.verify()


@pytest.mark.parametrize(
    "violation",
    [
        "unprocessed",
        "input",
        "partial",
        "disabled",
        "holdout",
        "duplicate",
    ],
)
def test_video_publication_refuses_incomplete_mismatched_and_repeated_teachers(
    tmp_path: Path, violation: str
) -> None:
    env, request, _ = incremental_case(tmp_path, include_related=True)
    layout = env.layout
    if violation == "partial":
        request = request.model_copy(update={"annotations": request.annotations[:1]})
        message = "every registered"
    elif violation == "disabled":
        plan = env.plan.model_copy(update={"publish_dataset": False})
        plan_ref = write_document(
            layout, layout.path("campaigns", "disabled-plan.json"), plan
        )
        request = request.model_copy(update={"plan": plan_ref})
        message = "explicitly select"
    elif violation == "holdout":
        policy = BallPublicationPolicy(
            jpeg_quality=90,
            source_splits=(
                SourceSplit(source_id=content_digest("recording-a"), split="train"),
            ),
        )
        ref = write_document(
            layout, layout.path("campaigns", "changed-holdout-policy.json"), policy
        )
        request = request.model_copy(
            update={
                "output": request.output.model_copy(update={"generation_policy": ref})
            }
        )
        message = "cannot change an existing source split"
    else:
        if violation == "duplicate":
            published = read_document(
                layout, BallPublisher(layout).publish(request), PublicationReceipt
            )
            request = request.model_copy(
                update={
                    "output": request.output.model_copy(
                        update={
                            "base_snapshot": published.snapshot,
                        }
                    )
                }
            )
            message = "Duplicate clip"
        else:
            message = "unprocessed" if violation == "unprocessed" else "expected input"
        if violation != "duplicate":
            saved = request.annotations[0]
            annotation = read_annotation(layout.artifact_path(saved.annotation))
            if violation == "input":
                annotation = annotation.model_copy(
                    update={
                        "source": annotation.source.model_copy(
                            update={"camera_id": "unregistered"}
                        )
                    }
                )
            else:
                row = annotation.frames[0]
                change = (
                    dict(
                        state="unprocessed",
                        position=None,
                        occlusion="unknown",
                        break_before=False,
                    )
                    if violation == "unprocessed"
                    else dict(notes="corrected annotation")
                )
                annotation = annotation.model_copy(
                    update={
                        "frames": (
                            row.model_copy(update=change),
                            *annotation.frames[1:],
                        )
                    }
                )
            ref = write_annotation(
                layout, layout.path("annotations", violation + ".json"), annotation
            )
            request = request.model_copy(
                update={
                    "annotations": (
                        saved.model_copy(update={"annotation": ref}),
                        *request.annotations[1:],
                    )
                }
            )
    with pytest.raises(ValueError, match=message):
        BallPublisher(layout).publish(request)
