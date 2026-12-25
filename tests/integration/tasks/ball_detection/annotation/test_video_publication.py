"""Recover the gap between staging, atomic exchange, receipt and registration."""

from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.generate_dataset.publishing import publisher
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import PublicationReceipt
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.support.tasks.ball_detection.video_publication import (
    incremental_case,
    prepare,
    scoped,
)
from tests.support.tasks.local_annotation import local_configuration


@pytest.mark.parametrize("phase", ["commit", "receipt", "protect"])
def test_resume_web_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    from src.tasks.ball_detection.data.datasets.writer import DatasetWriter

    env, request, root = incremental_case(tmp_path)
    service = publisher.BallPublisher(env.layout)
    write = publisher.write_document

    def interrupt(*args, **kwargs):
        if phase == "receipt" and args[1].name != "receipt.json":
            return write(*args, **kwargs)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        if phase == "receipt":
            patch.setattr(publisher, "write_document", interrupt)
        elif phase == "commit":
            patch.setattr(DatasetWriter, "commit", interrupt)
        else:
            patch.setattr(service.catalog, "protect", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            service.publish(request)
    assert len(BallDataset(root, "web").clips) == (1 if phase == "commit" else 2)
    if phase != "commit":
        published = BallDataset(root, "web")
        shard = root / published.clips[-1].shard
        jpeg = shard.read_bytes()
        shard.unlink()  # Replace only the output, preserving the linked source.
        shard.write_bytes(jpeg[:-1] + bytes([jpeg[-1] ^ 1]))
        with pytest.raises(ValueError, match="SHA-256"):
            service.publish(request)
        with service.registry.transaction() as db:
            assert (
                db.execute(
                    "SELECT 1 FROM web_publications WHERE request_id=?",
                    (request.sha256,),
                ).fetchone()
                is None
            )
        shard.write_bytes(jpeg)
    ref = service.publish(request)
    assert ref == service.publish(request)
    receipt = read_document(env.layout, ref, PublicationReceipt)
    store = publisher.published_web(env.layout, receipt.snapshot)
    assert len(store.clips) == 2
    store.verify()


def test_unswapped_publication_resumes_after_another_was_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finished annotations must not be lost because another request came first."""
    from src.tasks.ball_detection.data.datasets.writer import DatasetWriter

    layout = AnnotationLayout.testing(tmp_path / "annotation")
    data = local_configuration(layout)
    first, second = data.videos
    _, initial = prepare(layout, data, name="initial", videos=(scoped(first, 1, 3),))
    _, stopped = prepare(layout, data, name="stopped", videos=(scoped(first, 3, 5),))
    _, other = prepare(layout, data, name="other", videos=(scoped(second, 0, 5),))
    service = publisher.BallPublisher(layout)
    root = layout.repository / "data/ball_detection/web"
    service.publish(initial)

    def interrupt(*args: object) -> None:
        raise RuntimeError("interrupted")

    def stop_before_swap() -> None:
        with monkeypatch.context() as patch:
            patch.setattr(DatasetWriter, "commit", interrupt)
            with pytest.raises(RuntimeError, match="interrupted"):
                service.publish(stopped)

    stop_before_swap()
    service.publish(other)
    before = {
        clip.clip_id: clip for clip in BallDataset(root, "web").clips
    }
    assert len(before) == 2
    stop_before_swap()  # The rebuilt record can be interrupted and resumed too.
    reference = service.publish(stopped)
    assert service.publish(stopped) == reference
    receipt = read_document(layout, reference, PublicationReceipt)
    store = publisher.published_web(layout, receipt.snapshot)
    assert {c.clip_id: c for c in store.clips if c.clip_id in before} == before
    (added,) = (c for c in store.clips if c.clip_id not in before)
    # Frames 3 and 4 of cam0: a final unknown and a reviewed frame without a ball.
    rows = store.read_clip(added.clip_id).rows
    assert [row.source_frame_index for row in rows] == [3, 4]
    assert [[ball.kind for ball in row.balls] for row in rows] == [["unresolved"], []]
    store.verify()
