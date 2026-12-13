"""Recover the gap between staging, atomic exchange, receipt and registration."""

from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.generate_dataset.frame_store.publishing import publisher
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import PublicationReceipt
from tests.support.tasks.ball_detection.video_publication import incremental_case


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
