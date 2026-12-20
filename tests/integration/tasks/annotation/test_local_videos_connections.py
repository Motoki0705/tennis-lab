from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.annotation.configuration import configure_local_videos
from src.tasks.annotation.local_videos import LocalVideoConfigurationReceipt
from src.tasks.annotation.reviews import read_local_context
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.editing.contracts import (
    BlankAnnotationContext,
    ReviewContext,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.resources import ResourceManager, ResourceRequest
from src.tasks.base.annotation.workers.contracts import WorkRequest
from tests.support.tasks.local_annotation import local_configuration


def test_blank_context_rejects_mixed_camera_images_and_prediction_context(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    data = local_configuration(layout)
    receipt = read_document(
        layout, configure_local_videos(layout, data), LocalVideoConfigurationReceipt
    )
    first, second = (
        read_document(layout, e.context, BlankAnnotationContext)
        for e in receipt.registrations
    )
    mixed = write_document(
        layout,
        layout.path("campaigns", "local-fixture", "mixed-context.json"),
        first.model_copy(update={"task_input": second.task_input}),
    )
    with pytest.raises(ValueError, match="different camera/input/frame/PTS"):
        read_local_context(layout, mixed, receipt.plan)
    with pytest.raises(ValueError):
        ReviewContext.model_validate_json(first.canonical_bytes())
    for entry in receipt.registrations:
        request = read_document(layout, entry.request, WorkRequest)
        assert request.stage == "review"
        assert request.adapter == "ball_video_annotation"


def test_blank_plan_uses_shared_resource_requests_without_gpu_queue(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    data = local_configuration(layout)
    receipt = read_document(
        layout, configure_local_videos(layout, data), LocalVideoConfigurationReceipt
    )
    resources = ResourceManager(layout, receipt.scope)
    request = ResourceRequest(
        request_id="one-camera-render",
        plan=receipt.plan,
        stage="render",
        pss_bytes=16 * 1024**2,
        storage_bytes=1024,
        gpu_seconds=0,
    )
    resources.submit(request)
    resources.submit(request)
    assert resources._row(request)["state"] == "pending"
    with resources.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM resource_requests").fetchone()[0] == 1
    assert not (layout.repository / ".training_queue").exists()
